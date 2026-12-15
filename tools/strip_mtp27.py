"""A copy of the EXL3 model folder without the MTP head (big-p10, ZIP bytes; Mac only, not shipped).

    .venv/bin/python tools/strip_mtp27.py --model ../06_코드_big/dist/zip_v2det_min/submission/model \
        --out ../06_코드_big/dist/p10/model_nomtp [--drop vocab.json merges.txt] [--link]

Why it is safe to leave out: exllamav3 1.6.7 finds tensors by reading the header of every *.safetensors file in the
folder (loader/safetensors.py), and the Qwen3.5 MTP head is a separate component ("mtp", architecture/qwen3_5_mtp.py)
that is only built for MTP drafting. big/exl3gen.py loads the "text" and "vision" components, so no mtp.* tensor is
ever read. config.json is copied unchanged (mtp_num_hidden_layers only registers that component).

What it writes:
    every shard holding mtp.* tensors is rewritten without them: the same key order, dtypes, shapes and metadata,
    each kept tensor's bytes copied as they are (offsets recomputed, header padded to 8 bytes as safetensors does);
    model.safetensors.index.json without the mtp.* keys (total_size lowered); --drop names files not copied
    (vocab.json and merges.txt: exllamav3's Tokenizer reads tokenizer.json only, tokenizer/tokenizer.py);
    every other file copied (--link: hard-linked).
Checked before the folder is moved into place: every kept tensor of every rewritten shard has the source's sha256,
dtype and shape; the new header parses; the key set is the source's minus mtp.*. strip_report.json (next to the
folder) records the removed keys and bytes and each rewritten shard's sha256. Never writes into --model.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

PREFIX = "mtp."
CHUNK = 1 << 24
KEEP_ALWAYS = {"config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "LICENSE"}


class StripError(ValueError):
    pass


def read_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    return n, header


def _copy_range(src, dst, start, length, digest=None):
    src.seek(start)
    left = length
    while left:
        block = src.read(min(CHUNK, left))
        if not block:
            raise StripError("short read")
        if digest is not None:
            digest.update(block)
        dst.write(block)
        left -= len(block)


def _sha_range(fh, start, length):
    digest = hashlib.sha256()
    fh.seek(start)
    left = length
    while left:
        block = fh.read(min(CHUNK, left))
        digest.update(block)
        left -= len(block)
    return digest.hexdigest()


def rewrite_shard(src_path, dst_path):
    """Write dst without mtp.* tensors. Returns (removed {key: bytes}, {key: sha256} of kept tensors)."""
    n, header = read_header(src_path)
    meta = header.get("__metadata__")
    tensors = [(k, v) for k, v in header.items() if k != "__metadata__"]
    kept = [(k, v) for k, v in tensors if not k.startswith(PREFIX)]
    removed = {k: v["data_offsets"][1] - v["data_offsets"][0] for k, v in tensors if k.startswith(PREFIX)}
    new, offset = {}, 0
    if meta is not None:
        new["__metadata__"] = meta
    order = sorted(kept, key=lambda kv: kv[1]["data_offsets"][0])     # the data's order in the source
    for k, v in order:
        size = v["data_offsets"][1] - v["data_offsets"][0]
        new[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [offset, offset + size]}
        offset += size
    body = json.dumps(new, separators=(",", ":")).encode("utf-8")
    body += b" " * ((8 - len(body) % 8) % 8)
    shas = {}
    with open(src_path, "rb") as src, open(dst_path, "wb") as dst:
        dst.write(struct.pack("<Q", len(body)))
        dst.write(body)
        for k, v in order:
            digest = hashlib.sha256()
            _copy_range(src, dst, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], digest)
            shas[k] = digest.hexdigest()
        dst.flush()
        os.fsync(dst.fileno())
    return removed, shas


def verify_shard(src_path, dst_path, shas):
    """Every kept tensor: same dtype, shape and bytes (sha256 read back from dst); keys = source minus mtp.*."""
    n_src, h_src = read_header(src_path)
    n_dst, h_dst = read_header(dst_path)
    want = {k for k in h_src if k != "__metadata__" and not k.startswith(PREFIX)}
    got = {k for k in h_dst if k != "__metadata__"}
    if want != got:
        raise StripError(f"{dst_path.name}: keys differ ({len(want ^ got)})")
    if h_src.get("__metadata__") != h_dst.get("__metadata__"):
        raise StripError(f"{dst_path.name}: metadata differs")
    end = 0
    with open(dst_path, "rb") as fh:
        for k in sorted(got, key=lambda k: h_dst[k]["data_offsets"][0]):
            a, b = h_src[k], h_dst[k]
            if a["dtype"] != b["dtype"] or a["shape"] != b["shape"]:
                raise StripError(f"{k}: dtype or shape differs")
            start, stop = b["data_offsets"]
            if start != end:
                raise StripError(f"{k}: data not contiguous")
            end = stop
            if _sha_range(fh, 8 + n_dst + start, stop - start) != shas[k]:
                raise StripError(f"{k}: bytes differ")
    if os.path.getsize(dst_path) != 8 + n_dst + end:
        raise StripError(f"{dst_path.name}: trailing bytes")
    return len(got)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def strip(model, out, drop=(), link=False):
    model, out = Path(model).resolve(), Path(out).resolve()
    if not (model / "config.json").is_file():
        raise StripError(f"{model}: not a model folder")
    if out.exists() or out == model or model in out.parents:
        raise StripError(f"{out}: must be a new folder outside --model")
    bad = sorted(set(drop) & KEEP_ALWAYS)
    if bad:
        raise StripError(f"--drop {bad}: the runtime reads these")
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    report = {"source": str(model), "removed_keys": 0, "removed_bytes": 0, "shards": {}, "dropped_files": {},
              "kept_tensors_checked": 0}
    try:
        for f in sorted(model.iterdir()):
            if not f.is_file():
                continue
            target = partial / f.name
            if f.name in drop:
                report["dropped_files"][f.name] = f.stat().st_size
                continue
            if f.suffix == ".safetensors" and any(k.startswith(PREFIX) for k in read_header(f)[1]):
                removed, shas = rewrite_shard(f, target)
                report["kept_tensors_checked"] += verify_shard(f, target, shas)
                report["removed_keys"] += len(removed)
                report["removed_bytes"] += sum(removed.values())
                report["shards"][f.name] = {"bytes_before": f.stat().st_size, "bytes_after": target.stat().st_size,
                                            "sha256_after": file_sha256(target), "removed": sorted(removed)}
            elif f.name == "model.safetensors.index.json":
                index = json.loads(f.read_text(encoding="utf-8"))
                gone = [k for k in index.get("weight_map", {}) if k.startswith(PREFIX)]
                for k in gone:
                    del index["weight_map"][k]
                target.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
            elif link:
                os.link(f, target)
            else:
                shutil.copy2(f, target)
        if not report["shards"]:
            raise StripError("no shard holds mtp.* tensors")
        index_path = partial / "model.safetensors.index.json"
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(index.get("metadata"), dict) and "total_size" in index["metadata"]:
                index["metadata"]["total_size"] = int(index["metadata"]["total_size"]) - report["removed_bytes"]
                index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        os.replace(partial, out)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    report["bytes_saved"] = (sum(s["bytes_before"] - s["bytes_after"] for s in report["shards"].values())
                             + sum(report["dropped_files"].values()))
    out.with_name(out.name + ".strip_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="EXL3 model folder without the MTP head")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--drop", nargs="*", default=[], help="file names not to copy (e.g. vocab.json merges.txt)")
    p.add_argument("--link", action="store_true", help="hard-link the files that are not rewritten")
    args = p.parse_args(argv)
    try:
        report = strip(args.model, args.out, args.drop, args.link)
    except StripError as exc:
        print(f"만들지 못했습니다: {exc}")
        return 1
    print(json.dumps({k: v for k, v in report.items() if k != "shards"} | {"shards": {
        n: {k: v for k, v in s.items() if k != "removed"} for n, s in report["shards"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
