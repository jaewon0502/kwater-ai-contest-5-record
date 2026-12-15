"""Check a converted EXL3 folder before it is measured or shipped (CPU, reads JSON and safetensors headers only).

Step 5 of the merge-then-quantize path (docs/27B_합친판_양자화.md). It answers "did the conversion keep the current
settings?" with what the folder itself says:

* config.json quantization_config: exl3, bits 4.0, head_bits 6, mtp_bits 4, codebook mul1, out_scales "always", no
  vision_bits key (ExLlamaV3 1.6.7 writes one only when the vision tower was quantized: compile.py 235-236; its
  default for this architecture is 6 bits, so a conversion without -vb 16 shows up here).
* quantization_config.json: 401 EXL3 linears and 306 plain leaves, and the (in, out, K) shapes of the EXL3 linears
  equal to turboderp's 4.00bpw. K = trellis last dim / 16. The coop GEMM tune keys hash exactly these shapes
  (big/tune_diff.py SHAPES), so the same set means the shipped tune file covers the new model on the same path.
* the shards: every model.visual.* tensor stored plain (BF16/F16, no trellis), the mtp.* tensors present.
* side files the runtime and kw.infer_val read: tokenizer, preprocessor, chat template, and with --expect-merged the
  kw_train_meta.json (v1h prompt) and merge_info.json that big/merge_adapter27.py put in the merged folder.

    python big/check_exl3_out27.py --model /srv/merged_all_exl3 --expect-merged --sha256-out /srv/merged_all_exl3.sha256.json
    python big/check_exl3_out27.py --model dist/zip27/submission/model          # turboderp's folder passes as is

Exit 1 with the problems listed when anything differs.
"""
import argparse
import collections
import hashlib
import json
import struct
import sys
from pathlib import Path

EXPECTED_SHAPES = {          # (in, out, K): count, from turboderp/Qwen3.8-27B-exl3 4.00bpw quantization_config.json
    (5120, 1024, 4): 32, (5120, 6144, 4): 48, (5120, 10240, 4): 48, (5120, 12288, 4): 16, (5120, 17408, 4): 128,
    (6144, 5120, 4): 64, (17408, 5120, 4): 64, (5120, 248320, 6): 1,
}
EXPECTED_QCFG = {"quant_method": "exl3", "bits": 4.0, "head_bits": 6, "mtp_bits": 4, "codebook": "mul1",
                 "out_scales": "always"}
EXPECTED_LEAVES = {"exl3": 401, "plain": 306}
SIDE_FILES = ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.jinja",
              "generation_config.json")
MERGED_FILES = ("kw_train_meta.json", "merge_info.json")
KNOWN_FILES = set(SIDE_FILES) | set(MERGED_FILES) | {
    "config.json", "quantization_config.json", "model.safetensors.index.json", "LICENSE", "README.md", "merges.txt",
    "vocab.json", "video_preprocessor_config.json", "crc32.txt", ".gitattributes"}


def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    head.pop("__metadata__", None)
    return head


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def exl3_shapes(qcfg):
    """(Counter of (in, out, K) over EXL3 leaves, number of EXL3 leaves, number of plain leaves)."""
    shapes, n_exl3, n_plain = collections.Counter(), 0, 0
    for module, entry in qcfg.get("tensor_storage", {}).items():
        if entry.get("quant_format") != "exl3":
            n_plain += 1
            continue
        n_exl3 += 1
        stored = entry["stored_tensors"]
        trellis = next(t["shape"] for k, t in stored.items() if k.endswith(".trellis"))
        n_in = next(t["shape"][0] for k, t in stored.items() if k.endswith(".suh"))
        n_out = next(t["shape"][0] for k, t in stored.items() if k.endswith(".svh"))
        shapes[(n_in, n_out, trellis[-1] // 16)] += 1
    return shapes, n_exl3, n_plain


def check(model_dir, expect_merged=False):
    model_dir = Path(model_dir)
    problems, info = [], {}
    config = json.loads((model_dir / "config.json").read_text())
    q = config.get("quantization_config") or {}
    info["converter_version"] = q.get("version")
    info["calibration"] = q.get("calibration")
    for key, want in EXPECTED_QCFG.items():
        if q.get(key) != want:
            problems.append(f"config.json quantization_config.{key} = {q.get(key)!r}, expected {want!r}")
    if "vision_bits" in q and q["vision_bits"] != 16:
        problems.append(f"vision tower quantized (vision_bits {q['vision_bits']}): convert with -vb 16")
    if config.get("tie_word_embeddings"):
        problems.append("config.json tie_word_embeddings is true")

    qcfg = json.loads((model_dir / "quantization_config.json").read_text())
    shapes, n_exl3, n_plain = exl3_shapes(qcfg)
    info["leaves"] = {"exl3": n_exl3, "plain": n_plain}
    if info["leaves"] != EXPECTED_LEAVES:
        problems.append(f"leaves {info['leaves']}, expected {EXPECTED_LEAVES}")
    if dict(shapes) != EXPECTED_SHAPES:
        diff = sorted(set(shapes.items()) ^ set(EXPECTED_SHAPES.items()))
        problems.append(f"EXL3 (in, out, K) shapes differ from 4.00bpw (new tune keys): {diff}")

    index_path = model_dir / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index_path.read_text())["weight_map"].values())) if index_path.exists() \
        else ["model.safetensors"]
    visual, visual_quant, mtp, total = 0, [], 0, 0
    for shard in shards:
        total += (model_dir / shard).stat().st_size
        for key, t in st_header(model_dir / shard).items():
            if key.startswith("model.visual."):
                visual += 1
                if key.endswith((".trellis", ".suh", ".svh", ".mul1")) or t["dtype"] not in ("BF16", "F16"):
                    visual_quant.append(key)
            elif key.startswith("mtp."):
                mtp += 1
    info.update(shards=shards, shard_bytes=total, visual_tensors=visual, mtp_tensors=mtp)
    if visual == 0 or visual_quant:
        problems.append(f"vision tower not stored plain ({visual} tensors, {len(visual_quant)} quantized or other "
                        f"dtype, e.g. {visual_quant[:3]})")
    if mtp == 0:
        problems.append("no mtp.* tensors")

    names = {p.name for p in model_dir.iterdir() if p.is_file()}
    missing = [n for n in SIDE_FILES if n not in names]
    if missing:
        problems.append(f"side files missing: {missing}")
    extra = sorted(n for n in names - KNOWN_FILES - set(shards))
    if extra:
        problems.append(f"files the runtime does not use (the converter copies every file of its input): {extra}")
    present = [n for n in MERGED_FILES if n in names]
    info["merged"] = bool(present)
    if expect_merged:
        if len(present) != len(MERGED_FILES):
            problems.append(f"merged folder without {[n for n in MERGED_FILES if n not in names]}")
        else:
            meta = json.loads((model_dir / "kw_train_meta.json").read_text(encoding="utf-8"))
            merge = json.loads((model_dir / "merge_info.json").read_text())
            info["train_meta"] = {k: meta.get(k) for k in ("split", "prompt_version", "epoch", "n_rows")}
            info["merge_info"] = {k: merge.get(k) for k in ("modules", "scale", "dtype", "adapter_sha256")}
            if not str(meta.get("prompt_version", "")).endswith("_h"):
                problems.append(f"kw_train_meta.json prompt_version {meta.get('prompt_version')!r} is not a v1h prompt")
            if merge.get("modules") != 496:
                problems.append(f"merge_info.json modules {merge.get('modules')}, expected 496")
    return problems, info


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--expect-merged", action="store_true")
    p.add_argument("--sha256-out", type=Path, help="write {file: sha256} of the folder (the assets.json values)")
    a = p.parse_args(argv)
    problems, info = check(a.model, a.expect_merged)
    if a.sha256_out:
        a.sha256_out.write_text(json.dumps({f.name: sha256_file(f) for f in sorted(a.model.iterdir()) if f.is_file()},
                                           indent=1) + "\n")
    print(json.dumps({"ok": not problems, "problems": problems, **info}, ensure_ascii=False, indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
