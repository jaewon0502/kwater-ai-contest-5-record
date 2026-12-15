"""Merge a PEFT LoRA adapter into the bf16 original checkpoint, shard by shard on the CPU (no GPU, no transformers).

Step 3 of the merge-then-quantize path (docs/27B_합친판_양자화.md): the merged folder is the input of the ExLlamaV3
converter. Every merged weight is W + (lora_alpha / r) * B @ A, computed in float64 and rounded once to fp16 (torch
casts float64 to half directly) or fp32; bf16 goes through float32 as torch's bf16 cast does (1 ulp at most, rarely); every other tensor and every non-tensor file of the base is copied unchanged.

Output dtype: fp16 by default. The ExLlamaV3 1.6.7 converter reads every Linear weight with float2half (bf16 and fp32
alike become fp16: exllamav3/modules/linear.py 294-316, loader/safetensors.py 843-916) and quantizes from that fp16
copy, so fp16 is the most precision the converter can use: 3 mantissa bits more of W + delta than bf16, and fp32
would only add about 49 GB of disk for the same converter input. Only the merged weights change dtype; norms, the
vision tower, MTP, embeddings and lm_head stay as stored (bf16).

Two small files go into the merged folder, and the converter copies them into the EXL3 folder (compile.py 150-171):
kw_train_meta.json from the adapter (kw.infer_val reads the prompt, pixels and training split from it, and
tools/pack_zip checks the v1h prompt_version) and merge_info.json (tools/pack_zip's merged-model marker, same fields
as tools/merge_lora.py). Anything else extra in the folder would be copied into the model too, so the report goes to
--report outside the folder.

    # check only: mapping, shapes, which shards change, output size (reads safetensors headers, writes nothing)
    python big/merge_adapter27.py --base /data/Qwen3.8-27B --adapter RUN/epoch-3 --check-only --report merge_check.json
    # the merge
    python big/merge_adapter27.py --base /data/Qwen3.8-27B --adapter-tar adapter_e3_bf16.tar \
        --out /data/merged_all_e3 --report merged_all_e3.merge.json [--dtype fp16|bf16|fp32] [--link-unchanged]

The report holds the adapter's sha256 and config, the scale, the merged module count, per-module statistics of how
much of the delta the output dtype kept (retained = <R, D> / <D, D> and rel_err = |R - D| / |D|, where D is the exact
delta and R = merged - original as stored), and the sha256 of every output file. It never holds tensor values.

Refuses adapters this formula does not cover: DoRA, bias LoRA, modules_to_save, trainable tokens, target_parameters,
fan_in_fan_out, rank/alpha patterns (use_rslora is handled: scale lora_alpha / sqrt(r)).
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import struct
import sys
import tarfile
import tempfile
from pathlib import Path

PEFT_PREFIX = "base_model.model."
DTYPES = {"bf16": "BF16", "fp16": "F16", "fp32": "F32"}
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
FP16_MAX = 65504.0
TRAIN_META = "kw_train_meta.json"         # kw.train_lora writes it next to every adapter (kw/rt/vlm.py TRAIN_META)
MERGE_INFO = "merge_info.json"            # tools/pack_zip.py MERGE_INFO: the merged-model marker
SIDE_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.jinja")


class MergeError(Exception):
    pass


def st_header(path):
    """safetensors JSON header (tensor name -> {dtype, shape, data_offsets}), without reading tensor data."""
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


def read_lora_config(adapter_dir):
    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    problems = []
    if cfg.get("peft_type") != "LORA":
        problems.append(f"peft_type {cfg.get('peft_type')!r}")
    for key in ("use_dora", "lora_bias", "fan_in_fan_out"):
        if cfg.get(key):
            problems.append(f"{key} is set")
    if cfg.get("bias", "none") != "none":
        problems.append(f"bias {cfg.get('bias')!r}")
    for key in ("modules_to_save", "trainable_token_indices", "target_parameters", "layer_replication"):
        if cfg.get(key):
            problems.append(f"{key} is set")
    for key in ("rank_pattern", "alpha_pattern"):
        if cfg.get(key):
            problems.append(f"{key} is not empty")
    if problems:
        raise MergeError("adapter not covered by W + scale * B @ A: " + "; ".join(problems))
    r, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    return cfg, r, alpha, scale


def adapter_modules(adapter_file):
    """module path (as in the checkpoint, without '.weight') -> {'A': key, 'B': key}; refuses any other tensor."""
    mods, other = {}, []
    for key in st_header(adapter_file):
        if not key.startswith(PEFT_PREFIX):
            other.append(key)
            continue
        rest = key[len(PEFT_PREFIX):]
        for part, tag in ((".lora_A.weight", "A"), (".lora_B.weight", "B")):
            if rest.endswith(part):
                mods.setdefault(rest[: -len(part)], {})[tag] = key
                break
        else:
            other.append(key)
    if other:
        raise MergeError(f"adapter tensors that are not lora_A/lora_B weights: {sorted(other)[:5]} ({len(other)})")
    half = sorted(m for m, ab in mods.items() if set(ab) != {"A", "B"})
    if half:
        raise MergeError(f"modules with only one of lora_A/lora_B: {half[:5]}")
    return mods


def base_layout(base_dir):
    """(weight_map key -> shard file name, index dict or None)."""
    base_dir = Path(base_dir)
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        return dict(index["weight_map"]), index
    single = base_dir / "model.safetensors"
    if single.exists():
        return {k: "model.safetensors" for k in st_header(single)}, None
    raise MergeError(f"{base_dir}: no model.safetensors.index.json and no model.safetensors")


def base_files(base_dir):
    """Side files the converter needs (Qwen3_5VLConfig opens preprocessor_config.json, the tokenizer needs
    tokenizer.json), and a refusal for a config.json that already carries a quantization_config: the converter would
    reuse it (exllamav3/conversion/compile.py)."""
    base_dir = Path(base_dir)
    if not (base_dir / "config.json").is_file():
        raise MergeError(f"{base_dir}: no config.json")
    if "quantization_config" in json.loads((base_dir / "config.json").read_text()):
        raise MergeError(f"{base_dir}/config.json has a quantization_config: use the unquantized original")
    clash = [n for n in (TRAIN_META, MERGE_INFO) if (base_dir / n).exists()]
    if clash:
        raise MergeError(f"{base_dir} already holds {clash}: is it a merged folder?")
    return sorted(n for n in SIDE_FILES if not (base_dir / n).is_file())


def train_meta_summary(adapter_dir):
    """The adapter's kw_train_meta.json fields that say what it was trained for (no rows, no label text)."""
    path = Path(adapter_dir) / TRAIN_META
    if not path.is_file():
        return None
    meta = json.loads(path.read_text(encoding="utf-8"))
    return {k: meta.get(k) for k in ("split", "prompt_version", "prompt_file", "prompt_sha256", "epoch", "n_rows",
                                     "min_pixels", "max_pixels", "rows_hash", "seed")}


def plan_merge(base_dir, adapter_dir, out_dtype="fp16", expect_modules=None):
    """Everything --check-only reports; raises MergeError on any mapping or shape problem."""
    base_dir, adapter_dir = Path(base_dir), Path(adapter_dir)
    adapter_file = adapter_dir / "adapter_model.safetensors"
    missing_side = base_files(base_dir)
    cfg, r, alpha, scale = read_lora_config(adapter_dir)
    mods = adapter_modules(adapter_file)
    weight_map, index = base_layout(base_dir)
    ahead = st_header(adapter_file)
    try:
        headers = {s: st_header(base_dir / s) for s in sorted(set(weight_map.values()))}
    except FileNotFoundError as e:
        raise MergeError(f"a shard named in the index is missing: {Path(e.filename).name}")
    absent = sorted(k for k, s in weight_map.items() if k not in headers[s])
    if absent:
        raise MergeError(f"{len(absent)} index keys are not in their shard, e.g. {absent[:3]}")
    missing, bad, targets = [], [], {}
    for mod in sorted(mods):
        key = mod + ".weight"
        shard = weight_map.get(key)
        if shard is None:
            missing.append(key)
            continue
        info = headers[shard][key]
        out_f, in_f = info["shape"] if len(info["shape"]) == 2 else (None, None)
        a_shape, b_shape = ahead[mods[mod]["A"]]["shape"], ahead[mods[mod]["B"]]["shape"]
        if out_f is None or a_shape != [r, in_f] or b_shape != [out_f, r]:
            bad.append(f"{key}: weight {info['shape']}, lora_A {a_shape}, lora_B {b_shape}, r {r}")
            continue
        if info["dtype"] not in ("BF16", "F16", "F32"):
            bad.append(f"{key}: dtype {info['dtype']}")
            continue
        targets[key] = {"shard": shard, "shape": info["shape"], "src_dtype": info["dtype"], **mods[mod]}
    if missing or bad:
        raise MergeError(f"{len(missing)} adapter modules not in the checkpoint {missing[:5]}; "
                         f"{len(bad)} shape/dtype mismatches {bad[:5]}")
    if expect_modules is not None and len(targets) != expect_modules:
        raise MergeError(f"{len(targets)} modules to merge, expected {expect_modules}")
    dst = DTYPES[out_dtype]
    out_size = 0
    for shard, head in headers.items():
        for key, info in head.items():
            n = math.prod(info["shape"]) if info["shape"] else 1
            dtype = dst if key in targets else info["dtype"]
            out_size += n * DTYPE_BYTES[dtype]
    changed = sorted({t["shard"] for t in targets.values()})
    by_type = {}
    for key in targets:
        kind = ".".join(key.split(".")[-3:-1])
        by_type[kind] = by_type.get(kind, 0) + 1
    return {
        "base_dir": str(base_dir), "adapter_dir": str(adapter_dir), "out_dtype": out_dtype,
        "r": r, "lora_alpha": alpha, "use_rslora": bool(cfg.get("use_rslora")), "scale": scale,
        "target_modules": cfg.get("target_modules"), "base_model_name_or_path": cfg.get("base_model_name_or_path"),
        "modules": len(targets), "modules_by_type": dict(sorted(by_type.items())),
        "shards": len(headers), "shards_changed": changed, "shards_unchanged": sorted(set(headers) - set(changed)),
        "base_tensor_bytes": sum(math.prod(i["shape"] or [1]) * DTYPE_BYTES[i["dtype"]] for h in headers.values() for i in h.values()),
        "out_tensor_bytes": out_size, "has_index": index is not None,
        "base_side_files_missing": missing_side, "train_meta": train_meta_summary(adapter_dir),
        "_targets": targets, "_index": index,
    }


def merged_tensor(w, a, b, scale, dst_dtype):
    """(W + scale * B @ A) rounded to dst_dtype (once for fp16 and fp32), and the delta statistics. Deterministic."""
    import torch
    w64 = w.to(torch.float64)
    d = (b.to(torch.float64) @ a.to(torch.float64)) * scale
    exact = w64 + d
    if dst_dtype == torch.float16 and exact.abs().max().item() > FP16_MAX:
        raise MergeError("merged weight exceeds the fp16 range")
    out = exact.to(torch.float32).to(dst_dtype) if dst_dtype == torch.bfloat16 else exact.to(dst_dtype)
    stored = out.to(torch.float64) - w64
    dd = float((d * d).sum())
    stats = {
        "delta_rel": math.sqrt(dd) / max(float(w64.norm()), 1e-30),
        "retained": float((stored * d).sum()) / dd if dd > 0 else 1.0,
        "rel_err": float((stored - d).norm()) / math.sqrt(dd) if dd > 0 else 0.0,
    }
    return out.contiguous(), stats


def summarize(stats):
    by_type = {}
    for key, s in stats.items():
        by_type.setdefault(".".join(key.split(".")[-3:-1]), []).append(s)
    out = {}
    for kind, rows in sorted(by_type.items()):
        out[kind] = {f: {"min": min(x[f] for x in rows), "median": statistics.median(x[f] for x in rows),
                         "max": max(x[f] for x in rows)} for f in ("delta_rel", "retained", "rel_err")}
        out[kind]["modules"] = len(rows)
    allr = list(stats.values())
    out["all"] = {f: {"min": min(x[f] for x in allr), "median": statistics.median(x[f] for x in allr),
                      "max": max(x[f] for x in allr)} for f in ("delta_rel", "retained", "rel_err")} if allr else {}
    return out


def run_merge(plan, out_dir, link_unchanged=False, hash_outputs=True, log=print):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    base_dir, adapter_dir, out_dir = Path(plan["base_dir"]), Path(plan["adapter_dir"]), Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise MergeError(f"{out_dir} is not empty")
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[plan["out_dtype"]]
    lora = load_file(str(adapter_dir / "adapter_model.safetensors"))
    targets, stats = plan["_targets"], {}
    by_shard = {}
    for key, t in targets.items():
        by_shard.setdefault(t["shard"], []).append(key)
    shard_names = plan["shards_changed"] + plan["shards_unchanged"]
    for i, shard in enumerate(sorted(shard_names), 1):
        src = base_dir / shard
        if shard not in by_shard:
            if link_unchanged:
                try:
                    os.link(src, out_dir / shard)
                except OSError:                      # another file system: copy instead
                    shutil.copy2(src, out_dir / shard)
            else:
                shutil.copy2(src, out_dir / shard)
            log(f"[{i}/{len(shard_names)}] {shard}: copied")
            continue
        with safe_open(str(src), framework="pt") as f:
            meta = f.metadata() or {"format": "pt"}
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        for key in by_shard[shard]:
            t = targets[key]
            tensors[key], stats[key] = merged_tensor(tensors[key], lora[t["A"]], lora[t["B"]], plan["scale"], dst)
        save_file(tensors, str(out_dir / shard), metadata=meta)
        del tensors
        log(f"[{i}/{len(shard_names)}] {shard}: {len(by_shard[shard])} modules merged")
    if plan["_index"] is not None:
        index = json.loads(json.dumps(plan["_index"]))
        index.setdefault("metadata", {})["total_size"] = plan["out_tensor_bytes"]
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    for f in sorted(base_dir.iterdir()):
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy2(f, out_dir / f.name)
    if (adapter_dir / TRAIN_META).is_file():
        shutil.copyfile(adapter_dir / TRAIN_META, out_dir / TRAIN_META)
    info = {"tool": "big/merge_adapter27.py", "base_config_sha256": sha256_file(base_dir / "config.json"),
            "adapter_sha256": sha256_file(adapter_dir / "adapter_model.safetensors"),
            "adapter_config_sha256": sha256_file(adapter_dir / "adapter_config.json"),
            "scale": plan["scale"], "r": plan["r"], "lora_alpha": plan["lora_alpha"], "dtype": plan["out_dtype"],
            "modules": plan["modules"]}
    (out_dir / MERGE_INFO).write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    files = {}
    if hash_outputs:
        files = {f.name: sha256_file(f) for f in sorted(out_dir.iterdir()) if f.is_file()}
    return stats, files


def unpack_adapter(tar_path, tmp):
    with tarfile.open(tar_path) as t:
        t.extractall(tmp, filter="data")
    configs = sorted(Path(tmp).rglob("adapter_config.json"))
    if len(configs) != 1:
        raise MergeError(f"{tar_path}: expected one adapter_config.json, found {len(configs)}")
    return configs[0].parent


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--base", type=Path, required=True, help="bf16 original (HF safetensors folder)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--adapter", type=Path, help="PEFT adapter folder")
    src.add_argument("--adapter-tar", type=Path, help="tar with one PEFT adapter folder (e.g. adapter_e3_bf16.tar)")
    p.add_argument("--out", type=Path, help="new merged folder (must be empty or absent)")
    p.add_argument("--dtype", choices=sorted(DTYPES), default="fp16",
                   help="dtype of the merged weights; others stay as stored (default fp16: what the converter reads)")
    p.add_argument("--expect-modules", type=int, help="refuse unless exactly this many modules merge (27B: 496)")
    p.add_argument("--link-unchanged", action="store_true", help="hard-link shards with no merged weight")
    p.add_argument("--no-hash", action="store_true", help="skip the output sha256 list")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--report", type=Path, required=True, help="JSON report (outside the merged folder)")
    a = p.parse_args(argv)
    if not a.check_only and a.out is None:
        p.error("--out is required unless --check-only")
    with tempfile.TemporaryDirectory(prefix="kw_merge_") as tmp:
        adapter_dir = unpack_adapter(a.adapter_tar, tmp) if a.adapter_tar else a.adapter
        try:
            plan = plan_merge(a.base, adapter_dir, a.dtype, a.expect_modules)
        except MergeError as e:
            raise SystemExit(f"merge refused: {e}")
        report = {k: v for k, v in plan.items() if not k.startswith("_")}
        report["adapter_sha256"] = {f.name: sha256_file(f) for f in sorted(Path(adapter_dir).iterdir()) if f.is_file()}
        if a.adapter_tar:
            report["adapter_tar"] = str(a.adapter_tar)
            report["adapter_tar_sha256"] = sha256_file(a.adapter_tar)
        if not a.check_only:
            try:
                stats, files = run_merge(plan, a.out, a.link_unchanged, not a.no_hash,
                                         log=lambda m: print(m, file=sys.stderr, flush=True))
            except MergeError as e:
                raise SystemExit(f"merge failed: {e}")
            report.update(out_dir=str(a.out), delta_stats=summarize(stats), out_files_sha256=files)
            report["per_module"] = stats
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    brief = {k: report[k] for k in ("modules", "scale", "shards", "out_dtype", "out_tensor_bytes") if k in report}
    if "delta_stats" in report:
        brief["retained_median"] = report["delta_stats"]["all"]["retained"]["median"]
        brief["rel_err_median"] = report["delta_stats"]["all"]["rel_err"]["median"]
    print(json.dumps(brief))
    return 0


if __name__ == "__main__":
    sys.exit(main())
