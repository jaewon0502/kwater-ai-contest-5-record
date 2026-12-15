"""Exact LoRA soup of k PEFT adapters -> one PEFT adapter (Mac builder, CPU, float64; dev-only, not shipped).

The soup's update is the weighted mean of the members' updates, module by module (lora.md section 3):

    target  dW = sum_i w_i * s_i * B_i @ A_i         s_i = alpha_i / r_i (alpha_i / sqrt(r_i) with rslora),
                                                     w_i = the --weights normalised to sum 1 (default 1/k)
    A_cat = vstack(A_i)            (R x in)          R = sum_i r_i
    B_cat = hstack(w_i s_i B_i)    (out x R)         so B_cat @ A_cat = dW exactly; the output scale is 1:
                                                     r = lora_alpha = R' (exllamav3 then skips its fp16 B *= scale)

R <= --max-rank (64): the concatenation is written as is (exact; three r16 members give r48). Otherwise every module is
truncated in float64 to the best rank --max-rank (Eckart-Young): reduced QR of B_cat and A_cat^T, SVD of Rb @ Ra^T,
the top singular triplets with sqrt(S) on both sides, zero-padded to one uniform rank (exllamav3 reads r from the
config only for the scale, so every module must carry the rank the config names). The per-module tail energy
sqrt(sum_{j>k} S_j^2 / sum S_j^2) is logged.

Refused (nothing written): DoRA / QA-LoRA / lora_bias, rank_pattern / alpha_pattern, fan_in_fan_out, modules_to_save,
peft_type other than LORA, bias, use_rslora differing between members, key sets or shapes differing, keys that are not
lora_A / lora_B weights, a tensor rank other than the config's r, non-finite values, members trained with a different
prompt / user text / base model (kw_train_meta.json prompt_sha256, user_text, model_fingerprint; --allow-meta-mismatch).

Written to --out (a new or empty folder):
    adapter_model.safetensors   the members' key names, metadata {"format": "pt"}; fp16 (auto: refused when a value
                                does not fit, max |x| >= 65504, since exllamav3 1.6.7 casts every LoRA tensor to fp16
                                on load and such a value would become inf); --dtype bf16 only for the PEFT path
    adapter_config.json         member 0's, with r = lora_alpha = R', use_rslora false, rank/alpha patterns {}
    kw_train_meta.json          the fields every member agrees on, "split" = the union of the members' training sets
                                (one shared split stays that split; different splits, "all" or an unknown split give
                                "all", so kw/infer_val.py counts every photo as a training photo), and "soup": the
                                members (file name, sha256, weight, r, alpha, scale, split), rank, path, dtype
    soup_report.json            ranks, per-module tail energy, float64 and stored errors relative to the target dW,
                                max |x|, fp16 underflow count, bytes

Errors are Frobenius norms of low-rank differences, computed without forming out x in matrices: ||B @ A||_F =
||Rb @ Ra^T||_F with Rb, Ra the R factors of B and A^T. The exact path's float64 error is 0 by construction (the
factors are the concatenation); the stored error is that of the cast alone.

    python tools/lora_soup27.py --out SOUP_DIR [--out-tar SOUP.tar] [--weights 1 1 1] [--max-rank 64] \
        [--dtype auto|fp16|bf16] MEMBER [MEMBER ...]           # MEMBER: an adapter folder or a tar holding one
    python tools/lora_soup27.py --compare SOUP REF             # relative difference of the scaled updates per module
"""
import argparse
import hashlib
import json
import math
import shutil
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath

import torch
from safetensors.torch import load as st_load, load_file, save_file

CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
META = "kw_train_meta.json"
REPORT = "soup_report.json"
ADAPTER_PREFIX = "base_model.model."
HALVES = (".lora_A.weight", ".lora_B.weight")
MAX_RANK = 64
FP16_MAX = 65504.0
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
IN_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)
PROMPT_KEYS = ("prompt_sha256", "user_text", "model_fingerprint")     # members must agree (--allow-meta-mismatch)
ROW_KEYS = ("rows_hash", "n_rows", "train_file")                       # describe one split's rows: kept only with it
SPLIT_RULE = ("union of the members' training sets: one shared split stays that split; different splits, 'all' or a "
              "member without a split give 'all' (every photo counted as a training photo)")


class SoupError(ValueError):
    pass


class _Range(Exception):
    pass


# ------------------------------------------------------------------------------------------------------------ inputs

def _read_files(src):
    """(display name, {file name: bytes}) of an adapter folder, or of a tar holding exactly one adapter folder."""
    src = Path(src)
    wanted = (CONFIG, WEIGHTS, META)
    if src.is_dir():
        return src.name, {n: (src / n).read_bytes() for n in wanted if (src / n).is_file()}
    if src.is_file() and tarfile.is_tarfile(src):
        with tarfile.open(src) as t:
            regular = [m for m in t.getmembers() if m.isfile()]
            configs = [m for m in regular if PurePosixPath(m.name).name == CONFIG]
            if len(configs) != 1:
                raise SoupError(f"{src.name}: expected one {CONFIG} in the tar, found {len(configs)}")
            folder = PurePosixPath(configs[0].name).parent
            files = {}
            for m in regular:
                p = PurePosixPath(m.name)
                if p.parent == folder and p.name in wanted:
                    files[p.name] = t.extractfile(m).read()
        return src.name, files
    raise SoupError(f"{src}: not an adapter folder or a tar")


def member_scale(config, where):
    """(r, alpha, use_rslora, scale) of a plain LoRA config; anything the soup does not implement is refused."""
    bad = [n for n in ("use_dora", "use_qalora", "lora_bias", "fan_in_fan_out") if config.get(n)]
    bad += [n for n in ("rank_pattern", "alpha_pattern", "modules_to_save") if config.get(n)]
    if config.get("peft_type") != "LORA":
        bad.append(f"peft_type {config.get('peft_type')!r}")
    if config.get("bias", "none") != "none":
        bad.append(f"bias {config.get('bias')!r}")
    if bad:
        raise SoupError(f"{where}: adapter settings the soup does not implement: {bad}")
    r, alpha = config.get("r"), config.get("lora_alpha")
    if not isinstance(r, int) or isinstance(r, bool) or r < 1:
        raise SoupError(f"{where}: r must be a positive int, not {r!r}")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha) or alpha <= 0:
        raise SoupError(f"{where}: lora_alpha must be a positive number, not {alpha!r}")
    rslora = bool(config.get("use_rslora"))
    return r, float(alpha), rslora, (float(alpha) / math.sqrt(r) if rslora else float(alpha) / r)


def lora_pairs(tensors, r, where):
    """{module: (A, B)} and {module: (key A, key B)}; every key must be a lora_A / lora_B weight of rank r."""
    pairs, keys = {}, {}
    for key, tensor in tensors.items():
        half = next((i for i, h in enumerate(HALVES) if key.endswith(h)), None)
        if half is None or not key.startswith(ADAPTER_PREFIX):
            raise SoupError(f"{where}: not a LoRA weight key: {key}")
        if tensor.dtype not in IN_DTYPES or tensor.dim() != 2:
            raise SoupError(f"{where}: {key} is {tensor.dtype} {tuple(tensor.shape)}, not a 2-d float matrix")
        module = key[len(ADAPTER_PREFIX):-len(HALVES[half])]
        pairs.setdefault(module, [None, None])[half] = tensor
        keys.setdefault(module, [None, None])[half] = key
    for module, (a, b) in pairs.items():
        if a is None or b is None:
            raise SoupError(f"{where}: {module} lacks its lora_{'A' if a is None else 'B'}")
        if a.shape[0] != r or b.shape[1] != r:
            raise SoupError(f"{where}: {module} has rank A {a.shape[0]} / B {b.shape[1]}, the config says r={r}")
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise SoupError(f"{where}: {module} holds non-finite values")
    if not pairs:
        raise SoupError(f"{where}: no LoRA weights")
    return {m: tuple(v) for m, v in pairs.items()}, {m: tuple(v) for m, v in keys.items()}


def load_member(src):
    """One adapter: name, sha256 of its safetensors, config, meta, scale and A/B pairs."""
    name, files = _read_files(src)
    for need in (CONFIG, WEIGHTS):
        if need not in files:
            raise SoupError(f"{name}: no {need}")
    try:
        config = json.loads(files[CONFIG].decode("utf-8"))
        meta = json.loads(files[META].decode("utf-8")) if META in files else {}
    except (ValueError, UnicodeDecodeError) as exc:
        raise SoupError(f"{name}: unreadable json ({exc})")
    if not isinstance(config, dict) or not isinstance(meta, dict):
        raise SoupError(f"{name}: {CONFIG} / {META} must hold JSON objects")
    r, alpha, rslora, scale = member_scale(config, name)
    try:
        tensors = st_load(files[WEIGHTS])
    except Exception as exc:                                 # safetensors raises its own error types
        raise SoupError(f"{name}: unreadable {WEIGHTS} ({type(exc).__name__}: {exc})")
    pairs, keys = lora_pairs(tensors, r, name)
    return {"name": name, "sha256": hashlib.sha256(files[WEIGHTS]).hexdigest(), "config": config, "meta": meta,
            "has_meta": META in files, "r": r, "alpha": alpha, "rslora": rslora, "scale": scale,
            "pairs": pairs, "keys": keys, "dtype": str(next(iter(pairs.values()))[0].dtype).replace("torch.", "")}


def check_members(members, allow_meta_mismatch=False):
    """Refuse members that cannot be souped: rslora, module sets, shapes, prompt identity."""
    first = members[0]
    for m in members[1:]:
        if m["rslora"] != first["rslora"]:
            raise SoupError(f"use_rslora differs: {first['name']} {first['rslora']}, {m['name']} {m['rslora']}")
        if set(m["pairs"]) != set(first["pairs"]):
            extra = sorted(set(m["pairs"]) ^ set(first["pairs"]))
            raise SoupError(f"key sets differ between {first['name']} and {m['name']}: {len(extra)} modules, "
                            f"e.g. {extra[:2]}")
        for module, (a, b) in first["pairs"].items():
            a2, b2 = m["pairs"][module]
            if a2.shape[1] != a.shape[1] or b2.shape[0] != b.shape[0]:
                raise SoupError(f"{module}: shapes differ, {first['name']} in {a.shape[1]} out {b.shape[0]}, "
                                f"{m['name']} in {a2.shape[1]} out {b2.shape[0]}")
            if m["keys"][module] != first["keys"][module]:
                raise SoupError(f"{module}: key names differ between {first['name']} and {m['name']}")
    if not allow_meta_mismatch:
        for key in PROMPT_KEYS:
            values = [m["meta"].get(key) for m in members]
            if len({json.dumps(v, sort_keys=True) for v in values}) > 1:
                raise SoupError(f"{META} {key} differs between members (trained for another prompt or base model); "
                                "--allow-meta-mismatch to soup them anyway")


def norm_weights(weights, k):
    if weights is None:
        weights = [1.0] * k
    if len(weights) != k:
        raise SoupError(f"{len(weights)} weights for {k} members")
    if not all(isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w) and w > 0 for w in weights):
        raise SoupError(f"weights must be positive numbers, not {weights}")
    total = math.fsum(weights)
    return [float(w) / total for w in weights]


# -------------------------------------------------------------------------------------------------------------- math

def lowrank_norm(b, a):
    """||b @ a||_F (float64) without forming it: b = Qb Rb, a^T = Qa Ra, so ||b a|| = ||Rb Ra^T||."""
    if b.shape[1] == 0 or not bool(b.any()) or not bool(a.any()):
        return 0.0
    rb = torch.linalg.qr(b, mode="r").R
    ra = torch.linalg.qr(a.T, mode="r").R
    return float(torch.linalg.matrix_norm(rb @ ra.T))


def soup_module(a_list, b_list, coefs, max_rank):
    """Float64 factors (A' [R', in], B' [out, R']) with B' @ A' = sum_i coefs_i B_i @ A_i (exact when R <= max_rank,
    else the best rank-max_rank approximation zero-padded to max_rank), and {"path", "kept", "tail", "err", "norm"}:
    err is ||B' A' - target||_F / ||target||_F (0.0 on the exact path by construction); the truncated path also returns
    the concatenation (a_cat, b_cat) the stored error is measured against."""
    a_cat = torch.cat([a.to(torch.float64) for a in a_list], 0)
    b_cat = torch.cat([b.to(torch.float64) * float(c) for b, c in zip(b_list, coefs)], 1)
    total_rank = a_cat.shape[0]
    norm = lowrank_norm(b_cat, a_cat)
    if total_rank <= max_rank:
        return a_cat, b_cat, {"path": "exact", "kept": total_rank, "tail": 0.0, "err": 0.0, "norm": norm}
    qb, rb = torch.linalg.qr(b_cat)                    # out x m, m x R
    qa, ra = torch.linalg.qr(a_cat.T)                  # in x n, n x R
    u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    kept = min(max_rank, s.numel())
    root = s[:kept].sqrt()
    b_new = (qb @ u[:, :kept]) * root
    a_new = root[:, None] * (vh[:kept] @ qa.T)
    energy = float((s * s).sum())
    tail = math.sqrt(float((s[kept:] * s[kept:]).sum()) / energy) if energy > 0 else 0.0
    if kept < max_rank:
        b_new = torch.cat([b_new, b_new.new_zeros(b_new.shape[0], max_rank - kept)], 1)
        a_new = torch.cat([a_new, a_new.new_zeros(max_rank - kept, a_new.shape[1])], 0)
    diff = lowrank_norm(torch.cat([b_new, -b_cat], 1), torch.cat([a_new, a_cat], 0))
    return a_new, b_new, {"path": "truncated", "kept": kept, "tail": tail, "err": diff / norm if norm > 0 else diff,
                          "norm": norm, "a_cat": a_cat, "b_cat": b_cat}


def stored_error(a64, b64, a_st, b_st, info):
    """(||B_st A_st - target||_F relative, max |cast error|, values that underflowed to 0). The exact path's target is
    B' A' itself, so only the cast counts: B_st A_st - B' A' = [E_B, B_st] @ [A'; E_A]."""
    sa, sb = a_st.to(torch.float64), b_st.to(torch.float64)
    ea, eb = sa - a64, sb - b64
    max_cast = max(float(ea.abs().max()) if ea.numel() else 0.0, float(eb.abs().max()) if eb.numel() else 0.0)
    underflow = int(((a64 != 0) & (sa == 0)).sum() + ((b64 != 0) & (sb == 0)).sum())
    if info["path"] == "exact":
        diff = 0.0 if max_cast == 0.0 else lowrank_norm(torch.cat([eb, sb], 1), torch.cat([a64, ea], 0))
    else:
        diff = lowrank_norm(torch.cat([sb, -info["b_cat"]], 1), torch.cat([sa, info["a_cat"]], 0))
    norm = info["norm"]
    return (diff / norm if norm > 0 else diff), max_cast, underflow


def _build(members, coefs, max_rank, dtype_name):
    torch_dtype = DTYPES[dtype_name]
    first = members[0]
    tensors, per_module = {}, {}
    worst = {"tail": 0.0, "err_f64": 0.0, "err_stored": 0.0, "max_abs": 0.0, "max_abs_cast_err": 0.0}
    underflow = 0
    rank = None
    for module in sorted(first["pairs"]):
        a_list = [m["pairs"][module][0] for m in members]
        b_list = [m["pairs"][module][1] for m in members]
        a64, b64, info = soup_module(a_list, b_list, coefs, max_rank)
        rank = a64.shape[0]
        max_abs = max(float(a64.abs().max()), float(b64.abs().max()))
        if dtype_name == "fp16" and not max_abs < FP16_MAX:
            raise _Range(f"{module}: max |x| {max_abs:.6g} does not fit fp16")
        a_st, b_st = a64.to(torch_dtype).contiguous(), b64.to(torch_dtype).contiguous()
        if not (torch.isfinite(a_st).all() and torch.isfinite(b_st).all()):
            raise _Range(f"{module}: non-finite after the {dtype_name} cast")
        err_st, max_cast, under = stored_error(a64, b64, a_st, b_st, info)
        key_a, key_b = first["keys"][module]
        tensors[key_a], tensors[key_b] = a_st, b_st
        underflow += under
        per_module[module] = {"kept": info["kept"], "tail": info["tail"], "err_f64": info["err"],
                              "err_stored": err_st, "max_abs": max_abs}
        for key, value in (("tail", info["tail"]), ("err_f64", info["err"]), ("err_stored", err_st),
                           ("max_abs", max_abs), ("max_abs_cast_err", max_cast)):
            worst[key] = max(worst[key], value)
    return tensors, rank, per_module, worst, underflow


def build(members, weights=None, max_rank=MAX_RANK, dtype="auto", allow_meta_mismatch=False):
    """(tensors {key: tensor}, rank, report). Raises SoupError."""
    if not members:
        raise SoupError("no members")
    check_members(members, allow_meta_mismatch)
    if not isinstance(max_rank, int) or max_rank < 1:
        raise SoupError(f"max_rank must be a positive int, not {max_rank!r}")
    if dtype not in ("auto", *DTYPES):
        raise SoupError(f"dtype must be auto, fp16 or bf16, not {dtype!r}")
    w = norm_weights(weights, len(members))
    coefs = [wi * m["scale"] for wi, m in zip(w, members)]
    started = time.time()
    choice = "fp16" if dtype == "auto" else dtype
    try:
        tensors, rank, per_module, worst, underflow = _build(members, coefs, max_rank, choice)
    except _Range as exc:
        if dtype == "auto":     # exllamav3 loads bf16 as fp16 too (lora.py:148): a bf16 file would hold inf there
            raise SoupError(f"fp16 does not hold the soup ({exc}); exllamav3 would load inf. --dtype bf16 only for "
                            "the PEFT path")
        raise SoupError(f"--dtype {dtype}: {exc}")
    concat = sum(m["r"] for m in members)
    tails = sorted(((v["tail"], k) for k, v in per_module.items() if v["tail"] > 0), reverse=True)[:5]
    report = {"version": 1, "path": "exact" if concat <= max_rank else "truncated", "rank": rank,
              "concat_rank": concat, "max_rank": max_rank, "dtype": choice,
              "dtype_rule": "fp16 when max |x| < 65504 (exllamav3 uses it bit for bit), else refused (auto)"
                            if dtype == "auto" else f"--dtype {dtype}",
              "members": member_rows(members, w), "modules": len(per_module), "tensors": len(tensors),
              "max_tail": worst["tail"], "max_err_f64": worst["err_f64"], "max_err_stored": worst["err_stored"],
              "max_abs": worst["max_abs"], "max_abs_cast_err": worst["max_abs_cast_err"],
              "underflow_to_zero": underflow, "largest_tails": [[k, t] for t, k in tails],
              "seconds": round(time.time() - started, 2), "per_module": per_module}
    return tensors, rank, report


# ------------------------------------------------------------------------------------------------------------ output

def member_rows(members, weights):
    return [{"name": m["name"], "sha256": m["sha256"], "weight": w, "r": m["r"], "lora_alpha": m["alpha"],
             "use_rslora": m["rslora"], "scale": m["scale"], "dtype": m["dtype"], "split": m["meta"].get("split"),
             "epoch": m["meta"].get("epoch"), "seed": m["meta"].get("seed")} for m, w in zip(members, weights)]


def union_split(members):
    splits = [m["meta"].get("split") for m in members]
    if all(isinstance(s, str) and s for s in splits) and len(set(splits)) == 1:
        return splits[0]
    return "all"


def soup_meta(members, weights, rank, report):
    """kw_train_meta.json of the soup: the fields every member agrees on, the union split, the soup block."""
    metas = [m["meta"] for m in members]
    shared = {k: v for k, v in metas[0].items()
              if all(k in mm and json.dumps(mm[k], sort_keys=True) == json.dumps(v, sort_keys=True) for mm in metas)}
    split = union_split(members)
    shared.pop("split", None)
    if not all(mm.get("split") == split for mm in metas):      # the union is not any member's rows
        for key in ROW_KEYS:
            shared.pop(key, None)
    differ = sorted({k for mm in metas for k in mm} - set(shared) - {"split"})
    shared["split"] = split
    shared["soup"] = {"builder": "tools/lora_soup27.py", "members": member_rows(members, weights),
                      "split_members": [m["meta"].get("split") for m in members], "split_rule": SPLIT_RULE,
                      "rank": rank, "path": report["path"], "dtype": report["dtype"], "max_tail": report["max_tail"],
                      "meta_fields_differing": differ}
    return shared


def soup_config(members, rank):
    config = dict(members[0]["config"])
    config.update({"r": rank, "lora_alpha": rank, "use_rslora": False, "rank_pattern": {}, "alpha_pattern": {}})
    return config


def _anonymous(info):
    """Tar entries owned by root, as the training tars are: no local user name travels with the adapter."""
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    return info


def write(out, members, weights=None, max_rank=MAX_RANK, dtype="auto", out_tar=None, allow_meta_mismatch=False):
    """Build and write the soup folder (and a tar of it); returns the report. Nothing is written on a refusal."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SoupError(f"{out} exists and is not an empty folder")
    tensors, rank, report = build(members, weights, max_rank, dtype, allow_meta_mismatch)
    w = norm_weights(weights, len(members))
    partial = out.parent / f"{out.name}.partial"
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    save_file(tensors, str(partial / WEIGHTS), metadata={"format": "pt"})
    back = load_file(str(partial / WEIGHTS))
    if set(back) != set(tensors) or any(not torch.equal(back[k], tensors[k]) for k in tensors):
        raise SoupError("the written safetensors does not read back equal")
    (partial / CONFIG).write_text(json.dumps(soup_config(members, rank), indent=2, ensure_ascii=False) + "\n",
                                  encoding="utf-8")
    (partial / META).write_text(json.dumps(soup_meta(members, w, rank, report), indent=1, ensure_ascii=False) + "\n",
                                encoding="utf-8")
    size = (partial / WEIGHTS).stat().st_size
    report["bytes"] = {WEIGHTS: size, "per_rank_unit": size // max(1, rank)}
    report["sha256"] = hashlib.sha256((partial / WEIGHTS).read_bytes()).hexdigest()
    (partial / REPORT).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    if out.exists():
        out.rmdir()
    partial.rename(out)
    if out_tar:
        out_tar = Path(out_tar)
        out_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_tar, "w") as t:
            t.add(out, arcname=out.name, filter=_anonymous)
        report["tar"] = str(out_tar)
    return report


def compare(src_a, src_b):
    """Relative Frobenius difference of the scaled updates s_a B_a A_a vs s_b B_b A_b per module (b is the reference)."""
    ma, mb = load_member(src_a), load_member(src_b)
    if set(ma["pairs"]) != set(mb["pairs"]):
        raise SoupError("the two adapters reach different modules")
    rel = {}
    for module in sorted(mb["pairs"]):
        (a1, b1), (a2, b2) = ma["pairs"][module], mb["pairs"][module]
        b1, b2 = b1.to(torch.float64) * ma["scale"], b2.to(torch.float64) * mb["scale"]
        a1, a2 = a1.to(torch.float64), a2.to(torch.float64)
        ref = lowrank_norm(b2, a2)
        diff = lowrank_norm(torch.cat([b1, -b2], 1), torch.cat([a1, a2], 0))
        rel[module] = diff / ref if ref > 0 else diff
    worst = sorted(((v, k) for k, v in rel.items()), reverse=True)[:5]
    return {"modules": len(rel), "rank_a": ma["r"], "rank_b": mb["r"], "scale_a": ma["scale"], "scale_b": mb["scale"],
            "max_rel_diff": worst[0][0] if worst else 0.0, "worst": [[k, v] for v, k in worst],
            "sha256_a": ma["sha256"], "sha256_b": mb["sha256"]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("members", nargs="*", type=Path, help="adapter folders or tars")
    p.add_argument("--out", type=Path)
    p.add_argument("--out-tar", type=Path)
    p.add_argument("--weights", type=float, nargs="+")
    p.add_argument("--max-rank", type=int, default=MAX_RANK)
    p.add_argument("--dtype", choices=("auto", *DTYPES), default="auto")
    p.add_argument("--allow-meta-mismatch", action="store_true")
    p.add_argument("--compare", type=Path, nargs=2, metavar=("SOUP", "REF"))
    a = p.parse_args(argv)
    try:
        if a.compare:
            print(json.dumps(compare(*a.compare), indent=1))
            return 0
        if not a.out or not a.members:
            p.error("--out and at least one member (or --compare SOUP REF)")
        members = [load_member(src) for src in a.members]
        report = write(a.out, members, a.weights, a.max_rank, a.dtype, a.out_tar, a.allow_meta_mismatch)
    except SoupError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    summary = {k: v for k, v in report.items() if k != "per_module"}
    summary["out"] = str(a.out)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
