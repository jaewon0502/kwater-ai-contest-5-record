"""L4 check of one PEFT adapter on the real EXL3 model through exllamav3's own loader (LoRA.from_directory, the call of
big/exl3gen.py): how many target modules it reaches (496 for our r16 adapters and their soups), the load seconds, the
VRAM it adds, the rank and dtype on the device. With --reference, a second adapter is loaded too and the two loaded
updates (x @ A @ B with B pre-scaled, as Linear.apply_lora computes them) are compared per module on a fixed random
probe in float64. soup(X, X) from tools/lora_soup27.py holds on the device exactly X's fp16 tensors twice with scale 1
(Mac check, 12/02: 992/992 tensors equal the loader's fp16 cast of X concatenated, probe difference 3e-16), so the
expected difference is float64 rounding only; a wrong scale or a missing half shows up as 0.5 or more.
Needs CUDA and exllamav3 (not run on the Mac); docs/27B_p10_실행기.md section "LoRA 수프".

    python tools/lora_rank_check.py --model MODEL_DIR --adapter SOUP_DIR [--reference X_DIR] [--expect-modules 496] \
        [--lora-scaling 1.0] [--tol 1e-6] [--out check.json]

Exit 0 when the module count is the expected one (and, with --reference, the largest relative difference <= --tol).
"""
import argparse
import json
import sys
import time
from pathlib import Path

EXPECT_MODULES = 496


def describe(lora):
    """What the loader put on the modules: count, rank (A is [in, r] on the device), dtypes, bytes, scaling."""
    ranks, dtypes, nbytes = set(), set(), 0
    for module in lora.target_modules.values():
        a, b = module.lora_a_tensors.get(lora), module.lora_b_tensors.get(lora)
        for t in (a, b):
            if t is not None:
                dtypes.add(str(t.dtype).replace("torch.", ""))
                nbytes += t.numel() * t.element_size()
        if a is not None:
            ranks.add(int(a.shape[1]))
    return {"modules": len(lora.target_modules), "ranks": sorted(ranks), "dtypes": sorted(dtypes),
            "device_bytes": nbytes, "lora_r": getattr(lora, "lora_r", None),
            "lora_alpha": getattr(lora, "lora_alpha", None), "lora_scaling": getattr(lora, "lora_scaling", None)}


def probe_diff(lora, ref, torch, rows=4, seed=0):
    """Per module ||x A B - x A_ref B_ref|| / ||x A_ref B_ref|| in float64 for one random x; modules of either adapter
    that the other does not reach (or whose input widths differ) are listed as missing."""
    gen = torch.Generator().manual_seed(seed)
    rel, missing = {}, sorted(set(lora.target_modules) ^ set(ref.target_modules))
    for key in sorted(set(lora.target_modules) & set(ref.target_modules)):
        module = ref.target_modules[key]
        a1, b1 = module.lora_a_tensors.get(lora), module.lora_b_tensors.get(lora)
        a2, b2 = module.lora_a_tensors.get(ref), module.lora_b_tensors.get(ref)
        if a1 is None or b1 is None or a2 is None or b2 is None or a1.shape[0] != a2.shape[0]:
            missing.append(key)
            continue
        x = torch.randn(rows, a2.shape[0], generator=gen, dtype=torch.float64).to(a2.device)
        d1 = (x @ a1.double()) @ b1.double()
        d2 = (x @ a2.double()) @ b2.double()
        ref_norm = float(d2.norm())
        rel[key] = float((d1 - d2).norm()) / ref_norm if ref_norm > 0 else float((d1 - d2).norm())
    worst = sorted(((v, k) for k, v in rel.items()), reverse=True)[:5]
    return {"compared": len(rel), "missing": missing[:20], "n_missing": len(missing),
            "max_rel_diff": worst[0][0] if worst else None, "worst": [[k, v] for v, k in worst]}


def _load(LoRA, model, path, scaling, torch, cuda):
    if cuda:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    lora = LoRA.from_directory(model, str(path), lora_scaling=scaling)
    if cuda:
        torch.cuda.synchronize()
    out = {"adapter": str(path), "load_sec": round(time.time() - t0, 3), **describe(lora)}
    if cuda:
        out["vram_delta_bytes"] = torch.cuda.memory_allocated() - before
        out["vram_peak_over_before_bytes"] = torch.cuda.max_memory_allocated() - before
    return lora, out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", type=Path, required=True, help="the EXL3 model folder")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--lora-scaling", type=float, default=1.0)
    p.add_argument("--expect-modules", type=int, default=EXPECT_MODULES)
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)

    import torch
    from exllamav3 import Config, Model
    from exllamav3.model.lora import LoRA

    cuda = torch.cuda.is_available()
    result = {"cuda": cuda, "device": torch.cuda.get_device_name(0) if cuda else None}
    t0 = time.time()
    model = Model.from_config(Config.from_directory(str(a.model)))
    model.load()
    result["model_load_sec"] = round(time.time() - t0, 2)
    lora, result["adapter"] = _load(LoRA, model, a.adapter, a.lora_scaling, torch, cuda)
    ok = result["adapter"]["modules"] == a.expect_modules
    if a.reference:
        ref, result["reference"] = _load(LoRA, model, a.reference, a.lora_scaling, torch, cuda)
        result["probe"] = probe_diff(lora, ref, torch)
        ok = ok and result["probe"]["n_missing"] == 0 and (result["probe"]["max_rel_diff"] or 0.0) <= a.tol
        ref.unload()
    lora.unload()
    result.update({"expect_modules": a.expect_modules, "tol": a.tol, "ok": ok})
    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
