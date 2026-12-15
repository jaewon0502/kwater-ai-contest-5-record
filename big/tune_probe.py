"""Fill / check (written 11/30 from the source, not yet run on a GPU) the ExLlamaV3 1.6.7 coop GEMM autotune cache for every key this model uses,
in one fresh process, without the generator. GPU, about 1-2 minutes on an L4 (estimate).

    cd SUB && VENV/bin/python -I .../tune_probe.py --root SUB --out OUT [--seed FILE] [--adapter adapter]

* Sets the LoRA safe-path switches exactly as big/exl3gen.py:336-339 does, loads the text model, runs
  big.exl3gen.unfuse_for_lora (so the q/k/v, gate/up and qkv/z projections run as single linears, as in the
  scored runs), then calls one module of every distinct (in, out, K) EXL3 shape through Linear.forward at
  rows 1..16, 17, 24, 32, 33, 40, 48, 49, 64, 100, 144 and out dtypes fp16 and fp32. That reaches every
  gemm_autotune_hash bucket (exl3_gemm.cu:79: 2/4/8/16, then 32/48/64 up to the 144-row reconstruct
  threshold, modules/quant/exl3.py:10,137-141).
* EXLLAMAV3_TUNE_CACHE points at OUT/coop_autotune_v1.bin (coop_autotune.cu:83-93). With --seed, that file
  starts as a copy of FILE; the record count before and after says whether any key had to be tuned live.
* Also records ext.hgemm_f16acc_status(0) (hgemm_f16acc.cu:399-423, 573-576): the once-per-process
  fp16-accumulate probe for the >144-row reconstruct GEMM.
Writes OUT/probe.json. Run it in 3 fresh processes with no seed and diff the files with tune_diff.py.
"""
import argparse
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

ROWS = list(range(1, 17)) + [17, 24, 32, 33, 40, 48, 49, 64, 100, 144]


def records(path):
    try:
        data = Path(path).read_bytes()
    except OSError:
        return 0
    if data[:8] != b"EX3ATUNE":
        return 0
    size = struct.unpack_from("<I", data, 12)[0]
    return (len(data) - 16) // size


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="assembled submission folder (model/, big/, kw/)")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", default="", help="tune file to start from (copied)")
    p.add_argument("--adapter", default="", help="adapter folder under root (optional; keys do not depend on it)")
    args = p.parse_args(argv)
    root, out = Path(args.root).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tune = out / "coop_autotune_v1.bin"
    if tune.exists():
        tune.unlink()
    if args.seed:
        shutil.copyfile(args.seed, tune)
    os.environ["EXLLAMAV3_TUNE_CACHE"] = str(tune)
    for key in ("EXL3_BC_ATTN", "EXL3_BC_GDN", "EXL3_QKV_SLICE"):
        os.environ[key] = "0"
    sys.path.insert(0, str(root))
    started = time.time()
    import torch
    from exllamav3 import Config, Model
    from exllamav3.ext import exllamav3_ext as ext
    from big.exl3gen import unfuse_for_lora
    config = Config.from_directory(str(root / "model"))
    model = Model.from_config(config)
    model.load()
    load_sec = time.time() - started
    if args.adapter:
        from exllamav3.model.lora import LoRA
        LoRA.from_directory(model, str(root / args.adapter), lora_scaling=1.0)
    unfused = unfuse_for_lora(model)
    before = records(tune)

    shapes = {}
    for module in model:
        inner = getattr(module, "inner", None)
        if getattr(inner, "quant_type", None) != "exl3":
            continue
        key = (int(module.in_features), int(module.out_features), int(getattr(inner, "K", 0)))
        shapes.setdefault(key, module)
    calls, t0 = 0, time.time()
    with torch.inference_mode():
        for (k, n, K), module in sorted(shapes.items()):
            for rows in ROWS:
                x = (torch.randn(1, rows, k, device=module.device, dtype=torch.half) * 0.05).contiguous()
                for dtype in (torch.half, torch.float):
                    module.forward(x, {}, dtype)
                    calls += 1
        torch.cuda.synchronize()
        f16acc = int(ext.hgemm_f16acc_status(0))
        # Rough margin of that probe (threshold 1.5 at hgemm_f16acc.cu:421): cuBLAS (fp32 accumulate) time over
        # the fp16-accumulate kernel's time on a prefill-sized GEMM. Far from 1.5 = the per-process pick is stable.
        ratio = None
        try:
            a = torch.randn(1024, 5120, device="cuda", dtype=torch.half)
            b = torch.randn(5120, 17408, device="cuda", dtype=torch.half)
            c = torch.empty(1024, 17408, device="cuda", dtype=torch.half)
            def timed(fn, reps=20):
                fn(a, b, c); torch.cuda.synchronize()
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(reps):
                    fn(a, b, c)
                e.record(); torch.cuda.synchronize()
                return s.elapsed_time(e) / reps
            ratio = round(timed(ext.hgemm) / timed(ext.hgemm_f16acc), 3)
        except Exception as exc:          # binding signature differs: leave it out
            ratio = f"n/a: {type(exc).__name__}: {exc}"[:160]
    result = {"load_sec": round(load_sec, 1), "tune_sec": round(time.time() - t0, 1), "calls": calls,
              "cublas_over_f16acc_time": ratio,
              "shapes": {f"{k}x{n}K{K}": m.key for (k, n, K), m in sorted(shapes.items())},
              "unfused": unfused, "records_before": before, "records_after": records(tune),
              "hgemm_f16acc_status": f16acc, "device": torch.cuda.get_device_name(0),
              "sms": torch.cuda.get_device_properties(0).multi_processor_count}
    (out / "probe.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1:])
