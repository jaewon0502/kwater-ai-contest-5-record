"""B200 bundle kernel check (server/b200/run_all.sh "smoke"): the fla chunk_gated_delta_rule that Qwen3.5's Gated
DeltaNet layers call, forward and backward at the 27B shapes (48 value heads, head dim 128, l2norm in the kernel),
against transformers' own float32 torch fallback (torch_chunk_gated_delta_rule), several sequence lengths and
repeats (a Triton race on Blackwell shows up as a repeat that differs). Also a bf16 matmul on every visible GPU.

    python tools/b200_kernel_check.py [--json OUT] [--lengths 512,1408,2112] [--repeats 3]

Exit 0 = every comparison finite and within tolerance; 1 = a NaN / inf, a mismatch or a kernel error (the reason is
printed and written to --json); 2 = fla not importable (run_all.sh then uses the torch fallback rung).
Research behind it (12/02): torch 2.11 pins triton 3.6.0, below fla's Blackwell minimum 3.7.1; reported B200 failures
are NaN / misaligned address in the Qwen3.5 GDN backward and NaN in kkt_solve from about 1024 blocks (T >= ~1365 at
48 heads), so the lengths straddle that.
"""
import argparse
import json
import sys
import time
import traceback

OUT_RTOL, GRAD_RTOL = 2e-2, 5e-2       # relative L2 error vs the float32 reference (bf16 inputs; fla tests use ~1e-2)
HEADS, DIM = 48, 128                   # Qwen3.8-27B: linear_num_value_heads 48, linear_{key,value}_head_dim 128


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def inputs(torch, T, seed, device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    def r(*shape):
        return torch.randn(*shape, generator=g)
    q = r(1, T, HEADS, DIM).to(device, torch.bfloat16)
    k = r(1, T, HEADS, DIM).to(device, torch.bfloat16)
    v = r(1, T, HEADS, DIM).to(device, torch.bfloat16)
    gate = torch.nn.functional.logsigmoid(r(1, T, HEADS)).to(device, torch.float32)        # log decay <= 0
    beta = torch.sigmoid(r(1, T, HEADS)).to(device, torch.bfloat16)
    do = r(1, T, HEADS, DIM).to(device, torch.bfloat16)
    return [x.requires_grad_(True) for x in (q, k, v, gate, beta)], do


def run(fn, xs, do):
    for x in xs:
        x.grad = None
    o, _ = fn(*xs, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)
    o.backward(do.to(o.dtype))
    return o.detach(), [x.grad.detach().clone() for x in xs]


def check(lengths, repeats):
    import torch
    report = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpus": [], "cases": []}
    try:
        import triton
        report["triton"] = triton.__version__
    except Exception as exc:  # noqa: BLE001
        report["triton"] = f"not importable: {exc!r}"[:200]
    for i in range(torch.cuda.device_count()):
        a = torch.randn(4096, 4096, device=f"cuda:{i}", dtype=torch.bfloat16)
        m = float((a @ a).float().abs().mean())
        report["gpus"].append({"index": i, "name": torch.cuda.get_device_name(i),
                               "capability": list(torch.cuda.get_device_capability(i)), "matmul_ok": m == m and m > 0})
    if not report["gpus"] or not all(g["matmul_ok"] for g in report["gpus"]):
        report["verdict"] = "fail"
        report["reason"] = "no GPU or a bf16 matmul gave NaN / zero"
        return report, 1
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        import fla
        report["fla"] = getattr(fla, "__version__", "?")
    except Exception as exc:  # noqa: BLE001
        report.update(verdict="no_fla", reason=f"fla not importable: {exc!r}"[:300])
        return report, 2
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
    ok = True
    for T in lengths:
        xs, do = inputs(torch, T, 1000 + T, "cuda")
        ref_xs = [x.detach().float().requires_grad_(True) for x in xs]
        ref_o, ref_g = run(torch_chunk_gated_delta_rule, ref_xs, do.float())
        for rep in range(repeats):
            case = {"T": T, "repeat": rep, "blocks": HEADS * -(-T // 64)}
            t = time.perf_counter()
            try:
                o, grads = run(chunk_gated_delta_rule, xs, do)
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                case.update(ok=False, error=traceback.format_exc(limit=3)[-600:])
                report["cases"].append(case)
                ok = False
                continue
            finite = bool(torch.isfinite(o).all()) and all(bool(torch.isfinite(g).all()) for g in grads)
            case.update(seconds=round(time.perf_counter() - t, 3), finite=finite, out_rel=round(rel(o, ref_o), 5),
                        grad_rel={n: round(rel(g, rg), 5) for n, g, rg in zip(("q", "k", "v", "g", "beta"), grads, ref_g)})
            case["ok"] = finite and case["out_rel"] <= OUT_RTOL and max(case["grad_rel"].values()) <= GRAD_RTOL
            ok = ok and case["ok"]
            report["cases"].append(case)
        del xs, ref_xs, ref_o, ref_g
        torch.cuda.empty_cache()
    report["verdict"] = "pass" if ok else "fail"
    if not ok:
        report["reason"] = "fla gated delta rule NaN / error / off the float32 reference (see cases)"
    return report, 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json")
    ap.add_argument("--lengths", default="512,1408,2112")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(argv)
    try:
        report, rc = check([int(x) for x in args.lengths.split(",")], args.repeats)
    except Exception:  # noqa: BLE001
        report, rc = {"verdict": "fail", "reason": traceback.format_exc(limit=4)[-800:]}, 1
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    print(f"KERNEL {report['verdict']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
