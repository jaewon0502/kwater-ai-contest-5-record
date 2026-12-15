"""B200 bundle training check (server/b200/run_all.sh "bench"): the first steps of the v2 fold-0 run trained on the
server (same recipe, seed and data as the A100 run) against the A100 step record server/b200/ref_v2f0_a100_steps.json.

    python tools/b200_bench_check.py --log JOB/private/out/train_v2_f0.log --ref server/b200/ref_v2f0_a100_steps.json
        [--steps 4] [--json OUT]

Pass: every compared step present and finite, |loss diff| <= 0.05, |decision_ce diff| <= 0.05 and grad_norm within
x0.8 .. x1.25 of the A100 value (bf16 kernels differ by GPU; a broken kernel gives NaN, a crash or a far-off loss).
Also prints seconds per step (steps 2..N; step 1 holds the Triton autotune) and the ratio to the A100's.
Exit 0 pass, 1 fail.
"""
import argparse
import json
import math
import sys
from pathlib import Path

LOSS_TOL, CE_TOL, GN_LO, GN_HI = 0.05, 0.05, 0.8, 1.25


def read_log(path):
    rows = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.startswith("train {"):
            try:
                r = json.loads(line[6:])
            except ValueError:
                continue
            if r.get("epoch") == 1:
                rows[r["step"]] = r
    return rows


def judge(log, ref, steps):
    ref_rows = {r["step"]: r for r in json.loads(Path(ref).read_text(encoding="utf-8"))["steps"]}
    got = read_log(log) if Path(log).is_file() else {}
    report = {"steps": [], "log": str(log)}
    ok = True
    for s in range(1, steps + 1):
        a, b = got.get(s), ref_rows[s]
        if a is None:
            report["steps"].append({"step": s, "ok": False, "why": "missing"})
            ok = False
            continue
        vals = [a.get(k) for k in ("loss", "decision_ce", "grad_norm")]
        finite = all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)
        row = {"step": s, "loss": a.get("loss"), "ref_loss": b["loss"], "decision_ce": a.get("decision_ce"),
               "ref_decision_ce": b["decision_ce"], "grad_norm": a.get("grad_norm"), "ref_grad_norm": b["grad_norm"],
               "seconds": a.get("seconds")}
        row["ok"] = finite and abs(a["loss"] - b["loss"]) <= LOSS_TOL and abs(a["decision_ce"] - b["decision_ce"]) <= CE_TOL \
            and GN_LO <= a["grad_norm"] / b["grad_norm"] <= GN_HI
        ok = ok and row["ok"]
        report["steps"].append(row)
    sec = [got[s]["seconds"] for s in range(2, steps + 1) if s in got]
    ref_sec = [ref_rows[s]["seconds"] for s in range(2, steps + 1)]
    if sec:
        report["seconds_per_step"] = round(sum(sec) / len(sec), 1)
        report["a100_seconds_per_step"] = round(sum(ref_sec) / len(ref_sec), 1)
        report["speed_vs_a100"] = round(report["a100_seconds_per_step"] / report["seconds_per_step"], 2)
    report["verdict"] = "pass" if ok else "fail"
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    report = judge(args.log, args.ref, args.steps)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"BENCH {report['verdict']}")
    return 0 if report["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
