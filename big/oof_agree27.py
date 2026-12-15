"""Do the header P(Y) of a new OOF run agree with the header-only OOF the thresholds were chosen on? (stop rule)

colab/session_b2ev27.sh runs it after each fold of the full-answer OOF (the evidence for session C's text pass).
Byte identity cannot hold (docs/27B_A4_실행기.md): the old run timed GEMM kernels per process on the HF scoring image
and wrote its own header, the new one ships the P1 pick file on a Colab L4 and forces the header at the shipped
thresholds. What the rule catches is a wrong adapter, a wrong fold or a broken setup. Written before the run
(11/30 night, sent to the planner): stop when the mean |ΔP| over the cells both runs have is above 0.05, or when the
cells whose decision at the shipped thresholds differs exceed 10% of 8 × photos. Smaller differences are recorded.

    python big/oof_agree27.py --run NEW/raw.jsonl --ref OLD/raw.jsonl --thresholds thresholds.json --out agree.json

Exit 0 = agree, 3 = stop (also when fewer than 90% of the reference photos have header P(Y) in the new run).
Prints and writes numbers only.
"""
import argparse
import json
import sys
from pathlib import Path

MAX_MEAN_DP = 0.05
MAX_FLIP_SHARE = 0.10
MIN_COVERAGE = 0.90


def read_probs(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if line.strip():
            row = json.loads(line)
            if isinstance(row.get("header_probs"), dict):
                out[row.get("image_id")] = row["header_probs"]
    return out


def agreement(run, ref, thresholds):
    """Counts over photos of `ref`: cells compared, mean |ΔP|, max |ΔP|, flipped decisions, and the verdict."""
    codes = sorted(thresholds)
    cells = flips = 0
    total = worst = 0.0
    photos = 0
    for image_id, old in ref.items():
        new = run.get(image_id)
        if new is None:
            continue
        photos += 1
        for code in codes:
            a, b = new.get(code), old.get(code)
            if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
                continue
            cells += 1
            d = abs(float(a) - float(b))
            total += d
            worst = max(worst, d)
            flips += (float(a) >= thresholds[code]) != (float(b) >= thresholds[code])
    mean = total / cells if cells else None
    coverage = photos / len(ref) if ref else 0.0
    limit = MAX_FLIP_SHARE * len(codes) * photos
    stop = (coverage < MIN_COVERAGE or mean is None or mean > MAX_MEAN_DP or flips > limit)
    return {"photos_ref": len(ref), "photos_compared": photos, "coverage": round(coverage, 4), "cells": cells,
            "mean_abs_dp": None if mean is None else round(mean, 6), "max_abs_dp": round(worst, 6),
            "flips": flips, "flip_limit": round(limit, 1), "flip_share": round(flips / (len(codes) * photos), 5) if photos else None,
            "rule": {"max_mean_abs_dp": MAX_MEAN_DP, "max_flip_share": MAX_FLIP_SHARE, "min_coverage": MIN_COVERAGE},
            "verdict": "stop" if stop else "agree"}


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--thresholds", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    th = json.loads(a.thresholds.read_text(encoding="utf-8"))
    th = th.get("header_thresholds", th)
    res = agreement(read_probs(a.run), read_probs(a.ref), {c: float(v) for c, v in th.items()})
    a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("photos_compared", "mean_abs_dp", "flips", "flip_limit", "verdict")}))
    return 0 if res["verdict"] == "agree" else 3


if __name__ == "__main__":
    sys.exit(main())
