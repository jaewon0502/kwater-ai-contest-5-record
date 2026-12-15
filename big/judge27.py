"""27B on EXL3: quantization loss against the bf16 reference, and the header thresholds out of fold (branch big-exl3).

    KW_DATA_DIR=../06_코드/data python -m big.judge27 loss --ref dist/big27/out/val_e3_hdr/raw.jsonl \
        --run e3=dist/l4_measure/out/val_f0_e3_exl3/raw.jsonl --run e3yn=dist/l4_measure/out/val_f0_e3_exl3yn/raw.jsonl
    KW_DATA_DIR=../06_코드/data python -m big.judge27 select --raw 0=F0.jsonl --raw 1=F1.jsonl --raw 2=F2.jsonl \
        --out dist/oof27/select.json

loss (03_계획/양자화_로직.md 4절): per candidate, macro AP×70 and the five-code AP×70 (tools/q21_judge.py, same
photos and truth), the loss against the reference, and the decision cells that differ from the reference
(348 photos × 8 codes) at the v1b thresholds and at 0.5, plus the largest |ΔP(Y)|.
select: the shipped thresholds = foldmean over the three folds of the EXL3 out-of-fold P(Y) (no fusion), and the
nested estimate of the score with them: tools/q21b_judge.py's functions (inner_score, thresholds_from), weight 0.
Dev-only (not shipped). Reads text records only, never photos.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw.rt.codes import MAJOR_CODES  # noqa: E402

V1B = REPO / "colab" / "v1" / "v1b.json"


def _probs(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            hp = r.get("header_probs")
            out[r["image_id"]] = ([float(hp[c]) for c in MAJOR_CODES]
                                  if isinstance(hp, dict) and all(isinstance(hp.get(c), (int, float)) for c in MAJOR_CODES)
                                  else None)
    return out


def cmd_loss(args):
    from tools import q21_judge
    runs = {"ref": args.ref, **dict(x.split("=", 1) for x in args.run)}
    # AP through the tool's own CLI path (same photos, truth and sklearn call as the fold-0 comparisons)
    argv = ["ap"] + sum((["--run", f"{k}={v}"] for k, v in runs.items()), []) + ["--baseline", "ref",
            "--folds-file", str(args.folds_file), "--idmap", str(args.idmap), "--truth", str(args.truth),
            "--json", str(args.json_ap)]
    q21_judge.main(argv)
    table = json.loads(Path(args.json_ap).read_text(encoding="utf-8"))["runs"]
    thr = json.loads(V1B.read_text(encoding="utf-8"))["config"]["normal"]["header_thresholds"]
    t = np.array([thr[c] for c in MAJOR_CODES])
    ref = _probs(args.ref)
    ids = sorted(i for i, p in ref.items() if p is not None)
    pr = np.array([ref[i] for i in ids])
    report = {}
    for label, raw in runs.items():
        if label == "ref":
            continue
        cand = _probs(raw)
        missing = [i for i in ids if cand.get(i) is None]
        pc = np.array([cand.get(i) or [0.0] * len(MAJOR_CODES) for i in ids])
        report[label] = {
            "macro_ap70": table[label]["macro_ap70"], "loss_vs_ref": round(table["ref"]["macro_ap70"] - table[label]["macro_ap70"], 3),
            "five_ap70": round(table[label]["five_ap70"], 3),
            "flips_v1b_thresholds": int(((pr >= t) != (pc >= t)).sum()),
            "flips_0.5": int(((pr >= 0.5) != (pc >= 0.5)).sum()),
            "cells": int(pr.size), "max_abs_dp": round(float(np.abs(pr - pc).max()), 4),
            "mean_abs_dp": round(float(np.abs(pr - pc).mean()), 5), "missing_header_probs": len(missing)}
    report["ref_macro_ap70"] = table["ref"]["macro_ap70"]
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for label, r in report.items():
        if isinstance(r, dict):
            print(f"{label:>10}: AP×70 {r['macro_ap70']:.2f} (손실 {r['loss_vs_ref']:+.2f}) · 다섯 코드 {r['five_ap70']} · "
                  f"뒤집힌 칸 {r['flips_v1b_thresholds']}/{r['cells']} (v1b 임계값), {r['flips_0.5']} (0.5) · "
                  f"|ΔP| 최대 {r['max_abs_dp']} 평균 {r['mean_abs_dp']}")
    return 0


def cmd_select(args):
    from kw.expa import run as expa
    from tools import q21b_judge as qj
    ds = expa.load_dataset()
    fold = ds.folds["k3"]
    staging = Path(args.out).parent / "oof_raw"
    for spec in args.raw:
        k, path = spec.split("=", 1)
        target = staging / f"f{k}" / "hdr"
        target.mkdir(parents=True, exist_ok=True)
        (target / "raw.jsonl").write_bytes(Path(path).read_bytes())
    prob, missing = qj.load_header(ds, fold, "f{fold}", "hdr", runs=staging)
    pred, per_fold = qj.nested_candidate(ds, prob, prob, fold, fixed_weight=0.0)
    thr = qj.thresholds_from(prob, ds.y, fold, list(qj.FOLDS))
    shipped = {c: round(float(x), 6) for c, x in zip(MAJOR_CODES, thr)}
    report = {"inputs": dict(x.split("=", 1) for x in args.raw), "missing_header_probs": missing,
              "nested": {"scores": qj.scores_block(ds, pred), "per_fold": per_fold},
              "header_thresholds": shipped,
              "rule": "foldmean over folds 0-2 of the EXL3 out-of-fold P(Y) (kw.expa.probe), no fusion, at most 3 codes"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    s = report["nested"]["scores"]
    print(f"중첩 OOF: all {s['all']:.2f} · core {s['core']:.2f} · core_main {s['core_main']:.2f}")
    print("내보낼 임계값:", json.dumps(shipped, ensure_ascii=False))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="27B EXL3: quantization loss and thresholds")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("loss")
    a.add_argument("--ref", required=True)
    a.add_argument("--run", action="append", default=[], metavar="LABEL=RAW")
    a.add_argument("--folds-file", type=Path, default=REPO / "splits" / "folds_v1_k3_seed42.json")
    a.add_argument("--idmap", type=Path, required=True)
    a.add_argument("--truth", type=Path, required=True)
    a.add_argument("--json-ap", type=Path, default=Path("dist/loss_ap.json"))
    a.add_argument("--out", type=Path, default=Path("dist/loss27.json"))
    s = sub.add_parser("select")
    s.add_argument("--raw", action="append", required=True, metavar="FOLD=RAW")
    s.add_argument("--out", type=Path, default=Path("dist/oof27/select.json"))
    args = p.parse_args(argv)
    return cmd_loss(args) if args.cmd == "loss" else cmd_select(args)


if __name__ == "__main__":
    sys.exit(main())
