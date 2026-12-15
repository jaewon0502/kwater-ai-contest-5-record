"""Phase 2-0 of 03_계획/세션_프롬프트_20261130/3_분류_...: lenient (rev.94) score of the 27B OOF and the re-check band.

    KW_DATA_DIR=<data> python tools/cls_v2_band.py [--oof DIR] [--json OUT]

Pre-registered in 02_검증/분류_v2_20261130/prereg_2-0.md. Input: the 27B (4.00bpw + fold adapters) header-only OOF
records DIR/f{0,1,2}/hdr/raw.jsonl; decisions as the shipped 52.19 (tools/q21b_judge.nested_candidate: per fold,
thresholds = foldmean of the other two folds, at most 3 codes, no fusion).

* strict and lenient macro F1×70 of those decisions; lenient = kw.expb_q18.lenient_truth (the most lenient reading
  of the rev.94 multi-answer rule, as for 4B).
* the re-check band: d = min over the 8 codes of |logit P − logit threshold| (that photo's fold thresholds); band =
  d <= δ with δ the quantile giving 60 / 70 / 80 photos per 200. Ceiling (a): every code of a band photo set to the
  truth; ceiling (b): only the band photo's codes with distance <= δ set to the truth. Both strict and lenient.
* references: the plan's band (some code with 0.12 <= P <= 0.70, or no code decided) and the hazard photos decided
  with no code, each with ceiling (a).
Text records only; no photo is opened. Dev-only (not shipped).
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw.expb_q18 import lenient_truth  # noqa: E402
from kw.rt.codes import MAJOR_CODES  # noqa: E402
from tools.next27_compare import macro_f1_70  # noqa: E402

OOF = REPO.parent / "06_코드_big" / "dist" / "oof27" / "oof_raw"
PER_200 = (60, 70, 80)
PLAN_LO, PLAN_HI = 0.12, 0.70
EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def load(oof):
    """(y (n, 8) bool, prob (n, 8), pred (n, 8) bool, thr (n, 8) per-row fold thresholds, strict score of judge27)."""
    from kw.expa import run as expa
    from tools import q21b_judge as qj
    ds = expa.load_dataset()
    fold = ds.folds["k3"]
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(3):
            target = Path(tmp) / f"f{k}" / "hdr"
            target.mkdir(parents=True)
            (target / "raw.jsonl").write_bytes((Path(oof) / f"f{k}" / "hdr" / "raw.jsonl").read_bytes())
        prob, missing = qj.load_header(ds, fold, "f{fold}", "hdr", runs=tmp)
    if missing:
        raise SystemExit(f"머리줄 확률이 빠진 기록 {len(missing)}개")
    pred, per_fold = qj.nested_candidate(ds, prob, prob, fold, fixed_weight=0.0)
    judge_all = qj.scores_block(ds, pred)["all"]
    rows = np.flatnonzero(np.isin(fold, [0, 1, 2]))
    y_all = np.asarray(ds.y)
    major = [list(ds.codes).index(c) for c in MAJOR_CODES] if y_all.shape[1] != len(MAJOR_CODES) else list(range(8))
    thr = np.zeros((len(fold), len(MAJOR_CODES)))
    for k, info in per_fold.items():
        thr[fold == k] = [info["thresholds"][c] for c in MAJOR_CODES]
    pick = lambda a: np.asarray(a)[rows][:, :len(MAJOR_CODES)]  # noqa: E731
    return (y_all[rows][:, major].astype(bool), pick(prob), pick(pred).astype(bool), thr[rows], judge_all)


def score(y, pred):
    return {"strict": round(macro_f1_70(y, pred), 3), "lenient": round(macro_f1_70(lenient_truth(y, pred), pred), 3)}


def gain(y, pred, fixed):
    base, new = score(y, pred), score(y, fixed)
    return {m: round(new[m] - base[m], 3) for m in base}


def analyse(y, prob, pred, thr):
    n = len(y)
    dist = np.abs(logit(prob) - logit(thr))
    d = dist.min(1)
    out = {"n_photos": n, "scores": score(y, pred), "bands": {}}
    for per in PER_200:
        delta = float(np.quantile(d, per / 200))
        band = d <= delta
        fix_all = pred.copy()
        fix_all[band] = y[band]
        near = band[:, None] & (dist <= delta)
        fix_near = np.where(near, y, pred)
        out["bands"][str(per)] = {
            "delta_logit": round(delta, 4), "n": int(band.sum()), "per_200": round(200 * band.mean(), 1),
            "n_wrong_in_band": int((pred[band] != y[band]).any(1).sum()),
            "n_wrong_outside": int((pred[~band] != y[~band]).any(1).sum()),
            "ceiling_all_codes": gain(y, pred, fix_all), "ceiling_near_codes": gain(y, pred, fix_near)}
    plan = ((prob >= PLAN_LO) & (prob <= PLAN_HI)).any(1) | ~pred.any(1)
    fix = pred.copy()
    fix[plan] = y[plan]
    out["plan_band"] = {"rule": f"some code {PLAN_LO} <= P <= {PLAN_HI}, or no code decided",
                        "n": int(plan.sum()), "per_200": round(200 * plan.mean(), 1), "ceiling_all_codes": gain(y, pred, fix)}
    miss = ~pred.any(1) & y.any(1)
    fix = pred.copy()
    fix[miss] = y[miss]
    out["no_code_hazard_photos"] = {"n": int(miss.sum()), "ceiling_all_codes": gain(y, pred, fix)}
    out["label_code_counts"] = {str(k): int((y.sum(1) == k).sum()) for k in range(4)}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--oof", type=Path, default=OOF)
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    y, prob, pred, thr, judge_all = load(args.oof)
    report = analyse(y, prob, pred, thr)
    report["judge27_strict_all"] = judge_all
    if abs(report["scores"]["strict"] - judge_all) > 0.05:
        raise SystemExit(f"엄격 점수 {report['scores']['strict']} 가 judge27 {judge_all} 와 다릅니다")
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
