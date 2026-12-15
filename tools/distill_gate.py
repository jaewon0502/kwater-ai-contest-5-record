"""Fold-0 judgement of the fall_height distillation (02_검증/증류_추락_20261201/prereg_distill_fall.md §2), on EXL3
header-only fold-0 raws measured in one L4 job: the candidate against the per-photo mean of B0 and seed 2. Dev-only.

    python tools/distill_gate.py --b0 RAW --s2 RAW --cand RAW [--oof RAW] [--json OUT]

Thresholds (both arms alike): band codes (fall, slip, struck, other) by a 5-fold inner cross-validation inside fold 0
over idmap group_id (groups sorted, shuffled with numpy seed 0, cut into 5 near-equal parts; each part decided with the
logit mean of the best thresholds of the other four parts); the rare codes keep the shipped fold-0 nested thresholds
(oof27 select.json per_fold 0); at most 3 codes per photo.
Pass: fall AP × 70/8 diff >= +0.25 and fall strict F1 diff >= 0, with 8-code strict diff >= 0, lenient diff >= 0 and no
other code below −0.5 point (70/8 × F1 difference). Invalid: a photo missing in a record, or B0 here differing from the
OOF raw by a mean |ΔP| above 0.01.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw import paths  # noqa: E402
from kw.rt.codes import MAJOR_CODES  # noqa: E402
from tools import fold0_gate as fg  # noqa: E402

BAND = ("fall_height", "slip_trip", "struck_by_lifting", "other")
FALL_AP_MIN, FALL_F1_MIN, MACRO_MIN, LENIENT_MIN, OTHER_MIN = 0.25, 0.0, 0.0, 0.0, -0.5
INNER, SEED, DRIFT_MAX, N_BOOT, CLIP = 5, 0, 0.01, 2000, 1e-6
OOF_F0 = REPO.parent / "06_코드_big" / "dist" / "oof27" / "oof_raw" / "f0" / "hdr" / "raw.jsonl"
SELECT = REPO.parent / "06_코드_big" / "dist" / "oof27" / "select.json"
FALL = MAJOR_CODES.index("fall_height")


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), CLIP, 1 - CLIP)
    return np.log(p) - np.log1p(-p)


def inner_parts(ids):
    """5 near-equal parts of fold 0 by group_id (sorted groups, numpy seed 0 shuffle)."""
    group = {}
    with open(paths.VAL_DIR / "idmap.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            group[r["image_id"]] = r["group_id"]
    groups = sorted({group[i] for i in ids})
    order = np.random.default_rng(SEED).permutation(len(groups))
    part_of = {groups[g]: n % INNER for n, g in enumerate(order)}
    return np.array([part_of[group[i]] for i in ids])


def decide(prob, y, parts, rare_thr):
    """(n, 8) decisions: band codes by the inner CV, rare codes at the shipped fold-0 thresholds."""
    from kw.expa import probe
    pred = np.zeros(prob.shape, dtype=bool)
    for j in range(INNER):
        test = parts == j
        thr = np.array(rare_thr, dtype=np.float64)
        for c, code in enumerate(MAJOR_CODES):
            if code not in BAND:
                continue
            opt = []
            for o in range(INNER):
                if o == j:
                    continue
                t, _ = probe.best_threshold(prob[parts == o, c], y[parts == o, c])
                opt.append(1.0 if t is None else t)
            thr[c] = 1.0 / (1.0 + np.exp(-np.mean(_logit(opt))))
        pred[test] = probe.decide(prob[test], thr)
    return pred


def scores(y, prob, pred):
    from sklearn.metrics import average_precision_score
    f1 = fg_f1(y, pred)
    from kw.expb_q18 import lenient_truth
    return {"fall_ap": float(average_precision_score(y[:, FALL], prob[:, FALL])), "f1": f1,
            "strict": 70.0 * float(f1.mean()), "lenient": 70.0 * float(fg_f1(lenient_truth(y, pred), pred).mean()),
            "fall_fp": int((pred[:, FALL] & ~y[:, FALL]).sum()), "fall_fn": int((~pred[:, FALL] & y[:, FALL]).sum()),
            "mean_p_fall_label_negative": float(prob[~y[:, FALL], FALL].mean())}


def fg_f1(y, pred):
    tp = (pred & y).sum(0)
    den = 2 * tp + (pred & ~y).sum(0) + (~pred & y).sum(0)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


def judge(b0_raw, s2_raw, cand_raw, oof_raw=OOF_F0):
    pb, ps, pc, po = (fg._probs(x) for x in (b0_raw, s2_raw, cand_raw, oof_raw))
    ids = sorted(po)
    missing = {n: len(set(ids) - set(p)) for n, p in (("b0", pb), ("s2", ps), ("cand", pc))}
    report = {"prereg": "02_검증/증류_추락_20261201/prereg_distill_fall.md", "photos": len(ids), "missing": missing}
    if any(missing.values()):
        report["verdict"] = "invalid"
        return report
    b0, s2, cand, oof = (np.array([p[i] for i in ids]) for p in (pb, ps, pc, po))
    drift = float(np.abs(b0 - oof).mean())
    report["drift_b0_vs_oof"] = round(drift, 5)
    if drift > DRIFT_MAX:
        report["verdict"] = "invalid"
        return report
    y = fg._truth(ids).astype(bool)
    parts = inner_parts(ids)
    sel = json.loads(SELECT.read_text(encoding="utf-8"))["nested"]["per_fold"]["0"]["thresholds"]
    rare = [sel[c] for c in MAJOR_CODES]
    base = (b0 + s2) / 2
    arms = {"base_mean_b0_s2": base, "cand": cand, "b0": b0, "s2": s2}
    res = {k: scores(y, p, decide(p, y, parts, rare)) for k, p in arms.items()}
    c, b = res["cand"], res["base_mean_b0_s2"]
    d_ap = 70.0 / 8 * (c["fall_ap"] - b["fall_ap"])
    d_f1 = float(c["f1"][FALL] - b["f1"][FALL])
    others = {code: round(70.0 / 8 * float(c["f1"][j] - b["f1"][j]), 3) for j, code in enumerate(MAJOR_CODES) if j != FALL}
    ok = (d_ap >= FALL_AP_MIN and d_f1 >= FALL_F1_MIN and c["strict"] - b["strict"] >= MACRO_MIN
          and c["lenient"] - b["lenient"] >= LENIENT_MIN and min(others.values()) >= OTHER_MIN)
    rng = np.random.default_rng(SEED)
    from sklearn.metrics import average_precision_score
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(ids), len(ids))
        if y[i, FALL].any():
            boots.append(70.0 / 8 * (average_precision_score(y[i, FALL], cand[i, FALL]) - average_precision_score(y[i, FALL], base[i, FALL])))
    report.update({
        "verdict": "pass" if ok else "fail",
        "fall_ap_points_diff": round(d_ap, 4), "fall_f1_diff": round(d_f1, 4),
        "strict_diff": round(c["strict"] - b["strict"], 3), "lenient_diff": round(c["lenient"] - b["lenient"], 3),
        "other_code_points": others,
        "reading": {k: {"fall_ap": round(v["fall_ap"], 4), "fall_f1": round(float(v["f1"][FALL]), 4), "strict": round(v["strict"], 3),
                        "lenient": round(v["lenient"], 3), "fall_fp": v["fall_fp"], "fall_fn": v["fall_fn"],
                        "mean_p_fall_label_negative": round(v["mean_p_fall_label_negative"], 4)} for k, v in res.items()},
        "reading_fall_ap_points_boot": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
    })
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--b0", type=Path, required=True)
    p.add_argument("--s2", type=Path, required=True)
    p.add_argument("--cand", type=Path, required=True)
    p.add_argument("--oof", type=Path, default=OOF_F0)
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    report = judge(args.b0, args.s2, args.cand, args.oof)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"VERDICT {report['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
