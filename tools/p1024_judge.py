"""Inference-only 1024 visual tokens, 3-fold G-INF judgement (02_검증/머리줄1024_3fold_20261201/prereg_p1024_3fold.md):
the P1024 header-only EXL3 records of the three folds against the 52.19 OOF raws, nested thresholds refitted with the
shipped rule (tools/e1_tiles_judge.Base / gate). Dev-only; text records only.

    python tools/p1024_judge.py --cand 0=RAW --cand 1=RAW --cand 2=RAW [--control RAW ...] [--json OUT]

--control: 384-token full views measured in the same job as a candidate record (>= 50 photos, mean |ΔP| against the
OOF raw <= 0.01 each), e.g. the probe's val_p384 for fold 0 and the E1 job's controls.jsonl for folds 1 and 2.
Readings (not judged): fire and chemical recall / precision at the nested thresholds, overall and on photos downscaled
more than 2x (W·H > 4·393,216); fall AP inside / outside that group; per-fold macro AP×70; the selective arm (P1024 on
the downscaled group only); the ev27 re-run control.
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
from tools import e1_tiles_judge as e  # noqa: E402

READ_CODES = ("fire_explosion", "chemical_exposure")


def load_cand(base, raws):
    recs = {}
    for k, path in raws.items():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                hp = r.get("header_probs") or {}
                if all(isinstance(hp.get(c), (int, float)) for c in MAJOR_CODES):
                    recs[r["image_id"]] = [float(hp[c]) for c in MAJOR_CODES]
    missing = [i for i in base.ids if i not in recs]
    return (np.array([recs[i] for i in base.ids]) if not missing else None), missing


def rp(y, pred, rows, j):
    y, pred = y[rows, j], pred[rows, j]
    tp = int((y & pred).sum())
    return {"recall": round(tp / max(int(y.sum()), 1), 3), "precision": round(tp / max(int(pred.sum()), 1), 3),
            "positives": int(y.sum()), "tp": tp}


def judge(cand_raws, controls=()):
    base = e.Base()
    cand, missing = load_cand(base, cand_raws)
    ctrl = [dict(e.control_check(base, c), file=str(c)) for c in controls]
    report = {"prereg": "02_검증/머리줄1024_3fold_20261201/prereg_p1024_3fold.md", "n_missing": len(missing),
              "missing": missing[:20], "controls": ctrl}
    if missing or not all(c["ok"] for c in ctrl):
        report["verdict"] = "invalid"
        return report
    main, pred = e.gate(base, cand)
    report.update(main)
    small = (base.wh[:, 0] * base.wh[:, 1]) > 4 * e.BUDGET_PX
    groups = {"all": np.ones(len(base.ids), dtype=bool), "downscaled_gt2x": small, "rest": ~small}
    y = base.y
    report["reading_d6"] = {code: {g: {"base": rp(y, base.pred, m, MAJOR_CODES.index(code)),
                                       "cand": rp(y, pred, m, MAJOR_CODES.index(code))} for g, m in groups.items()}
                            for code in READ_CODES}
    from sklearn.metrics import average_precision_score
    f = MAJOR_CODES.index("fall_height")
    report["reading_fall_ap"] = {g: {"base": round(float(average_precision_score(y[m, f], base.prob[m, f])), 4),
                                     "cand": round(float(average_precision_score(y[m, f], cand[m, f])), 4)}
                                 for g, m in groups.items() if g != "all" and y[m, f].any()}
    report["reading_macro_ap70_per_fold"] = {str(k): {"base": round(e.ap70(y[base.fold == k], base.prob[base.fold == k]), 3),
                                                      "cand": round(e.ap70(y[base.fold == k], cand[base.fold == k]), 3)}
                                             for k in (0, 1, 2)}
    sel = base.prob.copy()
    sel[small] = cand[small]
    s, _ = e.gate(base, sel, n_boot=500, with_photo_boot=False)
    report["exploratory_selective_1024"] = {"strict_diff": s["strict"]["diff"], "lenient_diff": s["lenient"]["diff"],
                                            "worst_code": s["worst_code_points"], "verdict_if_primary": s["verdict"]}
    report["reading_ev27_control"] = e.ev27_control(base)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cand", action="append", required=True, metavar="FOLD=RAW")
    p.add_argument("--control", action="append", default=[], type=Path)
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    raws = dict(x.split("=", 1) for x in args.cand)
    if sorted(raws) != ["0", "1", "2"]:
        raise SystemExit("--cand 는 fold 0, 1, 2 를 하나씩 받아야 합니다")
    report = judge(raws, args.control)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "thresholds"}, ensure_ascii=False, indent=1)[:5000])
    print(f"VERDICT {report['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
