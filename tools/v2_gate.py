"""Base v2 fold-0 judgement G-V2-F0 (02_검증/기반v2_20261201/prereg_base_v2_f0.md §2): the v2 fold-0 adapter (1024
tokens) against the per-photo mean of B0 and seed 2 (384 tokens), all measured in one L4 job, thresholds as
tools/distill_gate.py (band codes by inner CV inside fold 0, rare codes at the shipped fold-0 values). Harm checks only.

    python tools/v2_gate.py --b0 RAW --s2 RAW --cand RAW [--oof RAW] [--json OUT]

Pass: 8-code strict diff >= 0, lenient diff >= 0, no code below −0.5 point (70/8 × F1 difference). Invalid: a photo
missing in a record, or B0 here off the OOF raw by a mean |ΔP| above 0.01. Readings: macro AP×70 diff with a photo
bootstrap, fall AP / F1, fire and chemical recall / precision, cells changed, the candidate against B0 and seed 2 alone,
and the no-hazard view (planning session 12/02): per arm and for the shipped fold-0 decisions (oof27 raw at select.json
fold-0 thresholds), label no-hazard photos given a hazard, hazard photos given none, and the precision / recall of the
"no hazard" call.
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
from tools import distill_gate as dg  # noqa: E402
from tools import fold0_gate as fg  # noqa: E402

STRICT_MIN, LENIENT_MIN, CODE_MIN, N_BOOT = 0.0, 0.0, -0.5, 2000


def none_view(y, pred):
    """Photo-level no-hazard metrics of one decision matrix."""
    y_none, p_none = ~y.any(1), ~pred.any(1)
    tp = int((y_none & p_none).sum())
    return {"label_none": int(y_none.sum()), "label_none_given_hazard": int((y_none & ~p_none).sum()),
            "hazard_given_none": int((~y_none & p_none).sum()), "called_none": int(p_none.sum()),
            "none_precision": round(tp / max(int(p_none.sum()), 1), 3), "none_recall": round(tp / max(int(y_none.sum()), 1), 3)}


def judge(b0_raw, s2_raw, cand_raw, oof_raw=dg.OOF_F0):
    pb, ps, pc, po = (fg._probs(x) for x in (b0_raw, s2_raw, cand_raw, oof_raw))
    ids = sorted(po)
    missing = {n: len(set(ids) - set(p)) for n, p in (("b0", pb), ("s2", ps), ("cand", pc))}
    report = {"prereg": "02_검증/기반v2_20261201/prereg_base_v2_f0.md", "photos": len(ids), "missing": missing}
    if any(missing.values()):
        report["verdict"] = "invalid"
        return report
    b0, s2, cand, oof = (np.array([p[i] for i in ids]) for p in (pb, ps, pc, po))
    drift = float(np.abs(b0 - oof).mean())
    report["drift_b0_vs_oof"] = round(drift, 5)
    if drift > dg.DRIFT_MAX:
        report["verdict"] = "invalid"
        return report
    y = fg._truth(ids).astype(bool)
    parts = dg.inner_parts(ids)
    sel = json.loads(dg.SELECT.read_text(encoding="utf-8"))["nested"]["per_fold"]["0"]["thresholds"]
    rare = [sel[c] for c in MAJOR_CODES]
    arms = {"base_mean_b0_s2": (b0 + s2) / 2, "cand": cand, "b0": b0, "s2": s2}
    preds = {k: dg.decide(p, y, parts, rare) for k, p in arms.items()}
    res = {k: dg.scores(y, arms[k], preds[k]) for k in arms}
    c, b = res["cand"], res["base_mean_b0_s2"]
    points = {code: round(70.0 / 8 * float(c["f1"][j] - b["f1"][j]), 3) for j, code in enumerate(MAJOR_CODES)}
    d_strict, d_len = c["strict"] - b["strict"], c["lenient"] - b["lenient"]
    ok = d_strict >= STRICT_MIN and d_len >= LENIENT_MIN and min(points.values()) >= CODE_MIN
    ap = lambda p: fg.macro(y.astype(int), p)  # noqa: E731
    rng = np.random.default_rng(0)
    boots = []
    present = [j for j in range(8) if y[:, j].any()]
    for _ in range(N_BOOT):
        i = rng.integers(0, len(ids), len(ids))
        if all(y[i, j].any() for j in present):
            boots.append(fg.macro(y[i].astype(int), cand[i]) - fg.macro(y[i].astype(int), arms["base_mean_b0_s2"][i]))

    def rp(code, k):
        j = MAJOR_CODES.index(code)
        tp = int((y[:, j] & preds[k][:, j]).sum())
        return {"recall": round(tp / max(int(y[:, j].sum()), 1), 3), "precision": round(tp / max(int(preds[k][:, j].sum()), 1), 3)}

    report.update({
        "verdict": "pass" if ok else "fail",
        "strict_diff": round(d_strict, 3), "lenient_diff": round(d_len, 3), "code_points": points,
        "worst_code_points": min(points.values()),
        "reading_macro_ap70_diff": round(ap(cand) - ap(arms["base_mean_b0_s2"]), 3),
        "reading_macro_ap70_boot": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
        "reading_cells_changed": int((preds["cand"] != preds["base_mean_b0_s2"]).sum()),
        "reading_no_hazard": dict({k: none_view(y, preds[k]) for k in arms},
                                  shipped_fold0_oof27=none_view(y, _shipped(oof, sel))),
        "reading_fire_chem": {code: {k: rp(code, k) for k in ("base_mean_b0_s2", "cand")} for code in ("fire_explosion", "chemical_exposure")},
        "reading": {k: {"strict": round(v["strict"], 3), "lenient": round(v["lenient"], 3), "fall_ap": round(v["fall_ap"], 4),
                        "fall_f1": round(float(v["f1"][dg.FALL]), 4), "macro_ap70": round(ap(arms[k]), 3)} for k, v in res.items()},
    })
    return report


def _shipped(prob, sel):
    """The shipped fold-0 decisions: the OOF raw at the select.json fold-0 nested thresholds, at most 3 codes."""
    from kw.expa import probe
    return probe.decide(prob, np.array([sel[c] for c in MAJOR_CODES])).astype(bool)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--b0", type=Path, required=True)
    p.add_argument("--s2", type=Path, required=True)
    p.add_argument("--cand", type=Path, required=True)
    p.add_argument("--oof", type=Path, default=dg.OOF_F0)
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
