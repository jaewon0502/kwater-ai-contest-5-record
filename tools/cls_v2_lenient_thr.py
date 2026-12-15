"""Thresholds fitted to the rev.94 (lenient) scoring on the 27B OOF: 02_검증/분류_v2_20261130/prereg_lenient_thr.md.

    KW_DATA_DIR=<data> python tools/cls_v2_lenient_thr.py [--json OUT]

① the shipped rule (per-code best_threshold per fold, foldmean of the other two folds; reproduces 52.19);
② the 4B Q18 rule with the lenient objective: on each other fold, coordinate ascent of the lenient macro F1 of the
full decision (at most 3 codes) from that fold's ① optimum, then foldmean; reading only: Sc, the same ascent with the
strict objective. Both scorings for each, paired photo bootstrap of ② − ①, the verdict, ②'s shipping thresholds
(foldmean over the three folds) and the count of label-negative cells with P > 0.85. Text records only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw.expa import probe  # noqa: E402
from kw.expb_q18 import coordinate_ascent, foldmean, lenient_truth, strict_fold_optimum  # noqa: E402
from kw.rt.codes import MAJOR_CODES  # noqa: E402
from tools.next27_compare import macro_f1_70  # noqa: E402

LENIENT_MIN, STRICT_MIN, HIGH_P = 0.5, -1.0, 0.85
N_BOOT, SEED = 2000, 0


def fitted(prob, y, fold, mode):
    """(n, 8) nested decisions with ascent thresholds (mode lenient | strict), per-fold optima, shipping thresholds."""
    folds = sorted(set(fold.tolist()))
    optima = []
    for j in folds:
        r = fold == j
        t, _score, _log = coordinate_ascent(prob[r], y[r], strict_fold_optimum(prob[r], y[r]), mode=mode)
        optima.append(t)
    optima = np.array(optima)
    nested, ship = foldmean(optima, folds)
    pred = np.zeros(prob.shape, dtype=bool)
    for i, k in enumerate(folds):
        r = fold == k
        pred[r] = probe.decide(prob[r], nested[i])
    return pred, optima, ship


def scores(y, pred):
    return {"strict": round(macro_f1_70(y, pred), 3), "lenient": round(macro_f1_70(lenient_truth(y, pred), pred), 3),
            "n_codes": int(pred.sum())}


def boot(y, a, b):
    rng = np.random.default_rng(SEED)
    ta, tb = lenient_truth(y, a), lenient_truth(y, b)
    s, l_ = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        s.append(macro_f1_70(y, a, i) - macro_f1_70(y, b, i))
        l_.append(macro_f1_70(ta, a, i) - macro_f1_70(tb, b, i))
    pct = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]  # noqa: E731
    return {"strict": pct(s), "lenient": pct(l_)}


def analyse(y, prob, fold, shipped_pred):
    lenient_pred, l_optima, l_ship = fitted(prob, y, fold, "lenient")
    sc_pred, _o, _s = fitted(prob, y, fold, "strict")
    one, two, sc = scores(y, shipped_pred), scores(y, lenient_pred), scores(y, sc_pred)
    diff = {m: round(two[m] - one[m], 3) for m in ("strict", "lenient")}
    ci = boot(y, lenient_pred, shipped_pred)
    ok = diff["lenient"] >= LENIENT_MIN and ci["lenient"][0] > 0 and diff["strict"] >= STRICT_MIN
    neg_high = (prob > HIGH_P) & ~y.astype(bool)
    return {
        "rule": f"lenient ②−① >= +{LENIENT_MIN} with bootstrap 2.5% > 0, and strict ②−① >= {STRICT_MIN}",
        "verdict": "candidate" if ok else "keep_current",
        "one_shipped": one, "two_lenient_fit": two, "reading_Sc_strict_ascent": sc,
        "diff_two_minus_one": diff, "boot_two_minus_one": ci,
        "two_shipping_thresholds": {c: round(float(t), 6) for c, t in zip(MAJOR_CODES, l_ship)},
        "two_fold_optima": [{c: round(float(t), 6) for c, t in zip(MAJOR_CODES, row)} for row in l_optima],
        "label_negative_p_over_0_85": {"total": int(neg_high.sum()), "photos": int(neg_high.any(1).sum()),
                                       "per_code": dict(zip(MAJOR_CODES, neg_high.sum(0).astype(int).tolist()))},
        "lenient_assumption": ("multi-code photos accept every non-empty subset of their label codes and are scored "
                               "against the one overlapping the prediction most (else the first code); an approximation "
                               "of the organiser's alternative answer sets, which are not known"),
    }


def load():
    from kw.expa import run as expa
    from tools import cls_v2_band as band
    y, prob, pred, _thr, judge = band.load(band.OOF)
    ds = expa.load_dataset()
    fold = np.asarray(ds.folds["k3"])[np.isin(ds.folds["k3"], [0, 1, 2])]
    return y.astype(bool), prob, fold, pred.astype(bool), judge


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    y, prob, fold, pred, judge = load()
    report = analyse(y, prob, fold, pred)
    if abs(report["one_shipped"]["strict"] - judge) > 0.05:
        raise SystemExit(f"① {report['one_shipped']['strict']} does not reproduce judge27 {judge}")
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"VERDICT {report['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
