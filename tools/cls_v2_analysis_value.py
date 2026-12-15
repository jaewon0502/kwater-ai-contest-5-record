"""Free check before the analysis-only fold-0 run (02_검증/분류_v2_20261130/prereg_C5b_analysis_value.md): does the
teacher's analysis text carry hazard information beyond what the 27B OOF probabilities already have?

    KW_DATA_DIR=<data> python tools/cls_v2_analysis_value.py --analysis <bundle>/analysis.jsonl [--json OUT]

L = per-code logistic regression on the 27B OOF logit only; S = the same plus the analysis text (char_wb 2-4 TF-IDF,
min_df 2, at most 20,000 features) and the number of region boxes. Both nested over folds_v1_k3_seed42 (fit on two
folds, predict the third), pooled, 8-code macro AP x70. GATE: S - L >= +0.5 -> run the fold-0 job. Reading only: a
paired photo bootstrap of S - L, text-only T, the prevalence baseline, length / null / box statistics.
Never prints analysis text; reads text records only. Dev-only (not shipped).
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

GATE = 0.5
C, MAX_FEATURES, NGRAM, MIN_DF, MAX_ITER = 1.0, 20000, (2, 4), 2, 2000
N_BOOT, SEED, EPS = 2000, 0, 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def _ap(y, p):
    from sklearn.metrics import average_precision_score
    return [float(average_precision_score(y[:, j], p[:, j])) if y[:, j].any() else None for j in range(y.shape[1])]


def macro70(y, p):
    v = [a for a in _ap(y, p) if a is not None]
    return 70.0 * float(np.mean(v)) if v else float("nan")


def nested(texts, boxes, logits, y, fold, use_logit=True, use_text=True):
    """(n, 8) out-of-fold P from per-code logistic regressions, fit on the other two folds each time."""
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    out = np.zeros(y.shape)
    for k in sorted(set(fold.tolist())):
        tr, te = fold != k, fold == k
        parts_tr, parts_te = [], []
        if use_text:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=NGRAM, min_df=MIN_DF, max_features=MAX_FEATURES,
                                  sublinear_tf=True)
            parts_tr.append(vec.fit_transform([texts[i] for i in np.flatnonzero(tr)]))
            parts_te.append(vec.transform([texts[i] for i in np.flatnonzero(te)]))
            parts_tr.append(sparse.csr_matrix(boxes[tr][:, None]))
            parts_te.append(sparse.csr_matrix(boxes[te][:, None]))
        for j in range(y.shape[1]):
            x_tr, x_te = list(parts_tr), list(parts_te)
            if use_logit:
                x_tr.append(sparse.csr_matrix(logits[tr][:, [j]]))
                x_te.append(sparse.csr_matrix(logits[te][:, [j]]))
            a, b = sparse.hstack(x_tr).tocsr(), sparse.hstack(x_te).tocsr()
            if not y[tr, j].any() or y[tr, j].all():
                out[te, j] = float(y[tr, j].mean())
                continue
            model = LogisticRegression(C=C, solver="lbfgs", max_iter=MAX_ITER)
            model.fit(a, y[tr, j])
            out[te, j] = model.predict_proba(b)[:, 1]
    return out


def evaluate(texts, boxes, probs27, y, fold):
    logits = _logit(probs27)
    p_l = nested(texts, boxes, logits, y, fold, use_logit=True, use_text=False)
    p_s = nested(texts, boxes, logits, y, fold, use_logit=True, use_text=True)
    p_t = nested(texts, boxes, logits, y, fold, use_logit=False, use_text=True)
    prev = np.tile(y.mean(0), (len(y), 1))
    s, l_ = macro70(y, p_s), macro70(y, p_l)
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        diffs.append(macro70(y[i], p_s[i]) - macro70(y[i], p_l[i]))
    return {"rule": f"S − L >= +{GATE} macro AP×70 (nested, pooled) → run fold 0",
            "verdict": "run" if s - l_ >= GATE else "skip",
            "L_27b_only": round(l_, 3), "S_27b_plus_text": round(s, 3), "diff": round(s - l_, 3),
            "boot_diff": [round(float(np.nanpercentile(diffs, 2.5)), 3), round(float(np.nanpercentile(diffs, 97.5)), 3)],
            "reading": {"T_text_only": round(macro70(y, p_t), 3), "prevalence_baseline": round(macro70(y, prev), 3),
                        "b27_raw_probs": round(macro70(y, probs27), 3)}}


def stats(texts, boxes, null, y):
    hz = y.any(1)
    lens = np.array([len(t) for t in texts])
    q = lambda v: [int(np.percentile(v, p)) for p in (10, 50, 90)] if len(v) else []  # noqa: E731
    return {"n": int(len(texts)), "null": {"hazard": int(null[hz].sum()), "no_hazard": int(null[~hz].sum())},
            "length_p10_p50_p90": {"hazard": q(lens[hz & ~null]), "no_hazard": q(lens[~hz & ~null])},
            "with_region_box": {"hazard": round(float((boxes[hz] > 0).mean()), 3),
                                "no_hazard": round(float((boxes[~hz] > 0).mean()), 3)}}


def load(analysis_path):
    from kw.expa import run as expa
    from tools import cls_v2_band as band
    y8, prob, _pred, _thr, _judge = band.load(band.OOF)
    ds = expa.load_dataset()
    rows = np.flatnonzero(np.isin(ds.folds["k3"], [0, 1, 2]))
    image_ids = [ds.image_ids[i] for i in rows]
    fold = np.asarray(ds.folds["k3"])[rows]
    recs = {}
    for line in Path(analysis_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["image_id"]] = r
    keep = [i for i, im in enumerate(image_ids) if im in recs]       # 1,044 training rows of the 1,045 OOF photos
    texts = [recs[image_ids[i]].get("analysis") or "" for i in keep]
    null = np.array([recs[image_ids[i]].get("analysis") is None for i in keep])
    boxes = np.array([sum(1 for b in (recs[image_ids[i]].get("boxes") or recs[image_ids[i]].get("hazard_boxes") or [])
                          if not isinstance(b, dict) or b.get("kind") == "hazard_area") for i in keep], dtype=float)
    return texts, boxes, null, prob[keep], y8[keep].astype(int), fold[keep]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--analysis", type=Path, required=True, help="analysis.jsonl (bundle) or analysis_train.jsonl (build)")
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    texts, boxes, null, probs, y, fold = load(args.analysis)
    report = evaluate(texts, boxes, probs, y, fold)
    report["stats"] = stats(texts, boxes, null, y.astype(bool))
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"VERDICT {report['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
