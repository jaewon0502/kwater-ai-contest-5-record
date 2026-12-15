"""실험 A, step 2: per-code L2 logistic probe on standardised features, nested thresholds, scoring helpers.

    .venv/bin/python -m kw.expa.run        # the usual entry point; this module is the library behind it

Dev-only (not shipped), but the first section is numpy-only on purpose: the scoring image has no
scikit-learn, so a submission applies the exported .npz with apply_probe() / decide() as written here.
scikit-learn is imported inside the fitting functions only.

Protocol (01_리서치/12, 03_계획/리서치_판단 #13-#15):
  * features are standardised with the training rows of each fit and divided by sqrt(dim), so that the
    C grid means the same thing for every encoder;
  * one L2 logistic regression per code; C and the class weighting (none or sqrt(neg/pos)) are chosen by
    grouped inner cross-validation on pooled average precision inside the training folds;
  * thresholds for the fold being scored come from out-of-fold predictions of the OTHER folds only
    (nested_thresholds). The same-data thresholds are computed too and always labelled optimistic;
  * at most 3 codes per photo: when more pass, the 3 with the largest probability/threshold ratio stay
    (threshold floored at 1e-9, the rule of kw.rt.header.threshold_codes).
"""

import json
import math

import numpy as np

from kw.rt.codes import ALL_CODES, MAJOR_CODES
from kw.rt.header import RATIO_FLOOR

CODES = tuple(MAJOR_CODES)                 # the 8 codes the probe predicts, in official order
MAX_CODES = 3
C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
WEIGHTINGS = ("none", "sqrt")
INNER_FOLDS = 3
STD_FLOOR = 1e-6
THRESHOLD_METHODS = ("foldmean", "pooled")
PRIMARY_THRESHOLDS = "foldmean"            # Fan & Lin (2007) algorithm 1: mean of the per-fold optima


# ============================================================================= numpy-only (inference side)

def standardise(features, model):
    """(x - mean) / std with the model's training statistics, float64."""
    return (np.asarray(features, dtype=np.float64) - model["mean"]) / model["std"]


def apply_probe(features, model):
    """Per-code probabilities, shape (n, len(model['codes'])). numpy only."""
    logits = standardise(features, model) @ model["W"].T + model["b"]
    return 1.0 / (1.0 + np.exp(-logits))


def decide(probs, thresholds, max_codes=MAX_CODES):
    """Boolean matrix of predicted codes: p >= threshold, at most `max_codes` per photo (largest
    p / max(threshold, RATIO_FLOOR), ties in column order). The ranking is the one
    kw.rt.header.threshold_codes applies at run time; the floor keeps a threshold of 0 from giving
    infinite or NaN ratios."""
    probs = np.asarray(probs, dtype=np.float64)
    thresholds = np.broadcast_to(np.asarray(thresholds, dtype=np.float64), probs.shape)
    chosen = probs >= thresholds
    for row in np.flatnonzero(chosen.sum(1) > max_codes):
        ratio = np.where(chosen[row], probs[row] / np.maximum(thresholds[row], RATIO_FLOOR), -np.inf)
        keep = np.argsort(-ratio, kind="stable")[:max_codes]
        chosen[row] = False
        chosen[row, keep] = True
    return chosen


def save_model(path, model):
    """Write W, b, mean, std, thresholds, codes and a JSON `info` string as one .npz."""
    np.savez(path, W=model["W"], b=model["b"], mean=model["mean"], std=model["std"],
             thresholds=model["thresholds"], codes=np.array(model["codes"]),
             info=np.array(json.dumps({k: v for k, v in model.items()
                                       if k not in ("W", "b", "mean", "std", "thresholds", "codes")},
                                      ensure_ascii=False, sort_keys=True)))


def load_model(path):
    with np.load(path, allow_pickle=False) as data:
        model = {name: data[name].astype(np.float64) for name in ("W", "b", "mean", "std", "thresholds")}
        model["codes"] = tuple(str(c) for c in data["codes"])
        model.update(json.loads(str(data["info"])))
    return model


# ============================================================================= thresholds

def _logit(p):
    p = min(max(float(p), 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def best_threshold(prob, y):
    """Threshold with the highest F1 on (prob, y) -> (threshold, f1), or (None, 0.0) without a positive.

    Candidates are the midpoints between neighbouring distinct probabilities; among equally good ones
    the middle candidate is taken, so the choice does not lean high or low.
    """
    prob = np.asarray(prob, dtype=np.float64)
    y = np.asarray(y, dtype=bool)
    n_pos = int(y.sum())
    if n_pos == 0:
        return None, 0.0
    order = np.argsort(-prob, kind="stable")
    p_sorted, y_sorted = prob[order], y[order]
    tp = np.cumsum(y_sorted)
    predicted = np.arange(1, len(prob) + 1)
    last_of_value = np.r_[p_sorted[1:] != p_sorted[:-1], True]      # a cut can only fall between distinct values
    f1 = 2 * tp / (predicted + n_pos)
    f1 = np.where(last_of_value, f1, -1.0)
    best = f1.max()
    winners = np.flatnonzero(f1 >= best - 1e-12)
    pick = winners[(len(winners) - 1) // 2]
    upper = p_sorted[pick]
    lower = p_sorted[pick + 1] if pick + 1 < len(prob) else 0.0
    return float((upper + lower) / 2), float(best)


def _fold_mean_threshold(prob, y, fold, folds):
    """Mean, in logit space, of the best threshold of each fold in `folds` (folds without a positive are skipped)."""
    logits = []
    for j in folds:
        rows = fold == j
        t, _ = best_threshold(prob[rows], y[rows])
        if t is not None:
            logits.append(_logit(t))
    return _sigmoid(sum(logits) / len(logits)) if logits else 1.0


def nested_thresholds(prob, y, fold, method=PRIMARY_THRESHOLDS):
    """thresholds[k, c] to use when fold k is scored; computed from the rows of the other folds only.

    method "foldmean": mean of the per-fold optimal thresholds of the other folds.
    method "pooled":   the optimal threshold on the pooled rows of the other folds.
    """
    if method not in THRESHOLD_METHODS:
        raise ValueError(f"unknown threshold method {method!r}")
    fold = np.asarray(fold)
    folds = sorted(set(fold.tolist()))
    out = np.ones((len(folds), prob.shape[1]))
    for index, k in enumerate(folds):
        others = [j for j in folds if j != k]
        for c in range(prob.shape[1]):
            if method == "foldmean":
                out[index, c] = _fold_mean_threshold(prob[:, c], y[:, c], fold, others)
            else:
                t, _ = best_threshold(prob[fold != k, c], y[fold != k, c])
                out[index, c] = 1.0 if t is None else t
    return out


def per_row_thresholds(thresholds, fold):
    """Expand thresholds[k, c] to one row per photo."""
    fold = np.asarray(fold)
    folds = sorted(set(fold.tolist()))
    index = np.array([folds.index(f) for f in fold.tolist()])
    return thresholds[index]


def same_data_thresholds(prob, y):
    """OPTIMISTIC: the best threshold per code on the very rows that are then scored."""
    out = np.ones(prob.shape[1])
    for c in range(prob.shape[1]):
        t, _ = best_threshold(prob[:, c], y[:, c])
        out[c] = 1.0 if t is None else t
    return out


def final_thresholds(prob, y, fold):
    """Thresholds to ship: mean over ALL folds of the per-fold optimum (Fan & Lin algorithm 1)."""
    fold = np.asarray(fold)
    folds = sorted(set(fold.tolist()))
    return np.array([_fold_mean_threshold(prob[:, c], y[:, c], fold, folds) for c in range(prob.shape[1])])


# ============================================================================= fitting (scikit-learn, dev only)

def fit_scaler(x):
    """mean and effective std (per-dimension std times sqrt(dim)) of the training rows."""
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(0)
    std = x.std(0)
    std = np.where(std < STD_FLOOR * max(1.0, float(np.abs(mean).max())), 1.0, std)
    return mean, std * math.sqrt(x.shape[1])


def reduce_to_row_space(z):
    """Exact change of basis for L2-penalised linear models when dim > n: z = (z @ basis) @ basis.T on the row space."""
    if z.shape[1] <= z.shape[0]:
        return z, None
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    basis = vt.T
    return z @ basis, basis


def _class_weight(weighting, y):
    if weighting == "none":
        return None
    n_pos = int(y.sum())
    return {0: 1.0, 1: math.sqrt((len(y) - n_pos) / max(n_pos, 1))}


def logreg(c, weighting, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=c, class_weight=_class_weight(weighting, y), solver="lbfgs", max_iter=2000, tol=1e-6)


def _average_precision(y, score):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, score)) if y.any() else float("nan")


def _inner_folds(y, groups, seed):
    """Grouped inner folds, stratified on this code. Falls back to fewer folds when positives are scarce."""
    from sklearn.model_selection import StratifiedGroupKFold
    n_pos_groups = len(set(np.asarray(groups)[y].tolist()))
    n_splits = min(INNER_FOLDS, n_pos_groups)
    if n_splits < 2:
        return None
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y.astype(int), groups))


def _fit_code(z, y, groups, seed, grid, weightings):
    """Choose (C, weighting) by pooled inner-OOF average precision, refit on all rows.

    Returns dict(w, b, C, weighting, inner_ap, inner_prob, table, not_converged). Ties go to the stronger
    regularisation, then to no class weighting (the grid is walked in that order and only a strictly
    better AP replaces the incumbent).
    """
    inner = _inner_folds(y, groups, seed)
    table, best, not_converged = [], None, 0
    for weighting in weightings:
        for c in grid:
            if inner is None:
                table.append((c, weighting, float("nan")))
                continue
            pooled = np.full(len(y), np.nan)
            for train, held in inner:
                if not y[train].any():                 # nothing to learn from; these rows stay out of the AP
                    continue
                clf = logreg(c, weighting, y[train]).fit(z[train], y[train])
                not_converged += int(clf.n_iter_[0] >= clf.max_iter)
                pooled[held] = clf.predict_proba(z[held])[:, 1]
            seen = ~np.isnan(pooled)
            ap = _average_precision(y[seen], pooled[seen])
            table.append((c, weighting, ap))
            if best is None or ap > best[2] + 1e-12:
                best = (c, weighting, ap, pooled)
    if best is None:                                   # too few positive groups to cross-validate
        best = (grid[len(grid) // 2], weightings[0], float("nan"), np.full(len(y), np.nan))
    c, weighting, ap, inner_prob = best
    clf = logreg(c, weighting, y).fit(z, y)
    not_converged += int(clf.n_iter_[0] >= clf.max_iter)
    return {"w": clf.coef_[0].copy(), "b": float(clf.intercept_[0]), "C": c, "weighting": weighting,
            "inner_ap": ap, "inner_prob": inner_prob, "table": table, "not_converged": not_converged}


def fit_probe(x, y, groups, seed=42, grid=C_GRID, weightings=WEIGHTINGS, codes=CODES, n_jobs=1):
    """Fit the 8 per-code classifiers on (x, y). Returns a model dict usable by apply_probe().

    The dict also carries `chosen` (per-code C, weighting, inner AP), `inner_prob` (inner-OOF probabilities
    of the training rows under the chosen setting) and `not_converged`. `thresholds` is left at 0.5.
    """
    from joblib import Parallel, delayed
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=bool)
    groups = np.asarray(groups)
    mean, std = fit_scaler(x)
    z = (x - mean) / std
    reduced, basis = reduce_to_row_space(z)
    fits = Parallel(n_jobs=n_jobs)(
        delayed(_fit_code)(reduced, y[:, j], groups, seed + j, tuple(grid), tuple(weightings)) for j in range(len(codes)))
    weights = np.stack([f["w"] for f in fits])
    if basis is not None:
        weights = weights @ basis.T
    return {
        "W": weights, "b": np.array([f["b"] for f in fits]), "mean": mean, "std": std,
        "thresholds": np.full(len(codes), 0.5), "codes": tuple(codes),
        "chosen": [{"code": code, "C": f["C"], "weighting": f["weighting"],
                    "inner_ap": None if math.isnan(f["inner_ap"]) else round(f["inner_ap"], 4)}
                   for code, f in zip(codes, fits)],
        "inner_prob": np.stack([f["inner_prob"] for f in fits], axis=1),
        "not_converged": int(sum(f["not_converged"] for f in fits)),
    }


def cross_fit(x, y, fold, groups, seed=42, n_jobs=1, grid=C_GRID, weightings=WEIGHTINGS):
    """Out-of-fold probabilities: every photo is predicted by the model that never saw its fold.

    Returns dict(prob (n, 8), models {fold: model}, inner_thresholds (K, 8), chosen, not_converged).
    inner_thresholds[k] is chosen on the inner-OOF probabilities of the training rows of fold k's model,
    i.e. a fully nested alternative to nested_thresholds().
    """
    x = np.asarray(x)
    y = np.asarray(y, dtype=bool)
    fold = np.asarray(fold)
    groups = np.asarray(groups)
    folds = sorted(set(fold.tolist()))
    prob = np.full(y.shape, np.nan)
    models, chosen, inner_thr, not_converged = {}, {}, [], 0
    for k in folds:
        train, held = fold != k, fold == k
        model = fit_probe(x[train], y[train], groups[train], seed=seed + 1000 * k, grid=grid,
                          weightings=weightings, n_jobs=n_jobs)
        prob[held] = apply_probe(x[held], model)
        row = []
        for c in range(y.shape[1]):
            inner = model["inner_prob"][:, c]
            ok = ~np.isnan(inner)
            t, _ = best_threshold(inner[ok], y[train][ok, c]) if ok.any() else (None, 0.0)
            row.append(1.0 if t is None else t)
        inner_thr.append(row)
        chosen[k] = model["chosen"]
        not_converged += model["not_converged"]
        models[k] = {name: model[name] for name in ("W", "b", "mean", "std", "thresholds", "codes")}
    return {"prob": prob, "models": models, "inner_thresholds": np.array(inner_thr), "chosen": chosen,
            "not_converged": not_converged}


def apply_fold_models(x, fold, models):
    """Apply each fold's model to the rows of that fold (e.g. the same photos from another image source)."""
    fold = np.asarray(fold)
    prob = np.full((len(fold), len(CODES)), np.nan)
    for k, model in models.items():
        rows = fold == k
        prob[rows] = apply_probe(np.asarray(x)[rows], model)
    return prob


# ============================================================================= calibration and fusion

def raw_logit(prob):
    prob = np.clip(np.asarray(prob, dtype=np.float64), 1e-9, 1 - 1e-9)
    return np.log(prob / (1 - prob))


def platt_fit(prob, y):
    """Per-code sigmoid calibration on the logit: returns (slope, intercept), each of shape (n_codes,)."""
    from sklearn.linear_model import LogisticRegression
    logits = raw_logit(prob)
    slope, intercept = np.ones(prob.shape[1]), np.zeros(prob.shape[1])
    for c in range(prob.shape[1]):
        if 0 < y[:, c].sum() < len(y):
            clf = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000).fit(logits[:, c:c + 1], y[:, c])
            slope[c], intercept[c] = clf.coef_[0, 0], clf.intercept_[0]
    return slope, intercept


def fuse_mean(probs):
    """Late fusion without any fitted parameter: the plain mean of the encoders' probabilities."""
    return np.mean([np.asarray(p, dtype=np.float64) for p in probs], axis=0)


def fuse_platt_nested(probs, y, fold, method=PRIMARY_THRESHOLDS):
    """Late fusion by the mean of Platt-calibrated log-odds, nested: for the fold being scored the
    calibration maps and the thresholds both come from the other folds, and that one set of maps is
    applied to every row the thresholds are read from. (Calibrating each fold with its own map and then
    borrowing thresholds across folds mixes scales and costs several points.)

    Returns (pred (n, 8) boolean, fused (n, 8) probabilities of each row under its own fold's maps).
    """
    fold = np.asarray(fold)
    y = np.asarray(y, dtype=bool)
    folds = sorted(set(fold.tolist()))
    pred = np.zeros(y.shape, dtype=bool)
    fused = np.zeros(y.shape)
    for k in folds:
        train = fold != k
        mean_logit = np.zeros(y.shape)
        for prob in probs:
            slope, intercept = platt_fit(np.asarray(prob)[train], y[train])
            mean_logit += (raw_logit(prob) * slope + intercept) / len(probs)
        calibrated = 1.0 / (1.0 + np.exp(-mean_logit))
        others = [j for j in folds if j != k]
        thresholds = np.ones(y.shape[1])
        for c in range(y.shape[1]):
            if method == "foldmean":
                thresholds[c] = _fold_mean_threshold(calibrated[:, c], y[:, c], fold, others)
            else:
                t, _ = best_threshold(calibrated[train, c], y[train, c])
                thresholds[c] = 1.0 if t is None else t
        rows = fold == k
        pred[rows] = decide(calibrated[rows], thresholds)
        fused[rows] = calibrated[rows]
    return pred, fused


# ============================================================================= scoring

def codes_of(matrix, codes=CODES):
    """Boolean matrix -> list of code lists, one per row."""
    return [[code for code, flag in zip(codes, row) if flag] for row in np.asarray(matrix, dtype=bool)]


def to_all_codes(matrix, codes=CODES):
    """Widen an (n, 8) matrix over `codes` to (n, 11) over ALL_CODES."""
    out = np.zeros((len(matrix), len(ALL_CODES)), dtype=bool)
    for j, code in enumerate(codes):
        out[:, ALL_CODES.index(code)] = np.asarray(matrix)[:, j]
    return out


def fast_scores(truth, pred, weights=None):
    """rule_score and major8_score of kw.scoring, vectorised over bootstrap weight rows.

    truth, pred: (n, 11) boolean over ALL_CODES. weights: (B, n) non-negative multiplicities, or None
    for a single unweighted score. Returns dict(rule_score, major8_score, f1 (B, 11) with NaN for codes
    that occur in neither truth nor prediction). tests/test_expa.py checks this against kw.scoring.
    """
    truth = np.asarray(truth, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    w = np.ones((1, len(truth))) if weights is None else np.atleast_2d(np.asarray(weights, dtype=np.float64))
    tp = w @ (truth * pred)
    fp = w @ ((1 - truth) * pred)
    fn = w @ (truth * (1 - pred))
    denominator = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(denominator > 0, 2 * tp / denominator, np.nan)
    major = np.array([code in MAJOR_CODES for code in ALL_CODES])

    def macro(values):
        used = ~np.isnan(values)
        count = used.sum(1)
        return np.where(count > 0, np.nansum(values, axis=1) / np.maximum(count, 1), 0.0) * 70.0

    out = {"rule_score": macro(f1), "major8_score": macro(f1[:, major]), "f1": f1}
    if weights is None:
        out = {"rule_score": float(out["rule_score"][0]), "major8_score": float(out["major8_score"][0]), "f1": f1[0]}
    return out


def group_bootstrap_weights(groups, n_boot=2000, seed=20261127):
    """(n_boot, n) multiplicities from resampling whole groups with replacement."""
    groups = np.asarray(groups)
    names, index = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(names), size=(n_boot, len(names)))
    counts = np.zeros((n_boot, len(names)))
    for b in range(n_boot):
        counts[b] = np.bincount(draws[b], minlength=len(names))
    return counts[:, index]


def interval(values, level=0.95):
    low, high = np.percentile(values, [50 * (1 - level), 100 - 50 * (1 - level)])
    return float(low), float(high)
