"""Tests for 실험 A (kw.expa): numpy apply == scikit-learn, nested thresholds, leak checks, scorer parity.

    .venv/bin/python -m pytest tests/test_expa.py -q

Synthetic data only: no photo and no cached embedding is needed.
"""

import subprocess
import sys

import numpy as np
import pytest

from kw import scoring
from kw.expa import probe
from kw.paths import REPO
from kw.rt.codes import ALL_CODES, MAJOR_CODES

GRID = (0.1, 1.0, 10.0)


def synthetic(n=150, dim=24, seed=0, n_groups=60):
    """Features with a planted linear signal per code, plus groups and 3 group-disjoint folds."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim)) * rng.uniform(0.5, 30.0, size=dim) + rng.normal(size=dim) * 10
    direction = rng.normal(size=(len(probe.CODES), dim))
    score = ((x - x.mean(0)) / x.std(0)) @ direction.T + rng.normal(size=(n, len(probe.CODES))) * 2.0
    y = score > np.quantile(score, 0.75, axis=0)
    groups = np.array([f"g{i:03d}" for i in rng.integers(0, n_groups, size=n)])
    fold = np.array([int(g[1:]) % 3 for g in groups])
    return x, y, groups, fold


@pytest.mark.parametrize("dim", [24, 400])          # 400 > n exercises the row-space reduction
def test_numpy_apply_equals_sklearn(dim):
    from sklearn.linear_model import LogisticRegression
    x, y, groups, _ = synthetic(dim=dim)
    model = probe.fit_probe(x, y, groups, seed=1, grid=GRID)
    z = (x - model["mean"]) / model["std"]
    ours = probe.apply_probe(x, model)
    assert ours.shape == y.shape and np.isfinite(ours).all()
    for j, chosen in enumerate(model["chosen"]):
        # 1) exact: an sklearn estimator carrying the exported weights predicts what numpy predicts
        clf = LogisticRegression()
        clf.classes_ = np.array([False, True])
        clf.coef_, clf.intercept_ = model["W"][j:j + 1], model["b"][j:j + 1]
        np.testing.assert_allclose(ours[:, j], clf.predict_proba(z)[:, 1], rtol=0, atol=1e-12)
        # 2) independent refit in the full feature space with the chosen setting lands on the same optimum
        refit = probe.logreg(chosen["C"], chosen["weighting"], y[:, j]).fit(z, y[:, j])
        np.testing.assert_allclose(ours[:, j], refit.predict_proba(z)[:, 1], rtol=0, atol=2e-3)


def test_numpy_side_runs_without_sklearn(tmp_path):
    x, y, groups, _ = synthetic()
    model = probe.fit_probe(x, y, groups, seed=1, grid=GRID)
    model["thresholds"] = np.linspace(0.2, 0.6, len(probe.CODES))
    path = tmp_path / "probe.npz"
    keep = {k: model[k] for k in ("W", "b", "mean", "std", "thresholds", "codes")}
    keep["inputs"] = [["enc", "feat"]]
    probe.save_model(path, keep)
    np.save(tmp_path / "x.npy", x)
    expected = probe.decide(probe.apply_probe(x, model), model["thresholds"])
    code = (
        "import sys, numpy as np\n"
        "sys.modules['sklearn'] = None; sys.modules['joblib'] = None; sys.modules['scipy'] = None\n"
        "from kw.expa import probe\n"
        f"m = probe.load_model(r'{path}')\n"
        f"x = np.load(r'{tmp_path / 'x.npy'}')\n"
        "out = probe.decide(probe.apply_probe(x, m), m['thresholds'])\n"
        f"np.save(r'{tmp_path / 'out.npy'}', out)\n"
        "assert m['inputs'] == [['enc', 'feat']] and m['codes'] == probe.CODES\n")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=REPO, env=_env())
    assert (np.load(tmp_path / "out.npy") == expected).all()


def _env():
    import os
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def test_best_threshold_known_cases():
    t, f1 = probe.best_threshold([0.9, 0.8, 0.3, 0.2], [1, 1, 0, 0])
    assert f1 == 1.0 and 0.3 < t < 0.8 and t == pytest.approx(0.55)
    t, f1 = probe.best_threshold([0.9, 0.6, 0.6, 0.1], [1, 0, 1, 0])        # a tie cannot be split
    assert f1 == pytest.approx(0.8) and 0.1 < t < 0.6
    assert probe.best_threshold([0.4, 0.2], [0, 0]) == (None, 0.0)
    prob = np.array([0.7, 0.2, 0.9, 0.4])
    y = np.array([True, False, True, True])
    t, f1 = probe.best_threshold(prob, y)
    predicted = prob >= t
    assert f1 == pytest.approx(2 * (predicted & y).sum() / (predicted.sum() + y.sum()))


@pytest.mark.parametrize("method", probe.THRESHOLD_METHODS)
def test_nested_thresholds_never_use_the_scored_fold(method):
    rng = np.random.default_rng(3)
    n = 240
    fold = rng.integers(0, 3, size=n)
    y = rng.random((n, len(probe.CODES))) < 0.3
    prob = np.clip(0.25 * y + rng.random((n, len(probe.CODES))) * 0.75, 0, 1)
    base = probe.nested_thresholds(prob, y, fold, method)
    assert base.shape == (3, len(probe.CODES)) and ((base > 0) & (base < 1)).all()
    for k in range(3):
        prob2, y2 = prob.copy(), y.copy()
        rows = fold == k
        prob2[rows] = rng.random((rows.sum(), prob.shape[1]))       # scramble everything about the scored fold
        y2[rows] = ~y[rows]
        changed = probe.nested_thresholds(prob2, y2, fold, method)
        np.testing.assert_array_equal(changed[k], base[k])           # its own thresholds do not move ...
        assert not np.array_equal(changed, base)                     # ... while the other folds' thresholds do
    rows_thr = probe.per_row_thresholds(base, fold)
    for k in range(3):
        assert (rows_thr[fold == k] == base[k]).all()
    assert not np.array_equal(probe.same_data_thresholds(prob, y), base[0])


def test_cross_fit_predicts_each_fold_with_a_model_that_never_saw_it():
    x, y, groups, fold = synthetic(n=180)
    base = probe.cross_fit(x, y, fold, groups, seed=5, grid=GRID)
    assert not np.isnan(base["prob"]).any() and base["inner_thresholds"].shape == (3, len(probe.CODES))
    y2 = y.copy()
    y2[fold == 1] = ~y[fold == 1]                                    # change only the labels of fold 1
    other = probe.cross_fit(x, y2, fold, groups, seed=5, grid=GRID)
    np.testing.assert_allclose(other["prob"][fold == 1], base["prob"][fold == 1], atol=1e-12)
    assert np.abs(other["prob"][fold != 1] - base["prob"][fold != 1]).max() > 1e-3
    np.testing.assert_allclose(other["inner_thresholds"][1], base["inner_thresholds"][1], atol=1e-12)
    again = probe.apply_fold_models(x, fold, base["models"])
    np.testing.assert_allclose(again, base["prob"], atol=1e-12)


def test_decide_keeps_at_most_three_by_ratio():
    thresholds = np.array([0.5, 0.1, 0.2, 0.4, 0.3, 0.5, 0.5, 0.5])
    probs = np.array([[0.6, 0.5, 0.3, 0.9, 0.31, 0.1, 0.2, 0.3],      # five pass; ratios 1.2, 5, 1.5, 2.25, 1.03
                      [0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
                      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    out = probe.decide(probs, thresholds)
    assert out[0].tolist() == [False, True, True, True, False, False, False, False]
    assert out[1].tolist() == [True, False, False, False, False, False, False, True]      # p == threshold passes
    assert not out[2].any() and (out.sum(1) <= probe.MAX_CODES).all()


def test_decide_floors_a_zero_threshold():
    # every code passes on threshold 0; the ratio is p / 1e-9 (no inf or 0/0), so the largest p stay
    probs = np.array([[0.1, 0.0, 0.8, 0.3, 0.0, 0.7, 0.2, 0.6]])
    with np.errstate(all="raise"):
        out = probe.decide(probs, np.zeros(8))
    assert out[0].tolist() == [False, False, True, False, False, True, False, True]
    # a zero threshold with p = 1e-12 no longer outranks codes sitting at p = threshold
    out = probe.decide(np.array([[1e-12, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0]]), np.array([0.0] + [0.5] * 7))
    assert out[0].tolist() == [False, True, True, True, False, False, False, False]


def test_fast_scores_equal_kw_scoring():
    rng = np.random.default_rng(11)
    n = 90
    truth = rng.random((n, len(ALL_CODES))) < 0.15
    truth[:, ALL_CODES.index("thermal_weather")] = False                 # a code absent from truth and prediction
    pred8 = rng.random((n, len(MAJOR_CODES))) < 0.15
    pred = probe.to_all_codes(pred8)
    ids = [f"{i:032x}" for i in range(n)]
    as_sets = lambda m: {i: [c for c, flag in zip(ALL_CODES, row) if flag] for i, row in zip(ids, m)}
    report = scoring.score_code_sets(as_sets(truth), as_sets(pred))
    fast = probe.fast_scores(truth, pred)
    assert fast["rule_score"] == pytest.approx(report["rule_score"], abs=1e-9)
    assert fast["major8_score"] == pytest.approx(report["major8_score"], abs=1e-9)
    for j, code in enumerate(ALL_CODES):
        expected = report["per_code"][code]["f1"]
        assert (np.isnan(fast["f1"][j]) and expected is None) or fast["f1"][j] == pytest.approx(expected)
    # weighted rows == the scorer on a data set in which photos are repeated that many times
    groups = np.array([f"g{i % 25}" for i in range(n)])
    weights = probe.group_bootstrap_weights(groups, n_boot=5, seed=1)
    assert weights.shape == (5, n)
    for g in set(groups.tolist()):
        assert (weights[:, groups == g] == weights[:, groups == g][:, :1]).all()      # a group moves as one unit
    boot = probe.fast_scores(truth, pred, weights)
    for b in range(5):
        t, p = {}, {}
        for i, w in enumerate(weights[b].astype(int)):
            for copy in range(w):
                t[f"{ids[i]}-{copy}"] = [c for c, flag in zip(ALL_CODES, truth[i]) if flag]
                p[f"{ids[i]}-{copy}"] = [c for c, flag in zip(ALL_CODES, pred[i]) if flag]
        expected = scoring.score_code_sets(t, p)
        assert boot["rule_score"][b] == pytest.approx(expected["rule_score"], abs=1e-9)
        assert boot["major8_score"][b] == pytest.approx(expected["major8_score"], abs=1e-9)


def test_final_thresholds_and_fusion():
    x, y, groups, fold = synthetic(n=180)
    fit = probe.cross_fit(x, y, fold, groups, seed=5, grid=GRID)
    final = probe.final_thresholds(fit["prob"], y, fold)
    assert final.shape == (len(probe.CODES),) and ((final > 0) & (final < 1)).all()
    np.testing.assert_allclose(probe.fuse_mean([fit["prob"], fit["prob"]]), fit["prob"])
    pred, fused = probe.fuse_platt_nested([fit["prob"], fit["prob"]], y, fold)
    assert pred.shape == y.shape and pred.dtype == bool and ((fused > 0) & (fused < 1)).all()
    assert (pred.sum(1) <= probe.MAX_CODES).all()
    # nested: scrambling the labels of the scored fold changes neither its calibration nor its thresholds
    y2 = y.copy()
    y2[fold == 2] = ~y[fold == 2]
    pred2, fused2 = probe.fuse_platt_nested([fit["prob"], fit["prob"]], y2, fold)
    np.testing.assert_array_equal(pred2[fold == 2], pred[fold == 2])
    np.testing.assert_allclose(fused2[fold == 2], fused[fold == 2], atol=1e-12)
    assert not np.array_equal(pred2[fold != 2], pred[fold != 2])
