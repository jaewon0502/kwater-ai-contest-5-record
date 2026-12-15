"""big/judge27.effect_retention: how much of an adapter's change a run keeps (pure numpy)."""
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from big.judge27 import effect_retention  # noqa: E402


def logits_to_p(x):
    return 1 / (1 + np.exp(-x))


def case(seed=0, n=(348, 8)):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 2, n)
    effect = rng.normal(0, 1, n)
    return base, effect, rng


def test_full_partial_and_no_effect():
    base, effect, rng = case()
    pb, pr = logits_to_p(base), logits_to_p(base + effect)
    full = effect_retention(pr, pr, pb)
    assert full["slope"] == pytest.approx(1.0) and full["corr"] == pytest.approx(1.0)
    assert full["flips_kept"] == full["adapter_flips"] > 0
    half = effect_retention(pr, logits_to_p(base + 0.5 * effect + rng.normal(0, 0.05, base.shape)), pb)
    assert 0.45 < half["slope"] < 0.55 and half["corr"] > 0.95 and half["flips_kept"] < half["adapter_flips"]
    none = effect_retention(pr, logits_to_p(base + rng.normal(0, 0.3, base.shape)), pb)
    assert abs(none["slope"]) < 0.1 and abs(none["corr"]) < 0.2


def test_noise_lowers_corr_not_slope():
    base, effect, rng = case(1)
    pb, pr = logits_to_p(base), logits_to_p(base + effect)
    noisy = effect_retention(pr, logits_to_p(base + effect + rng.normal(0, 1.0, base.shape)), pb)
    assert 0.85 < noisy["slope"] < 1.15 and noisy["corr"] < 0.8


def test_no_effect_at_all_is_reported_without_dividing_by_zero():
    base, _, _ = case(2)
    pb = logits_to_p(base)
    r = effect_retention(pb, pb, pb)
    assert r["slope"] is None and r["adapter_flips"] == 0 and r["mean_abs_effect"] == 0


def test_paired_bootstrap_centres_on_the_true_difference():
    from big.judge27 import paired_bootstrap
    rng = np.random.default_rng(3)
    y = (rng.random((200, 8)) < 0.3).astype(int)
    good = np.clip(y * 0.6 + rng.random((200, 8)) * 0.5, 0, 1)
    same = paired_bootstrap(y, good, good, [i // 2 for i in range(200)], n=50)
    assert same["mean"] == 0 and same["sd"] == 0
    worse = paired_bootstrap(y, good, rng.random((200, 8)), [i // 2 for i in range(200)], n=50)
    assert worse["p97.5"] < 0 and worse["sd"] > 0
