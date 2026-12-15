"""tools/cls_v2_lenient_thr.py on a synthetic world: shapes, both scorings, the verdict rule (prereg_lenient_thr.md)."""
import numpy as np

from kw.expa import probe
from tools import cls_v2_lenient_thr as lt


def test_analyse_on_a_small_world():
    rng = np.random.default_rng(0)
    n = 240
    y = rng.random((n, 8)) < 0.2
    y[:40, :2] = True                                           # two-code photos so the lenient truth matters
    prob = np.clip(0.55 * y + 0.45 * rng.random((n, 8)), 0, 1)
    fold = np.arange(n) % 3
    thr = np.full(8, 0.5)
    shipped = probe.decide(prob, thr)
    r = lt.analyse(y, prob, fold, shipped)
    assert r["verdict"] in ("candidate", "keep_current") and len(r["two_shipping_thresholds"]) == 8
    assert r["two_lenient_fit"]["lenient"] >= r["two_lenient_fit"]["strict"] - 1e-9     # lenient truth never lowers F1
    ok = (r["diff_two_minus_one"]["lenient"] >= lt.LENIENT_MIN and r["boot_two_minus_one"]["lenient"][0] > 0
          and r["diff_two_minus_one"]["strict"] >= lt.STRICT_MIN)
    assert (r["verdict"] == "candidate") == ok
    assert r["label_negative_p_over_0_85"]["total"] == int(((prob > 0.85) & ~y).sum())
