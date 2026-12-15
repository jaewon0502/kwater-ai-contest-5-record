"""tools/cls_v2_analysis_value.py on synthetic worlds: text that adds information beyond the probe passes the gate,
text that adds nothing does not (prereg_C5b_analysis_value.md)."""
import numpy as np

from tools import cls_v2_analysis_value as av

WORDS = ["난간", "개구부", "바닥", "케이블", "크레인", "용접", "약품", "굴착기"]


def _world(seed, informative):
    rng = np.random.default_rng(seed)
    n = 450
    y = (rng.random((n, 8)) < 0.2).astype(int)
    noisy = np.clip(0.5 * y + 0.5 * rng.random((n, 8)), 0, 1)     # the "27B": weak signal
    hidden = (rng.random((n, 8)) < 0.5) & (y == 1)                 # half the positives the 27B misses entirely
    probs = np.where(hidden, rng.random((n, 8)) * 0.3, noisy)
    texts = []
    for i in range(n):
        words = ["사진에", "작업자가", "있다"]
        if informative:
            words += [WORDS[j] + "가 보인다" for j in range(8) if y[i, j] and hidden[i, j]]
        words += [WORDS[rng.integers(0, 8)] + "도"]                  # filler mentions in both worlds
        texts.append(" ".join(words))
    boxes = rng.integers(0, 3, n).astype(float)
    fold = np.arange(n) % 3
    return texts, boxes, probs, y, fold


def test_gate_passes_when_text_adds_information_and_not_otherwise():
    t, b, p, y, f = _world(0, informative=True)
    good = av.evaluate(t, b, p, y, f)
    assert good["verdict"] == "run" and good["diff"] >= av.GATE
    t, b, p, y, f = _world(1, informative=False)
    none = av.evaluate(t, b, p, y, f)
    assert none["verdict"] == "skip" and none["diff"] < av.GATE


def test_stats_counts():
    t, b, p, y, f = _world(2, informative=False)
    null = np.zeros(len(t), dtype=bool)
    null[:5] = True
    s = av.stats(t, b, null, y.astype(bool))
    assert s["n"] == len(t) and s["null"]["hazard"] + s["null"]["no_hazard"] == 5
