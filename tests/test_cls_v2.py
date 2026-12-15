"""Phase 2-0 tools of LoRA_cls_v2: tools/cls_v2_band.py (lenient score, re-check band) and tools/cls_v2_gate.py.

    KW_DATA_DIR=../06_코드/data .venv/bin/python -m pytest tests/test_cls_v2.py -q

The real-record checks need the 27B OOF records (06_코드_big/dist/oof27) and the provided truth; they reproduce the
shipped 52.19 and the figures the planning session relayed (plan band 154 per 200, 92 hazard photos with no code,
ceiling +4.41).
"""
import argparse

import numpy as np
import pytest

from kw import paths
from kw.expb_q18 import lenient_truth
from tools import cls_v2_band as band
from tools import cls_v2_gate as gate
from tools.next27_compare import macro_f1_70

OOF = paths.REPO.parent / "06_코드_big" / "dist" / "oof27" / "oof_raw"
HAVE = (OOF / "f0" / "hdr" / "raw.jsonl").is_file() and (paths.VAL_DIR / "all" / "truth.jsonl").is_file()


def test_lenient_truth_takes_the_overlapping_subset():
    y = np.array([[1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 1]], dtype=bool)
    pred = np.array([[1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 1]], dtype=bool)
    t = lenient_truth(y, pred)
    assert t[0].tolist() == pred[0].tolist()                    # one of two codes found: scored against that one
    assert t[1].tolist() == [True] + [False] * 7               # no overlap: the first code
    assert t[2].tolist() == y[2].tolist()
    assert macro_f1_70(t, pred) >= macro_f1_70(y, pred)


def test_band_ceilings_on_a_small_world():
    y = np.zeros((10, 8), dtype=bool)
    y[:5, 0] = True
    prob = np.full((10, 8), 0.01)
    prob[:, 0] = np.linspace(0.05, 0.95, 10)
    thr = np.full((10, 8), 0.5)
    pred = prob >= thr
    out = band.analyse(y, prob, pred, thr)
    assert out["bands"]["70"]["n"] == int(np.ceil(10 * 70 / 200)) or out["bands"]["70"]["n"] >= 3
    for per in ("60", "70", "80"):
        b = out["bands"][per]
        assert b["ceiling_all_codes"]["strict"] >= b["ceiling_near_codes"]["strict"] >= 0


def test_cls_v2_verdict_rule():
    assert gate.verdict_of(1.6, 0.1, 1.1, -0.5) == "adopt"
    assert gate.verdict_of(1.6, -0.1, 1.1, -0.5) == "reject"
    assert gate.verdict_of(1.6, 0.1, 0.9, -0.5) == "reject"
    assert gate.verdict_of(1.6, 0.1, 1.1, -1.1) == "reject"
    assert gate.verdict_of(1.4, 0.1, 1.1, 0.0) == "reject"
    pts = gate.code_points({c: 0.0 for c in gate.MAJOR_CODES} | {"other": -0.16})
    assert pts["other"] == pytest.approx(-1.4)


@pytest.mark.skipif(not HAVE, reason="27B OOF 기록이나 정답 파일이 없습니다")
def test_band_tool_on_the_27b_oof_reproduces_the_relayed_figures():
    y, prob, pred, thr, judge_all = band.load(OOF)
    out = band.analyse(y, prob, pred, thr)
    assert out["n_photos"] == 1045 and out["scores"]["strict"] == pytest.approx(judge_all, abs=0.01)
    assert judge_all == pytest.approx(52.19, abs=0.01) and out["scores"]["lenient"] == pytest.approx(55.05, abs=0.01)
    assert out["plan_band"]["per_200"] == pytest.approx(154.1, abs=0.1)
    assert out["no_code_hazard_photos"]["n"] == 92
    assert out["no_code_hazard_photos"]["ceiling_all_codes"]["strict"] == pytest.approx(4.41, abs=0.01)
    assert out["bands"]["70"]["per_200"] == pytest.approx(70.0, abs=0.5)


@pytest.mark.skipif(not HAVE, reason="27B OOF 기록이나 정답 파일이 없습니다")
def test_cls_v2_final_gate_on_identical_inputs_rejects_with_zero_differences():
    side = [f"{k}={OOF / f'f{k}' / 'hdr' / 'raw.jsonl'}" for k in range(3)]
    r = gate.cmd_final(argparse.Namespace(cand=side, b0=side))
    assert r["verdict"] == "reject" and r["strict"]["diff"] == 0 and r["lenient"]["diff"] == 0
    assert r["strict"]["b0"] == pytest.approx(52.19, abs=0.01) and r["lenient"]["base"] == pytest.approx(55.05, abs=0.01)


def test_teacher_screen_rule_on_a_small_world():
    from tools import cls_v2_teacher as t
    rng = np.random.default_rng(0)
    y = rng.random((80, 8)) < 0.25
    y[:20, [3, 7]] = True                                   # weak codes and two-code photos present
    p27 = np.clip(y * 0.3 + rng.random((80, 8)) * 0.7, 0, 1)    # overlapping classes: room to improve
    same = t.screen(y, p27, p27)
    assert same["verdict"] == "fail" and same["a_weak_ap"]["diff"] == 0 and same["b_recall_at_k_multi"]["diff"] == 0
    perfect = t.screen(y, y.astype(float), p27)              # a teacher that sees the labels: better on both
    assert perfect["verdict"] == "pass" and perfect["a_weak_ap"]["ok"] and perfect["c_macro_ap"]["ok"]
    broken = t.screen(y, 1 - y.astype(float), p27)
    assert broken["verdict"] == "fail" and not broken["c_macro_ap"]["ok"]


@pytest.mark.skipif(not HAVE, reason="27B OOF 기록이나 정답 파일이 없습니다")
def test_teacher_set_is_fixed_and_follows_the_quota():
    from tools import cls_v2_teacher as t
    ids, y, _prob = t.load_27b()
    picked = t.select(ids, y)
    assert len(picked) == 200 and len({i for i, _g in picked}) == 200
    assert {g: sum(1 for _i, gg in picked if gg == g) for g, _n in t.QUOTA} == dict(t.QUOTA)
    assert picked == t.select(ids, y)


@pytest.mark.skipif(not (paths.REPO.parent / "06_코드_big" / "dist" / "big27" / "out" / "val_e3_hdr" / "raw.jsonl").is_file(),
                    reason="27B 검증 기록이 없습니다")
def test_c5_fold0_rule_on_real_records():
    raw = paths.REPO.parent / "06_코드_big" / "dist" / "big27" / "out" / "val_e3_hdr" / "raw.jsonl"
    r = gate.cmd_fold0(argparse.Namespace(b0=raw, c0=raw, cand=raw, c5=True))
    assert r["verdict"] == "fail" and "prereg_C5" in r["rule"]            # +0.0 < +1.2
    assert gate.C5_PASS == 1.2



@pytest.mark.skipif(not (paths.REPO.parent / "06_코드_big" / "dist" / "big27" / "out" / "val_e3_hdr" / "raw.jsonl").is_file(),
                    reason="27B 검증 기록이 없습니다")
def test_c5_fold0_without_c0():
    raw = paths.REPO.parent / "06_코드_big" / "dist" / "big27" / "out" / "val_e3_hdr" / "raw.jsonl"
    r = gate.cmd_fold0(argparse.Namespace(b0=raw, c0=None, cand=raw, c5=True))
    assert r["verdict"] == "fail" and "without c0" in r["rule"] and r["cand_minus_b0"]["macro_ap70"] == 0
    r = gate.cmd_fold0(argparse.Namespace(b0=raw, c0=None, cand=raw, c5=False))
    assert r["verdict"] == "continue"
