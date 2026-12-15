"""tools/e1_tiles_judge.py (02_검증/타일재검_E1_20261201/prereg_e1_tiles.md): tile geometry, the baseline reproduction,
the mixing rule, the gate on synthetic tiles and the judge's validity checks.

    KW_DATA_DIR=../06_코드/data .venv/bin/python -m pytest tests/test_e1_tiles.py -q
"""
import json

import numpy as np
import pytest

from kw import paths
from kw.rt.codes import MAJOR_CODES
from tools import e1_tiles_judge as e

HAVE = all((e.OOF / f"f{k}" / "hdr" / "raw.jsonl").is_file() for k in range(3)) and (paths.VAL_DIR / "idmap.csv").is_file()


@pytest.mark.parametrize("w,h", [(1280, 960), (4032, 3024), (1001, 777), (640, 480)])
def test_tile_boxes_cover_with_ten_percent_overlap(w, h):
    boxes = e.tile_boxes(w, h)
    assert len(boxes) == 4
    for x0, y0, x1, y1 in boxes:
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
    (a, b, c, d) = boxes
    assert a[:2] == [0, 0] and d[2:] == [w, h]
    assert b[0] <= w - (b[2] - b[0]) and (a[2] - b[0]) >= int(0.10 * w) - 1     # horizontal overlap about 10% of W
    assert (a[3] - c[1]) >= int(0.10 * h) - 1


def test_combine_mixes_only_target_rows_and_columns():
    p = np.full((3, 8), 0.2)
    tl = np.full((3, 4, 8), np.nan)
    tl[1] = e.logit(0.8)
    target = np.array([False, True, False])
    out = e.combine(p, tl, target)
    assert np.allclose(out[[0, 2]], 0.2) and np.allclose(out[1], 0.5)            # 0.5·logit 0.2 + 0.5·logit 0.8 = 0
    fall = e.combine(p, tl, target, cols=[0])
    assert fall[1, 0] == pytest.approx(0.5) and np.allclose(fall[1, 1:], 0.2)
    tl[1, 0] = e.logit(0.99)
    assert e.combine(p, tl, target, pool="max")[1, 0] > out[1, 0]


@pytest.fixture(scope="module")
def base():
    if not HAVE:
        pytest.skip("27B OOF 기록이나 idmap 이 없습니다")
    return e.Base()


def test_base_reproduces_the_shipped_judgement(base):
    assert e.strict70(base.y, base.pred) == pytest.approx(52.1924, abs=1e-3)
    assert e.lenient70(base.y, base.pred) == pytest.approx(55.047, abs=1e-3)
    sel = json.loads((e.OOF.parent / "select.json").read_text())["nested"]["per_fold"]
    for k in (0, 1, 2):
        assert all(abs(base.per_fold[k]["thresholds"][c] - sel[str(k)]["thresholds"][c]) < 1e-6 for c in MAJOR_CODES)


def test_identical_tiles_change_nothing_and_fail(base):
    _a, _b, t = e.targets(base)
    tl = np.full((len(base.ids), 4, 8), np.nan)
    r = np.flatnonzero(t)
    tl[r] = e.logit(base.prob)[r][:, None, :]
    g, pred = e.gate(base, e.combine(base.prob, tl, t), n_boot=100, with_photo_boot=False)
    assert g["strict"]["diff"] == 0 and g["lenient"]["diff"] == 0 and g["verdict"] == "fail" and (pred == base.pred).all()


def test_oracle_tiles_pass(base):
    """Tiles that know the truth on target rows: the gate must be able to pass."""
    _a, _b, t = e.targets(base)
    tl = np.full((len(base.ids), 4, 8), np.nan)
    r = np.flatnonzero(t)
    tl[r] = np.where(base.y[r], 6.0, -6.0)[:, None, :]
    g, _ = e.gate(base, e.combine(base.prob, tl, t), n_boot=200, with_photo_boot=False)
    assert g["verdict"] == "pass" and g["strict"]["diff"] > 0.6 and g["strict"]["boot_group"]["lo"] > 0


def test_primary_is_the_closest_quarter_of_large_photos_per_fold(base):
    """prereg §8: per fold floor(0.25 x photos) photos above 393,216 px with the smallest min_abs_d."""
    _a, _b, t = e.targets(base)
    px, d = base.wh[:, 0] * base.wh[:, 1], e.min_abs_d(base)
    assert not t[px <= e.BUDGET_PX].any()
    for k in (0, 1, 2):
        r = base.fold == k
        assert (t & r).sum() == int(0.25 * r.sum()) == 87
        cand = r & (px > e.BUDGET_PX)
        assert d[t & r].max() <= d[cand & ~t].min()


def test_exploratory_target_sets(base):
    a, b, ab = e.targets(base, mode="a|b")
    px = base.wh[:, 0] * base.wh[:, 1]
    assert (ab == (a | b)).all() and (px[a] > 4 * e.BUDGET_PX).all() and (px[b] > e.BUDGET_PX).all()
    _a, _b, ts = e.targets(base, mode="top25_scale")
    sc = e.scale(base)
    for k in (0, 1, 2):
        r = base.fold == k
        assert (ts & r).sum() == 87 and sc[ts & r].min() >= sc[r & (px > e.BUDGET_PX) & ~ts].max()


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_judge_refuses_missing_tiles_and_drifted_control(base, tmp_path):
    _a, _b, t = e.targets(base)
    r = np.flatnonzero(t)
    rows = {k: [] for k in (0, 1, 2)}
    for i in r[1:]:                                   # the first target photo has no tiles
        for j in range(4):
            rows[int(base.fold[i])].append({"image_id": base.ids[i], "tile": j, "header_probs": dict(zip(MAJOR_CODES, base.prob[i].tolist()))})
    tiles = [f"{k}={_write(tmp_path / f't{k}.jsonl', rows[k])}" for k in (0, 1, 2)]
    ctrl = _write(tmp_path / "c.jsonl", [{"image_id": base.ids[i], "header_probs": dict(zip(MAJOR_CODES, base.prob[i].tolist()))} for i in r[:50]])
    import argparse
    rep = e.cmd_judge(argparse.Namespace(tiles=tiles, control=ctrl))
    assert rep["verdict"] == "invalid" and rep["n_missing_tiles"] == 1 and rep["control"]["ok"]
    drift = _write(tmp_path / "d.jsonl", [{"image_id": base.ids[i], "header_probs": {c: 0.5 for c in MAJOR_CODES}} for i in r[:50]])
    assert not e.control_check(base, drift)["ok"]


def test_judge_reads_one_tiles_file_and_checks_boxes(base, tmp_path):
    """Session A's tiles.jsonl (all folds in one file, box per record): the prereg geometry passes, the
    ceil(W/1.9) geometry is refused."""
    _a, _b, t = e.targets(base)
    rows, wrong = [], []
    for i in np.flatnonzero(t):
        w, h = (int(v) for v in base.wh[i])
        tw, th = -(-w * 10 // 19), -(-h * 10 // 19)
        other = [[0, 0, tw, th], [w - tw, 0, w, th], [0, h - th, tw, h], [w - tw, h - th, w, h]]
        for j, box in enumerate(e.tile_boxes(w, h)):
            hp = dict(zip(MAJOR_CODES, base.prob[i].tolist()))
            rows.append({"image_id": base.ids[i], "tile": j, "box": box, "header_probs": hp})
            wrong.append({"image_id": base.ids[i], "tile": j, "box": other[j], "header_probs": hp})
    tl, missing = e._tile_matrix(base, {"all": str(_write(tmp_path / "tiles.jsonl", rows))}, t)
    assert not missing and not np.isnan(tl[t]).any()
    with pytest.raises(SystemExit):
        e._tile_matrix(base, {"all": str(_write(tmp_path / "wrong.jsonl", wrong))}, t)
