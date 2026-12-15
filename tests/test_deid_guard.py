"""kw.deid_guard (Phase 2-3): the keep-out plan, the composite and the bit-exact check, on synthetic images only.

    .venv/bin/python -m pytest tests/test_deid_guard.py -q
"""
import numpy as np
import pytest

from kw import deid_guard as dg

H, W = 240, 320


def photo(seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (H // 8, W // 8, 3), dtype=np.uint8)
    img = np.repeat(np.repeat(base, 8, 0), 8, 1).astype(np.int16)
    img += rng.integers(-20, 21, img.shape, dtype=np.int16)                # texture everywhere
    return np.clip(img, 0, 255).astype(np.uint8)


def test_plan_keeps_the_edit_one_mcu_away_from_protected_cells():
    edit, prot, rep = dg.plan_edit((H, W), [[100, 60, 220, 180]], [[150, 90, 180, 120]])
    assert prot.any() and not (edit & dg.grow(prot, 1)).any()
    assert rep["edit_cells_kept"] < rep["edit_cells_wanted"] and rep["usable"]
    edit2, _p, rep2 = dg.plan_edit((H, W), [[150, 90, 180, 120]], [[150, 90, 180, 120]])
    assert not edit2.any() and not rep2["usable"]


def test_composite_and_verify_pass_when_only_edit_cells_change():
    orig = photo(1)
    edited = 255 - orig                                                     # an edit model that repaints everything
    edit, prot, _rep = dg.plan_edit((H, W), [[16, 16, 112, 112]], [[200, 100, 260, 180]])
    result = dg.encode(dg.composite(orig, edited, edit))
    check = dg.verify(orig, result, edit, prot)
    assert check["ok"] and check["changed_protected_cells"] == 0 and check["changed_outside_cells"] == 0


def test_verify_fails_when_a_protected_or_outside_cell_changes():
    orig = photo(2)
    edit, prot, _rep = dg.plan_edit((H, W), [[16, 16, 112, 112]], [[200, 100, 260, 180]])
    bad = dg.composite(orig, 255 - orig, edit)
    bad[120:140, 210:230] ^= 0x40                                           # touches the protected box
    check = dg.verify(orig, dg.encode(bad), edit, prot)
    assert not check["ok"] and check["changed_protected_cells"] > 0
    bad2 = dg.composite(orig, 255 - orig, edit)
    bad2[200:220, 20:40] ^= 0x40                                            # outside both
    check2 = dg.verify(orig, dg.encode(bad2), edit, prot)
    assert not check2["ok"] and check2["changed_outside_cells"] > 0


def test_low_texture_cells_find_an_enclosed_blurred_patch_but_not_the_border_sky():
    img = photo(3)
    img[96:128, 128:160] = 128                                              # a filled / fully blurred patch, enclosed (1.3%)
    img[:32, :] = 200                                                       # a flat band touching the border (sky)
    cells = dg.low_texture_cells(img)
    patch = dg.to_grid(dg.boxes_to_mask([[128, 96, 160, 128]], img.shape))
    assert (cells & patch).sum() >= patch.sum() * 0.5
    assert not cells[0].any()


def test_composite_refuses_different_sizes():
    with pytest.raises(ValueError):
        dg.composite(photo(4), photo(4)[:-16], np.zeros(dg.grid_shape((H, W)), dtype=bool))
