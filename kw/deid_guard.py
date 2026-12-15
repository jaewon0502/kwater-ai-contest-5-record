"""Guard for the counterfactual safe pairs of Phase 2-3 (02_검증/분류_v2_20261130/deid_guard_design.md).

Rule 177 of the competition rules: the provided photos are de-identified and no restoration may be attempted. An edit
model must therefore never change a de-identified region (faces, plates, personal text, areas already masked), and a
result where such a region changed is thrown away. This module makes that a mechanical check:

1. plan_edit: the protected region (boxes from the teacher for people, faces, plates, personal text and masked areas,
   plus enclosed low-texture patches found here as a backstop) is aligned to the JPEG's 16 x 16 MCUs and grown by one
   MCU; the edit region (the hazard box to repair) loses every cell of that keep-out zone. A pair whose edit region
   keeps less than MIN_KEEP of its cells is dropped.
2. composite: the result is the original photo everywhere except the kept edit cells, whatever the edit model
   repainted elsewhere.
3. verify: original and result are encoded the way the training copies are (kw.evalinput: PIL, Apple q0.90 tables,
   4:2:0, one restart marker per MCU row) and decoded; every MCU outside the edit cells grown by one MCU (chroma
   upsampling reaches one MCU across a boundary) must be bit-identical, the protected MCUs included. Anything else
   fails the pair.
Numpy and PIL only; photos are read by scripts, never shown. Dev-only (not shipped).
"""
import io

import numpy as np

MCU = 16
MIN_KEEP = 0.5
LOW_TEXTURE_RATIO = 0.15     # a cell is "flat" below this share of the photo's median cell texture
MAX_PATCH_SHARE = 0.02       # flat patches larger than this share of the photo (sky, walls) are not masks


def grid_shape(shape, mcu=MCU):
    h, w = shape[:2]
    return (h + mcu - 1) // mcu, (w + mcu - 1) // mcu


def to_grid(mask, mcu=MCU):
    """Pixel mask (H, W) -> MCU grid: a cell is True when any of its pixels is."""
    gh, gw = grid_shape(mask.shape, mcu)
    padded = np.zeros((gh * mcu, gw * mcu), dtype=bool)
    padded[:mask.shape[0], :mask.shape[1]] = mask
    return padded.reshape(gh, mcu, gw, mcu).any(axis=(1, 3))


def to_pixels(grid, shape, mcu=MCU):
    return np.repeat(np.repeat(grid, mcu, 0), mcu, 1)[:shape[0], :shape[1]]


def grow(grid, n=1):
    """Binary dilation of a cell grid by n cells (8-neighbourhood)."""
    out = grid.copy()
    for _ in range(n):
        g = out.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                g |= np.roll(np.roll(out, dy, 0), dx, 1) & _valid_shift(out.shape, dy, dx)
        out = g
    return out


def _valid_shift(shape, dy, dx):
    v = np.ones(shape, dtype=bool)
    if dy == 1:
        v[0, :] = False
    if dy == -1:
        v[-1, :] = False
    if dx == 1:
        v[:, 0] = False
    if dx == -1:
        v[:, -1] = False
    return v


def boxes_to_mask(boxes, shape):
    mask = np.zeros(shape[:2], dtype=bool)
    for x1, y1, x2, y2 in boxes:
        x1, y1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        x2, y2 = min(shape[1], int(np.ceil(x2))), min(shape[0], int(np.ceil(y2)))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
    return mask


def low_texture_cells(rgb, mcu=MCU):
    """Enclosed flat patches (MCU grid): cells whose mean |Laplacian| is under LOW_TEXTURE_RATIO of the photo's
    median, grouped 8-connected, kept when the group touches no border and covers at most MAX_PATCH_SHARE of the
    photo. A backstop for masked areas (blurred or filled) that the teacher's boxes miss; mosaics with sharp tile
    edges are not flat and rely on the boxes."""
    from scipy import ndimage
    g = np.asarray(rgb, dtype=np.float32).mean(-1)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    lap = np.pad(lap, 1)
    gh, gw = grid_shape(g.shape, mcu)
    padded = np.zeros((gh * mcu, gw * mcu), dtype=np.float32)
    padded[:g.shape[0], :g.shape[1]] = lap
    texture = padded.reshape(gh, mcu, gw, mcu).mean(axis=(1, 3))
    flat = texture < LOW_TEXTURE_RATIO * max(float(np.median(texture)), 1e-6)
    labels, n = ndimage.label(flat, structure=np.ones((3, 3)))
    keep = np.zeros_like(flat)
    limit = max(1, int(MAX_PATCH_SHARE * flat.size))
    for k in range(1, n + 1):
        part = labels == k
        rows, cols = np.nonzero(part)
        touches = rows.min() == 0 or cols.min() == 0 or rows.max() == gh - 1 or cols.max() == gw - 1
        if not touches and part.sum() <= limit:
            keep |= part
    return keep


def plan_edit(shape, edit_boxes, protected_boxes, extra_protected=None, mcu=MCU):
    """(edit cells, protected cells, report). extra_protected: a cell grid (e.g. low_texture_cells) or None."""
    protected = to_grid(boxes_to_mask(protected_boxes, shape), mcu)
    if extra_protected is not None:
        protected |= extra_protected
    wanted = to_grid(boxes_to_mask(edit_boxes, shape), mcu)
    edit = wanted & ~grow(protected, 1)
    kept = float(edit.sum() / wanted.sum()) if wanted.any() else 0.0
    return edit, protected, {"edit_cells_wanted": int(wanted.sum()), "edit_cells_kept": int(edit.sum()),
                             "kept_share": round(kept, 4), "protected_cells": int(protected.sum()),
                             "usable": bool(wanted.any() and kept >= MIN_KEEP)}


def composite(original, edited, edit_cells, mcu=MCU):
    """The original photo with only the edit cells taken from the edited one (both (H, W, 3) uint8)."""
    original, edited = np.asarray(original), np.asarray(edited)
    if original.shape != edited.shape:
        raise ValueError(f"크기가 다릅니다: {original.shape} vs {edited.shape}")
    m = to_pixels(edit_cells, original.shape, mcu)[..., None]
    return np.where(m, edited, original).astype(np.uint8)


def encode(rgb):
    """JPEG bytes the way kw.evalinput.encode_pil writes the training copies."""
    from PIL import Image
    from kw.evalinput import QTABLES, SUBSAMPLING
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(
        buf, "JPEG", qtables=QTABLES, subsampling=SUBSAMPLING, restart_marker_rows=1, optimize=False, progressive=False)
    return buf.getvalue()


def decode(data):
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGB"))


def verify(original, result_jpeg, edit_cells, protected_cells, mcu=MCU):
    """{"ok", "changed_outside_cells", "changed_protected_cells"}: every MCU outside the edit cells grown by one
    must decode bit-identical to the original's encoding, the protected ones included."""
    ref, out = decode(encode(original)), decode(result_jpeg)
    if ref.shape != out.shape:
        return {"ok": False, "reason": f"size {out.shape} != {ref.shape}"}
    diff = to_grid((ref != out).any(-1), mcu)
    outside = ~grow(edit_cells, 1)
    bad_out, bad_prot = diff & outside, diff & protected_cells
    return {"ok": bool(not bad_out.any() and not bad_prot.any()),
            "changed_outside_cells": int(bad_out.sum()), "changed_protected_cells": int(bad_prot.sum())}
