"""Third adversarial pass over the validation split and data/val (kw.groups, kw.splits, kw.evalinput, kw.infer_val).

    .venv/bin/python -m pytest tests/adversarial/test_adv_splits_w3.py -q                        # defects show as xfailed
    .venv/bin/python -m pytest tests/adversarial/test_adv_splits_w3.py -q --runxfail             # defects show as failures
    .venv/bin/python -m pytest tests/adversarial/test_adv_splits_w3.py -q -m "slow or not slow"  # plus the photo sweeps (~3 min)

Part 1 looks for leakage the grouping could have missed, with methods kw.groups does not use: detail thumbnails
under all eight rotations and flips (whole-frame copies), the cells of ten regular grid layouts (a photo pasted as
a panel of a sheet), the decoded JPEGs of data/val against their own PNG, and a pixel template search on the
cross-fold pairs that five cached feature sets of other encoders (data/emb) rank as most similar. It also rebuilds
the split from the caches under two hash seeds. These pass: they record what was tried.

Part 2 holds defects found on 2026-11-28 (third pass), each xfail(strict=True): green while open, XPASS (red)
once fixed, which is the moment to delete the mark. W3-SPL-1, -3 and -4 were fixed the same day and their marks
removed; the encoder-consensus mark (W3-SPL-2) stays on purpose (see its reason).

Photos are handled by script only: nothing here prints or stores pixels or label text.
"""

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from math import exp, factorial
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
TRAIN = REPO.parent / "00_원자료" / "data" / "kwater-train"
SPLITS = REPO / "splits"
VAL = REPO / "data" / "val"
WORK = REPO / "data" / "work" / "splits"
EMB = REPO / "data" / "emb"
TINY = REPO / "data" / "tiny_qwen3vl"

needs_train = pytest.mark.skipif(not (TRAIN / "train.jsonl").is_file(), reason="학습 데이터(kwater-train)가 없습니다")
needs_val = pytest.mark.skipif(not (VAL / "idmap.csv").is_file(), reason="data/val 을 아직 만들지 않았습니다")


def defect(severity, text):
    return pytest.mark.xfail(strict=True, reason=f"{severity}: {text}")


@pytest.fixture(scope="module")
def rows():
    return [json.loads(line) for line in (TRAIN / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def ids(rows):
    return [r["sample_id"] for r in rows]


def folds(k):
    return json.loads((SPLITS / f"folds_v1_k{k}_seed42.json").read_text(encoding="utf-8"))["fold_of"]


def groups_file():
    with open(SPLITS / "groups_v1.csv", encoding="utf-8", newline="") as handle:
        return {r["sample_id"]: r["group_id"] for r in csv.DictReader(handle)}


def pair_cache(ids):
    files = sorted(WORK.glob("pairs_v1_*.npz"))
    if not files:
        pytest.skip("쌍 점수 캐시(data/work/splits)가 없습니다")
    data = np.load(files[-1], allow_pickle=False)
    if [str(x) for x in data["ids"]] != ids:
        pytest.skip("쌍 점수 캐시가 지금 train.jsonl 과 맞지 않습니다")
    return data


# --- photo helpers (grey, numbers only) -------------------------------------------------------------------------

def _grey(path, long_side=1024):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as handle:
        g = handle.convert("L")
    if max(g.size) > long_side:
        f = long_side / max(g.size)
        g = g.resize((max(1, round(g.size[0] * f)), max(1, round(g.size[1] * f))), Image.Resampling.LANCZOS)
    return g


def _trim(g):
    """Drop uniform margins (rows and columns whose standard deviation is below 3 grey levels)."""
    a = np.asarray(g, np.float32)
    r, c = np.flatnonzero(a.std(axis=1) >= 3), np.flatnonzero(a.std(axis=0) >= 3)
    if len(r) < 4 or len(c) < 4:
        return g
    return g.crop((int(c[0]), int(r[0]), int(c[-1]) + 1, int(r[-1]) + 1))


def _thumb(g, size=32):
    """Unit vector of the fine detail of a trimmed size x size grey thumbnail (aspect ratio not kept)."""
    from PIL import Image, ImageFilter
    s = _trim(g).resize((size, size), Image.Resampling.LANCZOS)
    x = np.asarray(s, np.float64) - np.asarray(s.filter(ImageFilter.GaussianBlur(1.0)), np.float64)
    x = x - x.mean()
    return (x / max(np.linalg.norm(x), 1e-9)).reshape(size, size)


ORIENTATIONS = (lambda x: x, lambda x: x[..., :, ::-1], lambda x: x[..., ::-1, :], lambda x: x[..., ::-1, ::-1],
                lambda x: np.swapaxes(x, -1, -2), lambda x: np.swapaxes(x, -1, -2)[..., ::-1, :],
                lambda x: np.swapaxes(x, -1, -2)[..., :, ::-1], lambda x: np.swapaxes(x, -1, -2)[..., ::-1, ::-1])

GRID_LAYOUTS = ((1, 2), (2, 1), (1, 3), (3, 1), (2, 2), (2, 3), (3, 2), (3, 3), (1, 4), (4, 1))


def _cells(g):
    w, h = g.size
    out = []
    for nr, nc in GRID_LAYOUTS:
        for i in range(nr):
            for j in range(nc):
                box = (round(j * w / nc), round(i * h / nr), round((j + 1) * w / nc), round((i + 1) * h / nr))
                if box[2] - box[0] >= 16 and box[3] - box[1] >= 16:
                    out.append(_thumb(g.crop(box)).ravel())
    return out


# ============================================================================= part 1: what was tried (passes)

@needs_train
def test_split_rebuilt_from_the_caches_is_byte_identical_under_two_hash_seeds(tmp_path, ids):
    """kw.groups + kw.splits into a temporary folder, in fresh interpreters with PYTHONHASHSEED 1 and 2."""
    pair_cache(ids)
    script = (
        "import sys; from pathlib import Path; from kw import groups, splits\n"
        "out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)\n"
        "rows = groups.load_rows(); scores = groups.pair_scores(rows, log=None)\n"
        "g = groups.groups_from_links(rows, groups.find_links(rows, scores))\n"
        "groups.write_groups(rows, g, out / 'groups_v1.csv')\n"
        "for k in (5, 3):\n"
        "    splits.write_folds(splits.make_folds(rows, g, k=k, seed=42), k, 42, out / f'folds_v1_k{k}_seed42.json')\n"
    )
    for seed in ("1", "2"):
        out = tmp_path / f"seed{seed}"
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, "-c", script, str(out)], cwd=REPO, env=env, check=True, timeout=300)
        for name in ("groups_v1.csv", "folds_v1_k5_seed42.json", "folds_v1_k3_seed42.json"):
            assert (out / name).read_bytes() == (SPLITS / name).read_bytes(), (seed, name)


@needs_train
@pytest.mark.slow
def test_no_whole_frame_copy_under_any_rotation_or_flip(rows, ids):
    """Detail thumbnails of every photo against every other one in all 8 orientations.

    Control: a copy rotated by 90 degrees, mirrored and halved in size scores >= 0.95. The data stays below 0.6.
    """
    from PIL import Image
    grey = [_grey(TRAIN / r["image"]) for r in rows]
    x = np.stack([_thumb(g) for g in grey])
    flat = x.reshape(len(x), -1)
    best = np.full((len(x), len(x)), -1.0)
    for f in ORIENTATIONS:
        best = np.maximum(best, flat @ np.ascontiguousarray(f(x)).reshape(len(x), -1).T)
    np.fill_diagonal(best, -1.0)
    assert float(best.max()) < 0.6, float(best.max())
    for k in range(0, len(rows), 150):
        g = grey[k]
        copy = g.transpose(Image.Transpose.ROTATE_90).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        copy = copy.resize((max(copy.size[0] // 2, 16), max(copy.size[1] // 2, 16)), Image.Resampling.BILINEAR)
        score = max(float((f(_thumb(copy)[None])[0] * x[k]).sum()) for f in ORIENTATIONS)
        assert score >= 0.95, (ids[k], score)


@needs_train
@pytest.mark.slow
def test_no_photo_is_a_panel_of_a_regular_grid_sheet(rows, ids):
    """Every photo against every cell of 10 grid layouts of every other photo (docs/분할기준.md 8 left this open).

    Controls: 2x2 sheets and 1x3 strips built in memory from training photos (white gaps) find their panel at >= 0.95.
    """
    from PIL import Image
    grey = [_grey(TRAIN / r["image"]) for r in rows]
    whole = np.stack([_thumb(g).ravel() for g in grey]).astype(np.float32)
    cells, owner = [], []
    for k, g in enumerate(grey):
        c = _cells(g)
        cells += c
        owner += [k] * len(c)
    owner = np.array(owner)
    score = whole @ np.stack(cells).astype(np.float32).T
    score[owner[None, :] == np.arange(len(rows))[:, None]] = -1.0
    assert float(score.max()) < 0.75, float(score.max())
    rng = np.random.default_rng(0)
    for k in range(0, len(rows), 70):
        g = grey[k]
        w, h = g.size
        others = [grey[int(j)].resize((w, h)) for j in rng.choice([j for j in range(len(rows)) if j != k], 3, replace=False)]
        gap = max(w, h) // 40
        sheet = Image.new("L", (2 * w + 3 * gap, 2 * h + 3 * gap), 255)
        for n, panel in enumerate([others[0], g, others[1], others[2]]):
            sheet.paste(panel, (gap + (n % 2) * (w + gap), gap + (n // 2) * (h + gap)))
        strip = Image.new("L", (3 * w + 4 * gap, h + 2 * gap), 255)
        for n, panel in enumerate([others[0], g, others[1]]):
            strip.paste(panel, (gap + n * (w + gap), gap))
        for made in (sheet, strip):
            assert float((np.stack(_cells(made)) @ whole[k]).max()) >= 0.95, ids[k]


@needs_train
@needs_val
@pytest.mark.slow
def test_every_data_val_jpeg_decodes_to_its_own_source_photo(rows):
    """Not only the size: the pixels of each fold JPEG are those of the PNG the idmap names (mean |diff| < 5 of 255)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    image_of = {r["sample_id"]: r["image"] for r in rows}
    with open(VAL / "idmap.csv", encoding="utf-8", newline="") as handle:
        idmap = list(csv.DictReader(handle))
    worst = 0.0
    for rec in idmap:
        with Image.open(VAL / f"fold{rec['fold']}" / "images" / (rec["image_id"] + ".jpg")) as a:
            jpg = np.asarray(a.convert("RGB"), np.int16)
        with Image.open(TRAIN / image_of[rec["sample_id"]]) as b:
            png = np.asarray(b.convert("RGB"), np.int16)
        assert jpg.shape == png.shape, rec["sample_id"]
        worst = max(worst, float(np.abs(jpg - png).mean()))
    assert len(idmap) == 1045 and worst < 5.0, worst


# --- pixel template search for the cross-fold pairs that other encoders rank highest ------------------------------

def _detail(g, w, h):
    from PIL import Image, ImageFilter
    s = g.resize((max(w, 1), max(h, 1)), Image.Resampling.LANCZOS)
    return np.asarray(s, np.float64) - np.asarray(s.filter(ImageFilter.GaussianBlur(1.5)), np.float64)


def _zncc(image, t):
    ih, iw = image.shape
    th, tw = t.shape
    t = t - t.mean()
    norm = np.sqrt((t * t).sum())
    corr = np.fft.irfft2(np.fft.rfft2(image) * np.conj(np.fft.rfft2(t, s=image.shape)), s=image.shape)[:ih - th + 1, :iw - tw + 1]
    s1, s2 = np.zeros((ih + 1, iw + 1)), np.zeros((ih + 1, iw + 1))
    s1[1:, 1:] = image.cumsum(0).cumsum(1)
    s2[1:, 1:] = (image * image).cumsum(0).cumsum(1)

    def window(table):
        return table[th:, tw:] - table[:-th, tw:] - table[th:, :-tw] + table[:-th, :-tw]

    a, b = window(s1), window(s2)
    var = b - a * a / t.size
    flat = var <= 1e-3 * t.size
    out = corr / (np.sqrt(np.where(flat, 1.0, var)) * norm + 1e-12)
    out[flat] = 0.0
    return out


def _quarters_in_place(image, tmpl, x, y):
    th, tw = tmpl.shape
    agree = 0
    for qy in (0, 1):
        for qx in (0, 1):
            m = _zncc(image, tmpl[qy * th // 2:(qy + 1) * th // 2, qx * tw // 2:(qx + 1) * tw // 2])
            py, px = np.unravel_index(int(m.argmax()), m.shape)
            agree += abs(px - (x + qx * tw // 2)) <= 3 and abs(py - (y + qy * th // 2)) <= 3
    return agree


def shared_region(src, dst, width=320, top=6):
    """Most quadrants (0-4) that land in place for the strongest template matches of src (whole, centre 60%,
    quarters; mirrored too; 20 scales) inside dst. A crop or rescaled copy gives 3-4; unrelated photos 0-1."""
    from PIL import ImageOps
    height = max(round(width * dst.size[1] / dst.size[0]), 8)
    image = _detail(dst, width, height)
    boxes = ((0, 0, 1, 1), (.2, .2, .8, .8), (0, 0, .5, .5), (.5, 0, 1, .5), (0, .5, .5, 1), (.5, .5, 1, 1))
    found = []
    for mirrored in (False, True):
        s = ImageOps.mirror(src) if mirrored else src
        for l, t, r, b in boxes:
            crop = s.crop((round(l * s.size[0]), round(t * s.size[1]), round(r * s.size[0]), round(b * s.size[1])))
            for share in np.geomspace(0.2, 1.0, 20):
                tw = round(share * width * (r - l))
                th = round(tw * crop.size[1] / crop.size[0])
                if tw < 48 or th < 16 or tw > width or th > height:
                    continue
                tmpl = _detail(crop, tw, th)
                m = _zncc(image, tmpl)
                y, x = np.unravel_index(int(m.argmax()), m.shape)
                found.append((float(m[y, x]), tmpl, int(x), int(y)))
    found.sort(key=lambda f: -f[0])
    return max((_quarters_in_place(image, tmpl, x, y) for _, tmpl, x, y in found[:top]), default=0)


def _external_cosines(ids):
    """Centred cosine matrices of five cached feature sets, in train.jsonl order (skip when a cache is missing)."""
    specs = [("qwen3vl4b-tower@ebb281ec__px393216-fast", "val", "deep11mean"),
             ("qwen3vl4b-tower@ebb281ec__px393216-fast", "val", "mergermean"),
             ("siglip2-so400m-naflex1024@cc24074f__naflex1024-slow", "val", "pooled"),
             ("siglip2-so400m-384@dd658faa__stretch384-slow", "png", "pooled"),
             ("dinov2-reg-large-448@e4c89a4e__stretch448-nocrop-slow", "val", "cls")]
    with open(VAL / "idmap.csv", encoding="utf-8", newline="") as handle:
        sid_of = {r["image_id"]: r["sample_id"] for r in csv.DictReader(handle)}
    out = []
    for enc, src, feat in specs:
        folder = EMB / enc / src
        if not (folder / f"{feat}.npy").is_file():
            pytest.skip(f"임베딩 캐시가 없습니다: {enc}/{src}")
        listed = json.loads((folder / "ids.json").read_text(encoding="utf-8"))
        position = {sid_of.get(x, x): k for k, x in enumerate(listed[next(iter(listed))])}
        x = np.load(folder / f"{feat}.npy").astype(np.float64)[[position[s] for s in ids]]
        x -= x.mean(axis=0)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        out.append(x @ x.T)
    return out


@needs_train
@needs_val
@pytest.mark.slow
def test_cross_fold_pairs_ranked_highest_by_five_other_encoders_share_no_pixels(rows, ids):
    """The 20 cross-fold pairs (K=5, different groups) with the best worst-rank over five external feature sets.

    Control: S39C084 / S129003C050 (a linked crop) puts 4 of 4 quadrants in place.
    """
    cosines = _external_cosines(ids)
    n = len(ids)
    iu = np.triu_indices(n, 1)
    ranks = []
    for c in cosines:
        r = np.empty(len(iu[0]))
        r[np.argsort(-c[iu])] = np.arange(len(iu[0]))
        ranks.append(r)
    worst = np.max(ranks, axis=0)
    k5, group_of = folds(5), groups_file()
    pairs = []
    for o in np.argsort(worst):
        a, b = ids[iu[0][o]], ids[iu[1][o]]
        if group_of[a] != group_of[b] and k5[a] != k5[b]:
            pairs.append((a, b))
        if len(pairs) == 20:
            break
    image_of = {r["sample_id"]: r["image"] for r in rows}

    def check(a, b):
        ga, gb = _grey(TRAIN / image_of[a], 1400), _grey(TRAIN / image_of[b], 1400)
        return max(shared_region(ga, gb), shared_region(gb, ga))

    assert check("S39C084", "S129003C050") == 4
    found = {pair: check(*pair) for pair in pairs}
    assert [pair for pair, q in found.items() if q >= 3] == [], found


# ============================================================================= part 2: defects

def _with_holdout_meta(tmp_path, split):
    """A copy of the tiny test model whose kw_train_meta.json says it was trained with `split` held out."""
    model = tmp_path / "tiny_holdout"
    model.mkdir()
    for f in TINY.iterdir():
        (model / f.name).symlink_to(f)
    (model / "kw_train_meta.json").write_text(json.dumps({"format": 1, "split": split}) + "\n", encoding="utf-8")
    return model


@needs_val
@pytest.mark.skipif(not (TINY / "model.safetensors").is_file(), reason="data/tiny_qwen3vl 이 없습니다 (python -m kw.tiny_model)")
# Fixed 2026-11-28 (W3-SPL-1, kw.infer_val.train_overlap; regression tests in tests/test_infer_val_overlap.py).
def test_infer_val_stops_or_warns_when_scored_photos_were_training_photos(tmp_path, capsys):
    from kw import infer_val
    model = _with_holdout_meta(tmp_path, "folds_v1_k3_seed42:holdout0")
    k3 = folds(3)
    with open(VAL / "idmap.csv", encoding="utf-8", newline="") as handle:
        sample_of = {r["image_id"]: r["sample_id"] for r in csv.DictReader(handle)}
    first8 = [json.loads(line)["image_id"] for line in (VAL / "bench200" / "manifest.jsonl").read_text().splitlines()[:8]]
    assert sum(k3[sample_of[i]] != 0 for i in first8) >= 4           # most of them were in that adapter's training folds
    argv = ["--input-dir", str(VAL / "bench200"), "--limit", "8", "--model", str(model),
            "--prompt-file", str(REPO / "prompts" / "system_prompt_v1c_h.txt"), "--allow-cpu", "--max-new-tokens", "16",
            "--max-pixels", "65536", "--min-pixels", "16384", "--out", str(tmp_path / "run"),
            "--log-file", str(tmp_path / "log.jsonl")]
    try:
        code = infer_val.main(argv)
    except SystemExit as stop:
        code = stop.code
    printed = capsys.readouterr()
    assert code not in (0, None) or "주의" in printed.out + printed.err


# Fixed 2026-11-28 (W3-SPL-3, kw.groups._trigrams; regression test in tests/test_splits.py).
def test_two_empty_scene_notes_are_not_near_identical_sentences():
    from kw import groups
    assert groups.text_jaccard("", "") < groups.TEXT_JACCARD


@needs_train
@needs_val
@defect("low", "the rule of docs/분할기준.md 2 applied with each of five external feature sets (rank-mapped onto the visual "
               "scale, so each links 185-305 pairs against kw.groups' 214) links three pairs under all five that kw.groups "
               "leaves apart, each with the metadata the rule asks for: S73C020/S91C035 (1527x573 vs 1527x572, kw visual "
               "0.609; K=5 folds 4/3, K=3 1/0), S73C030/S129004C040 (both 1890x394, 0.560; K=5 2/4) and ADD00056/ADD00057 "
               "(adjacent ids, 0.598; K=3 1/2). A pixel template search finds no shared region (0-1 of 4 quadrants), so "
               "they are same-source shots, not copies; 15 more cross-fold pairs are linked by four of the five. "
               "Kept open on purpose (W3-SPL-2): listed as a known miss in docs/분할기준.md 8, because linking the three "
               "re-deals the folds of 828 (K=5) and 736 (K=3) photos to fix about six")
def test_pairs_every_external_encoder_links_under_the_documented_rule_share_a_group(rows, ids):
    data = pair_cache(ids)
    visual = np.maximum(data["sym"], data["crop"]).astype(np.float64)
    size, phash = data["size"].astype(int), data["phash"].astype(int)
    n = len(ids)
    iu = np.triu_indices(n, 1)
    v = visual[iu]
    by_rank = np.sort(v)[::-1]
    series = [re.fullmatch(r"(.*?)(\d+)", s).groups() for s in ids]

    def grams(text):
        text = re.sub(r"\s+", "", text)
        return frozenset(text[k:k + 3] for k in range(max(len(text) - 2, 1)))

    notes = [grams((r.get("notes") or {}).get("scene_note") or "") for r in rows]

    def agrees(i, j):
        union = len(notes[i] | notes[j])
        return (abs(size[i][0] - size[j][0]) <= 1 and abs(size[i][1] - size[j][1]) <= 1
                or series[i][0] == series[j][0] and abs(int(series[i][1]) - int(series[j][1])) <= 3
                or union and len(notes[i] & notes[j]) / union >= 0.20 or phash[i, j] <= 12)

    def linked(score):
        keep = score >= 0.72
        for o in np.flatnonzero((score >= 0.64) & ~keep):
            keep[o] = agrees(iu[0][o], iu[1][o])
        return keep

    every = np.ones(len(v), dtype=bool)
    for c in _external_cosines(ids):
        rank = np.empty(len(v), dtype=np.int64)
        rank[np.argsort(-c[iu])] = np.arange(len(v))
        every &= linked(by_rank[rank])
    group_of, k5, k3 = groups_file(), folds(5), folds(3)
    apart = [(ids[iu[0][o]], ids[iu[1][o]]) for o in np.flatnonzero(every) if group_of[ids[iu[0][o]]] != group_of[ids[iu[1][o]]]]
    straddling = [(a, b) for a, b in apart if k5[a] != k5[b] or k3[a] != k3[b]]
    assert straddling == [], straddling


def _poisson_sf(k, lam):
    return 1.0 - sum(exp(-lam) * lam ** i / factorial(i) for i in range(k))


@needs_train
# Fixed 2026-11-28 (W3-SPL-4: docs/분할기준.md 3-1 and 3-2 reworded; kw.groups evidence prints the ratios and p values).
def test_split_doc_s129_sentence_agrees_with_its_own_pair_table(ids):
    data = pair_cache(ids)
    visual = np.maximum(data["sym"], data["crop"]).astype(np.float64)
    snum = np.array([s.split("C", 1)[0] if re.fullmatch(r"S\d+C\d+", s) else "" for s in ids])
    in129 = np.isin(snum, [f"S129{k:03d}" for k in range(1, 8)])
    iu = np.triu_indices(len(ids), 1)
    a, b = iu
    cross = (snum[a] != "") & (snum[b] != "") & (snum[a] != snum[b])
    c129 = cross & in129[a] & in129[b]
    other = cross & ~c129
    v = visual[iu]
    k129, n129 = int((v[c129] >= 0.66).sum()), int(c129.sum())
    rate_other = float((v[other] >= 0.66).mean())
    p = _poisson_sf(k129, n129 * rate_other)
    claims = "어느 항목에서도 S12900x끼리가 다른 S번호끼리보다 가깝지 않았습니다" in (REPO / "docs" / "분할기준.md").read_text(encoding="utf-8")
    assert not (claims and k129 / n129 > 1.3 * rate_other and p < 0.05), (k129, n129, rate_other, p)
