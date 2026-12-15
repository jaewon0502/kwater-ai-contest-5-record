"""Second, independent adversarial pass over the validation split and data/val (kw.groups, kw.splits, kw.evalinput).

    .venv/bin/python -m pytest tests/adversarial/test_adv_splits_indep.py -q                         # defects show as xfailed
    .venv/bin/python -m pytest tests/adversarial/test_adv_splits_indep.py -q --runxfail              # defects show as failures
    .venv/bin/python -m pytest tests/adversarial/test_adv_splits_indep.py -q -m "slow or not slow"   # plus the detector test (model, ~1 min)

Part 1 checks the decisions of docs/분할기준.md with signals kw.groups does not use: two other encoders whose
embeddings are cached under data/emb (SigLIP2 so400m, DINOv2-large with registers), decoded-pixel hashes and
label sentences. These pass.

Part 2 holds defects found on 2026-11-28 (second pass). Each test states the expected behaviour and is marked
xfail(strict=True): green while the defect is open, XPASS (red) once it is fixed. The one-pixel size defect and the
family disclosure were fixed the same day and their marks removed; the detector's sheet-panel blind spot stays
marked (kw.groups compensates with PIXEL_LINKS and docs/분할기준.md 4 and 8 state the limit).

Photos are handled by script only: nothing here prints or stores pixels or label text.
"""

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
TRAIN = REPO.parent / "00_원자료" / "data" / "kwater-train"
SPLITS = REPO / "splits"
VAL = REPO / "data" / "val"
WORK = REPO / "data" / "work" / "splits"
EMB = REPO / "data" / "emb"
SIGLIP = ("siglip2-so400m-384@dd658faa__stretch384-slow", "png", "pooled")
DINO_L = ("dinov2-reg-large-448@e4c89a4e__stretch448-nocrop-slow", "val", "cls")

needs_train = pytest.mark.skipif(not (TRAIN / "train.jsonl").is_file(), reason="학습 데이터(kwater-train)가 없습니다")


def defect(severity, text):
    return pytest.mark.xfail(strict=True, reason=f"{severity}: {text}")


@pytest.fixture(scope="module")
def rows():
    return [json.loads(line) for line in (TRAIN / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def ids(rows):
    return [r["sample_id"] for r in rows]


@pytest.fixture(scope="module")
def group_of():
    with open(SPLITS / "groups_v1.csv", encoding="utf-8", newline="") as handle:
        return {r["sample_id"]: r["group_id"] for r in csv.DictReader(handle)}


def folds(k):
    return json.loads((SPLITS / f"folds_v1_k{k}_seed42.json").read_text(encoding="utf-8"))["fold_of"]


@pytest.fixture(scope="module")
def scores(ids):
    files = sorted(WORK.glob("pairs_v1_*.npz"))
    if not files:
        pytest.skip("쌍 점수 캐시(data/work/splits)가 없습니다")
    data = np.load(files[-1], allow_pickle=False)
    if [str(x) for x in data["ids"]] != ids:
        pytest.skip("쌍 점수 캐시가 지금 train.jsonl 과 맞지 않습니다")
    return {"visual": np.maximum(data["sym"], data["crop"]).astype(np.float64), "size": data["size"].astype(np.int64)}


def cosine(ids, spec):
    """Cosine matrix of a cached embedding in train.jsonl order, or a skip."""
    enc, src, feat = spec
    folder = EMB / enc / src
    if not (folder / f"{feat}.npy").is_file() or not (VAL / "idmap.csv").is_file():
        pytest.skip(f"임베딩 캐시가 없습니다: {enc}/{src}")
    with open(VAL / "idmap.csv", encoding="utf-8", newline="") as handle:
        sid_of = {r["image_id"]: r["sample_id"] for r in csv.DictReader(handle)}
    listed = json.loads((folder / "ids.json").read_text(encoding="utf-8"))
    order = [sid_of.get(x, x) for x in listed[next(iter(listed))]]
    position = {s: k for k, s in enumerate(order)}
    x = np.load(folder / f"{feat}.npy").astype(np.float64)[[position[s] for s in ids]]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T


def nn_inside(sim, unit):
    """(photos whose nearest other photo is in the same unit, chance expectation) per unit value."""
    s = sim.copy()
    np.fill_diagonal(s, -9)
    nearest = s.argmax(axis=1)
    n = len(unit)
    out = {}
    for value in sorted(set(unit) - {""}):
        members = np.where(unit == value)[0]
        out[value] = (int(sum(unit[nearest[i]] == value for i in members)), len(members) * (len(members) - 1) / (n - 1), len(members))
    return out


# ============================================================================= part 1: decisions re-checked with other signals

@needs_train
def test_no_two_photos_decode_to_the_same_pixels(rows):
    """Byte hashes miss a re-saved copy; decoded RGB pixels plus size do not."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    digests = set()
    for r in rows:
        with Image.open(TRAIN / r["image"]) as handle:
            img = handle.convert("RGB")
        digests.add(hashlib.sha256(img.tobytes() + repr(img.size).encode()).hexdigest())
    assert len(digests) == len(rows)


@needs_train
def test_no_near_identical_label_sentence_between_two_photos(rows):
    """Every evidence / scene_evidence / scene_note sentence of 15+ characters against every other photo's: trigram Jaccard < 0.6."""
    sentences = []
    for k, r in enumerate(rows):
        target = r["target"]
        texts = [h["evidence"] for h in target["hazards"].values()] + [target.get("scene_evidence") or "", r["notes"].get("scene_note") or ""]
        for text in texts:
            for s in re.split(r"(?<=[.!?다])\s+", text):
                s = re.sub(r"\s+", "", s)
                if len(s) >= 15:
                    sentences.append((k, frozenset(s[i:i + 3] for i in range(len(s) - 2))))
    vocab = {}
    for _, grams in sentences:
        for g in grams:
            vocab.setdefault(g, len(vocab))
    m = np.zeros((len(sentences), len(vocab)), dtype=np.float32)
    for row, (_, grams) in enumerate(sentences):
        m[row, [vocab[g] for g in grams]] = 1
    inter = m @ m.T
    size = m.sum(axis=1)
    jac = inter / np.maximum(size[:, None] + size[None, :] - inter, 1)
    owner = np.array([k for k, _ in sentences])
    jac[owner[:, None] == owner[None, :]] = 0
    assert float(jac.max()) < 0.6


@needs_train
@pytest.mark.parametrize("spec", (SIGLIP, DINO_L), ids=("siglip2", "dinov2-large"))
def test_other_encoders_agree_the_s_number_is_not_a_visual_unit(ids, spec):
    """docs/분할기준.md 3-1 and 3-2 with an encoder kw.groups never saw: nearest neighbour inside the S number at
    chance level (dino-small: 60 vs 40.5), and S12900x pairs no closer than other cross-S pairs."""
    sim = cosine(ids, spec)
    snum = np.array([s.split("C")[0] if re.fullmatch(r"S\d+C\d+", s) else "" for s in ids])
    per = nn_inside(sim, snum)
    observed = sum(o for o, _, _ in per.values())
    expected = sum(e for _, e, _ in per.values())
    assert observed < 2 * expected                                     # 60-61 vs 40.5 for all three encoders
    in129 = np.isin(snum, [f"S129{k:03d}" for k in range(1, 8)])
    iu = np.triu_indices(len(ids), 1)
    both = (snum[iu[0]] != "") & (snum[iu[1]] != "") & (snum[iu[0]] != snum[iu[1]])
    c129 = both & in129[iu[0]] & in129[iu[1]]
    v = sim[iu]
    top = np.quantile(v[both], 0.999)
    assert (v[c129] >= top).mean() < 2 * (v[both & ~c129] >= top).mean()


@needs_train
@pytest.mark.parametrize("spec", (SIGLIP, DINO_L), ids=("siglip2", "dinov2-large"))
def test_stage_numbers_are_not_visual_units(ids, spec):
    """03_계획/리서치_판단 says stage grouping is revisited if the split evidence shows stage-number leakage: it does not."""
    sim = cosine(ids, spec)
    unit = np.array([s.split(":")[0] if s.startswith("stage") else "" for s in ids])
    for value, (observed, expected, size) in nn_inside(sim, unit).items():
        assert observed <= max(4 * expected, 0.15 * size), (value, observed, expected)


# ============================================================================= part 2: defects

# Unlinked pairs in the corroborated band [0.64, 0.72) whose pixel sizes differ by at most one pixel per side.
ONE_PIXEL_PAIRS = [
    ("S16C036", "S96C046"), ("S28C020", "S103C011"), ("S28C048", "S129001C028"), ("S82C001", "S87C034"),
    ("S87C034", "S91C044"), ("S91C044", "S129006C035"), ("SBE0001", "SBE0214"), ("SBE0048", "SBE0214"),
]


@needs_train
def test_one_pixel_size_pairs_are_what_the_defect_says(ids, scores):
    """The evidence itself (passes): these 8 pairs are in the band and differ by one pixel. Before the fix of
    2026-11-28 they were not grouped and straddled the K=5 folds; the test below now holds that."""
    index = {s: k for k, s in enumerate(ids)}
    for a, b in ONE_PIXEL_PAIRS:
        i, j = index[a], index[b]
        assert 0.64 <= scores["visual"][i, j] < 0.72
        diff = np.abs(scores["size"][i] - scores["size"][j])
        assert diff.max() == 1


@needs_train
def test_near_size_is_a_stronger_signal_than_equal_size_in_the_band(scores):
    """docs/분할기준.md 5-2's own test, applied to sizes 1-2 px apart: enrichment over the base rate in [0.64, 0.72)."""
    vis, size = scores["visual"], scores["size"]
    iu = np.triu_indices(len(size), 1)
    v = vis[iu]
    d = np.abs(size[iu[0]] - size[iu[1]])
    equal = d.max(axis=1) == 0
    near = (d.max(axis=1) <= 2) & ~equal
    band = (v >= 0.64) & (v < 0.72)
    enrich_equal = equal[band].mean() / equal.mean()
    enrich_near = near[band].mean() / near.mean()
    assert enrich_near > 2 * enrich_equal                               # 13.7x against 3.9x on 2026-11-28


# Fixed 2026-11-28 (W2V-ADJ-1): kw.groups.SIZE_TOLERANCE = 1. Before, the 8 pairs stayed unlinked and straddled the folds.
@needs_train
@pytest.mark.parametrize("k", (5, 3))
def test_defect_a_one_pixel_size_difference_counts_as_the_same_size(k):
    fold_of = folds(k)
    assert [(a, b) for a, b in ONE_PIXEL_PAIRS if fold_of[a] != fold_of[b]] == []


# Fixed 2026-11-28 (W2V-FAM-1): docs/분할기준.md 3-4 applies the 3-1 test to the families and section 8 lists the risk.
@needs_train
def test_defect_the_split_document_reports_the_family_clusters():
    text = (REPO / "docs" / "분할기준.md").read_text(encoding="utf-8")
    limits = text.split("## 8. 한계", 1)[1].split("## 9.", 1)[0]
    assert "ADD" in limits and "SBE" in limits


@needs_train
@pytest.mark.parametrize("spec", (SIGLIP, DINO_L), ids=("siglip2", "dinov2-large"))
def test_the_family_clusters_are_real(ids, spec):
    """The evidence for the defect above (passes)."""
    sim = cosine(ids, spec)
    unit = np.array([s[:3] if s.startswith(("ADD", "SBE")) else "" for s in ids])
    for value, (observed, expected, size) in nn_inside(sim, unit).items():
        assert observed >= 0.7 * size and observed >= 10 * expected, (value, observed, expected)


# --- sheet bands: a second method for the pairs of tests/adversarial/test_adv_splits.py::STRIPS -------------------

def _detail(gray, width, height):
    from PIL import Image, ImageFilter
    small = gray.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(small, np.float64) - np.asarray(small.filter(ImageFilter.GaussianBlur(2)), np.float64)


def _zncc(image, template):
    ih, iw = image.shape
    th, tw = template.shape
    t = template - template.mean()
    corr = np.fft.irfft2(np.fft.rfft2(image) * np.conj(np.fft.rfft2(t, s=image.shape)), s=image.shape)[:ih - th + 1, :iw - tw + 1]
    s1 = np.zeros((ih + 1, iw + 1)); s2 = np.zeros((ih + 1, iw + 1))
    s1[1:, 1:] = image.cumsum(0).cumsum(1); s2[1:, 1:] = (image * image).cumsum(0).cumsum(1)

    def window(table):
        return table[th:, tw:] - table[:-th, tw:] - table[th:, :-tw] + table[:-th, :-tw]

    a, b = window(s1), window(s2)
    return corr / (np.sqrt(np.maximum(b - a * a / template.size, 1e-9)) * np.sqrt((t * t).sum()) + 1e-12)


def quarter_test(rows, strip_id, sheet_id, tw=160):
    """Best place of the strip inside the sheet (strip at width tw, sheet at 30-100% coverage), then how many of the
    strip's four quarters find their own best match within 3 px of the place the whole strip predicts."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    image_of = {r["sample_id"]: r["image"] for r in rows}
    with Image.open(TRAIN / image_of[strip_id]) as handle:
        strip = handle.convert("L")
    with Image.open(TRAIN / image_of[sheet_id]) as handle:
        sheet = handle.convert("L")
    th = max(int(round(tw * strip.size[1] / strip.size[0])), 8)
    template = _detail(strip, tw, th)
    best = (-1.0, None)
    for share in np.geomspace(0.3, 1.0, 40):
        w = int(round(tw / share)); h = int(round(w * sheet.size[1] / sheet.size[0]))
        if h < th or w < tw:
            continue
        image = _detail(sheet, w, h)
        m = _zncc(image, template)
        y, x = np.unravel_index(int(m.argmax()), m.shape)
        if m[y, x] > best[0]:
            best = (float(m[y, x]), (image, x, y))
    image, x, y = best[1]
    agree = 0
    for qy in (0, 1):
        for qx in (0, 1):
            sub = template[qy * th // 2:(qy + 1) * th // 2, qx * tw // 2:(qx + 1) * tw // 2]
            py, px = np.unravel_index(int(_zncc(image, sub).argmax()), (image.shape[0] - sub.shape[0] + 1, image.shape[1] - sub.shape[1] + 1))
            agree += abs(px - (x + qx * tw // 2)) <= 3 and abs(py - (y + qy * th // 2)) <= 3
    return best[0], agree


SHEET_BANDS = [("S82C027", "S146C002"), ("S129002C036", "S146C002"), ("S28C042", "S146C004"), ("S87C040", "S146C006"),
               ("S129002C029", "S146C005"), ("S129006C038", "S146C005")]


@needs_train
def test_sheet_bands_are_confirmed_by_a_second_method(rows):
    """6 of the 8 strip/sheet pairs: all four quarters land where the whole strip does (other wide photos inside the
    same sheets: never more than 1 of 4, peak <= 0.23 in 30 trials on 2026-11-28)."""
    for strip_id, sheet_id in SHEET_BANDS:
        peak, agree = quarter_test(rows, strip_id, sheet_id)
        assert agree == 4 and peak >= 0.4, (strip_id, sheet_id, peak, agree)
    for strip_id, sheet_id in (("S73C030", "S146C002"), ("S96C039", "S146C005")):          # unrelated wide photos
        peak, agree = quarter_test(rows, strip_id, sheet_id)
        assert agree <= 1 and peak < 0.3, (strip_id, sheet_id, peak, agree)


@needs_train
@pytest.mark.slow
@defect("medium", "kw.groups' score links a photo to a 1x3 sheet that contains it as one panel in 3 of 41 cases "
                  "(the corroborated band cannot rescue it: a sheet never has its panel's pixel size). The data holds 78 sheet-shaped "
                  "photos (w/h >= 2.2: 13 at 2048x512, 13 at 2592x388/389, ...), and docs/분할기준.md 8 only warns about "
                  "crops smaller than a third of a side")
def test_defect_a_photo_and_a_sheet_that_contains_it_are_linked():
    torch = pytest.importorskip("torch")
    from PIL import Image
    from kw import groups
    if not (groups.DINO_DIR / "model.safetensors").is_file():
        pytest.skip("models/dinov2-small 이 없습니다")
    Image.MAX_IMAGE_PIXELS = None
    rows = groups.load_rows()
    feats = groups.extract_features(rows)
    model = groups._load_dino()
    lo, hi = groups.SCALES

    def cached(i, s):
        a, b = feats[f"off{s}"][i], feats[f"off{s}"][i + 1]
        return torch.from_numpy(feats[f"tok{s}"][a:b].astype(np.float32))

    linked = total = 0
    for i in range(0, len(rows), 26):
        with Image.open(groups.TRAIN_DIR / rows[i]["image"]) as handle:
            img = handle.convert("RGB")
        w, h = img.size
        sheet = Image.new("RGB", (3 * w, h), "white")
        for slot, k in enumerate(((i + 10) % len(rows), None, (i + 17) % len(rows))):
            if k is None:
                sheet.paste(img, (slot * w, 0))
                continue
            with Image.open(groups.TRAIN_DIR / rows[k]["image"]) as handle:
                sheet.paste(handle.convert("RGB").resize((w, h)), (slot * w, 0))
        e = groups._embed(model, sheet)
        with torch.inference_mode():
            sym, crop = groups._pair_score(cached(i, lo), cached(i, hi), torch.from_numpy(e[lo][2].astype(np.float32)),
                                           torch.from_numpy(e[hi][2].astype(np.float32)))
        linked += max(sym, crop) >= groups.T_STRONG
        total += 1
    assert total == 41
    assert linked / total >= 0.9, f"{linked}/{total}"
