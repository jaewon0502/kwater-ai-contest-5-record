"""Adversarial checks of the validation split and of data/val (kw.groups, kw.splits, kw.evalinput).

    .venv/bin/python -m pytest tests/adversarial/test_adv_splits.py -q                           # known defects show as xfailed
    .venv/bin/python -m pytest tests/adversarial/test_adv_splits.py -q --runxfail                # known defects show as failures
    .venv/bin/python -m pytest tests/adversarial/test_adv_splits.py -q -m "slow or not slow"     # plus the detector test (model, 1 min)

Part 1 recomputes what docs/분할기준.md and docs/검증입력_만들기.md promise, from train.jsonl, the photos and the
tracked files, without calling kw: every sample once, no group in two folds, every major code in every
validation fold, the image_id formula, JPEG size = PNG size for all 1,045, truth = label apart from image_id,
no byte-identical photo and no shared label sentence anywhere, and the grouping rule re-implemented from
the cached pair scores.

Part 2 holds the defects found on 2026-11-28. Each test states the behaviour that was expected and is marked
xfail(strict=True): the suite stays green while the defect is open and turns red (XPASS) when it is fixed,
which is the moment to delete the mark. The strip/sheet defects were fixed on 2026-11-28 (kw.groups.PIXEL_LINKS)
and their marks removed, the vlm.py one too (W3-SPL-1); the detector and family marks stay (see the reasons).

Photos are handled by script only: nothing here prints or stores pixels or label text.
"""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
TRAIN = REPO.parent / "00_원자료" / "data" / "kwater-train"
SPLITS = REPO / "splits"
VAL = REPO / "data" / "val"
WORK = REPO / "data" / "work" / "splits"

# Typed out from the rules (출력 형식 > 위험 유형 코드); the three with one training photo each are left out of "major".
ALL = ["fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting", "electrical_energy", "drowning_inundation",
       "fire_explosion", "confined_space", "chemical_exposure", "thermal_weather", "other"]
MAJOR = [c for c in ALL if c not in ("drowning_inundation", "confined_space", "thermal_weather")]

needs_train = pytest.mark.skipif(not (TRAIN / "train.jsonl").is_file(), reason="학습 데이터(kwater-train)가 없습니다")
needs_val = pytest.mark.skipif(not (VAL / "idmap.csv").is_file(), reason="data/val 을 아직 만들지 않았습니다")


def defect(severity, text):
    return pytest.mark.xfail(strict=True, reason=f"{severity}: {text}")


@pytest.fixture(scope="module")
def rows():
    return [json.loads(line) for line in (TRAIN / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def group_of():
    with open(SPLITS / "groups_v1.csv", encoding="utf-8", newline="") as handle:
        return {r["sample_id"]: r["group_id"] for r in csv.DictReader(handle)}


def folds(k):
    return json.loads((SPLITS / f"folds_v1_k{k}_seed42.json").read_text(encoding="utf-8"))["fold_of"]


def pair_scores(rows):
    """The cached kw.groups score matrices, or a skip. (A from-scratch rebuild gave the same bits on 2026-11-28.)"""
    files = sorted(WORK.glob("pairs_v1_*.npz"))
    if not files:
        pytest.skip("쌍 점수 캐시(data/work/splits)가 없습니다")
    data = np.load(files[-1], allow_pickle=False)
    if [str(x) for x in data["ids"]] != [r["sample_id"] for r in rows]:
        pytest.skip("쌍 점수 캐시가 지금 train.jsonl 과 맞지 않습니다")
    return data


# ============================================================================= part 1: the promises, recomputed

@needs_train
@pytest.mark.parametrize("k", (5, 3))
def test_every_sample_once_and_no_group_in_two_folds(rows, group_of, k):
    ids = [r["sample_id"] for r in rows]
    raw = (SPLITS / f"folds_v1_k{k}_seed42.json").read_text(encoding="utf-8")
    keys = [key for key, _ in dict(json.loads(raw, object_pairs_hook=lambda pairs: pairs))["fold_of"]]
    assert keys == ids and len(set(keys)) == 1045                      # no duplicate key hidden by the JSON parser
    fold_of = folds(k)
    assert set(fold_of.values()) == set(range(k))
    assert list(group_of) == ids
    spans = defaultdict(set)
    for sid in ids:
        spans[group_of[sid]].add(fold_of[sid])
    assert [g for g, fs in spans.items() if len(fs) > 1] == []
    first = {}
    for sid in ids:
        first.setdefault(group_of[sid], sid)
    assert all(g == sid for g, sid in first.items())                   # a group is named after its first photo


@needs_train
@pytest.mark.parametrize("k", (5, 3))
def test_every_major_code_has_positives_in_every_validation_fold(rows, k):
    fold_of = folds(k)
    count = {code: [0] * k for code in MAJOR}
    for r in rows:
        for code in r["target"]["hazards"]:
            if code in count:
                count[code][fold_of[r["sample_id"]]] += 1
    assert min(min(v) for v in count.values()) >= 3                    # the smallest cell is chemical_exposure, 3 photos
    sizes = Counter(fold_of.values())
    assert max(sizes.values()) - min(sizes.values()) <= 1


@needs_train
def test_no_identical_photo_and_no_shared_label_sentence(rows):
    """Byte-identical files and copied label sentences would be the cheapest leak; the provided set has neither."""
    digests = {hashlib.sha256((TRAIN / r["image"]).read_bytes()).hexdigest() for r in rows}
    assert len(digests) == len(rows)
    seen = Counter()
    for r in rows:
        target = r["target"]
        texts = [h.get(key, "") for h in target["hazards"].values() for key in ("evidence", "prevention")]
        texts += [target.get("scene_evidence", ""), (r.get("notes") or {}).get("scene_note", "")]
        seen.update({re.sub(r"\s+", "", t) for t in texts if t})
    assert [t for t, n in seen.items() if n > 1] == []


@needs_train
def test_grouping_rule_reimplemented_from_the_scores_gives_the_tracked_groups(rows, group_of):
    """docs/분할기준.md section 2, written again from the text: >= 0.72, or >= 0.64 with one metadata agreement
    (pixel size within 1 px per side since 2026-11-28), plus the bands of composite sheets (STRIPS below)."""
    data = pair_scores(rows)
    visual = np.maximum(data["sym"], data["crop"])
    size, phash = data["size"], data["phash"]
    ids = [r["sample_id"] for r in rows]

    def grams(text):
        text = re.sub(r"\s+", "", text)
        return frozenset(text[i:i + 3] for i in range(max(len(text) - 2, 1)))

    notes = [grams((r.get("notes") or {}).get("scene_note") or "") for r in rows]
    series = [re.fullmatch(r"(.*?)(\d+)", sid).groups() for sid in ids]
    parent = list(range(len(ids)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n_links = 0
    for i, j in zip(*np.where(np.triu(visual >= 0.64, 1))):
        i, j = int(i), int(j)
        if visual[i, j] < 0.72:
            union = len(notes[i] | notes[j])
            agrees = (abs(int(size[i][0]) - int(size[j][0])) <= 1 and abs(int(size[i][1]) - int(size[j][1])) <= 1
                      or (series[i][0] == series[j][0] and abs(int(series[i][1]) - int(series[j][1])) <= 3)
                      or (union and len(notes[i] & notes[j]) / union >= 0.20)
                      or int(phash[i, j]) <= 12)
            if not agrees:
                continue
        n_links += 1
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    assert n_links == 214
    index = {sid: k for k, sid in enumerate(ids)}
    for strip, sheet, _ in STRIPS:
        a, b = find(index[strip]), find(index[sheet])
        if a != b:
            parent[max(a, b)] = min(a, b)
    assert {sid: ids[find(i)] for i, sid in enumerate(ids)} == group_of


@needs_train
@needs_val
def test_data_val_ids_sizes_and_truth_match_the_sources(rows):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    by_id = {r["sample_id"]: r for r in rows}
    with open(VAL / "idmap.csv", encoding="utf-8", newline="") as handle:
        idmap = list(csv.DictReader(handle))
    assert sorted(r["sample_id"] for r in idmap) == sorted(by_id)
    fold5 = folds(5)
    truth_all = (VAL / "all" / "truth.jsonl").read_text(encoding="utf-8").split("\n")
    assert truth_all[-1] == "" and len(truth_all) == 1046
    seen = 0
    for rec, line in zip(idmap, truth_all):
        sid = rec["sample_id"]
        assert rec["image_id"] == hashlib.md5(("kwater-val-v1:" + sid).encode("utf-8")).hexdigest()
        assert int(rec["fold"]) == fold5[sid] and rec["source_image"] == by_id[sid]["image"]
        with Image.open(VAL / f"fold{rec['fold']}" / "images" / (rec["image_id"] + ".jpg")) as jpg:
            jpg_size, jpg_format = jpg.size, jpg.format
        with Image.open(TRAIN / rec["source_image"]) as png:
            assert jpg_size == png.size == (int(rec["width"]), int(rec["height"])) and jpg_format == "JPEG"
        expected = dict(by_id[sid]["target"], image_id=rec["image_id"])
        assert line == json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
        seen += 1
    assert seen == 1045
    for k in range(5):
        want = [r["image_id"] for r in idmap if r["fold"] == str(k)]
        manifest = (VAL / f"fold{k}" / "manifest.jsonl").read_text(encoding="utf-8")
        assert manifest == "".join('{"image_id":"%s"}\n' % i for i in want)
        assert sorted(p.name for p in (VAL / f"fold{k}" / "images").iterdir()) == [i + ".jpg" for i in want]


@needs_train
@needs_val
def test_bench200_is_200_photos_with_the_label_mix_of_the_whole_set(rows):
    ids = {json.loads(line)["image_id"] for line in (VAL / "bench200" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()}
    assert len(ids) == 200
    chosen = [r for r in rows if hashlib.md5(("kwater-val-v1:" + r["sample_id"]).encode("utf-8")).hexdigest() in ids]
    assert len(chosen) == 200
    for code in ALL:
        whole = sum(code in r["target"]["hazards"] for r in rows)
        got = sum(code in r["target"]["hazards"] for r in chosen)
        assert abs(got - whole * 200 / 1045) <= 0.5, code
    no_visible = sum(r["target"]["status"] != "hazard" for r in chosen)
    assert abs(no_visible - 315 * 200 / 1045) <= 1.0


# ============================================================================= part 2: defects

# --- pixel evidence used by the strip tests (numpy only) -------------------------------------------------------

def _detail(gray, width):
    """Fine detail of a grey photo at the given width: the picture minus its blurred copy."""
    from PIL import Image, ImageFilter
    w, h = gray.size
    small = gray.resize((width, max(int(round(h * width / w)), 8)), Image.Resampling.LANCZOS)
    return np.asarray(small, np.float64) - np.asarray(small.filter(ImageFilter.GaussianBlur(3)), np.float64)


def _zncc_map(image, template):
    """Zero-mean normalised cross-correlation of the template at every position where it fits inside the image."""
    ih, iw = image.shape
    th, tw = template.shape
    t = template - template.mean()
    corr = np.fft.irfft2(np.fft.rfft2(image) * np.conj(np.fft.rfft2(t, s=image.shape)), s=image.shape)[:ih - th + 1, :iw - tw + 1]
    pad = np.zeros((ih + 1, iw + 1))
    pad2 = np.zeros((ih + 1, iw + 1))
    pad[1:, 1:] = image.cumsum(0).cumsum(1)
    pad2[1:, 1:] = (image * image).cumsum(0).cumsum(1)

    def window_sum(table):
        return table[th:, tw:] - table[:-th, tw:] - table[th:, :-tw] + table[:-th, :-tw]

    s1, s2 = window_sum(pad), window_sum(pad2)
    var = np.maximum(s2 - s1 * s1 / template.size, 1e-9)
    return corr / (np.sqrt(var) * np.sqrt((t * t).sum()) + 1e-12)


def strip_evidence(rows, strip_id, sheet_id):
    """(peak, how many standard deviations the peak stands above every other vertical position).

    The strip is searched in the sheet at 80-100% of the sheet's width. Two unrelated photos give a peak below
    0.25 and no isolated maximum; a strip cut out of the sheet gives one sharp peak.
    """
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    image_of = {r["sample_id"]: r["image"] for r in rows}
    with Image.open(TRAIN / image_of[strip_id]) as handle:
        strip = handle.convert("L")
    with Image.open(TRAIN / image_of[sheet_id]) as handle:
        sheet = handle.convert("L")
    template = _detail(strip, 384)
    best = (-1.0, 0.0)
    for share in np.arange(0.80, 1.0001, 0.01):
        image = _detail(sheet, int(round(384 / share)))
        if image.shape[0] < template.shape[0] or image.shape[1] < template.shape[1]:
            continue
        per_row = _zncc_map(image, template).max(axis=1)
        top = int(per_row.argmax())
        rest = per_row[np.abs(np.arange(len(per_row)) - top) > template.shape[0] // 2]
        if per_row[top] > best[0] and len(rest) > 20:
            best = (float(per_row[top]), float((per_row[top] - rest.mean()) / max(rest.std(), 1e-6)))
    return best


# Training photos that are horizontal bands of the composite sheets S146C002/4/5/6 (found by a search of every
# panorama-shaped photo against every taller photo). kw.groups scores them 0.42-0.67, so none is linked.
STRIPS = [
    ("S82C027", "S146C002", 0.6), ("S129002C036", "S146C002", 0.6), ("S28C042", "S146C004", 0.4), ("S129006C047", "S146C005", 0.35),
    ("stage6:Q053", "S146C006", 0.15), ("S87C040", "S146C006", 0.15), ("S129002C029", "S146C005", 0.15), ("S129006C038", "S146C005", 0.15),
]


@needs_train
@pytest.mark.parametrize("strip_id,sheet_id,min_peak", STRIPS, ids=[f"{a}-in-{b}" for a, b, _ in STRIPS])
def test_the_strips_really_are_cut_out_of_the_sheets(rows, strip_id, sheet_id, min_peak):
    """The evidence itself (passes): an isolated correlation peak of the strip's fine detail inside the sheet."""
    peak, sd_above = strip_evidence(rows, strip_id, sheet_id)
    assert peak >= min_peak and sd_above >= 10, (peak, sd_above)


@needs_train
def test_an_unrelated_strip_gives_no_peak(rows):
    peak, sd_above = strip_evidence(rows, "S82C027", "S146C004")       # a strip of another sheet
    assert peak < 0.15 and sd_above < 10, (peak, sd_above)


# Fixed 2026-11-28 (W2V-SHEET-1): the 8 pairs are kw.groups.PIXEL_LINKS. Before, kw.groups scored them 0.42-0.67,
# linked none, and all 8 straddled the K=5 folds (4 of 8 in K=3).
@needs_train
@pytest.mark.parametrize("k", (5, 3))
def test_defect_a_strip_and_its_sheet_are_in_the_same_fold(group_of, k):
    fold_of = folds(k)
    apart = [(a, b) for a, b, _ in STRIPS if fold_of[a] != fold_of[b]]
    assert apart == []


@needs_train
def test_defect_a_strip_and_its_sheet_are_in_the_same_group(group_of):
    assert [(a, b) for a, b, _ in STRIPS if group_of[a] != group_of[b]] == []


@needs_train
@pytest.mark.slow
@defect("medium", "kw.groups links a full-width strip (25% of the height, i.e. a quarter of the area) to its own source in "
                  "about 1 case in 8, while docs/분할기준.md says every crop down to a quarter of the area passes the strong "
                  "threshold. 77 training photos (7.4%) have this panorama shape")
def test_defect_detector_links_a_full_width_strip_to_its_source():
    import random
    torch = pytest.importorskip("torch")
    from PIL import Image
    from kw import groups
    if not (groups.DINO_DIR / "model.safetensors").is_file():
        pytest.skip("models/dinov2-small 이 없습니다")
    Image.MAX_IMAGE_PIXELS = None
    rows = groups.load_rows()
    model = groups._load_dino()
    lo, hi = groups.SCALES
    rng = random.Random(0)
    linked = total = 0
    for i in range(0, len(rows), 52):
        with Image.open(groups.TRAIN_DIR / rows[i]["image"]) as handle:
            img = handle.convert("RGB")
        w, h = img.size
        if w / h > 2 or h < 4 * 4 * groups.PATCH:
            continue
        band = max(int(h * 0.25), 2 * groups.PATCH)
        top = int(rng.random() * (h - band + 1))
        a, b = groups._embed(model, img), groups._embed(model, img.crop((0, top, w, top + band)))
        with torch.inference_mode():
            sym, crop = groups._pair_score(*(torch.from_numpy(e[s][2].astype(np.float32)) for e in (a, b) for s in (lo, hi)))
        linked += max(sym, crop) >= groups.T_STRONG
        total += 1
    assert total >= 15
    assert linked / total >= 0.9, f"{linked}/{total}"


@needs_train
@defect("high", "source families ADD (67 photos) and SBE (29) are tight visual clusters by the test of docs/분할기준.md 3-1 "
                "(nearest neighbour inside the family: 61% and 90% with kw.groups' own score, chance 6% and 3%) and hold 84% of "
                "fire_explosion, 84% of chemical_exposure and 62% of electrical_energy positives, yet they are spread over all "
                "folds and the document does not report it. A linear probe loses 3.9-5.7 points of Macro F1 x 70 when a photo "
                "of these families is predicted without its family in the training folds")
@pytest.mark.parametrize("family,chance", [("ADD", 66 / 1044), ("SBE", 28 / 1044)])
def test_defect_a_family_that_is_a_visual_unit_stays_in_one_fold(rows, family, chance):
    data = pair_scores(rows)
    visual = np.maximum(data["sym"], data["crop"]).astype(np.float64)
    np.fill_diagonal(visual, -1.0)
    ids = [r["sample_id"] for r in rows]
    members = [i for i, sid in enumerate(ids) if sid.startswith(family)]
    nearest = visual.argmax(axis=1)
    inside = sum(ids[nearest[i]].startswith(family) for i in members) / len(members)
    fold_of = folds(5)
    is_a_unit = inside >= 5 * chance and inside >= 0.5                 # the document's own test, with a wide margin
    n_folds = len({fold_of[ids[i]] for i in members})
    assert not (is_a_unit and n_folds > 1), f"{family}: nearest neighbour inside the family {inside:.0%}, folds {n_folds}"


@needs_train
# Fixed 2026-11-28 (W3-SPL-1): vlm.py documents --folds-file/--fold, and kw.infer_val stops before scoring training photos.
def test_defect_the_documented_fold_folder_holds_no_training_photo_of_the_default_holdout():
    documented = "--input-dir data/val/fold0" in (REPO / "kw" / "rt" / "vlm.py").read_text(encoding="utf-8")
    k5, k3 = folds(5), folds(3)
    trained_on = sum(1 for sid, fold in k5.items() if fold == 0 and k3[sid] != 0)
    assert not (documented and trained_on), f"{trained_on} of {sum(f == 0 for f in k5.values())} photos"
