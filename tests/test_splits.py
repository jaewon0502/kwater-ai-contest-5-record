"""Groups and folds (contract C4).

Proves, on the tracked files in splits/: every sample_id is assigned exactly once, no group spans
two folds, every major code has validation positives in every fold, and a rebuild from the cached
pair scores is byte-identical. Regression tests for the 2026-11-28 fixes: a 1 px size difference
counts as the same size (W2V-ADJ-1), the bands of composite sheets are linked to their sheets and
the pixel evidence for them holds (W2V-SHEET-1), and a cache is refused after a same-size content
change (W2V-CACHE-1). The pure-logic tests further down need neither photos nor the model.
"""
import hashlib
import json
import random
import subprocess
import sys

import numpy as np
import pytest

from kw import groups, splits
from kw.paths import REPO, TRAIN_JSONL
from kw.rt.codes import MAJOR_CODES

KS = (5, 3)
SEED = 42

needs_train = pytest.mark.skipif(not TRAIN_JSONL.is_file(), reason="train.jsonl is not present")
needs_splits = pytest.mark.skipif(not splits.GROUPS_CSV.is_file(), reason="splits/groups_v1.csv has not been built")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def rows():
    return groups.load_rows()


def pair_cache(rows):
    return groups.WORK / f"pairs_{groups.VERSION}_{groups._cache_key(rows)}.npz"


# ----------------------------------------------------------------------------- the tracked files

@needs_train
@needs_splits
def test_groups_file_lists_every_sample_once(rows):
    table = splits.load_group_rows()
    assert [r["sample_id"] for r in table] == [r["sample_id"] for r in rows]      # same ids, file order
    assert len(table) == len({r["sample_id"] for r in table}) == 1045
    assert set(table[0]) == {"sample_id", "group_id", "family", "rule"}
    members = {}
    for r in table:
        assert r["family"] == groups.family_of(r["sample_id"])
        members.setdefault(r["group_id"], []).append(r)
    for group_id, rs in members.items():
        assert rs[0]["sample_id"] == group_id                                      # named after its first photo
        assert {r["rule"] for r in rs} == {"neardup" if len(rs) > 1 else "single"}
    assert splits.load_groups() == {r["sample_id"]: r["group_id"] for r in table}


@needs_train
@needs_splits
@pytest.mark.parametrize("k", KS)
def test_folds_assign_every_sample_exactly_once(rows, k):
    path = splits.folds_path(k, SEED)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data) == ["version", "seed", "n_folds", "fold_of"]
    assert (data["version"], data["seed"], data["n_folds"]) == ("v1", SEED, k)
    assert list(data["fold_of"]) == [r["sample_id"] for r in rows]                 # JSON keys are unique by construction
    assert len(data["fold_of"]) == 1045
    assert set(data["fold_of"].values()) == set(range(k))
    assert splits.load_folds(path) == data["fold_of"]


@needs_train
@needs_splits
@pytest.mark.parametrize("k", KS)
def test_no_group_spans_two_folds(k):
    group_of = splits.load_groups()
    fold_of = splits.load_folds(splits.folds_path(k, SEED))
    folds_of_group = {}
    for sample_id, group_id in group_of.items():
        folds_of_group.setdefault(group_id, set()).add(fold_of[sample_id])
    assert all(len(folds) == 1 for folds in folds_of_group.values())


@needs_train
@needs_splits
@pytest.mark.parametrize("k", KS)
def test_every_major_code_has_validation_positives_in_every_fold(rows, k):
    fold_of = splits.load_folds(splits.folds_path(k, SEED))
    positives = splits.check(rows, splits.load_groups(), fold_of, k)
    assert set(positives) == set(MAJOR_CODES)
    for code, per_fold in positives.items():
        assert min(per_fold) >= 1, (code, per_fold)
        assert sum(per_fold) == sum(code in r["codes"] for r in rows)


@needs_train
@needs_splits
@pytest.mark.parametrize("k", KS)
def test_folds_are_balanced(rows, k):
    fold_of = splits.load_folds(splits.folds_path(k, SEED))
    sizes = [sum(1 for f in fold_of.values() if f == fold) for fold in range(k)]
    assert max(sizes) - min(sizes) <= 0.05 * len(rows) / k, sizes
    clear = [sum(1 for r in rows if r["status"] != "hazard" and fold_of[r["sample_id"]] == fold) for fold in range(k)]
    assert max(clear) - min(clear) <= 0.10 * sum(clear) / k, clear


@needs_train
@needs_splits
def test_default_loader_is_k5_seed42():
    assert splits.load_folds() == splits.load_folds(splits.folds_path(5, 42))
    assert splits.folds_path().name == "folds_v1_k5_seed42.json"


@needs_train
@needs_splits
def test_rebuild_is_byte_identical(rows, tmp_path):
    if not pair_cache(rows).is_file():
        pytest.skip("pair-score cache under data/work/splits is absent (python -m kw.splits build creates it)")
    for run in ("a", "b"):
        out = tmp_path / run
        out.mkdir()
        scores = groups.pair_scores(rows, log=None)
        group_of = groups.groups_from_links(rows, groups.find_links(rows, scores))
        groups.write_groups(rows, group_of, out / splits.GROUPS_CSV.name)
        for k in KS:
            fold_of = splits.make_folds(rows, group_of, k=k, seed=SEED)
            splits.write_folds(fold_of, k, SEED, out / splits.folds_path(k, SEED).name)
    names = [splits.GROUPS_CSV.name] + [splits.folds_path(k, SEED).name for k in KS]
    for name in names:
        assert sha256(tmp_path / "a" / name) == sha256(tmp_path / "b" / name), name        # run twice: same bytes
        assert sha256(tmp_path / "a" / name) == sha256(splits.GROUPS_CSV.parent / name), name  # and same as tracked


@needs_train
@needs_splits
def test_every_link_stays_inside_one_group_and_fold(rows):
    if not pair_cache(rows).is_file():
        pytest.skip("pair-score cache under data/work/splits is absent")
    links = groups.find_links(rows, groups.pair_scores(rows, log=None))
    group_of = splits.load_groups()
    assert links, "no near-duplicate link at all would mean the detector is not running"
    for k in KS:
        fold_of = splits.load_folds(splits.folds_path(k, SEED))
        for link in links:
            assert group_of[link["a"]] == group_of[link["b"]]
            assert fold_of[link["a"]] == fold_of[link["b"]]


# The unlinked pairs of the corroborated band found on 2026-11-28 (W2V-ADJ-1): sizes 1 px apart.
ONE_PIXEL_PAIRS = [
    ("S16C036", "S96C046"), ("S28C020", "S103C011"), ("S28C048", "S129001C028"), ("S82C001", "S87C034"),
    ("S87C034", "S91C044"), ("S91C044", "S129006C035"), ("SBE0001", "SBE0214"), ("SBE0048", "SBE0214"),
]


@needs_train
@needs_splits
def test_every_band_pair_whose_sizes_differ_by_one_pixel_is_grouped(rows):
    if not pair_cache(rows).is_file():
        pytest.skip("pair-score cache under data/work/splits is absent")
    scores = groups.pair_scores(rows, log=None)
    vis = groups.visual(scores)
    size = scores["size"].astype(np.int64)
    ids = [r["sample_id"] for r in rows]
    iu = np.triu_indices(len(ids), 1)
    band = (vis[iu] >= groups.T_WEAK) & (vis[iu] < groups.T_STRONG)
    one_px = np.abs(size[iu[0]] - size[iu[1]]).max(axis=1) == 1
    pairs = {(ids[i], ids[j]) for i, j in zip(iu[0][band & one_px].tolist(), iu[1][band & one_px].tolist())}
    assert set(ONE_PIXEL_PAIRS) <= pairs and len(pairs) == 10
    group_of = splits.load_groups()
    for k in KS:
        fold_of = splits.load_folds(splits.folds_path(k, SEED))
        assert [(a, b) for a, b in sorted(pairs) if group_of[a] != group_of[b] or fold_of[a] != fold_of[b]] == [], k


@needs_train
@needs_splits
def test_bands_of_composite_sheets_share_the_group_and_fold_of_their_sheet(rows):
    ids = {r["sample_id"] for r in rows}
    group_of = splits.load_groups()
    assert len(groups.PIXEL_LINKS) == 8
    for band, sheet, note in groups.PIXEL_LINKS:
        assert band in ids and sheet in ids and note
        assert group_of[band] == group_of[sheet], (band, sheet)
        for k in KS:
            assert splits.load_folds(splits.folds_path(k, SEED))[band] == splits.load_folds(splits.folds_path(k, SEED))[sheet]


@needs_train
def test_every_pixel_link_has_pixel_evidence_and_look_alikes_do_not(rows):
    """Each listed band is found in its sheet: 4/4 quarters in place, or a full-width row far above the rest."""
    index = {r["sample_id"]: k for k, r in enumerate(rows)}

    def grey(sid):
        return groups._grey(groups.TRAIN_DIR / rows[index[sid]]["image"])

    maps = {sheet: groups._sheet_maps(grey(sheet)) for sheet in sorted({s for _, s, _ in groups.PIXEL_LINKS})}
    for band, sheet, _ in groups.PIXEL_LINKS:
        peak, agree = groups.band_match(grey(band), maps[sheet])
        row_peak, row_sd = groups.band_isolation(grey(band), grey(sheet))
        assert (agree == 4 and peak >= 0.4) or (row_peak >= 0.2 and row_sd >= 20), (band, sheet, peak, agree, row_peak, row_sd)
    for band, sheet in (("S73C030", "S146C002"), ("S96C039", "S146C005"), ("S82C027", "S146C004")):   # wide, not cut out
        peak, agree = groups.band_match(grey(band), maps[sheet])
        row_peak, row_sd = groups.band_isolation(grey(band), grey(sheet))
        assert agree <= 1 and peak < 0.3 and row_peak < 0.15 and row_sd < 10, (band, sheet, peak, agree, row_peak, row_sd)


@needs_train
def test_split_doc_s_number_wording_matches_the_evidence_numbers(rows):
    """W3-SPL-4: 3-1 and 3-2 state the small excess they measure, and kw.groups evidence prints the same numbers."""
    if not pair_cache(rows).is_file():
        pytest.skip("pair-score cache under data/work/splits is absent")
    doc = (REPO / "docs" / "분할기준.md").read_text(encoding="utf-8")
    assert "거의 우연 수준" not in doc and "어느 항목에서도 S12900x끼리가 다른 S번호끼리보다 가깝지 않았습니다" not in doc
    table = groups.s_number_table(rows, groups.pair_scores(rows, log=None))
    for printed, written in (("관측 60장 대 기대 40.5장, 1.48배 (포아송 근사 p = 0.002)", "포아송 근사 p = 0.002"),
                             ("0.64 이상 41쌍 대 27.2쌍(1.51배, p = 0.008)", "0.64 이상 41쌍 대 기대 27.2쌍(p = 0.008)"),
                             ("0.66 이상 25쌍 대 14.8쌍(1.69배, p = 0.010)", "0.66 이상 25쌍 대 14.8쌍(p = 0.010)"),
                             ("0.68 이상 8쌍 대 8.0쌍", "0.68 이상은 8쌍 대 8.0쌍"),
                             ("0.72 이상 3쌍 대 2.3쌍", "강한 기준 이상은 3쌍 대 2.3쌍"),
                             ("기대 21.3장, p = 0.130", "기대 21.3장, p = 0.13")):
        assert printed in table, printed
        assert written in doc, written
    assert groups.poisson_sf(0, 3.0) == 1.0 and abs(groups.poisson_sf(1, 3.0) - (1 - np.exp(-3.0))) < 1e-12


# Pairs every one of five external encoders links under the rule of section 2 but kw.groups leaves apart
# (W3-SPL-2). Kept as known misses (docs/분할기준.md 8): linking them re-deals most of the folds.
CONSENSUS_MISSES = (("S73C020", "S91C035"), ("S73C030", "S129004C040"), ("ADD00056", "ADD00057"))


@needs_train
@needs_splits
def test_known_consensus_misses_are_listed_in_the_doc_and_still_apart(rows):
    doc = (REPO / "docs" / "분할기준.md").read_text(encoding="utf-8").split("## 8. 한계", 1)[1]
    group_of = splits.load_groups()
    for a, b in CONSENSUS_MISSES:
        assert f"{a}–{b}" in doc, (a, b)
        # When a rebuild joins one of them, this test fails: update the doc paragraph and this list together.
        assert group_of[a] != group_of[b], (a, b)


@needs_train
@needs_splits
def test_table_command_runs():
    done = subprocess.run([sys.executable, "-m", "kw.splits", "table"], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "### K=5" in done.stdout and "### K=3" in done.stdout
    assert "(!)" not in done.stdout                                                # no empty (fold, code) cell


# ----------------------------------------------------------------------------- pure logic

def test_id_parsing():
    assert groups.family_of("S18C077") == "S" and groups.s_number("S18C077") == "S18"
    assert groups.s_number("S129003C041") == "S129003"
    assert [groups.family_of(x) for x in ("stage3:T029", "ADD00058", "SBE0001", "CNEW000128", "SBC0003")] == \
        ["stage", "ADD", "SBE", "CNEW", "SBC"]
    assert groups.id_series("stage3:T029") == ("stage3:T", 29)
    assert groups.id_series("S129003C041") == ("S129003C", 41)
    with pytest.raises(ValueError):
        groups.family_of("X123")


def test_union_find_names_components_by_first_member():
    assert groups.components(6, [(4, 1), (1, 3), (0, 5)]) == [0, 1, 2, 1, 1, 0]
    rows = [{"sample_id": f"p{i}"} for i in range(4)]
    links = [{"i": 1, "j": 3}]
    assert groups.groups_from_links(rows, links) == {"p0": "p0", "p1": "p1", "p2": "p2", "p3": "p1"}


def test_a_one_pixel_size_difference_counts_as_the_same_size():
    assert groups.same_size((1926, 482), (1926, 481)) and groups.same_size((267, 200), (268, 201))
    assert not groups.same_size((1926, 482), (1926, 480)) and not groups.same_size((100, 100), (102, 100))
    rows = [{"sample_id": "S1C001", "scene_note": "가나다라"}, {"sample_id": "S2C050", "scene_note": "마바사아"}]
    scores = {"size": np.array([[1706, 1279], [1706, 1280]]), "phash": np.array([[0, 40], [40, 0]])}
    assert groups.corroboration(rows, scores, 0, 1) == ("size",)
    scores["size"][1] = (1706, 1281)
    assert groups.corroboration(rows, scores, 0, 1) == ()


def _toy_scores(n, sym_pairs=()):
    z = np.zeros((n, n), dtype=np.float32)
    sym = z.copy()
    for i, j, v in sym_pairs:
        sym[i, j] = sym[j, i] = v
    return {"sym": sym, "crop": z, "cls": z, "phash": np.full((n, n), 64, np.uint8), "dhash": np.full((n, n), 64, np.uint8),
            "size": np.array([[10 * (k + 1), 10] for k in range(n)]), "sha": [f"sha{k}" for k in range(n)]}


def test_pixel_links_join_their_pair_once():
    rows = [{"sample_id": s, "scene_note": ""} for s in ("A1", "B7", "C13")]
    links = groups.find_links(rows, _toy_scores(3), pixel_links=(("C13", "A1", "band"), ("A1", "Z9", "not in rows")))
    assert [(link["a"], link["b"], link["reason"]) for link in links] == [("A1", "C13", "pixel_band")]
    assert groups.groups_from_links(rows, links) == {"A1": "A1", "B7": "B7", "C13": "A1"}
    links = groups.find_links(rows, _toy_scores(3, [(0, 2, 0.9)]), pixel_links=(("C13", "A1", "band"),))
    assert [(link["a"], link["b"], link["reason"]) for link in links] == [("A1", "C13", "visual")]       # not twice


def test_a_cache_is_refused_after_a_same_size_content_change(tmp_path, monkeypatch):
    from PIL import Image
    photos = tmp_path / "train"
    photos.mkdir()
    rows = []
    for k in range(2):
        Image.fromarray(np.random.default_rng(k).integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(photos / f"p{k}.png")
        rows.append({"sample_id": f"S1C00{k}", "image": f"p{k}.png"})
    monkeypatch.setattr(groups, "TRAIN_DIR", photos)
    cache = tmp_path / "cache.npz"
    np.savez(cache, ids=np.array([r["sample_id"] for r in rows]),
             sha=np.array([groups._image_sha(photos / r["image"]) for r in rows]), size=np.zeros((2, 2), np.int32))
    assert groups._load_cache(cache, rows, log=None) is not None
    key = groups._cache_key(rows)
    data = bytearray((photos / "p1.png").read_bytes())
    data[-20] ^= 0xFF
    (photos / "p1.png").write_bytes(bytes(data))
    assert groups._cache_key(rows) == key                                         # the file name does not see it
    assert groups._load_cache(cache, rows, log=None) is None                      # the stored sha256 does
    assert groups._load_cache(cache, rows[:1], log=None) is None                  # nor does another id list pass


def test_text_jaccard():
    assert groups.text_jaccard("좁은 통로에 자재가 놓여 있다.", "좁은 통로에  자재가 놓여 있다.") == 1.0   # whitespace-insensitive
    assert groups.text_jaccard("좁은 통로에 자재가 놓여 있다.", "철골 보 사이에 데크가 없다.") < 0.1


@pytest.mark.parametrize("a, b", [("", ""), ("  ", ""), ("가", "가"), ("가 나", "가나"), ("", "좁은 통로")])
def test_missing_or_too_short_scene_notes_corroborate_nothing(a, b):
    """W3-SPL-3: two empty notes used to score 1.0 (the empty string's only 'trigram' was '')."""
    assert groups.text_jaccard(a, b) == 0.0
    rows = [{"sample_id": "S1C001", "scene_note": a}, {"sample_id": "S2C050", "scene_note": b}]
    scores = {"size": np.array([[640, 480], [800, 600]]), "phash": np.array([[0, 40], [40, 0]])}
    assert groups.corroboration(rows, scores, 0, 1) == ()
    links = groups.find_links(rows, _toy_scores(2, [(0, 1, 0.68)]), pixel_links=())
    assert links == []                                          # a weak-band pair with no metadata stays apart
    assert groups.text_jaccard("통로에", "통로에") == 1.0         # three characters are one trigram


def _texture(seed, size=(320, 240)):
    """A smooth random picture (low-pass noise), so that hashes behave as they do on photos."""
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(seed)
    noise = Image.fromarray(rng.integers(0, 256, (size[1] // 8, size[0] // 8, 3), dtype=np.uint8))
    return noise.resize(size, Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(2))


def test_hashes_survive_resizing_and_tell_pictures_apart():
    from PIL import Image
    a, b = _texture(1), _texture(2)
    pa, da = groups.image_hashes(a)
    pr, dr = groups.image_hashes(a.resize((640, 480), Image.Resampling.BILINEAR))
    pb, db = groups.image_hashes(b)
    assert pa.shape == (len(groups.REGIONS), 8) and len(groups.REGIONS) == 19
    assert groups.hamming(pa[:1], pr[:1])[0, 0] <= 4 and groups.hamming(da[:1], dr[:1])[0, 0] <= 6
    assert groups.hamming(pa[:1], pb[:1])[0, 0] >= 16 and groups.hamming(da[:1], db[:1])[0, 0] >= 16


def test_region_hash_matches_a_crop():
    a = _texture(3, size=(400, 400))
    left, top, right, bottom = groups.REGIONS[10 + 4]                              # centre region, half of each side
    assert (left, top, right, bottom) == (0.25, 0.25, 0.75, 0.75)
    crop = a.crop((100, 100, 300, 300))
    whole_of_crop = groups.image_hashes(crop)[0][:1]
    regions_of_a = groups.image_hashes(a)[0]
    distances = groups.hamming(regions_of_a, whole_of_crop)[:, 0]
    assert distances[14] <= 2 and distances[14] == distances.min()
    assert distances[0] >= 12                                                      # the whole frame does not match the crop


def test_vit_resize_keeps_aspect_in_patch_multiples():
    from PIL import Image
    for size in ((1024, 768), (300, 4000), (7127, 446), (149, 149)):
        out = groups._resize_for_vit(Image.new("RGB", size), 448)
        assert max(out.size) == 448 and out.size[0] % 14 == 0 and out.size[1] % 14 == 0 and min(out.size) >= 28


def _toy_rows(n_groups=60, seed=7):
    rng = random.Random(seed)
    rows, group_of = [], {}
    for g in range(n_groups):
        for m in range(rng.choice((1, 1, 1, 2, 3, 8))):
            sid = f"S{g}C{m:03d}"
            codes = tuple(c for c in MAJOR_CODES if rng.random() < 0.12)
            rows.append({"sample_id": sid, "family": "S", "status": "hazard" if codes else "no_visible_hazard", "codes": codes})
            group_of[sid] = f"g{g}"
    return rows, group_of


@pytest.mark.parametrize("k", (3, 5))
def test_make_folds_keeps_groups_whole_and_is_deterministic(k):
    rows, group_of = _toy_rows()
    first = splits.make_folds(rows, group_of, k=k, seed=SEED)
    assert first == splits.make_folds(rows, group_of, k=k, seed=SEED)
    assert list(first) == [r["sample_id"] for r in rows] and set(first.values()) == set(range(k))
    positives = splits.check(rows, group_of, first, k)                              # raises if a group is split
    assert all(min(per_fold) >= 1 for per_fold in positives.values())
    sizes = [list(first.values()).count(f) for f in range(k)]
    assert max(sizes) - min(sizes) <= 8                                             # largest toy group is 8 photos


def test_check_rejects_a_split_group():
    rows, group_of = _toy_rows()
    fold_of = splits.make_folds(rows, group_of, k=3, seed=SEED)
    victim = next(r["sample_id"] for r in rows if sum(1 for g in group_of.values() if g == group_of[r["sample_id"]]) > 1)
    fold_of[victim] = (fold_of[victim] + 1) % 3
    with pytest.raises(ValueError, match="spanning"):
        splits.check(rows, group_of, fold_of, 3)


def test_fold_file_round_trip(tmp_path):
    rows, group_of = _toy_rows()
    fold_of = splits.make_folds(rows, group_of, k=3, seed=1)
    path = splits.write_folds(fold_of, 3, 1, tmp_path / "folds.json")
    assert splits.load_folds(path) == fold_of
    assert path.read_bytes() == splits.write_folds(fold_of, 3, 1, tmp_path / "again.json").read_bytes()
