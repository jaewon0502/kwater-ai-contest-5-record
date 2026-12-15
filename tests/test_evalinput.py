"""Evaluation-shaped validation input (contracts C2 and C3).

Three layers:
* pure logic and a synthetic training set made in tmp_path (always run, no provided data needed);
* the ten kit samples against the recovered JPEG setting (needs the kit photos and the training photos);
* the tree built by `python -m kw.evalinput build` in data/val (needs that tree; skipped until it is built).

The full byte-for-byte rebuild of all 1,045 photos takes about half a minute, so in pytest it carries
the marker `slow` (`make test-all`); `python -m kw.evalinput verify --rebuild` is the same check by command.
Without it, every text file and every tenth JPEG are still regenerated and compared.
"""
import csv
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image, ImageCms, JpegImagePlugin

from kw import evalinput, kitcheck, paths, splits
from kw.rt.codes import ALL_CODES
from kw.rt.risk import build_risk_level

HEX32 = re.compile(r"[0-9a-f]{32}")


# ----------------------------------------------------------------------------- a synthetic training set

def _photo(path, width, height, seed, mode="RGB", **save):
    """A noise-plus-gradient picture: content that JPEG really has to quantise."""
    rng = np.random.default_rng(seed)
    base = np.linspace(0, 255, width)[None, :, None] * np.ones((height, 1, 3))
    pixels = np.clip(base * 0.5 + rng.integers(0, 128, (height, width, 3)), 0, 255).astype(np.uint8)
    Image.fromarray(pixels).convert(mode).save(path, "PNG", **save)


def _hazard(sample_id, codes):
    hazards = {}
    for n, code in enumerate(codes):
        hazards[code] = {"evidence": f"{code} 근거 문장.", "prevention": "예방 조치 문장.",
                         "references": [{"kind": "law", "id": "OSH-3"}], "risk_level": build_risk_level(2 + n, 1 + n)}
    return {"schema_version": "1.0", "image_id": sample_id, "status": "hazard", "hazards": hazards}


def _clear(sample_id):
    return {"schema_version": "1.0", "image_id": sample_id, "status": "no_visible_hazard", "hazards": {},
            "scene_evidence": "보행 통로에 적치물이 없다."}


SYNTHETIC = [   # sample_id, (width, height), codes, fold, group
    ("S1C001", (37, 23), ("slip_trip",), 0, "S1C001"),
    ("S1C002", (64, 48), (), 1, "S1C002"),
    ("S2C001", (17, 90), ("fall_height", "other"), 2, "S2C001"),
    ("S2C002", (128, 96), (), 0, "S2C002"),
    ("stage1:T001", (33, 33), ("electrical_energy",), 1, "stage1:T001"),
    ("stage1:T002", (50, 31), ("slip_trip", "fall_height", "struck_by_lifting"), 1, "stage1:T001"),
    ("ADD00001", (80, 45), ("fire_explosion",), 2, "ADD00001"),
    ("ADD00002", (45, 80), ("chemical_exposure",), 0, "ADD00002"),
    ("SBE0001", (16, 16), ("electrical_energy", "slip_trip"), 2, "SBE0001"),
    ("CNEW000001", (99, 21), (), 2, "CNEW000001"),
    ("S3C001", (1, 1), ("other",), 0, "S3C001"),
    ("S3C002", (255, 3), ("caught_in_machine",), 1, "S3C002"),
]


def make_raw(root, entries=SYNTHETIC, k=3):
    """Lay out <root>/kwater-train like the provided data and return the argument set for build()/verify()."""
    train = root / "kwater-train"
    (train / "images").mkdir(parents=True)
    lines, fold_of, group_rows = [], {}, []
    for n, (sample_id, size, codes, fold, group) in enumerate(entries, 1):
        image = f"images/{n:06d}.png"
        _photo(train / image, size[0], size[1], seed=n)
        target = _hazard(sample_id, codes) if codes else _clear(sample_id)
        lines.append(json.dumps({"sample_id": sample_id, "image": image, "target": target, "notes": {}}, ensure_ascii=False))
        fold_of[sample_id] = fold
        group_rows.append(f"{sample_id},{group},S,single")
    (train / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    folds = root / f"folds_test_k{k}.json"
    folds.write_text(json.dumps({"version": "test", "seed": 42, "n_folds": k, "fold_of": fold_of}), encoding="utf-8")
    groups = root / "groups_test.csv"
    groups.write_text("sample_id,group_id,family,rule\n" + "\n".join(group_rows) + "\n", encoding="utf-8")
    return {"folds_path": folds, "groups_path": groups, "train_jsonl": train / "train.jsonl", "train_dir": train}


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("evalinput")
    src = make_raw(root / "raw")
    out = root / "data" / "val"
    info = evalinput.build(out_dir=out, log=None, **src)
    return {"src": src, "out": out, "info": info, "root": root}


def copy_tree(synthetic, tmp_path):
    out = tmp_path / "val"
    shutil.copytree(synthetic["out"], out)
    return out


# ----------------------------------------------------------------------------- ids and the JPEG setting

def test_image_id_formula():
    for sample_id, expected in (("S16C002", "e0bd3ac4278feeb5439ba7be27e275a7"), ("stage3:T029", "41d6ddea72d15cafbf6566091e64259d")):
        assert evalinput.image_id(sample_id) == expected
        assert evalinput.image_id(sample_id) == hashlib.md5(("kwater-val-v1:" + sample_id).encode("utf-8")).hexdigest()
        assert HEX32.fullmatch(expected)


def test_encode_pil_writes_the_recovered_setting(tmp_path):
    png = tmp_path / "a.png"
    _photo(png, 37, 23, seed=1)
    data = evalinput.encode_pil(png)
    assert data == evalinput.encode_pil(png)                                   # same bytes every time
    with Image.open(io.BytesIO(data)) as im:
        assert (im.format, im.mode, im.size) == ("JPEG", "RGB", (37, 23))
        assert [list(im.quantization[0]), list(im.quantization[1])] == evalinput.QTABLES
        assert JpegImagePlugin.get_sampling(im) == 2                           # 4:2:0
        assert not im.info.get("progressive")
        assert evalinput.jpeg_problem(im, (37, 23)) == ""
        assert "크기" in evalinput.jpeg_problem(im, (38, 23))
    segments = evalinput.jpeg_segments(data)
    assert [int.from_bytes(p[:2], "big") for m, p in segments if m == 0xDD] == [3]     # one MCU row: ceil(37 / 16)
    assert sum(m == 0xC4 for m, _ in segments) == 4                            # the four standard Huffman tables
    assert len(evalinput.APPLE_Q90_LUMA) == len(evalinput.APPLE_Q90_CHROMA) == 64


def test_no_libjpeg_quality_gives_the_recovered_tables():
    exact, nearest = evalinput.pil_quality_scan()
    assert exact == [] and nearest[1] > 0


def test_a_jpeg_with_other_tables_is_reported(tmp_path):
    png = tmp_path / "a.png"
    _photo(png, 40, 40, seed=2)
    for kwargs, word in (({"quality": 90, "subsampling": "4:2:0"}, "양자화"), ({"qtables": evalinput.QTABLES, "subsampling": "4:4:4"}, "4:2:0")):
        buf = io.BytesIO()
        with Image.open(png) as im:
            im.save(buf, "JPEG", **kwargs)
        with Image.open(buf) as im:
            assert word in evalinput.jpeg_problem(im, (40, 40))


@pytest.mark.parametrize("mode", ["RGBA", "L", "P"])
def test_encode_pil_stops_on_a_mode_the_kit_says_nothing_about(tmp_path, mode):
    png = tmp_path / "a.png"
    _photo(png, 20, 20, seed=3, mode=mode)
    with pytest.raises(ValueError, match="RGB"):
        evalinput.encode_pil(png)


def test_icc_profile_is_kept_as_metadata_and_pixels_are_not_colour_managed(tmp_path):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    plain, tagged = tmp_path / "plain.png", tmp_path / "tagged.png"
    _photo(plain, 48, 32, seed=4)
    _photo(tagged, 48, 32, seed=4, icc_profile=profile)
    with Image.open(io.BytesIO(evalinput.encode_pil(plain))) as a, Image.open(io.BytesIO(evalinput.encode_pil(tagged))) as b:
        assert "icc_profile" not in a.info and b.info["icc_profile"] == profile
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_source_path_must_stay_inside_the_training_folder(tmp_path):
    (tmp_path / "train" / "images").mkdir(parents=True)
    assert evalinput.source_path(tmp_path / "train", "images/000001.png").name == "000001.png"
    with pytest.raises(ValueError):
        evalinput.source_path(tmp_path / "train", "../elsewhere.png")


def test_truth_line_changes_only_the_image_id():
    target = _hazard("stage1:T002", ("slip_trip", "fall_height"))
    line = evalinput.truth_line(target, "0" * 32)
    obj = json.loads(line)
    assert list(obj) == list(target) and obj["image_id"] == "0" * 32
    assert dict(obj, image_id="stage1:T002") == target
    assert target["image_id"] == "stage1:T002"                                 # the input is not modified
    assert ": " not in line and "\\u" not in line                              # compact, Korean kept as it is


# ----------------------------------------------------------------------------- the synthetic tree

def test_synthetic_tree_has_the_c3_shape(synthetic):
    out, src = synthetic["out"], synthetic["src"]
    assert sorted(p.name for p in out.iterdir()) == ["all", "bench200", "build_info.json", "fold0", "fold1", "fold2", "idmap.csv"]
    with open(out / "idmap.csv", encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert list(table[0]) == ["image_id", "sample_id", "fold", "group_id", "source_image", "width", "height"]
    assert [r["image_id"] for r in table] == sorted(evalinput.image_id(e[0]) for e in SYNTHETIC)
    by_sample = {r["sample_id"]: r for r in table}
    for sample_id, size, codes, fold, group in SYNTHETIC:
        row = by_sample[sample_id]
        assert (row["image_id"], int(row["fold"]), row["group_id"]) == (evalinput.image_id(sample_id), fold, group)
        assert (int(row["width"]), int(row["height"])) == size
        jpg = out / f"fold{fold}" / "images" / (row["image_id"] + ".jpg")
        with Image.open(jpg) as im, Image.open(src["train_dir"] / row["source_image"]) as png:
            assert im.format == "JPEG" and im.size == png.size == size
    for k in range(3):
        folder = out / f"fold{k}"
        want = sorted(evalinput.image_id(e[0]) for e in SYNTHETIC if e[3] == k)
        assert sorted(p.name for p in folder.iterdir()) == ["images", "manifest.jsonl", "truth.jsonl"]
        assert (folder / "manifest.jsonl").read_text(encoding="utf-8") == "".join('{"image_id":"%s"}\n' % i for i in want)
        assert sorted(p.name for p in (folder / "images").iterdir()) == [i + ".jpg" for i in want]
        assert kitcheck.read_manifest(folder) == want
        check = kitcheck.validate_file(want, folder / "truth.jsonl")
        assert check.ok and list(check.valid) == want
        assert kitcheck.run_kit_script(folder, _as_output(folder / "truth.jsonl", out.parent / f"kit{k}")).all_valid
    truth_all = [json.loads(line) for line in (out / "all" / "truth.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [t["image_id"] for t in truth_all] == [r["image_id"] for r in table]
    assert sorted(p.name for p in (out / "all").iterdir()) == ["truth.jsonl"]
    # fewer than 200 photos: the timing set is simply all of them
    assert kitcheck.read_manifest(out / "bench200") == [r["image_id"] for r in table]
    assert synthetic["info"]["fold_sizes"] == [4, 4, 4] and synthetic["info"]["bench"]["n"] == 12


def _as_output(truth_path, folder):
    folder.mkdir()
    shutil.copyfile(truth_path, folder / "submission.jsonl")
    return folder


def test_synthetic_tree_passes_verify_and_rebuilds_to_the_same_bytes(synthetic, tmp_path):
    report = evalinput.verify(out_dir=synthetic["out"], rebuild=True, log=None, **synthetic["src"])
    assert report.ok, report.render()
    assert any("다시 만든" in name for name, _, _ in report.items)
    before = evalinput.file_hashes(synthetic["out"])
    again = tmp_path / "again"
    evalinput.build(out_dir=again, log=None, **synthetic["src"])
    assert evalinput.file_hashes(again) == before                              # a second tree
    out = copy_tree(synthetic, tmp_path)
    evalinput.build(out_dir=out, log=None, **synthetic["src"])
    assert evalinput.file_hashes(out) == before                                # building over an existing tree
    assert evalinput.read_info(out)["digest"] == evalinput.content_digest(before)


def _damage_truth_text(out):
    path = out / "fold0" / "truth.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace("근거 문장", "다른 문장", 1), encoding="utf-8")


def _damage_truth_validity(out):
    path = out / "fold1" / "truth.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace('"status":"hazard"', '"status":"danger"', 1), encoding="utf-8")


def _damage_image_size(out):
    path = sorted((out / "fold2" / "images").glob("*.jpg"))[0]
    Image.new("RGB", (8, 8)).save(path, "JPEG", qtables=evalinput.QTABLES, subsampling="4:2:0")


def _damage_missing_image(out):
    sorted((out / "fold0" / "images").glob("*.jpg"))[0].unlink()


def _damage_extra_file(out):
    (out / "fold1" / "images" / "notes.txt").write_text("x", encoding="utf-8")


def _damage_manifest_order(out):
    path = out / "fold2" / "manifest.jsonl"
    path.write_text("".join(reversed(path.read_text(encoding="utf-8").splitlines(keepends=True))), encoding="utf-8")


def _damage_idmap(out):
    path = out / "idmap.csv"
    path.write_text(path.read_text(encoding="utf-8").replace(",37,23", ",38,23"), encoding="utf-8")


def _damage_truncated_jpeg(out):
    path = sorted((out / "bench200" / "images").glob("*.jpg"))[-1]
    path.write_bytes(path.read_bytes()[:20])


@pytest.mark.parametrize("damage,expected", [
    (_damage_truth_text, "fold0 truth.jsonl = 학습 라벨"),
    (_damage_truth_validity, "fold1 truth.jsonl 유효"),
    (_damage_image_size, "fold2 JPG"),
    (_damage_missing_image, "fold0 images/"),
    (_damage_extra_file, "fold1 images/"),
    (_damage_manifest_order, "fold2 manifest.jsonl"),
    (_damage_idmap, "idmap.csv 의 fold"),
    (_damage_truncated_jpeg, "bench200 JPG"),
])
def test_verify_names_what_is_wrong(synthetic, tmp_path, damage, expected):
    out = copy_tree(synthetic, tmp_path)
    damage(out)
    report = evalinput.verify(out_dir=out, log=None, **synthetic["src"])
    assert not report.ok
    assert any(name.startswith(expected) for name in report.failed()), report.failed()
    assert any("digest" in name for name in report.failed())                   # the stamp notices any change


def test_rebuild_after_a_fold_change_leaves_no_stale_photo(synthetic, tmp_path):
    out = copy_tree(synthetic, tmp_path)
    src = dict(synthetic["src"])
    data = json.loads(src["folds_path"].read_text(encoding="utf-8"))
    data["fold_of"]["S1C001"] = 2                                              # was fold 0
    src["folds_path"] = tmp_path / "folds_moved.json"
    src["folds_path"].write_text(json.dumps(data), encoding="utf-8")
    (out / "fold0" / "images" / ("f" * 32 + ".jpg.part")).write_bytes(b"interrupted")
    evalinput.build(out_dir=out, log=None, **src)
    moved = evalinput.image_id("S1C001") + ".jpg"
    assert not (out / "fold0" / "images" / moved).exists() and (out / "fold2" / "images" / moved).is_file()
    assert evalinput.verify(out_dir=out, log=None, **src).ok
    # the tree no longer matches the old fold file
    assert not evalinput.verify(out_dir=out, log=None, **synthetic["src"]).ok


def test_build_refuses_a_tree_made_with_more_folds(synthetic, tmp_path):
    out = copy_tree(synthetic, tmp_path)
    src = dict(synthetic["src"])
    data = json.loads(src["folds_path"].read_text(encoding="utf-8"))
    data["n_folds"] = 2
    data["fold_of"] = {s: f % 2 for s, f in data["fold_of"].items()}
    src["folds_path"] = tmp_path / "folds_k2.json"
    src["folds_path"].write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="fold2"):
        evalinput.build(out_dir=out, log=None, **src)


def test_cli_works_with_colab_style_environment(tmp_path):
    """KW_RAW_DIR / KW_DATA_DIR alone decide where photos are read and where the tree is written."""
    src = make_raw(tmp_path / "content")
    env = dict(os.environ, KW_RAW_DIR=str(tmp_path / "content"), KW_DATA_DIR=str(tmp_path / "drive" / "data"))
    base = [sys.executable, "-m", "kw.evalinput"]
    extra = ["--folds", str(src["folds_path"]), "--groups", str(src["groups_path"])]
    built = subprocess.run(base + ["build"] + extra, cwd=paths.REPO, env=env, capture_output=True, text=True, encoding="utf-8")
    assert built.returncode == 0, built.stderr
    out = tmp_path / "drive" / "data" / "val"
    assert (out / "fold0" / "manifest.jsonl").is_file() and (out / "idmap.csv").is_file()
    checked = subprocess.run(base + ["verify", "--rebuild"] + extra, cwd=paths.REPO, env=env, capture_output=True, text=True, encoding="utf-8")
    assert checked.returncode == 0 and "모두 통과" in checked.stdout, checked.stdout + checked.stderr
    (out / "all" / "truth.jsonl").write_text("", encoding="utf-8")
    broken = subprocess.run(base + ["verify"] + extra, cwd=paths.REPO, env=env, capture_output=True, text=True, encoding="utf-8")
    assert broken.returncode == 1 and "실패" in broken.stdout


# ----------------------------------------------------------------------------- the timing set

def _label_records(n, seed):
    rng = random.Random(seed)
    records = []
    for i in range(n):
        codes = tuple(c for c, p in zip(ALL_CODES, (0.2, 0.3, 0.05, 0.07, 0.05, 0.0, 0.04, 0.0, 0.02, 0.0, 0.15)) if rng.random() < p)[:3]
        sample_id = f"X{i:04d}"
        records.append({"sample_id": sample_id, "width": rng.choice((320, 640, 1280, 2592)), "height": rng.choice((240, 480, 960)),
                        "target": _hazard(sample_id, codes) if codes else _clear(sample_id)})
    return records


def test_select_bench_is_deterministic_and_proportional():
    records = _label_records(600, seed=7)
    chosen = evalinput.select_bench(records, n=120, seed=42)
    assert len(chosen) == len(set(chosen)) == 120 and chosen == sorted(chosen)
    shuffled = records[:]
    random.Random(1).shuffle(shuffled)
    assert evalinput.select_bench(shuffled, n=120, seed=42) == chosen           # input order does not matter
    assert evalinput.select_bench(records, n=120, seed=43) != chosen            # the seed does
    inside = set(chosen)
    for code in ALL_CODES:
        whole = sum(code in r["target"]["hazards"] for r in records)
        got = sum(code in r["target"]["hazards"] for r in records if r["sample_id"] in inside)
        assert abs(got - whole * 120 / 600) < 1, (code, whole, got)
    clear = sum(not r["target"]["hazards"] for r in records)
    assert abs(sum(not r["target"]["hazards"] for r in records if r["sample_id"] in inside) - clear * 120 / 600) < 1
    assert evalinput.select_bench(records[:50], n=200) == sorted(r["sample_id"] for r in records[:50])


# ----------------------------------------------------------------------------- the kit samples (evidence)

needs_train = pytest.mark.skipif(not paths.TRAIN_JSONL.is_file(), reason="train.jsonl is not present")
needs_kit_photos = pytest.mark.skipif(not list((paths.KIT_SAMPLE_INPUT / "images").glob("*.jpg")), reason="kit sample photos are not present")
needs_tree = pytest.mark.skipif(not (paths.VAL_DIR / evalinput.INFO_NAME).is_file(),
                                reason="data/val has not been built (python -m kw.evalinput build)")


@needs_train
@needs_kit_photos
def test_kit_samples_have_the_recovered_setting_and_the_source_pixel_size():
    pairs = evalinput.kit_pairs()
    assert len(pairs) == 10 == len(evalinput.KIT_SAMPLES)
    assert sorted(kitcheck.read_manifest(paths.KIT_SAMPLE_INPUT)) == sorted(jpg.stem for jpg, _, _ in pairs)
    signatures = set()
    for jpg, png, sample_id in pairs:
        with Image.open(jpg) as kit, Image.open(png) as source:
            assert evalinput.jpeg_problem(kit, source.size) == "", sample_id
            assert source.mode == "RGB" and "icc_profile" not in kit.info
        signatures.add(evalinput.marker_signature(jpg.read_bytes()))
        with Image.open(io.BytesIO(evalinput.encode_pil(png))) as ours, Image.open(jpg) as kit, Image.open(png) as source:
            ours.load(), kit.load(), source.load()
            to_kit, kit_to_png = evalinput.diff_stats(ours, kit), evalinput.diff_stats(kit, source)
        # Same tables, another encoder: rounding noise only (measured 0.12 to 0.59 grey levels).
        assert to_kit["mad"] < 1.0 and to_kit["max"] <= 16, (sample_id, to_kit)
        assert kit_to_png["mad"] < 2.0, (sample_id, kit_to_png)
    assert signatures == {"APP0 APP1 APP13 SOF0 DHT DHT DHT DHT DQT DQT DRI SOS"}       # Apple ImageIO's layout


@needs_train
@needs_kit_photos
@pytest.mark.skipif(not evalinput.sips_available(), reason="sips exists on macOS only")
def test_sips_quality_90_reproduces_the_kit_samples_byte_for_byte(tmp_path):
    assert evalinput.sips_matches_kit(evalinput.kit_pairs(), tmp_path) == (10, 10)


@pytest.mark.skipif(not evalinput.sips_available(), reason="sips exists on macOS only")
def test_sips_and_pil_write_the_same_tables_for_a_new_picture(tmp_path):
    png = tmp_path / "a.png"
    _photo(png, 101, 67, seed=5)
    apple = evalinput.encode_sips(png, tmp_path)
    assert apple == evalinput.encode_sips(png, tmp_path) and not (tmp_path / "sips_out.jpg").exists()
    with Image.open(io.BytesIO(apple)) as a, Image.open(io.BytesIO(evalinput.encode_pil(png))) as b:
        assert evalinput.jpeg_problem(a, (101, 67)) == "" == evalinput.jpeg_problem(b, (101, 67))
        a.load(), b.load()
        assert evalinput.diff_stats(a, b)["mad"] < 2.0          # noise picture: the worst case for rounding differences


# ----------------------------------------------------------------------------- the built tree in data/val

@pytest.fixture(scope="module")
def idmap():
    with open(paths.VAL_DIR / "idmap.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def train_rows():
    return {row["sample_id"]: row for row in evalinput.load_rows()}


@needs_train
@needs_tree
def test_built_tree_passes_verify():
    report = evalinput.verify(log=None)
    assert report.ok, report.render()
    assert len(report.items) >= 40


@needs_train
@needs_tree
def test_idmap_covers_every_training_photo_once_with_formula_ids(idmap, train_rows):
    assert len(idmap) == len(train_rows) == 1045
    assert sorted(r["sample_id"] for r in idmap) == sorted(train_rows)
    ids = [r["image_id"] for r in idmap]
    assert len(set(ids)) == 1045 and all(HEX32.fullmatch(i) for i in ids) and ids == sorted(ids)
    fold_of, group_of = splits.load_folds(), splits.load_groups()
    for r in idmap:
        assert r["image_id"] == hashlib.md5(("kwater-val-v1:" + r["sample_id"]).encode("utf-8")).hexdigest()
        assert int(r["fold"]) == fold_of[r["sample_id"]] and r["group_id"] == group_of[r["sample_id"]]
        assert r["source_image"] == train_rows[r["sample_id"]]["image"]


@needs_train
@needs_tree
def test_every_fold_has_its_photos_as_jpeg_with_the_source_pixel_size(idmap):
    fold_of = splits.load_folds()
    seen = 0
    for k in range(5):
        folder = paths.VAL_DIR / f"fold{k}"
        rows = [r for r in idmap if int(r["fold"]) == k]
        assert len(rows) == sum(f == k for f in fold_of.values()) == 209
        assert kitcheck.read_manifest(folder) == [r["image_id"] for r in rows]                 # sorted, like idmap
        assert sorted(p.name for p in (folder / "images").iterdir() if not p.name.startswith(".")) == [r["image_id"] + ".jpg" for r in rows]
        for r in rows:
            with Image.open(folder / "images" / (r["image_id"] + ".jpg")) as jpg, Image.open(paths.TRAIN_DIR / r["source_image"]) as png:
                assert jpg.format == "JPEG" and png.format == "PNG"
                assert jpg.size == png.size == (int(r["width"]), int(r["height"])), r["sample_id"]
            seen += 1
    assert seen == 1045 and not (paths.VAL_DIR / "fold5").exists()


@needs_train
@needs_tree
def test_truth_files_are_valid_outputs_and_equal_the_training_labels(idmap, train_rows, tmp_path):
    sample_of = {r["image_id"]: r["sample_id"] for r in idmap}
    names = [f"fold{k}" for k in range(5)] + ["bench200", "all"]
    total = 0
    for name in names:
        truth = paths.VAL_DIR / name / "truth.jsonl"
        lines = truth.read_text(encoding="utf-8").splitlines()
        ids = kitcheck.read_manifest(paths.VAL_DIR / name) if name != "all" else [r["image_id"] for r in idmap]
        check = kitcheck.validate_file(ids, truth)
        assert check.ok and check.n_valid == len(ids) == len(lines) and not check.stray, (name, check.invalid)
        for image_id, line in zip(ids, lines):
            obj = json.loads(line)
            assert obj["image_id"] == image_id
            assert dict(obj, image_id=sample_of[image_id]) == train_rows[sample_of[image_id]]["target"]
            total += 1
        # the organiser's script itself, with truth.jsonl as the submission
        inp, out = tmp_path / name / "input", tmp_path / name / "output"
        inp.mkdir(parents=True), out.mkdir()
        (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
        shutil.copyfile(truth, out / "submission.jsonl")
        kit = kitcheck.run_kit_script(inp, out)
        assert kit.all_valid and kit.valid == len(ids), (name, kit.stdout)
    assert total == 1045 + 200 + 1045


@needs_train
@needs_tree
def test_truth_scores_70_against_itself():
    scoring = pytest.importorskip("kw.scoring")
    for name in ("all", "fold0", "bench200"):
        truth = paths.VAL_DIR / name / "truth.jsonl"
        assert scoring.score([truth], truth)["rule_score"] == pytest.approx(70.0), name


@needs_train
@needs_tree
def test_bench200_has_200_photos_and_mirrors_the_code_distribution(idmap, train_rows):
    ids = kitcheck.read_manifest(paths.VAL_DIR / "bench200")
    sample_of = {r["image_id"]: r["sample_id"] for r in idmap}
    assert len(ids) == len(set(ids)) == 200 and ids == sorted(ids) and set(ids) <= set(sample_of)
    assert len(list((paths.VAL_DIR / "bench200" / "images").glob("*.jpg"))) == 200
    inside = [train_rows[sample_of[i]]["target"] for i in ids]
    for code in ALL_CODES:
        whole = sum(code in row["target"]["hazards"] for row in train_rows.values())
        assert abs(sum(code in t["hazards"] for t in inside) - whole * 200 / 1045) < 1, code
    clear = sum(row["target"]["status"] != "hazard" for row in train_rows.values())
    assert abs(sum(t["status"] != "hazard" for t in inside) - clear * 200 / 1045) < 1
    records, _ = evalinput.make_plan()
    assert sorted(r["image_id"] for r in records if r["bench"]) == ids                          # the selection repeats
    assert "| slip_trip | 317 | 60.67 |" in evalinput.bench_table(records)


@needs_train
@needs_tree
def test_text_files_and_every_tenth_jpeg_come_out_the_same_again():
    records, n_folds = evalinput.make_plan()
    for name, recs in evalinput.subsets(records, n_folds).items():
        assert (paths.VAL_DIR / name / "manifest.jsonl").read_bytes() == evalinput.manifest_text(recs).encode("utf-8")
        assert (paths.VAL_DIR / name / "truth.jsonl").read_bytes() == evalinput.truth_text(recs).encode("utf-8")
    assert (paths.VAL_DIR / "all" / "truth.jsonl").read_bytes() == evalinput.truth_text(records).encode("utf-8")
    assert (paths.VAL_DIR / "idmap.csv").read_bytes() == evalinput.idmap_text(records).encode("utf-8")
    if evalinput.read_info()["encoder"] != "pil":
        pytest.skip("the tree was built with sips; the JPEG re-encode check covers the pil encoder")
    for rec in records[::10]:
        on_disk = (paths.VAL_DIR / f"fold{rec['fold']}" / "images" / (rec["image_id"] + ".jpg")).read_bytes()
        assert evalinput.encode_pil(paths.TRAIN_DIR / rec["source_image"]) == on_disk, rec["sample_id"]


@needs_train
@needs_tree
@pytest.mark.slow
def test_full_rebuild_is_byte_identical():
    report = evalinput.verify(rebuild=True, log=None)
    assert report.ok, report.render()
    name, ok, detail = report.items[-1]
    assert "다시 만든" in name and ok and "JPG 1245개" in detail
