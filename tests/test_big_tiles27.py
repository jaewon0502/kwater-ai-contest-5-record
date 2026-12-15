"""big/tiles27.py (E1-tiles) on the CPU stub: the plan's selection rules, the registered tile geometry, the inputs it
makes, and the GPU job's own Python path (big.tiles27 run -> big.exl3_val header-only on the control and tile folders,
the oof27 argument shape; the control check decides whether the tiles run) fold by fold, then collect in session C's
format. The stub world is tests/test_big_exl3_val_evidence.py's, with some photos made large (a single colour, so each
tile gets the photo's own scripted logits).

    PYTHONDONTWRITEBYTECODE=1 ../06_코드/.venv/bin/python -m pytest -p no:cacheprovider tests/test_big_tiles27.py
"""
import json
import math
import os
from pathlib import Path

import pytest

from big import exl3_val, tiles27
from kw.rt import vlm as kvlm
from test_big_exl3_val_evidence import FOLDS, TH, TUNE_P1, make_world, read_jsonl
from test_exl3gen_stub import proc, stub  # noqa: F401  (fixtures)

BIG = (1600, 1200)        # 1.92 Mpx: scale 2.21 > 2, rule (a)
MID = (800, 600)          # 0.48 Mpx: large, scale 1.10, rule (b) when near a threshold


def test_tile_boxes_are_session_cs_registered_geometry():
    assert tiles27.tile_boxes(1280, 960) == [[0, 0, 704, 528], [576, 0, 1280, 528], [0, 432, 704, 960],
                                            [576, 432, 1280, 960]]
    for w, h in ((1600, 1200), (4000, 3000), (801, 599), (5, 3)):
        boxes = tiles27.tile_boxes(w, h)
        tw, th = math.ceil(0.55 * w), math.ceil(0.55 * h)
        assert all(b[2] - b[0] == tw and b[3] - b[1] == th for b in boxes)
        assert boxes[0][:2] == [0, 0] and boxes[3][2:] == [w, h]                       # TL ... BR: the photo is covered
        if w >= 100:
            assert abs((2 * tw - w) / w - 0.10) < 0.01                              # overlap: 10 % of the photo side


def test_tile_ids_are_32_hex_and_stable():
    a = tiles27.tile_id("0" * 32, 2)
    assert a == tiles27.tile_id("0" * 32, 2) and len(a) == 32 and int(a, 16) >= 0
    assert len({tiles27.tile_id("0" * 32, i) for i in range(4)}) == 4


def _probs(**over):
    codes = ["fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting", "electrical_energy",
             "fire_explosion", "chemical_exposure", "other"]
    p = {c: 0.01 for c in codes}
    p.update(over)
    return p


def test_plan_selection_rules_a_b_c_d_and_controls_from_c():
    thr = {c: 0.4 for c in _probs()}
    rows = {  # image_id -> (sample_id, w, h, probs); 8 photos -> floor(8 * 0.25) = 2 for (c) and (d)
        "a" * 32: ("S1", 2000, 1500, _probs()),                      # big, far: (a), and (d) (largest)
        "b" * 32: ("S2", 800, 600, _probs(slip_trip=0.5)),           # mid, near: (b), (c) (nearest large)
        "c" * 32: ("S3", 800, 600, _probs()),                        # mid, far: nothing
        "d" * 32: ("S4", 640, 480, _probs(slip_trip=0.5)),           # small (307 kpx), near: nothing
        "e" * 32: ("S5", 2000, 1500, _probs(fall_height=0.41)),      # big and nearest: (a), (b), (c), (d)
        "f" * 32: ("S6", 700, 600, _probs(other=0.02)),              # large, far: nothing
        "g" * 32: ("S7", 640, 480, _probs()),                        # small: nothing
        "h" * 32: ("S8", 1000, 800, _probs(chemical_exposure=0.2)),  # large, |d| 0.98: (b) only
    }
    idmap = {i: {"sample_id": s, "width": str(w), "height": str(h)} for i, (s, w, h, _) in rows.items()}
    oof = {0: [{"image_id": i, "header_probs": p} for i, (_, _, _, p) in rows.items()]}
    result = tiles27.plan(oof, {"0": thr}, idmap, {r[0]: 0 for r in rows.values()}, control_n=1)
    got = {t["image_id"][0]: tuple(k for k in "abcd" if t[k]) for t in result["folds"]["0"]["targets"]}
    assert got == {"a": ("a", "d"), "b": ("b", "c"), "e": ("a", "b", "c", "d"), "h": ("b",)}
    c = result["counts"]
    assert (c["targets"], c["a"], c["b"], c["c"], c["d"], c["tiles"], c["too_small_but_near"]) == (4, 2, 3, 2, 2, 16, 1)
    fold = result["folds"]["0"]
    assert fold["control_image_ids"] in (["b" * 32], ["e" * 32])                   # one of arm (c)
    assert fold["control_reference"] == {i: rows[i][3] for i in fold["control_image_ids"]}
    assert fold["share_n"] == 2 and result["rule"]["control_n"] == 1
    assert [t["tile"] for t in fold["targets"][0]["tiles"]] == [0, 1, 2, 3]
    with pytest.raises(tiles27.TileError, match="a photo of fold"):
        tiles27.plan(oof, {"0": thr}, idmap, {r[0]: 1 for r in rows.values()})


def test_control_check_uses_exact_log_odds():
    rule = {"control_n": 2, "control_tol": 0.05, "control_min_ok": 2}
    ref = {"x": _probs(other=1e-7), "y": _probs()}
    same = tiles27.control_check(ref, [{"image_id": "x", "header_probs": ref["x"]}, {"image_id": "y", "header_probs": ref["y"]}], rule)
    assert same["kept"] and same["ok"] == 2 and same["max_gap"] == 0
    moved = dict(ref["x"], other=1e-8)                    # both below the 1e-6 clip: the exact log-odds differ by 2.3
    off = tiles27.control_check(ref, [{"image_id": "x", "header_probs": moved}, {"image_id": "y", "header_probs": ref["y"]}], rule)
    assert not off["kept"] and off["ok"] == 1 and off["max_gap"] > 2
    short = tiles27.control_check(ref, [{"image_id": "y", "header_probs": ref["y"]}], rule)
    assert not short["kept"] and short["missing"] == 1
    # session C's registered validity: the mean |dP| (here tiny) decides, every photo must be there
    loose = tiles27.control_check(ref, [{"image_id": "x", "header_probs": moved}, {"image_id": "y", "header_probs": ref["y"]}],
                                  rule, "mean_dp")
    assert loose["kept"] and loose["ok"] == 1 and loose["control_rule"] == "mean_dp" and loose["mean_abs_dp"] < 0.01
    far = dict(ref["x"], fall_height=0.9)
    assert not tiles27.control_check(ref, [{"image_id": "x", "header_probs": far}, {"image_id": "y", "header_probs": ref["y"]}],
                                     {"control_n": 2}, "mean_dp")["kept"]                     # mean |dP| above 0.01
    assert not tiles27.control_check(ref, [{"image_id": "y", "header_probs": ref["y"]}], rule, "mean_dp")["kept"]
    with pytest.raises(tiles27.TileError):
        tiles27.control_check(ref, [], rule, "any")


def _enlarge(stub, w, photo, size):
    """Rewrite one stub photo as a large JPEG of its own colour; the stub's script follows the new photo number."""
    from PIL import Image
    path = next(Path(w.data / "val").glob(f"*/images/{photo.image_id}.jpg"))
    with Image.open(path) as image:
        colour = image.convert("RGB").getpixel((0, 0))
    Image.new("RGB", size, colour).save(path, "JPEG", quality=95)
    with Image.open(path) as image:
        r, g, _ = image.convert("RGB").getpixel((0, 0))
    number = r + 256 * g
    stub.WORLD.scripts[number] = stub.WORLD.scripts.pop(photo.photo)
    photo.photo, photo.size = number, size


def _rewrite_idmap(w):
    path = w.data / "val" / "idmap.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    size = {p.image_id: getattr(p, "size", (64, 48)) for p in w.photos}
    out = [lines[0]]
    for line in lines[1:]:
        cells = line.split(",")
        cells[5], cells[6] = map(str, size[cells[0]])
        out.append(",".join(cells))
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _env(w, proc, seed):
    """A fresh process with the GEMM picks fixed (so control and oof runs are comparable on the stub)."""
    proc.start(seed)
    home = Path(os.environ["HOME"])
    tune = home / "tune" / "coop_autotune_v1.bin"
    tune.parent.mkdir(parents=True, exist_ok=True)
    tune.write_bytes(TUNE_P1.read_bytes())
    os.environ.update({key: str(value) for key, value in w.env.items()})
    os.environ.update(TRITON_CACHE_DIR=str(home / "triton"), EXLLAMAV3_TUNE_CACHE=str(tune), KW_EXL3_HGEMM_F16ACC="0")


def _world(stub, tmp_path, monkeypatch):
    w = make_world(stub, tmp_path, monkeypatch, per_fold=4)
    # --max-new-tokens header counts the header's tokens with AutoTokenizer on the model folder (kw.infer_val
    # header_only_tokens): the stub's word-level tokenizer.json, named for transformers
    (w.model / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}),
                                                    encoding="utf-8")
    for k in range(3):                                   # per fold: one big photo, one mid photo near a threshold
        mine = [p for p in w.photos if p.fold == k]
        _enlarge(stub, w, mine[0], BIG)
        _enlarge(stub, w, mine[1], MID)                  # kind "forced": slip_trip z -0.3, P 0.43 near 0.34
    _rewrite_idmap(w)
    return w


def _oof(w, proc, tmp_path):
    """The oof27-like header-only runs (fold mode), as big/sandbox_l4.sh ran them."""
    oofs = {}
    for k in range(3):
        _env(w, proc, seed=20 + k)
        out = tmp_path / "oof" / f"f{k}"
        argv = ["--exl3-model", str(w.model), "--exl3-adapter", str(w.adapters[k]), "--concurrency", "16", "--lora-count",
                "--", "--folds-file", FOLDS, "--fold", str(k), "--max-new-tokens", "header", "--batch-size", "50",
                "--adapter", str(w.adapters[k]), "--model", str(w.model), "--out", str(out)]
        assert exl3_val.main(argv) == 0
        oofs[k] = out / "raw.jsonl"
    return oofs


def _plan(w, oofs, tmp_path, share=1.0):
    idmap = tiles27.read_idmap(w.data / "val" / "idmap.csv")
    fold_of = {p.sample_id: p.fold for p in w.photos}
    result = tiles27.plan({k: read_jsonl(v) for k, v in oofs.items()}, {str(k): dict(TH) for k in range(3)}, idmap,
                          fold_of, share=share, control_n=2, control_min_ok=2)
    result["inputs"] = {"oof": {str(k): tiles27.sha256(v) for k, v in oofs.items()}}
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps(result), encoding="utf-8")
    return result, targets


def test_the_job_fold_by_fold_on_the_stub(stub, proc, tmp_path, monkeypatch):
    w = _world(stub, tmp_path, monkeypatch)
    oofs = _oof(w, proc, tmp_path)
    result, targets = _plan(w, oofs, tmp_path)           # share 1.0: the stub fold's 2 large photos are arm (c)
    for k in range(3):
        kinds = {t["image_id"]: t for t in result["folds"][str(k)]["targets"]}
        mine = [p for p in w.photos if p.fold == k]
        assert kinds[mine[0].image_id]["a"] and kinds[mine[1].image_id]["b"] and not kinds[mine[1].image_id]["a"]
        assert mine[2].image_id not in kinds and mine[3].image_id not in kinds           # 64x48: never a target
        assert sorted(result["folds"][str(k)]["control_image_ids"]) == sorted([mine[0].image_id, mine[1].image_id])
    work, out = tmp_path / "work", tmp_path / "out"
    seeds = iter(range(40, 80))
    calls = []

    def runner(argv, log_path):
        _env(w, proc, seed=next(seeds))
        calls.append(argv[argv.index("--out") + 1])
        assert argv[argv.index("--") + 1:][2:6] == ["--no-score", "--max-new-tokens", "header", "--batch-size"]
        return exl3_val.main(argv)

    for k in range(3):
        res = tiles27.run_fold(k, targets, w.data / "val", w.model, w.adapters[k], work, out, runner=runner)
        assert res["control"] == 0 and res["tiles"] == 0 and res["made"]["missing"] == 0, res
        assert res["control_check"]["kept"] and res["control_check"]["ok"] == 2
        assert not (work / "tiles" / f"fold{k}").exists()                                # tile images deleted
        assert len(read_jsonl(out / f"tiles_f{k}" / "raw.jsonl")) == 4 * len(result["folds"][str(k)]["targets"])
        assert json.loads((out / f"fold{k}.json").read_text())["control_check"]["kept"]
        again = tiles27.run_fold(k, targets, w.data / "val", w.model, w.adapters[k], work, out, runner=runner)
        assert again["control"] == "done" and again["tiles"] == "done"                     # finished runs are kept
    assert len(calls) == 6
    tiles, controls, records, control = tiles27.collect(
        targets, {k: read_jsonl(v) for k, v in oofs.items()},
        {k: read_jsonl(out / f"control_f{k}" / "raw.jsonl") for k in range(3)},
        {k: read_jsonl(out / f"tiles_f{k}" / "raw.jsonl") for k in range(3)}, oofs)
    assert len(records) == 6 and len(tiles) == 24 and len(controls) == 6
    assert all(set(t) >= {"image_id", "tile", "box", "header_probs"} for t in tiles)
    assert all(control[str(k)]["kept"] and control[str(k)]["missing_tiles"] == 0 for k in range(3))
    for t in tiles:                                       # the box is the registered geometry of the photo's size
        photo = next(r for r in records if r["image_id"] == t["image_id"])
        size = next(p.size for p in w.photos if p.image_id == photo["image_id"])
        assert t["box"] == tiles27.tile_boxes(*size)[t["tile"]]
    for r in records:
        for tile in r["tiles"]:
            for code, p in r["full"].items():
                gap = abs(tiles27.exact_logit(p) - tiles27.exact_logit(tile[code]))
                assert gap <= 4 / 128 + 1e-9, (code, gap)          # stub noise only: same colour, same script
    with pytest.raises(tiles27.TileError, match="not the oof27 raw"):
        tiles27.collect(targets, {0: [], 1: [], 2: []}, {}, {}, {0: targets, 1: oofs[1], 2: oofs[2]})


def test_a_control_that_does_not_reproduce_skips_the_tiles(stub, proc, tmp_path, monkeypatch):
    w = _world(stub, tmp_path, monkeypatch)
    oofs = _oof(w, proc, tmp_path)
    result, targets = _plan(w, oofs, tmp_path)
    data = json.loads(targets.read_text())
    first = data["folds"]["0"]["control_image_ids"][0]
    original = json.dumps(data)
    data["folds"]["0"]["control_reference"][first] = {c: 0.5 for c in data["folds"]["0"]["control_reference"][first]}
    targets.write_text(json.dumps(data), encoding="utf-8")
    seeds = iter(range(90, 99))

    def runner(argv, log_path):
        _env(w, proc, seed=next(seeds))
        return exl3_val.main(argv)

    res = tiles27.run_fold(0, targets, w.data / "val", w.model, w.adapters[0], tmp_path / "work", tmp_path / "out",
                           runner=runner)
    assert res["control"] == 0 and res["control_check"]["ok"] == 1 and not res["control_check"]["kept"]
    assert res["tiles"].startswith("skipped") and not (tmp_path / "out" / "tiles_f0").exists()
    # the same fold again under the registered rule, with a reference 0.1 logit off on one code of one photo (as on the
    # L4: off by more than 0.05 for the photos rule, a tiny mean |dP|): the control run is reused, the tiles run
    data = json.loads(original)
    ref = data["folds"]["0"]["control_reference"][first]
    code = sorted(ref)[0]
    ref[code] = 1 / (1 + math.exp(-(tiles27.exact_logit(ref[code]) + 0.1)))
    targets.write_text(json.dumps(data), encoding="utf-8")
    photos = tiles27.run_fold(0, targets, w.data / "val", w.model, w.adapters[0], tmp_path / "work", tmp_path / "out",
                              runner=runner)
    assert photos["control"] == "done" and not photos["control_check"]["kept"] and photos["tiles"].startswith("skipped")
    again = tiles27.run_fold(0, targets, w.data / "val", w.model, w.adapters[0], tmp_path / "work", tmp_path / "out",
                             runner=runner, control_rule="mean_dp")
    assert again["control"] == "done" and again["control_check"]["kept"] and again["tiles"] == 0
    assert (tmp_path / "out" / "tiles_f0" / "summary.json").is_file()


def test_a_run_without_summary_is_run_again(tmp_path, monkeypatch):
    """run.json is written before generation (kw.infer_val); only summary.json marks a finished run."""
    data = {"rule": {"control_n": 0, "control_min_ok": 0}, "folds": {"0": {"control_image_ids": [], "control_reference": {},
                                                                              "targets": []}}}
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "out"
    (out / "control_f0").mkdir(parents=True)
    (out / "control_f0" / "run.json").write_text("{}")
    (out / "control_f0" / "raw.jsonl").write_text("")
    calls = []

    def runner(argv, log_path):
        dest = Path(argv[argv.index("--out") + 1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "raw.jsonl").write_text("")
        (dest / "summary.json").write_text("{}")
        calls.append(dest.name)
        return 0

    res = tiles27.run_fold(0, targets, tmp_path / "val", tmp_path / "m", tmp_path / "a", tmp_path / "work", out,
                           runner=runner)
    assert calls == ["control_f0", "tiles_f0"] and res["control"] == 0 and res["tiles"] == 0
    again = tiles27.run_fold(0, targets, tmp_path / "val", tmp_path / "m", tmp_path / "a", tmp_path / "work", out,
                             runner=runner)
    assert again["control"] == "done" and again["tiles"] == "done" and calls == ["control_f0", "tiles_f0"]


def test_make_saves_lossless_tiles_and_the_photos_own_jpeg_bytes(tmp_path):
    from PIL import Image
    val = tmp_path / "val"
    (val / "fold3" / "images").mkdir(parents=True)
    image_id = "f" * 32
    src = val / "fold3" / "images" / f"{image_id}.jpg"
    Image.effect_noise((900, 700), 40).convert("RGB").save(src, "JPEG", quality=90)
    boxes = tiles27.tile_boxes(900, 700)
    data = {"folds": {"0": {"control_image_ids": [image_id], "targets": [
        {"image_id": image_id, "width": 900, "height": 700,
         "tiles": [{"tile": i, "tile_id": tiles27.tile_id(image_id, i), "box": b} for i, b in enumerate(boxes)]}]}}}
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps(data), encoding="utf-8")
    counts = tiles27.make(targets, val, tmp_path / "in")
    assert counts == {"control": 1, "tiles": 4, "missing": 0}
    assert (tmp_path / "in" / "control" / "fold0" / "images" / f"{image_id}.jpg").read_bytes() == src.read_bytes()
    loaded = kvlm.load_image(src)
    for i, box in enumerate(boxes):
        tile = kvlm.load_image(tmp_path / "in" / "tiles" / "fold0" / "images" / f"{tiles27.tile_id(image_id, i)}.png")
        assert tile.tobytes() == loaded.crop(tuple(box)).tobytes()                     # lossless
