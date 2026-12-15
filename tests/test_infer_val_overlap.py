"""kw.infer_val never scores the photos a model was trained on without saying so (W3-SPL-1).

    .venv/bin/python -m pytest tests/test_infer_val_overlap.py -q

The unit part builds a small idmap, folds file and converted training file in a temporary folder.
The command part drives kw.infer_val.main in-process on the ten kit sample photos with the tiny random
model (data/tiny_qwen3vl, CPU, a few seconds), with kw.paths pointed at the temporary folder.
"""

import csv
import json
import shutil
from pathlib import Path

import pytest

from kw import infer_val, paths

REPO = Path(__file__).resolve().parents[1]
TINY = paths.DATA / "tiny_qwen3vl"
KIT_IDS = [json.loads(line)["image_id"] for line in (paths.KIT_SAMPLE_INPUT / "manifest.jsonl").read_text().splitlines()
           if line.strip()]
SAMPLES = [f"S{900 + k}C001" for k in range(len(KIT_IDS))]          # stand-in sample_ids, one per kit photo
FOLD = {sid: k % 3 for k, sid in enumerate(SAMPLES)}                  # K=3: photos 0,3,6,9 in fold 0


@pytest.fixture
def world(tmp_path, monkeypatch):
    """data/val/idmap.csv, splits/folds_t_k3.json and train_fmt/fmt/train.jsonl for the ten kit photos."""
    val = tmp_path / "data" / "val"
    val.mkdir(parents=True)
    with open(val / "idmap.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["image_id", "sample_id", "fold", "group_id", "source_image", "width", "height"])
        for image_id, sid in zip(KIT_IDS, SAMPLES):
            writer.writerow([image_id, sid, FOLD[sid], sid, "images/x.png", 1, 1])
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "folds_t_k3.json").write_text(json.dumps({"n_folds": 3, "fold_of": FOLD}), encoding="utf-8")
    fmt = tmp_path / "data" / "train_fmt" / "fmt"
    fmt.mkdir(parents=True)
    (fmt / "train.jsonl").write_text("".join(json.dumps({"sample_id": sid}) + "\n" for sid in SAMPLES), encoding="utf-8")
    monkeypatch.setattr(paths, "DATA", tmp_path / "data")
    monkeypatch.setattr(paths, "VAL_DIR", val)
    monkeypatch.setattr(paths, "SPLITS", splits)
    monkeypatch.setattr(paths, "BASELINE_DIR", tmp_path / "kwater-baseline")
    return tmp_path


def holdout_meta(k, fold_of=FOLD, rows_hash=True):
    """kw_train_meta.json as kw.train_lora writes it for --folds-file folds_t_k3.json --holdout k."""
    meta = {"format": 1, "split": f"folds_t_k3:holdout{k}", "train_file": "train.jsonl"}
    if rows_hash:
        meta["rows_hash"] = infer_val._sha256_json([sid for sid in SAMPLES if fold_of[sid] != k])
    return meta


# ----------------------------------------------------------------------------- counting

def test_holdout_adapter_counts_the_photos_outside_its_holdout_fold(world):
    overlap = infer_val.train_overlap(holdout_meta(0), KIT_IDS)
    assert overlap["n_train_overlap"] == 6 and overlap["n_known"] == 10 and overlap["folds_check"] == "rows_hash"
    assert infer_val.overlap_problems(overlap) and "6장" in infer_val.overlap_problems(overlap)[0]
    fold0 = [i for i, sid in zip(KIT_IDS, SAMPLES) if FOLD[sid] == 0]
    clean = infer_val.train_overlap(holdout_meta(0), fold0)
    assert clean["n_train_overlap"] == 0 and infer_val.overlap_problems(clean) == []


def test_all_adapter_counts_every_known_photo(world):
    overlap = infer_val.train_overlap({"split": "all"}, KIT_IDS[:4] + ["f" * 32])
    assert overlap["n_train_overlap"] == 4 and overlap["n_known"] == 4
    assert any("1장" in note for note in overlap["notes"])                      # the unknown photo is reported


def test_a_folds_file_rebuilt_after_training_is_not_trusted(world):
    trained_with = {sid: (FOLD[sid] + 1) % 3 for sid in SAMPLES}               # the folds the adapter really used
    overlap = infer_val.train_overlap(holdout_meta(0, fold_of=trained_with), KIT_IDS)
    assert overlap["folds_check"] == "changed" and overlap["n_train_overlap"] is None
    assert infer_val.overlap_problems(overlap) == overlap["notes"] != []


def test_without_rows_hash_the_count_is_given_and_the_gap_is_noted(world):
    overlap = infer_val.train_overlap(holdout_meta(1, rows_hash=False), KIT_IDS)
    assert overlap["n_train_overlap"] == 7 and overlap["folds_check"] == ""
    assert any("rows_hash" in note for note in overlap["notes"])


@pytest.mark.parametrize("meta", [{}, {"split": "folds_missing:holdout0"}, {"split": "oddly shaped"}])
def test_unknown_training_split_gives_no_count_and_no_stop(world, meta):
    overlap = infer_val.train_overlap(meta, KIT_IDS)
    assert overlap["n_train_overlap"] is None and overlap["notes"] and infer_val.overlap_problems(overlap) == []


def test_photos_outside_idmap_cannot_be_counted(world):
    overlap = infer_val.train_overlap({"split": "all"}, ["0" * 32, "1" * 32])
    assert overlap["n_train_overlap"] is None and overlap["n_known"] == 0


def test_the_organiser_adapter_counts_as_trained_on_everything(world, tmp_path):
    theirs = paths.BASELINE_DIR / "adapter"
    theirs.mkdir(parents=True)
    (theirs / "adapter_model.safetensors").write_bytes(b"organiser weights")
    copy = tmp_path / "copy_of_baseline_adapter"
    shutil.copytree(theirs, copy)
    sha = infer_val._sha256_file(copy / "adapter_model.safetensors")
    overlap = infer_val.train_overlap({}, KIT_IDS, str(copy), sha)
    assert overlap["adapter_split"] == "all" and overlap["n_train_overlap"] == 10
    (copy / "adapter_model.safetensors").write_bytes(b"other weights!!!!")   # same size, other content
    other = infer_val.train_overlap({}, KIT_IDS, str(copy), infer_val._sha256_file(copy / "adapter_model.safetensors"))
    assert other["adapter_split"] is None and other["n_train_overlap"] is None


def test_documented_examples_use_the_folds_file_and_leave_bench200_unscored():
    doc = (REPO / "kw" / "infer_val.py").read_text(encoding="utf-8").split('"""')[1]
    vlm_doc = (REPO / "kw" / "rt" / "vlm.py").read_text(encoding="utf-8").split('"""')[1]
    for text in (doc, vlm_doc):
        assert "--input-dir data/val/fold" not in text and "--folds-file splits/folds_v1_k3_seed42.json --fold 0" in text
    for line in doc.splitlines():
        if "bench200" in line and "kw.infer_val" in line:
            assert "--no-score" in line
    script = (REPO / "colab" / "run_infer_val.sh").read_text(encoding="utf-8")
    assert 'INPUT=(--input-dir "$KW_DATA_DIR/val/bench200" --no-score)' in script


# ----------------------------------------------------------------------------- the command

def _eval_folder(root):
    """The kit photos as an evaluation folder with a (stand-in) truth file, so a run would be scored."""
    folder = root / "kit_scored"
    shutil.copytree(paths.KIT_SAMPLE_INPUT, folder)
    (folder / "truth.jsonl").write_text("".join(
        json.dumps({"schema_version": "1.0", "image_id": i, "status": "no_visible_hazard", "hazards": {},
                    "scene_evidence": "작업장 바닥과 벽이 보이고 위험 요인은 보이지 않는다."}, ensure_ascii=False) + "\n"
        for i in KIT_IDS), encoding="utf-8")
    return folder


def _model(root, meta):
    model = root / "tiny"
    model.mkdir()
    for f in TINY.iterdir():
        (model / f.name).symlink_to(f)
    (model / "kw_train_meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    return model


def _argv(root, model, out, *extra):
    return ["--model", str(model), "--prompt-file", str(REPO / "prompts" / "system_prompt_v1c_h.txt"), "--allow-cpu",
            "--max-new-tokens", "8", "--max-pixels", "65536", "--min-pixels", "16384", "--out", str(root / out),
            "--log-file", str(root / "log.jsonl"), *extra]


needs_tiny = pytest.mark.skipif(not (TINY / "model.safetensors").is_file(), reason="data/tiny_qwen3vl 이 없습니다 (python -m kw.tiny_model)")


@needs_tiny
def test_scoring_training_photos_stops_before_the_model_is_loaded(world, capsys):
    model = _model(world, holdout_meta(0))
    folder = _eval_folder(world)
    with pytest.raises(SystemExit) as stop:
        infer_val.main(["--input-dir", str(folder), *_argv(world, model, "scored")])
    assert "--allow-train-overlap" in str(stop.value) and "--no-score" in str(stop.value)
    assert "주의: 채점할 사진 10장 가운데 6장이 이 모델의 학습 사진입니다" in capsys.readouterr().err
    assert not (world / "scored").exists() and not (world / "log.jsonl").exists()


@needs_tiny
def test_no_score_runs_and_records_the_overlap_without_a_score(world):
    model = _model(world, holdout_meta(0))
    folder = _eval_folder(world)
    assert infer_val.main(["--input-dir", str(folder), "--no-score", *_argv(world, model, "timing")]) == 0
    assert not (world / "timing" / "score.json").exists() and not (world / "timing" / "input" / "truth.jsonl").exists()
    summary = json.loads((world / "timing" / "summary.json").read_text(encoding="utf-8"))
    assert summary["split"] == "kit_scored" and summary["train_overlap"]["n_train_overlap"] == 6
    assert "rule_score" not in summary["scores"] and summary["scores"]["n_train_overlap"] == 6
    logged, = [json.loads(line) for line in (world / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert logged["split"] == "kit_scored" and logged["train_overlap"]["n_train_overlap"] == 6


@needs_tiny
def test_allow_train_overlap_scores_and_tags_the_split(world, capsys):
    model = _model(world, holdout_meta(0))
    folder = _eval_folder(world)
    assert infer_val.main(["--input-dir", str(folder), "--allow-train-overlap", *_argv(world, model, "allowed")]) == 0
    assert "주의: 이 점수는 검증 점수가 아닙니다" in capsys.readouterr().out
    summary = json.loads((world / "allowed" / "summary.json").read_text(encoding="utf-8"))
    assert summary["split"] == "kit_scored+train6" and "rule_score" in summary["scores"]
    logged, = [json.loads(line) for line in (world / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert logged["split"] == "kit_scored+train6" and logged["scores"]["n_train_overlap"] == 6


@needs_tiny
def test_the_held_out_fold_is_scored_without_a_stop(world):
    model = _model(world, holdout_meta(0))
    folder = _eval_folder(world)
    held_out = [i for i, sid in zip(KIT_IDS, SAMPLES) if FOLD[sid] == 0]
    (folder / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in held_out), encoding="utf-8")
    assert infer_val.main(["--input-dir", str(folder), *_argv(world, model, "fold0")]) == 0
    summary = json.loads((world / "fold0" / "summary.json").read_text(encoding="utf-8"))
    assert summary["split"] == "kit_scored" and summary["scores"]["n_train_overlap"] == 0
    assert summary["train_overlap"]["folds_check"] == "rows_hash" and "rule_score" in summary["scores"]
