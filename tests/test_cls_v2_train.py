"""kw.train_lora LoRA_cls_v2 inputs: --analysis, --pairs, --private-root, --max-projected-hours (C-1 / C-4 stub tests).

    KW_DATA_DIR=<data with train_fmt/v1h_v1c, tiny_qwen3vl> .venv/bin/python -m pytest tests/test_cls_v2_train.py -q -m "slow or not slow"

On the CPU with the tiny random Qwen3-VL and the first 8 rows of the v1h training file:
* without the flags nothing changes (identity, hyperparameters; tests/test_next_train.py keeps the bit-identity of
  default training with the big-exl3 code);
* analysis lines go in front of the answer and the header Y/N positions move with them (checked before the model);
  bad analysis files, mismatched pair headers and paths outside --private-root stop the run before the model;
* pair rows join only the stage-1 epochs, pairs whose source photo is not a training row are skipped (fold leakage);
* soft targets + analysis + pairs together resume bit for bit after a hard stop;
* the budget projection writes projection.json and stops with exit 77 when over the limit; a rerun without the
  limit finishes.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from kw import cls_v2_format as clsfmt
from kw import deid_guard, paths, tiny_model, train_lora
from kw.rt import header

TRAIN = paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl"
BASE_TOKENIZER = paths.BASELINE_DIR / "base_model" / "tokenizer.json"
pytestmark = [
    pytest.mark.skipif(not TRAIN.is_file(), reason="v1h 학습 파일이 없습니다"),
    pytest.mark.skipif(not BASE_TOKENIZER.is_file(), reason="기반 모델의 토크나이저 파일이 없습니다"),
]
SMALL = ["--grad-accum", "2", "--max-pixels", str(64 * 32 * 32), "--min-pixels", str(16 * 32 * 32)]
PROMPT = "현장사진의 위험요인을 코드 8줄과 JSON 하나로 답한다."
ANALYSIS = "사진 가운데에 철골 구조물이 있고 작업자 두 명이 그 위에 서 있으며 아래에 자재가 쌓여 있다."


def _write(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    import numpy as np
    root = tmp_path_factory.mktemp("cls_v2_train")
    lines = TRAIN.read_text(encoding="utf-8").splitlines()[:8]
    (root / "train8.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    (root / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    rows = [json.loads(line) for line in lines]
    answers = train_lora.decision_answers(rows)
    _write(root / "analysis.jsonl", [{"sample_id": r["sample_id"], "analysis": ANALYSIS if i % 3 else None,
                                      "hazard_boxes": [[100, 200, 400, 600]] if i % 2 else []} for i, r in enumerate(rows)])
    codes = header.header_codes()
    pairs = []
    rng = np.random.default_rng(0)
    for i, (row, ans) in enumerate(zip(rows, answers)):
        if not any(ans) or len(pairs) == 2:
            continue
        drop = codes[ans.index(True)]
        left = [c for c, a in zip(codes, ans) if a and c != drop]
        img = root / f"P{i}.jpg"
        img.write_bytes(deid_guard.encode(rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)))
        pairs.append({"pair_id": f"P{i:06d}", "source_sample_id": row["sample_id"], "code": drop, "edited_image": str(img),
                      "source_fold": 0, "answers": [c in left for c in codes], "header_text": header.build_header(left),
                      "analysis": ANALYSIS, "hazard_boxes": [[10, 10, 500, 500]]})
    pairs.append(dict(pairs[0], pair_id="P999999", source_sample_id="NOT_A_TRAINING_ROW"))
    _write(root / "pairs.jsonl", pairs)
    soft = [{"sample_id": r["sample_id"], "targets": {[c for c, a in zip(codes, ans) if not a][0]: 0.8}}
            for r, ans in zip(rows, answers)]
    _write(root / "soft.jsonl", soft)
    return {"root": root, "model": tiny_model.ensure(), "rows": rows, "pairs": pairs}


def command(work, out, extra=()):
    return [sys.executable, "-m", "kw.train_lora", "--model", str(work["model"]),
            "--train-file", str(work["root"] / "train8.jsonl"), "--prompt-file", str(work["root"] / "prompt.txt"),
            "--images", "png", "--out", str(out), "--log-file", str(work["root"] / "log.jsonl"), *SMALL, *extra]


def run(cmd, env_extra=None, expect=0):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", KW_DATA_DIR=str(paths.DATA), KW_RAW_DIR=str(paths.RAW))
    env.pop(train_lora.DIE_ENV, None)
    env.update(env_extra or {})
    done = subprocess.run(cmd, cwd=paths.REPO, env=env, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == expect, done.stdout[-3000:] + done.stderr[-3000:]
    return done


def steps_of(out):
    return [json.loads(line) for line in (Path(out) / "steps.jsonl").read_text(encoding="utf-8").splitlines()]


def tensors(folder):
    from safetensors.torch import load_file
    return load_file(str(Path(folder) / "adapter_model.safetensors"))


def bit_equal(a, b):
    import torch
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


A = lambda w: ["--analysis", str(w["root"] / "analysis.jsonl")]  # noqa: E731
PAIRS = lambda w: ["--pairs", str(w["root"] / "pairs.jsonl")]  # noqa: E731


# ----------------------------------------------------------------------------- off and refusals (fast)

def test_without_the_flags_nothing_changes(work):
    argv = ["--model", str(work["model"]), "--train-file", str(work["root"] / "train8.jsonl"), "--out", "x", *SMALL]
    args = train_lora.build_parser().parse_args(argv)
    hp = train_lora._hyperparameters(args)
    assert not {"analysis", "pairs", "private_root", "max_projected_hours", "projection_steps"} & set(hp)
    rows = work["rows"]
    assert train_lora.run_identity(args, rows, PROMPT, "fp32") == train_lora.run_identity(args, rows, PROMPT, "fp32", None, None, None, None)
    on = train_lora.build_parser().parse_args(argv + A(work) + ["--max-projected-hours", "3"])
    assert {"analysis", "max_projected_hours", "projection_steps"} <= set(train_lora._hyperparameters(on))


def _bad_analysis(work, tmp_path, change):
    recs = [json.loads(line) for line in (work["root"] / "analysis.jsonl").read_text().splitlines()]
    change(recs)
    path = tmp_path / "a.jsonl"
    _write(path, recs)
    return ["--analysis", str(path)]


def test_bad_inputs_stop_before_the_model(work, tmp_path):
    base = command(work, tmp_path / "run")[3:]
    with pytest.raises(SystemExit, match="분석 줄이 없는"):
        train_lora.main(base + _bad_analysis(work, tmp_path, lambda r: r.pop()))
    with pytest.raises(SystemExit, match="banned"):
        train_lora.main(base + _bad_analysis(work, tmp_path, lambda r: r[1].update(analysis=ANALYSIS + " 추락 위험.")))
    with pytest.raises(SystemExit, match="four integers"):
        train_lora.main(base + _bad_analysis(work, tmp_path, lambda r: r[1].update(hazard_boxes=[[0, 0, 2000, 10]])))
    bad_pairs = [dict(work["pairs"][0], header_text=header.build_header(list(header.header_codes())))]
    _write(tmp_path / "p.jsonl", bad_pairs)
    with pytest.raises(SystemExit, match="header_text"):
        train_lora.main(base + ["--pairs", str(tmp_path / "p.jsonl")])
    with pytest.raises(SystemExit, match="함께 쓰지 않습니다"):
        train_lora.main(base + A(work) + ["--decision-mix", "0.2"])
    with pytest.raises(SystemExit, match="private-root"):
        train_lora.main(base + A(work) + ["--private-root", str(tmp_path / "shm")])


def test_pairs_from_photos_outside_the_run_are_skipped(work, tmp_path):
    folds = tmp_path / "folds.json"
    fold_of = {r["sample_id"]: (0 if i % 2 else 1) for i, r in enumerate(work["rows"])}
    fold_of[work["pairs"][0]["source_sample_id"]] = 0                     # held out: its pair must be skipped
    fold_of[work["pairs"][1]["source_sample_id"]] = 1                     # trained: its pair is used
    folds.write_text(json.dumps({"version": 1, "seed": 0, "n_folds": 2, "fold_of": fold_of}))
    held = [p for p in work["pairs"] if fold_of.get(p["source_sample_id"]) == 0]
    assert held, "fixture: a pair from the held-out fold"
    pairs = [dict(p, source_fold=fold_of.get(p["source_sample_id"], 0)) for p in work["pairs"]]
    _write(tmp_path / "pairs_f.jsonl", pairs)
    done = run(command(work, tmp_path / "f", ["--folds-file", str(folds), "--holdout", "0", "--max-steps", "1",
                                              "--pairs", str(tmp_path / "pairs_f.jsonl")]), expect=0)
    _write(tmp_path / "pairs_bad.jsonl", [dict(pairs[1], source_fold=0)])
    with pytest.raises(SystemExit, match="source_fold"):
        train_lora.main(command(work, tmp_path / "g", ["--folds-file", str(folds), "--holdout", "0",
                                                       "--pairs", str(tmp_path / "pairs_bad.jsonl")])[3:])
    line = next(line for line in done.stdout.splitlines() if line.startswith("반사실 짝"))
    trained = sum(1 for p in work["pairs"] if fold_of.get(p["source_sample_id"]) == 1)
    assert f"반사실 짝: {trained}개" in line and f"이 실행 밖 {len(work['pairs']) - trained}개" in line


# ----------------------------------------------------------------------------- runs (slow)

@pytest.mark.slow
def test_analysis_and_pairs_follow_the_stage_epochs(work, tmp_path):
    out = tmp_path / "stage"
    run(command(work, out, ["--epochs", "2", "--soft-last-epoch", "1"] + A(work) + PAIRS(work)))
    steps = steps_of(out)
    ep1, ep2 = [s for s in steps if s["epoch"] == 1], [s for s in steps if s["epoch"] == 2]
    assert len(ep1) == 5 and len(ep2) == 4                        # (8 + 2 pairs) / 2 and 8 / 2
    assert sum(s["n_pair"] for s in ep1) == 2 and sum(s["n_pair"] for s in ep2) == 0
    meta = json.loads((out / "epoch-2" / "kw_train_meta.json").read_text(encoding="utf-8"))
    assert meta["cls_v2"]["pairs"] == 2 and meta["cls_v2"]["pairs_outside"] == 1 and meta["cls_v2"]["analysis_rows"] == 8
    assert meta["cls_v2"]["format"] == clsfmt.FORMAT_VERSION


@pytest.mark.slow
def test_everything_together_resumes_bit_for_bit(work, tmp_path):
    extra = ["--epochs", "2", "--soft-last-epoch", "1", "--ckpt-every", "1", "--soft-targets",
             str(work["root"] / "soft.jsonl")] + A(work) + PAIRS(work)
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    run(command(work, whole, extra))
    run(command(work, cut, extra), {train_lora.DIE_ENV: "3"}, expect=train_lora.DIE_EXIT_CODE)
    run(command(work, cut, extra))
    assert bit_equal(tensors(whole / "epoch-2"), tensors(cut / "epoch-2"))
    assert [s["n_soft"] for s in steps_of(whole) if s["epoch"] == 2] == [0, 0, 0, 0]


@pytest.mark.slow
def test_budget_projection_stops_and_resumes(work, tmp_path):
    out = tmp_path / "budget"
    run(command(work, out, ["--epochs", "1", "--max-projected-hours", "0.000001", "--projection-steps", "1"]),
        expect=train_lora.BUDGET_EXIT_CODE)
    projection = json.loads((out / "projection.json").read_text())
    assert projection["steps_measured"] == 1 and projection["projected_hours"] > projection["limit_hours"]
    assert list((out / "ckpt").glob("step-*"))
    run(command(work, out, ["--epochs", "1"]))
    assert (out / "training_summary.json").is_file() and len(steps_of(out)) == 4


@pytest.mark.slow
def test_private_root_sees_through_symlinks(work, tmp_path):
    shm = tmp_path / "shm"
    shm.mkdir()
    for name in ("train8.jsonl", "analysis.jsonl"):
        shutil.copy(work["root"] / name, shm / name)
    data = shm / "data"
    data.symlink_to(paths.DATA, target_is_directory=True)
    cmd = [sys.executable, "-m", "kw.train_lora", "--model", str(work["model"]), "--train-file", str(shm / "train8.jsonl"),
           "--prompt-file", str(work["root"] / "prompt.txt"), "--images", "png", "--out", str(shm / "out"),
           "--log-file", str(work["root"] / "log.jsonl"), *SMALL, "--max-steps", "1", "--analysis",
           str(shm / "analysis.jsonl"), "--private-root", str(shm)]
    env = {"KW_DATA_DIR": str(data)}
    done = subprocess.run(cmd, cwd=paths.REPO, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", KW_RAW_DIR=str(paths.RAW), **env),
                          capture_output=True, text=True)
    assert done.returncode != 0 and "private-root" in done.stderr              # the photos resolve outside (symlink)


@pytest.mark.slow
def test_bundle_build_outputs_feed_the_trainer(tmp_path):
    """Contract: tools/cls_v2_bundle.py build -> kw.train_lora --analysis --pairs --soft-targets, end to end."""
    from tests import test_cls_v2_bundle as tb
    from tools import cls_v2_bundle as cb
    lines = [line for line in TRAIN.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in lines]
    pick = list(range(10)) + [next(i for i, r in enumerate(rows) if len(r["codes"]) >= 2)]
    train_file = tmp_path / "train.jsonl"
    train_file.write_text("".join(lines[i] + "\n" for i in dict.fromkeys(pick)), encoding="utf-8")
    bundle, _rec = tb.make_bundle(tmp_path, cb.Train(train_file))
    built = tmp_path / "built"
    summary = cb.build(bundle, built, cb.Train(train_file))
    extra = ["--epochs", "2", "--soft-last-epoch", "1", "--analysis", str(built / cb.OUT_ANALYSIS),
             "--pairs", str(built / cb.OUT_PAIRS)]
    if (built / cb.OUT_SOFT).is_file():
        extra += ["--soft-targets", str(built / cb.OUT_SOFT)]
    cmd = [sys.executable, "-m", "kw.train_lora", "--model", str(tiny_model.ensure()), "--train-file", str(train_file),
           "--prompt-file", str(paths.REPO / "prompts" / "system_prompt_v1c_h.txt"), "--images", "png",
           "--out", str(tmp_path / "run"), "--log-file", str(tmp_path / "log.jsonl"), *SMALL, *extra]
    run(cmd)
    meta = json.loads((tmp_path / "run" / "epoch-2" / "kw_train_meta.json").read_text(encoding="utf-8"))
    assert meta["cls_v2"]["pairs"] == summary["outputs"][cb.OUT_PAIRS]["lines"] and meta["cls_v2"]["analysis_rows"] == len(pick)
