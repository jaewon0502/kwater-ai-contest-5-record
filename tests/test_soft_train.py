"""kw.train_lora --soft-targets / --soft-last-epoch (Phase 2-4 wiring of 02_검증/분류_v2_20261130/soft_target_design.md).

    KW_DATA_DIR=<data with train_fmt/v1h_v1c, tiny_qwen3vl> .venv/bin/python -m pytest tests/test_soft_train.py -q -m "slow or not slow"

On the CPU with the tiny random Qwen3-VL and the first 8 rows of the v1h training file:
* without the flags nothing changes (identity, hyperparameters; tests/test_next_train.py keeps the bit-identity of
  default training with the big-exl3 code);
* bad combinations and bad target files stop the run before the model is loaded;
* targets equal to the labels give the default losses (same number through the supervised-positions path);
* real soft targets change the loss, are logged (n_soft) and recorded (meta, config hash);
* --soft-last-epoch turns them off after that epoch; a hard stop and resume gives the same adapter bit for bit.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kw import paths, tiny_model, train_lora
from kw.rt import header

TRAIN = paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl"
BASE_TOKENIZER = paths.BASELINE_DIR / "base_model" / "tokenizer.json"
pytestmark = [
    pytest.mark.skipif(not TRAIN.is_file(), reason="v1h 학습 파일이 없습니다"),
    pytest.mark.skipif(not BASE_TOKENIZER.is_file(), reason="기반 모델의 토크나이저 파일이 없습니다"),
]
SMALL = ["--grad-accum", "2", "--max-pixels", str(64 * 32 * 32), "--min-pixels", str(16 * 32 * 32)]
PROMPT = "현장사진의 위험요인을 코드 8줄과 JSON 하나로 답한다."


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    root = tmp_path_factory.mktemp("soft_train")
    lines = TRAIN.read_text(encoding="utf-8").splitlines()[:8]
    (root / "train8.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    (root / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    rows = [json.loads(line) for line in lines]
    answers = train_lora.decision_answers(rows)
    codes = header.header_codes()
    equal, soft = [], []
    for row, ans in zip(rows, answers):
        equal.append({"sample_id": row["sample_id"], "targets": {c: 1.0 if a else 0.0 for c, a in zip(codes, ans)}})
        negatives = [c for c, a in zip(codes, ans) if not a]
        soft.append({"sample_id": row["sample_id"], "targets": {negatives[0]: 0.8}})
    soft.append({"sample_id": "not_in_this_run", "targets": {"other": 0.8}})
    for name, lines_ in (("equal.jsonl", equal), ("soft.jsonl", soft)):
        (root / name).write_text("".join(json.dumps(r) + "\n" for r in lines_), encoding="utf-8")
    return {"root": root, "model": tiny_model.ensure(), "rows": rows}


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


# ----------------------------------------------------------------------------- off and refusals (fast)

def test_without_soft_targets_identity_and_hyperparameters_are_unchanged(work):
    argv = ["--model", str(work["model"]), "--train-file", str(work["root"] / "train8.jsonl"), "--out", "x", *SMALL]
    args = train_lora.build_parser().parse_args(argv)
    assert args.soft_targets is None and args.soft_last_epoch is None
    assert not any(k.startswith("soft_") for k in train_lora._hyperparameters(args))
    rows = work["rows"]
    assert train_lora.run_identity(args, rows, PROMPT, "fp32") == train_lora.run_identity(args, rows, PROMPT, "fp32", None, None, None)
    on = train_lora.build_parser().parse_args(argv + ["--soft-targets", str(work["root"] / "soft.jsonl")])
    assert {"soft_targets", "soft_last_epoch"} <= set(train_lora._hyperparameters(on))
    with_soft = train_lora.run_identity(on, rows, PROMPT, "fp32", None, None, {"content": "x", "rule": "r"})
    assert with_soft[0] != train_lora.run_identity(args, rows, PROMPT, "fp32")[0]


@pytest.mark.parametrize("extra,match", [
    (["--soft-last-epoch", "1"], "함께만"),
    (["--soft-targets", "SOFT", "--log-decision-loss"], "한 번에 한 가지"),   # with --decision-mix: tests/test_v2_combo.py
    (["--soft-targets", "SOFT", "--soft-last-epoch", "4"], "1..3"),
    (["--soft-targets", "BAD"], "라벨 양성"),
    (["--soft-allow-positive"], "함께만"),
])
def test_bad_soft_options_stop_before_the_model(work, tmp_path, extra, match):
    row = next(r for r in work["rows"] if r["codes"])
    bad = tmp_path / "bad.jsonl"
    code = next(c for c in header.header_codes() if c in row["codes"])
    bad.write_text(json.dumps({"sample_id": row["sample_id"], "targets": {code: 0.9}}) + "\n")
    extra = [str(work["root"] / "soft.jsonl") if a == "SOFT" else str(bad) if a == "BAD" else a for a in extra]
    with pytest.raises(SystemExit, match=match):
        train_lora.main(command(work, tmp_path / "run")[3:] + extra)


# ----------------------------------------------------------------------------- runs (slow)

@pytest.fixture(scope="module")
def default_run(work):
    out = work["root"] / "default"
    run(command(work, out, ["--epochs", "1"]))
    return out


@pytest.fixture(scope="module")
def soft_run(work):
    out = work["root"] / "soft"
    run(command(work, out, ["--epochs", "1", "--soft-targets", str(work["root"] / "soft.jsonl")]))
    return out


@pytest.fixture(scope="module")
def equal_run(work):
    out = work["root"] / "equal"
    run(command(work, out, ["--epochs", "1", "--soft-targets", str(work["root"] / "equal.jsonl")]))
    return out


@pytest.mark.slow
def test_targets_equal_to_the_labels_give_the_default_losses(default_run, equal_run):
    base, eq = steps_of(default_run), steps_of(equal_run)
    assert len(base) == len(eq) == 4 and all(s["n_soft"] == 2 for s in eq)
    for a, b in zip(base, eq):
        assert b["loss"] == pytest.approx(a["loss"], rel=1e-4) and b["lr"] == a["lr"]


@pytest.mark.slow
def test_soft_targets_change_the_loss_and_are_recorded(default_run, equal_run, soft_run):
    # The tiny random model puts nearly the same probability on " Y" and " N", so a 0.8 target moves the step loss
    # only a little; it must still stand far above the arithmetic noise of the supervised-positions path.
    base, eq, soft = steps_of(default_run), steps_of(equal_run), steps_of(soft_run)
    noise = max(max(abs(a["loss"] - b["loss"]) for a, b in zip(base, eq)), 1e-6)
    assert abs(soft[0]["loss"] - base[0]["loss"]) > 100 * noise
    assert all(s["n_soft"] == 2 for s in soft)
    meta = json.loads((soft_run / "epoch-1" / "kw_train_meta.json").read_text(encoding="utf-8"))
    st = meta["soft_targets"]
    assert st["n_rows"] == 8 and st["n_skipped_lines"] == 1 and st["last_epoch"] == 1 and st["file"] == "soft.jsonl"
    assert sum(st["per_code_below_1"].values()) == 8
    assert "soft_targets" not in json.loads((default_run / "epoch-1" / "kw_train_meta.json").read_text(encoding="utf-8"))
    assert not bit_equal(tensors(default_run / "epoch-1"), tensors(soft_run / "epoch-1"))


@pytest.mark.slow
def test_soft_last_epoch_turns_the_targets_off_afterwards(work, tmp_path):
    out = tmp_path / "last"
    run(command(work, out, ["--epochs", "2", "--soft-last-epoch", "1", "--soft-targets", str(work["root"] / "soft.jsonl")]))
    steps = steps_of(out)
    assert [s["n_soft"] for s in steps if s["epoch"] == 1] == [2, 2, 2, 2]
    assert [s["n_soft"] for s in steps if s["epoch"] == 2] == [0, 0, 0, 0]


@pytest.mark.slow
def test_a_soft_run_resumes_exactly(work, soft_run, tmp_path):
    out = tmp_path / "resumed"
    cmd = command(work, out, ["--epochs", "1", "--ckpt-every", "1", "--soft-targets", str(work["root"] / "soft.jsonl")])
    run(cmd, {train_lora.DIE_ENV: "2"}, expect=train_lora.DIE_EXIT_CODE)
    run(cmd)
    assert bit_equal(tensors(out / "epoch-1"), tensors(soft_run / "epoch-1"))


@pytest.mark.slow
def test_allow_positive_trains_on_a_positive_below_one_and_records_the_rule(work, tmp_path):
    """--soft-allow-positive (distillation): the label-positive 0.9 target that is refused by default trains, and the
    run's meta and identity carry the positive rule."""
    row = next(r for r in work["rows"] if r["codes"])
    code = next(c for c in header.header_codes() if c in row["codes"])
    pos = tmp_path / "pos.jsonl"
    pos.write_text(json.dumps({"sample_id": row["sample_id"], "targets": {code: 0.9}}) + "\n")
    out = tmp_path / "pos_run"
    run(command(work, out, ["--epochs", "1", "--soft-targets", str(pos), "--soft-allow-positive"]))
    meta = json.loads((out / "epoch-1" / "kw_train_meta.json").read_text(encoding="utf-8"))
    assert meta["soft_targets"]["n_rows"] == 1 and "may be below 1.0" in meta["soft_targets"]["rule"]
