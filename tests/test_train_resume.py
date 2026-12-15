"""kw.train_lora on the tiny model (CPU): exact resume, refused checkpoints, mirror, epoch adapters.

    .venv/bin/python -m pytest tests/test_train_resume.py -q -m "slow or not slow"

Every training run is a separate process, because the thing under test is "the process died and
the same command was run again". A dropped session is simulated with KW_TRAIN_DIE_AFTER_STEP, which
hard-exits (os._exit) right after that optimizer step. Runs take about 10 seconds each, so the
tests that train carry the marker `slow` and the default run leaves them out (pytest.ini).
"""

import json
import os
import random
import shutil
import subprocess
import sys

import pytest

from kw import paths, tiny_model, train_lora
from kw.rt import vlm

TRAIN = paths.DATA / "train_fmt" / "v1" / "train.jsonl"
pytestmark = [
    pytest.mark.skipif(not TRAIN.is_file(), reason="변환된 학습 파일(data/train_fmt/v1/train.jsonl)이 없습니다"),
    pytest.mark.skipif(not (paths.BASELINE_DIR / "base_model" / "tokenizer.json").is_file(),
                       reason="기반 모델의 토크나이저 파일이 없습니다"),
]

SMALL = ["--grad-accum", "2", "--max-pixels", str(64 * 32 * 32), "--min-pixels", str(16 * 32 * 32)]
PROMPT = "현장사진의 위험요인을 지정된 JSON 하나로 답한다."


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    """A tiny training set (first 8 converted rows, provided PNG photos) and a short prompt."""
    root = tmp_path_factory.mktemp("train_resume")
    lines = TRAIN.read_text(encoding="utf-8").splitlines()[:8]
    (root / "train8.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    (root / "train4.jsonl").write_text("".join(line + "\n" for line in lines[:4]), encoding="utf-8")
    (root / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    return {"root": root, "model": tiny_model.ensure(), "log": root / "log.jsonl"}


def command(work, out, train="train8.jsonl", extra=()):
    return [sys.executable, "-m", "kw.train_lora", "--model", str(work["model"]),
            "--train-file", str(work["root"] / train), "--prompt-file", str(work["root"] / "prompt.txt"),
            "--images", "png", "--out", str(out), "--log-file", str(work["log"]), *SMALL, *extra]


def run(cmd, die_after=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop(train_lora.DIE_ENV, None)
    if die_after is not None:
        env[train_lora.DIE_ENV] = str(die_after)
    return subprocess.run(cmd, cwd=paths.REPO, env=env, capture_output=True, text=True, encoding="utf-8")


def adapter(folder):
    from safetensors.torch import load_file
    return load_file(str(folder / "adapter_model.safetensors"))


def max_diff(a, b):
    assert set(a) == set(b)
    return max(float((a[key] - b[key]).abs().max()) for key in a)


def steps(out):
    return [json.loads(line) for line in (out / "steps.jsonl").read_text(encoding="utf-8").splitlines()]


FOUR = ("--ckpt-every", "2", "--max-steps", "4")


@pytest.fixture(scope="module")
def uninterrupted(work):
    """Four optimizer steps in one go."""
    out = work["root"] / "run_a"
    done = run(command(work, out, extra=FOUR))
    assert done.returncode == 0, done.stdout + done.stderr
    return out


@pytest.fixture(scope="module")
def died_at_2(work):
    """The same command, killed right after optimizer step 2 (a checkpoint step)."""
    out = work["root"] / "died_at_2"
    done = run(command(work, out, extra=FOUR), die_after=2)
    assert done.returncode == train_lora.DIE_EXIT_CODE, done.stdout + done.stderr
    assert [s for s, _ in train_lora.complete_checkpoints(out / "ckpt")] == [2]
    assert [r["step"] for r in steps(out)] == [1, 2]
    return out


def clone(work, source, name):
    target = work["root"] / name
    shutil.copytree(source, target)
    return target


@pytest.mark.slow
def test_same_command_resumes_at_step_2_and_matches_the_uninterrupted_run(work, uninterrupted, died_at_2):
    out = clone(work, died_at_2, "resume_a")
    # leftovers of a save that never finished must be ignored, not loaded
    (out / "ckpt" / "step-000003").mkdir()
    (out / "ckpt" / "step-000003" / "state.json").write_text("{}", encoding="utf-8")
    (out / "ckpt" / ".tmp-step-000004-1").mkdir()
    done = run(command(work, out, extra=FOUR))
    assert done.returncode == 0, done.stdout + done.stderr
    assert "step-000002 에서 시작" in done.stdout
    trained_now = [json.loads(line[6:])["step"] for line in done.stdout.splitlines() if line.startswith("train {")]
    assert trained_now == [3, 4]                              # resumed at step 2, finished 4 steps
    assert [r["step"] for r in steps(out)] == [1, 2, 3, 4]
    assert not list((out / "ckpt").glob(".tmp-*"))
    reference, resumed = adapter(uninterrupted / "ckpt" / "step-000004"), adapter(out / "ckpt" / "step-000004")
    import torch
    for key in reference:
        assert torch.allclose(reference[key], resumed[key], rtol=0, atol=1e-7), key
    assert max_diff(reference, resumed) == 0.0                # on CPU the resume is bit-exact
    assert [r["loss"] for r in steps(out)] == [r["loss"] for r in steps(uninterrupted)]
    state = json.loads((out / "ckpt" / "step-000004" / "state.json").read_text(encoding="utf-8"))
    assert state["global_step"] == 4 and state["n_resumes"] == 1
    assert max(float(v.abs().max()) for k, v in resumed.items() if "lora_B" in k) > 0   # the weights did move


@pytest.mark.slow
def test_death_between_checkpoints_repeats_the_lost_step(work, uninterrupted):
    out = work["root"] / "died_at_3"
    first = run(command(work, out, extra=FOUR), die_after=3)
    assert first.returncode == train_lora.DIE_EXIT_CODE
    assert [r["step"] for r in steps(out)] == [1, 2, 3]
    second = run(command(work, out, extra=FOUR))
    assert second.returncode == 0, second.stdout + second.stderr
    assert "step-000002 에서 시작" in second.stdout
    assert [r["step"] for r in steps(out)] == [1, 2, 3, 4]      # the log line of the repeated step is not doubled
    assert max_diff(adapter(uninterrupted / "ckpt" / "step-000004"), adapter(out / "ckpt" / "step-000004")) == 0.0


@pytest.mark.slow
def test_a_wrong_rng_state_changes_the_result(work, uninterrupted, died_at_2):
    """Negative control: the equality above depends on restoring the dropout RNG."""
    import torch
    out = clone(work, died_at_2, "resume_bad_rng")
    rng_file = out / "ckpt" / "step-000002" / "rng.pt"
    state = torch.load(rng_file, weights_only=True)
    state["torch"] = torch.Generator().manual_seed(12345).get_state()
    torch.save(state, rng_file)
    done = run(command(work, out, extra=FOUR))
    assert done.returncode == 0, done.stdout + done.stderr
    assert max_diff(adapter(uninterrupted / "ckpt" / "step-000004"), adapter(out / "ckpt" / "step-000004")) > 0


@pytest.mark.slow
def test_checkpoint_of_another_configuration_is_refused(work, died_at_2):
    out = clone(work, died_at_2, "refuse")
    before = sorted(p.name for p in (out / "ckpt" / "step-000002").iterdir())
    other_lr = run(command(work, out, extra=(*FOUR, "--lr", "2e-4")))
    assert other_lr.returncode == 2 and "다른 설정" in other_lr.stderr
    other_rows = run(command(work, out, train="train4.jsonl", extra=FOUR))
    assert other_rows.returncode == 2 and "다른 설정" in other_rows.stderr
    never = run(command(work, out, extra=(*FOUR, "--resume", "never")))
    assert never.returncode == 2 and "이전 실행" in never.stderr
    assert sorted(p.name for p in (out / "ckpt" / "step-000002").iterdir()) == before
    assert [r["step"] for r in steps(out)] == [1, 2]
    # cadence, step cap and output folder are not part of the identity: this continues
    relaxed = run(command(work, out, extra=("--ckpt-every", "1", "--max-steps", "3", "--keep", "1")))
    assert relaxed.returncode == 0, relaxed.stdout + relaxed.stderr
    assert [s for s, _ in train_lora.complete_checkpoints(out / "ckpt")] == [3]     # --keep 1


@pytest.mark.slow
def test_answer_logits_only_trains_the_same_adapter_but_is_a_different_configuration(work, uninterrupted, died_at_2):
    out = work["root"] / "answer_only"
    done = run(command(work, out, extra=(*FOUR, "--answer-logits-only")))
    assert done.returncode == 0, done.stdout + done.stderr
    assert [r["loss"] for r in steps(out)] == pytest.approx([r["loss"] for r in steps(uninterrupted)], rel=1e-6)
    assert max_diff(adapter(uninterrupted / "ckpt" / "step-000004"), adapter(out / "ckpt" / "step-000004")) < 1e-6
    mixed = clone(work, died_at_2, "refuse_answer_only")          # the two modes do not share checkpoints
    refused = run(command(work, mixed, extra=(*FOUR, "--answer-logits-only")))
    assert refused.returncode == 2 and "다른 설정" in refused.stderr


@pytest.mark.slow
def test_lost_runtime_is_restored_from_the_mirror(work, uninterrupted):
    out, mirror = work["root"] / "mirrored", work["root"] / "mirror"
    extra = (*FOUR, "--ckpt-mirror", str(mirror))
    first = run(command(work, out, extra=extra), die_after=2)
    assert first.returncode == train_lora.DIE_EXIT_CODE
    assert sorted(p.name for p in mirror.iterdir()) == ["step-000002.tar", "steps.jsonl"]
    shutil.rmtree(out)                                          # the runtime's local disk is gone
    second = run(command(work, out, extra=extra))
    assert second.returncode == 0, second.stdout + second.stderr
    assert "step-000002 에서 시작" in second.stdout
    assert max_diff(adapter(uninterrupted / "ckpt" / "step-000004"), adapter(out / "ckpt" / "step-000004")) == 0.0
    names = sorted(p.name for p in mirror.iterdir())
    assert "step-000004.tar" in names and "epoch-1.tar" in names
    assert len([n for n in names if n.startswith("step-")]) <= 2


@pytest.mark.slow
def test_full_run_saves_every_epoch_and_logs_once(work):
    """4 rows, 2 per step, 2 epochs = 4 steps; killed in epoch 2 and resumed."""
    epochs = ("--epochs", "2", "--ckpt-every", "20")
    straight = work["root"] / "full_a"
    assert run(command(work, straight, "train4.jsonl", epochs)).returncode == 0
    out = work["root"] / "full_b"
    assert run(command(work, out, "train4.jsonl", epochs), die_after=3).returncode == train_lora.DIE_EXIT_CODE
    assert (out / "epoch-1" / "adapter_model.safetensors").is_file() and not (out / "epoch-2").exists()
    done = run(command(work, out, "train4.jsonl", (*epochs, "--units-before", "50")))
    assert done.returncode == 0, done.stdout + done.stderr
    assert "step-000002 에서 시작" in done.stdout                 # the epoch-end checkpoint
    for epoch in (1, 2):
        assert max_diff(adapter(straight / f"epoch-{epoch}"), adapter(out / f"epoch-{epoch}")) == 0.0
    assert max_diff(adapter(out / "epoch-1"), adapter(out / "epoch-2")) > 0
    meta = json.loads((out / "epoch-2" / vlm.TRAIN_META).read_text(encoding="utf-8"))
    assert meta["user_text"] and meta["epoch"] == 2 and meta["global_step"] == 4 and meta["max_pixels"] == 64 * 32 * 32
    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["optimizer_steps"] == 4 and summary["adapters"] == ["epoch-1", "epoch-2"] and summary["n_resumes"] == 1
    assert [h["epoch"] for h in summary["history"]] == [1, 2]

    def logged():
        rows = [json.loads(line) for line in work["log"].read_text(encoding="utf-8").splitlines()]
        return [r for r in rows if r.get("run_dir") == str(out)]

    assert [r["experiment"] for r in logged()] == ["expB_lora"]
    first = logged()[0]
    assert first["duration_sec"] > 0 and first["hardware"] and first["units_before"] == 50 and first["compute_units"] is None
    again = run(command(work, out, "train4.jsonl", epochs))
    assert again.returncode == 0 and "이미 끝난 학습" in again.stdout
    assert len(logged()) == 1                                    # a finished run is not logged twice
    units = run(command(work, out, "train4.jsonl", (*epochs, "--units-after", "47.5")))
    assert units.returncode == 0
    assert [r["experiment"] for r in logged()] == ["expB_lora", "expB_lora_units"]
    assert logged()[1]["compute_units"] == 2.5
    refused = run(command(work, out, "train4.jsonl", (*epochs, "--seed", "43")))
    assert refused.returncode == 2 and "다른 설정" in refused.stderr


@pytest.mark.slow
def test_preflight_reports_memory_and_time_without_checkpoints(work):
    out = work["root"] / "preflight"
    done = run(command(work, out, extra=("--preflight", "--preflight-steps", "1")))
    assert done.returncode == 0, done.stdout + done.stderr
    report = json.loads((out / "preflight.json").read_text(encoding="utf-8"))
    assert len(report["samples"]) == 2 and report["timing"]["sec_per_step_mean"] > 0
    assert report["peak_memory_gib"] and report["timing"]["full_set"]["steps"] == 12
    assert not (out / "ckpt").exists() and not (out / "steps.jsonl").exists()
    assert "스텝당 평균" in done.stdout


# ----------------------------------------------------------------------------- in-process checks

def test_defaults_are_the_baseline_recipe():
    args = train_lora.build_parser().parse_args(["--out", "x"])
    assert (args.lr, args.grad_accum, args.epochs, args.seed) == (1e-4, 16, 3, 42)
    assert (args.max_pixels, args.min_pixels) == (384 * 32 * 32, 128 * 32 * 32)
    assert args.grad_checkpointing == "on" and args.rfs == 0 and args.images == "jpeg"
    assert (args.ckpt_every, args.keep, args.resume) == (20, 2, "auto")
    assert (train_lora.WEIGHT_DECAY, train_lora.WARMUP_RATIO, train_lora.CLIP_NORM) == (0.01, 0.03, 1.0)
    baseline = paths.BASELINE_DIR / "adapter" / "adapter_config.json"
    if baseline.is_file():                                       # the adapter the organiser trained with this recipe
        theirs = json.loads(baseline.read_text(encoding="utf-8"))
        for key in ("r", "lora_alpha", "lora_dropout", "bias", "task_type", "target_modules"):
            assert train_lora.LORA[key] == theirs[key], key


def test_epoch_order_is_the_baseline_shuffle_and_depends_on_seed_and_epoch_only():
    rows = list(range(37))
    for epoch in (1, 2, 3):
        expected = rows.copy()
        random.Random(42 + epoch).shuffle(expected)              # scripts/train.py
        assert train_lora.epoch_order(37, 42, epoch) == expected
    assert train_lora.epoch_order(37, 42, 1) != train_lora.epoch_order(37, 42, 2)


def test_repeat_factor_sampling_is_off_by_default_and_deterministic():
    rows = [{"codes": ["slip_trip"]}] * 90 + [{"codes": ["chemical_exposure"]}] * 10 + [{"codes": []}] * 100
    factors = train_lora.repeat_factors(rows, 0.2)
    assert factors[0] == 1.0 and factors[-1] == 1.0 and abs(factors[95] - 2.0) < 1e-9     # sqrt(0.2 / 0.05)
    order = train_lora.epoch_order(len(rows), 42, 1, factors)
    assert order == train_lora.epoch_order(len(rows), 42, 1, factors)
    assert len(order) == 210 and sorted(set(order)) == list(range(200))


def test_answer_mask_equals_the_baseline_two_pass_method(work):
    """encode_training_sample tokenises the prefix text instead of running the processor twice."""
    processor = vlm.load_processor(work["model"], 16 * 32 * 32, 64 * 32 * 32)
    rows = train_lora.load_rows(work["root"] / "train8.jsonl")[:3]
    for row in rows:
        image = vlm.load_image(paths.TRAIN_DIR / row["image"])
        batch = train_lora.encode_training_sample(processor, PROMPT, row["user_text"], row["target"], image)
        prefix = processor(text=[vlm.build_prefix(processor, PROMPT, row["user_text"])], images=[image], return_tensors="pt")
        n = prefix["input_ids"].shape[-1]                        # the baseline's way of finding the answer start
        assert bool((batch["labels"][0, :n] == -100).all()) and bool((batch["labels"][0, n:] != -100).all())
        answer = processor.tokenizer.decode(batch["labels"][0, n:])
        assert answer == row["target"] + "<|im_end|>\n"
