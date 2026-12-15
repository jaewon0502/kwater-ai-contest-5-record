"""The next-train sessions rehearsed on the Mac (CPU) with the tiny random Qwen3.5 and drawn photos (no competition photo).

    PYTHONPATH=<transformers 5.2.0 site> .venv/bin/python -m pytest tests/test_next27_session.py -q -m "slow or not slow"

Same world as tests/test_session_q35.py (12 drawn photos in 3 folds, the real colab/session_q35.sh with
KW_Q35_REHEARSAL=1). Three runs, each through colab/session_next27.sh where the real job goes through it:
1. a fold-0 training with the C3 arguments (--decision-mix 0.2 --log-decision-loss) and its epoch-3 validation;
2. that adapter, uploaded the way the Mac does it (tar split in 10 MB-style parts + sha256), as the "B0" input of the
   probe session n27_p: no training, validations at 384 / 1024 tokens on fold 0 and on folds 1 and 2 (its own training
   photos), and gates.json;
3. a candidate run with "requires" (gates forced to pass here), training, validation and the extra validation of the
   uploaded adapter in the same runtime.
Skipped without transformers >= 5.2 (and fla's version check needs an importable fla; on a Mac without CUDA,
transformers never uses it).
"""

import json
import os
import subprocess
import tarfile

import pytest

from kw import paths, qwen35

from test_session_q35 import world  # noqa: F401  (the fixture)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not qwen35.transformers_ok(), reason="transformers 5.2 이상이 필요합니다 (Qwen3.5)"),
    pytest.mark.skipif(not (qwen35.META_DIR / "tokenizer.json").is_file(), reason="models/Qwen3.5-4B-meta 가 없습니다"),
    pytest.mark.skipif(not paths.LAWS_JSONL.is_file(), reason="법령 색인이 없습니다"),
]
TINY_EXPECT = {"lora_modules": 62, "trainable_parameters": 146_176}


def config(world, cid, **changes):
    cfg = json.loads((paths.REPO / "colab" / "v1" / f"next27_{cid}.json").read_text(encoding="utf-8"))
    cfg["model"]["dir"] = world["cfg"]["model"]["dir"]
    cfg["expect"].update(TINY_EXPECT)
    cfg["korean"]["folds_file"] = world["cfg"]["korean"]["folds_file"]
    cfg.update(changes)
    path = world["root"] / f"next27_{cid}.json"
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def run(world, cid, cfg_path):
    env = dict(world["env"], KW_Q35_CFG=str(cfg_path))
    done = subprocess.run(["bash", f"colab/session_n27_{cid}.sh"], cwd=paths.REPO, env=env, capture_output=True,
                          text=True, encoding="utf-8", timeout=2400)
    keep = world["root"] / "persist" / "sessions" / f"n27_{cid}"
    steps_file = keep / "steps.jsonl"
    steps = [json.loads(line) for line in steps_file.read_text(encoding="utf-8").splitlines()] if steps_file.is_file() else []
    return done, keep, steps


@pytest.fixture(scope="module")
def trained_b(world):
    cfg = config(world, "b")
    cfg_data = json.loads(cfg.read_text(encoding="utf-8"))
    cfg_data.pop("requires")
    cfg_data["validate"]["epochs"] = [3]
    cfg.write_text(json.dumps(cfg_data, ensure_ascii=False), encoding="utf-8")
    return run(world, "b", cfg)


def test_a_decision_mix_run_trains_validates_and_logs_both_halves(world, trained_b):
    done, keep, steps = trained_b
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    assert (keep / "DONE").read_text().startswith("ok ")
    assert [s["step"] for s in steps] == ["lora_report", "header_length", "train", "val_e3"] and all(s["rc"] == 0 for s in steps)
    run_dir = world["root"] / "runs" / "expB_v1h_v1c_f0_n27b"
    records = [json.loads(line) for line in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert records and all({"decision_ce", "rest_ce", "plain_ce"} <= set(r) for r in records)
    meta = json.loads((run_dir / "epoch-3" / "kw_train_meta.json").read_text(encoding="utf-8"))
    assert meta["decision_mix"] == 0.2
    assert "판정 토큰: 답의 [3, 9, 15, 23, 29, 35, 41, 45]번째 토큰" in done.stdout      # checked before the model load


@pytest.fixture(scope="module")
def uploaded(world, trained_b):
    """The fold-0 adapter as the Mac uploads it: next27_in/f0_e3_bf16.tar as 4 kB parts + .sha256."""
    import hashlib
    run_dir = world["root"] / "runs" / "expB_v1h_v1c_f0_n27b"
    inputs = world["root"] / "persist" / "next27_in"
    inputs.mkdir(parents=True, exist_ok=True)
    whole = world["root"] / "f0_e3_bf16.tar"
    with tarfile.open(whole, "w") as archive:
        archive.add(run_dir / "epoch-3", arcname="epoch-3-bf16")
    data = whole.read_bytes()
    for k in range(0, len(data), 1 << 20):
        (inputs / f"f0_e3_bf16.tar.part{k // (1 << 20):03d}").write_bytes(data[k:k + (1 << 20)])
    (inputs / "f0_e3_bf16.tar.sha256").write_text(hashlib.sha256(data).hexdigest() + "  f0_e3_bf16.tar\n", encoding="utf-8")
    for k in (1, 2):                                   # stand-ins for the HF B0 adapters of folds 1 and 2
        (inputs / f"f{k}_e3_bf16.tar").write_bytes(data)
    return inputs


@pytest.fixture(scope="module")
def probed(world, uploaded):
    cfg = config(world, "p")
    data = json.loads(cfg.read_text(encoding="utf-8"))
    data.pop("probe_hf_ref")
    cfg.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return run(world, "p", cfg)


def test_the_probe_session_validates_four_ways_without_training_and_writes_the_gates(world, probed):
    done, keep, steps = probed
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    names = [s["step"] for s in steps]
    assert names == ["lora_report", "header_length", "val_p384", "val_p1024", "val_pin1", "val_pin2", "probe_gates"]
    assert all(s["rc"] == 0 for s in steps), (steps, done.stdout[-3000:], done.stderr[-1500:])
    assert "학습 없음 (설정 train.skip)" in done.stdout
    gates = json.loads((keep / "gates.json").read_text(encoding="utf-8"))
    assert set(gates) >= {"r1024", "dmix", "any", "gate"}
    assert isinstance(gates["r1024"]["pass"], bool) and gates["dmix"]["n_in"] == 8      # folds 1 and 2: 8 photos
    runs = world["root"] / "persist" / "runs" / "expB_v1h_v1c_f0_n27p"
    p1024 = json.loads((runs / "val_p1024_hdr47" / "summary.json").read_text(encoding="utf-8"))
    assert p1024["config"]["max_pixels"] == 1048576
    pin = json.loads((runs / "val_pin1_hdr47" / "summary.json").read_text(encoding="utf-8"))
    assert pin["scores"]["timing"]["n_photos"] == 4
    # the random tiny model writes no parsable header unforced, so every record lacks header_probs (P(Y) = 0 by the
    # q21_judge rule) and the gate file says so; on the 27B records every photo has them (oof27 missing_header_probs [])
    lacking = sum(1 for tag in ("pin1", "pin2")
                  for line in (runs / f"val_{tag}_hdr47" / "raw.jsonl").read_text(encoding="utf-8").splitlines()
                  if line.strip() and not json.loads(line).get("header_probs"))
    assert gates["dmix"]["n_missing_header_probs"]["in"] == lacking
    # (the synthetic folds file is not under splits/, so infer_val can only note the overlap; with the real split
    # it counts 4 and --allow-train-overlap lets it score)


def test_a_candidate_with_passed_gates_trains_and_scores_the_baseline_in_the_same_runtime(world, probed):
    gates_file = world["root"] / "persist" / "sessions" / "n27_p" / "gates.json"
    gates = json.loads(gates_file.read_text(encoding="utf-8"))
    for key in ("r1024", "dmix", "any"):
        gates[key]["pass"] = True                       # the guard's own skip path is tested in test_next_train.py
    gates_file.write_text(json.dumps(gates), encoding="utf-8")
    cfg = config(world, "a")
    data = json.loads(cfg.read_text(encoding="utf-8"))
    data["extra_vals"] = [{"tag": "b0e3", "adapter": "next27_in/f0_e3_bf16.tar"}]
    cfg.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    done, keep, steps = run(world, "a", cfg)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    assert "관문 통과: r1024" in done.stdout
    assert [s["step"] for s in steps] == ["lora_report", "header_length", "train", "val_e3", "val_b0e3"]
    assert all(s["rc"] == 0 for s in steps), (steps, done.stdout[-3000:], done.stderr[-1500:])
    summary = json.loads((keep / "summary.json").read_text(encoding="utf-8"))
    assert summary["extra_vals"]["b0e3"]["n_photos"] == 4 and summary["validate"]["e3"]["n_photos"] == 4
    meta = json.loads((world["root"] / "runs" / "expB_v1h_v1c_f0_n27a" / "epoch-3" / "kw_train_meta.json").read_text(encoding="utf-8"))
    assert meta["max_pixels"] == 1048576 and "decision_mix" not in meta
