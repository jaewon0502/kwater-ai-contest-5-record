"""Q21 ① (Qwen3-VL-8B fold 0): kw.train_lora --load-in-4bit, tools/q21_measure.py, tools/q21_judge.py,
colab/session_q21a.sh with colab/v1/q21a.json.

bitsandbytes and CUDA are not on the Mac: the 4-bit loader is checked with transformers mocked, and the
training run that records the quantization uses the plain tiny model in place of the 4-bit load (marked slow).
"""

import argparse
import dataclasses
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from kw import paths, train_lora
from kw.rt import vlm
from kw.rt.codes import MAJOR_CODES

REPO = paths.REPO
sys.path.insert(0, str(REPO / "tools"))
import q21_judge  # noqa: E402
import q21_measure  # noqa: E402

# kw.train_lora.run_identity of this synthetic set-up, computed with main at 3c7bf2e (before --load-in-4bit)
GOLDEN_CONFIG_HASH = "1e355abd66b80eea55c131dd3dfc8731de43fc8c2f7f6ba064c5268b9bab2818"
GOLDEN_ROWS_HASH = "3554d2b8a1e34099053865de8576d1460b807430ec8c6b85315c9607ba93d308"


def identity_setup(tmp_path, extra=()):
    model = tmp_path / "m"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_bytes(b'{"model_type": "qwen3_vl"}\n')
    (model / "model-00001-of-00001.safetensors").write_bytes(b"0123456789")
    args = train_lora.build_parser().parse_args(["--out", str(tmp_path / "o"), "--model", str(model), *extra])
    rows = [{"sample_id": "a", "user_text": "u", "target": "t1"}, {"sample_id": "b", "user_text": "u", "target": "t2"}]
    return args, rows


# ----------------------------------------------------------------------------- kw.train_lora --load-in-4bit

def test_default_identity_is_unchanged(tmp_path):
    args, rows = identity_setup(tmp_path)
    assert args.load_in_4bit is False
    config_hash, rows_hash, core = train_lora.run_identity(args, rows, "prompt", "bf16")
    assert (config_hash, rows_hash) == (GOLDEN_CONFIG_HASH, GOLDEN_ROWS_HASH)
    assert "quantization" not in core
    log = train_lora._log_config(args, core, 2, 1)
    assert "quantization" not in log and "bitsandbytes" not in log
    assert "load_in_4bit" not in train_lora._hyperparameters(args)


def test_4bit_identity_differs_and_names_the_quantization(tmp_path):
    args, rows = identity_setup(tmp_path, ["--load-in-4bit"])
    config_hash, rows_hash, core = train_lora.run_identity(args, rows, "prompt", "bf16")
    assert config_hash != GOLDEN_CONFIG_HASH and rows_hash == GOLDEN_ROWS_HASH
    assert core["quantization"] == train_lora.QLORA_4BIT
    assert core["quantization"]["bnb_4bit_quant_type"] == "nf4" and core["quantization"]["bnb_4bit_use_double_quant"]
    assert core["quantization"]["bnb_4bit_compute_dtype"] == "bfloat16"
    assert set(core["quantization"]["llm_int8_skip_modules"]) == {"visual", "lm_head"}
    assert train_lora._hyperparameters(args)["load_in_4bit"] is True
    assert train_lora._log_config(args, core, 2, 1)["quantization"] == train_lora.QLORA_4BIT
    # the LoRA recipe itself is the one the 4B runs used
    assert core["lora"] == train_lora.LORA and core["lora"]["r"] == 16 and core["lora"]["lora_alpha"] == 32


def test_lora_regex_covers_the_8b_layout():
    """36 layers × 7 projections, the same module names as the 4B (Qwen3-VL-8B config.json, revision 0c351dd)."""
    import re
    pattern = re.compile(train_lora.LORA["target_modules"])
    names = [f"model.language_model.layers.{i}.{m}" for i in range(36) for m in
             ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
              "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
    assert all(pattern.fullmatch(n) for n in names)
    assert not any(pattern.fullmatch(n) for n in ("model.visual.blocks.0.attn.qkv", "model.visual.merger.linear_fc1",
                                                  "lm_head", "model.language_model.embed_tokens"))
    hidden, inter, q_out, kv_out, r = 4096, 12288, 32 * 128, 8 * 128, 16
    per_layer = r * ((hidden + q_out) * 2 + (hidden + kv_out) * 2 + (hidden + inter) * 3)
    expected = json.loads((REPO / "colab" / "v1" / "q21a.json").read_text(encoding="utf-8"))["train"]
    assert 36 * per_layer == expected["expected_trainable_parameters"] == 43_646_976


class _Recorder:
    calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _Recorder.calls.append(kwargs)


def test_load_model_4bit_asks_transformers_for_nf4(monkeypatch, tmp_path):
    import torch
    import transformers
    seen = {}

    class FakeModel:
        generation_config = argparse.Namespace(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)

    def from_pretrained(path, **kwargs):
        seen.update(path=path, **kwargs)
        return FakeModel()

    _Recorder.calls = []
    monkeypatch.setattr(vlm, "pick_device", lambda allow_cpu, device: (torch.device("cuda:0"), torch.bfloat16))
    monkeypatch.setattr(vlm, "load_processor", lambda model_dir, lo, hi: ("processor", lo, hi))
    monkeypatch.setattr(transformers, "BitsAndBytesConfig", _Recorder)
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", from_pretrained)
    model, processor = train_lora.load_model_4bit(tmp_path, 111, 222)
    assert processor == ("processor", 111, 222)
    assert _Recorder.calls == [{"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True,
                                "bnb_4bit_compute_dtype": torch.bfloat16, "llm_int8_skip_modules": ["visual", "lm_head"]}]
    assert seen["dtype"] is torch.bfloat16 and seen["device_map"] == {"": 0} and seen["attn_implementation"] == "sdpa"
    assert seen["local_files_only"] is True and isinstance(seen["quantization_config"], _Recorder)
    assert model.generation_config.do_sample is False and model.generation_config.temperature is None


@pytest.mark.skipif(__import__("torch").cuda.is_available(), reason="CUDA 가 있는 곳에서는 거절하지 않는다")
def test_load_model_4bit_refuses_without_cuda(tmp_path):
    with pytest.raises(RuntimeError):
        train_lora.load_model_4bit(tmp_path, 1, 2)


TRAIN = paths.DATA / "train_fmt" / "v1" / "train.jsonl"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from kw import tiny_model
    root = tmp_path_factory.mktemp("q21_tiny")
    lines = TRAIN.read_text(encoding="utf-8").splitlines()[:4]
    (root / "train4.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    (root / "prompt.txt").write_text("현장사진의 위험요인을 지정된 JSON 하나로 답한다.", encoding="utf-8")
    return {"root": root, "model": tiny_model.ensure()}


def tiny_argv(tiny, out, *extra):
    return ["--model", str(tiny["model"]), "--train-file", str(tiny["root"] / "train4.jsonl"),
            "--prompt-file", str(tiny["root"] / "prompt.txt"), "--images", "png", "--out", str(out),
            "--log-file", str(tiny["root"] / "log.jsonl"), "--grad-accum", "2", "--epochs", "1",
            "--max-pixels", str(64 * 32 * 32), "--min-pixels", str(16 * 32 * 32), *extra]


@pytest.mark.slow
@pytest.mark.skipif(not TRAIN.is_file(), reason="변환된 학습 파일(data/train_fmt/v1/train.jsonl)이 없습니다")
@pytest.mark.skipif(not (paths.BASELINE_DIR / "base_model" / "tokenizer.json").is_file(),
                    reason="기반 모델의 토크나이저 파일이 없습니다")
def test_4bit_run_is_recorded_refused_by_bf16_resume_and_loads_on_the_plain_base(tiny, monkeypatch):
    # The tiny model in place of the 4-bit load: what is checked is the bookkeeping around it.
    monkeypatch.setattr(train_lora, "load_model_4bit", lambda model_dir, lo, hi, device="auto": vlm.load_model(
        model_dir, None, lo, hi, allow_cpu=True, device=device))
    out = tiny["root"] / "q4"
    assert train_lora.main(tiny_argv(tiny, out, "--load-in-4bit")) == 0
    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["core"]["quantization"] == train_lora.QLORA_4BIT
    assert summary["hyperparameters"]["load_in_4bit"] is True
    meta = json.loads((out / "epoch-1" / vlm.TRAIN_META).read_text(encoding="utf-8"))
    assert meta["quantization"] == train_lora.QLORA_4BIT and "bitsandbytes" in meta
    # the same folder without the flag is a different configuration
    with pytest.raises(SystemExit) as refused:
        train_lora.main(tiny_argv(tiny, out))
    assert refused.value.code == 2
    # a 4-bit checkpoint is never resumed by a bf16 run (and the reverse)
    half = tiny["root"] / "q4_half"
    assert train_lora.main(tiny_argv(tiny, half, "--load-in-4bit", "--max-steps", "1")) == 0
    with pytest.raises(SystemExit) as refused:
        train_lora.main(tiny_argv(tiny, half))
    assert refused.value.code == 2
    plain = tiny["root"] / "plain_half"
    assert train_lora.main(tiny_argv(tiny, plain, "--max-steps", "1")) == 0
    with pytest.raises(SystemExit) as refused:
        train_lora.main(tiny_argv(tiny, plain, "--load-in-4bit"))
    assert refused.value.code == 2
    plain_meta = json.loads((plain / "ckpt" / "step-000001" / vlm.TRAIN_META).read_text(encoding="utf-8"))
    assert "quantization" not in plain_meta and "bitsandbytes" not in plain_meta
    # the saved adapter is LoRA weights only and goes onto the plain (unquantized) base
    from safetensors.torch import load_file
    weights = load_file(str(out / "epoch-1" / "adapter_model.safetensors"))
    assert weights and all(".lora_A." in k or ".lora_B." in k for k in weights)
    model, _processor = vlm.load_model(tiny["model"], out / "epoch-1", 16 * 32 * 32, 64 * 32 * 32, allow_cpu=True)
    loaded = {n for n, _p in model.named_parameters() if "lora_" in n}
    assert len(loaded) == len(weights)



@pytest.mark.skipif(not (paths.BASELINE_DIR / "base_model" / "tokenizer.json").is_file(),
                    reason="기반 모델의 토크나이저 파일이 없습니다")
def test_qlora_check_runs_its_steps_on_the_plain_tiny_model(tmp_path):
    """The Colab check (tools/q21_qlora_check.py) without quantization: LoRA, GC, backward, save, reload."""
    import q21_qlora_check
    report = q21_qlora_check.check(no_quant=True, work=tmp_path)
    assert report["ok"], report["problems"]
    assert report["n_lora_with_grad"] == report["n_lora_tensors"] == report["n_saved_tensors"] == report["n_loaded_on_plain_base"]
    assert 0 < report["n_lora_nonzero_grad"] and report["lora_dtypes"] == ["torch.float32"]


# ----------------------------------------------------------------------------- tools/q21_measure.py

def test_measure_records_rc_timing_and_no_oom(tmp_path):
    out = tmp_path / "run"

    def fake_main(argv):
        out.mkdir()
        (out / "raw.jsonl").write_text('{"image_id": "a"}\n', encoding="utf-8")
        (out / "summary.json").write_text(json.dumps({"scores": {"timing": {"generate_seconds": 12.5, "load_seconds": 3.0}},
                                                      "config": {"batch_size": 8, "pool_below": 0, "max_new_tokens": 47}}))
        return 0

    rc, record = q21_measure.measure(["--fold", "0", "--out", str(out)], smi_ms=0, main=fake_main)
    assert rc == 0 and record["oom_events"] == [] and not record["oom_aborted"]
    assert record["timing"]["generate_seconds"] == 12.5 and record["batch_size"] == 8 and record["n_records"] == 1
    assert json.loads((out / "measure.json").read_text(encoding="utf-8"))["rc"] == 0


def _oom_generate(self, batch, *args, **kwargs):
    import torch
    raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")


def _runner_like_main(out):
    """Calls generate the way kw.infer_val.run_batch does: any Exception halves the batch."""
    def main(argv):
        out.mkdir(exist_ok=True)
        halved = 0
        for size in (8, 4):
            try:
                vlm.VLMGenerator.generate(object(), list(range(size)), 900)
            except Exception:
                halved += 1
        (out / "halved.txt").write_text(str(halved))
        return 0
    return main


def test_measure_abort_on_oom_stops_the_run_past_the_retry_handler(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm.VLMGenerator, "generate", _oom_generate)
    out = tmp_path / "bench"
    rc, record = q21_measure.measure(["--out", str(out)], abort_on_oom=True, smi_ms=0, main=_runner_like_main(out))
    assert rc == q21_measure.OOM_EXIT and record["oom_aborted"] is True
    assert len(record["oom_events"]) == 1 and record["oom_events"][0]["batch_size"] == 8
    assert not (out / "halved.txt").exists()                   # nothing after the first OOM ran
    assert vlm.VLMGenerator.generate is _oom_generate          # the patch is undone


def test_measure_without_abort_counts_oom_and_lets_the_batch_be_halved(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm.VLMGenerator, "generate", _oom_generate)
    out = tmp_path / "val"
    rc, record = q21_measure.measure(["--out", str(out)], abort_on_oom=False, smi_ms=0, main=_runner_like_main(out))
    assert rc == 0 and record["oom_aborted"] is False
    assert [e["batch_size"] for e in record["oom_events"]] == [8, 4]
    assert (out / "halved.txt").read_text() == "2"


def test_measure_turns_a_stop_message_into_exit_code_1(tmp_path):
    def stops(argv):
        raise SystemExit("학습 조건과 다릅니다")
    rc, record = q21_measure.measure(["--out", str(tmp_path / "x")], smi_ms=0, main=stops)
    assert rc == 1 and "학습 조건" in record["error"]


def test_is_oom_also_reads_runtime_error_messages():
    assert q21_measure.is_oom(RuntimeError("generate: RuntimeError: CUDA out of memory. Tried to allocate"))
    assert not q21_measure.is_oom(RuntimeError("shape mismatch"))


# ----------------------------------------------------------------------------- tools/q21_judge.py ap

def _synthetic_fold(tmp_path, seed=0):
    """idmap.csv + truth.jsonl over the real k3 sample ids; image_id = md5(sample_id)."""
    fold_of = json.loads((paths.SPLITS / "folds_v1_k3_seed42.json").read_text(encoding="utf-8"))["fold_of"]
    rng = random.Random(seed)
    idmap = tmp_path / "idmap.csv"
    truth = tmp_path / "truth.jsonl"
    ids_by_fold = {}
    with idmap.open("w", encoding="utf-8") as handle, truth.open("w", encoding="utf-8") as gold:
        handle.write("image_id,sample_id,fold\n")
        for sample_id in sorted(fold_of):
            image_id = hashlib.md5(sample_id.encode()).hexdigest()
            handle.write(f"{image_id},{sample_id},9\n")
            codes = [c for c in MAJOR_CODES if rng.random() < 0.2]
            gold.write(json.dumps({"image_id": image_id, "hazards": {c: {} for c in codes}}) + "\n")
            ids_by_fold.setdefault(fold_of[sample_id], []).append(image_id)
    return idmap, truth, ids_by_fold


def _raw(path, ids, seed, drop_probs=()):
    rng = random.Random(seed)
    with open(path, "w", encoding="utf-8") as handle:
        for image_id in ids:
            probs = None if image_id in drop_probs else {c: rng.random() for c in MAJOR_CODES}
            handle.write(json.dumps({"image_id": image_id, "text": "", "header_probs": probs}) + "\n")


def test_ap_matches_sklearn_and_reports_the_five_code_mean(tmp_path):
    from sklearn.metrics import average_precision_score
    idmap, truth, ids_by_fold = _synthetic_fold(tmp_path)
    ids = sorted(ids_by_fold[0])
    _raw(tmp_path / "a.jsonl", ids, 1)
    _raw(tmp_path / "b.jsonl", ids, 2, drop_probs={ids[0]})
    result = q21_judge.judge_ap({"A": tmp_path / "a.jsonl", "B": tmp_path / "b.jsonl"}, 0,
                                paths.SPLITS / "folds_v1_k3_seed42.json", idmap, truth, baseline="A")
    gold = {json.loads(l)["image_id"]: json.loads(l)["hazards"] for l in truth.read_text().splitlines()}
    raw = {json.loads(l)["image_id"]: json.loads(l)["header_probs"] for l in (tmp_path / "a.jsonl").read_text().splitlines()}
    per = {c: average_precision_score([int(c in gold[i]) for i in ids], [raw[i][c] for i in ids]) for c in MAJOR_CODES}
    assert result["n_photos"] == len(ids) == 348
    for code in MAJOR_CODES:
        assert result["runs"]["A"]["per_code_ap"][code] == pytest.approx(per[code], abs=1e-12)
    assert result["runs"]["A"]["macro_ap70"] == pytest.approx(70 * sum(per.values()) / 8)
    five = [c for c in MAJOR_CODES if c not in ("fire_explosion", "chemical_exposure", "electrical_energy")]
    assert result["runs"]["A"]["five_ap70"] == pytest.approx(70 * sum(per[c] for c in five) / 5)
    assert result["runs"]["B"]["n_missing_header_probs"] == 1
    assert result["runs"]["A"]["delta_macro_ap70"] == 0
    assert result["runs"]["B"]["delta_macro_ap70"] == pytest.approx(result["runs"]["B"]["macro_ap70"] - result["runs"]["A"]["macro_ap70"])
    assert "| A |" in q21_judge.render_ap(result)


def test_five_codes_are_the_judge_complement_of_b_only():
    from kw import expb_judge
    assert set(q21_judge.EXCLUDED_FOR_FIVE) == set(expb_judge.B_ONLY_CODES)
    assert len(q21_judge.FIVE_CODES) == 5


def test_ap_refuses_records_of_other_photos(tmp_path):
    idmap, truth, ids_by_fold = _synthetic_fold(tmp_path)
    _raw(tmp_path / "wrong.jsonl", sorted(ids_by_fold[1]), 1)
    with pytest.raises(SystemExit):
        q21_judge.judge_ap({"W": tmp_path / "wrong.jsonl"}, 0, paths.SPLITS / "folds_v1_k3_seed42.json", idmap, truth)


# ----------------------------------------------------------------------------- tools/q21_judge.py texts

def _answer(hazards, note="현장 전경이다."):
    body = {"scene_state": "hazard" if hazards else "no_visible_hazard",
            "hazards": [{"code": c, "evidence": e, "prevention": p} for c, e, p in hazards], "scene_note": note}
    return "fall_height: N\nslip_trip: Y\n" + json.dumps(body, ensure_ascii=False)


def test_text_checks_count_hanja_loops_thinking_and_broken_json(tmp_path):
    loop = "난간을 설치한다 " * 4
    records = [
        {"image_id": "b1", "text": _answer([("slip_trip", "바닥에 자재가 흩어져 있다.", "자재를 정리한다.")]), "hit_cap": False},
        {"image_id": "a2", "text": _answer([("fall_height", "개구부에 安全 난간이 없다.", loop)]), "hit_cap": True},
        {"image_id": "c3", "text": "<think>먼저 본다</think>" + _answer([]), "hit_cap": False},
        {"image_id": "d4", "text": "fall_height: N\n{\"hazards\": [", "hit_cap": True},
        {"image_id": "e5", "text": None, "hit_cap": False},
    ]
    checks, sample = q21_judge.text_checks(records, n_sample=3)
    assert checks["n_records"] == 5 and checks["n_no_text"] == 1 and checks["n_json_failed"] == 1
    assert checks["n_hanja_sentences"] == 1 and checks["n_hanja_chars"] == 2 and checks["n_hanja_records"] == 1
    assert checks["n_loop_sentences"] == 1 and checks["n_loop_records"] == 1
    assert checks["n_think"] == 1 and checks["n_hit_cap"] == 2
    assert [image_id for image_id, _found in sample] == ["a2", "b1", "c3"]     # photos with hazards first, by id
    # A loop that ran to the token cap without closing the JSON is still counted (raw text after the header)
    capped = {"image_id": "f6", "text": "fall_height: N\n{\"scene_note\": \"" + "천장 천장에서 " * 20, "hit_cap": True}
    more, _sample = q21_judge.text_checks(records + [capped], n_sample=3)
    assert more["n_json_failed"] == 2 and more["n_loop_records"] == 2 and more["n_loop_sentences"] == 2
    assert more["n_sentences"] == checks["n_sentences"]
    text = q21_judge.render_texts(checks, sample, "raw.jsonl")
    assert "[한자]" in text and "[되풀이]" in text and "a2" in text
    out = tmp_path / "k.txt"
    raw = tmp_path / "raw.jsonl"
    raw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    assert q21_judge.main(["texts", "--raw", str(raw), "--n", "2", "--out", str(out), "--json", str(tmp_path / "c.json")]) == 0
    assert out.read_text(encoding="utf-8").count("## ") == 2


# ----------------------------------------------------------------------------- colab/session_q21a.sh

CFG = json.loads((REPO / "colab" / "v1" / "q21a.json").read_text(encoding="utf-8"))
SESSION = REPO / "colab" / "session_q21a.sh"


def test_session_config_matches_the_plan():
    q17 = json.loads((REPO / "colab" / "v1" / "q16q17.json").read_text(encoding="utf-8"))["q17"]["header_thresholds"]
    assert CFG["bench"]["header_thresholds"] == q17
    assert [(r["batch_size"], r["pool_below"]) for r in CFG["bench"]["runs"]] == [(4, 0), (8, 0), (8, 8)]
    assert CFG["validate"] == {"epochs": [1, 2, 3], "out_tag": "hdr47", "max_new_tokens": 47, "batch_size": 8}
    assert CFG["model"]["revision"] == "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
    assert CFG["model"]["index_total_size"] == 17_534_247_392 and CFG["model"]["license"] == "apache-2.0"
    assert len(CFG["model"]["safetensors_sha256"]) == 4
    assert "--load-in-4bit" in CFG["train"]["args"].split() and CFG["train"]["fold"] == 0
    assert all(len(b["sha256"]) == 64 for b in CFG["bitsandbytes"])


def test_session_script_parses_and_its_env_cleanup_spares_the_paths():
    assert subprocess.run(["bash", "-n", str(SESSION)]).returncode == 0
    from kw.rt.config import RuntimeConfig
    cleared = {"KW_" + f.name.upper() for f in dataclasses.fields(RuntimeConfig)}
    assert not cleared & {"KW_RAW_DIR", "KW_DATA_DIR", "KW_RUNS", "KW_PERSIST", "KW_FMT", "KW_REPO", "KW_FOLDS", "KW_SCRATCH"}


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _infer_folder(folder, ids, batch_size, pool, measure_extra=None, complete=True, text=None):
    lines = []
    for n, image_id in enumerate(ids):
        lines.append(json.dumps({"image_id": image_id, "text": text or _answer([("slip_trip", "바닥이 젖어 있다.", "물기를 닦는다.")]),
                                 "header_probs": {c: (n % 7) / 7 for c in MAJOR_CODES}, "n_new_tokens": 47,
                                 "hit_cap": False, "batch": f"{n // batch_size:03d}"}, ensure_ascii=False))
    _write(folder / "raw.jsonl", "\n".join(lines) + "\n")
    if complete:
        _write(folder / "summary.json", {"scores": {"timing": {"generate_seconds": 100.0, "load_seconds": 20.0, "n_batches": 3,
                                                               "n_with_header_probs": len(ids)}, "format_ok": True},
                                         "config": {"batch_size": batch_size, "pool_below": pool}})
    _write(folder / "measure.json", {"rc": 0, "wall_seconds": 130.0, "oom_aborted": False, "oom_events": [],
                                     "torch_peak_gib": {"generate": {"allocated": 19.1, "reserved": 20.0}},
                                     "nvidia_smi_peak_mib": 20800, **(measure_extra or {})})


def test_session_with_every_gpu_step_done_writes_summary_texts_ap_and_done(tmp_path):
    """Re-running a finished session skips bitsandbytes, the download, training and every inference, then
    rebuilds the text checks, the reference AP, summary.json and DONE (the idempotent path, no GPU)."""
    idmap, truth, ids_by_fold = _synthetic_fold(tmp_path)
    data = tmp_path / "data"
    (data / "val" / "all").mkdir(parents=True)
    shutil.copy(idmap, data / "val" / "idmap.csv")
    shutil.copy(truth, data / "val" / "all" / "truth.jsonl")
    persist, runs = tmp_path / "persist", tmp_path / "runs"
    name = "expB_v1h_v1c_f0_q21a8b"
    _write(persist / "ckpt" / name / "training_summary.json",
           {"optimizer_steps": 132, "training_seconds": 6000.0, "trainable_parameters": 43_646_976, "n_resumes": 0,
            "peak_memory_gib_last_session": {"allocated": 11.0, "reserved": 12.0}, "history": [{"epoch": 1, "train_loss": 0.9}],
            "core": {"quantization": train_lora.QLORA_4BIT}, "timing_last_session": {"sec_per_step_mean": 45.0}})
    fold0 = sorted(ids_by_fold[0])
    for epoch in (1, 2, 3):
        _infer_folder(persist / "runs" / name / f"val_e{epoch}_hdr47", fold0, 8, 0)
    bench = [hashlib.md5(str(i).encode()).hexdigest() for i in range(200)]
    _infer_folder(persist / "runs" / name / "bench200_e3_q21_b4p0", bench, 4, 0,
                  text=_answer([("fall_height", "개구부에 安全 난간이 없다.", "난간을 설치한다.")]))
    _infer_folder(persist / "runs" / name / "bench200_e3_q21_b8p0", bench[:40], 8, 0, complete=False,
                  measure_extra={"rc": 86, "oom_aborted": True, "oom_events": [{"batch_size": 8}]})
    _infer_folder(persist / "runs" / name / "bench200_e3_q21_b8p8", bench, 8, 8)
    env = {k: v for k, v in os.environ.items() if not k.startswith("KW_")}
    env.update(KW_REPO=str(REPO), KW_RUNS=str(runs), KW_PERSIST=str(persist), KW_DATA_DIR=str(data), KW_RAW_DIR=str(tmp_path),
               KW_SCRATCH=str(tmp_path / "scratch"), KW_DETACH="0", PY=sys.executable,
               KW_HEADER_THRESHOLDS='{"fall_height": 0.9}', PYTHONPATH=str(REPO))
    done = subprocess.run(["bash", str(SESSION)], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    keep = persist / "sessions" / "q21a"
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert (keep / "DONE").read_text().startswith("OK ")
    summary = json.loads((keep / "summary.json").read_text(encoding="utf-8"))
    assert summary["ok"] and summary["train"]["trainable_parameters_match"] and summary["train"]["optimizer_steps"] == 132
    assert summary["validate"]["e3"]["complete"] and summary["validate"]["e3"]["batch_size"] == 8
    assert summary["bench"]["q21_b8p0"]["oom_aborted"] is True and not summary["bench"]["q21_b8p0"]["complete"]
    assert summary["bench"]["q21_b4p0"]["nvidia_smi_peak_mib"] == 20800
    assert summary["texts"]["checks"]["n_hanja_records"] == 200 and summary["texts"]["source"].endswith("q21_b4p0/raw.jsonl")
    assert set(summary["ap_fold0"]["runs"]) == {"8B_e1", "8B_e2", "8B_e3"}
    assert (keep / "korean25.txt").read_text(encoding="utf-8").count("## ") == 25
    steps = [json.loads(l)["step"] for l in (keep / "steps.jsonl").read_text().splitlines()]
    assert steps == ["session_start", "texts", "ap"]
