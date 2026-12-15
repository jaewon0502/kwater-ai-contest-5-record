"""Branch next-train (03_계획/다음학습_설계/설계.md): --decision-mix, --log-decision-loss, the session configs and gates.

    KW_DATA_DIR=<data with train_fmt/v1h_v1c, tiny_qwen3vl> .venv/bin/python -m pytest tests/test_next_train.py -q -m "slow or not slow"

What is checked on the CPU with the tiny random Qwen3-VL (kw.tiny_model) and the first rows of the v1h training file:
* with neither new flag, training is bit-identical to the big-exl3 code (git archive of that branch, run in its own
  folder): same config hash, same steps.jsonl (seconds aside), same adapter bytes after 3 optimizer steps;
* --log-decision-loss trains the same adapter (bit-exact) and only adds decision_ce to the log;
* --decision-mix is its own configuration, its loss is mix·decision_ce + (1−mix)·rest_ce, and with
  mix = 8 / (supervised tokens) one photo's mixed loss equals the default mean loss;
* the decision positions hold the " Y"/" N" ids of the header, and a wrong answer list is refused;
* the header layout and the answer-after-empty-think-block boundary hold for the Qwen3.8-27B tokenizer (file only);
* the generated colab/v1/next27_*.json configs and session_n27_*.sh wrappers are current (tools/next27_configs.py
  --check), parse, use one run name per recipe and fold, and the gate guard skips a run whose probe failed;
* tools/next27_compare.py reproduces the shipped nested 52.19 and computes the probe gates from real records.
The Qwen3.5 training path itself needs transformers >= 5.2 (not on this Mac); its own guards stop a run whose
decision tokens do not line up (decision_positions raises at the first photo).
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kw import paths, tiny_model, train_lora
from kw.rt import header, vlm

TRAIN = paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl"
BASE_TOKENIZER = paths.BASELINE_DIR / "base_model" / "tokenizer.json"
TOK27 = Path(os.environ.get("KW_TOK27") or paths.REPO.parent / "06_코드_big" / "models" / "Qwen3.8-27B-meta" / "tokenizer.json")
OLD_BRANCH = os.environ.get("KW_OLD_BRANCH", "big-exl3")
pytestmark = [
    pytest.mark.skipif(not TRAIN.is_file(), reason="v1h 학습 파일(data/train_fmt/v1h_v1c/train.jsonl)이 없습니다"),
    pytest.mark.skipif(not BASE_TOKENIZER.is_file(), reason="기반 모델의 토크나이저 파일이 없습니다"),
]
SMALL = ["--grad-accum", "2", "--max-pixels", str(64 * 32 * 32), "--min-pixels", str(16 * 32 * 32)]
PROMPT = "현장사진의 위험요인을 코드 8줄과 JSON 하나로 답한다."
THREE = ("--ckpt-every", "3", "--max-steps", "3")


# ----------------------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def work(tmp_path_factory):
    root = tmp_path_factory.mktemp("next_train")
    lines = TRAIN.read_text(encoding="utf-8").splitlines()[:8]
    (root / "train8.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    (root / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    return {"root": root, "model": tiny_model.ensure(), "rows": [json.loads(line) for line in lines]}


@pytest.fixture(scope="module")
def old_repo(tmp_path_factory):
    """The training code of OLD_BRANCH (git archive), in its own folder."""
    target = tmp_path_factory.mktemp("old_repo")
    archive = subprocess.run(["git", "-C", str(paths.REPO), "archive", OLD_BRANCH], capture_output=True)
    if archive.returncode != 0:
        pytest.skip(f"git archive {OLD_BRANCH} 실패: {archive.stderr.decode(errors='replace')[:200]}")
    subprocess.run(["tar", "-x", "-C", str(target)], input=archive.stdout, check=True)
    return target


def command(work, out, extra=()):
    return [sys.executable, "-m", "kw.train_lora", "--model", str(work["model"]),
            "--train-file", str(work["root"] / "train8.jsonl"), "--prompt-file", str(work["root"] / "prompt.txt"),
            "--images", "png", "--out", str(out), "--log-file", str(work["root"] / "log.jsonl"), *SMALL, *extra]


def run(cmd, cwd=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", KW_DATA_DIR=str(paths.DATA), KW_RAW_DIR=str(paths.RAW))
    env.pop(train_lora.DIE_ENV, None)
    done = subprocess.run(cmd, cwd=cwd or paths.REPO, env=env, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done


def adapter_tensors(folder):
    from safetensors.torch import load_file
    return load_file(str(Path(folder) / "adapter_model.safetensors"))


def step_records(out):
    return [json.loads(line) for line in (Path(out) / "steps.jsonl").read_text(encoding="utf-8").splitlines()]


def bit_equal(a, b):
    import torch
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture(scope="module")
def default_new(work):
    out = work["root"] / "new_default"
    run(command(work, out, THREE))
    return out


# ----------------------------------------------------------------------------- off = unchanged

def test_new_flags_are_off_by_default_and_leave_the_config_hash_alone(work, old_repo):
    spec = importlib.util.spec_from_file_location("old_train_lora", old_repo / "kw" / "train_lora.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    argv = ["--model", str(work["model"]), "--train-file", str(work["root"] / "train8.jsonl"), "--out", "x", *SMALL]
    new_args, old_args = train_lora.build_parser().parse_args(argv), old.build_parser().parse_args(argv)
    assert new_args.decision_mix == 0.0 and new_args.log_decision_loss is False
    prompt = PROMPT
    rows = work["rows"]
    for lora in (train_lora.LORA, train_lora.LORA_QWEN35):
        assert train_lora.run_identity(new_args, rows, prompt, "fp32", lora) == old.run_identity(old_args, rows, prompt, "fp32", lora)
    assert train_lora._hyperparameters(new_args) == old._hyperparameters(old_args)
    mixed = train_lora.build_parser().parse_args(argv + ["--decision-mix", "0.2"])
    assert train_lora.run_identity(mixed, rows, prompt, "fp32")[0] != train_lora.run_identity(new_args, rows, prompt, "fp32")[0]
    logged = train_lora.build_parser().parse_args(argv + ["--log-decision-loss"])
    assert train_lora.run_identity(logged, rows, prompt, "fp32") == train_lora.run_identity(new_args, rows, prompt, "fp32")


@pytest.mark.slow
def test_default_training_is_bit_identical_to_the_old_branch(work, old_repo, default_new):
    old_out = work["root"] / "old_default"
    run(command(work, old_out, THREE), cwd=old_repo)
    new_ck, old_ck = default_new / "ckpt" / "step-000003", old_out / "ckpt" / "step-000003"
    assert bit_equal(adapter_tensors(new_ck), adapter_tensors(old_ck))
    strip = lambda recs: [{k: v for k, v in r.items() if k != "seconds"} for r in recs]   # noqa: E731
    assert strip(step_records(default_new)) == strip(step_records(old_out))
    new_state = json.loads((new_ck / "state.json").read_text(encoding="utf-8"))
    old_state = json.loads((old_ck / "state.json").read_text(encoding="utf-8"))
    assert new_state["config_hash"] == old_state["config_hash"] and set(new_state) == set(old_state)
    assert (new_ck / vlm.TRAIN_META).read_text(encoding="utf-8") == (old_ck / vlm.TRAIN_META).read_text(encoding="utf-8")


@pytest.mark.slow
def test_log_decision_loss_trains_the_same_adapter_and_only_adds_the_log(work, default_new):
    out = work["root"] / "new_logged"
    done = run(command(work, out, THREE + ("--log-decision-loss",)))
    assert "판정 토큰" in done.stdout and "기록만" in done.stdout
    assert bit_equal(adapter_tensors(out / "ckpt" / "step-000003"), adapter_tensors(default_new / "ckpt" / "step-000003"))
    logged, plain = step_records(out), step_records(default_new)
    assert [r["loss"] for r in logged] == [r["loss"] for r in plain]
    assert all(isinstance(r["decision_ce"], float) and r["decision_ce"] > 0 for r in logged)
    assert all("decision_ce" not in r for r in plain)


# ----------------------------------------------------------------------------- decision mix

@pytest.mark.slow
def test_decision_mix_is_its_own_configuration_and_logs_both_halves(work, default_new):
    out = work["root"] / "mix20"
    run(command(work, out, ("--ckpt-every", "2", "--max-steps", "2", "--decision-mix", "0.2")))
    records = step_records(out)
    assert len(records) == 2
    for r in records:
        assert r["loss"] == pytest.approx(0.2 * r["decision_ce"] + 0.8 * r["rest_ce"], rel=1e-6, abs=1e-6)
    ck = out / "ckpt" / "step-000002"
    meta = json.loads((ck / vlm.TRAIN_META).read_text(encoding="utf-8"))
    assert meta["decision_mix"] == 0.2 and meta["decision_rule"] == train_lora.DECISION_RULE
    mixed_hash = json.loads((ck / "state.json").read_text(encoding="utf-8"))["config_hash"]
    plain_hash = json.loads((default_new / "ckpt" / "step-000003" / "state.json").read_text(encoding="utf-8"))["config_hash"]
    assert mixed_hash != plain_hash
    # a default-recipe checkpoint must not be resumed by a mixed run (and the reverse)
    clone = work["root"] / "mix_on_default"
    subprocess.run(["cp", "-R", str(default_new), str(clone)], check=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    refused = subprocess.run(command(work, clone, THREE + ("--decision-mix", "0.2")), cwd=paths.REPO, env=env,
                             capture_output=True, text=True, encoding="utf-8")
    assert refused.returncode == 2 and "다른 설정" in refused.stderr


def test_decision_mix_range_is_checked(work, tmp_path):
    for bad in ("-0.1", "1.5"):
        with pytest.raises(SystemExit):
            train_lora.main(command(work, tmp_path / bad, ("--decision-mix", bad))[3:])


@pytest.fixture(scope="module")
def encoded(work):
    """The tiny model, its processor, and the encoded first v1h row that has a hazard (CPU)."""
    import torch
    model, processor = vlm.load_model(work["model"], None, 16 * 32 * 32, 64 * 32 * 32, allow_cpu=True, device="cpu")
    model.eval()
    index = next(i for i, r in enumerate(work["rows"]) if r["codes"])
    row = work["rows"][index]
    locator = train_lora.ImageLocator("png")
    batch = train_lora.encode_training_sample(processor, PROMPT, row["user_text"], row["target"],
                                              vlm.load_image(locator.path(row)))
    answers = train_lora.decision_answers([row])[0]
    torch.manual_seed(0)
    return {"model": model, "processor": processor, "batch": batch, "answers": answers, "row": row}


def test_decision_positions_hold_the_header_answers(encoded):
    tok = encoded["processor"].tokenizer
    steps, yn = header.decision_steps(tok), header.yn_token_ids(tok)
    batch = encoded["batch"]
    positions = train_lora.decision_positions(batch["labels"], batch["input_ids"], steps, encoded["answers"], yn)
    assert len(positions) == 8 and positions == sorted(positions)
    ids = [int(batch["input_ids"][0, p]) for p in positions]
    assert ids == [yn[0] if a else yn[1] for a in encoded["answers"]]
    assert sum(encoded["answers"]) == len(set(encoded["row"]["codes"]) & set(header.header_codes()))
    wrong = list(encoded["answers"])
    wrong[0] = not wrong[0]
    with pytest.raises(RuntimeError):
        train_lora.decision_positions(batch["labels"], batch["input_ids"], steps, wrong, yn)


def test_mixed_loss_with_the_token_share_equals_the_default_mean(encoded):
    import torch
    tok = encoded["processor"].tokenizer
    batch = {k: v.clone() for k, v in encoded["batch"].items()}
    positions = train_lora.decision_positions(batch["labels"], batch["input_ids"], header.decision_steps(tok),
                                              encoded["answers"], header.yn_token_ids(tok))
    n_sup = int((batch["labels"][:, 1:] != -100).sum())
    with torch.no_grad():
        default = float(encoded["model"](**{k: v.clone() for k, v in batch.items()}, use_cache=False).loss)
        for logits_only in (False, True):
            mixed, stats = train_lora.mixed_loss(encoded["model"], {k: v.clone() for k, v in batch.items()}, positions,
                                                 8 / n_sup, answer_logits_only=logits_only)
            assert float(mixed) == pytest.approx(default, rel=1e-5)
            assert stats["decision_ce"] > 0 and stats["rest_ce"] > 0
        output = encoded["model"](**{k: v.clone() for k, v in batch.items()}, use_cache=False)
        logged = train_lora.decision_ce(output.logits[0], positions, batch["input_ids"])
        assert logged == pytest.approx(stats["decision_ce"], rel=1e-5)


def test_targets_without_the_header_are_refused():
    with pytest.raises(ValueError):
        train_lora.decision_answers([{"sample_id": "x", "target": '{"scene_state":"no_visible_hazard","hazards":[]}'}])


# ----------------------------------------------------------------------------- Qwen3.8-27B tokenizer (file only)

@pytest.mark.skipif(not TOK27.is_file(), reason="Qwen3.8-27B 토크나이저 파일이 없습니다 (06_코드_big/models/Qwen3.8-27B-meta)")
def test_header_layout_and_think_boundary_on_the_27b_tokenizer():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK27))
    steps = header.decision_steps(tok)
    assert len(steps) == 8 and header.header_token_count(tok) == 47
    prefix = ("<|im_start|>system\n" + PROMPT + "<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
              + vlm.USER_TEXT + "<|im_end|>\n<|im_start|>assistant\n" + vlm.THINK_OFF_SUFFIX)
    y_id, n_id = header.yn_token_ids(tok)
    for codes in ((), ("slip_trip",), ("fall_height", "other", "struck_by_lifting"), tuple(header.header_codes())):
        body = json.dumps({"scene_state": "hazard" if codes else "no_visible_hazard",
                           "hazards": [{"code": c} for c in codes]}, ensure_ascii=False, separators=(",", ":"))
        answer = header.build_header(codes) + body
        alone = tok.encode(answer, add_special_tokens=False).ids
        p_ids = tok.encode(prefix, add_special_tokens=False).ids
        full = tok.encode(prefix + answer, add_special_tokens=False).ids
        assert full[:len(p_ids)] == p_ids and full[len(p_ids):] == alone
        assert [alone[s] for s in steps] == [y_id if c in codes else n_id for c in header.header_codes()]


# ----------------------------------------------------------------------------- configs, gates, wrappers

CONFIGS = sorted((paths.REPO / "colab" / "v1").glob("next27_*.json"))
BIG = paths.REPO.parent / "06_코드_big" / "dist"


def test_generated_files_are_current():
    done = subprocess.run([sys.executable, "tools/next27_configs.py", "--check"], cwd=paths.REPO, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert len(CONFIGS) == 14


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_next27_configs_parse_and_their_train_args_are_accepted(path):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    big27 = json.loads((paths.REPO / "colab" / "v1" / "big27.json").read_text(encoding="utf-8"))
    assert cfg["model"] == big27["model"] and cfg["tag"] == path.stem.replace("next27_", "n27_")
    assert cfg["expect"] == big27["expect"]            # no candidate changes the LoRA targets
    args = train_lora.build_parser().parse_args(["--out", "x", *cfg["train"]["train_args"].split()])
    assert args.log_decision_loss                      # every next-train run logs the decision tokens
    assert cfg["jit_probe"]["images"] == "" and cfg["bench"]["runs"] == []
    assert (paths.REPO / "colab" / f"session_{cfg['tag']}.sh").is_file()
    fold = cfg["train"]["fold"]
    assert fold in (0, 1, 2, "none")
    if fold == "none":
        assert cfg["validate"]["epochs"] == [] and not cfg.get("extra_vals")
    for x in cfg.get("extra_vals", []):
        assert x["tag"] and x["adapter"].startswith("next27_in/")
    assert set(cfg.get("requires", [])) <= {"r1024", "dmix", "any"}


def test_every_recipe_and_fold_has_its_own_run_name():
    names = {}
    for path in CONFIGS:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        if cfg["train"].get("skip"):
            continue
        fold = cfg["train"]["fold"]
        name = f"expB_v1h_v1c_{'all' if fold == 'none' else f'f{fold}'}_{cfg['train']['kw_tag']}"
        assert name not in names, (path.name, names.get(name))
        names[name] = path.name
        same_tag = [json.loads(p.read_text(encoding="utf-8")) for p in CONFIGS]
        same_tag = {c["train"]["train_args"] for c in same_tag if c["train"]["kw_tag"] == cfg["train"]["kw_tag"]}
        assert len(same_tag) == 1                       # one kw_tag = one recipe, whatever the fold


def test_session_scripts_are_valid_bash():
    for name in ["session_next27.sh", "session_q35.sh"] + [p.name for p in (paths.REPO / "colab").glob("session_n27_*.sh")]:
        done = subprocess.run(["bash", "-n", str(paths.REPO / "colab" / name)], capture_output=True, text=True)
        assert done.returncode == 0, name + done.stderr


def _guard(tmp_path, cand, gates):
    persist = tmp_path / "persist"
    if gates is not None:
        (persist / "sessions" / "n27_p").mkdir(parents=True, exist_ok=True)
        (persist / "sessions" / "n27_p" / "gates.json").write_text(json.dumps(gates), encoding="utf-8")
    env = dict(os.environ, KW_PERSIST=str(persist), KW_N27_DRYRUN="1")
    done = subprocess.run(["bash", str(paths.REPO / "colab" / f"session_n27_{cand}.sh")], capture_output=True, text=True,
                          env=env, encoding="utf-8")
    done_file = persist / "sessions" / f"n27_{cand}" / "DONE"
    return done, (done_file.read_text(encoding="utf-8") if done_file.is_file() else None)


def test_the_gate_guard_skips_runs_whose_probe_did_not_pass(tmp_path):
    gates = {"r1024": {"pass": False}, "dmix": {"pass": True}, "any": {"pass": True}}
    done, flag = _guard(tmp_path, "a", gates)
    assert done.returncode == 0 and flag.startswith("SKIPPED gate r1024"), done.stdout + done.stderr
    done, flag = _guard(tmp_path, "b", gates)
    assert done.returncode == 0 and flag is None and "DRYRUN" in done.stdout, done.stdout + done.stderr
    done, flag = _guard(tmp_path, "c0", gates)
    assert done.returncode == 0 and flag is None and "DRYRUN" in done.stdout
    done, flag = _guard(tmp_path / "none", "a", None)
    assert done.returncode == 3 and flag.startswith("FAILED no gates")
    done, flag = _guard(tmp_path / "free", "a_f1", None)                 # stage 2: no requires, no gate file needed
    assert done.returncode == 0 and "DRYRUN" in done.stdout


@pytest.mark.skipif(not (BIG / "big27" / "out" / "val_e3_hdr" / "raw.jsonl").is_file(), reason="27B 검증 기록이 없습니다")
def test_probe_gates_from_real_records(tmp_path):
    """Stand-ins for the probe outputs (real records, other roles): p384 = bf16 e3, p1024 = bf16 e2, pin1/pin2 = the
    EXL3 out-of-fold records of folds 1 and 2 (here out of sample). Checks the gate file's shape and arithmetic."""
    runs = tmp_path / "runs"
    for tag, src in (("p384", BIG / "big27/out/val_e3_hdr/raw.jsonl"), ("p1024", BIG / "big27/out/val_e2_hdr/raw.jsonl"),
                     ("pin1", BIG / "oof27/oof_raw/f1/hdr/raw.jsonl"), ("pin2", BIG / "oof27/oof_raw/f2/hdr/raw.jsonl")):
        (runs / f"val_{tag}_hdr47").mkdir(parents=True)
        (runs / f"val_{tag}_hdr47" / "raw.jsonl").write_bytes(src.read_bytes())
    out = tmp_path / "gates.json"
    done = subprocess.run([sys.executable, "tools/next27_compare.py", "probe", "--runs", str(runs), "--json", str(out),
                           "--hf-ref", str(BIG / "big27/out/val_e3_hdr/raw.jsonl")], cwd=paths.REPO, capture_output=True,
                          text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    gates = json.loads(out.read_text(encoding="utf-8"))
    assert gates["r1024"]["diff"]["macro_ap70"] == pytest.approx(55.654 - 55.359, abs=0.01)
    assert gates["r1024"]["pass"] is False                       # +0.30 < +0.5
    assert gates["dmix"]["n_in"] == 697 and 0.14 < gates["dmix"]["in_sample_ce"] < 0.17    # out-of-fold stand-in
    assert gates["dmix"]["pass"] is True and gates["any"]["pass"] is True
    assert gates["dmix"]["out_of_fold_ce"] == pytest.approx(0.158, abs=0.002)              # signals.json M3 e3
    assert gates["env_eval_shift"]["diff"] == 0.0


@pytest.mark.skipif(not (BIG / "oof27" / "oof_raw" / "f0" / "hdr" / "raw.jsonl").is_file(), reason="27B OOF 기록이 없습니다")
def test_nested_gate_reproduces_the_shipped_score():
    raws = [f"{k}={BIG}/oof27/oof_raw/f{k}/hdr/raw.jsonl" for k in (0, 1, 2)]
    from tools import next27_compare
    report = next27_compare.cmd_nested(argparse.Namespace(cand=raws, base=raws))
    assert report["cand"]["all"] == pytest.approx(52.1924, abs=1e-3) and report["diff"]["all"] == 0.0
    assert report["gate"]["pass"] is False


# ----------------------------------------------------------------------------- assembly (C2 traps)

def test_assembly_takes_the_adapter_pixels_and_sizes_the_cache(tmp_path):
    from big import assemble27, exl3gen
    b0, r1024, none = tmp_path / "b0", tmp_path / "r1024", tmp_path / "nometa"
    for folder, pixels in ((b0, 384), (r1024, 1024)):
        folder.mkdir()
        (folder / "kw_train_meta.json").write_text(json.dumps({"max_pixels": pixels * 32 * 32, "min_pixels": 128 * 32 * 32}),
                                                   encoding="utf-8")
    none.mkdir()
    assert assemble27.pixel_settings(b0) == ({}, {})                 # B0: kw_config.json / exl3_config.json unchanged
    assert assemble27.pixel_settings(none) == ({}, {}) and assemble27.pixel_settings(None) == ({}, {})
    config, settings = assemble27.pixel_settings(r1024)
    assert config == {"max_pixels": 1048576}
    assert settings == {"prompt_tokens_estimate": assemble27.PROMPT_TEXT_TOKENS + 1024}
    assert settings["prompt_tokens_estimate"] > exl3gen.DEFAULTS["prompt_tokens_estimate"]
    assert set(settings) <= set(exl3gen.DEFAULTS)


def test_probe_gates_survive_folds_where_codes_have_no_positive(tmp_path):
    """A small world (12 photos, 3 folds, several codes without a positive in fold 0): the gates are written, the
    undefined five-code average is NaN and fails its gate instead of crashing the session step."""
    import csv
    import hashlib
    import random
    rng = random.Random(0)
    codes = list(header.header_codes())
    sets = [[], ["slip_trip"], ["fall_height", "other"], ["electrical_energy"], [], ["fire_explosion"]]
    (tmp_path / "data" / "val" / "all").mkdir(parents=True)
    rows, truth, fold_of = [], [], {}
    for k in range(12):
        sid = f"SYN{k:03d}"
        iid = hashlib.md5(sid.encode()).hexdigest()
        rows.append({"image_id": iid, "sample_id": sid, "fold": k % 3, "group_id": sid, "source_image": "x", "width": 640, "height": 480})
        truth.append({"image_id": iid, "hazards": {c: {} for c in sets[k % len(sets)]}})
        fold_of[sid] = k % 3
    with open(tmp_path / "data" / "val" / "idmap.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / "data" / "val" / "all" / "truth.jsonl").write_text("".join(json.dumps(t) + "\n" for t in truth), encoding="utf-8")
    (tmp_path / "folds.json").write_text(json.dumps({"n_folds": 3, "fold_of": fold_of}), encoding="utf-8")
    for tag, fold in (("p384", 0), ("p1024", 0), ("pin1", 1), ("pin2", 2)):
        d = tmp_path / "runs" / f"val_{tag}_hdr47"
        d.mkdir(parents=True)
        d.joinpath("raw.jsonl").write_text("".join(json.dumps({"image_id": r["image_id"], "header_probs": {c: rng.random() for c in codes}}) + "\n"
                                                   for r in rows if r["fold"] == fold), encoding="utf-8")
    env = dict(os.environ, KW_DATA_DIR=str(tmp_path / "data"), KW_FOLDS=str(tmp_path / "folds.json"), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, "tools/next27_compare.py", "probe", "--runs", str(tmp_path / "runs"),
                           "--json", str(tmp_path / "gates.json")], cwd=paths.REPO, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    gates = json.loads((tmp_path / "gates.json").read_text(encoding="utf-8"))
    assert gates["r1024"]["pass"] is False and gates["dmix"]["n_in"] == 8
