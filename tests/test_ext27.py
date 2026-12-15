"""External photos for the 27B run (03_계획/다음학습_설계/외부데이터_실행절차.md): kw.train_lora --ext-heads, kw.gpu_split,
tools/ext27_check.py, tools/ext27_gate.py, server/ext27_run.sh.

    KW_DATA_DIR=<data with train_fmt/v1h_v1c, tiny_qwen3vl> .venv/bin/python -m pytest tests/test_ext27.py -q -m "slow or not slow"

The external inputs are made the way the real ones will be: the labeling session's own fixture generator and
label_71407.py (02_검증/외부데이터_라벨링_20261130, run with python -I -B so nothing is written there) on synthetic
AI Hub labels and images, into a temporary folder. On the CPU with the tiny random Qwen3-VL (kw.tiny_model):
* with --ext-heads absent nothing changes (identity, hyperparameters; tests/test_next_train.py keeps the bit-identity
  of default training with the big-exl3 code);
* the loader reads both outputs, refuses every disagreement it is meant to catch, and the per-epoch slices cover every
  external photo exactly once;
* an external photo's answer is the header alone, its loss is w × CE at the Y/N tokens of its head_mask codes only
  (equal to the same CE read from the full logits), and w = mean over provided rows of 1 / supervised tokens, with
  the supervised counts equal to the training forward pass's;
* a run with external photos keeps the provided rows' first-step loss and step count, logs ext_ce and n_ext, records
  the external entry in kw_train_meta.json, resumes exactly after a hard stop, and its preflight carries the photos;
* kw.gpu_split changes only the single-GPU placement; the gates follow their pre-registered rules; the server
  script parses, runs every step in order dry, stops on a fold-0 stop verdict and refuses the full run without adopt.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kw import gpu_split, paths, tiny_model, train_lora
from kw.rt import header, vlm

TRAIN = paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl"
BASE_TOKENIZER = paths.BASELINE_DIR / "base_model" / "tokenizer.json"
LABELING = Path(os.environ.get("KW_LABELING_DIR") or paths.REPO.parent / "02_검증" / "외부데이터_라벨링_20261130")
LABEL_PY = Path(os.environ.get("KW_LABELING_PYTHON") or paths.REPO.parent / "06_코드" / ".venv" / "bin" / "python")
BIG = paths.REPO.parent / "06_코드_big" / "dist"
pytestmark = [
    pytest.mark.skipif(not TRAIN.is_file(), reason="v1h 학습 파일(data/train_fmt/v1h_v1c/train.jsonl)이 없습니다"),
    pytest.mark.skipif(not BASE_TOKENIZER.is_file(), reason="기반 모델의 토크나이저 파일이 없습니다"),
    pytest.mark.skipif(not (LABELING / "label_71407.py").is_file(), reason="라벨링 스크립트 폴더가 없습니다"),
]
SMALL = ["--grad-accum", "2", "--max-pixels", str(64 * 32 * 32), "--min-pixels", str(16 * 32 * 32)]
PROMPT = "현장사진의 위험요인을 코드 8줄과 JSON 하나로 답한다."


# ----------------------------------------------------------------------------- fixtures

def _jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture(scope="module")
def labeled(tmp_path_factory):
    """label_71407.py outputs (head_labels.jsonl, train_ext.jsonl, crops/) on the labeling session's fixture."""
    root = tmp_path_factory.mktemp("ext_labeled")
    py = str(LABEL_PY) if LABEL_PY.is_file() else sys.executable
    for args in ([str(LABELING / "tests" / "make_fixture_71407.py"), str(root / "fx"), "--images"],
                 [str(LABELING / "label_71407.py"), "--labels", str(root / "fx" / "labels"), "--images",
                  str(root / "fx" / "images"), "--out", str(root / "out"), "--write-crops"]):
        done = subprocess.run([py, "-I", "-B", *args], cwd=root, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return root / "out"


@pytest.fixture(scope="module")
def small_ext(labeled, tmp_path_factory):
    """Six external photos (positives of three codes, a paired negative, a full negative) with matching train_ext."""
    root = tmp_path_factory.mktemp("ext_small")
    heads, train = _jsonl(labeled / "head_labels.jsonl"), {r["sample_id"]: r for r in _jsonl(labeled / "train_ext.jsonl")}
    pick = []
    for want in (("pos", "struck_by_lifting"), ("pos", "fall_height"), ("pos", "other"), ("pos", "fire_explosion"),
                 ("neg", "struck_by_lifting"), ("neg", "fall_height")):
        pick.append(next(h for h in heads if (h["role"], h["head_mask"][0]) == want and h not in pick))
    _write_jsonl(root / "head_labels.jsonl", pick)
    _write_jsonl(root / "train_ext.jsonl", [train[h["sample_id"]] for h in pick if h["in_train_ext"]])
    return {"heads": root / "head_labels.jsonl", "train": root / "train_ext.jsonl", "images": labeled / "crops", "rows": pick}


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    root = tmp_path_factory.mktemp("ext_train")
    lines = TRAIN.read_text(encoding="utf-8").splitlines()[:8]
    (root / "train8.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    (root / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    return {"root": root, "model": tiny_model.ensure(), "rows": [json.loads(line) for line in lines]}


def ext_args(small_ext):
    return ["--ext-heads", str(small_ext["heads"]), "--ext-train", str(small_ext["train"]),
            "--ext-images", str(small_ext["images"])]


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


def load(small_ext, provided=()):
    return train_lora.load_external(small_ext["heads"], small_ext["train"], small_ext["images"], "crop",
                                    header.header_codes(), set(provided))


# ----------------------------------------------------------------------------- off = unchanged

def test_without_ext_heads_identity_and_hyperparameters_are_unchanged(work, small_ext):
    argv = ["--model", str(work["model"]), "--train-file", str(work["root"] / "train8.jsonl"), "--out", "x", *SMALL]
    args = train_lora.build_parser().parse_args(argv)
    assert args.ext_heads is None and args.ext_image_mode == "crop"
    rows = work["rows"]
    for lora in (train_lora.LORA, train_lora.LORA_QWEN35):
        assert train_lora.run_identity(args, rows, PROMPT, "fp32", lora) == \
            train_lora.run_identity(args, rows, PROMPT, "fp32", lora, None)
    assert not any(k.startswith("ext_") for k in train_lora._hyperparameters(args))
    on = train_lora.build_parser().parse_args(argv + ext_args(small_ext))
    assert {"ext_heads", "ext_train", "ext_images", "ext_image_mode"} <= set(train_lora._hyperparameters(on))
    external = train_lora.external_identity(load(small_ext), 0.01, "crop")
    with_ext = train_lora.run_identity(on, rows, PROMPT, "fp32", None, external)
    assert with_ext[0] != train_lora.run_identity(args, rows, PROMPT, "fp32")[0]
    assert with_ext[1] == train_lora.run_identity(args, rows, PROMPT, "fp32")[1]      # rows hash: provided rows only
    assert with_ext[2]["external"]["n_rows"] == 6 and with_ext[2]["external"]["rule"] == train_lora.EXT_RULE


# ----------------------------------------------------------------------------- loader

def test_the_loader_reads_the_labeling_outputs(labeled):
    rows = train_lora.load_external(labeled / "head_labels.jsonl", labeled / "train_ext.jsonl", labeled / "crops",
                                    "crop", header.header_codes(), set())
    heads = _jsonl(labeled / "head_labels.jsonl")
    assert len(rows) == len(heads) > 0 and sum(r["in_train_ext"] for r in rows) == len(_jsonl(labeled / "train_ext.jsonl"))
    for r, h in zip(rows, heads):
        assert r["mask"] == h["head_mask"] and len(r["mask"]) == 1
        assert r["yes"] == [c for c, v in h["labels"].items() if v == 1]
        assert r["answers"] == [c in r["yes"] for c in header.header_codes()]
        assert Path(r["image_path"]).is_file() and r["group"] == h["group"]
    assert {c for r in rows for c in r["mask"]} <= {"fall_height", "struck_by_lifting", "fire_explosion", "other"}


def _mutated(small_ext, tmp_path, heads=None, train=None):
    h = [dict(r) for r in small_ext["rows"]]
    t = _jsonl(small_ext["train"])
    if heads:
        heads(h)
    if train:
        train(t)
    _write_jsonl(tmp_path / "h.jsonl", h)
    _write_jsonl(tmp_path / "t.jsonl", t)
    return tmp_path / "h.jsonl", tmp_path / "t.jsonl"


def _set(index, key, value):
    def change(rows):
        rows[index][key] = value
    return change


def _hazard_code(rows):
    rows[0]["target"] = dict(rows[0]["target"], hazards={"slip_trip": next(iter(rows[0]["target"]["hazards"].values()))})


BAD = {
    "unknown code in head_mask": dict(heads=_set(0, "head_mask", ["confined_space"])),
    "labels keys differ from head_mask": dict(heads=_set(0, "labels", {"fall_height": 1})),
    "boolean label": dict(heads=_set(0, "labels", {"struck_by_lifting": True})),
    "duplicate sample_id": dict(heads=lambda rows: rows.append(dict(rows[0]))),
    "train_ext row not in head_labels": dict(train=lambda rows: rows.append(dict(rows[0], sample_id="AH71407_x"))),
    "in_train_ext without a train_ext row": dict(train=lambda rows: rows.pop(0)),
    "positive code differs": dict(train=_hazard_code),
}


@pytest.mark.parametrize("case", sorted(BAD))
def test_the_loader_refuses_disagreements(small_ext, tmp_path, case):
    heads, train = _mutated(small_ext, tmp_path, **BAD[case])
    with pytest.raises(ValueError):
        train_lora.load_external(heads, train, small_ext["images"], "crop", header.header_codes(), set())


def test_the_loader_refuses_shared_ids_and_paths_outside_the_folder(small_ext, tmp_path):
    with pytest.raises(ValueError, match="제공 학습 행"):
        load(small_ext, provided={small_ext["rows"][0]["sample_id"]})
    heads, train = _mutated(small_ext, tmp_path, heads=_set(0, "image", "../escape.jpg"))
    with pytest.raises(ValueError, match="상대 경로"):
        train_lora.load_external(heads, train, small_ext["images"], "full", header.header_codes(), set())
    rows = train_lora.load_external(small_ext["heads"], small_ext["train"], tmp_path, "full", header.header_codes(), set())
    assert rows[0]["image_path"] == tmp_path / small_ext["rows"][0]["image"]


def test_missing_external_photos_stop_the_run_before_the_model(work, small_ext, tmp_path):
    argv = command(work, tmp_path / "run")[3:] + ["--ext-heads", str(small_ext["heads"]), "--ext-train",
                                                  str(small_ext["train"]), "--ext-images", str(tmp_path)]
    with pytest.raises(SystemExit, match="외부 사진 6장이 없습니다"):
        train_lora.main(argv)
    with pytest.raises(SystemExit, match="함께"):
        train_lora.main(command(work, tmp_path / "run")[3:] + ["--ext-heads", str(small_ext["heads"])])
    # --ext-heads with --decision-mix is allowed since base v2 (w_mix): tests/test_v2_combo.py


@pytest.mark.parametrize("n_ext,n_steps", [(6, 4), (3000, 44), (2, 5), (44, 44)])
def test_slices_cover_every_external_photo_once_per_epoch(n_ext, n_steps):
    for epoch in (1, 2, 3):
        slices = train_lora.external_slices(n_ext, n_steps, 42, epoch)
        assert len(slices) == n_steps and sorted(i for s in slices for i in s) == list(range(n_ext))
        assert max(map(len, slices)) - min(map(len, slices)) <= 1
        assert slices == train_lora.external_slices(n_ext, n_steps, 42, epoch)
    if n_ext > 2:
        assert train_lora.external_slices(n_ext, n_steps, 42, 1) != train_lora.external_slices(n_ext, n_steps, 42, 2)


# ----------------------------------------------------------------------------- loss and weight (tiny model, CPU)

@pytest.fixture(scope="module")
def tiny(work):
    model, processor = vlm.load_model(work["model"], None, 16 * 32 * 32, 64 * 32 * 32, allow_cpu=True, device="cpu")
    return model.eval(), processor


def test_supervised_counts_match_the_training_forward_and_set_w(work, tiny):
    _model, processor = tiny
    rows = work["rows"][:4]
    counts = train_lora.supervised_counts(processor, PROMPT, rows)
    locator = train_lora.ImageLocator("png")
    for row, n in zip(rows, counts):
        batch = train_lora.encode_training_sample(processor, PROMPT, row["user_text"], row["target"],
                                                  vlm.load_image(locator.path(row)))
        assert int((batch["labels"][:, 1:] != -100).sum()) == n
    assert train_lora.external_weight(counts) == pytest.approx(sum(1 / n for n in counts) / len(counts))
    with pytest.raises(ValueError):
        train_lora.external_weight([])


def test_an_external_photo_supervises_its_head_mask_codes_only(work, tiny, small_ext):
    import torch
    model, processor = tiny
    tok = processor.tokenizer
    steps, yn = header.decision_steps(tok), header.yn_token_ids(tok)
    for row in load(small_ext):
        answer = train_lora.external_answer(row)
        assert answer == header.build_header(row["yes"]) and "{" not in answer         # header only: no sentence loss
        batch = train_lora.encode_training_sample(processor, PROMPT, work["rows"][0]["user_text"], answer,
                                                  vlm.load_image(row["image_path"]))
        every = train_lora.decision_positions(batch["labels"], batch["input_ids"], steps, row["answers"], yn)
        positions = [p for p, c in zip(every, header.header_codes()) if c in row["mask"]]
        assert len(positions) == len(row["mask"]) == 1
        with torch.no_grad():
            full = model(**{k: v.clone() for k, v in batch.items() if k != "labels"}, use_cache=False).logits[0]
            want = torch.nn.functional.cross_entropy(full[[p - 1 for p in positions]].float(),
                                                     batch["input_ids"][0, positions], reduction="sum")
            loss, ce = train_lora.external_loss(model, {k: v.clone() for k, v in batch.items()}, positions, 0.0073)
        assert float(loss) == pytest.approx(0.0073 * float(want), rel=1e-5) and ce == pytest.approx(float(want), rel=1e-5)


# ----------------------------------------------------------------------------- training runs (subprocess, CPU)

@pytest.fixture(scope="module")
def default_epoch(work):
    out = work["root"] / "default_e1"
    run(command(work, out, ["--epochs", "1"]))
    return out


@pytest.fixture(scope="module")
def ext_epoch(work, small_ext):
    out = work["root"] / "ext_e1"
    run(command(work, out, ["--epochs", "1", *ext_args(small_ext)]))
    return out


@pytest.mark.slow
def test_a_run_with_external_photos_keeps_the_provided_schedule_and_logs_them(work, default_epoch, ext_epoch):
    base, ext = steps_of(default_epoch), steps_of(ext_epoch)
    assert len(base) == len(ext) == 4                                   # 8 provided rows / grad-accum 2: same steps
    assert ext[0]["loss"] == base[0]["loss"] and ext[0]["lr"] == base[0]["lr"]   # before any update: same provided loss
    assert [s["lr"] for s in ext] == [s["lr"] for s in base]
    assert sum(s["n_ext"] for s in ext) == 6 and all(s["ext_ce"] is None or s["ext_ce"] > 0 for s in ext)
    assert "n_ext" not in base[0]
    assert not bit_equal(tensors(default_epoch / "epoch-1"), tensors(ext_epoch / "epoch-1"))
    meta = json.loads((ext_epoch / "epoch-1" / "kw_train_meta.json").read_text(encoding="utf-8"))
    assert meta["external"]["n_rows"] == 6 and meta["external"]["image_mode"] == "crop"
    assert 0 < meta["external"]["weight"] < 0.1 and meta["external"]["heads"] == "head_labels.jsonl"
    assert "external" not in json.loads((default_epoch / "epoch-1" / "kw_train_meta.json").read_text(encoding="utf-8"))
    summary = json.loads((ext_epoch / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["history"][0]["ext_ce"] > 0 and summary["core"]["external"]["n_rows"] == 6
    assert summary["config_hash"] != json.loads((default_epoch / "training_summary.json").read_text())["config_hash"]


@pytest.mark.slow
def test_a_run_with_external_photos_resumes_exactly(work, small_ext, ext_epoch, tmp_path):
    out = tmp_path / "ext_resumed"
    cmd = command(work, out, ["--epochs", "1", "--ckpt-every", "1", *ext_args(small_ext)])
    run(cmd, {train_lora.DIE_ENV: "2"}, expect=train_lora.DIE_EXIT_CODE)
    run(cmd)
    assert bit_equal(tensors(out / "epoch-1"), tensors(ext_epoch / "epoch-1"))
    kept = [{k: v for k, v in s.items() if k != "seconds"} for s in steps_of(out)]
    assert kept == [{k: v for k, v in s.items() if k != "seconds"} for s in steps_of(ext_epoch)]


@pytest.mark.slow
def test_preflight_carries_the_external_photos_of_a_step(work, small_ext, tmp_path):
    out = tmp_path / "pre"
    run(command(work, out, ["--preflight", "--preflight-steps", "1", *ext_args(small_ext)]))
    report = json.loads((out / "preflight.json").read_text(encoding="utf-8"))
    assert report["external_rows_per_step"] == 2                        # ceil(6 photos / 4 steps of epoch 1)


# ----------------------------------------------------------------------------- tools

def test_the_check_tool_writes_a_manifest(labeled, tmp_path):
    from tools import ext27_check
    report = ext27_check.check(labeled / "head_labels.jsonl", labeled / "train_ext.jsonl", labeled / "crops", "crop", TRAIN)
    assert report["n_rows"] == len(_jsonl(labeled / "head_labels.jsonl"))
    assert set(report["sha256"]) == {"head_labels", "train_ext", "photos"}
    assert report["estimate_a100_80gb_per_fold"]["training_hours"] > report["estimate_a100_80gb_per_fold"]["provided_hours"]
    assert ext27_check.main(["--heads", str(labeled / "head_labels.jsonl"), "--train", str(labeled / "train_ext.jsonl"),
                             "--images", str(tmp_path), "--provided", str(TRAIN)]) == 1


def test_gpu_split_rewrites_only_the_single_gpu_placement(monkeypatch):
    gib = 2 ** 30
    assert gpu_split.max_memory_map([47.5 * gib, 47.5 * gib], 6) == {0: "41GiB", 1: "41GiB"}
    with pytest.raises(ValueError):
        gpu_split.max_memory_map([5 * gib], 6)
    mm = {0: "41GiB", 1: "41GiB"}
    assert gpu_split.rewrite({"device_map": {"": 0}, "dtype": "bf16"}, mm) == {"device_map": "auto", "max_memory": mm, "dtype": "bf16"}
    for other in ({}, {"device_map": "auto"}, {"device_map": {"": 1}}):
        assert gpu_split.rewrite(other, mm) == other
    import transformers
    seen = []
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained",
                        classmethod(lambda cls, *a, **kw: seen.append(kw) or "model"))
    gpu_split.install(mm)
    assert transformers.AutoModelForImageTextToText.from_pretrained("x", device_map={"": 0}) == "model"
    assert seen[-1]["device_map"] == "auto" and seen[-1]["max_memory"] == mm
    with pytest.raises(SystemExit):
        gpu_split.main(["kw.train_lora"])
    with pytest.raises(SystemExit, match="answer-logits-only"):
        gpu_split.main(["--", "kw.train_lora", "--answer-logits-only"])


def test_gate_rules_are_the_pre_registered_ones():
    from tools import ext27_gate as g
    assert (g.ENV_MAX, g.HARM_MAX, g.ADOPT_MIN, g.GRAY_MIN, g.GUARD_MAX) == (1.5, -1.0, 1.5, 0.5, 1.0)
    assert set(g.EXT_CODES) | set(g.NO_EXT_CODES) == set(header.header_codes()) and not set(g.EXT_CODES) & set(g.NO_EXT_CODES)
    assert g.verdict_of(1.6, 0.1, -0.5) == "adopt"
    assert g.verdict_of(1.6, -0.1, -0.5) == "gray" and g.verdict_of(0.6, 0.2, 0.0) == "gray"
    assert g.verdict_of(1.6, 0.1, -1.2) == "reject" and g.verdict_of(0.4, 0.1, 0.0) == "reject"
    assert g.n_missing({"cand": 0, "base": 0}) == 0 and g.n_missing({"c0_b0": {"cand": 1, "base": 0}}) == 1
    assert g.n_missing({"cand": ["a", "b"], "base": []}) == 2
    per = {c: 0.0 for c in header.header_codes()}
    per["slip_trip"], per["chemical"] = -0.08, 0.0
    assert g.contribution(per, g.NO_EXT_CODES) == pytest.approx(-0.7)


@pytest.mark.skipif(not (BIG / "big27" / "out" / "val_e3_hdr" / "raw.jsonl").is_file(), reason="27B 검증 기록이 없습니다")
def test_gates_run_on_real_records():
    from tools import ext27_gate as g
    raw = BIG / "big27" / "out" / "val_e3_hdr" / "raw.jsonl"
    r0 = g.cmd_fold0(argparse.Namespace(b0=raw, c0=raw, ext=raw))
    assert r0["verdict"] == "continue" and r0["ext_minus_b0"]["macro_ap70"] == 0 and r0["macro_ap70"]["b0"] == pytest.approx(55.36, abs=0.01)
    oof = BIG / "oof27" / "oof_raw"
    if (oof / "f0" / "hdr" / "raw.jsonl").is_file():
        side = [f"{k}={oof / f'f{k}' / 'hdr' / 'raw.jsonl'}" for k in range(3)]
        rf = g.cmd_final(argparse.Namespace(ext=side, b0=side))
        assert rf["verdict"] == "reject" and rf["nested_all"]["diff"] == 0
        assert rf["nested_all"]["b0"] == pytest.approx(52.19, abs=0.01)


# ----------------------------------------------------------------------------- server script

SCRIPT = paths.REPO / "server" / "ext27_run.sh"


def _server(tmp_path, plan, extra=None):
    root = tmp_path / "srv"
    root.mkdir(exist_ok=True)
    if not (root / "kw").exists():
        (root / "kw").symlink_to(paths.REPO)
    env = dict(os.environ, KW_SRV_ROOT=str(root), KW_SRV_DRYRUN="1", KW_SRV_PLAN=plan, KW_SRV_PYTHON=sys.executable)
    env.update(extra or {})
    done = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
    return root, done


def test_server_script_parses_and_runs_every_step_in_order_dry(tmp_path):
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    root, done = _server(tmp_path, "env model check preflight c0_f0 ext_f0 val_f0 gate0 ext_f1 val_f1 ext_f2 val_f2 gate adapters")
    assert done.returncode == 0, done.stderr[-2000:]
    cmds = (root / "out" / "commands.log").read_text(encoding="utf-8").splitlines()
    trains = [c for c in cmds if "kw.train_lora" in c]
    assert len(trains) == 5                                             # preflight, c0_f0, ext_f0..2
    assert "--ext-heads" not in next(c for c in trains if "/runs/c0_f0" in c)
    for k in range(3):
        line = next(c for c in trains if f"/runs/ext_f{k}" in c)
        assert f"--holdout {k}" in line and "--ext-heads" in line and "--ext-image-mode crop" in line
    vals = [c for c in cmds if "kw.infer_val" in c]
    assert len(vals) == 7 and all("--max-new-tokens header" in c and "epoch-3-bf16" in c for c in vals)
    assert (root / "out" / "DONE").read_text().startswith("OK")


def test_server_script_redoes_half_written_validations_and_accepts_auto_dry(tmp_path):
    root = tmp_path / "srv"
    (root / "out" / "val" / "b0_f0").mkdir(parents=True)
    (root / "out" / "val" / "b0_f0" / "raw.jsonl").write_text("{}\n")          # no summary.json: not finished
    (root / "out" / "val" / "ext_f0").mkdir(parents=True)
    (root / "out" / "val" / "ext_f0" / "summary.json").write_text("{}")         # finished
    _root, done = _server(tmp_path, "val_f0", {"KW_GPU_MODE": "auto"})
    assert done.returncode == 0, done.stderr[-2000:]
    cmds = (root / "out" / "commands.log").read_text(encoding="utf-8")
    assert "/out/val/b0_f0 " in cmds and "/out/val/ext_f0 " not in cmds and "/out/val/c0_f0 " in cmds


def test_server_script_stops_on_gates(tmp_path):
    root = tmp_path / "srv"
    (root / "out").mkdir(parents=True)
    (root / "out" / "gate_fold0.json").write_text(json.dumps({"verdict": "stop_harm"}))
    _root, done = _server(tmp_path, "gate0 ext_f1")
    assert done.returncode == 0 and (root / "out" / "DONE").read_text().startswith("STOPPED gate0 stop_harm")
    assert "ext_f1" not in (root / "out" / "commands.log").read_text(encoding="utf-8")
    (root / "out" / "gate_final.json").write_text(json.dumps({"verdict": "gray"}))
    _root, done = _server(tmp_path, "all")
    assert done.returncode == 5 and (root / "out" / "DONE").read_text().startswith("FAILED all")
    _root, done = _server(tmp_path, "all", {"KW_SRV_FORCE_ALL": "1"})
    assert done.returncode == 0 and "--holdout none" in (root / "out" / "commands.log").read_text(encoding="utf-8")
