"""Base v2 combinations of kw.train_lora: --decision-mix-from-epoch, --soft-targets with --decision-mix, --ext-heads with
--decision-mix (w_mix), --soft-targets with --ext-heads, and all of them together.

    KW_DATA_DIR=<absolute data dir with train_fmt/v1h_v1c, tiny_qwen3vl> .venv/bin/python -m pytest tests/test_v2_combo.py -q -m "slow or not slow"

On the CPU with the tiny random Qwen3-VL and the first 8 rows of the v1h training file (grad-accum 2: 4 steps per epoch):
* the new flag is off by default and stays out of the identity and hyperparameters (tests/test_next_train.py keeps the
  bit-identity of default training with the big-exl3 code); bad combinations stop before the model is loaded;
* mixed_loss with soft targets equal to the labels is the plain mixed loss; a 0.8 target replaces exactly that token's
  term in the decision mean, and a provided decision token weighs L / 8 there (= w_mix);
* --decision-mix-from-epoch 2: epoch 1 is the default run bit for bit (losses, adapter), epoch 2 is the mixed loss
  on the same model state (its plain_ce at the first step of epoch 2 is the default run's loss);
* soft + mix: targets equal to the labels give the plain mix losses, a 0.8 target changes them;
* ext + mix: w_mix = L / 8 recorded (meta, log line, steps), epoch 1 equals the ext-only run bit for bit, and a hard
  stop inside the mixed epoch resumes bit-identically;
* soft + ext trains (provided first-step loss = the soft-only run's) and the full v2 recipe trains; its epoch 1 is
  the soft + ext run bit for bit;
* --none-decision-weight W: off by default and out of the identity; a no-hazard row's mixed loss is L * W * dec +
  (1 - L) * rest by hand (soft-aware dec with targets), W = 1 is the plain arithmetic; in a run only the no-hazard rows
  of mixed epochs change (epoch 1 and a hazard-only step stay bit-identical), external photos keep w_mix, and a hard
  stop inside the mixed epoch resumes bit-identically.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kw import paths, soft_targets, tiny_model, train_lora
from kw.rt import header, vlm

TRAIN = paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl"
BASE_TOKENIZER = paths.BASELINE_DIR / "base_model" / "tokenizer.json"
LABELING = Path(os.environ.get("KW_LABELING_DIR") or paths.REPO.parent / "02_검증" / "외부데이터_라벨링_20261130")
LABEL_PY = Path(os.environ.get("KW_LABELING_PYTHON") or paths.REPO.parent / "06_코드" / ".venv" / "bin" / "python")
pytestmark = [
    pytest.mark.skipif(not TRAIN.is_file(), reason="v1h 학습 파일이 없습니다"),
    pytest.mark.skipif(not BASE_TOKENIZER.is_file(), reason="기반 모델의 토크나이저 파일이 없습니다"),
]
needs_labeling = pytest.mark.skipif(not (LABELING / "label_71407.py").is_file(), reason="라벨링 스크립트 폴더가 없습니다")
SMALL = ["--grad-accum", "2", "--max-pixels", str(64 * 32 * 32), "--min-pixels", str(16 * 32 * 32)]
PROMPT = "현장사진의 위험요인을 코드 8줄과 JSON 하나로 답한다."
MIX = 0.3
FROM2 = ["--decision-mix", str(MIX), "--decision-mix-from-epoch", "2"]
W = 2.0
NONE_W = ["--none-decision-weight", str(W)]


# ----------------------------------------------------------------------------- fixtures and helpers

def _jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    root = tmp_path_factory.mktemp("v2_combo")
    lines = TRAIN.read_text(encoding="utf-8").splitlines()[:8]
    (root / "train8.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    (root / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    rows = [json.loads(line) for line in lines]
    codes = header.header_codes()
    equal, soft = [], []
    for row, ans in zip(rows, train_lora.decision_answers(rows)):
        equal.append({"sample_id": row["sample_id"], "targets": {c: 1.0 if a else 0.0 for c, a in zip(codes, ans)}})
        soft.append({"sample_id": row["sample_id"], "targets": {[c for c, a in zip(codes, ans) if not a][0]: 0.8}})
    _write_jsonl(root / "equal.jsonl", equal)
    _write_jsonl(root / "soft.jsonl", soft)
    return {"root": root, "model": tiny_model.ensure(), "rows": rows}


@pytest.fixture(scope="module")
def small_ext(tmp_path_factory):
    """Six external photos made by the labeling session's fixture generator and label_71407.py (as tests/test_ext27.py)."""
    if not (LABELING / "label_71407.py").is_file():
        pytest.skip("라벨링 스크립트 폴더가 없습니다")
    root = tmp_path_factory.mktemp("v2_ext")
    py = str(LABEL_PY) if LABEL_PY.is_file() else sys.executable
    for args in ([str(LABELING / "tests" / "make_fixture_71407.py"), str(root / "fx"), "--images"],
                 [str(LABELING / "label_71407.py"), "--labels", str(root / "fx" / "labels"), "--images",
                  str(root / "fx" / "images"), "--out", str(root / "out"), "--write-crops"]):
        done = subprocess.run([py, "-I", "-B", *args], cwd=root, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    heads = _jsonl(root / "out" / "head_labels.jsonl")
    train = {r["sample_id"]: r for r in _jsonl(root / "out" / "train_ext.jsonl")}
    pick = []
    for want in (("pos", "struck_by_lifting"), ("pos", "fall_height"), ("pos", "other"), ("pos", "fire_explosion"),
                 ("neg", "struck_by_lifting"), ("neg", "fall_height")):
        pick.append(next(h for h in heads if (h["role"], h["head_mask"][0]) == want and h not in pick))
    _write_jsonl(root / "head_labels.jsonl", pick)
    _write_jsonl(root / "train_ext.jsonl", [train[h["sample_id"]] for h in pick if h["in_train_ext"]])
    return ["--ext-heads", str(root / "head_labels.jsonl"), "--ext-train", str(root / "train_ext.jsonl"),
            "--ext-images", str(root / "out" / "crops")]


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


def meta_of(folder):
    return json.loads((Path(folder) / vlm.TRAIN_META).read_text(encoding="utf-8"))


def tensors(folder):
    from safetensors.torch import load_file
    return load_file(str(Path(folder) / "adapter_model.safetensors"))


def bit_equal(a, b):
    import torch
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def no_seconds(records):
    return [{k: v for k, v in r.items() if k != "seconds"} for r in records]


# ----------------------------------------------------------------------------- off = unchanged, refusals (fast)

def test_the_new_flag_is_off_by_default_and_enters_the_identity_only_when_given(work, tmp_path):
    argv = ["--model", str(work["model"]), "--train-file", str(work["root"] / "train8.jsonl"), "--out", "x", *SMALL]
    parse = train_lora.build_parser().parse_args
    plain, mixed, from2 = parse(argv), parse(argv + ["--decision-mix", "0.3"]), parse(argv + FROM2)
    assert plain.decision_mix_from_epoch is None and mixed.decision_mix_from_epoch is None
    assert "decision_mix_from_epoch" not in train_lora._hyperparameters(plain)
    assert "decision_mix_from_epoch" not in train_lora._hyperparameters(mixed)
    assert train_lora._hyperparameters(from2)["decision_mix_from_epoch"] == 2
    rows = work["rows"]
    ident = {name: train_lora.run_identity(a, rows, PROMPT, "fp32") for name, a in
             (("plain", plain), ("mixed", mixed), ("from2", from2))}
    assert not any(k.startswith("decision_mix") for k in ident["plain"][2])
    assert "decision_mix_from_epoch" not in ident["mixed"][2] and "decision_mix_schedule" not in ident["mixed"][2]
    assert ident["from2"][2]["decision_mix_from_epoch"] == 2
    assert ident["from2"][2]["decision_mix_schedule"] == train_lora.MIX_SCHEDULE_RULE
    assert len({ident[k][0] for k in ident}) == 3 and len({ident[k][1] for k in ident}) == 1
    # the external entry gets w_mix only with the mix (an ext-only run keeps its hash)
    photo = tmp_path / "a.jpg"
    photo.write_bytes(b"x")
    ext = [{"sample_id": "a", "mask": ["other"], "yes": [], "image_path": photo}]
    assert train_lora.external_identity(ext, 0.007, "crop") == train_lora.external_identity(ext, 0.007, "crop", None)
    assert "weight_mix" not in train_lora.external_identity(ext, 0.007, "crop")
    with_mix = train_lora.external_identity(ext, 0.007, "crop", 0.3 / 8)
    assert with_mix["weight_mix"] == round(0.3 / 8, 12) and with_mix["rule_mix"] == train_lora.EXT_RULE_MIX


@pytest.mark.parametrize("extra,match", [
    (["--decision-mix-from-epoch", "2"], "함께만"),
    (["--decision-mix", "0.3", "--decision-mix-from-epoch", "0"], "1..3"),
    (["--decision-mix", "0.3", "--decision-mix-from-epoch", "4"], "1..3"),
    (["--decision-mix", "0.3", "--decision-mix-from-epoch", "3", "--epochs", "2"], "1..2"),
    (["--analysis", "NONE", "--decision-mix", "0.3"], "함께 쓰지 않습니다"),
    (["--pairs", "NONE", *FROM2], "함께 쓰지 않습니다"),
    (["--analysis", "NONE", "--ext-heads", "NONE", "--ext-train", "NONE", "--ext-images", "NONE"], "함께 쓰지 않습니다"),
    (["--pairs", "NONE", "--ext-heads", "NONE", "--ext-train", "NONE", "--ext-images", "NONE"], "함께 쓰지 않습니다"),
    (["--soft-targets", "SOFT", "--log-decision-loss"], "한 번에 한 가지"),
    (["--none-decision-weight", "2"], "함께만"),
    (["--decision-mix", "0.3", "--none-decision-weight", "0"], "0 보다 큰"),
    (["--decision-mix", "0.3", "--none-decision-weight", "-1"], "0 보다 큰"),
    (["--decision-mix", "0.3", "--none-decision-weight", "nan"], "0 보다 큰"),
])
def test_bad_combinations_stop_before_the_model(work, tmp_path, extra, match):
    extra = [str(tmp_path / "none.jsonl") if a == "NONE" else str(work["root"] / "soft.jsonl") if a == "SOFT" else a
             for a in extra]
    with pytest.raises(SystemExit, match=match):
        train_lora.main(command(work, tmp_path / "run")[3:] + extra)


# ----------------------------------------------------------------------------- loss arithmetic (tiny model, in process)

def _encode(model, processor, row):
    batch = train_lora.encode_training_sample(processor, PROMPT, row["user_text"], row["target"],
                                              vlm.load_image(train_lora.ImageLocator("png").path(row)))
    tok = processor.tokenizer
    yn = header.yn_token_ids(tok)
    answers = train_lora.decision_answers([row])[0]
    positions = train_lora.decision_positions(batch["labels"], batch["input_ids"], header.decision_steps(tok), answers, yn)
    return {"model": model, "processor": processor, "batch": batch, "answers": answers, "positions": positions, "yn": yn}


@pytest.fixture(scope="module")
def encoded(work):
    """The first hazard row of the 8, encoded for the tiny model (eval mode, CPU)."""
    model, processor = vlm.load_model(work["model"], None, 16 * 32 * 32, 64 * 32 * 32, allow_cpu=True, device="cpu")
    model.eval()
    return _encode(model, processor, next(r for r in work["rows"] if r["codes"]))


@pytest.fixture(scope="module")
def encoded_none(work, encoded):
    """The first no-hazard row (v1h header all N) of the 8."""
    row = next(r for r in work["rows"] if not r["codes"])
    out = _encode(encoded["model"], encoded["processor"], row)
    assert not any(out["answers"])
    return out


def _copy(batch):
    return {k: v.clone() for k, v in batch.items()}


def test_mixed_loss_with_soft_targets_and_the_decision_token_weight(encoded):
    import torch
    model, batch, positions, yn, answers = (encoded[k] for k in ("model", "batch", "positions", "yn", "answers"))
    with torch.no_grad():
        plain, plain_stats = train_lora.mixed_loss(model, _copy(batch), positions, MIX)
        equal = [(k, 1.0 if a else 0.0) for k, a in enumerate(answers)]
        same, same_stats = train_lora.mixed_loss(model, _copy(batch), positions, MIX, False, equal, yn)
        assert float(same) == pytest.approx(float(plain), rel=1e-6)
        assert same_stats["decision_ce"] == pytest.approx(plain_stats["decision_ce"], rel=1e-6)
        assert same_stats["rest_ce"] == plain_stats["rest_ce"]                  # the (1 - L) part is untouched
        # by hand: hard CE everywhere, soft CE at one N token, L * mean(8) + (1 - L) * mean(rest)
        k = answers.index(False)
        labels = batch["labels"]
        keep = (labels[0, 1:] != -100).nonzero().squeeze(1)
        logits = model(**{n: v.clone() for n, v in batch.items() if n != "labels"}, use_cache=False).logits[0, keep].float()
        ce = torch.nn.functional.cross_entropy(logits, labels[0, keep + 1], reduction="none")
        dec_rows = [int((keep + 1 == p).nonzero()) for p in positions]
        rest = [j for j in range(len(keep)) if j not in dec_rows]
        logp = torch.log_softmax(logits[dec_rows[k]], dim=-1)
        dec = ce[dec_rows].clone()
        dec[k] = -(0.8 * logp[yn[0]] + 0.2 * logp[yn[1]])
        want = MIX * dec.mean() + (1 - MIX) * ce[rest].mean()
        delta = float(dec[k] - ce[dec_rows[k]])                                 # soft term - hard term at token k
        soft_loss, soft_stats = train_lora.mixed_loss(model, _copy(batch), positions, MIX, False, [(k, 0.8)], yn)
        assert float(soft_loss) == pytest.approx(float(want), rel=1e-6)
        assert abs(delta) > 1e-3                                                # the check below means something
        assert soft_stats["decision_ce"] - plain_stats["decision_ce"] == pytest.approx(delta / 8, rel=1e-2)
        assert soft_stats["rest_ce"] == plain_stats["rest_ce"]
        # a provided decision token weighs L / 8 in the mixed loss, every other token (1 - L) / (n - 8): that L / 8 is w_mix
        by_weight = MIX / 8 * ce[dec_rows].sum() + (1 - MIX) / len(rest) * ce[rest].sum()
        assert float(plain) == pytest.approx(float(by_weight), rel=1e-5)
    assert len(positions) == len(header.header_codes()) == 8
    assert train_lora.external_weight_mix(MIX, 8) == MIX / 8
    for bad in ((0.0, 8), (1.5, 8), (0.3, 0)):
        with pytest.raises(ValueError):
            train_lora.external_weight_mix(*bad)


def test_none_decision_weight_is_off_by_default_and_enters_the_identity_only_when_given(work):
    argv = ["--model", str(work["model"]), "--train-file", str(work["root"] / "train8.jsonl"), "--out", "x", *SMALL]
    parse = train_lora.build_parser().parse_args
    plain, weighted = parse(argv + FROM2), parse(argv + FROM2 + NONE_W)
    assert plain.none_decision_weight is None and parse(argv).none_decision_weight is None
    assert "none_decision_weight" not in train_lora._hyperparameters(plain)
    assert train_lora._hyperparameters(weighted)["none_decision_weight"] == W
    a, b = (train_lora.run_identity(x, work["rows"], PROMPT, "fp32") for x in (plain, weighted))
    assert not any(k.startswith("none_") for k in a[2]) and a[0] != b[0] and a[1] == b[1]
    assert b[2]["none_decision_weight"] == W and b[2]["none_decision_rule"] == train_lora.NONE_DECISION_RULE
    assert b[2]["none_decision_rows"] == 3                                     # rows 2, 5 and 7 of the 8: header all N
    assert {k: v for k, v in b[2].items() if not k.startswith("none_")} == a[2]


def test_mixed_loss_of_a_no_hazard_row_with_w(encoded_none, encoded):
    import torch
    model, batch, positions, yn = (encoded_none[k] for k in ("model", "batch", "positions", "yn"))
    with torch.no_grad():
        for enc in (encoded, encoded_none):                                    # W = 1 is the plain arithmetic
            base, _ = train_lora.mixed_loss(enc["model"], _copy(enc["batch"]), enc["positions"], MIX)
            one, _ = train_lora.mixed_loss(enc["model"], _copy(enc["batch"]), enc["positions"], MIX, False, None, yn, 1.0)
            assert float(one) == float(base)
        plain, plain_stats = train_lora.mixed_loss(model, _copy(batch), positions, MIX)
        weighted, stats = train_lora.mixed_loss(model, _copy(batch), positions, MIX, False, None, yn, W)
        assert stats == plain_stats                                             # logged means stay unweighted
        labels = batch["labels"]
        keep = (labels[0, 1:] != -100).nonzero().squeeze(1)
        logits = model(**{n: v.clone() for n, v in batch.items() if n != "labels"}, use_cache=False).logits[0, keep].float()
        ce = torch.nn.functional.cross_entropy(logits, labels[0, keep + 1], reduction="none")
        dec_rows = [int((keep + 1 == p).nonzero()) for p in positions]
        rest = [j for j in range(len(keep)) if j not in dec_rows]
        want = MIX * W * ce[dec_rows].mean() + (1 - MIX) * ce[rest].mean()      # 0.3 * 2 * dec + 0.7 * rest, by hand
        assert float(weighted) == pytest.approx(float(want), rel=1e-6)
        assert float(weighted) - float(plain) == pytest.approx(MIX * (W - 1) * plain_stats["decision_ce"], rel=1e-4)
        # with a soft target inside the mix: the soft-aware decision mean, then times W
        soft_w, soft_stats = train_lora.mixed_loss(model, _copy(batch), positions, MIX, False, [(0, 0.8)], yn, W)
        assert soft_stats["decision_ce"] != plain_stats["decision_ce"] and soft_stats["rest_ce"] == plain_stats["rest_ce"]
        assert float(soft_w) == pytest.approx(MIX * W * soft_stats["decision_ce"] + (1 - MIX) * soft_stats["rest_ce"],
                                              rel=1e-6)


def test_soft_token_ce_keeps_the_soft_row_loss():
    import torch
    torch.manual_seed(0)
    logits, targets = torch.randn(6, 11), torch.randint(0, 11, (6,))
    ce = soft_targets.soft_token_ce(logits, targets, [1, 4], [0.8, 0.0], 3, 5)
    assert torch.equal(soft_targets.soft_row_loss(logits, targets, [1, 4], [0.8, 0.0], 3, 5), ce.mean())
    hard = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    assert torch.equal(ce[[0, 2, 3, 5]], hard[[0, 2, 3, 5]])


# ----------------------------------------------------------------------------- runs (slow, subprocess)

@pytest.fixture(scope="module")
def default2(work):
    out = work["root"] / "default2"
    run(command(work, out, ["--epochs", "2"]))
    return out


@pytest.fixture(scope="module")
def from2(work):
    out = work["root"] / "from2"
    done = run(command(work, out, ["--epochs", "2", *FROM2]))
    assert "에폭 2부터" in done.stdout
    return out


@pytest.mark.slow
def test_mix_from_epoch_2_is_the_default_run_in_epoch_1_and_the_mix_in_epoch_2(default2, from2):
    base, mixed = steps_of(default2), steps_of(from2)
    assert len(base) == len(mixed) == 8 and [s["lr"] for s in base] == [s["lr"] for s in mixed]
    b1, m1 = [s for s in base if s["epoch"] == 1], [s for s in mixed if s["epoch"] == 1]
    b2, m2 = [s for s in base if s["epoch"] == 2], [s for s in mixed if s["epoch"] == 2]
    assert [s["loss"] for s in m1] == [s["loss"] for s in b1]                   # exactly the default loss
    assert [s["grad_norm"] for s in m1] == [s["grad_norm"] for s in b1]
    assert all(s["mix"] == 0.0 and s["decision_ce"] > 0 and "rest_ce" not in s for s in m1)
    assert all(s["mix"] == MIX for s in m2)
    for s in m2:
        assert s["loss"] == pytest.approx(MIX * s["decision_ce"] + (1 - MIX) * s["rest_ce"], rel=1e-6, abs=1e-6)
    # same model state at the start of epoch 2: its unweighted CE is the default run's loss, the trained loss is not
    assert m2[0]["plain_ce"] == pytest.approx(b2[0]["loss"], rel=1e-5)
    assert abs(m2[0]["loss"] - b2[0]["loss"]) > 1e-3
    assert bit_equal(tensors(default2 / "epoch-1"), tensors(from2 / "epoch-1"))
    assert not bit_equal(tensors(default2 / "epoch-2"), tensors(from2 / "epoch-2"))
    meta = meta_of(from2 / "epoch-2")
    assert meta["decision_mix"] == MIX and meta["decision_mix_from_epoch"] == 2
    assert meta["decision_mix_schedule"] == train_lora.MIX_SCHEDULE_RULE
    assert "decision_mix_from_epoch" not in meta_of(default2 / "epoch-2")
    summary = json.loads((from2 / "training_summary.json").read_text(encoding="utf-8"))
    assert [h["mix"] for h in summary["history"]] == [0.0, MIX]
    assert summary["hyperparameters"]["decision_mix_from_epoch"] == 2 and summary["core"]["decision_mix_from_epoch"] == 2
    assert "mix" not in json.loads((default2 / "training_summary.json").read_text(encoding="utf-8"))["history"][0]


def check_mixed_steps(steps, weight):
    """Mixed-epoch steps of 2 photos with --none-decision-weight: n_none 0 -> L * dec + (1 - L) * rest, 2 ->
    L * W * dec + (1 - L) * rest (decision_ce / rest_ce are the unweighted means of the step), 1 -> strictly between."""
    for s in steps:
        lo = MIX * s["decision_ce"] + (1 - MIX) * s["rest_ce"]
        hi = MIX * weight * s["decision_ce"] + (1 - MIX) * s["rest_ce"]
        if s["n_none"] == 0:
            assert s["loss"] == pytest.approx(lo, rel=1e-6, abs=1e-6)
        elif s["n_none"] == 2:
            assert s["loss"] == pytest.approx(hi, rel=1e-6, abs=1e-6)
        else:
            assert lo < s["loss"] < hi


@pytest.fixture(scope="module")
def from2_w(work):
    out = work["root"] / "from2_w"
    done = run(command(work, out, ["--epochs", "2", *FROM2, *NONE_W]))
    assert "위험없음 행 3개" in done.stdout
    return out


@pytest.mark.slow
def test_none_weight_acts_on_no_hazard_rows_of_mixed_epochs_only(work, from2, from2_w):
    plain, weighted = steps_of(from2), steps_of(from2_w)
    assert [s["n_none"] for s in weighted] == [1, 1, 1, 0, 0, 1, 0, 2] and "n_none" not in plain[0]
    assert [s["loss"] for s in weighted[:4]] == [s["loss"] for s in plain[:4]]      # epoch 1 (no mix): unchanged
    assert bit_equal(tensors(from2 / "epoch-1"), tensors(from2_w / "epoch-1"))
    # step 5 holds hazard rows only and starts from the same state: unchanged, so step 6 starts from the same state too
    assert weighted[4]["loss"] == plain[4]["loss"] and weighted[4]["grad_norm"] == plain[4]["grad_norm"]
    assert weighted[5]["decision_ce"] == plain[5]["decision_ce"] and weighted[5]["rest_ce"] == plain[5]["rest_ce"]
    assert weighted[5]["loss"] > plain[5]["loss"]                               # its no-hazard row weighs W
    check_mixed_steps(weighted[4:], W)
    assert not bit_equal(tensors(from2 / "epoch-2"), tensors(from2_w / "epoch-2"))
    meta = meta_of(from2_w / "epoch-2")
    assert meta["none_decision_weight"] == W and meta["none_decision_rule"] == train_lora.NONE_DECISION_RULE
    assert meta["none_decision_rows"] == 3 and "none_decision_weight" not in meta_of(from2 / "epoch-2")
    logged = [r for r in _jsonl(work["root"] / "log.jsonl") if r.get("run_dir") == str(from2_w)][-1]
    assert logged["config"]["none_decision_weight"] == W and logged["config"]["none_decision_rows"] == 3
    summary = json.loads((from2_w / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["hyperparameters"]["none_decision_weight"] == W and summary["core"]["none_decision_rows"] == 3


@pytest.mark.slow
def test_none_weight_resumes_exactly_inside_the_mixed_epoch(work, from2_w, tmp_path):
    out = tmp_path / "from2_w_resumed"
    cmd = command(work, out, ["--epochs", "2", "--ckpt-every", "1", *FROM2, *NONE_W])
    run(cmd, {train_lora.DIE_ENV: "6"}, expect=train_lora.DIE_EXIT_CODE)         # step 6: first weighted step
    run(cmd)
    assert bit_equal(tensors(out / "epoch-2"), tensors(from2_w / "epoch-2"))
    assert no_seconds(steps_of(out)) == no_seconds(steps_of(from2_w))


@pytest.fixture(scope="module")
def mix_runs(work):
    outs = {}
    for name, extra in (("plain", []), ("equal", ["--soft-targets", str(work["root"] / "equal.jsonl")]),
                        ("soft", ["--soft-targets", str(work["root"] / "soft.jsonl")])):
        outs[name] = work["root"] / f"mix1_{name}"
        run(command(work, outs[name], ["--epochs", "1", "--decision-mix", str(MIX), *extra]))
    return outs


@pytest.mark.slow
def test_soft_targets_inside_the_mix(mix_runs):
    plain, equal, soft = (steps_of(mix_runs[k]) for k in ("plain", "equal", "soft"))
    assert len(plain) == len(equal) == len(soft) == 4
    assert all(s["n_soft"] == 2 for s in equal + soft) and "n_soft" not in plain[0]
    for a, b in zip(plain, equal):                                             # targets = labels: the plain mix
        for key in ("loss", "decision_ce", "rest_ce", "plain_ce"):
            assert b[key] == pytest.approx(a[key], rel=1e-4)
    noise = max(max(abs(a["loss"] - b["loss"]) for a, b in zip(plain, equal)), 1e-6)
    assert abs(soft[0]["loss"] - plain[0]["loss"]) > 100 * noise                # a 0.8 target moves the loss
    assert abs(soft[0]["decision_ce"] - plain[0]["decision_ce"]) > 100 * noise
    assert soft[0]["rest_ce"] == plain[0]["rest_ce"]                           # same first forward, rest untouched
    for s in soft:
        assert s["loss"] == pytest.approx(MIX * s["decision_ce"] + (1 - MIX) * s["rest_ce"], rel=1e-6, abs=1e-6)
    meta = meta_of(mix_runs["soft"] / "epoch-1")
    assert meta["soft_targets"]["mix_rule"] == soft_targets.SOFT_MIX_RULE and "ext_rule" not in meta["soft_targets"]
    assert meta["decision_mix"] == MIX
    assert not bit_equal(tensors(mix_runs["plain"] / "epoch-1"), tensors(mix_runs["soft"] / "epoch-1"))


@pytest.fixture(scope="module")
def ext_from2(work, small_ext):
    out = work["root"] / "ext_from2"
    done = run(command(work, out, ["--epochs", "2", *FROM2, *small_ext]))
    return out, done.stdout


@pytest.mark.slow
@needs_labeling
def test_ext_with_the_mix_uses_w_in_epoch_1_and_w_mix_in_epoch_2(work, small_ext, ext_from2):
    out, stdout = ext_from2
    only = work["root"] / "ext_only2"
    run(command(work, only, ["--epochs", "2", "--max-steps", "4", *small_ext]))     # epoch 1 of an ext-only run
    w_mix = MIX / 8
    ext = meta_of(out / "epoch-2")["external"]
    w = meta_of(only / "epoch-1")["external"]["weight"]
    assert ext["weight"] == w and ext["weight_mix"] == round(w_mix, 12) and ext["rule_mix"] == train_lora.EXT_RULE_MIX
    assert "weight_mix" not in meta_of(only / "epoch-1")["external"]
    assert "w_mix" in stdout and f"{w_mix:.6g}" in stdout
    logged = [r for r in _jsonl(work["root"] / "log.jsonl") if r.get("run_dir") == str(out)][-1]
    assert logged["config"]["external"]["weight"] == w and logged["config"]["external"]["weight_mix"] == round(w_mix, 12)
    steps = steps_of(out)
    assert [s["ext_w"] for s in steps] == pytest.approx([w] * 4 + [w_mix] * 4, rel=1e-9)
    assert [s["ext_w"] for s in steps[4:]] == [w_mix] * 4 and [s["mix"] for s in steps] == [0.0] * 4 + [MIX] * 4
    assert sum(s["n_ext"] for s in steps) == 12                                # 6 photos per epoch
    assert "ext_w" not in steps_of(only)[0]
    keys = ("step", "loss", "lr", "grad_norm", "ext_ce", "n_ext")
    assert [[s[k] for k in keys] for s in steps if s["epoch"] == 1] == [[s[k] for k in keys] for s in steps_of(only)]
    assert bit_equal(tensors(only / "epoch-1"), tensors(out / "epoch-1"))      # epoch 1: today's ext run, w


@pytest.mark.slow
@needs_labeling
def test_ext_with_the_mix_resumes_exactly_inside_the_mixed_epoch(work, small_ext, ext_from2, tmp_path):
    reference, _stdout = ext_from2
    out = tmp_path / "ext_from2_resumed"
    cmd = command(work, out, ["--epochs", "2", "--ckpt-every", "1", *FROM2, *small_ext])
    run(cmd, {train_lora.DIE_ENV: "5"}, expect=train_lora.DIE_EXIT_CODE)         # step 5: first step of epoch 2
    done = run(cmd)
    assert "이어 달리기" in done.stdout
    assert bit_equal(tensors(out / "epoch-2"), tensors(reference / "epoch-2"))
    assert no_seconds(steps_of(out)) == no_seconds(steps_of(reference))


@pytest.fixture(scope="module")
def soft_ext(work, small_ext):
    out = work["root"] / "soft_ext"
    run(command(work, out, ["--epochs", "2", "--max-steps", "4", "--soft-targets", str(work["root"] / "soft.jsonl"),
                            *small_ext]))
    return out


@pytest.mark.slow
@needs_labeling
def test_soft_targets_with_external_photos_train(work, soft_ext):
    soft_only = work["root"] / "soft_only"
    run(command(work, soft_only, ["--epochs", "2", "--max-steps", "4", "--soft-targets", str(work["root"] / "soft.jsonl")]))
    a, b = steps_of(soft_only), steps_of(soft_ext)
    assert len(a) == len(b) == 4 and a[0]["loss"] == b[0]["loss"]            # provided rows: the soft loss, unchanged
    assert all(s["n_soft"] == 2 for s in b) and sum(s["n_ext"] for s in b) == 6 and "ext_w" not in b[0]
    meta = meta_of(soft_ext / "epoch-1")
    assert meta["soft_targets"]["ext_rule"] == soft_targets.SOFT_EXT_RULE and "mix_rule" not in meta["soft_targets"]
    assert meta["external"]["n_rows"] == 6 and "weight_mix" not in meta["external"]
    assert not bit_equal(tensors(soft_only / "epoch-1"), tensors(soft_ext / "epoch-1"))


@pytest.mark.slow
@needs_labeling
def test_the_full_v2_recipe_trains_and_its_epoch_1_is_soft_plus_ext(work, small_ext, soft_ext):
    out = work["root"] / "v2"
    run(command(work, out, ["--epochs", "2", *FROM2, *NONE_W, "--soft-targets", str(work["root"] / "soft.jsonl"),
                            "--soft-allow-positive", *small_ext]))
    steps = steps_of(out)
    assert len(steps) == 8 and all(s["n_soft"] == 2 for s in steps)
    assert [s["ext_w"] for s in steps] == [s["ext_w"] for s in steps[:1]] * 4 + [MIX / 8] * 4   # w_mix: W never applies
    assert [s["mix"] for s in steps[4:]] == [MIX] * 4 and [s["n_none"] for s in steps] == [1, 1, 1, 0, 0, 1, 0, 2]
    check_mixed_steps(steps[4:], W)                                            # soft-aware decision mean, times W
    assert [s["loss"] for s in steps[:4]] == [s["loss"] for s in steps_of(soft_ext)]
    assert bit_equal(tensors(soft_ext / "epoch-1"), tensors(out / "epoch-1"))
    meta = meta_of(out / "epoch-2")
    assert meta["soft_targets"]["mix_rule"] == soft_targets.SOFT_MIX_RULE
    assert meta["soft_targets"]["ext_rule"] == soft_targets.SOFT_EXT_RULE
    assert meta["external"]["weight_mix"] == round(MIX / 8, 12) and meta["decision_mix_from_epoch"] == 2
    assert meta["none_decision_weight"] == W and meta["none_decision_rows"] == 3
