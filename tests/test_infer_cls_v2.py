"""kw.infer_cls_v2: where the header starts in generated text and how P(Y) is read; a tiny-model smoke run; the
decision-step hidden-state dump (C3: helpers, alignment with the scores, left padding, dump off, injected faults).

    KW_DATA_DIR=<data with val JPEGs, tiny_qwen3vl> .venv/bin/python -m pytest tests/test_infer_cls_v2.py -q -m "slow or not slow"
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from kw import infer_cls_v2 as ic
from kw import paths, tiny_model, train_lora
from kw.rt import header, vlm

TRAIN = paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl"
FOLDS = paths.REPO / "splits" / "folds_v1_k3_seed42.json"


def _pieces(prefix_lines, codes_yes):
    pieces = []
    for line in prefix_lines:
        pieces += [line[:-1], "\n"]
    for c in header.header_codes():
        pieces += [f"{c}:", " Y" if c in codes_yes else " N", "\n"]
    return pieces


def test_split_and_probs_with_and_without_prefix():
    pieces = _pieces(["분석: 사진에 작업자가 있다.\n", "영역: 없음\n"], {"other"})
    start, prefix = ic.split_generated(pieces, no_prefix=False)
    assert start == 4 and prefix == "분석: 사진에 작업자가 있다.\n영역: 없음\n"
    steps = [3 * k + 1 for k in range(len(header.header_codes()))]          # " Y"/" N" pieces in this toy split
    yn = [(2.0, 0.0) if pieces[i].strip() == "Y" else (0.0, 2.0) for i in range(len(pieces))]
    probs, text = ic.probs_from(pieces, yn, start, steps)
    assert text.startswith("fall_height:") and probs["other"] == pytest.approx(1 / (1 + math.exp(-2)))
    assert probs["fall_height"] == pytest.approx(vlm.p_yes(0.0, 2.0))
    assert ic.split_generated(pieces[4:], no_prefix=True) == (0, "")
    assert ic.split_generated(["분석: x", "\n", "영역: 없음"], no_prefix=False)[0] is None   # second line never closed
    assert ic.probs_from(["garbage"] * 60, [(0.0, 0.0)] * 60, 0, steps)[0] is None
    assert ic.cut_prefix(["분석: x", "\n", "영역: 없음", "\n", "fall"], {"<|im_end|>"}) == (4, "분석: x\n영역: 없음\n")
    assert ic.cut_prefix(["분석: x", "<|im_end|>", "\n"], {"<|im_end|>"}) == (1, "분석: x")


@pytest.mark.slow
@pytest.mark.skipif(not TRAIN.is_file(), reason="학습 파일이 없습니다")
def test_tiny_model_smoke_run_writes_one_record_per_photo(tmp_path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", KW_DATA_DIR=str(paths.DATA), KW_RAW_DIR=str(paths.RAW))
    env.pop(train_lora.DIE_ENV, None)
    model = tiny_model.ensure()
    lines = TRAIN.read_text(encoding="utf-8").splitlines()[:4]
    (tmp_path / "train4.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    prompt = paths.REPO / "prompts" / "system_prompt_v1c_h.txt"
    run = [sys.executable, "-m", "kw.train_lora", "--model", str(model), "--train-file", str(tmp_path / "train4.jsonl"),
           "--prompt-file", str(prompt), "--images", "png", "--out", str(tmp_path / "run"), "--log-file",
           str(tmp_path / "log.jsonl"), "--grad-accum", "2", "--epochs", "1", "--max-pixels", str(64 * 32 * 32),
           "--min-pixels", str(16 * 32 * 32)]
    done = subprocess.run(run, cwd=paths.REPO, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    fold_of = json.loads(FOLDS.read_text())["fold_of"]
    rows = [json.loads(line) for line in TRAIN.read_text(encoding="utf-8").splitlines()]
    fold = fold_of[rows[0]["sample_id"]]
    cmd = [sys.executable, "-m", "kw.infer_cls_v2", "--model", str(model), "--adapter", str(tmp_path / "run" / "epoch-1"),
           "--folds-file", str(FOLDS), "--fold", str(fold), "--out", str(tmp_path / "val"), "--images", "png",
           "--limit", "3", "--batch-size", "2", "--max-prefix-tokens", "8", "--allow-cpu", "--device", "cpu"]
    for no_prefix in (False, True):
        out_dir = tmp_path / ("valnp" if no_prefix else "val")
        c = [a if a != str(tmp_path / "val") else str(out_dir) for a in cmd] + (["--no-prefix"] if no_prefix else [])
        done = subprocess.run(c, cwd=paths.REPO, env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        s = json.loads((out_dir / "summary.json").read_text())
        assert s["n"] == 3 and (s["n_prefix_forced"] == 0 if no_prefix else s["n_prefix_forced"] >= 0)
    done = subprocess.run(cmd, cwd=paths.REPO, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    recs = [json.loads(line) for line in (tmp_path / "val" / "raw.jsonl").read_text().splitlines()]
    summary = json.loads((tmp_path / "val" / "summary.json").read_text())
    assert len(recs) == 3 == summary["n"] and all(r["image_id"] == ic.image_id(r["sample_id"]) for r in recs)
    assert summary["n_missing_header_probs"] == sum(r["header_probs"] is None for r in recs)


# ---- C3: decision-step hidden states ---------------------------------------------------------------------------------
CODES = list(header.header_codes())
DUMP_FILES = ic.HIDDEN_FILES + tuple(name + ic.PART for name in ic.HIDDEN_FILES)
OLD_KEYS = ["image_id", "sample_id", "header_probs", "prefix", "header_text"]


def _boom(*_a, **_k):
    raise RuntimeError("injected fault")


def _save_half_then_fail(handle, _arr, *_a, **_k):
    handle.write(b"\x93NUMPY partial")
    raise OSError("injected: disk full")


def _no_dump_files(out):
    return not any((out / name).exists() for name in DUMP_FILES)


def test_hidden_rows_take_step_0_and_the_decision_steps_nan_past_the_end():
    Hb = np.arange(2 * 5 * 3, dtype=np.float32).reshape(2, 5, 3)              # [B = 2, T = 5, H = 3]
    rows = ic.hidden_rows(Hb, 1, [2, 4, 5, 9])
    assert rows.dtype == np.float16 and rows.shape == (5, 3)
    assert (rows[0] == Hb[1, 0]).all() and (rows[1] == Hb[1, 2]).all() and (rows[2] == Hb[1, 4]).all()
    assert np.isnan(rows[3:]).all()                                              # steps 5 and 9: not below T = 5
    eight = ic.hidden_rows(np.ones((1, 4, 6), np.float32), 0, [1, 3, 5, 7, 9, 11, 13, 15])
    assert eight.shape == (9, 6) and not np.isnan(eight[:3]).any() and np.isnan(eight[3:]).all()
    assert ic.hidden_dump_requested({}) and ic.hidden_dump_requested({ic.HIDDEN_ENV: "1"})
    assert not ic.hidden_dump_requested({ic.HIDDEN_ENV: "0"})


def test_output_head_falls_back_to_the_module_named_lm_head():
    import torch

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.mtp = torch.nn.Module()
            self.model.mtp.lm_head = torch.nn.Linear(4, 6, bias=False)         # deeper one: not the output head
            self.lm_head = torch.nn.Linear(4, 6, bias=False)

    class Raises(Net):
        def get_output_embeddings(self):
            raise NotImplementedError

    class GivesNone(Net):
        def get_output_embeddings(self):
            return None

    class Gives(Net):
        def get_output_embeddings(self):
            return self.model.mtp.lm_head

    for cls in (Raises, GivesNone, Net):                                       # Net: nn.Module has no such method
        net = cls()
        assert ic._output_head(net) is net.lm_head
    net = Gives()
    assert ic._output_head(net) is net.model.mtp.lm_head                       # the model's own answer comes first
    with pytest.raises(LookupError):
        ic._output_head(torch.nn.Linear(2, 2))


def test_capture_hook_keeps_the_last_position_and_never_raises():
    import torch
    head = torch.nn.Linear(4, 3, bias=False)
    cap = ic._Capture()
    handle = head.register_forward_pre_hook(cap, with_kwargs=True)
    x = torch.randn(2, 5, 4)
    assert torch.equal(head(x), x @ head.weight.T) and not cap.buf              # inactive: nothing kept
    cap.active = True
    assert torch.equal(head(x), x @ head.weight.T) and torch.equal(head(input=x), x @ head.weight.T)
    assert len(cap.buf) == 2 and cap.buf[1].dtype == torch.float16 and cap.buf[1].shape == (2, 4)
    assert torch.allclose(cap.buf[0].float(), x[:, -1, :], atol=1e-3) and cap.failed is None
    assert cap(head, ("not a tensor",), {}) is None and cap.failed.startswith("TypeError")
    handle.remove()


def test_yn_logits_at_the_decision_steps():
    steps = [3 * k + 2 for k in range(len(CODES))]                             # 2, 5, ..., 23
    yn = [(float(k), -float(k)) for k in range(20)]
    got = ic._yn_logits(yn, steps)
    assert list(got) == CODES[:6] and got[CODES[0]] == [2.0, -2.0] and got[CODES[5]] == [17.0, -17.0]
    assert ic._yn_logits([(float("nan"), 1.0)] * 30, steps)[CODES[0]] == [None, 1.0]
    assert ic._yn_logits(None, steps) == {} and ic._yn_logits([()] * 30, steps) == {}


def test_writer_is_all_or_nothing(tmp_path, monkeypatch):
    args = argparse.Namespace(adapter="run/epoch-3", fold=1, no_prefix=True)
    recs = [{"sample_id": "a", "header_probs": None}, {"sample_id": "b", "header_probs": {"other": 0.4}}]
    steps = list(range(1, 2 * len(CODES), 2))

    def dump(rows=2):
        d = ic._HiddenDump(True)
        d.rows, d.recon_max = [np.full((1 + len(CODES), 4), k, np.float16) for k in range(rows)], 1e-5
        return d

    (tmp_path / ic.HIDDEN_ERROR).write_text("{}")                              # left by an earlier run
    dump().finish(tmp_path, recs, steps, 7, 8, args)
    assert all((tmp_path / n).is_file() for n in ic.HIDDEN_FILES) and not (tmp_path / ic.HIDDEN_ERROR).exists()
    ids = json.loads((tmp_path / "hidden_dec_ids.json").read_text())
    assert ids["sample_id"] == ["a", "b"] and ids["parsed"] == [False, True] and ids["steps"] == [0, *steps]
    assert ids["rows"] == ["pre_header", *CODES] and (ids["y_id"], ids["n_id"], ids["fold"]) == (7, 8, 1)
    assert np.load(tmp_path / "hidden_dec.npy").shape == (2, 1 + len(CODES), 4)
    assert json.loads((tmp_path / "hidden_meta.json").read_text())["shape"] == [2, 1 + len(CODES), 4]

    broken = dump()
    broken.fail("batch 0", "3 captured steps for 4 scores")
    cases = [(dump(rows=1), None, "1 hidden rows for 2 records"), (broken, None, "3 captured steps"),
             (dump(), _save_half_then_fail, "disk full")]
    for d, save, why in cases:                                                 # each one also clears the good files
        dump().finish(tmp_path, recs, steps, 7, 8, args)
        if save:
            monkeypatch.setattr(np, "save", save)
        d.finish(tmp_path, recs, steps, 7, 8, args)
        monkeypatch.undo()
        assert _no_dump_files(tmp_path) and why in json.loads((tmp_path / ic.HIDDEN_ERROR).read_text())["error"]
    off = tmp_path / "off"
    off.mkdir()
    ic._HiddenDump(False).finish(off, recs, steps, 7, 8, args)
    assert not any(off.iterdir())


def test_writer_writes_the_ids_last_and_drops_an_earlier_runs_ids_first(tmp_path, monkeypatch):
    # review 12/03: hidden_dec_ids.json marks a complete dump (as rows_<tag>_ids.json does for C1)
    args = argparse.Namespace(adapter="run/epoch-3", fold=1, no_prefix=True)
    recs = [{"sample_id": "a", "header_probs": None}, {"sample_id": "b", "header_probs": {"other": 0.4}}]
    steps = list(range(1, 2 * len(CODES), 2))
    d = ic._HiddenDump(True)
    d.rows, d.recon_max = [np.full((1 + len(CODES), 4), k, np.float16) for k in range(2)], 1e-5
    (tmp_path / "hidden_dec_ids.json").write_text("{}")                      # left by an earlier run in this folder
    order, ids_at_save = [], []
    real_replace, real_save = os.replace, np.save
    monkeypatch.setattr(ic.os, "replace", lambda a, b: (order.append(os.path.basename(b)), real_replace(a, b))[1])
    monkeypatch.setattr(np, "save", lambda h, a, *r, **k: (ids_at_save.append((tmp_path / "hidden_dec_ids.json").exists()),
                                                           real_save(h, a, *r, **k))[1])
    d.finish(tmp_path, recs, steps, 7, 8, args)
    monkeypatch.undo()
    assert order == ["hidden_dec.npy", "hidden_meta.json", "hidden_dec_ids.json"] and ids_at_save == [False]
    assert json.loads((tmp_path / "hidden_dec_ids.json").read_text())["sample_id"] == ["a", "b"]


@pytest.fixture(scope="module")
def c3(tmp_path_factory):
    """One tiny adapter for the dump tests, five fold photos of five different image-token counts (so a batch of 3 is
    left-padded), and the default run (dump on) at batch 3 without prefix."""
    if not TRAIN.is_file():
        pytest.skip("학습 파일이 없습니다")
    base = tmp_path_factory.mktemp("c3")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", KW_DATA_DIR=str(paths.DATA), KW_RAW_DIR=str(paths.RAW))
    for name in (train_lora.DIE_ENV, ic.HIDDEN_ENV):
        env.pop(name, None)
    model = tiny_model.ensure()
    lines = TRAIN.read_text(encoding="utf-8").splitlines()
    (base / "train4.jsonl").write_text("".join(line + "\n" for line in lines[:4]), encoding="utf-8")
    run = [sys.executable, "-m", "kw.train_lora", "--model", str(model), "--train-file", str(base / "train4.jsonl"),
           "--prompt-file", str(paths.REPO / "prompts" / "system_prompt_v1c_h.txt"), "--images", "png", "--out",
           str(base / "run"), "--log-file", str(base / "log.jsonl"), "--grad-accum", "2", "--epochs", "1",
           "--max-pixels", str(64 * 32 * 32), "--min-pixels", str(16 * 32 * 32)]
    done = subprocess.run(run, cwd=paths.REPO, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    adapter = base / "run" / "epoch-1"
    meta, _ = ic.read_meta(adapter)
    proc = vlm.load_processor(model, meta["min_pixels"], meta["max_pixels"])
    fold_of = json.loads(FOLDS.read_text())["fold_of"]
    fold = fold_of[json.loads(lines[0])["sample_id"]]
    locator, chosen, counts = train_lora.ImageLocator("png"), [], []
    for line in lines:
        r = json.loads(line)
        if fold_of.get(r["sample_id"]) != fold:
            continue
        grid = proc.image_processor(images=[vlm.load_image(locator.path(r))], return_tensors="pt")["image_grid_thw"][0]
        if int(grid.prod()) not in counts:
            chosen.append(line)
            counts.append(int(grid.prod()))
            if len(chosen) == 5:
                break
    assert len(chosen) == 5
    (base / "five.jsonl").write_text("".join(line + "\n" for line in chosen), encoding="utf-8")
    hidden = json.loads((model / "config.json").read_text())["text_config"]["hidden_size"]
    c = SimpleNamespace(base=base, env=env, model=model, adapter=adapter, meta=meta, fold=fold, counts=counts,
                        five=base / "five.jsonl", tok=proc.tokenizer, hidden=hidden, on=base / "on")
    c.on_stdout = _infer(c, c.on, "--no-prefix")
    return c


def _argv(c, out, *extra, batch=3):
    return ["--model", str(c.model), "--adapter", str(c.adapter), "--train-file", str(c.five), "--folds-file",
            str(FOLDS), "--fold", str(c.fold), "--out", str(out), "--images", "png", "--limit", "5", "--batch-size",
            str(batch), "--allow-cpu", "--device", "cpu", *extra]


def _infer(c, out, *extra, batch=3, env=None):
    """Subprocess run as server/vast_cls_v2.sh val() runs it (stderr into stdout); the combined output."""
    done = subprocess.run([sys.executable, "-m", "kw.infer_cls_v2", *_argv(c, out, *extra, batch=batch)],
                          cwd=paths.REPO, env=env or c.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert done.returncode == 0, done.stdout[-2000:]
    return done.stdout


def _records(out):
    return [json.loads(line) for line in (out / "raw.jsonl").read_text(encoding="utf-8").splitlines()]


def _summary(out):
    s = json.loads((out / "summary.json").read_text())
    s.pop("seconds")
    return s


@pytest.mark.slow
def test_hidden_dump_follows_raw_order_and_reproduces_the_yn_logits(c3):
    out, recs = c3.on, _records(c3.on)
    arr = np.load(out / "hidden_dec.npy")
    ids = json.loads((out / "hidden_dec_ids.json").read_text())
    meta = json.loads((out / "hidden_meta.json").read_text())
    assert arr.dtype == np.float16 and arr.shape == (5, 1 + len(CODES), c3.hidden) and meta["shape"] == list(arr.shape)
    assert ids["sample_id"] == [r["sample_id"] for r in recs] and ids["parsed"] == [r["header_probs"] is not None for r in recs]
    assert ids["rows"] == ["pre_header", *CODES] and ids["steps"] == [0, *header.decision_steps(c3.tok)]
    assert (ids["y_id"], ids["n_id"]) == header.yn_token_ids(c3.tok) and ids["no_prefix"] is True and ids["fold"] == c3.fold
    assert meta["n_nonfinite"] == 0 and meta["n_batches_misaligned"] == 0 and meta["recon_n_compared"] == 5 * 9 * 2
    # The self-check multiplies the STORED float16 rows by the head: rounding a state to float16 moves each element by
    # at most 2^-11 of itself (|h| < 4 on the tiny model), so a Y/N logit moves by at most sum|h_i w_i| 2^-11, about
    # 64 * 4 * 0.05 * 2^-11 = 6e-3 in the worst case and ~1e-4 for random rounding; observed ~7e-5. 1e-3 then
    # still catches an off-by-one step (the logits of neighbouring steps differ by far more).
    assert meta["recon_max_abs_diff_vs_scores"] < 1e-3
    assert not (out / ic.HIDDEN_ERROR).exists() and not any(p.name.endswith(ic.PART) for p in out.iterdir())
    model, _ = vlm.load_model(c3.model, c3.adapter, c3.meta["min_pixels"], c3.meta["max_pixels"], allow_cpu=True,
                              device="cpu")
    W = ic._output_head(model).weight[list(header.yn_token_ids(c3.tok))].detach().float().numpy()
    compared = 0
    for i, r in enumerate(recs):
        assert list(r)[:5] == OLD_KEYS and list(r)[-1] == "yn_logits"
        for j, code in enumerate(CODES):
            if code in r["yn_logits"]:
                np.testing.assert_allclose(arr[i, 1 + j].astype(np.float32) @ W.T, r["yn_logits"][code], atol=1e-3, rtol=0)
                compared += 1
            else:
                assert np.isnan(arr[i, 1 + j]).all()
    assert compared == 5 * len(CODES)          # the tiny model never stops early, so every decision step exists


@pytest.mark.slow
def test_left_padded_batch_matches_batch_1(c3, tmp_path):
    assert len(set(c3.counts[:3])) == 3        # first batch of 3: three prompt lengths, so two photos are left-padded
    _infer(c3, tmp_path / "b1", "--no-prefix", batch=1)
    a3 = np.load(c3.on / "hidden_dec.npy").astype(np.float32)
    a1 = np.load(tmp_path / "b1" / "hidden_dec.npy").astype(np.float32)
    assert (np.isnan(a3) == np.isnan(a1)).all()
    # float16 storage: one rounding step either way is 2^-10 of the value at most (rtol); observed 3e-5
    np.testing.assert_allclose(a3, a1, atol=1e-2, rtol=2e-3, equal_nan=True)


@pytest.mark.slow
def test_dump_off_writes_the_same_outputs_and_no_hidden_files(c3, tmp_path):
    off = tmp_path / "off"
    stdout = _infer(c3, off, "--no-prefix", env=dict(c3.env, **{ic.HIDDEN_ENV: "0"}))
    assert (off / "raw.jsonl").read_bytes() == (c3.on / "raw.jsonl").read_bytes()     # yn_logits in both
    on_recs, off_recs = _records(c3.on), _records(off)
    assert all(r["yn_logits"] for r in off_recs)
    assert [{k: v for k, v in r.items() if k != "yn_logits"} for r in on_recs] == \
           [{k: v for k, v in r.items() if k != "yn_logits"} for r in off_recs]
    assert _summary(off) == _summary(c3.on)
    assert not any(p.name.startswith("hidden_") for p in off.iterdir())
    any_seconds = re.compile(r'"seconds": [0-9.]+')
    tail = [[any_seconds.sub('"seconds": S', line) for line in text.splitlines()[-3:]] for text in (stdout, c3.on_stdout)]
    assert tail[0] == tail[1] and json.loads(tail[0][-1].replace('"seconds": S', '"seconds": 0'))["n"] == 5


def _watch_models(monkeypatch):
    """vlm.load_model that also keeps the loaded model, so a test can look at the head's hooks afterwards."""
    models, load = [], vlm.load_model

    def watched(*a, **k):
        model, processor = load(*a, **k)
        models.append(model)
        return model, processor

    monkeypatch.setattr(vlm, "load_model", watched)
    return models


@pytest.mark.slow
@pytest.mark.parametrize("fault,why", [("output_head", "output head: RuntimeError: injected fault"),
                                       ("hook_body", "hook error RuntimeError: injected fault"),
                                       ("misaligned", "batch 0: 2 * T"), ("np_save", "OSError: injected: disk full")])
def test_dump_faults_leave_the_pass_untouched(c3, tmp_path, monkeypatch, capsys, fault, why):
    models = _watch_models(monkeypatch)
    if fault == "output_head":
        monkeypatch.setattr(ic, "_output_head", _boom)
    elif fault == "hook_body":
        monkeypatch.setattr(ic, "_last_state", _boom)
    elif fault == "misaligned":                # two captures per step, as a head called twice per step would give
        once = ic._Capture.__call__
        monkeypatch.setattr(ic._Capture, "__call__", lambda self, m, a, k: (once(self, m, a, k), once(self, m, a, k))[1])
    else:
        monkeypatch.setattr(np, "save", _save_half_then_fail)
    out = tmp_path / "val"
    assert ic.main(_argv(c3, out, "--no-prefix")) == 0
    printed = capsys.readouterr().out.splitlines()
    assert (out / "raw.jsonl").read_bytes() == (c3.on / "raw.jsonl").read_bytes()
    assert _summary(out) == _summary(c3.on) and len(printed) == 1 and json.loads(printed[0])["n"] == 5
    err = json.loads((out / ic.HIDDEN_ERROR).read_text())
    T = header.header_token_count(c3.tok) + 2                                  # the tiny model never stops early
    why = why.replace("2 * T", f"{2 * T} captured steps for {T} scores")
    assert _no_dump_files(out) and why in err["error"]
    if fault in ("hook_body", "misaligned"):   # the first batch is caught; the second runs without a hook
        assert err["n_batches_misaligned"] == 1 and len(err["errors"]) == 1
    head = models[0].get_output_embeddings()
    assert not head._forward_pre_hooks


@pytest.mark.slow
def test_generate_errors_propagate_and_the_hook_is_removed(c3, tmp_path, monkeypatch):
    models, load = [], vlm.load_model
    hooks_seen = []

    def loaded(*a, **k):
        model, processor = load(*a, **k)

        def broken(*_a, **_k):
            hooks_seen.append(len(model.get_output_embeddings()._forward_pre_hooks))
            raise RuntimeError("generate broke")

        model.generate = broken
        models.append(model)
        return model, processor

    monkeypatch.setattr(vlm, "load_model", loaded)
    out = tmp_path / "val"
    with pytest.raises(RuntimeError, match="generate broke"):
        ic.main(_argv(c3, out, "--no-prefix"))
    assert hooks_seen == [1] and not models[0].get_output_embeddings()._forward_pre_hooks
    assert not (out / "raw.jsonl").exists() and not (out / ic.HIDDEN_ERROR).exists() and _no_dump_files(out)


@pytest.mark.slow
def test_prefix_mode_dump_and_no_hook_left(c3, tmp_path, monkeypatch, capsys):
    models = _watch_models(monkeypatch)
    out = tmp_path / "val"
    assert ic.main(_argv(c3, out, "--max-prefix-tokens", "8")) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1
    recs, arr = _records(out), np.load(out / "hidden_dec.npy")
    ids = json.loads((out / "hidden_dec_ids.json").read_text())
    meta = json.loads((out / "hidden_meta.json").read_text())
    assert arr.shape == (5, 1 + len(CODES), c3.hidden) and ids["no_prefix"] is False
    assert ids["sample_id"] == [r["sample_id"] for r in recs] and all(r["prefix"] is not None for r in recs)
    assert meta["n_nonfinite"] == 0 and meta["recon_max_abs_diff_vs_scores"] < 1e-3
    assert not models[0].get_output_embeddings()._forward_pre_hooks
