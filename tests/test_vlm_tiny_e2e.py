"""kw.rt.vlm, kw.infer_val and tools/merge_lora.py end to end on the tiny random model (CPU).

    .venv/bin/python -m pytest tests/test_vlm_tiny_e2e.py -q -m "slow or not slow"

(the fresh-process and merge tests carry the marker `slow`; without -m they are left out)

The tiny model writes nonsense, so what is checked is the machinery: a trained adapter is saved,
loaded in a fresh process, driven through the batched path and post-processed into lines the
organiser's script accepts; batches hold identical grids; generate() returns one item per photo;
the JSON-close rule stops where it should; header probabilities come from the right logits.
Where the answer text matters, the model's logits are overwritten to follow a script, so the real
transformers generate loop runs with the hooks under test.

kw.rt.header belongs to another module. When it is not in the tree yet, a stand-in that follows
contract C9 is installed for this file, and the tests that need it say so in their name.
"""

import functools
import json
import math
import os
import subprocess
import sys
import types

import pytest

from kw import kitcheck, paths, tiny_model
from kw.rt import vlm
from kw.rt.codes import active_codes
from kw.rt.config import RuntimeConfig

TRAIN = paths.DATA / "train_fmt" / "v1" / "train.jsonl"
KIT_IMAGES = paths.KIT_SAMPLE_INPUT / "images"
pytestmark = [
    pytest.mark.skipif(not TRAIN.is_file(), reason="변환된 학습 파일(data/train_fmt/v1/train.jsonl)이 없습니다"),
    pytest.mark.skipif(not (paths.BASELINE_DIR / "base_model" / "tokenizer.json").is_file(),
                       reason="기반 모델의 토크나이저 파일이 없습니다"),
    pytest.mark.skipif(not KIT_IMAGES.is_dir(), reason="키트 예시 사진이 없습니다"),
]

PROMPT = "현장사진의 위험요인을 지정된 JSON 하나로 답한다."
SMALL = ["--max-pixels", str(64 * 32 * 32), "--min-pixels", str(16 * 32 * 32)]
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")


def sh(cmd, **kwargs):
    return subprocess.run([str(c) for c in cmd], cwd=paths.REPO, env=ENV, capture_output=True, text=True,
                          encoding="utf-8", **kwargs)


# ----------------------------------------------------------------------------- header module (C9)

def _standin_header():
    """Contract C9 as written in docs/CONTRACTS.md, for the time kw.rt.header is not in the tree."""
    module = types.ModuleType("kw.rt.header")

    def header_codes(cfg):
        return tuple(active_codes(bool(getattr(cfg, "include_rare_codes", False))))

    def _ids(tokenizer, text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    def yn_token_ids(tokenizer):
        y, n = _ids(tokenizer, " Y"), _ids(tokenizer, " N")
        assert len(y) == 1 and len(n) == 1
        return y[0], n[0]

    def decision_steps(tokenizer, cfg):
        codes = header_codes(cfg)
        yes = _ids(tokenizer, "".join(f"{c}: Y\n" for c in codes))
        no = _ids(tokenizer, "".join(f"{c}: N\n" for c in codes))
        assert len(yes) == len(no)
        return [i for i, (a, b) in enumerate(zip(yes, no)) if a != b]

    def parse_header(text, cfg):
        decided, rest = {}, text
        for code in header_codes(cfg):
            for mark, value in (("Y", True), ("N", False)):
                line = f"{code}: {mark}\n"
                if rest.startswith(line):
                    decided[code], rest = value, rest[len(line):]
                    break
            else:
                return None, text
        return decided, rest

    module.header_codes, module.yn_token_ids = header_codes, yn_token_ids
    module.decision_steps, module.parse_header = decision_steps, parse_header
    return module


@pytest.fixture(scope="module")
def header():
    """The real kw.rt.header when present, else the stand-in (removed again afterwards)."""
    try:
        from kw.rt import header as real
        yield real
        return
    except ImportError:
        pass
    import kw.rt
    standin = _standin_header()
    sys.modules["kw.rt.header"] = standin
    kw.rt.header = standin
    yield standin
    del sys.modules["kw.rt.header"]
    del kw.rt.header


# ----------------------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Train 2 optimizer steps on 4 rows (one epoch) in a separate process; returns the run folder."""
    root = tmp_path_factory.mktemp("vlm_e2e")
    lines = TRAIN.read_text(encoding="utf-8").splitlines()[:4]
    (root / "train4.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    (root / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    model = tiny_model.ensure()
    done = sh([sys.executable, "-m", "kw.train_lora", "--model", model, "--train-file", root / "train4.jsonl",
               "--prompt-file", root / "prompt.txt", "--images", "png", "--out", root / "run", "--epochs", "1",
               "--grad-accum", "2", "--log-file", root / "log.jsonl", *SMALL])
    assert done.returncode == 0, done.stdout + done.stderr
    assert (root / "run" / "epoch-1" / "adapter_model.safetensors").is_file()
    return {"root": root, "model": model, "adapter": root / "run" / "epoch-1", "prompt": root / "prompt.txt",
            "log": root / "log.jsonl"}


def make_cfg(trained, adapter=True, **changes):
    cfg = RuntimeConfig()
    cfg.model_dir = str(trained["model"])
    cfg.adapter_dir = str(trained["adapter"]) if adapter else ""
    cfg.prompt_file = str(trained["prompt"])
    cfg.allow_cpu = True
    for name, value in changes.items():
        setattr(cfg, name, value)
    return cfg


@pytest.fixture(scope="module")
def generator(trained, header):
    """Tiny model + trained adapter at the real pixel range (128..384 visual tokens)."""
    return vlm.load_generator(make_cfg(trained), paths.REPO)


def kit_items():
    return [(path.stem, path) for path in sorted(KIT_IMAGES.glob("*.jpg"))]


def real_items(limit=60):
    """Kit samples plus, when data/val is built, photos of the 200-photo benchmark set."""
    items = kit_items()
    bench = paths.VAL_DIR / "bench200" / "images"
    if bench.is_dir():
        items += [(path.stem, path) for path in sorted(bench.glob("*.jpg"))[:limit]]
    return items


# ----------------------------------------------------------------------------- acceptance: fresh process, kit 3/3

def infer_cmd(trained, out, *extra):
    return [sys.executable, "-m", "kw.infer_val", "--input-dir", paths.KIT_SAMPLE_INPUT, "--limit", "3",
            "--model", trained["model"], "--adapter", trained["adapter"], "--prompt-file", trained["prompt"],
            "--max-new-tokens", "24", "--allow-cpu", "--out", out, "--log-file", trained["log"], *extra]


@pytest.mark.slow
def test_adapter_loads_in_a_fresh_process_and_the_kit_accepts_3_of_3(trained):
    out = trained["root"] / "val"
    done = sh(infer_cmd(trained, out))
    assert done.returncode == 0, done.stdout + done.stderr
    assert "유효 결과 3/3" in done.stdout
    assert sorted(p.name for p in (out / "output").iterdir()) == ["submission.jsonl"]
    verdict = kitcheck.run_kit_script(out / "input", out / "output")           # the organiser's script, unchanged
    assert verdict.all_valid and (verdict.valid, verdict.total) == (3, 3), verdict.stdout
    raw = [json.loads(line) for line in (out / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    ids = [json.loads(line)["image_id"] for line in (out / "input" / "manifest.jsonl").read_text().splitlines()]
    assert sorted(r["image_id"] for r in raw) == sorted(ids) and len(ids) == 3
    for record in raw:
        assert {"text", "header_probs", "n_new_tokens", "hit_cap", "error", "grid", "batch", "batch_size",
                "batch_seconds", "padded", "prompt_tokens"} <= set(record)
        assert record["n_new_tokens"] <= 24 and len(record["grid"]) == 2 and record["padded"] is False
    # the pixel range comes from what the adapter was trained with (kw_train_meta.json): 16..64 visual tokens
    assert all(r["grid"][0] * r["grid"][1] <= 64 for r in raw)
    logged = [json.loads(line) for line in trained["log"].read_text(encoding="utf-8").splitlines()]
    mine = [r for r in logged if r.get("run_dir") == str(out)]
    assert len(mine) == 1 and mine[0]["experiment"] == "expB_infer_val"
    assert mine[0]["scores"]["format_ok"] is True and mine[0]["scores"]["timing"]["n_photos"] == 3

    first = (out / "output" / "submission.jsonl").read_bytes()
    again = sh(infer_cmd(trained, out))                                         # interrupted-run path: nothing left to do
    assert again.returncode == 0 and "건너뛰었습니다" in again.stdout
    assert (out / "output" / "submission.jsonl").read_bytes() == first
    other = sh(infer_cmd(trained, out, "--batch-size", "2"))                    # another setting needs another folder
    assert other.returncode != 0 and "다른 설정" in other.stderr


def test_infer_val_refuses_a_prompt_the_adapter_was_not_trained_with(trained):
    wrong = trained["root"] / "other_prompt.txt"
    wrong.write_text(PROMPT + " 그리고 다른 문장.", encoding="utf-8")
    cmd = infer_cmd(trained, trained["root"] / "val_wrong")
    cmd[cmd.index("--prompt-file") + 1] = wrong
    done = sh(cmd)
    assert done.returncode != 0 and "학습 때" in done.stderr
    assert not (trained["root"] / "val_wrong" / "raw.jsonl").exists()


# ----------------------------------------------------------------------------- plan_batches

def test_plan_batches_only_puts_identical_grids_together(generator):
    """Checked against what the processor really produces for the photos, not against the plan's own arithmetic."""
    items = real_items()
    batches = generator.plan_batches(items, 4)
    assert sorted(i for batch in batches for i, _ in batch) == sorted(i for i, _ in items)   # every photo exactly once
    assert all(1 <= len(batch) <= 4 for batch in batches)
    assert [len(b) for b in batches] == sorted((len(b) for b in batches), reverse=True)      # largest first
    assert batches == generator.plan_batches(items, 4)                                       # deterministic
    merge = generator.processor.image_processor.merge_size
    multi = [batch for batch in batches if len(batch) > 1]
    assert multi, "the sample photos should give at least one batch of several photos"
    for batch in batches:
        inputs = generator.encode([vlm.load_image(path) for _, path in batch])
        grids = {tuple(row) for row in inputs["image_grid_thw"].tolist()}
        assert len(grids) == 1, batch                                                         # one grid per batch
        (_t, rows, cols), = grids
        assert {generator.grid_of(path) for _, path in batch} == {(rows // merge, cols // merge)}
        assert bool((inputs["attention_mask"] == 1).all())                                    # so nothing is padded
        assert inputs["pixel_values"].shape[0] == len(batch) * rows * cols


def test_pooling_leftovers_is_opt_in_and_keeps_every_photo(generator):
    items = real_items()
    grids = [generator.grid_of(path) for _, path in items]
    strict = vlm.plan_grid_batches(items, grids, 4, 0)
    pooled = vlm.plan_grid_batches(items, grids, 4, 3)
    grid_of = dict(zip((i for i, _ in items), grids))
    assert all(len({grid_of[i] for i, _ in batch}) == 1 for batch in strict)
    assert sorted(i for b in pooled for i, _ in b) == sorted(i for i, _ in items)
    n_leftover = sum(len(batch) for batch in strict if len(batch) < 3)     # remainders of fewer than 3 photos
    n_tail = -(-n_leftover // 4)
    assert n_leftover > 0 and len(pooled) == len(strict) - sum(len(b) < 3 for b in strict) + n_tail
    head, tail = pooled[:len(pooled) - n_tail], pooled[len(pooled) - n_tail:]
    assert all(len(batch) >= 3 and len({grid_of[i] for i, _ in batch}) == 1 for batch in head)
    assert sum(len(batch) for batch in tail) == n_leftover       # the pooled (possibly mixed) batches come last
    tokens = [grid_of[i][0] * grid_of[i][1] for batch in tail for i, _ in batch]
    assert tokens == sorted(tokens, reverse=True)                # similar lengths next to each other
    unknown = vlm.plan_grid_batches(["a", "b", "c"], [None, (2, 2), None], 4)
    assert unknown == [["b"], ["a"], ["c"]]                      # unreadable headers: alone, last


def test_grid_from_the_header_equals_the_processor_grid(generator, tmp_path):
    from PIL import Image
    ip = generator.processor.image_processor
    sizes = [(64, 48), (333, 777), (640, 480), (1000, 1000), (2592, 1944), (4000, 300), (97, 1203), (5000, 3000)]
    for index, (width, height) in enumerate(sizes):
        path = tmp_path / f"s{index}.jpg"
        Image.new("RGB", (width, height), (index * 20, 90, 200)).save(path, "JPEG")
        inputs = generator.encode([vlm.load_image(path)])
        _t, rows, cols = inputs["image_grid_thw"][0].tolist()
        assert generator.grid_of(path) == (rows // ip.merge_size, cols // ip.merge_size), (width, height)
        assert 128 <= generator.grid_of(path)[0] * generator.grid_of(path)[1] <= 384 or min(width, height) < 100
    rotated = tmp_path / "rotated.jpg"                            # EXIF orientation 6: stored 800x600, shown 600x800
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (800, 600), (10, 20, 30)).save(rotated, "JPEG", exif=exif)
    assert vlm.image_size(rotated) == (800, 600) and vlm.load_image(rotated).size == (600, 800)
    _t, rows, cols = generator.encode([vlm.load_image(rotated)])["image_grid_thw"][0].tolist()
    assert generator.grid_of(rotated) == (rows // ip.merge_size, cols // ip.merge_size)


# ----------------------------------------------------------------------------- generate: one item per photo

def test_generate_returns_one_item_per_photo_whatever_happens(generator, tmp_path):
    good = kit_items()[:2]
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"\xff\xd8\xff\xe0 this is not a picture")
    batch = [good[0], ("missing", tmp_path / "nowhere.jpg"), ("broken", broken), good[1]]
    outs = generator.generate(batch, 5, None)
    assert len(outs) == 4
    assert outs[0].text is not None and outs[3].text is not None and not outs[0].error
    assert outs[1].text is None and outs[1].error.startswith("image:")
    assert outs[2].text is None and outs[2].error.startswith("image:")
    assert outs[0].n_new_tokens == 5 and outs[0].hit_cap is True     # the random model never closes a JSON object
    only_bad = generator.generate(batch[1:3], 5, None)
    assert len(only_bad) == 2 and all(o.text is None and o.error for o in only_bad)
    no_time = generator.generate(good, 5, 0)
    assert len(no_time) == 2 and all(o.text is None and o.hit_cap and o.error for o in no_time)
    mixed = kit_items()[:5]                                          # different grids in one call: padded, still fine
    assert len({generator.grid_of(path) for _, path in mixed}) > 1
    outs = generator.generate(mixed, 3, None)
    assert len(outs) == 5 and all(o.text is not None for o in outs)
    assert generator.last_stats["padded"] is True and generator.last_batch_info["padding_free"] is False
    assert generator.generate([], 3, None) == []


def test_batch_failures_are_raised_and_single_photo_failures_reported(generator, monkeypatch):
    import torch
    good = kit_items()[:2]

    def boom(*args, **kwargs):
        raise ValueError("synthetic failure")

    def oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (synthetic)")

    monkeypatch.setattr(generator.model, "generate", boom)
    with pytest.raises(RuntimeError, match="ValueError: synthetic failure") as caught:   # several photos: the caller halves the batch
        generator.generate(good, 4, None)
    assert caught.value.__context__ is None and caught.value.__cause__ is None   # the failed call's frames are not kept alive
    single = generator.generate(good[:1], 4, None)
    assert len(single) == 1 and single[0].text is None and "synthetic failure" in single[0].error
    monkeypatch.setattr(generator.model, "generate", oom)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="out of memory") as caught:   # out of memory is always raised
        generator.generate(good[:1], 4, None)
    assert caught.value.__context__ is None
    frames = []
    trace = caught.value.__traceback__
    while trace is not None:
        frames.append(trace.tb_frame.f_code.co_name)
        trace = trace.tb_next
    assert "_generate" not in frames and "oom" not in frames     # only the caller-side frames remain


def test_plain_runtime_error_saying_out_of_memory_reaches_the_runner_as_memory(generator, monkeypatch):
    """Gate B: out of memory raised as a plain RuntimeError (not torch's class), as on another team's server.
    For several photos kw.rt.vlm raises it on with the message, which the runner reads as a memory shortage
    (it halves the batch and cuts later ones). One photo cannot be split: its output carries the error."""
    from kw.rt import runner
    good = kit_items()[:2]

    def plain_oom(*args, **kwargs):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 22.03 GiB total capacity)")

    monkeypatch.setattr(generator.model, "generate", plain_oom)
    with pytest.raises(RuntimeError, match="RuntimeError: CUDA out of memory") as caught:
        generator.generate(good, 4, None)
    assert runner.is_memory_error(caught.value) and caught.value.__context__ is None
    single = generator.generate(good[:1], 4, None)
    assert len(single) == 1 and single[0].text is None and "CUDA out of memory" in single[0].error


# ----------------------------------------------------------------------------- the JSON-close rule

def test_json_close_tracker_on_text():
    def closes_after(pieces):
        tracker = vlm.JsonCloseTracker()
        for index, piece in enumerate(pieces):
            if tracker.feed(piece):
                return index
        return None

    assert closes_after(['{"a":1}']) == 0
    assert closes_after(['{"a":', '{"b":[1,2]}', ',"c":"x"', '}', ' tail']) == 3
    assert closes_after(['{"a":"} not yet {"', '}']) == 1                      # braces inside a string
    assert closes_after(['{"a":"quote \\" and } brace"', '}']) == 1            # escaped quote keeps the string open
    assert closes_after(['{"a":"ends with backslash \\\\"', '}']) == 1         # escaped backslash closes it
    assert closes_after(['fall_height: N\n', 'other: Y\n', '{"s":"h"', '}']) == 3   # header lines are skipped
    assert closes_after(['```json\n', '{"a":1}', '\n```']) == 1
    assert closes_after(['{"a":[{"b":1},{"c":2}]', ',"d":"e"']) is None        # never closes
    assert closes_after(['} stray', ' text only']) is None
    assert closes_after(['{"a":"��"', '}']) == 1                      # a split multi-byte character


def test_stop_rule_on_token_sequences_with_and_without_header(generator, header):
    tok = generator.tokenizer
    ids = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    cfg = RuntimeConfig()
    body = '{"scene_state":"hazard","hazards":[{"code":"slip_trip","evidence":"바닥의 { 케이블 } 과 \\"물기\\"","prevention":"정리한다.","likelihood_score":3,"severity_score":2}],"scene_note":"통로"}'
    head = "".join(f"{code}: {'Y' if code == 'slip_trip' else 'N'}\n" for code in header.header_codes(cfg))
    tail = ids("\n\n덧붙이는 말 {") + [im_end]

    def cut(tokens):
        (n, reason), = vlm.stop_lengths([tokens], generator._piece, generator.eos_ids)
        return n, reason, tok.decode(tokens[:n], skip_special_tokens=True)

    n, reason, text = cut(ids(body) + tail)                       # no header
    assert (n, reason, text) == (len(ids(body)), "json", body) and json.loads(text)["scene_state"] == "hazard"
    n, reason, text = cut(ids(head + body) + tail)                # C9 header first
    assert (n, reason, text) == (len(ids(head + body)), "json", head + body)
    decided, rest = header.parse_header(text, cfg)
    assert decided["slip_trip"] is True and sum(decided.values()) == 1 and json.loads(rest)["hazards"][0]["code"] == "slip_trip"
    n, reason, text = cut(ids(body) + [im_end] + ids("more"))     # the model's own end-of-turn right after the object
    assert (n, reason) == (len(ids(body)), "json")
    n, reason, text = cut(ids(head) + [im_end] + ids(body))       # end-of-turn before any object
    assert (n, reason, text) == (len(ids(head)) + 1, "eos", head)
    n, reason, text = cut(ids('{"scene_state":"hazard","hazards":[{"code":"oth'))   # cut off by the token cap
    assert reason == "" and n == len(ids('{"scene_state":"hazard","hazards":[{"code":"oth'))
    rows = [ids(body) + tail, ids("no json here"), ids(head + body)]
    assert [r for _n, r in vlm.stop_lengths(rows, generator._piece, generator.eos_ids)] == ["json", "", "json"]


def test_stop_rule_never_shortens_a_training_target(generator):
    """Every training answer is one JSON object: the rule must stop exactly at its last token."""
    tok = generator.tokenizer
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    targets = [json.loads(line)["target"] for line in TRAIN.read_text(encoding="utf-8").splitlines()[:200]]
    rows = [tok(target, add_special_tokens=False)["input_ids"] + [im_end, 198] for target in targets]
    for target, row, (n, reason) in zip(targets, rows, vlm.stop_lengths(rows, generator._piece, generator.eos_ids)):
        assert reason == "json" and n == len(row) - 2
        assert tok.decode(row[:n], skip_special_tokens=True) == target


# ----------------------------------------------------------------------------- scripted generation

class scripted:
    """Make the model emit given token sequences: every forward pass gets its last-position logits overwritten.

    scripts[i] is the token list of sequence i; after it ends a filler token follows. yn[i] maps a
    generated-token index to the (Y logit, N logit) to plant there, for the header-probability check.
    The model's own generate loop, stopping criteria and logits processors all run as usual.
    """

    def __init__(self, generator, scripts, filler, yn=None, yn_ids=None):
        model = generator.model
        self.core = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.scripts, self.filler, self.yn, self.yn_ids = scripts, filler, yn or {}, yn_ids
        self.calls = 0

    def __enter__(self):
        original = self.core.forward

        @functools.wraps(original)
        def forward(*args, **kwargs):
            out = original(*args, **kwargs)
            step, self.calls = self.calls, self.calls + 1
            out.logits[:, -1, :] = -50.0
            for row, script in enumerate(self.scripts):
                out.logits[row, -1, script[step] if step < len(script) else self.filler] = 50.0
                if step in self.yn.get(row, {}):
                    y, n = self.yn[row][step]
                    out.logits[row, -1, self.yn_ids[0]], out.logits[row, -1, self.yn_ids[1]] = 60.0 + y, 60.0 + n
            return out

        self.core.forward = forward
        return self

    def __exit__(self, *exc):
        del self.core.forward


def same_photo(n):
    path = kit_items()[0][1]
    return [(f"photo{k}", path) for k in range(n)]


def test_generation_stops_per_sequence_and_reads_header_probabilities(generator, header):
    tok = generator.tokenizer
    cfg = generator.cfg
    ids = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    codes = header.header_codes(cfg)
    assert generator.header is not None and generator.header.codes == tuple(codes)
    steps, (y_id, n_id) = header.decision_steps(tok, cfg), header.yn_token_ids(tok)
    positive = {"slip_trip", "other"}
    head = "".join(f"{code}: {'Y' if code in positive else 'N'}\n" for code in codes)
    long_body = '{"scene_state":"hazard","hazards":[{"code":"slip_trip","evidence":"바닥에 케이블이 있다.","prevention":"정리한다.","likelihood_score":3,"severity_score":2}],"scene_note":"통로"}'
    short_body = '{"scene_state":"no_visible_hazard","hazards":[],"scene_note":"정리된 통로"}'
    scripts = [ids(head + long_body), ids(short_body), ids("닫히지 않는 글 "), ids("짧은 답") + [tok.convert_tokens_to_ids("<|im_end|>")]]
    planted = {step: ((2.0, -1.0) if code in positive else (-0.5, 1.5)) for step, code in zip(steps, codes)}
    for step, code in zip(steps, codes):                          # the scripted header really has its Y/N at these steps
        assert scripts[0][step] == (y_id if code in positive else n_id)
    cap = len(scripts[0]) + 6
    with scripted(generator, scripts, ids("가")[0], yn={0: planted}, yn_ids=(y_id, n_id)):
        outs = generator.generate(same_photo(4), cap, None)
    assert len(outs) == 4 and generator.last_stats["padded"] is False
    assert generator.last_stats["stop"] == ["json", "json", "", "eos"]

    with_header, plain, runaway, ended = outs
    assert with_header.text == head + long_body and with_header.n_new_tokens == len(scripts[0]) and not with_header.hit_cap
    assert list(with_header.header_probs) == list(codes)                                   # the right keys, in order
    for code in codes:
        y, n = (2.0, -1.0) if code in positive else (-0.5, 1.5)
        assert with_header.header_probs[code] == pytest.approx(1 / (1 + math.exp(-(y - n))), abs=1e-5)
    assert plain.text == short_body and plain.n_new_tokens == len(scripts[1]) and not plain.hit_cap
    assert plain.header_probs is None                              # no header in the text, so no probabilities
    assert runaway.hit_cap and runaway.n_new_tokens == cap and runaway.header_probs is None
    assert ended.text == "짧은 답" and ended.n_new_tokens == len(scripts[3]) and not ended.hit_cap
    assert generator.last_stats["steps"] == cap                    # the batch ran until its longest sequence hit the cap

    with scripted(generator, scripts[:2], ids("가")[0], yn={0: planted}, yn_ids=(y_id, n_id)):
        outs = generator.generate(same_photo(2), cap, None)
    assert generator.last_stats["steps"] == len(scripts[0])        # both closed: decoding ended without reaching the cap
    assert [o.hit_cap for o in outs] == [False, False]


def test_without_the_header_module_probabilities_are_none(generator, header, monkeypatch):
    tok = generator.tokenizer
    ids = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    head = "".join(f"{code}: N\n" for code in header.header_codes(generator.cfg))
    body = '{"scene_state":"no_visible_hazard","hazards":[],"scene_note":"통로"}'
    monkeypatch.setattr(generator, "header", None)                 # what load_generator leaves when the import fails
    with scripted(generator, [ids(head + body)], ids("가")[0]):
        out, = generator.generate(same_photo(1), 200, None)
    assert out.text == head + body and out.header_probs is None and not out.hit_cap
    import kw.rt
    monkeypatch.delattr(kw.rt, "header", raising=False)
    monkeypatch.setitem(sys.modules, "kw.rt.header", None)         # an import that fails
    notes = []
    assert vlm.header_plan(tok, generator.cfg, notes) is None and notes == ["kw.rt.header is not available"]
    broken = types.ModuleType("kw.rt.header")                      # a header module that cannot lay out this tokenizer
    broken.header_codes = lambda cfg: ("fall_height",)
    broken.decision_steps = lambda tokenizer, cfg: 1 / 0
    monkeypatch.setitem(sys.modules, "kw.rt.header", broken)
    notes = []
    assert vlm.header_plan(tok, generator.cfg, notes) is None and "ZeroDivisionError" in notes[0]


def test_max_time_ends_the_batch_early(generator):
    tok = generator.tokenizer
    filler = tok("가", add_special_tokens=False)["input_ids"][0]
    with scripted(generator, [[filler] * 5000] * 2, filler):
        outs = generator.generate(same_photo(2), 5000, 0.2)
    assert len(outs) == 2 and all(o.hit_cap and o.text for o in outs)
    assert all(0 < o.n_new_tokens < 5000 for o in outs)
    assert generator.last_stats["seconds"] < 5


# ----------------------------------------------------------------------------- loading

def test_load_generator_guards(trained, tmp_path):
    import torch
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="allow_cpu"):
            vlm.load_generator(make_cfg(trained, allow_cpu=False), paths.REPO)
        big = tmp_path / "big_model"
        big.mkdir()
        with open(big / "model.safetensors", "wb") as handle:     # sparse: no disk is used
            handle.truncate(3 * 2 ** 30)
        with pytest.raises(RuntimeError, match="너무 큽니다"):
            vlm.load_model(big, allow_cpu=True)
    with pytest.raises(FileNotFoundError):
        vlm.load_generator(make_cfg(trained, adapter_dir=str(tmp_path / "no_adapter")), paths.REPO)
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_generator_settings_follow_the_baseline(generator, trained):
    assert generator.tokenizer.padding_side == "left"
    assert generator.processor.image_processor.size == {"shortest_edge": 128 * 32 * 32, "longest_edge": 384 * 32 * 32}
    config = generator.model.generation_config
    assert config.do_sample is False and config.temperature is None and config.top_p is None and config.top_k is None
    assert not generator.model.training
    assert generator.prefix.endswith("<|im_start|>assistant\n") and PROMPT in generator.prefix
    assert generator.user_text == vlm.USER_TEXT == generator.train_meta["user_text"]
    assert generator.prefix.count("<|image_pad|>") == 1


def test_no_network_call_while_loading_and_generating(trained, tmp_path):
    pytest.importorskip("kw.rt.offline", reason="kw.rt.offline 이 아직 없습니다")
    code = """
import json, sys
from pathlib import Path
from kw.rt import offline
offline.apply(sys.argv[1]); offline.block_network()
from kw.rt.config import RuntimeConfig
from kw.rt import vlm
cfg = RuntimeConfig()
cfg.model_dir, cfg.adapter_dir, cfg.prompt_file, cfg.allow_cpu = sys.argv[2], sys.argv[3], sys.argv[4], True
generator = vlm.load_generator(cfg, ".")
outs = generator.generate([("a", Path(sys.argv[5]))], 4, None)
print("RESULT " + json.dumps({"n": len(outs), "text": outs[0].text is not None, "blocked": offline.blocked_calls()}))
"""
    done = sh([sys.executable, "-c", code, tmp_path, trained["model"], trained["adapter"], trained["prompt"],
               kit_items()[0][1]])
    assert done.returncode == 0, done.stdout + done.stderr
    result = json.loads(next(line for line in done.stdout.splitlines() if line.startswith("RESULT "))[7:])
    assert result["n"] == 1 and result["text"] is True
    reaching_out = [event for event, _detail in result["blocked"]
                    if event in ("socket.connect", "socket.sendto", "socket.sendmsg", "http.client.connect", "urllib.Request")
                    or event.startswith("socket.get")]
    assert reaching_out == [], result["blocked"]                   # no lookup, connection or request was attempted


# ----------------------------------------------------------------------------- merged model

@pytest.mark.slow
def test_merged_model_reproduces_the_adapter_logits(trained):
    import torch
    from safetensors import safe_open
    merged32, merged16 = trained["root"] / "merged_fp32", trained["root"] / "merged_bf16"
    for out, dtype in ((merged32, "fp32"), (merged16, "bf16")):
        done = sh([sys.executable, "tools/merge_lora.py", "--model", trained["model"], "--adapter", trained["adapter"],
                   "--out", out, "--dtype", dtype])
        assert done.returncode == 0, done.stdout + done.stderr
    again = sh([sys.executable, "tools/merge_lora.py", "--model", trained["model"], "--adapter", trained["adapter"],
                "--out", merged32, "--dtype", "fp32"])
    assert again.returncode != 0 and "비어 있지 않습니다" in again.stderr      # never writes into a used folder

    pixels = dict(min_pixels=16 * 32 * 32, max_pixels=64 * 32 * 32, allow_cpu=True)
    with_adapter, processor = vlm.load_model(trained["model"], trained["adapter"], **pixels)
    base, _ = vlm.load_model(trained["model"], None, **pixels)
    exact, _ = vlm.load_model(merged32, None, **pixels)
    rounded, _ = vlm.load_model(merged16, None, **pixels)
    inputs = processor(text=[vlm.build_prefix(processor, PROMPT)] * 2,
                       images=[vlm.load_image(path) for _, path in kit_items()[:2]], padding=True, return_tensors="pt")
    with torch.no_grad():
        want, plain, got, got16 = (model.eval()(**inputs).logits for model in (with_adapter, base, exact, rounded))
    effect = float((want - plain).abs().max())
    assert effect > 1e-3                                              # the adapter does something
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-5)            # fp32 merge = adapter model
    assert float((got - want).abs().max()) < effect / 1000
    assert float((got16 - want).abs().max()) < effect                 # bf16 rounding stays below the adapter's effect
    with safe_open(str(merged16 / "model.safetensors"), "pt") as handle:
        assert {str(handle.get_tensor(key).dtype) for key in handle.keys()} == {"torch.bfloat16"}
    assert not list(merged16.glob("adapter*"))
    info = json.loads((merged16 / "merge_info.json").read_text(encoding="utf-8"))
    assert info["merged_modules"] == 21 and info["scale"] == 2.0     # 3 layers x 7 projections, alpha / r = 32 / 16
    shipped = vlm.load_generator(make_cfg(trained, adapter=False, model_dir=str(merged32)), paths.REPO)   # no peft needed
    assert shipped.train_meta["user_text"] == vlm.USER_TEXT and not hasattr(shipped.model, "peft_config")
    outs = shipped.generate(kit_items()[:1], 3, None)
    assert len(outs) == 1 and outs[0].text is not None
