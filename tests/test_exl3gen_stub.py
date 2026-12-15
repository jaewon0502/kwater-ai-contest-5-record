"""big/exl3gen.py (the 27B ExLlamaV3 runner) on a CPU stub of exllamav3 1.6.7: queue, failure paths, kernel-choice
files and two-process identity, without a GPU or model weights.

The stub (tests/exl3stub/exllamav3/_engine.py) copies the 1.6.7 queue semantics and per-process kernel choices
from the wheel's source and names the lines it copies; test_engine_source_contract checks those lines against
the wheel when it is on disk (EXL3_WHEEL, default dist/zip27/submission/wheelhouse/exllamav3-1.6.7-*.whl).

Which exl3gen.py runs: the repository's, or EXL3GEN_FILE=/path/to/exl3gen.py (likewise ASSEMBLE27_FILE for
big/assemble27.py). Tests that show a defect of the file under test are xfail, with the fix named in the
reason; the condition is read from the file itself (strict: the test must fail while the condition holds),
or the mark is non-strict where only behaviour can tell (XPASS = fixed).

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider --basetemp=<scratch>/pt tests/test_exl3gen_stub.py -rxX
"""

import glob
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import exl3_harness as H
from kw.rt import header as kh
from kw.rt import vlm as kvlm

THRESHOLDS = [H.SHIPPED_THRESHOLDS[c] for c in kh.header_codes(None)]
ROBUST = (-3.0, -2.0, 1.0, 2.0)       # header logits far from every threshold logit (-1.0 .. -0.09)


def robust_z(i):
    return [ROBUST[(i * 7 + k * 3) % 4] for k in range(8)]


# What the file under test has (read once, without the stub)
with H.kept_exl3gen():
    TARGET = H.load_exl3gen()
TARGET_SOURCE = inspect.getsource(TARGET)
HAS_QUEUE_FIX = "clear_queue()" in TARGET_SOURCE         # generate() or a helper it calls empties the queue
HAS_ERROR_RESULTS = '"error"' in TARGET_SOURCE and 'r.get("stage") == "error"' in TARGET_SOURCE
HAS_TUNE = "tune_cache" in TARGET.DEFAULTS
HAS_PIN = "hgemm_f16acc" in TARGET.DEFAULTS
HAS_AUTO = hasattr(TARGET, "build_tune_cache")
# After a failed clear_queue the file caps the batch at the cache's free recurrent slots (reads cache.free_list)
HAS_SLOT_GUARD = "free_list" in TARGET_SOURCE


# ----------------------------------------------------------------------------------------------
# Fixtures


@pytest.fixture
def stub(tmp_path, monkeypatch):
    """The stub on sys.path, a fresh world and process, an L4 as device, fresh HOME / TMPDIR, and the
    environment restored afterwards (exl3gen writes os.environ directly)."""
    saved_env = dict(os.environ)
    kept = H.kept_exl3gen().__enter__()
    monkeypatch.syspath_prepend(str(H.STUB))
    for name in [n for n in sys.modules if n == "exllamav3" or n.startswith("exllamav3.")]:
        monkeypatch.delitem(sys.modules, name)
    engine = importlib.import_module("exllamav3._engine")
    engine.reset(seed=1)
    import torch
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index=0: H.device(engine.WORLD.sms))
    for name in list(os.environ):
        if name.startswith(("EXLLAMAV3_", "EXL3_", "KW_EXL3_", "KW_", "TRITON_")) or name in ("XDG_CACHE_HOME",):
            del os.environ[name]
    base = tmp_path / "proc0"
    (base / "home").mkdir(parents=True)
    (base / "tmp").mkdir()
    os.environ["HOME"], os.environ["TMPDIR"] = str(base / "home"), str(base / "tmp")
    yield engine
    os.environ.clear()
    os.environ.update(saved_env)
    kept.__exit__(None, None, None)


class Proc:
    """New processes for one test: environment back to the test's start, fresh TMPDIR (and HOME unless kept),
    fresh stub statics with their own timing noise, fresh exl3gen module."""

    def __init__(self, engine, tmp_path):
        self.engine, self.tmp_path = engine, tmp_path
        self.env = dict(os.environ)
        self.count = 0

    def start(self, seed, home=None, path=None):
        self.count += 1
        os.environ.clear()
        os.environ.update(self.env)
        folder = self.tmp_path / f"proc{self.count}"
        (folder / "tmp").mkdir(parents=True)
        os.environ["TMPDIR"] = str(folder / "tmp")
        if home is None:
            (folder / "home").mkdir()
            home = folder / "home"
        os.environ["HOME"] = str(home)
        self.engine.new_process(seed)
        return H.load_exl3gen(path)


@pytest.fixture
def proc(stub, tmp_path):
    return Proc(stub, tmp_path)


def build(module, root):
    return module.load_generator(H.cfg_for(root), root)


def answer(gen, items, max_new_tokens=600, max_time=None):
    return gen.generate(list(items), max_new_tokens, max_time)


def expected_text(out, body=H.BODY):
    """This photo's header (decided from its own header_probs and the thresholds) and the script body."""
    codes = kh.header_codes(None)
    yes = [c for c, t in zip(codes, THRESHOLDS) if out.header_probs[c] >= t]
    return kh.build_header(yes) + body


def assert_own_text(outs, skip=(), body=H.BODY):
    for index, out in enumerate(outs):
        if index in skip:
            continue
        assert out.error == "", (index, out.error)
        assert out.header_probs is not None, index
        assert out.text == expected_text(out, body), (index, out.text)


# ----------------------------------------------------------------------------------------------
# Engine fidelity: the facts the stub relies on, read from the real wheel (skips when it is not on disk)


def _wheel():
    named = os.environ.get("EXL3_WHEEL")
    if named:
        return Path(named)
    found = sorted(glob.glob(str(H.REPO / "dist" / "zip27" / "submission" / "wheelhouse" / "exllamav3-1.6.7-*.whl")))
    return Path(found[0]) if found else None


def test_engine_source_contract():
    """The 1.6.7 lines the stub copies are still there: a job is dropped (stage "error", no identifier) only at
    allocation, in prefill or in the multi-GPU prefill pipeline; prefill() of a job whose prompt is in does
    nothing; one GPU has no pipeline; the tune record layout; hgemm_f16acc_status runs the same decision."""
    wheel = _wheel()
    if wheel is None or not wheel.is_file():
        pytest.skip("exllamav3 1.6.7 wheel not on disk (EXL3_WHEEL)")
    with zipfile.ZipFile(wheel) as archive:
        read = lambda name: archive.read(name).decode("utf-8")
        generator = read("exllamav3/generator/generator.py")
        job = read("exllamav3/generator/job.py")
        pipeline = read("exllamav3/model/prefill_pipeline.py")
        autotune = read("exllamav3/exllamav3_ext/quant/coop_autotune.cu")
        f16acc = read("exllamav3/exllamav3_ext/hgemm_f16acc.cu")
    calls = [line.strip() for line in generator.splitlines() if "self.reap_failed_job(" in line]
    assert calls == ["self.reap_failed_job(job, e, results)", "self.reap_failed_job(job, error, results)",
                     "self.reap_failed_job(job, e, results)"], calls
    reap = generator[generator.index("def reap_failed_job"):generator.index("def iterate_start_jobs")]
    assert '"stage": "error"' in reap and "identifier" not in reap.split("results.append")[1]
    iterate = generator[generator.index("def iterate(self)"):generator.index("def close(self)")]
    assert "job.prefill(results, chunk_size)" in iterate and "self.iterate_gen(results, draft_tokens)" in iterate
    gen_body = generator[generator.index("def iterate_gen"):generator.index("def iterate_gen") + 20000]
    assert "reap_failed_job" not in gen_body.split("\n    def ")[0]          # decode step: nothing caught
    prefill = job[job.index("def prefill(self, results"):job.index("def update_draft_from_prefill")]
    assert "if seq.prefill_complete:\n                continue" in prefill
    assert "if len(stages) < 2:\n            return None" in pipeline
    record = autotune[autotune.index("struct DiskCacheRecordV1"):autotune.index("std::map<uint64_t, CoopAutotuneLaunch>")]
    assert [l.strip() for l in record.splitlines()[2:9]] == ["uint64_t hash;", "int32_t tag;", "int32_t block_dim;",
                                                              "int32_t num_sms;", "int32_t concurrency;",
                                                              "uint32_t reserved0;", "uint32_t reserved1;"]
    assert "for (int num_sms = min_num_sms; num_sms <= base.max_num_sms * 85 / 100; num_sms += 2)" in autotune
    assert "return f16acc::enabled(device) ? 1 : 0;" in f16acc
    assert 'std::getenv("EXL3_HGEMM_F16ACC")' in f16acc


def _real_l4_file():
    named = os.environ.get("EXL3TEST_REAL_TUNE")
    path = Path(named) if named else H.REPO / "tests" / "fixtures" / "tune27" / "l4_P1.bin"
    return path if path.is_file() else None


def _read_records(data):
    """{key: (tag, block_dim, grid, concurrency)} as coop_autotune.cu:129-170 loads it."""
    import struct
    out, offset = {}, 16
    while offset + 32 <= len(data):
        chunk = data[offset:offset + 32]
        if chunk[:8] == b"EX3ATUNE":
            offset += 16
            continue
        key, tag, block, grid, conc = struct.unpack("<Qiiii", chunk[:24])
        out[key] = (tag, block, grid, conc)
        offset += 32
    return out


def test_stub_keys_and_acceptance_match_a_file_written_by_an_l4():
    """The stub's key formula and acceptance rule against a tune file the real engine wrote on a Colab L4 (det27
    P1, tests/fixtures/tune27/l4_P1.bin on big-exl3 a56a9b9, or EXL3TEST_REAL_TUNE): every record is labelled by
    gemm_key(device 0, cc class 3, 58 SMs, codebook mul1) over the 27B shapes, and every record passes the stub's
    acceptance rule. Also shows that a real L4 file holds several grid widths at record offset 16."""
    path = _real_l4_file()
    if path is None:
        pytest.skip("no tune file written by a real L4 (EXL3TEST_REAL_TUNE)")
    sys.path.insert(0, str(H.STUB))
    try:
        from exllamav3 import _engine as engine
    finally:
        sys.path.remove(str(H.STUB))
    real = _read_records(path.read_bytes())
    shapes = {(a * 16, b * 16, c // 16, int(c % 16 != 0)) for a, b, c in H.TRELLIS_SHAPES.values()}
    label = {engine.gemm_key(m, k, n, K, c32, 0, 3, 58, 2, hk): (k, n, K, hk, m)
             for (k, n, K, hk) in shapes for m in (2, 4, 8, 16, 32, 48, 64) for c32 in (0, 1)}
    assert real and set(real) <= set(label)
    for key, (tag, block, grid, conc) in real.items():
        k, n, K, hk, m = label[key]
        assert any(t == tag and b == block and 1 <= grid <= mx and conc == 1
                   for t, b, mx, _ in engine._candidates(m, k, n, K, hk, 58)), (label[key], tag, block, grid)
    assert len({grid for _, _, grid, _ in real.values()}) > 1


@pytest.mark.skipif(not HAS_AUTO, reason="file under test has no tune_cache 'auto' (C1)")
def test_auto_file_holds_every_key_of_the_real_l4_file(stub, tmp_path):
    """C1's start-up file (built here for a 58-SM L4) contains every key the real L4 wrote (det27 P1)."""
    path = _real_l4_file()
    if path is None:
        pytest.skip("no tune file written by a real L4 (EXL3TEST_REAL_TUNE)")
    import torch
    module = H.load_exl3gen()
    model = H.write_model(tmp_path / "model")
    built = tmp_path / "auto.bin"
    module.build_tune_cache(model, str(built), torch)
    assert set(_read_records(path.read_bytes())) <= set(_read_records(built.read_bytes()))


# ----------------------------------------------------------------------------------------------
# Normal path


def test_normal_call_answers_every_photo_with_its_own_text(stub, tmp_path):
    stub.WORLD.scripts = H.scripts(50, robust_z)
    root = H.write_root(tmp_path / "root")
    items = H.write_photos(tmp_path / "photos", 50)
    gen = build(H.load_exl3gen(), root)
    outs = answer(gen, items)
    assert_own_text(outs)
    assert gen.last_stats["stop_reasons"] == {"json": 50}
    assert gen.generator.num_remaining_jobs() == 0
    assert all(stub.WORLD.enqueued[i] == 1 for i in range(50))


def test_header_follows_thresholds_cell_by_cell(stub, tmp_path):
    """Forced header (C9): " Y" exactly when P(Y) >= the code's threshold, P(Y) read at the decision step."""
    stub.WORLD.scripts = H.scripts(30, lambda i: [((i * 5 + k * 7) % 13 - 6) * 0.3 for k in range(8)])
    root = H.write_root(tmp_path / "root")
    outs = answer(build(H.load_exl3gen(), root), H.write_photos(tmp_path / "photos", 30))
    for out in outs:
        decided, _ = kh.parse_header(out.text)
        for code, threshold in zip(kh.header_codes(None), THRESHOLDS):
            assert decided[code] == (out.header_probs[code] >= threshold)


def test_empty_answer_after_header_keeps_header(stub, tmp_path):
    """A model that ends right after the forced header: the header (and its codes) stays, no error."""
    stub.WORLD.scripts = H.scripts(8, robust_z, body="")
    root = H.write_root(tmp_path / "root")
    outs = answer(build(H.load_exl3gen(), root), H.write_photos(tmp_path / "photos", 8))
    assert_own_text(outs, body="")
    assert all(not o.hit_cap for o in outs)


def test_token_cap_marks_hit_cap(stub, tmp_path):
    engine = stub
    engine.WORLD.scripts = {i: engine.Script(robust_z(i), H.BODY[:-1] + ',"x":"' + "a" * 400, stop=False)
                            for i in range(6)}
    root = H.write_root(tmp_path / "root")
    gen = build(H.load_exl3gen(), root)
    outs = answer(gen, H.write_photos(tmp_path / "photos", 6), max_new_tokens=120)
    assert all(o.hit_cap and o.n_new_tokens == 120 and o.header_probs is not None for o in outs)
    assert gen.generator.num_remaining_jobs() == 0


def test_unreadable_photo_is_reported_and_others_answered(stub, tmp_path):
    stub.WORLD.scripts = H.scripts(10, robust_z)
    root = H.write_root(tmp_path / "root")
    items = H.write_photos(tmp_path / "photos", 10)
    items[3][1].write_bytes(b"not a picture")
    outs = answer(build(H.load_exl3gen(), root), items)
    assert outs[3].text is None and outs[3].error.startswith("image:")
    assert_own_text(outs, skip={3})


def test_vision_failure_is_reported_and_others_answered(stub, tmp_path):
    stub.WORLD.scripts = H.scripts(10, robust_z)
    stub.WORLD.faults = [{"kind": "vision", "photo": 4, "error": "vision tower failed"}]
    root = H.write_root(tmp_path / "root")
    outs = answer(build(H.load_exl3gen(), root), H.write_photos(tmp_path / "photos", 10))
    assert outs[4].text is None and "vision tower failed" in outs[4].error
    assert_own_text(outs, skip={4})


# ----------------------------------------------------------------------------------------------
# A generate() call that raises (the engine's decode step raised), then the runner's retry


@pytest.mark.xfail(not HAS_QUEUE_FIX, strict=True,
                   reason="queue fix part (1) (rtbug/verify/1_risk/fix_exl3gen_parts12.diff): clear_queue when "
                          "generate raises; without it the raised call's jobs stay queued with identifiers 0..n-1")
@pytest.mark.parametrize("where", ["iterate", "logits"])
def test_retry_after_a_raising_call_gets_its_own_text(stub, tmp_path, where):
    """Call 1 (50 photos) raises mid-way, as iterate() does on CUDA OOM or non-finite logits; the runner then
    retries photos 0..24 and 25..49. Every retried photo must carry its own text, and the queue must be
    empty after each call."""
    stub.WORLD.scripts = H.scripts(50, robust_z)
    fault = ({"kind": "iterate", "iteration": 40, "error": "CUDA out of memory. Tried to allocate 2.00 GiB", "times": 1}
             if where == "iterate" else {"kind": "logits", "photo": 9, "at_token": 20, "times": 1,
                                         "error": "Job 9 produced non-finite logits"})
    stub.WORLD.faults = [fault]
    root = H.write_root(tmp_path / "root")
    items = H.write_photos(tmp_path / "photos", 50)
    gen = build(H.load_exl3gen(), root)
    with pytest.raises(RuntimeError):
        answer(gen, items)
    assert gen.generator.num_remaining_jobs() == 0
    first, second = answer(gen, items[:25]), answer(gen, items[25:])
    assert_own_text(first)
    assert_own_text(second)


@pytest.mark.xfail(not HAS_SLOT_GUARD, strict=True,
                   reason="a56a9b9's fallback empties the engine lists when clear_queue raises, but the job whose "
                          "deallocation raised and every active job after it keep their recurrent slot (the cache has "
                          "max_batch_size of them, cache.py:171). Starting checks only the active count, so every job "
                          "started past the free slots is dropped at allocation ('no available slots'), in every "
                          "later call. Fix: free the remaining jobs one by one and cap max_batch_size at the free "
                          "slots (exl3_review/recommended_exl3gen.diff)")
@pytest.mark.parametrize("failing", ["first_active", "last_active", "first_active_always"])
def test_after_clear_queue_itself_failed_later_calls_answer_every_photo(stub, tmp_path, failing):
    """A call raises (CUDA OOM at iteration 40), then clear_queue raises while freeing one job (first active job:
    16 jobs keep their slots under a56a9b9; last active job: one; "always": that job's deallocation raises every
    time, so even a retry cannot free its slot). The next calls must still answer every photo with its own text."""
    photo = 15 if failing == "last_active" else 0
    stub.WORLD.scripts = H.scripts(80, robust_z)
    stub.WORLD.faults = [{"kind": "iterate", "iteration": 40, "error": "CUDA out of memory", "times": 1},
                         {"kind": "deallocate", "photo": photo, "attempts": {1},            # that photo's first job only
                          "times": None if failing.endswith("always") else 1, "error": "illegal state"}]
    root = H.write_root(tmp_path / "root")
    items = H.write_photos(tmp_path / "photos", 80)
    gen = build(H.load_exl3gen(), root)
    with pytest.raises(RuntimeError):
        answer(gen, items[:50])
    assert gen.generator.num_remaining_jobs() == 0           # no stale job (the a56a9b9 fallback does this)
    later = answer(gen, items[:25]) + answer(gen, items[25:50]) + answer(gen, items[50:])
    dropped = [i for i, o in enumerate(later) if o.error]
    assert not dropped, f"{len(dropped)} of {len(later)} photos dropped: {later[dropped[0]].error}"
    assert_own_text(later)


@pytest.mark.xfail(not HAS_SLOT_GUARD, strict=False,
                   reason="a56a9b9 only appends a note when clear_queue raises; the runner prints the notes once, "
                          "before the first call, so the failure leaves no stdout line (stats go to $TMPDIR)")
def test_a_failed_clear_queue_is_visible_on_stdout(stub, tmp_path, capsys):
    stub.WORLD.scripts = H.scripts(50, robust_z)
    stub.WORLD.faults = [{"kind": "iterate", "iteration": 40, "error": "CUDA out of memory", "times": 1},
                         {"kind": "deallocate", "photo": 3, "times": 1, "error": "illegal state"}]
    root = H.write_root(tmp_path / "root")
    gen = build(H.load_exl3gen(), root)
    capsys.readouterr()
    with pytest.raises(RuntimeError):
        answer(gen, H.write_photos(tmp_path / "photos", 50))
    assert capsys.readouterr().out.strip()


# ----------------------------------------------------------------------------------------------
# A job the engine drops by itself (reap_failed_job: stage "error", no identifier)


@pytest.mark.parametrize("kind", ["allocate", "prefill"])
def test_dropped_job_loses_only_that_photo(stub, tmp_path, kind):
    stub.WORLD.scripts = H.scripts(20, robust_z)
    stub.WORLD.faults = [{"kind": kind, "photo": 7, "error": "CUDA out of memory (per job)"}]
    root = H.write_root(tmp_path / "root")
    gen = build(H.load_exl3gen(), root)
    outs = answer(gen, H.write_photos(tmp_path / "photos", 20))
    assert outs[7].header_probs is None and not outs[7].text
    assert_own_text(outs, skip={7})
    assert gen.generator.num_remaining_jobs() == 0
    assert stub.WORLD.enqueued[7] == 1                       # no retry of the whole call (parts12 drops part 3)


@pytest.mark.xfail(not HAS_ERROR_RESULTS, strict=True,
                   reason="queue fix part (2): an engine-dropped job is reported (text None, error 'engine: ...'); "
                          "without it the photo shows as an empty answer that hit the cap")
def test_dropped_job_is_reported_as_an_error(stub, tmp_path):
    stub.WORLD.scripts = H.scripts(20, robust_z)
    stub.WORLD.faults = [{"kind": "prefill", "photo": 7, "error": "boom"}]
    root = H.write_root(tmp_path / "root")
    outs = answer(build(H.load_exl3gen(), root), H.write_photos(tmp_path / "photos", 20))
    assert outs[7].text is None and outs[7].error.startswith("engine: RuntimeError: boom") and not outs[7].hit_cap


# ----------------------------------------------------------------------------------------------
# max_time


def test_timeout_cancels_everything_and_the_next_call_is_clean(stub, tmp_path, monkeypatch):
    engine = stub
    engine.WORLD.scripts = H.scripts(50, robust_z)
    engine.WORLD.clock, engine.WORLD.dt = engine.FakeClock(), 1.0
    root = H.write_root(tmp_path / "root")
    items = H.write_photos(tmp_path / "photos", 50)
    module = H.load_exl3gen()
    gen = build(module, root)
    monkeypatch.setattr(module, "time", engine.WORLD.clock)
    outs = answer(gen, items, max_time=30.0)
    assert gen.last_stats["timed_out"] and gen.generator.num_remaining_jobs() == 0
    assert any(o.hit_cap for o in outs)
    engine.WORLD.dt = 0.0
    assert_own_text(answer(gen, items[:20]))


def test_timeout_with_a_failing_cancel_leaves_no_stale_job(stub, tmp_path, monkeypatch):
    """A cancel() that raises after max_time is swallowed; the job must not reach the next call (a56a9b9 drops
    what is left after the cancel pass; parts12 alone does not) and its slot must come back."""
    engine = stub
    engine.WORLD.scripts = H.scripts(50, robust_z)
    engine.WORLD.clock, engine.WORLD.dt = engine.FakeClock(), 1.0
    engine.WORLD.faults = [{"kind": "cancel", "photo": 5, "times": 1, "error": "cancel failed"}]
    root = H.write_root(tmp_path / "root")
    items = H.write_photos(tmp_path / "photos", 50)
    module = H.load_exl3gen()
    gen = build(module, root)
    monkeypatch.setattr(module, "time", engine.WORLD.clock)
    answer(gen, items[:16], max_time=5.0)
    engine.WORLD.dt = 0.0
    assert len(gen.cache.free_list) == 16
    assert_own_text(answer(gen, items[16:32]))


def test_normal_paths_never_clear_the_queue(stub, tmp_path, monkeypatch):
    """The queue drops added in a56a9b9 (before a call, after the cancel pass, on an exception) must not run on the
    normal paths: JSON close, stop token, token cap, max_time with working cancels, a job the engine drops, an
    unreadable photo. Between calls the queue is empty and every recurrent slot is free."""
    engine = stub
    engine.WORLD.scripts = H.scripts(60, robust_z)
    engine.WORLD.scripts.update({i: engine.Script(robust_z(i), "", stop=True) for i in range(40, 45)})
    engine.WORLD.scripts.update({i: engine.Script(robust_z(i), H.BODY[:-1] + ',"x":"' + "a" * 400, stop=False)
                                 for i in range(45, 50)})
    engine.WORLD.faults = [{"kind": "prefill", "photo": 7, "error": "boom"}, {"kind": "allocate", "photo": 8}]
    root = H.write_root(tmp_path / "root")
    items = H.write_photos(tmp_path / "photos", 60)
    items[9][1].write_bytes(b"not a picture")
    module = H.load_exl3gen()
    gen = build(module, root)
    answer(gen, items[:40])
    answer(gen, items[40:50], max_new_tokens=120)
    engine.WORLD.clock, engine.WORLD.dt = engine.FakeClock(), 1.0
    monkeypatch.setattr(module, "time", engine.WORLD.clock)
    answer(gen, items[50:60], max_time=20.0)
    assert gen.generator.calls["clear_queue"] == 0 and module.STATS.get("queue_cleared", 0) == 0
    assert gen.generator.num_remaining_jobs() == 0 and len(gen.cache.free_list) == 16


def test_timeout_path_matches_the_shipped_runner(stub, proc, tmp_path, monkeypatch):
    """max_time cuts the call mid-way: the same GenOut, in the same order, as the runner of the shipped ZIP."""
    engine = stub
    engine.WORLD.scripts = H.scripts(40, robust_z)
    root = H.write_root(tmp_path / "root")
    items = H.write_photos(tmp_path / "photos", 40)
    digests = []
    for path in (shipped_exl3gen(tmp_path), None):
        module = proc.start(41, path=path)
        engine.WORLD.clock, engine.WORLD.dt = engine.FakeClock(), 1.0
        monkeypatch.setattr(module, "time", engine.WORLD.clock)
        gen = build(module, root)
        digests.append(H.outs_digest(answer(gen, items, max_time=60.0)) + H.outs_digest(answer(gen, items[:5])))
        assert gen.generator.calls["cancel"] > 0
    assert digests[0] == digests[1]


def test_no_time_left_returns_without_touching_the_engine(stub, tmp_path):
    stub.WORLD.scripts = H.scripts(5, robust_z)
    root = H.write_root(tmp_path / "root")
    gen = build(H.load_exl3gen(), root)
    outs = answer(gen, H.write_photos(tmp_path / "photos", 5), max_time=0)
    assert all(o.text is None and o.hit_cap for o in outs) and not stub.WORLD.enqueued


# ----------------------------------------------------------------------------------------------
# Through the runner (kw.rt.runner.run, in process): lines, halving, fallbacks


def run_runner(module_path, root, input_dir, output_dir, monkeypatch):
    from kw.rt import runner

    def build_exl3(cfg, folder):
        module = H.load_exl3gen(module_path)
        return module.load_generator(cfg, folder), "ExLlamaV3 (stub)"

    monkeypatch.setattr(runner, "build_generator", build_exl3)
    report = runner.run(str(input_dir), str(output_dir), str(root), hard_stop=False)
    lines = (Path(output_dir) / "submission.jsonl").read_bytes()
    return report, lines


def kit_ok(input_dir, output_dir):
    from kw import kitcheck
    ids = kitcheck.read_manifest(input_dir)
    check = kitcheck.validate_file(ids, Path(output_dir) / "submission.jsonl")
    return check.ok, check


@pytest.mark.xfail(not HAS_QUEUE_FIX, strict=True,
                   reason="queue fix part (1): without clear_queue the halved retry writes stale text into new jobs")
def test_runner_lines_after_one_oom_equal_the_fault_free_lines(stub, proc, tmp_path, monkeypatch):
    stub.WORLD.scripts = H.scripts(50, robust_z)
    root = H.write_root(tmp_path / "root")
    H.write_input(tmp_path / "in", 50)
    proc.start(1)
    report0, clean = run_runner(None, root, tmp_path / "in", tmp_path / "out0", monkeypatch)
    assert kit_ok(tmp_path / "in", tmp_path / "out0")[0] and report0["status"] == {"ok": 50}
    proc.start(1)
    stub.WORLD.faults = [{"kind": "iterate", "iteration": 40, "error": "CUDA out of memory. Tried to allocate", "times": 1}]
    report1, faulty = run_runner(None, root, tmp_path / "in", tmp_path / "out1", monkeypatch)
    assert report1["n_failed_calls"] == 1 and report1["n_memory_shortages"] == 1
    assert kit_ok(tmp_path / "in", tmp_path / "out1")[0]
    assert faulty == clean


def test_runner_persistent_per_job_memory_error_costs_one_photo(stub, proc, tmp_path, monkeypatch):
    """A job the engine drops with a memory error on every attempt: one fallback line, no cascade of calls."""
    stub.WORLD.scripts = H.scripts(50, robust_z)
    stub.WORLD.faults = [{"kind": "prefill", "photo": 7, "error": "CUDA out of memory (per job)"}]
    root = H.write_root(tmp_path / "root")
    H.write_input(tmp_path / "in", 50)
    proc.start(1)
    report, lines = run_runner(None, root, tmp_path / "in", tmp_path / "out", monkeypatch)
    ok, check = kit_ok(tmp_path / "in", tmp_path / "out")
    assert ok and report["n_calls"] == 1 and report["n_failed_calls"] == 0
    assert check.valid[H.image_id(7)]["status"] == "no_visible_hazard"


def test_runner_generator_build_failure_still_writes_every_line(stub, proc, tmp_path, monkeypatch):
    stub.WORLD.scripts = H.scripts(5, robust_z)
    root = H.write_root(tmp_path / "root")
    (root / "model" / "config.json").unlink()
    H.write_input(tmp_path / "in", 5)
    proc.start(1)
    report, _ = run_runner(None, root, tmp_path / "in", tmp_path / "out", monkeypatch)
    assert kit_ok(tmp_path / "in", tmp_path / "out")[0] and report["status"] == {"no_generator": 5}


# ----------------------------------------------------------------------------------------------
# Kernel-choice files and two-process identity


def tuned_file(engine, proc, root_for_run, items, tmp_path, seed=11):
    """A coop_autotune_v1.bin made the way tune_probe makes one: a run with no file, the engine times every key
    it reaches and appends it to $HOME/.cache/exllamav3/autotune/coop_autotune_v1.bin."""
    home = tmp_path / f"probe_home_{seed}"
    home.mkdir()
    module = proc.start(seed, home=home)
    answer(build(module, root_for_run), items)
    path = home / ".cache" / "exllamav3" / "autotune" / "coop_autotune_v1.bin"
    assert path.is_file()
    return path


def records(path):
    data = Path(path).read_bytes()
    return [data[o:o + 32] for o in range(16, len(data) - 31, 32)]


def test_no_file_two_processes_differ(stub, proc, tmp_path):
    """The defect the tune file exists for: with no file each process times the GEMMs and the header P(Y) differ."""
    stub.WORLD.scripts = H.scripts(32, robust_z)
    root = H.write_root(tmp_path / "root")
    items = H.write_photos(tmp_path / "photos", 32)
    a = H.outs_digest(answer(build(proc.start(2), root), items))
    b = H.outs_digest(answer(build(proc.start(3), root), items))
    assert a != b


@pytest.mark.skipif(not HAS_TUNE, reason="file under test has no tune_cache setting")
def test_tune_file_is_copied_to_tmpdir_and_the_folder_stays_read_only(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(16, robust_z)
    items = H.write_photos(tmp_path / "photos", 16)
    probe = tuned_file(stub, proc, H.write_root(tmp_path / "probe_root"), items, tmp_path)
    root = H.write_root(tmp_path / "root", exl3={"tune_cache": "coop_autotune_v1.bin"})
    shutil.copyfile(probe, root / "coop_autotune_v1.bin")
    digest = hashlib.sha256((root / "coop_autotune_v1.bin").read_bytes()).hexdigest()
    for folder, _, files in os.walk(root):
        for name in files:
            os.chmod(os.path.join(folder, name), 0o444)
        os.chmod(folder, 0o555)
    try:
        module = proc.start(5)
        gen = build(module, root)
        answer(gen, items)
        assert os.environ["EXLLAMAV3_TUNE_CACHE"].startswith(os.environ["TMPDIR"])
        assert module.STATS["tune_cache"]["records_at_start"] == len(records(probe))
        assert module.STATS["tune_cache"]["new_records"] == 0 and not stub.PROCESS.tuned
        assert hashlib.sha256((root / "coop_autotune_v1.bin").read_bytes()).hexdigest() == digest
    finally:
        for folder, _, files in os.walk(root):
            os.chmod(folder, 0o755)
            for name in files:
                os.chmod(os.path.join(folder, name), 0o644)


@pytest.mark.skipif(not HAS_TUNE, reason="file under test has no tune_cache setting")
def test_keys_missing_from_the_file_are_counted_and_printed(stub, proc, tmp_path, capsys):
    stub.WORLD.scripts = H.scripts(40, robust_z)
    items = H.write_photos(tmp_path / "photos", 40)
    probe = tuned_file(stub, proc, H.write_root(tmp_path / "probe_root"), items[:3], tmp_path)  # small batches only
    root = H.write_root(tmp_path / "root", exl3={"tune_cache": "coop_autotune_v1.bin"})
    shutil.copyfile(probe, root / "coop_autotune_v1.bin")
    module = proc.start(6)
    answer(build(module, root), items)
    assert module.STATS["tune_cache"]["new_records"] == len(set(stub.PROCESS.tuned)) > 0
    assert "GEMM 커널 선택" in capsys.readouterr().out


@pytest.mark.skipif(not HAS_TUNE, reason="file under test has no tune_cache setting")
@pytest.mark.xfail(strict=False, reason="a shipped record the engine rejects (coop_autotune.cu:240-250) is timed "
                                        "again and appended under the same key; counting distinct keys "
                                        "(tune_records) misses it, so the run is not reported as re-timed. "
                                        "Fix: count appended records (file size growth)")
def test_a_rejected_record_is_reported(stub, proc, tmp_path, capsys):
    import struct
    stub.WORLD.scripts = H.scripts(16, robust_z)
    items = H.write_photos(tmp_path / "photos", 16)
    probe = tuned_file(stub, proc, H.write_root(tmp_path / "probe_root"), items, tmp_path)
    data = bytearray(Path(probe).read_bytes())
    data[16 + 12:16 + 16] = struct.pack("<i", 999)           # first record: a block_dim no candidate has
    root = H.write_root(tmp_path / "root", exl3={"tune_cache": "coop_autotune_v1.bin"})
    (root / "coop_autotune_v1.bin").write_bytes(bytes(data))
    module = proc.start(7)
    answer(build(module, root), items)
    assert stub.PROCESS.tuned                                # the engine did time a key in this run
    assert module.STATS["tune_cache"]["new_records"] > 0
    assert "GEMM 커널 선택" in capsys.readouterr().out


def pinned(settings):
    return dict(settings, hgemm_f16acc="0") if HAS_PIN else settings


def seeds_with_different_probes(engine):
    """Two process seeds whose first timing draw (the f16acc probe when no GEMM is timed) disagrees."""
    import random
    first = {s: random.Random(s).random() < 0.5 for s in range(2, 60)}
    return next(s for s in first if first[s]), next(s for s in first if not first[s])


@pytest.mark.skipif(not HAS_TUNE, reason="file under test has no tune_cache setting")
@pytest.mark.xfail(not HAS_PIN, strict=True,
                   reason="the prefill hgemm fp16-accumulate choice is timed once per process (hgemm_f16acc.cu:"
                          "399-423); a tune file does not fix it. Fix: pin EXL3_HGEMM_F16ACC (hgemm_f16acc setting)")
def test_two_processes_identical_with_a_complete_tune_file(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(32, robust_z)
    items = H.write_photos(tmp_path / "photos", 32)
    probe = tuned_file(stub, proc, H.write_root(tmp_path / "probe_root"), items, tmp_path)
    root = H.write_root(tmp_path / "root", exl3=pinned({"tune_cache": "coop_autotune_v1.bin"}))
    shutil.copyfile(probe, root / "coop_autotune_v1.bin")
    s1, s2 = seeds_with_different_probes(stub)
    a = H.outs_digest(answer(build(proc.start(s1), root), items))
    b = H.outs_digest(answer(build(proc.start(s2), root), items))
    assert a == b


@pytest.mark.skipif(not HAS_TUNE, reason="file under test has no tune_cache setting")
@pytest.mark.parametrize("sms", [46, 108])
def test_l4_file_on_another_gpu_is_reported(stub, proc, tmp_path, capsys, sms):
    """The key hashes the device SM count: on a GPU that is not a 58-SM L4 no shipped key matches; the run
    re-times every GEMM (it does not stop) and says so on stdout after each call. On a smaller GPU the
    generator also notes that the file's grids are wider than this GPU (printed once before the first call)."""
    stub.WORLD.scripts = H.scripts(16, robust_z)
    items = H.write_photos(tmp_path / "photos", 16)
    probe = tuned_file(stub, proc, H.write_root(tmp_path / "probe_root"), items, tmp_path)
    root = H.write_root(tmp_path / "root", exl3={"tune_cache": "coop_autotune_v1.bin"})
    shutil.copyfile(probe, root / "coop_autotune_v1.bin")
    stub.WORLD.sms = sms
    module = proc.start(8)
    gen = build(module, root)
    outs = answer(gen, items)
    assert_own_text(outs)
    assert module.STATS["tune_cache"]["new_records"] > 0 and stub.PROCESS.tuned
    assert "GEMM 커널 선택" in capsys.readouterr().out
    if HAS_TUNE and "tune_grid_max" in TARGET_SOURCE:
        assert any("exceeds" in note for note in gen.notes) == (sms < 58), gen.notes


@pytest.mark.skipif(not HAS_TUNE, reason="file under test has no tune_cache setting")
def test_missing_tune_file_falls_back_and_says_so(stub, proc, tmp_path, capsys):
    """exl3_config names a tune file that is not in the folder: a note (printed before the first call), the
    library's default cache path ($HOME/.cache/exllamav3/autotune), every key timed, a warning after the call."""
    stub.WORLD.scripts = H.scripts(16, robust_z)
    root = H.write_root(tmp_path / "root", exl3={"tune_cache": "coop_autotune_v1.bin"})
    module = proc.start(9)
    gen = build(module, root)
    answer(gen, H.write_photos(tmp_path / "photos", 16))
    assert any("not found" in note for note in gen.notes), gen.notes
    assert "EXLLAMAV3_TUNE_CACHE" not in os.environ
    assert stub.PROCESS.disk_path.startswith(os.environ["HOME"])
    assert module.STATS["tune_cache"]["new_records"] > 0
    assert "GEMM 커널 선택" in capsys.readouterr().out


def _broken(data):
    return b"EX3ATUNX" + data[8:]                              # wrong magic: the library ignores the whole file


@pytest.mark.skipif(not HAS_TUNE, reason="file under test has no tune_cache setting")
def test_unloadable_tune_file_with_its_sha_recorded_is_noted(stub, proc, tmp_path):
    """The folder's file is not the one assemble27 checked (exl3_config holds the checked file's sha256): noted."""
    if "tune_cache_sha256" not in TARGET.DEFAULTS:
        pytest.skip("file under test records no tune file sha256")
    stub.WORLD.scripts = H.scripts(16, robust_z)
    items = H.write_photos(tmp_path / "photos", 16)
    probe = tuned_file(stub, proc, H.write_root(tmp_path / "probe_root"), items, tmp_path)
    good = Path(probe).read_bytes()
    root = H.write_root(tmp_path / "root", exl3={"tune_cache": "coop_autotune_v1.bin",
                                                  "tune_cache_sha256": hashlib.sha256(good).hexdigest()})
    (root / "coop_autotune_v1.bin").write_bytes(_broken(good))
    gen = build(proc.start(10), root)
    answer(gen, items)
    assert stub.PROCESS.tuned and any("differs" in note for note in gen.notes), gen.notes


@pytest.mark.skipif(not HAS_TUNE, reason="file under test has no tune_cache setting")
@pytest.mark.xfail(strict=False, reason="a shipped file the library ignores (bad magic / format / record size) is "
                                        "copied and pointed at; the library times every key and appends after the bad "
                                        "header, which tune_file_records still rejects, so new_records stays 0: no "
                                        "note and no warning unless a sha256 was recorded. Fix: a note when the file "
                                        "does not load, and count file growth (recommended_exl3gen.diff)")
def test_unloadable_tune_file_is_reported(stub, proc, tmp_path, capsys):
    stub.WORLD.scripts = H.scripts(16, robust_z)
    items = H.write_photos(tmp_path / "photos", 16)
    probe = tuned_file(stub, proc, H.write_root(tmp_path / "probe_root"), items, tmp_path)
    root = H.write_root(tmp_path / "root", exl3={"tune_cache": "coop_autotune_v1.bin"})
    (root / "coop_autotune_v1.bin").write_bytes(_broken(Path(probe).read_bytes()))
    module = proc.start(11)
    gen = build(module, root)
    capsys.readouterr()
    answer(gen, items)
    assert stub.PROCESS.tuned                                 # the library timed every key it reached
    assert "GEMM 커널 선택" in capsys.readouterr().out or any("load" in note for note in gen.notes), gen.notes


@pytest.mark.skipif(not HAS_TUNE, reason="file under test has no tune_cache setting")
def test_no_false_gpu_note_for_a_file_measured_on_this_gpu(stub, proc, tmp_path):
    """Record offset 16 is the launch grid the tuner picked (coop_autotune.cu:51-58, 543-560), not the device SM
    count (only hashed into the key, exl3_gemm.cu:57-89): a file timed on this L4 holds several grid widths and
    must not be reported as made on another GPU. (The big-exl3 working tree of 03:3x read offset 16 as "SM
    counts" and failed this; its later tune_grid_max passes it.)"""
    stub.WORLD.scripts = H.scripts(16, robust_z)
    items = H.write_photos(tmp_path / "photos", 16)
    probe = tuned_file(stub, proc, H.write_root(tmp_path / "probe_root"), items, tmp_path)
    grids = {int.from_bytes(r[16:20], "little") for r in records(probe)}
    assert len(grids) > 1                                     # several launch grids, one 58-SM device
    root = H.write_root(tmp_path / "root", exl3={"tune_cache": "coop_autotune_v1.bin"})
    shutil.copyfile(probe, root / "coop_autotune_v1.bin")
    module = proc.start(9)
    gen = build(module, root)
    answer(gen, items)
    assert not stub.PROCESS.tuned                              # every key came from the file
    assert not any("SM" in note or "another GPU" in note for note in gen.notes), gen.notes


def _assemble27():
    path = Path(os.environ.get("ASSEMBLE27_FILE") or H.REPO / "big" / "assemble27.py")
    spec = importlib.util.spec_from_file_location("big.assemble27_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


with H.kept_exl3gen():
    HAS_TUNE_CHECK = hasattr(_assemble27(), "check_tune_cache")


@pytest.mark.skipif(not HAS_TUNE_CHECK, reason="assemble27 under test has no check_tune_cache")
def test_assemble27_accepts_a_file_measured_on_an_l4(stub, proc, tmp_path):
    """An autotuned L4 file (several grid widths, all <= 58) must pass the assembly check."""
    stub.WORLD.scripts = H.scripts(16, robust_z)
    probe = tuned_file(stub, proc, H.write_root(tmp_path / "probe_root"), H.write_photos(tmp_path / "photos", 16), tmp_path)
    H.load_exl3gen()                                          # assemble27 imports big.exl3gen: the one under test
    assert len(_assemble27().check_tune_cache(probe)) == 64


@pytest.mark.skipif(not HAS_TUNE_CHECK, reason="assemble27 under test has no check_tune_cache")
def test_assemble27_refuses_a_file_from_a_larger_gpu(stub, proc, tmp_path):
    """A file timed on a 108-SM GPU has grids above 58, which the L4's loader rejects (coop_autotune.cu:240)."""
    stub.WORLD.scripts = H.scripts(16, robust_z)
    stub.WORLD.sms = 108
    probe = tuned_file(stub, proc, H.write_root(tmp_path / "probe_root"), H.write_photos(tmp_path / "photos", 16), tmp_path)
    assert max(int.from_bytes(r[16:20], "little") for r in records(probe)) > 58
    H.load_exl3gen()
    assemble = _assemble27()
    with pytest.raises(Exception):
        assemble.check_tune_cache(probe)


@pytest.mark.skipif(not HAS_AUTO, reason="file under test has no tune_cache 'auto' (C1)")
def test_auto_file_covers_every_key_the_engine_reaches(stub, proc, tmp_path):
    """C1: the pick file built at start holds every dense key the run reaches on this GPU (the stub computes keys
    with its own copy of gemm_autotune_hash) and every record is accepted: nothing is timed."""
    stub.WORLD.scripts = H.scripts(50, robust_z)
    items = H.write_photos(tmp_path / "photos", 50)
    root = H.write_root(tmp_path / "root", exl3=pinned({"tune_cache": "auto"}))
    for sms in (58, 46):
        stub.WORLD.sms = sms
        module = proc.start(12)
        gen = build(module, root)
        answer(gen, items)
        answer(gen, items[:3])                               # batch sizes 1..16 and the small tail
        assert not stub.PROCESS.tuned, (sms, len(stub.PROCESS.tuned))
        assert ("tune_record_rejected" not in {e[0] for e in stub.WORLD.events})
        assert module.STATS["tune_cache"]["records"] == 112 and module.STATS["tune_cache"]["sms"] == sms


@pytest.mark.skipif(not HAS_AUTO, reason="file under test has no tune_cache 'auto' (C1)")
def test_auto_two_processes_identical(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(32, robust_z)
    items = H.write_photos(tmp_path / "photos", 32)
    root = H.write_root(tmp_path / "root", exl3=pinned({"tune_cache": "auto"}))
    s1, s2 = seeds_with_different_probes(stub)
    a = H.outs_digest(answer(build(proc.start(s1), root), items))
    b = H.outs_digest(answer(build(proc.start(s2), root), items))
    assert a == b


@pytest.mark.skipif(not HAS_AUTO, reason="file under test has no tune_cache 'auto' (C1)")
@pytest.mark.xfail(not HAS_QUEUE_FIX, strict=True, reason="queue fix part (1) missing (see the retry tests)")
def test_auto_with_a_raising_call_and_the_runner_retry(stub, proc, tmp_path, monkeypatch):
    """C1 and the queue fix in one run, constructor included: the pick file is built in __init__, a call raises
    (CUDA OOM at iteration 40), the runner halves and retries. Nothing is timed (the retry's smaller batches
    reach other row buckets, all in the file), every line equals the fault-free run's, and two processes with
    the same fault write the same bytes."""
    stub.WORLD.scripts = H.scripts(50, robust_z)
    root = H.write_root(tmp_path / "root", exl3=pinned({"tune_cache": "auto"}))
    H.write_input(tmp_path / "in", 50)
    proc.start(31)
    _, clean = run_runner(None, root, tmp_path / "in", tmp_path / "out0", monkeypatch)
    outputs = []
    for seed in (32, 33):
        proc.start(seed)
        stub.WORLD.faults = [{"kind": "iterate", "iteration": 40, "error": "CUDA out of memory", "times": 1}]
        report, lines = run_runner(None, root, tmp_path / "in", tmp_path / f"out{seed}", monkeypatch)
        assert report["n_failed_calls"] == 1 and not stub.PROCESS.tuned and stub.PROCESS.probes == 0
        assert kit_ok(tmp_path / "in", tmp_path / f"out{seed}")[0]
        outputs.append(lines)
    assert outputs[0] == outputs[1] == clean


@pytest.mark.skipif(not HAS_PIN, reason="file under test has no hgemm_f16acc setting")
@pytest.mark.parametrize("value", ["0", "1"])
def test_pin_decides_without_a_probe(stub, proc, tmp_path, value):
    stub.WORLD.scripts = H.scripts(8, robust_z)
    root = H.write_root(tmp_path / "root", exl3={"hgemm_f16acc": value})
    answer(build(proc.start(4), root), H.write_photos(tmp_path / "photos", 8))
    assert stub.PROCESS.probes == 0 and stub.PROCESS.f16acc is (value == "1")


@pytest.mark.skipif(not HAS_PIN, reason="file under test has no hgemm_f16acc setting")
def test_reading_the_f16acc_status_before_any_prefill_runs_the_probe(stub, proc, tmp_path):
    """hgemm_f16acc_status() calls enabled(), so with no pin and no prefill yet (every job of the first call
    dropped at allocation) the status read itself times the probe. Harmless to the outputs (the probe would run
    at the next prefill anyway); recorded because exl3gen's comment says the read runs no probe."""
    stub.WORLD.scripts = H.scripts(4, robust_z)
    stub.WORLD.faults = [{"kind": "allocate", "attempts": {1}, "error": "no pages"}]
    root = H.write_root(tmp_path / "root")
    gen = build(proc.start(4), root)
    answer(gen, H.write_photos(tmp_path / "photos", 4))
    assert stub.PROCESS.probes == 1


# ----------------------------------------------------------------------------------------------
# New settings off: the same outputs as the runner of the shipped ZIP (commit 9fe539c)


def shipped_exl3gen(tmp_path):
    try:
        source = subprocess.run(["git", "-C", str(H.REPO), "show", "9fe539c:big/exl3gen.py"], check=True,
                                capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("commit 9fe539c not reachable")
    path = tmp_path / "shipped_exl3gen.py"
    path.write_bytes(source)
    return path


@pytest.mark.parametrize("faults", ["none", "drop", "image"])
def test_settings_off_match_the_shipped_runner(stub, proc, tmp_path, faults):
    stub.WORLD.scripts = H.scripts(40, lambda i: [((i * 5 + k * 7) % 13 - 6) * 0.3 for k in range(8)])
    if faults == "drop":
        stub.WORLD.faults = [{"kind": "prefill", "photo": 7, "error": "boom"}]
    root = H.write_root(tmp_path / "root")
    items = H.write_photos(tmp_path / "photos", 40)
    if faults == "image":
        items[3][1].write_bytes(b"not a picture")
    shipped = shipped_exl3gen(tmp_path)
    a = answer(build(proc.start(21, path=shipped), root), items)
    b = answer(build(proc.start(21), root), items)
    da, db = H.outs_digest(a), H.outs_digest(b)
    if faults == "drop":                                      # the only intended difference (queue fix part 2)
        da[7], db[7] = da[7][1:2], db[7][1:2]
    assert da == db
