"""End-to-end tests of the submission entry point (contracts C10, C11).

A submission folder is built with tools/assemble_submission.py, made read-only, and main.py is run
the way the server runs it (own process, cwd = the folder, HOME = TMPDIR = a scratch folder, the
input folder read-only). Verdicts come from the organiser's check_output.py ("유효 결과 N/N").

    .venv/bin/python -m pytest tests/test_runner_e2e.py -q
"""

import ast
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kw import kitcheck
from kw.paths import BASELINE_DIR, DATA, KIT_SAMPLE_INPUT, REPO
from kw.rt import fakes, runner, timebudget
from kw.rt.config import RuntimeConfig
from kw.rt.generator import GenOut, chunk

PY = sys.executable
ASSEMBLE = REPO / "tools" / "assemble_submission.py"
E05_WORDS = ("CUDA out of memory", "OutOfMemoryError", "CUBLAS_STATUS_ALLOC_FAILED", "cudaErrorMemoryAllocation")
# Third-party modules the fake path may load: PIL and jsonschema with what jsonschema itself imports
# (all in the scoring image), plus the start-up hook of setuptools.
FAKE_PATH_MODULES = {"PIL", "jsonschema", "jsonschema_specifications", "referencing", "rpds", "attr", "attrs",
                     "idna", "typing_extensions", "_distutils_hack"}
# CONTRACTS.md, "kw/rt may import".
CONTRACT_MODULES = {"torch", "torchvision", "numpy", "PIL", "safetensors", "transformers", "peft", "accelerate",
                    "tokenizers", "huggingface_hub", "timm", "einops", "regex", "yaml", "tqdm", "psutil",
                    "jsonschema", "sentencepiece"}

TINY_MODEL = DATA / "tiny_qwen3vl"            # random weights, built by `python -m kw.tiny_model`
TINY_CONFIG = {"allow_cpu": True, "max_new_tokens": 24, "batch_size": 4, "max_pixels": 64 * 32 * 32, "min_pixels": 16 * 32 * 32}

pytestmark = pytest.mark.skipif(not (KIT_SAMPLE_INPUT / "manifest.jsonl").is_file(), reason="키트 예시 입력이 없습니다")


def lock(path):
    """chmod -R a-w: the server mounts the submission folder and the input folder read-only."""
    for folder, _, files in os.walk(path, topdown=False):
        for name in files:
            target = os.path.join(folder, name)
            os.chmod(target, stat.S_IMODE(os.lstat(target).st_mode) & ~0o222)
        os.chmod(folder, stat.S_IMODE(os.lstat(folder).st_mode) & ~0o222)


def unlock(path):
    for folder, _, files in os.walk(path):
        os.chmod(folder, stat.S_IMODE(os.lstat(folder).st_mode) | 0o700)
        for name in files:
            target = os.path.join(folder, name)
            os.chmod(target, stat.S_IMODE(os.lstat(target).st_mode) | 0o600)


def snapshot(path):
    """{relative path: (kind, size, mtime_ns, mode)} of everything below path."""
    found = {}
    for folder, names, files in os.walk(path):
        for name in sorted(names) + sorted(files):
            target = os.path.join(folder, name)
            info = os.lstat(target)
            size = info.st_size if stat.S_ISREG(info.st_mode) else 0
            found[os.path.relpath(target, path)] = (stat.S_IFMT(info.st_mode), size, info.st_mtime_ns, stat.S_IMODE(info.st_mode))
    return found


@pytest.fixture(scope="session")
def workshop(tmp_path_factory):
    """Session scratch folder; everything locked inside is unlocked again so pytest can remove it."""
    root = tmp_path_factory.mktemp("runner_e2e")
    yield root
    unlock(root)


@pytest.fixture(scope="session")
def build(workshop):
    """build(fake, **config) -> read-only submission folder (built once per distinct configuration)."""
    made = {}

    def make(fake="", model=None, **config):
        key = json.dumps([fake, str(model), config], sort_keys=True)
        if key not in made:
            out = workshop / f"submission_{len(made):02d}"
            command = [PY, "-B", str(ASSEMBLE), "--out", str(out)]
            if fake:
                command += ["--fake-model", fake]
            if model:
                prompt = workshop / "prompt.txt"
                prompt.write_text("현장사진의 위험요인을 지정된 JSON 하나로 답한다.", encoding="utf-8")
                command += ["--model-dir", str(model), "--prompt", str(prompt)]
            if config:
                command += ["--config-json", json.dumps(config)]
            done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=REPO)
            assert done.returncode == 0, done.stdout + done.stderr
            lock(out)
            made[key] = out
        return made[key]

    return make


class Case:
    """One run: its own input copy, output folder and scratch home."""

    def __init__(self, base, copy_kit=True):
        self.base = base
        self.input = base / "input"
        self.output = base / "output"
        self.home = base / "scratch"
        self.home.mkdir(parents=True)
        if copy_kit:
            shutil.copytree(KIT_SAMPLE_INPUT, self.input)     # otherwise the test has put its own input there
        self.ids = kitcheck.read_manifest(self.input)

    def image(self, image_id):
        return self.input / "images" / f"{image_id}.jpg"

    def run(self, submission, env=None, timeout=180, script="main.py", arguments=None):
        lock(self.input)
        before = snapshot(submission), snapshot(self.input)
        around = set(os.listdir(self.base))
        environment = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.home), "TMPDIR": str(self.home),
                       "KWATER_SEED": "42", "PYTHONHASHSEED": "42"}
        environment.update(env or {})
        command = [PY, script] + (arguments if arguments is not None
                                  else ["--input-dir", str(self.input), "--output-dir", str(self.output)])
        started = time.monotonic()
        done = subprocess.run(command, cwd=submission, env=environment, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
        self.seconds = time.monotonic() - started
        self.returncode, self.stdout, self.log = done.returncode, done.stdout, done.stdout + done.stderr
        clock = [row for row in done.stdout.splitlines() if row.startswith("저장: submission.jsonl")]
        self.run_seconds = float(clock[-1].split("전체 ")[1].split("초")[0]) if clock else None   # the run's own clock
        assert (snapshot(submission), snapshot(self.input)) == before, "제출 폴더나 입력 폴더가 바뀌었습니다"
        assert not list(Path(submission).rglob("__pycache__"))
        # Nothing new next to them either: only the output folder, the cache folder below HOME = TMPDIR,
        # and the debug folder when the test asked for one.
        expected_new = {"output"} | ({Path(environment["KW_DEBUG_DIR"]).name} if "KW_DEBUG_DIR" in environment else set())
        assert set(os.listdir(self.base)) - around <= expected_new, sorted(os.listdir(self.base))
        assert set(os.listdir(self.home)) <= {"kw_cache"}, sorted(os.listdir(self.home))
        return self

    def lines(self, total=None):
        """Assert the server-side contract and return {image_id: line}."""
        assert self.returncode == 0, self.log
        assert sorted(os.listdir(self.output)) == ["submission.jsonl"], self.log
        kit = kitcheck.run_kit_script(self.input, self.output)
        assert kit.all_valid, kit.stdout + self.log
        assert kit.total == (len(self.ids) if total is None else total)
        port = kitcheck.validate_output_dir(self.input, self.output)
        assert not port.file_error and not port.invalid and not port.stray
        rows = [json.loads(row) for row in (self.output / "submission.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == len({row["image_id"] for row in rows})
        assert not any(word in self.log for word in E05_WORDS), self.log
        return {row["image_id"]: row for row in rows}


@pytest.fixture
def case(tmp_path, workshop):
    made = Case(tmp_path)
    yield made
    unlock(tmp_path)


def codes(line):
    return list(line["hazards"])


def echoed(image_id):
    return fakes.expected_codes(image_id, RuntimeConfig())


def assert_echo(lines, ids, skipped=()):
    for image_id in ids:
        if image_id in skipped:
            assert lines[image_id]["status"] == "no_visible_hazard"
            assert lines[image_id]["scene_evidence"] == runner.FALLBACK_SCENE
        else:
            assert codes(lines[image_id]) == echoed(image_id), image_id


# ----------------------------------------------------------------------------------------------
# The happy path.

@pytest.mark.parametrize("fake", ["echo-c6", "echo-v1h"])
def test_echo_fakes_give_ten_valid_lines(build, case, fake):
    lines = case.run(build(fake)).lines()
    assert_echo(lines, case.ids)
    assert sum(line["status"] == "hazard" for line in lines.values()) >= 3     # the fakes really wrote hazards
    assert "막은 네트워크 호출 0건" in case.stdout
    assert sorted(entry.name for entry in case.home.iterdir()) == ["kw_cache"]  # nothing else appeared in HOME/TMPDIR


def test_two_runs_are_byte_identical(build, tmp_path):
    outputs = []
    for name in ("a", "b"):
        made = Case(tmp_path / name)
        made.run(build("echo-v1h")).lines()
        outputs.append((made.output / "submission.jsonl").read_bytes())
    unlock(tmp_path)
    assert outputs[0] == outputs[1]


def test_output_folder_is_created_and_a_stale_link_is_replaced(build, case):
    case.output.mkdir()
    (case.base / "elsewhere.jsonl").write_text("stale\n", encoding="utf-8")
    os.symlink(case.base / "elsewhere.jsonl", case.output / "submission.jsonl")
    case.run(build("echo-c6")).lines()
    assert not (case.output / "submission.jsonl").is_symlink()
    assert (case.base / "elsewhere.jsonl").read_text(encoding="utf-8") == "stale\n"


def test_ascii_only_stdout_does_not_stop_the_run(build, case):
    case.run(build("echo-c6"), env={"LC_ALL": "C", "LANG": "C", "PYTHONIOENCODING": "ascii"}).lines()
    assert "저장: submission.jsonl 10줄" in case.stdout


def test_unknown_arguments_and_equals_form(build, case):
    arguments = ["--verbose", f"--input-dir={case.input}", "--output_dir", str(case.output), "extra"]
    assert_echo(case.run(build("echo-c6"), arguments=arguments).lines(), case.ids)


# ----------------------------------------------------------------------------------------------
# Broken inputs.

def test_unreadable_photos_get_fallback_lines(build, case):
    good = case.image(case.ids[5]).read_bytes()
    broken = {case.ids[0]: b"this is not a picture", case.ids[1]: good[:len(good) * 2 // 5], case.ids[2]: b""}
    for image_id, payload in broken.items():
        case.image(image_id).write_bytes(payload)
    lines = case.run(build("echo-c6")).lines()
    assert_echo(lines, case.ids, skipped=broken)
    assert case.stdout.count("읽을 수 없는 사진") == 3
    assert "사진 점검: 7/10장" in case.stdout


def test_manifest_id_without_a_file_gets_a_fallback_line(build, case):
    case.image(case.ids[3]).unlink()
    lines = case.run(build("echo-v1h")).lines()
    assert_echo(lines, case.ids, skipped=[case.ids[3]])
    assert "사진 없음" in case.stdout


def test_manifest_with_blank_lines_and_a_repeated_id(build, case):
    rows = [json.dumps({"image_id": image_id}) for image_id in case.ids]
    text = "\n".join(["", rows[0], "   ", *rows[1:], rows[4], "", ""]) + "\n"
    (case.input / "manifest.jsonl").write_text(text, encoding="utf-8")
    lines = case.run(build("echo-c6")).lines(total=11)       # the kit counts the repeated id twice
    assert len(lines) == 10
    assert_echo(lines, case.ids)
    assert "중복 id 1" in case.stdout


def test_manifest_with_junk_lines(build, case):
    rows = [json.dumps({"image_id": image_id}) for image_id in case.ids]
    junk = ["not json", "[1, 2]", '{"id": "x"}', '{"image_id": null}', '{"image_id": true}', '{"image_id": "../../etc/passwd"}']
    (case.input / "manifest.jsonl").write_bytes(("﻿" + "\r\n".join(rows[:5] + junk + rows[5:]) + "\r\n").encode("utf-8"))
    case.run(build("echo-c6"))
    assert case.returncode == 0 and sorted(os.listdir(case.output)) == ["submission.jsonl"]
    check = kitcheck.validate_file(case.ids + ["../../etc/passwd"], case.output / "submission.jsonl")
    assert set(check.valid) == set(case.ids)                  # the kit itself cannot read this manifest
    assert list(check.invalid) == ["../../etc/passwd"]        # a line exists, but no id of that shape can be valid
    assert "읽지 못한 줄 5" in case.stdout


def test_missing_manifest_still_writes_one_file(build, case):
    (case.input / "manifest.jsonl").unlink()
    case.run(build("echo-c6"))
    assert case.returncode == 0 and sorted(os.listdir(case.output)) == ["submission.jsonl"]
    check = kitcheck.validate_file(case.ids, case.output / "submission.jsonl")
    assert check.n_valid == 10                                # ids recovered from the image file names


def synthetic_input(base):
    """Photos made here (no competition data): odd modes, odd names, a header-only decompression bomb."""
    import struct
    import zlib
    from PIL import Image

    images = base / "input" / "images"
    images.mkdir(parents=True)
    expect = {}

    def new(name, extension, ok):
        image_id = hashlib.md5(name.encode()).hexdigest()
        expect[image_id] = ok
        return images / (image_id + extension)

    def png_header(width, height):
        def part(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
        return (b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                + part(b"IDAT", zlib.compress(b"\x00" * 16)) + part(b"IEND", b""))

    base_image = Image.new("RGB", (96, 64), (120, 130, 140))
    base_image.save(new("rgb", ".jpg", True), "JPEG")
    base_image.convert("CMYK").save(new("cmyk", ".jpg", True), "JPEG")
    base_image.convert("L").save(new("gray", ".jpg", True), "JPEG")
    base_image.convert("P").save(new("palette-png-named-jpg", ".jpg", True), "PNG", transparency=0)
    base_image.convert("RGBA").save(new("rgba", ".png", True), "PNG")
    base_image.save(new("upper-case-extension", ".JPG", True), "JPEG")
    base_image.save(new("jpeg-extension", ".jpeg", True), "JPEG")
    Image.new("RGB", (1, 1)).save(new("one-pixel", ".jpg", True), "JPEG")
    exif = Image.Exif()
    exif[0x0112] = 6
    base_image.save(new("exif-rotated", ".jpg", True), "JPEG", exif=exif)
    # Readers beyond JPEG/PNG/BMP: WebP (IMAGE_EXTENSIONS lists .webp), GIF and TIFF (first frame).
    base_image.save(new("gif-named-jpg", ".jpg", True), "GIF")
    base_image.save(new("webp", ".webp", True), "WEBP")
    base_image.save(new("tiff-named-jpg", ".jpg", True), "TIFF")
    new("bomb-3600-megapixels", ".jpg", False).write_bytes(png_header(60000, 60000))
    new("bomb-169-megapixels", ".jpg", False).write_bytes(png_header(13000, 13000))
    new("folder-instead-of-file", ".jpg", False).mkdir()
    manifest = "".join(json.dumps({"image_id": image_id}) + "\n" for image_id in expect)
    (base / "input" / "manifest.jsonl").write_text(manifest, encoding="utf-8")
    return expect


def test_odd_photos(build, tmp_path):
    expect = synthetic_input(tmp_path)
    made = Case(tmp_path, copy_kit=False)
    assert made.ids == list(expect)
    try:
        lines = made.run(build("echo-c6")).lines()
    finally:
        unlock(tmp_path)
    assert_echo(lines, made.ids, skipped=[image_id for image_id, ok in expect.items() if not ok])
    assert f"사진 점검: {sum(expect.values())}/{len(expect)}장" in made.stdout
    assert "픽셀 수 초과(13000x13000)" in made.stdout


# ----------------------------------------------------------------------------------------------
# Broken generators.

def test_garbage_outputs_still_give_valid_lines(build, case):
    lines = case.run(build("garbage")).lines()
    assert set(lines) == set(case.ids)


def test_garbage_kinds_all_end_as_valid_lines(tmp_path):
    from kw.rt import postprocess
    cfg = RuntimeConfig()
    ids = [hashlib.md5(str(number).encode()).hexdigest() for number in range(400)]
    fake = fakes.make("garbage", cfg)
    assert {fake.kind_of(image_id) for image_id in ids} == set(range(len(fake.kinds)))      # every kind is exercised
    outs = [runner._as_out(out) for batch in chunk(ids, 16) for out in fake.generate([(i, None) for i in batch], 900, None)]
    lines, summary = postprocess.finalize(ids, {image_id: out.text for image_id, out in zip(ids, outs)}, cfg)
    check = kitcheck.validate_file(ids, postprocess.write_submission(tmp_path / "out", lines))
    assert check.n_valid == len(ids) and not check.file_error
    assert summary["n_selfcheck_failed"] == 0 and summary["n_internal_errors"] == 0


def test_a_raising_batch_is_halved_down_to_single_photos(build, case):
    lines = case.run(build("raise-some")).lines()
    poisoned = sorted(case.ids)[1::3]
    assert len(poisoned) == 3
    assert_echo(lines, case.ids, skipped=poisoned)
    assert case.stdout.count("사진 1장 실패") == 3
    assert "failed 3" in case.stdout and "ok 7" in case.stdout


def test_memory_shortage_halves_the_batch_and_later_batches(build, case):
    lines = case.run(build("oom-first", batch_size=4)).lines()
    assert_echo(lines, case.ids)                              # every photo was generated in the end
    assert "메모리 부족 1회" in case.stdout                   # later batches were cut before they could fail again
    assert "조각 1/2" in case.stdout
    assert "GPU 메모리 부족" in case.stdout


PLAIN_OOM_DRIVER = """import runpy, sys
sys.dont_write_bytecode = True
root = sys.argv[1]
sys.path.insert(0, root)
from kw.rt import fakes

class PlainOom(fakes.EchoC6):
    # oom-first, but the error is a plain RuntimeError: only its message says out of memory
    calls = too_big = 0

    def generate(self, batch, max_new_tokens, max_time):
        PlainOom.calls += 1
        if PlainOom.calls == 1:
            PlainOom.too_big = len(batch)
        if PlainOom.calls == 1 or (PlainOom.too_big > 1 and len(batch) >= PlainOom.too_big):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 22.03 GiB total capacity)")
        return super().generate(batch, max_new_tokens, max_time)

fakes.FAKES["echo-c6"] = PlainOom
sys.argv = [root + "/main.py"] + sys.argv[2:]
runpy.run_path(root + "/main.py", run_name="__main__")
"""


def test_plain_runtime_error_saying_cuda_out_of_memory_halves_the_batch(build, case, tmp_path_factory):
    """Gate B (모델개선_운영계획 4절): another team's server raised out of memory as a plain RuntimeError
    whose message holds "CUDA out of memory". It takes the OutOfMemoryError path: the batch is halved,
    later batches are cut before they fail, the log keeps the kit's E05 words out, and the result is
    byte-identical to a run without the error."""
    submission = build("echo-c6", batch_size=4)
    clean = Case(tmp_path_factory.mktemp("plain_oom_clean"))
    try:
        clean.run(submission)
        expected = clean.lines()
        reference = (clean.output / "submission.jsonl").read_bytes()
    finally:
        unlock(clean.base)
    driver = case.base / "driver.py"
    driver.write_text(PLAIN_OOM_DRIVER, encoding="utf-8")
    case.run(submission, script=str(driver),
             arguments=[str(submission), "--input-dir", str(case.input), "--output-dir", str(case.output)])
    lines = case.lines()                                      # also: no E05 word in the log
    assert lines == expected
    assert (case.output / "submission.jsonl").read_bytes() == reference
    assert "실패 1회, 메모리 부족 1회" in case.stdout          # one failed call, then never again
    assert "4장 실패(GPU 메모리 부족" in case.stdout and "2장 + 2장으로 나눠 다시 시도" in case.stdout
    assert "조각 1/2" in case.stdout                          # later batches of 4 were cut to 2 before they ran
    assert "생성 프로세스" in case.stdout                    # main.py's path: generation in the forked child


def test_generator_without_output(build, case):
    lines = case.run(build("no-output")).lines()
    assert_echo(lines, case.ids, skipped=case.ids)
    assert "no_text 10" in case.stdout


def test_generator_that_breaks_the_protocol(build, case):
    lines = case.run(build("bad-shape", batch_size=4)).lines()
    assert_echo(lines, case.ids)                              # None, a short list, then plain strings: all recovered
    assert "실패 2회" in case.stdout


def test_generator_that_calls_sys_exit(build, case):
    lines = case.run(build("exit")).lines()
    assert_echo(lines, case.ids, skipped=case.ids)
    assert "실행 중 예외로 생성을 멈춥니다" in case.stdout


def test_unknown_fake_model_name_gives_fallback_lines(build, case):
    submission = build("echo-c6")
    lines = case.run(submission, env={"KW_FAKE_MODEL": "no-such-fake"}).lines()
    assert_echo(lines, case.ids, skipped=case.ids)
    assert "생성기 없음" in case.stdout


# ----------------------------------------------------------------------------------------------
# Time.

def test_slow_generator_stops_inside_the_budget(build, case):
    budget, batch = 3.0, 1.0
    lines = case.run(build("slow", batch_size=2, fake_sleep_ms=1000), env={"KW_TIME_BUDGET_SEC": "3"}).lines()
    assert case.run_seconds <= budget, case.stdout            # this fake overruns max_time, and the run still ends in time
    assert case.seconds <= budget + batch, case.seconds
    assert "생성 중단" in case.stdout and "skipped_time" in case.stdout
    assert_echo(lines, case.ids[:2])                          # the first batch always runs
    assert_echo(lines, case.ids[4:], skipped=case.ids[4:])    # at most two 1 s batches fit in 3 s
    second = [codes(lines[image_id]) == echoed(image_id) for image_id in case.ids[2:4]]
    assert all(second) or lines[case.ids[2]]["scene_evidence"] == runner.FALLBACK_SCENE


def test_one_batch_that_ignores_max_time_ends_within_budget_plus_one_batch(build, case):
    budget, batch = 1.0, 1.5
    submission = build("slow", fake_sleep_ms=1500, hard_stop_grace_sec=0)
    lines = case.run(submission, env={"KW_TIME_BUDGET_SEC": "1"}).lines()
    assert budget < case.run_seconds <= budget + batch, case.stdout
    assert case.seconds <= budget + batch + 1.0, case.seconds  # wall clock of the test: process start and exit included
    assert_echo(lines, case.ids)                              # the batch was not thrown away


def test_hanging_generator_is_cut_off_with_what_exists(build, case):
    budget, grace = 2.0, 1.0                                  # grace = min(hard_stop_grace_sec, budget / 2)
    lines = case.run(build("hang", batch_size=4), env={"KW_TIME_BUDGET_SEC": "2"}, timeout=60).lines()
    assert budget + grace <= case.run_seconds <= budget + grace + 0.5, case.stdout
    assert case.seconds <= budget + grace + 2.0, case.seconds   # wall clock of the test: process start and exit included
    assert_echo(lines, case.ids, skipped=case.ids[4:])        # the first batch is kept
    assert "강제 종료" in case.stdout


# ----------------------------------------------------------------------------------------------
# Generation in a child process (R3, R5, R6): what no handler inside one process could absorb.

HOSTILE = REPO / "tests" / "fixtures" / "hostile_entry.py"


def run_hostile(case, submission, kind, env=None, timeout=60):
    return case.run(submission, env=env, timeout=timeout, script=str(HOSTILE),
                    arguments=[kind, "--input-dir", str(case.input), "--output-dir", str(case.output)])


@pytest.mark.parametrize("kind, signal_number", [("abort-second", 6), ("kill-second", 9)])
def test_native_crash_in_generate_costs_only_the_photos_not_answered(build, case, kind, signal_number):
    lines = run_hostile(case, build("echo-c6", batch_size=4), kind).lines()      # exit code 0 is asserted there
    assert_echo(lines, case.ids, skipped=case.ids[4:])        # the first batch had been sent before the crash
    assert f"생성 프로세스가 끝까지 가지 못했습니다(신호 {signal_number})" in case.stdout
    assert "not_reached 6 · ok 4" in case.stdout


def test_hard_stop_kills_a_generate_call_that_holds_the_gil(build, case):
    budget, grace = 2.0, 1.0
    lines = run_hostile(case, build("echo-c6", batch_size=4), "gil-second", env={"KW_TIME_BUDGET_SEC": "2"}).lines()
    assert budget + grace <= case.run_seconds <= budget + grace + 1.0, case.stdout
    assert case.seconds <= budget + grace + 3.0, case.seconds
    assert_echo(lines, case.ids, skipped=case.ids[4:])
    assert "생성 프로세스를 강제 종료" in case.stdout and "생성 프로세스 신호 9" in case.stdout


def test_exception_that_cannot_be_printed_costs_one_batch_only(build, case):
    lines = run_hostile(case, build("echo-c6", batch_size=4), "unprintable-first").lines()
    assert_echo(lines, case.ids)                              # the batch was halved and retried; nothing was lost
    assert "실패 1회" in case.stdout and "not_reached" not in case.stdout


def test_unprintable_base_exception_keeps_the_finished_batches(build, case):
    lines = run_hostile(case, build("echo-c6", batch_size=2), "unprintable-base-third").lines()
    assert_echo(lines, case.ids, skipped=case.ids[4:])        # batches 1 and 2 had finished
    assert "실행 중 예외로 생성을 멈춥니다" in case.stdout and "실행 모듈을 쓸 수 없습니다" not in case.stdout


def test_a_progress_attribute_that_raises_is_ignored(build, case):
    lines = run_hostile(case, build("echo-c6", batch_size=4), "info-raises").lines()
    assert_echo(lines, case.ids)
    assert "ok 10" in case.stdout


def test_generation_in_this_process_when_isolation_is_off(build, case):
    lines = case.run(build("echo-v1h", isolate_generation=False)).lines()
    assert_echo(lines, case.ids)
    assert "생성 프로세스" not in case.stdout


# ----------------------------------------------------------------------------------------------
# The output folder (R4).

@pytest.mark.parametrize("state", ["tmpdir_is_output", "tmpdir_inside_output", "read_only_result", "result_is_a_folder",
                                   "empty_folder"])
def test_output_folder_ends_with_the_result_alone(build, case, state):
    case.output.mkdir()
    env = {}
    if state == "tmpdir_is_output":
        env = {"TMPDIR": str(case.output), "HOME": str(case.output)}
    elif state == "tmpdir_inside_output":
        (case.output / "t").mkdir()
        env = {"TMPDIR": str(case.output / "t")}
    elif state == "read_only_result":
        (case.output / "submission.jsonl").write_text("".join(json.dumps({"image_id": i, "junk": 1}) + "\n" for i in case.ids),
                                                      encoding="utf-8")
        os.chmod(case.output / "submission.jsonl", 0o444)
    elif state == "result_is_a_folder":
        (case.output / "submission.jsonl" / "inner").mkdir(parents=True)
    else:
        (case.output / "partial").mkdir()
    lines = case.run(build("echo-c6"), env=env).lines()       # one file, every line valid
    assert_echo(lines, case.ids)


def test_a_file_someone_else_left_in_the_output_folder_is_reported_and_kept(build, case):
    case.output.mkdir()
    (case.output / "notes.txt").write_text("mine", encoding="utf-8")
    case.run(build("echo-c6"))
    assert case.returncode == 0 and (case.output / "notes.txt").read_text(encoding="utf-8") == "mine"
    assert "다른 항목 1개가 있습니다 (notes.txt)" in case.stdout
    assert kitcheck.validate_file(case.ids, case.output / "submission.jsonl").ok


def test_stale_result_is_replaced_when_kw_cannot_be_imported(build, case):
    case.output.mkdir()
    (case.output / "submission.jsonl").write_text("".join(json.dumps({"image_id": i, "junk": 1}) + "\n" for i in case.ids),
                                                  encoding="utf-8")
    os.chmod(case.output / "submission.jsonl", 0o444)
    lines = case.run(broken_copy(build, case.base, lambda root: shutil.rmtree(root / "kw"))).lines()
    assert_echo(lines, case.ids, skipped=case.ids)
    assert "기본 줄 저장: submission.jsonl 10줄" in case.stdout


def test_private_size_manifest_gets_the_private_limit(build, tmp_path):
    from PIL import Image
    images = tmp_path / "input" / "images"
    images.mkdir(parents=True)
    ids = [hashlib.md5(f"synthetic-{number}".encode()).hexdigest() for number in range(201)]
    for number, image_id in enumerate(ids):
        Image.new("RGB", (32 + number % 3 * 16, 32), (number % 255, 90, 60)).save(images / f"{image_id}.jpg", "JPEG")
    (tmp_path / "input" / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    made = Case(tmp_path, copy_kit=False)
    try:
        lines = made.run(build("echo-v1h")).lines()
    finally:
        unlock(tmp_path)
    assert_echo(lines, ids)
    assert "시간 예산 3180초 = 상한 3600초(private, 사진 201장)" in made.stdout
    assert "13개 배치" in made.stdout


def test_budget_numbers():
    cfg = RuntimeConfig()
    assert timebudget.TimeBudget(cfg, 200).total == 1800 - 180 - 240
    assert timebudget.TimeBudget(cfg, 201).total == 3600 - 180 - 240
    assert timebudget.TimeBudget(RuntimeConfig(time_budget_sec=7), 500).total == 7
    assert timebudget.TimeBudget(cfg, 200, install_sec=20).total == 1380              # measured install is opt-in
    assert timebudget.TimeBudget(RuntimeConfig(use_measured_install=True), 200, install_sec=20).total == 1800 - 20 - 240
    guarded = timebudget.TimeBudget(RuntimeConfig(install_allowance_sec=5000), 200)
    assert guarded.total == 900 and guarded.source == "guard"                        # never a budget of zero


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def simulate(budget_sec, sizes, answer_tokens, step_sec=0.1, floor=200, full=900):
    """Drive a Pacer with a model that needs step_sec per token for a batch of sizes[0] and honours max_time."""
    clock = Clock()
    budget = timebudget.TimeBudget(RuntimeConfig(time_budget_sec=budget_sec), sum(sizes), started_at=0.0, clock=clock)
    pacer = timebudget.Pacer(budget, full, floor)
    caps, steps_done = [], []
    for index, size in enumerate(sizes):
        decision = pacer.decide(size, sizes[index + 1:])
        if not decision.run:
            break
        per_step = step_sec * (size / sizes[0]) ** 0.5
        steps = min(answer_tokens, decision.max_new_tokens, int(decision.max_time / per_step))
        clock.now += steps * per_step
        pacer.record(size, steps * per_step, steps, capped=steps < answer_tokens or steps == decision.max_new_tokens,
                     max_time=decision.max_time)
        caps.append(decision.max_new_tokens)
        steps_done.append(steps)
    return caps, steps_done, clock.now


SIZES = [16] * 12 + [8]          # 200 photos


def test_pacer_keeps_the_full_cap_when_time_is_ample():
    caps, steps, used = simulate(1380, SIZES, answer_tokens=400)
    assert caps == [900] * 13 and steps == [400] * 13 and used < 1380


def test_pacer_lowers_the_cap_before_it_drops_photos():
    caps, steps, used = simulate(600, SIZES, answer_tokens=900)      # at the full cap 13 batches would need about 1,150 s
    assert len(caps) == len(SIZES)                                   # every batch still ran
    assert caps[0] == 900 and all(400 <= cap <= 450 for cap in caps[1:])   # an even pace, not a slide down to the floor
    assert 0.9 * 600 <= used <= 600


def test_pacer_gives_every_batch_a_fair_share_when_far_behind():
    caps, steps, used = simulate(150, SIZES, answer_tokens=900)      # the floor alone would need about 13 x 20 s
    assert len(caps) == len(SIZES) and set(caps[1:]) == {200}
    assert all(count >= timebudget.USEFUL_TOKENS for count in steps) and used <= 150


def test_pacer_stops_when_the_minimum_no_longer_fits():
    caps, steps, used = simulate(60, SIZES, answer_tokens=900)
    assert 2 <= len(caps) < len(SIZES) and caps[-1] == 200 and used <= 60
    assert all(count >= timebudget.USEFUL_TOKENS - 1 for count in steps[1:])   # no batch was started for less (-1: rounding)


def test_pacer_decisions():
    clock = Clock()
    budget = timebudget.TimeBudget(RuntimeConfig(time_budget_sec=100), 40, started_at=0.0, clock=clock)
    pacer = timebudget.Pacer(budget, 900, 200, reserve_sec=10)
    first = pacer.decide(10, [10, 10, 10])
    assert first.run and first.max_new_tokens == 900 and first.estimate is None
    assert first.max_time == pytest.approx(90 * 10 / 40 * timebudget.FIRST_BATCH_SHARE)
    clock.now = 60.0
    pacer.record(10, 60.0, 900, capped=True, max_time=first.max_time)
    behind = pacer.decide(10, [10, 10])                       # 30 s left for three batches that took 60 s each
    assert behind.run and behind.lowered and behind.max_new_tokens == 200
    assert behind.max_time == pytest.approx(10.0)             # the fair share: a third of what is left
    assert behind.estimate == pytest.approx(60 * 200 / 900)

    clock.now = 80.0
    assert pacer.honours_max_time and pacer.decide(10, [10]).run       # 10 s left: enough for 64 tokens
    pacer.record(10, 25.0, 200, capped=True, max_time=10.0)            # took 2.5 x what it was granted
    assert not pacer.honours_max_time
    stopped = pacer.decide(10, [10])                                   # now the whole batch has to fit
    assert not stopped.run and "남은 10.0초" in stopped.reason
    clock.now = 95.0
    assert pacer.decide(10, []).reason == "시간 예산 소진"         # nothing left after the reserve


def test_pacer_without_token_counts_uses_the_batch_time():
    clock = Clock()
    budget = timebudget.TimeBudget(RuntimeConfig(time_budget_sec=10), 6, started_at=0.0, clock=clock)
    pacer = timebudget.Pacer(budget, 900, 200)
    pacer.record(2, 3.0, 0)
    clock.now = 3.0
    assert pacer.estimate(2, 900) == pacer.estimate(2, 200) == 3.0
    assert pacer.decide(2, [2]).run                            # 7 s left, 3 s a batch
    clock.now = 8.0
    assert not pacer.decide(2, []).run                         # 2 s left


# ----------------------------------------------------------------------------------------------
# The real path without a model, and without kw.

def test_real_path_without_cuda_gives_fallback_lines(build, case):
    import torch
    if torch.cuda.is_available():
        pytest.skip("CUDA 가 있는 컴퓨터에서는 이 경로를 시험하지 않습니다")
    lines = case.run(build()).lines()
    assert_echo(lines, case.ids, skipped=case.ids)
    assert "CUDA 없음" in case.stdout


def test_real_path_whose_model_cannot_be_loaded_gives_fallback_lines(build, case):
    lines = case.run(build(allow_cpu=True, model_dir="no_such_model", adapter_dir="")).lines()   # no weights anywhere
    assert_echo(lines, case.ids, skipped=case.ids)
    assert "모델을 불러오지 못함" in case.stdout


@pytest.mark.skipif(not (TINY_MODEL / "model.safetensors").is_file(), reason="작은 시험용 모델(data/tiny_qwen3vl)이 없습니다")
def test_real_path_with_the_tiny_random_model_on_cpu(build, case):
    """main.py -> runner -> kw.rt.vlm with real transformers code; the tiny model writes nonsense."""
    lines = case.run(build(model=TINY_MODEL, **TINY_CONFIG)).lines()
    assert set(lines) == set(case.ids)
    assert "생성기 준비: 실제 모델" in case.stdout and "ok 10" in case.stdout
    assert "실패 0회" in case.stdout
    batch_rows = [row for row in case.stdout.splitlines() if row.startswith("[배치 ")]
    assert batch_rows and all("패딩 없음" in row or "패딩 있음" in row for row in batch_rows)   # reported by the generator
    assert sum(int(row.split("] ")[1].split("장")[0]) for row in batch_rows) == 10


def broken_copy(build, base, damage):
    target = base / "broken"
    shutil.copytree(build("echo-c6"), target)
    unlock(target)
    damage(target)
    lock(target)
    return target


@pytest.mark.parametrize("damage", [
    lambda root: shutil.rmtree(root / "kw"),
    lambda root: (root / "kw" / "rt" / "runner.py").write_text("def broken(:\n", encoding="utf-8"),
    lambda root: (root / "kw" / "rt" / "offline.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8"),
    lambda root: (root / "kw" / "rt" / "config.py").write_text("import no_such_module\n", encoding="utf-8"),
], ids=["kw-removed", "runner-syntax-error", "offline-raises", "config-import-error"])
def test_stdlib_fallback_when_kw_cannot_be_imported(build, case, damage):
    lines = case.run(broken_copy(build, case.base, damage)).lines()
    assert_echo(lines, case.ids, skipped=case.ids)
    assert "기본 줄 저장: submission.jsonl 10줄" in case.stdout


def test_postprocess_failure_still_writes_plain_lines(build, case):
    def damage(root):
        (root / "kw" / "rt" / "postprocess.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    lines = case.run(broken_copy(build, case.base, damage)).lines()
    assert_echo(lines, case.ids, skipped=case.ids)
    assert "후처리 모듈을 불러오지 못했습니다" in case.stdout


def test_config_with_an_unknown_key_keeps_the_known_ones(build, case):
    def damage(root):
        path = root / "kw_config.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text(encoding="utf-8")), from_the_future=1)), encoding="utf-8")
    lines = case.run(broken_copy(build, case.base, damage)).lines()
    assert_echo(lines, case.ids)                              # fake_model was still applied
    assert "아는 항목만 적용합니다" in case.stdout


# ----------------------------------------------------------------------------------------------
# Debug output, import graph, template files.

def test_debug_dir_gets_raw_jsonl_and_the_output_folder_stays_clean(build, case):
    debug = case.base / "debug"
    lines = case.run(build("echo-v1h"), env={"KW_DEBUG_DIR": str(debug)}).lines()
    records = [json.loads(row) for row in (debug / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [record["image_id"] for record in records] == case.ids
    for record in records:
        assert {"image_id", "text", "header_probs", "n_new_tokens", "hit_cap", "seconds"} <= set(record)
        assert record["text"].startswith("fall_height: ") and set(record["header_probs"]) == set(fakes.active_codes())
    assert len(lines) == 10


def test_debug_dir_inside_the_output_folder_is_refused(build, case):
    case.run(build("echo-c6"), env={"KW_DEBUG_DIR": str(case.output / "debug")}).lines()
    assert "raw.jsonl 을 쓰지 않습니다" in case.stdout


def test_fake_run_loads_no_module_outside_the_allowed_list(build, case):
    submission = build("echo-v1h")
    driver = case.base / "driver.py"
    driver.write_text(
        "import json, sys\n"
        "sys.dont_write_bytecode = True\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import kw.rt.runner as runner\n"
        "report = runner.run(sys.argv[2], sys.argv[3], sys.argv[1])\n"
        "print('REPORT=' + json.dumps(report['status']))\n"
        "print('MODULES=' + json.dumps(sorted({name.split('.')[0] for name in sys.modules})))\n"
        "print('KW=' + json.dumps(sorted(name for name in sys.modules if name.split('.')[0] == 'kw')))\n",
        encoding="utf-8")
    case.run(submission, script=str(driver), arguments=[str(submission), str(case.input), str(case.output)])
    case.lines()
    found = {key: json.loads(value) for key, _, value in (row.partition("=") for row in case.stdout.splitlines())
             if key in ("REPORT", "MODULES", "KW")}
    assert found["REPORT"] == {"ok": 10}
    third_party = set(found["MODULES"]) - set(sys.stdlib_module_names) - {"kw", "__main__", "__mp_main__"}
    assert third_party <= FAKE_PATH_MODULES, sorted(third_party - FAKE_PATH_MODULES)
    assert "PIL" in third_party                                # the photo check really ran
    assert not {"torch", "transformers", "peft", "numpy"} & third_party
    assert "kw.rt.vlm" not in found["KW"] and "kw.paths" not in found["KW"]
    assert all(name == "kw" or name.startswith("kw.rt") for name in found["KW"])


def imported_roots(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_runtime_sources_import_only_contract_modules(build):
    submission = build("echo-c6")
    allowed = set(sys.stdlib_module_names) | CONTRACT_MODULES | {"kw"}
    assert imported_roots(submission / "main.py") <= set(sys.stdlib_module_names) | {"kw"}
    for name in ("runner.py", "generator.py", "timebudget.py", "offline.py", "fakes.py", "config.py"):
        extra = imported_roots(submission / "kw" / "rt" / name) - allowed
        assert not extra, (name, sorted(extra))
    for name in ("generator.py", "timebudget.py", "offline.py", "config.py"):          # standard library only
        assert imported_roots(submission / "kw" / "rt" / name) <= set(sys.stdlib_module_names) | {"kw"}, name


def test_assembled_folder_and_template(build):
    submission = build("echo-c6")
    names = sorted(entry.name for entry in submission.iterdir())
    assert names == ["README.md", "assets.json", "kw", "kw_config.json", "laws.jsonl", "main.py", "requirements.lock", "wheelhouse"]
    # Through kw.paths (KW_RAW_DIR on Colab): a hard-coded Mac layout would skip this comparison there.
    if (BASELINE_DIR / "requirements.lock").is_file():
        assert (submission / "requirements.lock").read_bytes() == (BASELINE_DIR / "requirements.lock").read_bytes()
    assert not [path for path in submission.rglob("*") if path.name in ("__pycache__", ".DS_Store") or path.suffix == ".pyc"]
    assert not (submission / "kw" / "paths.py").exists()      # dev-only modules are not shipped
    # The organiser's own ZIP rules (kit zipcheck.manifest) accept the folder.
    sys.path.insert(0, str(REPO / "kit_local" / "kit"))
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True       # no __pycache__ next to the kit scripts
    try:
        import zipcheck
        seed, has_lock = zipcheck.manifest(submission)
    finally:
        sys.dont_write_bytecode = keep
        sys.path.remove(str(REPO / "kit_local" / "kit"))
    assert (seed, has_lock) == ("42", True)
    fake_assets = json.loads((submission / "assets.json").read_text(encoding="utf-8"))
    assert [item["kind"] for item in fake_assets["assets"]] == ["data", "data", "library"]     # no model in a fake build
    template = json.loads((REPO / "submission_template" / "assets.json").read_text(encoding="utf-8"))
    assert [item["kind"] for item in template["assets"]] == ["model", "model", "data", "data", "library"]
    adapter = template["assets"][1]
    assert "1,070장" in adapter["revision"] and "26장" in adapter["revision"]
    for item in template["assets"]:
        assert set(item) == {"kind", "name", "source", "revision", "license", "use"} and all(item.values())


def test_assemble_refuses_bad_requests(tmp_path):
    def assemble(*arguments):
        return subprocess.run([PY, "-B", str(ASSEMBLE), *arguments], capture_output=True, text=True, encoding="utf-8", cwd=REPO)

    assert assemble("--out", str(tmp_path / "a"), "--fake-model", "nope").returncode == 1
    assert assemble("--out", str(tmp_path / "b"), "--config-json", '{"batch_size": "16"}').returncode == 1
    assert assemble("--out", str(tmp_path / "c"), "--config-json", '{"unknown_key": 1}').returncode == 1
    assert assemble("--out", str(tmp_path / "d"), "--config-json", '{"model_dir": "../outside"}').returncode == 1
    assert assemble("--out", str(REPO)).returncode == 1
    (tmp_path / "e").mkdir()
    (tmp_path / "e" / "keep.txt").write_text("mine", encoding="utf-8")
    assert assemble("--out", str(tmp_path / "e"), "--force").returncode == 1          # not a folder this tool made
    assert (tmp_path / "e" / "keep.txt").read_text(encoding="utf-8") == "mine"
    assert not any((tmp_path / name).exists() for name in "abcd")
    first = assemble("--out", str(tmp_path / "f"), "--fake-model", "echo-c6")
    assert first.returncode == 0, first.stdout
    assert assemble("--out", str(tmp_path / "f"), "--fake-model", "echo-c6").returncode == 1   # exists: needs --force
    assert assemble("--out", str(tmp_path / "f"), "--fake-model", "echo-v1h", "--force").returncode == 0
    assert json.loads((tmp_path / "f" / "kw_config.json").read_text(encoding="utf-8"))["fake_model"] == "echo-v1h"


def test_assemble_with_model_folders(tmp_path):
    for name in ("model", "adapter"):
        (tmp_path / name / "nested").mkdir(parents=True)
        (tmp_path / name / "config.json").write_text("{}", encoding="utf-8")
        (tmp_path / name / "nested" / "weights.bin").write_bytes(b"\x00" * 1024)
        (tmp_path / name / "__pycache__").mkdir()
        (tmp_path / name / ".DS_Store").write_text("x", encoding="utf-8")
    (tmp_path / "prompt.txt").write_text("시스템 프롬프트", encoding="utf-8")
    done = subprocess.run([PY, "-B", str(ASSEMBLE), "--out", str(tmp_path / "out"), "--model-dir", str(tmp_path / "model"),
                           "--adapter-dir", str(tmp_path / "adapter"), "--prompt", str(tmp_path / "prompt.txt"), "--link", "hard"],
                          capture_output=True, text=True, encoding="utf-8", cwd=REPO)
    assert done.returncode == 0, done.stdout + done.stderr
    out = tmp_path / "out"
    assert (out / "system_prompt.txt").read_text(encoding="utf-8") == "시스템 프롬프트"
    for name in ("base_model", "adapter"):
        assert sorted(str(path.relative_to(out / name)) for path in (out / name).rglob("*") if path.is_file()) == ["config.json", "nested/weights.bin"]
    assert (out / "base_model" / "nested" / "weights.bin").stat().st_nlink == 2          # hard link, not a copy
    assert len(json.loads((out / "assets.json").read_text(encoding="utf-8"))["assets"]) == 5
    assert json.loads((out / "kw_config.json").read_text(encoding="utf-8"))["fake_model"] == ""


# ----------------------------------------------------------------------------------------------
# Small pieces, in process.

def test_read_manifest_and_locate(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (tmp_path / "manifest.jsonl").write_text('{"image_id": "a"}\n\n{"image_id": "B"}\n{"image_id": "a"}\nxx\n{"image_id": "c"}\n', encoding="utf-8")
    (images / "a.jpg").write_bytes(b"x")
    (images / "b.TIF").write_bytes(b"x")
    ids, stats = runner.read_manifest(tmp_path)
    assert ids == ["a", "B", "c"] and (stats["blank"], stats["bad"], stats["duplicates"]) == (1, 1, 1)
    found = runner.locate_images(tmp_path, ids)
    assert {key: path.name for key, path in found.items()} == {"a": "a.jpg", "B": "b.TIF"}
    assert runner.locate_images(tmp_path, ["../a", ".hidden", "", "x/y"]) == {}
    assert runner.read_manifest(tmp_path / "nowhere")[0] == []
    assert runner.ids_from_images(tmp_path) == ["a", "b"]


def test_seed_sources(tmp_path, monkeypatch):
    monkeypatch.delenv("KWATER_SEED", raising=False)
    assert runner.resolve_seed(tmp_path) == (42, "기본값")
    (tmp_path / "assets.json").write_text('{"seed": 7}', encoding="utf-8")
    assert runner.resolve_seed(tmp_path) == (7, "assets.json")
    monkeypatch.setenv("KWATER_SEED", "123")
    assert runner.resolve_seed(tmp_path) == (123, "KWATER_SEED")
    monkeypatch.setenv("KWATER_SEED", "-5")
    assert runner.resolve_seed(tmp_path) == (7, "assets.json")


def test_generator_outputs_are_normalised():
    assert runner._as_out(GenOut("t", {"a": 0.5}, 3, True, "e")) == GenOut("t", {"a": 0.5}, 3, True, "e")
    assert runner._as_out("plain") == GenOut("plain")
    assert runner._as_out(None) == GenOut(None)
    assert runner._as_out({"text": b"\xec\x95\x88", "n_new_tokens": "7", "hit_cap": 1}) == GenOut("안", None, 7, True, "")
    assert runner._as_out(GenOut(5, "not a dict", -3)).text == "5"
    assert "out of memory" not in runner._as_out(GenOut(None, error="CUDA out of memory. Tried")).error
    with pytest.raises(ValueError):
        runner._checked_outs(["a"], 2)
    with pytest.raises(TypeError):
        runner._checked_outs(None, 1)


def test_a_broken_batch_plan_falls_back_to_chunks():
    items = [(str(number), Path(f"{number}.jpg")) for number in range(5)]

    class Plan:
        def __init__(self, plan):
            self.plan = plan

        def plan_batches(self, items, batch_size):
            return self.plan(items)

    assert runner.plan_batches(Plan(lambda found: [found[:3]]), items, 2) == chunk(items, 2)            # photos missing
    assert runner.plan_batches(Plan(lambda found: [found, found[:1]]), items, 2) == chunk(items, 2)     # a photo twice
    assert runner.plan_batches(Plan(lambda found: 1 / 0), items, 2) == chunk(items, 2)                  # the plan raises
    reordered = runner.plan_batches(Plan(lambda found: [found[3:], found[:3]]), items, 2)                # valid: kept, cut to size
    assert reordered == [items[3:5], items[0:2], items[2:3]]


def test_fallback_sentence_is_the_same_everywhere():
    from kw.rt import postprocess
    main_source = (REPO / "submission_template" / "main.py").read_text(encoding="utf-8")
    assert runner.FALLBACK_SCENE == postprocess.FALLBACK_SCENE
    assert f'FALLBACK_SCENE = "{runner.FALLBACK_SCENE}"' in main_source


def test_plain_writer_replaces_links_and_survives_odd_ids(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "other").write_text("keep", encoding="utf-8")
    os.link(tmp_path / "other", out / "submission.jsonl")
    ids = ["0" * 32, "깨진\ud800id", 7]
    path = runner._write_plain(str(out), runner._plain_lines(ids))
    assert os.stat(path).st_nlink == 1 and (tmp_path / "other").read_text(encoding="utf-8") == "keep"
    rows = [json.loads(row) for row in Path(path).read_text(encoding="utf-8").splitlines()]
    assert [row["image_id"] for row in rows] == ids
    assert kitcheck.validate_file(ids[:1], path).n_valid == 1


def test_exceptions_whose_str_raises_are_still_described():
    class Unprintable(Exception):
        def __str__(self):
            raise RuntimeError("str() raises")

    class Unprintable2(BaseException):
        def __str__(self):
            raise KeyboardInterrupt()

        def __repr__(self):
            raise RuntimeError("repr() raises too")

    for exc, memory in ((Unprintable(), False), (Unprintable("CUDA out of memory"), True), (Unprintable2(), False)):
        text = runner._describe(exc)
        assert isinstance(text, str) and text
        assert runner.is_memory_error(exc) is memory      # read from repr() when str() raises
    assert runner._clean(Unprintable()).startswith("Unprintable")      # falls back to repr()
    assert runner._clean(Unprintable2()) == "<표시할 수 없는 값>"


@pytest.mark.parametrize("kind, name", [("WEBP", "photo.webp"), ("GIF", "photo.jpg"), ("TIFF", "photo.jpg")])
def test_check_image_reads_webp_gif_and_tiff(tmp_path, kind, name):
    from PIL import Image
    frames = [Image.new("RGB", (96, 64), (step * 60, 10, 10)) for step in range(3)]
    frames[0].save(tmp_path / name, kind, save_all=True, append_images=frames[1:])      # several frames: the first is used
    assert runner.check_image(tmp_path / name, 150_000_000) == (True, "", (96, 64))
    assert runner.check_image(tmp_path / name, 96 * 64 - 1)[0] is False                 # the pixel limit still applies


def test_clear_result_makes_room_for_a_fresh_file(tmp_path):
    cases = {"read_only": 0o444, "folder": None, "link": "link", "fifo": "fifo", "writable": 0o644}
    for name, kind in cases.items():
        folder = tmp_path / name
        folder.mkdir()
        target = folder / "submission.jsonl"
        if kind is None:
            (target / "inner").mkdir(parents=True)
        elif kind == "link":
            (folder / "elsewhere").write_text("keep", encoding="utf-8")
            os.symlink(folder / "elsewhere", target)
        elif kind == "fifo":
            os.mkfifo(target)
        else:
            target.write_text("old", encoding="utf-8")
            os.chmod(target, kind)
        runner._clear_result(str(target))
        if name == "writable":
            assert target.read_text(encoding="utf-8") == "old"       # overwritten in place later, not removed
        else:
            assert not os.path.lexists(target), name
        runner._write_plain(str(folder), runner._plain_lines(["a"]))
        assert target.is_file() and not target.is_symlink() and os.stat(target).st_nlink == 1
    assert (tmp_path / "link" / "elsewhere").read_text(encoding="utf-8") == "keep"


def test_memory_errors_are_recognised_and_reworded():
    class OutOfMemoryError(RuntimeError):
        pass

    for exc in (OutOfMemoryError("x"), RuntimeError("CUDA out of memory. Tried to allocate"), MemoryError(),
                RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate")):
        assert runner.is_memory_error(exc)
        assert not any(word in runner._describe(exc) for word in E05_WORDS)
    assert not runner.is_memory_error(ValueError("bad shape"))
