"""Adversarial tests for the entry point, the runner, the time budget and the packing tools (independent verifier, 2026-11-28).

    .venv/bin/python -m pytest tests/adversarial/test_adv_runner_pack.py -q              # known defects show as xfailed
    .venv/bin/python -m pytest tests/adversarial/test_adv_runner_pack.py -q --runxfail   # known defects show as failures

Targets: submission_template/main.py, kw/rt/{runner,timebudget,offline,fakes,vlm}.py, tools/assemble_submission.py,
tools/pack_zip.py. A submission folder is assembled with a fake model and main.py is run the way the server runs it;
verdicts come from the organiser's check_output.py and check_zip.py.

Part 1 holds what could not be broken (these tests pass): odd photos, a hostile environment, generators that raise or
answer with hostile objects, hangs that release the GIL, the pacing arithmetic under a fuzzed generator model, a run
under the verifier's own audit hook with the real torch / transformers / peft imports, and the packed ZIP through the
kit's check_zip.py.

Part 2 reproduces the defects found at commit 42e9739. Each test states the behaviour that would be right and is
marked xfail(strict=True): the suite stays green while the defect is open and turns red (XPASS) when it is fixed,
which is the signal to delete the marker. The reason string starts with the severity.
The runtime fixer (2026-11-28) deleted the markers of what it fixed (issues R1-R10). Part 1 changed with it: the audit
allows the one os.fork of the generation child, an animated GIF now reaches the model, the stand-in layout declares its
own model in assets.json, and a file someone else left in the output folder is reported, not deleted.
"""

import hashlib
import json
import os
import random
import resource
import shutil
import signal
import stat
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from kw import kitcheck
from kw.paths import BASELINE_DIR, DATA, KIT_DIR, LAWS_JSONL, REPO
from kw.rt import fakes, runner, timebudget
from kw.rt.config import RuntimeConfig

sys.path.insert(0, str(REPO / "tools"))
import pack_zip  # noqa: E402

PY = sys.executable
AUDIT = Path(__file__).with_name("adv_audit_run.py")
KIT_CHECK_ZIP = KIT_DIR / "kit" / "check_zip.py"
TINY_MODEL = DATA / "tiny_qwen3vl"
TOKEN = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYzAbCdEfGh"          # the shape of a token, not a real one

pytestmark = pytest.mark.skipif(not (BASELINE_DIR / "wheelhouse").is_dir(), reason="운영사 베이스라인의 wheelhouse 가 없습니다")


def defect(severity, text):
    return pytest.mark.xfail(strict=True, reason=f"{severity}: {text}")


def image_id(name):
    return hashlib.md5(name.encode("utf-8")).hexdigest()


def unlock(path):
    for folder, _, files in os.walk(path):
        os.chmod(folder, stat.S_IMODE(os.lstat(folder).st_mode) | 0o700)
        for name in files:
            target = os.path.join(folder, name)
            if not os.path.islink(target):
                os.chmod(target, stat.S_IMODE(os.lstat(target).st_mode) | 0o600)


# ----------------------------------------------------------------------------------------------
# Fixtures: assembled folders (never modified; tests that damage one work on a copy).

HOSTILE_FAKES = r'''

# ---- hostile fakes appended by tests/adversarial/test_adv_runner_pack.py (test copy only) ----
import os as _os
import threading as _threading


class _BadStr(Exception):
    def __str__(self):
        raise RuntimeError("str() of this exception raises")


class _BadStrBase(BaseException):
    def __str__(self):
        raise RuntimeError("str() of this exception raises")


class _Evil:
    def __str__(self):
        raise RuntimeError("evil str")
    __repr__ = __str__

    def __bool__(self):
        raise RuntimeError("evil bool")


class _Pairs(EchoC6):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls = 0

    def plan_batches(self, items, batch_size):
        return chunk(items, 2)


class HInitRaise(EchoC6):
    def __init__(self, cfg):
        raise RuntimeError("init fails")


class HInitBaseExc(EchoC6):
    def __init__(self, cfg):
        raise KeyboardInterrupt()


class HRaiseAll(EchoC6):
    def plan_batches(self, items, batch_size):
        raise RuntimeError("plan fails")

    def generate(self, batch, max_new_tokens, max_time):
        raise RuntimeError("generate fails")


class HGenBaseExc(_Pairs):
    def generate(self, batch, max_new_tokens, max_time):
        self.calls += 1
        if self.calls == 3:
            raise KeyboardInterrupt()
        return super().generate(batch, max_new_tokens, max_time)


class HBadStr(_Pairs):
    def generate(self, batch, max_new_tokens, max_time):
        self.calls += 1
        if self.calls == 3:
            raise _BadStr()
        return super().generate(batch, max_new_tokens, max_time)


class HBadStrBase(_Pairs):
    def generate(self, batch, max_new_tokens, max_time):
        self.calls += 1
        if self.calls == 3:
            raise _BadStrBase()
        return super().generate(batch, max_new_tokens, max_time)


class HHostileOuts(EchoC6):
    def plan_batches(self, items, batch_size):
        return chunk(items, 4)

    def generate(self, batch, max_new_tokens, max_time):
        deep = cur = {}
        for _ in range(50_000):
            cur["hazards"] = {}
            cur = cur["hazards"]
        ring = []
        ring.append(ring)
        ringd = {"scene_state": "hazard", "hazards": []}
        ringd["hazards"].append(ringd)
        kinds = [
            lambda: GenOut(_Evil(), None, 0, False, ""),
            lambda: GenOut(deep, None, 0, False, ""),
            lambda: GenOut(ring, None, 0, False, ""),
            lambda: GenOut(ringd, None, 0, False, ""),
            lambda: GenOut(b"\xff\xfe\x00{", None, "many", False, ""),
            lambda: GenOut(float("nan"), {"x": _Evil()}, float("nan"), False, ""),
            lambda: GenOut({1: 2, None: 3, ("a",): 4}, None, float("inf"), False, ""),
            lambda: GenOut("x" * 2_000_000, None, -5, False, ""),
            lambda: GenOut("{}", None, 0, _Evil(), ""),
            lambda: GenOut("{}", None, 0, False, _Evil()),
            lambda: {"text": {"scene_state": "hazard", "hazards": [{"code": _Evil()}]}},
            lambda: {"text": {"scene_state": "hazard", "hazards": {"fall_height": float("nan"), "other": [ring]}}},
            lambda: _Evil(),
            lambda: {"scene_state": "hazard", "hazards": [{"code": "other", "evidence": {"a": 1}, "prevention": ["x"],
                                                          "likelihood_score": [9], "severity_score": {"k": 1}}]},
        ]
        return [kinds[_rank(image_id, "hostile:") % len(kinds)]() for image_id, _ in batch]


class _AttrBomb:
    def __getattr__(self, name):
        raise RuntimeError("attribute access raises: " + name)


class HAttrRaise(EchoC6):
    @property
    def last_batch_info(self):
        raise RuntimeError("last_batch_info raises")

    def generate(self, batch, max_new_tokens, max_time):
        return [_AttrBomb() for _ in batch]


class HPlanHostile(EchoC6):
    def plan_batches(self, items, batch_size):
        return [[None], [(["unhashable"], items[0][1])], items, items]


class HPlanHang(EchoC6):
    def plan_batches(self, items, batch_size):
        time.sleep(3600)


class HInitHang(EchoC6):
    def __init__(self, cfg):
        time.sleep(3600)


class HCloseStdout(EchoC6):
    def generate(self, batch, max_new_tokens, max_time):
        sys.stdout.close()
        sys.stderr.close()
        return super().generate(batch, max_new_tokens, max_time)


class HChdirThread(EchoC6):
    def generate(self, batch, max_new_tokens, max_time):
        _os.chdir("/")
        _threading.Thread(target=time.sleep, args=(3600,)).start()      # a non-daemon thread left behind
        print("CUDA out of memory. OutOfMemoryError", flush=True)       # the words the kit greps for after a failure
        return super().generate(batch, max_new_tokens, max_time)


class HMemory(EchoC6):
    def generate(self, batch, max_new_tokens, max_time):
        raise MemoryError()


class HRecursion(EchoC6):
    def generate(self, batch, max_new_tokens, max_time):
        def dive(n):
            return dive(n + 1)
        return dive(0)


class HWrongCount(EchoC6):
    def generate(self, batch, max_new_tokens, max_time):
        return super().generate(batch, max_new_tokens, max_time) * 2


class HKilled(_Pairs):
    """The third call dies the way an out-of-memory kill ends a process: SIGKILL, no handler runs."""
    def generate(self, batch, max_new_tokens, max_time):
        self.calls += 1
        if self.calls == 3:
            _os.kill(_os.getpid(), 9)
        return super().generate(batch, max_new_tokens, max_time)


class HGilHang(_Pairs):
    """The second call does not return for minutes and never releases the GIL (one long C call)."""
    def generate(self, batch, max_new_tokens, max_time):
        self.calls += 1
        if self.calls == 2:
            import re
            re.match(r"(a+)+$", "a" * 40 + "b")
        return super().generate(batch, max_new_tokens, max_time)


FAKES.update({
    "h-init-raise": HInitRaise, "h-init-baseexc": HInitBaseExc, "h-raise-all": HRaiseAll, "h-gen-baseexc": HGenBaseExc,
    "h-badstr": HBadStr, "h-badstr-base": HBadStrBase, "h-hostile-outs": HHostileOuts, "h-attr-raise": HAttrRaise,
    "h-plan-hostile": HPlanHostile, "h-plan-hang": HPlanHang, "h-init-hang": HInitHang, "h-close-stdout": HCloseStdout,
    "h-chdir-thread": HChdirThread, "h-memory": HMemory, "h-recursion": HRecursion, "h-wrong-count": HWrongCount,
    "h-killed": HKilled, "h-gil-hang": HGilHang,
})
'''


@pytest.fixture(scope="session")
def workshop(tmp_path_factory):
    root = tmp_path_factory.mktemp("adv_runner_pack")
    with open(LAWS_JSONL, encoding="utf-8") as handle:
        (root / "laws_head.jsonl").write_text("".join(line for _, line in zip(range(20), handle)), encoding="utf-8")
    (root / "prompt.txt").write_text("현장사진의 위험요인을 지정된 JSON 하나로 답한다.\n", encoding="utf-8")
    yield root
    unlock(root)


@pytest.fixture(scope="session")
def fake_sub(workshop):
    """Fake-model submission folder (echo-v1h), exactly as tools/assemble_submission.py builds it."""
    pack_zip.assemble_submission.assemble(workshop / "fake", fake_model="echo-v1h", laws=workshop / "laws_head.jsonl")
    return workshop / "fake"


@pytest.fixture(scope="session")
def hostile_sub(workshop, fake_sub):
    """A copy of the fake folder whose kw/rt/fakes.py also knows the hostile generators above (KW_FAKE_MODEL picks one)."""
    target = workshop / "hostile"
    shutil.copytree(fake_sub, target)
    with open(target / "kw" / "rt" / "fakes.py", "a", encoding="utf-8") as handle:
        handle.write(HOSTILE_FAKES)
    return target


def write_safetensors(path, n_bytes=64):
    """A valid safetensors file: a header that describes one tensor of n_bytes, then the data."""
    header = json.dumps({"__metadata__": {"format": "pt"},
                         "w": {"dtype": "U8", "shape": [n_bytes], "data_offsets": [0, n_bytes]}}).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(n_bytes))


@pytest.fixture(scope="session")
def real_layout(workshop):
    """A real-model layout made of small stand-in files that passes every packing check (no model is loaded)."""
    model = workshop / "stand_in_model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}), encoding="utf-8")
    (model / "preprocessor_config.json").write_text(json.dumps({"patch_size": 16}), encoding="utf-8")
    (model / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer"}), encoding="utf-8")
    (model / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")
    (model / "chat_template.json").write_text(json.dumps({"chat_template": "{{ messages }}"}), encoding="utf-8")
    write_safetensors(model / "model.safetensors")
    assets = json.loads((REPO / "submission_template" / "assets.json").read_text(encoding="utf-8"))
    assets["assets"][0].update(name="시험용 대역 모델", source="이 시험이 만든 작은 파일", revision="test", use="포장 점검 시험(어댑터 없음)")
    del assets["assets"][1]
    (workshop / "stand_in_assets.json").write_text(json.dumps(assets, ensure_ascii=False), encoding="utf-8")
    pack_zip.assemble_submission.assemble(workshop / "real", model_dir=model, prompt=workshop / "prompt.txt",
                                          laws=workshop / "laws_head.jsonl", assets_json=workshop / "stand_in_assets.json")
    report = pack_zip.run_checks(pack_zip.FolderTree(workshop / "real"))
    assert report.ok, [problem.message for problem in report.problems]
    return workshop / "real"


class Run:
    """One run of main.py: own input, output and scratch (HOME = TMPDIR) folders below base."""

    def __init__(self, base, n=6, sizes=((96, 64), (128, 96), (64, 64))):
        from PIL import Image
        self.base = Path(base)
        self.input, self.output, self.home = self.base / "input", self.base / "output", self.base / "scratch"
        (self.input / "images").mkdir(parents=True)
        self.home.mkdir()
        self.ids = [image_id(f"{self.base.name}-{number}") for number in range(n)]
        for number, one in enumerate(self.ids):
            Image.new("RGB", sizes[number % len(sizes)], (120, 130, 140)).save(self.input / "images" / f"{one}.jpg", "JPEG")
        self.manifest(self.ids)

    def manifest(self, ids):
        self.ids = list(ids)
        (self.input / "manifest.jsonl").write_text("".join(json.dumps({"image_id": one}) + "\n" for one in ids), encoding="utf-8")

    def run(self, submission, env=None, drop=(), timeout=120, pre=None, wrapper=()):
        environment = {"PATH": "/usr/bin:/bin", "HOME": str(self.home), "TMPDIR": str(self.home),
                       "KWATER_SEED": "42", "PYTHONHASHSEED": "42"}
        environment.update(env or {})
        for name in drop:
            environment.pop(name, None)
        command = [PY, *wrapper, "main.py", "--input-dir", str(self.input), "--output-dir", str(self.output)]
        started = time.monotonic()
        done = subprocess.run(command, cwd=submission, env=environment, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout, preexec_fn=pre)
        self.seconds = time.monotonic() - started
        self.returncode, self.log = done.returncode, done.stdout + done.stderr
        return self

    def assert_all_valid(self):
        """Exit code 0, one file, and the organiser's script counts every manifest id as valid."""
        assert self.returncode == 0, self.log[-2000:]
        assert sorted(os.listdir(self.output)) == ["submission.jsonl"], self.log[-2000:]
        verdict = kitcheck.run_kit_script(self.input, self.output)
        assert verdict.all_valid and verdict.total == len(self.ids), verdict.stdout + self.log[-2000:]
        return self

    def lines(self):
        rows = [json.loads(row) for row in (self.output / "submission.jsonl").read_text(encoding="utf-8").splitlines()]
        return {row["image_id"]: row for row in rows}

    def echo_kept(self):
        """(kept, wanted): hazard photos that carry the echo fake's answer."""
        lines = self.lines()
        wanted = [one for one in self.ids if fakes.expected_codes(one, RuntimeConfig())]
        kept = [one for one in wanted if list(lines[one]["hazards"]) == fakes.expected_codes(one, RuntimeConfig())]
        return len(kept), len(wanted)


@pytest.fixture
def case(tmp_path):
    made = Run(tmp_path / "case")
    yield made
    unlock(tmp_path)


# ==============================================================================================
# Part 1. What could not be broken.

def test_odd_photos_never_cost_the_run(fake_sub, tmp_path):
    """Zero-byte, text, CMYK, grey, palette, animated, EXIF-rotated, MPO, truncated, unreadable and linked photos."""
    from PIL import Image
    made = Run(tmp_path / "odd", n=1)
    images, expect = made.input / "images", {}

    def new(name, usable=True, extension=".jpg"):
        one = image_id(name)
        expect[one] = usable
        return images / (one + extension)

    base = Image.new("RGB", (96, 64), (120, 130, 140))
    new("zero-byte", False).write_bytes(b"")
    new("text", False).write_text("사진이 아니라 글입니다.\n" * 40, encoding="utf-8")
    base.convert("CMYK").save(new("cmyk"), "JPEG")
    base.convert("L").save(new("grey"), "JPEG")
    base.convert("P").save(new("palette"), "PNG")
    base.convert("1").save(new("bilevel"), "PNG")
    Image.new("I;16", (96, 64), 30000).save(new("16-bit"), "PNG")
    frames = [Image.new("RGB", (96, 64), (step * 60, 10, 10)) for step in range(3)]
    frames[0].save(new("animated-png"), "PNG", save_all=True, append_images=frames[1:], duration=50, loop=0)
    frames[0].save(new("animated-gif"), "GIF", save_all=True, append_images=frames[1:], duration=50, loop=0)   # first frame (R7)
    frames[0].save(new("multi-picture-jpeg"), "MPO", save_all=True, append_images=frames[1:])
    for orientation in (3, 5, 6, 8, 99):
        exif = Image.Exif()
        exif[0x0112] = orientation
        Image.new("RGB", (200, 80)).save(new(f"exif-{orientation}"), "JPEG", exif=exif)
    Image.new("RGB", (1, 1)).save(new("one-pixel"), "JPEG")
    Image.new("RGB", (3000, 8)).save(new("thin"), "JPEG")
    noisy = new("truncated", False)
    Image.effect_noise((640, 480), 60).convert("RGB").save(noisy, "JPEG", quality=90)
    noisy.write_bytes(noisy.read_bytes()[:noisy.stat().st_size // 2])
    os.symlink(images / (image_id("cmyk") + ".jpg"), new("symlink"))
    os.symlink(images / "nowhere.jpg", new("dangling-symlink", False))
    locked = new("mode-000", False)
    base.save(locked, "JPEG")
    os.chmod(locked, 0)
    made.manifest(list(expect))
    made.run(fake_sub).assert_all_valid()
    refused = {one for one in expect
               if any(one in row and ("읽을 수 없는 사진" in row or "사진 없음" in row) for row in made.log.splitlines())}
    assert refused == {one for one, usable in expect.items() if not usable}
    assert f"사진 점검: {sum(expect.values())}/{len(expect)}장" in made.log


# TMPDIR is always set here: without it the run uses the system's temporary folder and would leave an (empty)
# kw_cache folder there. Tried by hand: exit code 0, all ids valid, "임시 폴더 /tmp".
@pytest.mark.parametrize("env, drop", [
    ({}, ("HOME",)), ({}, ("PATH", "HOME", "KWATER_SEED", "PYTHONHASHSEED")),
    ({"KWATER_SEED": ""}, ()), ({"KWATER_SEED": "9" * 40}, ()), ({"KWATER_SEED": "9" * 5000}, ()), ({"KWATER_SEED": "-1"}, ()),
    ({"KWATER_SEED": "4.2e1"}, ()), ({"KWATER_SEED": "4294967296"}, ()), ({"KWATER_SEED": "seed"}, ()),
    ({"KW_BATCH_SIZE": "sixteen", "KW_MAX_NEW_TOKENS": "", "KW_TIME_BUDGET_SEC": "nan"}, ()),
], ids=["no-HOME", "only-TMPDIR", "seed-empty", "seed-40-digits", "seed-5000-digits", "seed-negative",
        "seed-float", "seed-2^32", "seed-text", "garbage-KW-variables"])
def test_hostile_environment(fake_sub, case, env, drop):
    case.run(fake_sub, env=env, drop=drop).assert_all_valid()
    assert case.echo_kept()[0] == case.echo_kept()[1]                 # and the answers are the model's, not fallback lines
    if "KWATER_SEED" in env or "KWATER_SEED" in drop:
        assert "시드 42 (assets.json)" in case.log


def test_seed_at_the_upper_bound_is_used(fake_sub, case):
    case.run(fake_sub, env={"KWATER_SEED": "4294967295"}).assert_all_valid()
    assert "시드 4294967295 (KWATER_SEED)" in case.log


@pytest.mark.parametrize("state", ["read_only", "missing", "a_file"])
def test_unusable_tmpdir_does_not_stop_the_run(fake_sub, case, state):
    tmp = case.base / "tmp"
    if state == "read_only":
        tmp.mkdir()
        os.chmod(tmp, 0o555)
    elif state == "a_file":
        tmp.write_text("not a folder", encoding="utf-8")
    case.run(fake_sub, env={"TMPDIR": str(tmp), "HOME": str(tmp)}).assert_all_valid()


def test_file_size_quota_of_64_kib_is_enough(fake_sub, case):
    """RLIMIT_FSIZE stands in for a tiny tmpfs: no file of the run may grow past 64 KiB, and TMPDIR stays empty."""
    def limit():
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024, 64 * 1024))
    case.run(fake_sub, pre=limit).assert_all_valid()
    written = [path for path in case.home.rglob("*") if path.is_file()]
    assert written == [] and sorted(entry.name for entry in case.home.iterdir()) == ["kw_cache"]


@pytest.mark.parametrize("state", ["stale_other_ids", "hard_link", "fifo", "symlinked_output_folder", "nested_missing"])
def test_output_states_that_are_handled(fake_sub, case, state):
    if state == "stale_other_ids":
        case.output.mkdir()
        (case.output / "submission.jsonl").write_text('{"image_id":"x"}\n' * 500, encoding="utf-8")
    elif state == "hard_link":
        case.output.mkdir()
        (case.base / "elsewhere.txt").write_text("keep me\n", encoding="utf-8")
        os.link(case.base / "elsewhere.txt", case.output / "submission.jsonl")
    elif state == "fifo":
        case.output.mkdir()
        os.mkfifo(case.output / "submission.jsonl")
    elif state == "symlinked_output_folder":
        (case.base / "real_out").mkdir()
        os.symlink(case.base / "real_out", case.output)
    elif state == "nested_missing":
        case.output = case.base / "a" / "b" / "output"
    case.run(fake_sub, timeout=60).assert_all_valid()
    if state == "hard_link":
        assert (case.base / "elsewhere.txt").read_text(encoding="utf-8") == "keep me\n"


@pytest.mark.parametrize("fake, kept_all", [
    ("h-init-raise", False), ("h-init-baseexc", False), ("h-raise-all", False), ("h-hostile-outs", False),
    ("h-attr-raise", False), ("h-plan-hostile", True), ("h-close-stdout", True), ("h-chdir-thread", True),
    ("h-memory", False), ("h-recursion", False), ("h-wrong-count", False), ("h-gen-baseexc", False),
])
def test_hostile_generators_never_cost_the_run(hostile_sub, tmp_path, fake, kept_all):
    made = Run(tmp_path / fake, n=10)
    made.run(hostile_sub, env={"KW_FAKE_MODEL": fake}).assert_all_valid()
    if kept_all:
        assert made.echo_kept()[0] == made.echo_kept()[1]
    assert "OutOfMemoryError" not in made.log.replace("CUDA out of memory. OutOfMemoryError", "")   # only the fake's own print
    unlock(tmp_path)


@pytest.mark.parametrize("fake", ["h-plan-hang", "h-init-hang"])
def test_hangs_that_release_the_gil_are_cut_off(hostile_sub, tmp_path, fake):
    made = Run(tmp_path / fake, n=6)
    made.run(hostile_sub, env={"KW_FAKE_MODEL": fake, "KW_TIME_BUDGET_SEC": "3", "KW_HARD_STOP_GRACE_SEC": "2"}, timeout=60)
    made.assert_all_valid()
    assert "강제 종료" in made.log and made.seconds < 3 + 1.5 + 3     # budget + grace (half the budget at most) + start-up


def test_budget_arithmetic_for_200_and_300_photos():
    cfg = RuntimeConfig()
    for photos, limit in ((200, 1800), (300, 3600)):
        budget = timebudget.TimeBudget(cfg, photos)
        grace = min(cfg.hard_stop_grace_sec, 0.5 * budget.total)
        assert budget.limit == limit and budget.total == limit - cfg.install_allowance_sec - cfg.safety_margin_sec
        # the hard stop, counted from process start, plus the whole install allowance, is still inside the limit
        assert budget.total + grace + cfg.install_allowance_sec <= limit - 100


def _paced_run(n_images, sizes, load_sec, overhead_16, step_16, lengths, full=900, floor=200):
    """A generator with a fixed overhead per batch that checks max_time between decode steps."""
    now = [0.0]
    budget = timebudget.TimeBudget(RuntimeConfig(), n_images, started_at=0.0, clock=lambda: now[0])
    pacer = timebudget.Pacer(budget, full, floor, min(5, 0.05 * budget.total))
    now[0] = load_sec
    skipped, overhead_max = 0, 0.0
    for index, size in enumerate(sizes):
        decision = pacer.decide(size, sizes[index + 1:])
        if not decision.run:
            skipped = sum(sizes[index:])
            break
        overhead, step = overhead_16 * size / 16, step_16 * (size / 16) ** 0.5
        overhead_max = max(overhead_max, overhead + step)
        want = min(lengths[index], decision.max_new_tokens)
        steps = min(want, max(1, int((decision.max_time - overhead) / step) + 1))
        seconds = overhead + steps * step
        now[0] += seconds
        pacer.record(size, seconds, steps, steps < lengths[index], decision.max_time)
    return budget.total, now[0], skipped, overhead_max


def test_pacer_fuzz_stays_inside_the_budget_and_does_not_drop_photos_early():
    rng = random.Random(20261128)
    for _ in range(4000):
        n = rng.choice((200, 300, 57, 10))
        if rng.random() < 0.4:
            size = rng.choice((4, 8, 12, 16))
            sizes = [size] * (n // size) + ([n % size] if n % size else [])
        else:                                           # grid grouping: full batches first, then leftovers
            sizes, left = [], n
            while left:
                sizes.append(min(left, rng.choice((16, 16, 16, 9, 5, 3, 2, 1, 1))))
                left -= sizes[-1]
            sizes.sort(reverse=True)
        lengths = [rng.choice((40, 150, 300, 420, 900)) for _ in sizes]
        total, used, skipped, overhead = _paced_run(n, sizes, rng.choice((30, 90, 300, 900)), rng.choice((1.0, 4.0, 10.0, 30.0)),
                                                    rng.choice((0.02, 0.05, 0.1, 0.2, 0.5)), lengths)
        assert used <= total + overhead, (n, sizes[:5], used, total)
        assert not (skipped and total - used > 0.15 * total), (n, sizes[:5], used, total, skipped)


def _audit(submission, made, env=None, timeout=300):
    log = made.base / "audit.jsonl"
    made.run(submission, env=env, timeout=timeout, wrapper=(str(AUDIT), str(log), "--"))
    sys.path.insert(0, str(AUDIT.parent))
    try:
        import adv_audit_run
    finally:
        sys.path.pop(0)
    return adv_audit_run.read_events(log)


def _interpreter_roots():
    import site
    import sysconfig
    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, *sysconfig.get_paths().values(), *site.getsitepackages()}
    return [os.path.realpath(root) for root in roots]


def _under(path, roots):
    real = os.path.realpath(path)
    return any(real == root or real.startswith(root.rstrip("/") + "/") for root in roots)


def _judge_events(events, submission, made):
    """(network, process, writes outside, listings outside, reads outside) by the verifier's own classification."""
    writable = [os.path.realpath(path) for path in (made.output, made.home)]
    readable = writable + [os.path.realpath(path) for path in (made.input, submission)]
    interpreter = _interpreter_roots() + [os.path.realpath(AUDIT.parent)]
    network = [event for event in events if event["kind"] == "network"]
    process = [event for event in events if event["kind"] in ("process", "chdir", "hook_error")]
    writes = [(event["event"], path) for event in events if event["kind"] == "write" for path in event["paths"]
              if not path.startswith("<fd") and path not in ("/dev/null", "/dev/tty") and not _under(path, writable)]
    listings = [(event["event"], path) for event in events if event["kind"] == "list" for path in event["paths"]
                if not _under(path, readable) and not _under(path, interpreter)]
    reads = sorted({path for event in events if event["kind"] == "read" for path in event["paths"]
                    if not path.startswith("<fd") and path not in ("/dev/null", "/dev/urandom", "/dev/random")
                    and not _under(path, readable) and not _under(path, interpreter)})
    return network, process, writes, listings, reads


def _assert_clean(events, submission, made):
    network, process, writes, listings, reads = _judge_events(events, submission, made)
    # The only network event allowed is urllib3's IPv6 probe at import, refused in Python before any system call.
    assert all(event["event"] == "socket.__new__" for event in network) and len(network) <= 1, network
    assert not any(name in event["event"] for event in network for name in ("getaddrinfo", "gethostby", "connect", "sendto")), network
    assert f"막은 네트워크 호출 {len(network)}건" in made.log
    # The runner forks one child for model loading and generation (R3); nothing is executed.
    assert [event["event"] for event in process] == ["os.fork"], process
    assert writes == [] and listings == [], (writes, listings)
    # Library defaults outside the four folders: torch reads its own memory map, platform reads the macOS version file.
    odd = [path for path in reads if not path.startswith(("/proc/", "/sys/")) and path != "/System/Library/CoreServices/SystemVersion.plist"]
    assert odd == [], odd
    assert [path for path in made.home.rglob("*") if path.is_file()] == []           # nothing was written into TMPDIR


def test_own_audit_hook_fake_run_with_real_imports(fake_sub, case):
    events = _audit(fake_sub, case, env={"KW_FAKE_IMPORT_CHECK": "1"})
    case.assert_all_valid()
    for name in ("torch", "transformers", "peft", "accelerate", "tokenizers", "huggingface_hub"):
        assert f"import check: {name} " in case.log and f"import check: {name} FAILED" not in case.log
    assert sum(event["kind"] == "read" for event in events) > 1000                    # the recorder really saw the imports
    _assert_clean(events, fake_sub, case)


@pytest.mark.skipif(not (TINY_MODEL / "model.safetensors").is_file(), reason="작은 시험용 모델(data/tiny_qwen3vl)이 없습니다")
def test_own_audit_hook_tiny_model_through_vlm(workshop, tmp_path):
    submission = workshop / "tiny"
    if not submission.exists():
        pack_zip.assemble_submission.assemble(
            submission, model_dir=TINY_MODEL, prompt=workshop / "prompt.txt", laws=workshop / "laws_head.jsonl",
            config={"allow_cpu": True, "max_new_tokens": 24, "batch_size": 4, "max_pixels": 65536, "min_pixels": 16384})
    made = Run(tmp_path / "tiny")
    events = _audit(submission, made)
    made.assert_all_valid()
    assert "생성기 준비: 실제 모델" in made.log and "실행 요약: ok 6" in made.log and "패딩 없음" in made.log
    _assert_clean(events, submission, made)
    unlock(tmp_path)


def test_packed_zip_passes_the_kits_check_zip(tmp_path):
    report = pack_zip.pack("adv_check", tmp_path / "adv_check.zip", allow_fake=True, keep_folder=True, fake_model="echo-v1h")
    assert report.ok, [problem.message for problem in report.problems]
    destination = tmp_path / "unpacked"
    destination.mkdir()
    done = subprocess.run([PY, "-I", "-B", str(KIT_CHECK_ZIP), str(tmp_path / "adv_check.zip"), str(destination)],
                          capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0 and done.stdout.strip() == "seed=42 lock=1", done.stdout + done.stderr
    packed = {path.relative_to(tmp_path / "adv_check").as_posix(): path.read_bytes()
              for path in (tmp_path / "adv_check").rglob("*") if path.is_file()}
    unpacked = {path.relative_to(destination).as_posix(): path.read_bytes() for path in destination.rglob("*") if path.is_file()}
    assert packed == unpacked and "main.py" in unpacked


def _checks_failed(folder, allow_fake=True):
    return pack_zip.run_checks(pack_zip.FolderTree(folder), allow_fake).failed()


def _append(path, text):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n" + text + "\n")


@pytest.mark.parametrize("plant, check", [
    (lambda f: _append(f / "kw/rt/runner.py", "import importlib\nimportlib.import_module('sklearn')"), "imports"),
    (lambda f: _append(f / "kw/rt/runner.py", "__import__('pandas')"), "imports"),
    (lambda f: _append(f / "kw/rt/runner.py", "import transformers.this_module_does_not_exist"), "imports"),
    (lambda f: (f / "big.txt").write_bytes(b"x\n" * ((8192 - 10) // 2) + TOKEN.encode() + b"\n"), "secrets"),
    (lambda f: (f / "big.txt").write_bytes(b"x\n" * ((8192 + (1 << 22) - 10) // 2) + TOKEN.encode() + b"\n"), "secrets"),
    (lambda f: (f / "résumé.txt").write_text("x\n", encoding="utf-8"), "names"),
    (lambda f: (f / "ｍain2.py").write_text("x = 1\n", encoding="utf-8"), "names"),
    (lambda f: (f / "빈폴더").mkdir(), "names"),
    (lambda f: os.symlink(f / "nowhere", f / "ghost.txt"), "links"),
    (lambda f: os.symlink(f / "kw", f / "kw2"), "links"),
    (lambda f: os.mkfifo(f / "pipe"), "links"),
], ids=["import_module-literal", "__import__-literal", "wheel-submodule-missing", "token-at-8k-border", "token-at-4mib-border",
        "nfd-name", "fullwidth-name", "empty-korean-folder", "dangling-symlink", "folder-symlink", "fifo"])
def test_planted_violations_that_are_caught(fake_sub, tmp_path, plant, check):
    folder = tmp_path / "sub"
    shutil.copytree(fake_sub, folder)
    plant(folder)
    assert check in _checks_failed(folder)


# ==============================================================================================
# Part 2. Defects found at commit 42e9739 (xfail until fixed).

# ---- pack_zip: a model that cannot be loaded passes every check ---------------------------------

def _damaged(real_layout, tmp_path, damage):
    folder = tmp_path / "sub"
    shutil.copytree(real_layout, folder)
    damage(folder)
    return pack_zip.run_checks(pack_zip.FolderTree(folder))


def _truncate(path, cut):
    data = path.read_bytes()
    path.write_bytes(data[:len(data) - cut])


@defect("medium", "pack_zip passes a weight file whose size contradicts its safetensors header (interrupted copy, git-lfs "
                  "pointer); the server then cannot load the model and every photo gets the fallback line, with exit code 0 "
                  "and 유효 결과 N/N, so no local gate notices")
@pytest.mark.parametrize("damage", [
    lambda f: _truncate(f / "base_model/model.safetensors", 16),
    lambda f: (f / "base_model/model.safetensors").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 4967229296\n", encoding="utf-8"),
    lambda f: (f / "base_model/model.safetensors").write_bytes((f / "base_model/model.safetensors").read_bytes() + b"x" * 10),
], ids=["truncated", "git-lfs-pointer", "trailing-bytes"])
def test_pack_refuses_a_weight_file_that_cannot_be_loaded(real_layout, tmp_path, damage):
    assert not _damaged(real_layout, tmp_path, damage).ok


@defect("medium", "pack_zip does not open the JSON files it requires: a config.json that is not JSON passes, and so does a "
                  "model folder without a chat template (processor.apply_chat_template raises; all photos fall back)")
@pytest.mark.parametrize("damage", [
    lambda f: (f / "base_model/config.json").write_text("{ broken", encoding="utf-8"),
    lambda f: (f / "base_model/chat_template.json").unlink(),
], ids=["config-not-json", "no-chat-template"])
def test_pack_refuses_a_model_folder_the_processor_cannot_use(real_layout, tmp_path, damage):
    assert not _damaged(real_layout, tmp_path, damage).ok


@pytest.mark.skipif(not (TINY_MODEL / "model.safetensors").is_file(), reason="작은 시험용 모델(data/tiny_qwen3vl)이 없습니다")
def test_what_a_truncated_weight_file_does_at_run_time(workshop, tmp_path):
    """The consequence the two tests above guard against, shown with the tiny model: exit 0, all valid, nothing answered."""
    folder = tmp_path / "sub"
    pack_zip.assemble_submission.assemble(folder, model_dir=TINY_MODEL, prompt=workshop / "prompt.txt", laws=workshop / "laws_head.jsonl",
                                          config={"allow_cpu": True, "max_new_tokens": 8, "batch_size": 4})
    _truncate(folder / "base_model/model.safetensors", 1000)
    made = Run(tmp_path / "run")
    made.run(folder, timeout=300).assert_all_valid()
    assert "모델을 불러오지 못함(SafetensorError" in made.log and "실행 요약: no_generator 6" in made.log
    assert all(line["status"] == "no_visible_hazard" for line in made.lines().values())


# ---- pack_zip: what the ZIP says about its adapter, and how the adapter was trained -------------

def _own_adapter(folder, prompt_text, **meta):
    """A stand-in for an adapter folder written by kw.train_lora: weights, config and kw_train_meta.json."""
    folder.mkdir(parents=True)
    (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "base_model_name_or_path": "base_model"}), encoding="utf-8")
    write_safetensors(folder / "adapter_model.safetensors")
    record = {"format": 1, "prompt_file": "system_prompt_v1c_h.txt", "prompt_version": "v1c_h",
              "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
              "max_pixels": 384 * 32 * 32, "min_pixels": 128 * 32 * 32, "user_text": "이 현장사진을 평가하고 지정된 JSON 하나만 출력한다.", **meta}
    (folder / "kw_train_meta.json").write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return folder


def test_own_adapter_is_not_declared_as_the_organisers(workshop, real_layout, tmp_path):
    prompt = (workshop / "prompt.txt").read_text(encoding="utf-8")
    adapter = _own_adapter(tmp_path / "epoch-3", prompt)
    built = pack_zip.assemble_submission.assemble(tmp_path / "sub", model_dir=workshop / "stand_in_model", adapter_dir=adapter,
                                                  prompt=workshop / "prompt.txt", laws=workshop / "laws_head.jsonl")
    declared = json.loads((tmp_path / "sub" / "assets.json").read_text(encoding="utf-8"))["assets"]
    assert any("운영사 베이스라인 공개 LoRA 어댑터" in item["name"] for item in declared)      # what the ZIP would claim today
    report = pack_zip.run_checks(pack_zip.FolderTree(tmp_path / "sub"))
    assert report.problems or report.warnings or built["notes"]


@defect("medium", "pack_zip does not compare the shipped system prompt and pixel range with what the adapter's "
                  "kw_train_meta.json records (kw.infer_val does, training_mismatches): an adapter trained with one prompt "
                  "is packed with another of the five prompt files, or with other max_pixels, and every check passes; "
                  "the runner does not compare either, so the server scores a model that was never validated")
@pytest.mark.parametrize("fault", ["other_prompt", "other_max_pixels", "merged_model_other_prompt"])
def test_pack_compares_prompt_and_pixels_with_the_training_record(workshop, real_layout, tmp_path, fault):
    trained_prompt = "학습할 때 쓴 다른 시스템 프롬프트.\n" if "prompt" in fault else (workshop / "prompt.txt").read_text(encoding="utf-8")
    extra = {"max_pixels": 512 * 32 * 32} if fault == "other_max_pixels" else {}
    if fault == "merged_model_other_prompt":             # a merged model carries the record in the model folder
        model = tmp_path / "merged"
        shutil.copytree(workshop / "stand_in_model", model)
        record = _own_adapter(tmp_path / "epoch-3", trained_prompt) / "kw_train_meta.json"
        shutil.copyfile(record, model / "kw_train_meta.json")
        options = {"model_dir": model}
    else:
        options = {"model_dir": workshop / "stand_in_model", "adapter_dir": _own_adapter(tmp_path / "epoch-3", trained_prompt, **extra)}
    assets = json.loads((REPO / "submission_template" / "assets.json").read_text(encoding="utf-8"))
    assets["assets"][1].update(name="직접 학습한 LoRA 어댑터", source="kw.train_lora", revision="epoch-3")   # declared correctly
    assets["assets"][0]["use"] = "현장 사진 판정"
    assets["assets"][2]["use"] += ". 위 LoRA 어댑터의 학습에 사용"
    (tmp_path / "assets.json").write_text(json.dumps(assets, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "README.md").write_text("# 직접 학습한 어댑터 제출물\n", encoding="utf-8")       # not the v0 template text
    pack_zip.assemble_submission.assemble(tmp_path / "sub", prompt=workshop / "prompt.txt", laws=workshop / "laws_head.jsonl",
                                          assets_json=tmp_path / "assets.json", readme=tmp_path / "README.md", **options)
    report = pack_zip.run_checks(pack_zip.FolderTree(tmp_path / "sub"))
    assert report.problems or report.warnings


# ---- entry point: failures no in-process handler can turn into exit code 0 ----------------------

def test_killed_generation_still_ends_with_exit_code_0(hostile_sub, tmp_path):
    made = Run(tmp_path / "killed", n=10)
    made.run(hostile_sub, env={"KW_FAKE_MODEL": "h-killed"})
    assert kitcheck.run_kit_script(made.input, made.output).all_valid                 # the fallback file is there and valid
    assert made.returncode == 0, f"exit code {made.returncode}"


def test_hard_stop_also_cuts_a_call_that_holds_the_gil(hostile_sub, tmp_path):
    made = Run(tmp_path / "gil", n=10)
    made.run(hostile_sub, env={"KW_FAKE_MODEL": "h-gil-hang", "KW_TIME_BUDGET_SEC": "2", "KW_HARD_STOP_GRACE_SEC": "1"}, timeout=9)
    assert made.returncode == 0                       # subprocess.TimeoutExpired today: still running 6 s past the hard stop


def test_run_keeps_finished_batches_when_an_exception_cannot_be_printed(hostile_sub, tmp_path):
    made = Run(tmp_path / "badstr_base", n=10)
    made.run(hostile_sub, env={"KW_FAKE_MODEL": "h-badstr-base"}).assert_all_valid()
    assert "실행 모듈을 쓸 수 없습니다" not in made.log
    assert made.echo_kept()[0] > 0                    # batches 1 and 2 had finished before the third call raised


def test_one_unprintable_exception_does_not_stop_the_other_batches(hostile_sub, tmp_path):
    made = Run(tmp_path / "badstr", n=10)
    made.run(hostile_sub, env={"KW_FAKE_MODEL": "h-badstr"}).assert_all_valid()
    assert "not_reached" not in made.log              # 4 of 5 batches can be answered; today only the first 2 are


# ---- entry point: the output folder ---------------------------------------------------------

def test_stray_empty_folder_in_the_output_folder_is_removed(fake_sub, case):
    case.output.mkdir()
    (case.output / "partial").mkdir()
    case.run(fake_sub).assert_all_valid()


@pytest.mark.parametrize("stray", ["old.log", ".gitkeep"])
def test_stray_file_in_the_output_folder_is_reported_and_kept(fake_sub, case, stray):
    """Chosen behaviour (R4): the run never deletes a file it did not make; the server hands over an empty folder."""
    case.output.mkdir()
    (case.output / stray).write_text("left over\n", encoding="utf-8")
    case.run(fake_sub)
    assert case.returncode == 0 and (case.output / stray).read_text(encoding="utf-8") == "left over\n"
    assert f"다른 항목 1개가 있습니다 ({stray})" in case.log
    assert kitcheck.validate_file(case.ids, case.output / "submission.jsonl").ok


@pytest.mark.parametrize("state", ["read_only_junk", "read_only_same_ids", "folder"])
def test_unwritable_stale_result_is_replaced(fake_sub, case, state):
    case.output.mkdir()
    target = case.output / "submission.jsonl"
    if state == "folder":
        target.mkdir()
    else:
        target.write_text("stale junk\n" if state == "read_only_junk" else
                          "".join(json.dumps({"image_id": one, "junk": 1}) + "\n" for one in case.ids), encoding="utf-8")
        os.chmod(target, 0o444)
    case.run(fake_sub).assert_all_valid()


def test_tmpdir_equal_to_the_output_folder_leaves_one_file(fake_sub, case):
    case.output.mkdir()
    case.run(fake_sub, env={"TMPDIR": str(case.output), "HOME": str(case.output)}).assert_all_valid()


@pytest.mark.parametrize("kind", ["WEBP", "GIF", "TIFF"])
def test_photo_in_another_common_format_reaches_the_model(tmp_path, kind):
    from PIL import Image
    path = tmp_path / ("photo.webp" if kind == "WEBP" else "photo.jpg")
    Image.new("RGB", (96, 64), (120, 130, 140)).save(path, kind)
    ok, reason, size = runner.check_image(path, 150_000_000)
    assert ok, reason


# ---- pack_zip: checks that can be walked around ---------------------------------------------

@pytest.mark.parametrize("code", [
    "import importlib\nimportlib.import_module(name='sklearn')",
    "from importlib import import_module as load\nload('sklearn')",
    "__import__(name='pandas')",
], ids=["keyword-argument", "aliased-function", "__import__-keyword"])
def test_dynamic_import_with_a_literal_name_is_checked(fake_sub, tmp_path, code):
    folder = tmp_path / "sub"
    shutil.copytree(fake_sub, folder)
    _append(folder / "kw/rt/runner.py", code)
    assert "imports" in _checks_failed(folder)


@pytest.mark.parametrize("code", [
    "import torch.this_module_does_not_exist",
    "from transformers import ThisClassDoesNotExist",
], ids=["image-package-submodule", "name-from-a-wheel"])
def test_import_of_something_the_package_does_not_have_is_caught(fake_sub, tmp_path, code):
    folder = tmp_path / "sub"
    shutil.copytree(fake_sub, folder)
    _append(folder / "kw/rt/runner.py", code)
    assert "imports" in _checks_failed(folder)


@defect("low", "a source file that starts with a UTF-8 byte order mark is reported as unreadable, although Python runs it "
               "(the check decodes with utf-8 instead of utf-8-sig before ast.parse)")
def test_source_file_with_a_byte_order_mark_is_accepted(fake_sub, tmp_path):
    folder = tmp_path / "sub"
    shutil.copytree(fake_sub, folder)
    (folder / "extra_tool.py").write_bytes(b"\xef\xbb\xbfimport os\n")
    subprocess.run([PY, "-I", "-B", str(folder / "extra_tool.py")], check=True)       # Python itself has no objection
    assert _checks_failed(folder) == []


@defect("low", "the secrets scan is quadratic in the length of an unbroken run of [A-Za-z0-9._%+-] (the e-mail pattern "
               "restarts at every position): 80,000 such characters take 4 s, 1 MB about 12 minutes, 4 MiB hours. A "
               "base64url or hex blob in a text file makes packing look frozen")
def test_secrets_scan_is_linear_on_a_long_run_of_word_characters():
    started = time.perf_counter()
    pack_zip._scan([b"aZ09_-" * 10_000])              # 60,000 characters, about 2.5 s today
    assert time.perf_counter() - started < 0.5


@pytest.mark.parametrize("plant", [
    lambda f: (f / "adapter_extra.bin").write_bytes(json.dumps({"hub_token": TOKEN}).encode() + b"\x00" * 4),
    lambda f: (f / "notes.txt").write_text(f"token = hf_\\\n{TOKEN[3:]}\n", encoding="utf-8"),
    lambda f: (f / "meta.json").write_text(json.dumps({"out": "/content/gdrive/MyDrive/jaewon_kwater/run1"}), encoding="utf-8"),
    lambda f: (f / "meta.json").write_text(json.dumps({"out": "/mnt/c/Users/jaewon/kw"}), encoding="utf-8"),
], ids=["token-in-binary-file", "token-split-over-two-lines", "colab-gdrive-mount", "wsl-home"])
def test_secret_shapes_outside_the_patterns_are_reported(fake_sub, tmp_path, plant):
    folder = tmp_path / "sub"
    shutil.copytree(fake_sub, folder)
    plant(folder)
    assert "secrets" in _checks_failed(folder)


@pytest.mark.parametrize("values", [
    {"public_limit_sec": 100000}, {"install_allowance_sec": 0, "safety_margin_sec": 0}, {"public_max_images": 0},
    {"hard_stop_grace_sec": 3600}, {"image_pixel_limit": 1}, {"max_new_tokens": 3},
], ids=["public-limit", "no-margins", "public-max-images-0", "grace-3600", "pixel-limit-1", "max-new-tokens-3"])
def test_config_values_that_defeat_the_guards_are_flagged(real_layout, tmp_path, values):
    folder = tmp_path / "sub"
    shutil.copytree(real_layout, folder)
    path = folder / "kw_config.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **values}), encoding="utf-8")
    report = pack_zip.run_checks(pack_zip.FolderTree(folder))
    assert report.problems or report.warnings


@defect("low", "assemble_submission drops a dangling symbolic link and a linked sub-folder of the model folder without a "
               "word (os.walk does not follow them and is_file() is false): packing a half-downloaded Hugging Face cache "
               "snapshot succeeds with a file missing")
@pytest.mark.parametrize("kind", ["dangling_file_link", "folder_link"])
def test_assemble_reports_what_it_could_not_copy(workshop, real_layout, tmp_path, kind):
    model = tmp_path / "model"
    shutil.copytree(workshop / "stand_in_model", model)
    if kind == "dangling_file_link":
        os.symlink(tmp_path / "blobs" / "missing", model / "chat_template.jinja")
    else:
        (tmp_path / "elsewhere").mkdir()
        (tmp_path / "elsewhere" / "added_tokens.json").write_text("{}", encoding="utf-8")
        os.symlink(tmp_path / "elsewhere", model / "extra")
    try:
        built = pack_zip.assemble_submission.assemble(tmp_path / "out", model_dir=model, prompt=workshop / "prompt.txt",
                                                      laws=workshop / "laws_head.jsonl")
    except pack_zip.assemble_submission.AssembleError:
        return                                         # refusing is right too
    assert any("chat_template.jinja" in note or "extra" in note for note in built["notes"]), built["notes"]


@defect("low", "packing again with --model-dir (or --prompt) inside the kept folder of the same name deletes that folder, "
               "the earlier good ZIP and its report first, and then fails because its own source is gone")
def test_repacking_from_the_kept_folder_destroys_nothing(workshop, real_layout, tmp_path):
    first = pack_zip.pack("v1", tmp_path / "v1.zip", keep_folder=True, model_dir=workshop / "stand_in_model",
                          prompt=workshop / "prompt.txt", laws=workshop / "laws_head.jsonl")
    assert first.ok and (tmp_path / "v1.zip").is_file() and (tmp_path / "v1" / "base_model" / "model.safetensors").is_file()
    try:
        pack_zip.pack("v1", tmp_path / "v1.zip", keep_folder=True, model_dir=tmp_path / "v1" / "base_model",
                      prompt=tmp_path / "v1" / "system_prompt.txt", laws=workshop / "laws_head.jsonl")
    except pack_zip.PackError:
        pass
    assert (tmp_path / "v1" / "base_model" / "model.safetensors").is_file() or (tmp_path / "v1.zip").is_file()


def _foreign_zip(source, target, extra):
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(item for item in source.rglob("*") if item.is_file()):
            info = zipfile.ZipInfo(path.relative_to(source).as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            info.create_system, info.external_attr = 3, 0o100644 << 16
            archive.writestr(info, path.read_bytes())
        for name, mode, data in extra:
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.create_system, info.external_attr = 3, mode << 16
            archive.writestr(info, data)


@defect("low", "pack_zip --check passes ZIPs made elsewhere that the kit refuses with E01: a folder entry whose mode is "
               "not a folder's, and a folder entry with the name of a file. (pack_zip's own ZIPs hold no folder entries)")
@pytest.mark.parametrize("extra", [
    [("extra_dir/", 0o100644, b"")], [("extra_dir/", 0o120777, b"")], [("note.txt", 0o100644, b"x"), ("note.txt/", 0o040755, b"")],
], ids=["folder-entry-with-file-mode", "folder-entry-with-link-mode", "folder-and-file-of-one-name"])
def test_check_agrees_with_the_kit_on_zips_made_elsewhere(fake_sub, tmp_path, extra):
    archive = tmp_path / "foreign.zip"
    _foreign_zip(fake_sub, archive, extra)
    (tmp_path / "unpacked").mkdir()
    kit = subprocess.run([PY, "-I", "-B", str(KIT_CHECK_ZIP), str(archive), str(tmp_path / "unpacked")], capture_output=True, text=True)
    assert kit.returncode == 10                        # the organiser's verdict: E01
    assert not pack_zip.check_zip(archive, allow_fake=True).ok
