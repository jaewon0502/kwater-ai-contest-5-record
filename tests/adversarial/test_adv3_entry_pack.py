"""Adversarial checks of the entry point, the runner and the packing tools (third independent verifier, 2026-11-28).

    .venv/bin/python -m pytest tests/adversarial/test_adv3_entry_pack.py -q -m "slow or not slow"
    .venv/bin/python -m pytest tests/adversarial/test_adv3_entry_pack.py -q -m "slow or not slow" --runxfail

Targets: submission_template/main.py, kw/rt/{runner,timebudget,offline,fakes,vlm}.py, tools/assemble_submission.py,
tools/pack_zip.py, in the working tree. main.py is run the way the server runs it (cwd = submission folder,
HOME = TMPDIR = a scratch folder, KWATER_SEED set) and the organiser's check_output.py gives the verdict.

Part 1 passes: what held up. Part 2 is xfail(strict=True): each test states the right behaviour, so it turns into
XPASS (a failure) once the defect is fixed, which is the signal to drop the marker. Reasons start with the severity.
The audit wrapper adv3_audit_hook.py is this verifier's own (not adv_audit_run.py), and the OS-level tripwire uses
macOS sandbox-exec, which also sees what C code (torch, tokenizers, safetensors) writes or connects to.
"""

import glob
import hashlib
import io
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from kw import kitcheck
from kw.paths import BASELINE_DIR, DATA, KIT_DIR, LAWS_JSONL, RAW, REPO
from kw.rt import runner, timebudget, vlm
from kw.rt.config import RuntimeConfig

sys.path.insert(0, str(REPO / "tools"))
import assemble_submission  # noqa: E402
import pack_zip  # noqa: E402

PY = sys.executable
HOOK = Path(__file__).with_name("adv3_audit_hook.py")
TINY = DATA / "tiny_qwen3vl"
PROMPT = REPO / "prompts" / "system_prompt_v1c_h.txt"
WHEELHOUSE = BASELINE_DIR / "wheelhouse"

pytestmark = pytest.mark.skipif(not WHEELHOUSE.is_dir(), reason="운영사 베이스라인의 wheelhouse 가 없습니다")
needs_tiny = pytest.mark.skipif(not (TINY / "model.safetensors").is_file(), reason="초소형 모델이 없습니다 (python -m kw.tiny_model)")
needs_sandbox = pytest.mark.skipif(shutil.which("sandbox-exec") is None, reason="macOS sandbox-exec 가 없습니다")


def defect(severity, text):
    return pytest.mark.xfail(strict=True, reason=f"{severity}: {text}")


def hid(name):
    return hashlib.md5(name.encode("utf-8")).hexdigest()


def unlock(path):
    for folder, _, files in os.walk(path):
        os.chmod(folder, stat.S_IMODE(os.lstat(folder).st_mode) | 0o700)
        for name in files:
            target = os.path.join(folder, name)
            if not os.path.islink(target):
                os.chmod(target, stat.S_IMODE(os.lstat(target).st_mode) | 0o600)


def make_input(folder, n=6, sizes=((96, 64), (128, 96), (64, 64))):
    from PIL import Image
    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    ids = [hid(f"{folder.name}-{folder.parent.name}-{i}") for i in range(n)]
    for i, one in enumerate(ids):
        Image.new("RGB", sizes[i % len(sizes)], (120, 130, 140)).save(folder / "images" / f"{one}.jpg", "JPEG")
    (folder / "manifest.jsonl").write_text("".join(json.dumps({"image_id": one}) + "\n" for one in ids), encoding="utf-8")
    return ids


def run_main(sub, inp, out, home, env=None, prefix=(), timeout=300, command=None):
    Path(home).mkdir(parents=True, exist_ok=True)
    environment = {"PATH": "/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(home), "KWATER_SEED": "42", "PYTHONHASHSEED": "42"}
    environment.update(env or {})
    argv = (command or []) + [PY, *map(str, prefix), "main.py", "--input-dir", str(inp), "--output-dir", str(out)]
    done = subprocess.run(argv, cwd=sub, env=environment, capture_output=True, timeout=timeout)
    return done.returncode, (done.stdout + done.stderr).decode("utf-8", "replace")


def all_valid(inp, out, n):
    verdict = kitcheck.run_kit_script(inp, out)
    return verdict.all_valid and verdict.total == n and sorted(os.listdir(out)) == ["submission.jsonl"]


V3_FAKES = r'''

# ---- hostile fakes appended by tests/adversarial/test_adv3_entry_pack.py (test copy only) ----
import os as _os
import signal as _signal


class V3ExitInChild(EchoC6):
    """The second call ends the process with os._exit(5): no handler, no message."""
    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls = 0

    def plan_batches(self, items, batch_size):
        return chunk(items, 2)

    def generate(self, batch, max_new_tokens, max_time):
        self.calls += 1
        if self.calls == 2:
            _os._exit(5)
        return super().generate(batch, max_new_tokens, max_time)


class V3Alarm(EchoC6):
    def generate(self, batch, max_new_tokens, max_time):
        _signal.alarm(1)
        time.sleep(3)
        return super().generate(batch, max_new_tokens, max_time)


class V3WriteOutput(EchoC6):
    """A library that drops a log file and a cache folder into the output folder."""
    def generate(self, batch, max_new_tokens, max_time):
        out = sys.argv[sys.argv.index("--output-dir") + 1]
        with open(_os.path.join(out, "debug.log"), "w") as handle:
            handle.write("x")
        _os.makedirs(_os.path.join(out, "cache", "deep"), exist_ok=True)
        return super().generate(batch, max_new_tokens, max_time)


class V3QuietGrandchild(EchoC6):
    """Answers at once, but a forked helper (multiprocessing's default start method on Linux) keeps the pipe open."""
    def generate(self, batch, max_new_tokens, max_time):
        if _os.fork() == 0:
            for fd in (0, 1, 2):
                _os.close(fd)
            time.sleep(25)
            _os._exit(0)
        return super().generate(batch, max_new_tokens, max_time)


FAKES.update({"v3-exit-child": V3ExitInChild, "v3-alarm": V3Alarm, "v3-write-output": V3WriteOutput,
              "v3-quiet-grandchild": V3QuietGrandchild})
'''


@pytest.fixture(scope="module")
def workshop(tmp_path_factory):
    root = tmp_path_factory.mktemp("adv3_entry_pack")
    yield root
    unlock(root)


@pytest.fixture(scope="module")
def sub_v1h(workshop):
    assemble_submission.assemble(workshop / "v1h", fake_model="echo-v1h", laws=LAWS_JSONL)
    return workshop / "v1h"


@pytest.fixture(scope="module")
def sub_garbage(workshop):
    assemble_submission.assemble(workshop / "garbage", fake_model="garbage", laws=LAWS_JSONL)
    return workshop / "garbage"


@pytest.fixture(scope="module")
def sub_hostile(workshop, sub_v1h):
    target = workshop / "hostile"
    shutil.copytree(sub_v1h, target)
    with open(target / "kw" / "rt" / "fakes.py", "a", encoding="utf-8") as handle:
        handle.write(V3_FAKES)
    return target


@pytest.fixture(scope="module")
def sub_tiny(workshop):
    if not (TINY / "model.safetensors").is_file():
        pytest.skip("초소형 모델이 없습니다")
    assemble_submission.assemble(workshop / "tiny", model_dir=TINY, prompt=PROMPT, laws=LAWS_JSONL,
                                 config={"allow_cpu": True, "max_new_tokens": 24, "batch_size": 4})
    return workshop / "tiny"


# ==============================================================================================
# Part 1. What held up.

@pytest.mark.parametrize("which", ["v1h", "garbage"])
def test_output_bytes_do_not_depend_on_the_hash_seed(request, workshop, which):
    sub = request.getfixturevalue(f"sub_{which}")
    inp = workshop / f"hash_{which}" / "in"
    make_input(inp, n=40)
    digests = set()
    for seed in ("0", "1", "12345"):
        out = workshop / f"hash_{which}" / f"out{seed}"
        code, log = run_main(sub, inp, out, workshop / f"hash_{which}" / f"home{seed}", env={"PYTHONHASHSEED": seed})
        assert code == 0 and all_valid(inp, out, 40), log[-1500:]
        digests.add(hashlib.sha256((out / "submission.jsonl").read_bytes()).hexdigest())
    assert len(digests) == 1


@pytest.mark.parametrize("state", ["read_only_parent", "output_is_a_file", "read_only_output", "write_only_output"])
def test_unusable_output_folder_still_ends_with_exit_code_0(sub_v1h, tmp_path, state):
    inp = tmp_path / "in"
    make_input(inp, n=4)
    if state == "read_only_parent":
        (tmp_path / "ro").mkdir()
        os.chmod(tmp_path / "ro", 0o555)
        out = tmp_path / "ro" / "out"
    elif state == "output_is_a_file":
        out = tmp_path / "out"
        out.write_text("x", encoding="utf-8")
    else:
        out = tmp_path / "out"
        out.mkdir()
        os.chmod(out, 0o555 if state == "read_only_output" else 0o333)
    code, log = run_main(sub_v1h, inp, out, tmp_path / "home", timeout=120)
    if out.is_dir():
        os.chmod(out, 0o755)                          # os.walk in unlock() cannot enter a folder it may not list
    unlock(tmp_path)
    assert code == 0, log[-1500:]
    if state == "write_only_output":                  # writable but not listable: the result is still complete
        assert all_valid(inp, out, 4)


@pytest.mark.parametrize("fake, env", [
    ("slow", {"KW_TIME_BUDGET_SEC": "1", "KW_BATCH_SIZE": "2", "KW_FAKE_SLEEP_MS": "700"}),
    ("slow", {"KW_TIME_BUDGET_SEC": "2", "KW_BATCH_SIZE": "1", "KW_FAKE_SLEEP_MS": "300"}),
    ("hang", {"KW_TIME_BUDGET_SEC": "2", "KW_BATCH_SIZE": "2"}),
    ("slow", {"KW_TIME_BUDGET_SEC": "3", "KW_BATCH_SIZE": "4", "KW_FAKE_SLEEP_MS": "2500", "KW_ISOLATE_GENERATION": "0"}),
], ids=["budget-1s", "budget-2s-batch-1", "hang-budget-2s", "in-process-budget-3s"])
def test_tiny_time_budgets_end_inside_budget_plus_grace(sub_v1h, tmp_path, fake, env):
    import time
    inp = tmp_path / "in"
    make_input(inp, n=12)
    started = time.monotonic()
    code, log = run_main(sub_v1h, inp, tmp_path / "out", tmp_path / "home", env={"KW_FAKE_MODEL": fake, **env}, timeout=60)
    seconds = time.monotonic() - started
    budget = float(env["KW_TIME_BUDGET_SEC"])
    assert code == 0 and all_valid(inp, tmp_path / "out", 12), log[-1500:]
    assert seconds < budget + 0.5 * budget + 2.0 + 2.0 + 3.0            # budget + grace + drain + reap + start-up
    assert "ok " in log.split("실행 요약", 1)[1]                        # the batches that fitted were answered


@pytest.mark.parametrize("fake", ["v3-exit-child", "v3-alarm", "v3-write-output"])
def test_more_hostile_generators_never_cost_the_run(sub_hostile, tmp_path, fake):
    inp = tmp_path / "in"
    make_input(inp, n=8)
    code, log = run_main(sub_hostile, inp, tmp_path / "out", tmp_path / "home", env={"KW_FAKE_MODEL": fake}, timeout=60)
    assert code == 0 and all_valid(inp, tmp_path / "out", 8), log[-1500:]


def test_budget_and_hard_stop_for_200_and_300_photos():
    cfg = RuntimeConfig.load(REPO / "submission_template" / "kw_config.json")

    class State:
        pass

    for photos, limit in ((200, 1800), (300, 3600)):
        budget = timebudget.TimeBudget(cfg, photos, started_at=0.0, clock=lambda: 0.0)
        state = State()
        state.budget, state.cfg, state.started_at = budget, cfg, 0.0
        stop = runner._hard_stop_at(state)
        worst = stop + runner.DRAIN_SEC + 2.0 + 2.0                        # drain, reap after the kill, kill wait
        assert (budget.kind, budget.total, stop) == (("public", 1380.0, 1500.0) if photos == 200 else ("private", 3180.0, 3300.0))
        assert limit - worst >= 290                                       # install measured at 13-21 s on the kit
    assert timebudget.TimeBudget(cfg, 201).kind == "private" and timebudget.TimeBudget(cfg, 200).kind == "public"


def _audit(sub, base, env=None, timeout=600, sizes=((96, 64),)):
    inp, out, home, log = base / "in", base / "out", base / "home", base / "audit.jsonl"
    make_input(inp, n=4, sizes=sizes)
    code, text = run_main(sub, inp, out, home, env=env, prefix=(HOOK, log, "--"), timeout=timeout)
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    return inp, out, home, code, text, events


def _interpreter_roots():
    import site
    import sysconfig
    return sorted({os.path.realpath(root) for root in (sys.prefix, sys.base_prefix, *sysconfig.get_paths().values(),
                                                        *site.getsitepackages())})


def _under(path, roots):
    real = os.path.realpath(path)
    return any(real == root or real.startswith(root.rstrip("/") + "/") for root in roots)


def _assert_clean(sub, inp, out, home, code, text, events):
    assert code == 0 and all_valid(inp, out, 4), text[-1500:]
    writable = [os.path.realpath(path) for path in (out, home)]
    listable = writable + [os.path.realpath(path) for path in (inp, sub)]
    readable = listable + _interpreter_roots() + [os.path.realpath(HOOK.parent)]
    network = [event for event in events if event["kind"] == "network"]
    assert [event["event"] for event in network] in ([], ["socket.__new__"]), network      # urllib3's IPv6 probe, refused in Python
    assert all(", 30, " in event["detail"] or ", 10, " in event["detail"] for event in network)  # AF_INET6 (macOS 30, Linux 10)
    assert [event["event"] for event in events if event["kind"] == "process"] == ["os.fork"]
    assert not [event for event in events if event["kind"] in ("chdir", "hook_error")]
    writes = [path for event in events if event["kind"] == "write" for path in event["paths"]
              if not path.startswith("<fd") and path not in ("/dev/null", "/dev/tty") and not _under(path, writable)]
    listings = [path for event in events if event["kind"] == "list" for path in event["paths"]
                if not _under(path, listable) and not _under(path, _interpreter_roots())]
    reads = sorted({path for event in events if event["kind"] == "read" for path in event["paths"]
                    if not path.startswith(("<fd", "/proc/", "/sys/")) and path not in ("/dev/null", "/dev/urandom")
                    and path != "/System/Library/CoreServices/SystemVersion.plist" and not _under(path, readable)})
    assert (writes, listings, reads) == ([], [], [])
    assert f"막은 네트워크 호출 {len(network)}건" in text


def test_independent_audit_fake_model_with_the_real_imports(sub_v1h, tmp_path):
    found = _audit(sub_v1h, tmp_path, env={"KW_FAKE_IMPORT_CHECK": "1"})
    assert "import check: torch 2.11.0" in found[4] and "import check: peft.PeftModel ok" in found[4]
    assert sum(event["kind"] == "read" for event in found[5]) > 1000          # the hook saw the imports
    _assert_clean(sub_v1h, *found)


@needs_tiny
@pytest.mark.slow
def test_independent_audit_tiny_model_through_vlm(sub_tiny, tmp_path):
    found = _audit(sub_tiny, tmp_path, sizes=((320, 240), (352, 240)))
    assert "생성기 준비: 실제 모델" in found[4] and "실행 요약: ok 4" in found[4]
    _assert_clean(sub_tiny, *found)


def _tripwire(out, home):
    """Kill on any network operation or any write outside the output folder and TMPDIR (the OpenMP file aside)."""
    return f'''(version 1)
(allow default)
(deny network* (with send-signal SIGKILL))
(deny system-socket (socket-domain AF_INET) (with send-signal SIGKILL))
(deny system-socket (socket-domain AF_INET6) (with send-signal SIGKILL))
(deny file-write* (require-not (require-any (subpath "{os.path.realpath(out)}") (subpath "{os.path.realpath(home)}")
  (literal "/dev/null") (literal "/dev/tty") (literal "/dev/dtracehelper") (regex #"^/dev/fd/")
  (regex #"^/private/tmp/__KMP_REGISTERED_LIB_[0-9]+$"))) (with send-signal SIGKILL))
'''


@needs_sandbox
@pytest.mark.slow
@pytest.mark.parametrize("which", ["v1h", "tiny"])
def test_os_level_tripwire_sees_no_network_and_no_write_outside(request, tmp_path, which):
    sub = request.getfixturevalue(f"sub_{which}")
    inp, out, home = tmp_path / "in", tmp_path / "out", tmp_path / "home"
    make_input(inp, n=4, sizes=((320, 240), (352, 240)))
    out.mkdir()
    home.mkdir()
    profile = tmp_path / "tripwire.sb"
    profile.write_text(_tripwire(out, home), encoding="utf-8")
    control = subprocess.run(["sandbox-exec", "-f", str(profile), PY, "-c", "open('/private/tmp/kw_adv3_probe', 'w')"])
    assert control.returncode == -9                                   # the write tripwire fires
    control = subprocess.run(["sandbox-exec", "-f", str(profile), PY, "-c", "import socket; socket.getaddrinfo('example.com', 80)"])
    assert control.returncode == -9                                   # and so does a name lookup
    env = {"KW_FAKE_IMPORT_CHECK": "1"} if which == "v1h" else {}
    code, log = run_main(sub, inp, out, home, env=env, command=["sandbox-exec", "-f", str(profile)], timeout=600)
    assert code == 0 and all_valid(inp, out, 4), log[-1500:]
    assert "생성 프로세스 종료 코드 0" in log and "ok 4" in log       # the generation child was not killed by the tripwire


@needs_tiny
@pytest.mark.slow
def test_odd_photos_reach_the_real_processor(sub_tiny, tmp_path):
    """Through the tiny Qwen3-VL processor; only an aspect ratio above the processor's limit of 200 falls back."""
    from PIL import Image
    inp = tmp_path / "in"
    (inp / "images").mkdir(parents=True)
    rgb = Image.new("RGB", (320, 240), (90, 120, 150))
    made = {}

    def put(name, writer):
        one = hid(name)
        made[one] = name
        writer(inp / "images" / f"{one}.jpg")

    put("gray", lambda p: rgb.convert("L").save(p, "JPEG"))
    put("cmyk", lambda p: rgb.convert("CMYK").save(p, "JPEG"))
    put("progressive", lambda p: rgb.save(p, "JPEG", progressive=True))
    put("palette-transparent", lambda p: rgb.convert("P").save(p, "PNG", transparency=0))
    put("la", lambda p: rgb.convert("LA").save(p, "PNG"))
    put("i16", lambda p: Image.new("I;16", (320, 240), 20000).save(p, "PNG"))
    put("bilevel", lambda p: rgb.convert("1").save(p, "PNG"))
    put("gif-animated", lambda p: rgb.save(p, "GIF", save_all=True, append_images=[rgb.rotate(90)]))
    put("webp", lambda p: rgb.save(p, "WEBP"))
    put("tiff-16bit", lambda p: Image.new("I;16", (320, 240), 1000).save(p, "TIFF"))
    put("mpo", lambda p: rgb.save(p, "MPO", save_all=True, append_images=[rgb]))
    for orientation in (3, 6, 8):
        exif = Image.Exif()
        exif[0x0112] = orientation
        put(f"exif-{orientation}", lambda p, exif=exif: Image.new("RGB", (400, 240)).save(p, "JPEG", exif=exif))
    put("one-pixel", lambda p: Image.new("RGB", (1, 1)).save(p, "JPEG"))
    put("aspect-150", lambda p: Image.new("RGB", (3000, 20)).save(p, "JPEG"))
    put("aspect-250", lambda p: Image.new("RGB", (5000, 20)).save(p, "JPEG"))
    put("big-4x3", lambda p: Image.new("RGB", (4000, 3000)).save(p, "JPEG"))
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": one}) + "\n" for one in made), encoding="utf-8")
    code, log = run_main(sub_tiny, inp, tmp_path / "out", tmp_path / "home",
                         env={"KW_DEBUG_DIR": str(tmp_path / "dbg"), "KW_MAX_NEW_TOKENS": "8"}, timeout=900)
    assert code == 0 and all_valid(inp, tmp_path / "out", len(made)), log[-1500:]
    rows = [json.loads(line) for line in (tmp_path / "dbg" / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted(made[row["image_id"]] for row in rows if row["status"] != "ok") == ["aspect-250"]


def test_fake_zip_passes_the_kits_check_zip_and_runs_unpacked(tmp_path):
    report = pack_zip.pack("adv3", tmp_path / "adv3.zip", allow_fake=True, fake_model="echo-v1h")
    assert report.ok, [problem.message for problem in report.problems]
    destination = tmp_path / "unpacked"
    destination.mkdir()
    kit = subprocess.run([PY, "-I", "-B", str(KIT_DIR / "kit" / "check_zip.py"), str(tmp_path / "adv3.zip"), str(destination)],
                         capture_output=True, text=True)
    assert kit.returncode == 0 and kit.stdout.strip() == "seed=42 lock=1", kit.stdout + kit.stderr
    os.chmod(destination, 0o555)
    inp = tmp_path / "in"
    make_input(inp, n=8)
    code, log = run_main(destination, inp, tmp_path / "out", tmp_path / "home")
    os.chmod(destination, 0o755)
    assert code == 0 and all_valid(inp, tmp_path / "out", 8), log[-1500:]


@pytest.mark.parametrize("name, out", [("제출물", "a.zip"), ("ok", "제출.zip"), ("ok", "sp ace.zip"), ("..", "b.zip")])
def test_names_outside_ascii_are_refused_before_anything_is_built(tmp_path, name, out):
    with pytest.raises(pack_zip.PackError):
        pack_zip.pack(name, tmp_path / out, allow_fake=True, fake_model="echo-c6")
    assert list(tmp_path.iterdir()) == []


# ==============================================================================================
# Part 2. Defects found in the working tree on top of 42e9739 (xfail until fixed).

def _jpeg_with_exif(tiff_block):
    from PIL import Image
    buffer = io.BytesIO()
    Image.new("RGB", (120, 60), (100, 120, 140)).save(buffer, "JPEG", exif=b"Exif\x00\x00" + tiff_block)
    return buffer.getvalue()


def _entry(tag, kind, count, value):
    return struct.pack("<HHII", tag, kind, count, value)


def _make_as_rational_with_orientation(orientation=6):
    """IFD0: Make (0x010F, an ASCII tag) stored as one RATIONAL, and an Orientation that needs a transpose."""
    data_at = 8 + 2 + 12 * 2 + 4
    return (b"II*\x00" + struct.pack("<I", 8) + struct.pack("<H", 2) + _entry(0x010F, 5, 1, data_at)
            + _entry(0x0112, 3, 1, orientation) + struct.pack("<I", 0) + struct.pack("<II", 1, 1))


# Fixed (V3-2): kw.rt.vlm.orient applies the transpose without re-serialising the EXIF block.
@pytest.mark.parametrize("orientation", [3, 6, 8])
def test_photo_with_unusual_exif_reaches_the_model(tmp_path, orientation):
    path = tmp_path / "odd_exif.jpg"
    path.write_bytes(_jpeg_with_exif(_make_as_rational_with_orientation(orientation)))
    ok, reason, _size = runner.check_image(path, 150_000_000)
    assert ok, reason                                                  # the runner hands it to the generator
    image = vlm.load_image(path)                                       # AttributeError: 'IFDRational' object has no attribute 'encode'
    assert image.size == ((60, 120) if orientation in (6, 8) else (120, 60))


@needs_tiny
@pytest.mark.slow
def test_what_the_unusual_exif_photo_gets_on_a_real_run(sub_tiny, tmp_path):
    """With the tiny model: exit 0, every line valid, and since the V3-2 fix the photo reaches the model."""
    inp = tmp_path / "in"
    ids = make_input(inp, n=3, sizes=((320, 240),))
    (inp / "images" / f"{ids[1]}.jpg").write_bytes(_jpeg_with_exif(_make_as_rational_with_orientation()))
    code, log = run_main(sub_tiny, inp, tmp_path / "out", tmp_path / "home",
                         env={"KW_DEBUG_DIR": str(tmp_path / "dbg"), "KW_MAX_NEW_TOKENS": "8"}, timeout=600)
    assert code == 0 and all_valid(inp, tmp_path / "out", 3), log[-1500:]
    rows = {json.loads(line)["image_id"]: json.loads(line) for line in (tmp_path / "dbg" / "raw.jsonl").read_text().splitlines()}
    assert rows[ids[1]]["status"] == "ok" and not rows[ids[1]].get("error"), rows[ids[1]]
    assert "사진 점검: 3/3장 사용 가능" in log


REPO_SKIP = {".venv", ".venv-hf", "data", "dist", "models", "monitor", "__pycache__", ".pytest_cache", "runs", "sample-input"}


@pytest.fixture(scope="module")
def ignored_file_pack(tmp_path_factory):
    """A copy of the repository whose shipped sources equal HEAD, plus one git-ignored file in kw/rt, packed."""
    base = tmp_path_factory.mktemp("adv3_ignored")
    copy = base / "repo"
    shutil.copytree(REPO, copy, ignore=lambda folder, names: [name for name in names if name in REPO_SKIP])
    for command in (["checkout", "-q", "--", "kw/__init__.py", "kw/rt", "submission_template"],
                    ["clean", "-fdq", "--", "kw/rt", "submission_template"]):
        subprocess.run(["git", "-C", str(copy), *command], check=True)
    assert subprocess.run(["git", "-C", str(copy), "status", "--porcelain", "--", "kw/__init__.py", "kw/rt", "submission_template"],
                          capture_output=True, text=True, check=True).stdout == ""
    (copy / "kw" / "rt" / "probe.npz").write_bytes(b"PK\x05\x06" + bytes(18))     # e.g. a 실험 A probe export (C12)
    ignored = subprocess.run(["git", "-C", str(copy), "check-ignore", "kw/rt/probe.npz"], capture_output=True, text=True)
    done = subprocess.run([PY, "-B", str(copy / "tools" / "pack_zip.py"), "--name", "ign", "--out", str(base / "dist" / "ign.zip"),
                           "--fake-model", "echo-c6", "--allow-fake", "--wheelhouse", str(WHEELHOUSE), "--laws", str(LAWS_JSONL)],
                          capture_output=True, text=True, env={**os.environ, "KW_RAW_DIR": str(RAW)}, timeout=600)
    return {"ignored": ignored.returncode == 0, "exit": done.returncode, "log": done.stdout + done.stderr, "zip": base / "dist" / "ign.zip"}


def test_ignored_runtime_file_is_shipped_by_pack(ignored_file_pack):
    assert ignored_file_pack["ignored"]                                       # *.npz is in .gitignore
    assert ignored_file_pack["exit"] == 0, ignored_file_pack["log"][-1500:]
    import zipfile
    with zipfile.ZipFile(ignored_file_pack["zip"]) as archive:
        assert "kw/rt/probe.npz" in archive.namelist()


# Fixed (V3-1): code_version() also compares the shipped kw/rt files with `git ls-files`.
def test_report_marks_a_shipped_ignored_file_as_dirty(ignored_file_pack):
    report = json.loads(Path(str(ignored_file_pack["zip"]) + ".report.json").read_text(encoding="utf-8"))
    assert report["code"].endswith("+dirty"), report["code"]


def _checks_failed(folder):
    return pack_zip.run_checks(pack_zip.FolderTree(folder), allow_fake=True).failed()


# Fixed (V3-3): _ImportVisitor follows these forms.
@pytest.mark.parametrize("code", [
    "import builtins\nbuiltins.exec('import sklearn')\n",
    "import builtins\ngetattr(builtins, 'exec')('import sklearn')\n",
    "import importlib\nload: object = importlib.import_module\nload('sklearn')\n",
    "import importlib\nload, other = importlib.import_module, 1\nload('sklearn')\n",
    "from importlib import *\nimport_module('sklearn')\n",
    "def get():\n    return load('sklearn')\n\n\nimport importlib\nload = importlib.import_module\n",
], ids=["builtins.exec", "getattr-exec", "annotated-alias", "tuple-alias", "star-import", "alias-below-use"])
def test_literal_imports_in_the_claimed_forms_are_checked(sub_v1h, tmp_path, code):
    folder = tmp_path / "sub"
    shutil.copytree(sub_v1h, folder)
    (folder / "kw" / "rt" / "plant.py").write_text(code, encoding="utf-8")
    assert "imports" in _checks_failed(folder)


TOKEN = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYzAbCdEfGh"          # the shape of a token, not a real one


# Fixed (V3-4): _fold reads bytes literals too.
@pytest.mark.parametrize("code", [
    f'TOKEN = (b"{TOKEN[:10]}"\n         b"{TOKEN[10:]}")\n',
    f'TOKEN = b"{TOKEN[:10]}" + b"{TOKEN[10:]}"\n',
], ids=["bytes-over-two-lines", "bytes-plus"])
def test_secret_split_over_bytes_literals_is_found(sub_v1h, tmp_path, code):
    folder = tmp_path / "sub"
    shutil.copytree(sub_v1h, folder)
    (folder / "kw" / "rt" / "plant.py").write_text(code, encoding="utf-8")
    assert "secrets" in _checks_failed(folder)


def test_the_same_secret_as_str_literals_is_found(sub_v1h, tmp_path):
    folder = tmp_path / "sub"
    shutil.copytree(sub_v1h, folder)
    (folder / "kw" / "rt" / "plant.py").write_text(f'TOKEN = ("{TOKEN[:10]}"\n         "{TOKEN[10:]}")\n', encoding="utf-8")
    assert "secrets" in _checks_failed(folder)


# Fixed (V3-5): _collect stops once the child is done or has exited.
def test_parent_stops_waiting_once_the_child_is_done(sub_hostile, tmp_path):
    import time
    inp = tmp_path / "in"
    make_input(inp, n=8)
    started = time.monotonic()
    code, log = run_main(sub_hostile, inp, tmp_path / "out", tmp_path / "home",
                         env={"KW_FAKE_MODEL": "v3-quiet-grandchild", "KW_TIME_BUDGET_SEC": "6"}, timeout=60)
    seconds = time.monotonic() - started
    assert code == 0 and all_valid(inp, tmp_path / "out", 8), log[-1500:]
    assert "실행 요약: ok 8" in log and "생성 프로세스 종료 코드 0" in log
    assert seconds < 5 and "강제 종료" not in log.split("실행 요약", 1)[1], f"{seconds:.1f} s"


@needs_tiny
@pytest.mark.slow
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS 의 libomp 동작; 리눅스(서버)는 GPU 미검증")
@defect("low", "on macOS the OpenMP runtime that torch loads in the generation child creates /tmp/__KMP_REGISTERED_LIB_<pid> "
               "(outside the output folder and TMPDIR) and, because the child ends with os._exit, never removes it: every "
               "tiny-model run leaves one such file. Whether the Linux image (libgomp) does anything similar is not verified")
def test_real_model_run_leaves_nothing_outside_output_and_tmpdir(sub_tiny, tmp_path):
    inp = tmp_path / "in"
    make_input(inp, n=4, sizes=((320, 240),))
    before = set(glob.glob("/private/tmp/__KMP_REGISTERED_LIB_*"))
    code, log = run_main(sub_tiny, inp, tmp_path / "out", tmp_path / "home", timeout=600)
    left = sorted(set(glob.glob("/private/tmp/__KMP_REGISTERED_LIB_*")) - before)
    assert code == 0 and all_valid(inp, tmp_path / "out", 4), log[-1500:]
    assert left == [], left
