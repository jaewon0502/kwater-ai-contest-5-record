"""Adversarial checks of the scoring entry point and the packing tool (second independent verifier, 2026-11-28).

    .venv/bin/python -m pytest tests/adversarial/test_adv_opus_entry_runtime.py -q -m "slow or not slow"
    .venv/bin/python -m pytest tests/adversarial/test_adv_opus_entry_runtime.py -q -m "slow or not slow" --runxfail

Targets: submission_template/main.py, kw/rt/{runner,timebudget,offline,fakes,vlm}.py, tools/assemble_submission.py,
tools/pack_zip.py. A read-only submission folder is assembled with a fake model and main.py is run the way the
server runs it (cwd = submission, HOME = TMPDIR = a scratch folder, KWATER_SEED set). The verdict always comes from
the organiser's check_output.py ("유효 결과 N/N") and, for ZIPs, from the kit's check_zip.py.

Passing tests are areas that held up. Tests marked xfail(strict=True) reproduce a defect at commit 42e9739: they turn
into XPASS (a failure) once the defect is fixed, which is the signal to drop the marker. Reasons start with severity.
The runtime fixer (2026-11-28) dropped the markers of R1-R10 after fixing them; the stray-file case of R4 is now a test of
the chosen behaviour (a file someone else left in the output folder is reported, not deleted).
"""

import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from kw import kitcheck
from kw.paths import BASELINE_DIR, DATA, KIT_DIR, REPO
from kw.rt import runner, timebudget
from kw.rt.config import RuntimeConfig

sys.path.insert(0, str(REPO / "tools"))
import pack_zip  # noqa: E402

PY = sys.executable
HOSTILE = Path(__file__).with_name("opus_hostile_entry.py")
TINY = DATA / "tiny_qwen3vl"
PROMPT = REPO / "prompts" / "system_prompt_v1c_h.txt"

pytestmark = pytest.mark.skipif(not (BASELINE_DIR / "wheelhouse").is_dir(), reason="운영사 베이스라인의 wheelhouse 가 없습니다")
needs_tiny = pytest.mark.skipif(not (TINY / "model.safetensors").is_file(), reason="초소형 모델이 없습니다 (python -m kw.tiny_model)")


def defect(severity, text):
    return pytest.mark.xfail(strict=True, reason=f"{severity}: {text}")


def hid(name):
    return hashlib.md5(name.encode()).hexdigest()


def jpeg(size=(64, 48), mode="RGB", **save):
    from PIL import Image
    buffer = io.BytesIO()
    Image.new(mode, size).save(buffer, "JPEG", **save)
    return buffer.getvalue()


def encoded(image, kind, **save):
    buffer = io.BytesIO()
    image.save(buffer, kind, **save)
    return buffer.getvalue()


def lock(path):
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
            if not os.path.islink(target):
                os.chmod(target, stat.S_IMODE(os.lstat(target).st_mode) | 0o600)


def make_input(folder, photos, manifest=None):
    """photos: [(image_id, bytes or None, extension)]; manifest: raw text, default one line per photo."""
    (folder / "images").mkdir(parents=True)
    for image_id, data, extension in photos:
        if data is not None:
            (folder / "images" / f"{image_id}{extension}").write_bytes(data)
    if manifest is None:
        manifest = "".join(json.dumps({"image_id": image_id}) + "\n" for image_id, _, _ in photos)
    (folder / "manifest.jsonl").write_text(manifest, encoding="utf-8")
    return folder


def run_main(sub, inp, out, scratch, env=None, drop=(), prefix=(), timeout=180):
    scratch.mkdir(parents=True, exist_ok=True)
    environment = {"PATH": "/usr/bin:/bin", "HOME": str(scratch), "TMPDIR": str(scratch), "KWATER_SEED": "42",
                   "PYTHONHASHSEED": "42"}
    environment.update(env or {})
    for name in drop:
        environment.pop(name, None)
    command = [PY, *map(str, prefix), "main.py", "--input-dir", str(inp), "--output-dir", str(out)]
    try:
        done = subprocess.run(command, cwd=sub, env=environment, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        return None, (exc.stdout or b"").decode("utf-8", "replace")
    return done.returncode, (done.stdout + done.stderr).decode("utf-8", "replace")


def assemble(target, *args):
    built = subprocess.run([PY, "-B", str(REPO / "tools" / "assemble_submission.py"), "--out", str(target), *args],
                           capture_output=True, text=True, cwd=REPO)
    assert built.returncode == 0, built.stdout + built.stderr
    return target


@pytest.fixture(scope="module")
def fake_sub(tmp_path_factory):
    sub = assemble(tmp_path_factory.mktemp("fake") / "sub", "--fake-model", "echo-c6", "--config-json", '{"batch_size": 2}')
    lock(sub)
    yield sub
    unlock(sub)


def verdict(inp, out):
    return kitcheck.run_kit_script(inp, out)


def tiny_assets(folder):
    """assets.json for a ZIP of the tiny test model (no adapter): the template would declare the organiser's adapter."""
    data = json.loads((REPO / "submission_template" / "assets.json").read_text(encoding="utf-8"))
    data["assets"][0].update(name="초소형 무작위 시험 모델", source="python -m kw.tiny_model", revision="local", use="실행 경로 시험(어댑터 없음)")
    del data["assets"][1]
    path = folder / "tiny_assets.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


# ---- part 1: areas that held up ---------------------------------------------------------------

def odd_photos():
    from PIL import Image
    frames = [Image.new("RGB", (32, 32), (40 * i, 0, 0)) for i in range(3)]
    rotated = {}
    for orientation in (3, 6, 8, 99):
        exif = Image.Exif()
        exif[0x0112] = orientation
        rotated[f"exif_{orientation}"] = (encoded(Image.new("RGB", (80, 40)), "JPEG", exif=exif.tobytes()), ".jpg")
    big = bytearray(jpeg((16, 16)))
    at = big.index(b"\xff\xc0")
    big[at + 5:at + 9] = (20000).to_bytes(2, "big") * 2         # SOF0 claims 20000 x 20000
    return {
        "rgb": (jpeg(), ".jpg"), "gray": (jpeg(mode="L"), ".jpg"), "cmyk": (encoded(Image.new("CMYK", (40, 30)), "JPEG"), ".jpg"),
        "progressive": (jpeg(progressive=True), ".jpg"), "palette_png": (encoded(Image.new("P", (40, 30)), "PNG"), ".jpg"),
        "i16_png": (encoded(Image.new("I;16", (40, 30)), "PNG"), ".jpg"), "la_png": (encoded(Image.new("LA", (40, 30)), "PNG"), ".jpg"),
        "apng": (encoded(frames[0], "PNG", save_all=True, append_images=frames[1:]), ".jpg"),
        "anim_gif": (encoded(frames[0], "GIF", save_all=True, append_images=frames[1:]), ".jpg"),
        "zero_byte": (b"", ".jpg"), "text_as_jpg": (b"not an image\n" * 20, ".jpg"), "truncated": (jpeg((256, 256))[:300], ".jpg"),
        "header_20000": (bytes(big), ".jpg"), "upper_ext": (jpeg(), ".JPG"), **rotated,
    }


def test_odd_photos_and_manifest_shapes_keep_every_line_valid(fake_sub, tmp_path):
    photos = [(hid(name), data, ext) for name, (data, ext) in sorted(odd_photos().items())]
    ids = [image_id for image_id, _, _ in photos]
    manifest = ("\n \n" + "\r\n".join(json.dumps({"image_id": i}) for i in ids) + "\n"
                + "".join(json.dumps({"image_id": i}) + "\n" for i in ids[:4])            # repeated ids
                + json.dumps({"image_id": ids[0]}) + " " + json.dumps({"image_id": ids[1]}) + "\n\n")
    inp = make_input(tmp_path / "in", photos, manifest)
    code, log = run_main(fake_sub, inp, tmp_path / "out", tmp_path / "tmp")
    result = verdict(inp, tmp_path / "out")
    assert code == 0 and result.all_valid and result.total == len(ids) + 6, log[-2000:]
    assert sorted(os.listdir(tmp_path / "out")) == ["submission.jsonl"]


@pytest.mark.parametrize("case", ["no_images_folder", "home_unset", "home_user_unset", "tmpdir_missing", "seed_huge",
                                  "seed_text", "seed_missing", "hostile_hf_env"])
def test_hostile_environment_still_gives_exit_0_and_all_lines(fake_sub, tmp_path, case):
    photos = [(hid(f"{case}{i}"), jpeg(), ".jpg") for i in range(6)]
    inp = make_input(tmp_path / "in", photos)
    env, drop = {}, ()
    if case == "no_images_folder":
        shutil.rmtree(inp / "images")
    elif case == "home_unset":
        drop = ("HOME",)
    elif case == "home_user_unset":
        drop = ("HOME", "USER", "LOGNAME")
    elif case == "tmpdir_missing":
        env = {"TMPDIR": str(tmp_path / "no" / "such"), "HOME": str(tmp_path / "no" / "home")}
    elif case == "seed_huge":
        env = {"KWATER_SEED": "9" * 5000}
    elif case == "seed_text":
        env = {"KWATER_SEED": "abc"}
    elif case == "seed_missing":
        drop = ("KWATER_SEED",)
    elif case == "hostile_hf_env":
        env = {"HF_ENDPOINT": "http://10.255.255.1:9", "HF_TOKEN": "x", "HF_HUB_OFFLINE": "0", "TRANSFORMERS_CACHE": "/nonexistent"}
    code, log = run_main(fake_sub, inp, tmp_path / "out", tmp_path / "tmp", env, drop)
    assert code == 0 and verdict(inp, tmp_path / "out").all_valid, log[-1500:]
    if case.startswith("seed_"):
        assert "시드 42 (assets.json)" in log


@pytest.mark.parametrize("kind", ["text_property_raises", "memoryerror_always", "plan_and_shape", "keyboardinterrupt_third"])
def test_hostile_generators_never_cost_the_run(fake_sub, tmp_path, kind):
    photos = [(hid(f"{kind}{i}"), jpeg(), ".jpg") for i in range(10)]
    inp = make_input(tmp_path / "in", photos)
    code, log = run_main(fake_sub, inp, tmp_path / "out", tmp_path / "tmp", prefix=(HOSTILE, kind))
    assert code == 0 and verdict(inp, tmp_path / "out").all_valid, log[-1500:]


def test_time_budget_and_hard_stop_fit_the_limits_for_200_and_300_photos():
    cfg = RuntimeConfig.load(REPO / "submission_template" / "kw_config.json")
    for photos, limit, total in ((200, 1800, 1380), (300, 3600, 3180)):
        budget = timebudget.TimeBudget(cfg, photos, started_at=0.0, clock=lambda: 0.0)
        grace = min(cfg.hard_stop_grace_sec, 0.5 * budget.total)
        assert (budget.limit, budget.total) == (limit, total)
        assert budget.total + grace == total + 120
        assert limit - (budget.total + grace) == 300           # what is left for the install (measured: 16-21 s)


def test_fake_zip_is_reproducible_and_passes_the_kits_check_zip(tmp_path):
    first = pack_zip.pack("advfake", tmp_path / "a" / "advfake.zip", allow_fake=True, fake_model="echo-c6")
    second = pack_zip.pack("advfake", tmp_path / "b" / "advfake.zip", allow_fake=True, fake_model="echo-c6")
    assert first.ok and second.ok and first.facts["sha256"] == second.facts["sha256"]
    kit = subprocess.run([PY, "-I", str(KIT_DIR / "kit" / "check_zip.py"), str(tmp_path / "a" / "advfake.zip"),
                          str(tmp_path / "x")], capture_output=True, text=True)
    assert kit.returncode == 0 and kit.stdout.strip() == "seed=42 lock=1"
    assert not pack_zip.check_zip(tmp_path / "a" / "advfake.zip").ok          # without --allow-fake


@needs_tiny
@pytest.mark.slow
@pytest.mark.skipif(shutil.which("sandbox-exec") is None, reason="macOS sandbox-exec 가 없습니다")
def test_tiny_model_run_creates_no_inet_socket_at_the_os_level(tmp_path):
    """Native tripwire: any AF_INET/AF_INET6 socket or network operation kills the process (exit -9)."""
    profile = tmp_path / "nonet.sb"
    profile.write_text("(version 1)\n(allow default)\n(deny network* (with send-signal SIGKILL))\n"
                       "(deny system-socket (socket-domain AF_INET) (with send-signal SIGKILL))\n"
                       "(deny system-socket (socket-domain AF_INET6) (with send-signal SIGKILL))\n")
    control = subprocess.run(["sandbox-exec", "-f", str(profile), PY, "-c", "import urllib3"], capture_output=True)
    assert control.returncode == -9                          # the tripwire works: urllib3 probes IPv6 at import
    sub = assemble(tmp_path / "sub", "--model-dir", str(TINY), "--prompt", str(PROMPT),
                   "--config-json", '{"allow_cpu": true, "max_new_tokens": 24, "batch_size": 4}')
    lock(sub)
    try:
        inp = make_input(tmp_path / "in", [(hid(f"n{i}"), jpeg((320 + 32 * (i % 2), 240)), ".jpg") for i in range(4)])
        (tmp_path / "tmp").mkdir()
        command = ["sandbox-exec", "-f", str(profile), PY, "main.py", "--input-dir", str(inp), "--output-dir", str(tmp_path / "out2")]
        env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path / "tmp"), "TMPDIR": str(tmp_path / "tmp"), "KWATER_SEED": "42"}
        done = subprocess.run(command, cwd=sub, env=env, capture_output=True, timeout=600)
        log = (done.stdout + done.stderr).decode("utf-8", "replace")
        assert done.returncode == 0, log[-1500:]
        assert "생성기 준비: 실제 모델" in log and "ok 4" in log
        assert verdict(inp, tmp_path / "out2").all_valid
    finally:
        unlock(sub)


# ---- part 2: defects reproduced at 42e9739 ----------------------------------------------------

@needs_tiny
def test_assets_declaration_must_match_what_is_shipped(tmp_path):
    report = pack_zip.pack("advtiny", tmp_path / "advtiny.zip", model_dir=TINY, prompt=PROMPT,
                           config={"allow_cpu": True, "max_new_tokens": 24})
    declared = json.loads(zipfile.ZipFile(tmp_path / "advtiny.zip").read("assets.json")) if report.ok else {"assets": []}
    adapter_declared = any(item["kind"] == "model" and "어댑터" in item["name"] for item in declared["assets"])
    shipped_config = report.facts.get("config", {})
    assert not (report.ok and adapter_declared and not shipped_config.get("adapter_dir")) \
        or any("assets" in warning for warning in report.warnings)
    assert "assets" in report.failed() and not (tmp_path / "advtiny.zip").exists()


@needs_tiny
def test_check_refuses_a_model_dir_the_runner_cannot_use(tmp_path):
    report = pack_zip.pack("advabs", tmp_path / "advabs.zip", keep_folder=True, model_dir=TINY, prompt=PROMPT,
                           assets_json=tiny_assets(tmp_path), config={"allow_cpu": True, "max_new_tokens": 24})
    assert report.ok
    folder = tmp_path / "advabs"
    values = json.loads((folder / "kw_config.json").read_text(encoding="utf-8"))
    values["model_dir"] = "/base_model"
    (folder / "kw_config.json").write_text(json.dumps(values), encoding="utf-8")
    target = tmp_path / "edited.zip"
    pack_zip.write_zip(folder, target)
    assert not pack_zip.check_zip(target).ok


@pytest.mark.parametrize("kind", ["abort", "sigkill_self"])
def test_native_crash_in_generate_still_exits_0(fake_sub, tmp_path, kind):
    photos = [(hid(f"{kind}{i}"), jpeg(), ".jpg") for i in range(6)]
    inp = make_input(tmp_path / "in", photos)
    code, log = run_main(fake_sub, inp, tmp_path / "out", tmp_path / "tmp", prefix=(HOSTILE, kind))
    assert verdict(inp, tmp_path / "out").all_valid           # the fallback file is there ...
    assert code == 0                                          # ... but the exit code is not 0


@pytest.mark.parametrize("state", ["tmpdir_is_output", "tmpdir_inside_output", "empty_folder"])
def test_output_folder_ends_with_one_file(fake_sub, tmp_path, state):
    inp = make_input(tmp_path / "in", [(hid(f"{state}{i}"), jpeg(), ".jpg") for i in range(4)])
    out = tmp_path / "out"
    out.mkdir()
    env = {}
    if state == "tmpdir_is_output":
        env = {"TMPDIR": str(out), "HOME": str(out)}
    elif state == "tmpdir_inside_output":
        (out / "t").mkdir()
        env = {"TMPDIR": str(out / "t")}
    else:
        (out / "partial").mkdir()
    code, log = run_main(fake_sub, inp, out, tmp_path / "tmp", env)
    assert code == 0
    assert sorted(os.listdir(out)) == ["submission.jsonl"]
    assert verdict(inp, out).all_valid


def test_foreign_file_in_the_output_folder_is_reported_not_deleted(fake_sub, tmp_path):
    """R4, chosen behaviour: a file the run did not make may be someone's data, so it stays and the log says so.
    The server and the organiser's kit hand over an empty output folder (kit run_local.sh: mktemp -d, mkdir output)."""
    inp = make_input(tmp_path / "in", [(hid(f"foreign{i}"), jpeg(), ".jpg") for i in range(4)])
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.log").write_text("x")
    code, log = run_main(fake_sub, inp, out, tmp_path / "tmp")
    assert code == 0 and (out / "old.log").read_text() == "x"
    assert "다른 항목 1개가 있습니다 (old.log)" in log and "E06" in log
    assert kitcheck.validate_file(kitcheck.read_manifest(inp), out / "submission.jsonl").ok


def test_unprintable_exception_costs_one_batch_only(fake_sub, tmp_path):
    inp = make_input(tmp_path / "in", [(hid(f"s{i}"), jpeg(), ".jpg") for i in range(10)])
    code, log = run_main(fake_sub, inp, tmp_path / "out", tmp_path / "tmp", prefix=(HOSTILE, "str_raises_first"))
    assert code == 0 and verdict(inp, tmp_path / "out").all_valid
    assert "실행 요약" in log and "not_reached" not in log


def test_run_keeps_finished_batches_after_an_unprintable_base_exception(fake_sub, tmp_path):
    inp = make_input(tmp_path / "in", [(hid(f"b{i}"), jpeg(), ".jpg") for i in range(10)])
    code, log = run_main(fake_sub, inp, tmp_path / "out", tmp_path / "tmp", prefix=(HOSTILE, "base_str_raises_third"))
    assert code == 0 and verdict(inp, tmp_path / "out").all_valid
    assert "실행 모듈을 쓸 수 없습니다" not in log and "실행 요약" in log


@pytest.mark.slow
def test_hard_stop_cuts_a_gil_holding_call(fake_sub, tmp_path):
    inp = make_input(tmp_path / "in", [(hid(f"g{i}"), jpeg(), ".jpg") for i in range(6)])
    env = {"KW_TIME_BUDGET_SEC": "3", "KW_HARD_STOP_GRACE_SEC": "2"}
    code, log = run_main(fake_sub, inp, tmp_path / "out", tmp_path / "tmp", env, prefix=(HOSTILE, "gil_holding"), timeout=25)
    assert code == 0                                           # None: still running after 25 s (hard stop due at 4.5 s)


def test_webp_photo_reaches_the_model(tmp_path):
    from PIL import Image
    path = tmp_path / "x.webp"
    Image.new("RGB", (40, 30)).save(path, "WEBP")
    assert runner.check_image(path, 150_000_000)[0] is True


def planted_report(tmp_path, relative, data):
    folder = tmp_path / "planted"
    report = pack_zip.pack("advplant", tmp_path / "advplant.zip", allow_fake=True, keep_folder=True, fake_model="echo-c6")
    assert report.ok
    shutil.move(str(tmp_path / "advplant"), folder)
    (folder / relative).write_bytes(data)
    return pack_zip.run_checks(pack_zip.FolderTree(folder), allow_fake=True)


@pytest.mark.parametrize("code", ["import importlib\nimportlib.import_module(name='sklearn')\n",
                                  "from importlib import import_module as im\nim('sklearn')\n"])
def test_literal_dynamic_imports_are_checked(tmp_path, code):
    report = planted_report(tmp_path, "kw/rt/plant.py", code.encode())
    assert "imports" in report.failed()


def test_secret_in_a_utf16_text_file_is_found(tmp_path):
    report = planted_report(tmp_path, "notes.txt", "contact: someone@example.com\n".encode("utf-16"))
    assert "secrets" in report.failed()


@needs_tiny
@pytest.mark.slow
@pytest.mark.parametrize("values", [{"public_limit_sec": 100000}, {"safety_margin_sec": 0, "install_allowance_sec": 0},
                                    {"image_pixel_limit": 1}, {"max_pixels": 0}])
def test_config_values_that_defeat_the_guards_are_flagged(tmp_path, values):
    report = pack_zip.pack("advcfg", tmp_path / "advcfg.zip", model_dir=TINY, prompt=PROMPT, assets_json=tiny_assets(tmp_path),
                           config=dict(values))
    assert not report.ok or any(key in warning for warning in report.warnings for key in values)
    assert report.failed() == ["config"] and any(key in problem.message for problem in report.problems for key in values)
