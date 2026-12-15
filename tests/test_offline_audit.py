"""Audit of what the entry point does to the network, to other processes and to the file system.

main.py runs under tests/audit_preload.py, which records socket, urllib, http and subprocess
events, files opened for writing and directory listings. With the fake model and
fake_import_check (torch, transformers and peft really imported) the run must show:
    0 network events, one process event: the os.fork of the generation child (kw.rt.runner runs
      the model in a child so that a crash or a hang costs that child only); no program executed,
    0 writes outside the output folder and TMPDIR,
    0 directory listings outside the input, submission and output folders, TMPDIR and the
      interpreter's own installation folders.
The counts are printed (run with -s to see them).

    .venv/bin/python -m pytest tests/test_offline_audit.py -q -s
"""

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

import audit_preload
from kw import kitcheck
from kw.paths import DATA, KIT_SAMPLE_INPUT, REPO
from kw.rt import offline

PY = sys.executable
PRELOAD = Path(audit_preload.__file__).resolve()
ASSEMBLE = REPO / "tools" / "assemble_submission.py"

TINY_MODEL = DATA / "tiny_qwen3vl"            # random weights, built by `python -m kw.tiny_model`
needs_kit = pytest.mark.skipif(not (KIT_SAMPLE_INPUT / "manifest.jsonl").is_file(), reason="키트 예시 입력이 없습니다")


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
            os.chmod(target, stat.S_IMODE(os.lstat(target).st_mode) | 0o600)


@pytest.fixture
def site(tmp_path):
    """Folders of one audited run: read-only submission and input, separate HOME and TMPDIR."""
    folders = {name: tmp_path / name for name in ("submission", "input", "output", "home", "tmp")}
    folders["home"].mkdir()
    folders["tmp"].mkdir()
    shutil.copytree(KIT_SAMPLE_INPUT, folders["input"])
    yield folders
    unlock(tmp_path)


def audited_run(site, fake, config, timeout=300, model=None):
    command = [PY, "-B", str(ASSEMBLE), "--out", str(site["submission"])]
    if fake:
        command += ["--fake-model", fake]
    if model:
        prompt = site["tmp"].parent / "prompt.txt"
        prompt.write_text("현장사진의 위험요인을 지정된 JSON 하나로 답한다.", encoding="utf-8")
        command += ["--model-dir", str(model), "--prompt", str(prompt)]
    if config:
        command += ["--config-json", json.dumps(config)]
    built = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=REPO)
    assert built.returncode == 0, built.stdout + built.stderr
    lock(site["submission"])
    lock(site["input"])
    log = site["tmp"].parent / "events.jsonl"
    environment = {"PATH": os.environ.get("PATH", ""), "HOME": str(site["home"]), "TMPDIR": str(site["tmp"]),
                   "KWATER_SEED": "42", "PYTHONHASHSEED": "42"}
    done = subprocess.run([PY, str(PRELOAD), str(log), "main.py", "--input-dir", str(site["input"]), "--output-dir", str(site["output"])],
                          cwd=site["submission"], env=environment, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)
    events = audit_preload.read_events(log)
    readable = [site["input"], site["submission"], site["output"], site["tmp"], *audit_preload.interpreter_roots()]
    report = audit_preload.classify(events, readable, [site["output"], site["tmp"]])
    return done, report


def show(title, report):
    counts = report["counts"]
    print(f"\n[{title}] 감사 이벤트 {counts['events']}건: 네트워크 {counts['network']} · 비-UNIX 소켓 생성 요청 {counts['inet_sockets']}"
          f" · UNIX 소켓 {counts['unix_sockets']} · 프로세스 실행 {counts['process']}"
          f" · 쓰기 {counts['writes']}(허용 밖 {counts['writes_outside']})"
          f" · 폴더 나열 {counts['listings']}(허용 밖 {counts['listings_outside']})")
    for name in ("network", "inet_sockets", "process", "writes_outside", "listings_outside"):
        for record in report[name][:5]:
            print(f"    {name}: {record['event']} {record['paths'] or record['extra']}")


def assert_clean(done, report, site):
    counts = report["counts"]
    assert done.returncode == 0, done.stdout + done.stderr
    assert counts["network"] == 0, report["network"][:5]
    # The one fork of the generation child; nothing is executed (no exec, spawn, Popen or system).
    assert [record["event"] for record in report["process"]] == ["os.fork"], report["process"][:5]
    assert "생성 프로세스 종료 코드 0" in done.stdout
    assert counts["writes_outside"] == 0, report["writes_outside"][:5]
    assert counts["listings_outside"] == 0, report["listings_outside"][:5]
    assert counts["writes"] >= 1 and counts["listings"] >= 10          # the recorder was really on
    # Every request for a non-UNIX socket was refused inside Python, before any system call.
    blocked = int(done.stdout.split("막은 네트워크 호출 ")[1].split("건")[0])
    assert counts["inet_sockets"] == blocked
    assert sorted(os.listdir(site["output"])) == ["submission.jsonl"]
    assert kitcheck.run_kit_script(site["input"], site["output"]).all_valid
    assert os.listdir(site["home"]) == []                             # HOME untouched: every cache went to TMPDIR
    assert os.listdir(site["tmp"]) == ["kw_cache"]


@needs_kit
def test_fake_run_with_real_imports_touches_nothing_it_should_not(site):
    done, report = audited_run(site, "echo-v1h", {"fake_import_check": True})
    show("가짜 모델 + torch·transformers·peft import", report)
    assert_clean(done, report, site)
    import peft
    import torch
    import transformers
    for name, module in (("torch", torch), ("transformers", transformers), ("peft", peft)):
        assert f"import check: {name} {module.__version__}" in done.stdout
    assert "import check: transformers.Qwen3VLForConditionalGeneration ok" in done.stdout
    assert "import check: peft.PeftModel ok" in done.stdout
    assert "FAILED" not in done.stdout
    assert report["counts"]["inet_sockets"] <= 1                      # urllib3 probes IPv6 once when it is imported


@needs_kit
def test_fake_run_without_heavy_imports_is_clean_too(site):
    done, report = audited_run(site, "garbage", {})
    show("가짜 모델(garbage)", report)
    assert_clean(done, report, site)
    assert report["counts"]["inet_sockets"] == 0


@needs_kit
def test_real_path_without_cuda_is_clean(site):
    import torch
    if torch.cuda.is_available():
        pytest.skip("CUDA 가 있는 컴퓨터에서는 이 경로를 시험하지 않습니다")
    done, report = audited_run(site, "", {})
    show("실제 경로, CUDA 없음", report)
    assert_clean(done, report, site)
    assert "CUDA 없음" in done.stdout


@needs_kit
@pytest.mark.skipif(not (TINY_MODEL / "model.safetensors").is_file(), reason="작은 시험용 모델(data/tiny_qwen3vl)이 없습니다")
def test_loading_and_running_a_real_model_is_clean(site):
    """The real loader and generate loop (transformers from_pretrained, processor, generate) on the tiny model."""
    config = {"allow_cpu": True, "max_new_tokens": 24, "batch_size": 4, "max_pixels": 64 * 32 * 32, "min_pixels": 16 * 32 * 32}
    done, report = audited_run(site, "", config, model=TINY_MODEL)
    show("실제 로더 + 작은 무작위 모델(CPU)", report)
    assert_clean(done, report, site)
    assert "생성기 준비: 실제 모델" in done.stdout and "ok 10" in done.stdout
    assert report["counts"]["inet_sockets"] <= 1


def test_recorder_catches_what_it_should(tmp_path):
    """The audit is not vacuous: a script that misbehaves is reported in every category."""
    allowed, outside = tmp_path / "allowed", tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    script = tmp_path / "misbehave.py"
    script.write_text(
        "import glob, os, socket, subprocess, sys\n"
        "allowed, outside = sys.argv[1], sys.argv[2]\n"
        "os.listdir(allowed)\n"
        "open(os.path.join(allowed, 'ok.txt'), 'w').close()\n"
        "os.listdir(outside)\n"
        "list(os.scandir(os.path.dirname(outside)))\n"
        "glob.glob(os.path.join(outside, '*.txt'))\n"
        "open(os.path.join(outside, 'bad.txt'), 'w').close()\n"
        "os.mkdir(os.path.join(outside, 'made'))\n"
        "os.rename(os.path.join(allowed, 'ok.txt'), os.path.join(outside, 'moved.txt'))\n"
        "os.close(os.open(os.path.join(outside, 'low.txt'), os.O_WRONLY | os.O_CREAT))\n"
        "subprocess.run([sys.executable, '-c', 'pass'])\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "s.bind(('127.0.0.1', 0))\n"
        "s.close()\n"
        "socket.getaddrinfo('127.0.0.1', 80)\n"
        "a, b = socket.socketpair()\n"
        "a.close(); b.close()\n"
        "os._exit(0)\n", encoding="utf-8")
    log = tmp_path / "events.jsonl"
    done = subprocess.run([PY, str(PRELOAD), str(log), str(script), str(allowed), str(outside)],
                          capture_output=True, text=True, encoding="utf-8", cwd=allowed)
    assert done.returncode == 0, done.stderr
    report = audit_preload.classify(audit_preload.read_events(log), [allowed, *audit_preload.interpreter_roots()], [allowed])
    show("일부러 규칙을 어긴 스크립트", report)
    counts = report["counts"]
    assert {record["event"] for record in report["network"]} == {"socket.bind", "socket.getaddrinfo"}
    assert counts["inet_sockets"] == 1 and counts["unix_sockets"] >= 1
    assert counts["process"] >= 1
    assert {record["event"] for record in report["writes_outside"]} == {"open", "os.mkdir", "os.rename"}
    assert counts["writes_outside"] == 4 and counts["writes"] == 5
    listed = {os.path.realpath(path) for record in report["listings_outside"] for path in record["paths"]}
    assert listed == {os.path.realpath(outside), os.path.realpath(tmp_path)}


def run_python(code, env, cwd=REPO):
    done = subprocess.run([PY, "-B", "-c", code], capture_output=True, text=True, encoding="utf-8", cwd=cwd, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def test_apply_sets_the_switches_and_moves_every_cache_into_tmpdir(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = {"PATH": os.environ.get("PATH", ""), "TMPDIR": str(scratch), "HOME": str(tmp_path / "home"),
           "HF_HUB_OFFLINE": "0", "TRANSFORMERS_CACHE": "/elsewhere/cache", "HF_ENDPOINT": "https://example.invalid",
           "HF_TOKEN": "secret", "HF_HOME": "/elsewhere/hf", "WANDB_MODE": "online"}
    out = run_python("import json, os\nfrom kw.rt import offline\ninfo = offline.apply()\noffline.apply()\n"
                     "print(json.dumps({'info': info, 'env': dict(os.environ)}))", env)
    found = json.loads(out)
    environ, info = found["env"], found["info"]
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK",
                 "HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_DISABLE_PROGRESS_BARS"):
        assert environ[name] == "1", name
    assert environ["WANDB_MODE"] == "disabled" and environ["TOKENIZERS_PARALLELISM"] == "false"
    cache_root = os.path.join(str(scratch), "kw_cache")
    assert info["cache_root"] == cache_root and os.path.isdir(cache_root)
    for name in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "MPLCONFIGDIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
                 *offline.CACHE_HOMES):
        assert environ[name].startswith(cache_root + os.sep), name
    for name in ("TRANSFORMERS_CACHE", "HF_ENDPOINT", "HF_TOKEN"):
        assert name not in environ and name in info["removed"]
    assert environ["USER"] == "kw"                                     # no user name was set: getpass must not need passwd
    assert os.listdir(scratch) == ["kw_cache"] and not (tmp_path / "home").exists()


def test_apply_fills_in_home_and_takes_an_explicit_root(tmp_path):
    scratch, other = tmp_path / "scratch", tmp_path / "other"
    scratch.mkdir()
    out = run_python("import os\nfrom kw.rt import offline\ninfo = offline.apply()\n"
                     "print(info['tmp_root'], os.environ['HOME'], os.environ.get('USER'))",
                     {"PATH": os.environ.get("PATH", ""), "TMPDIR": str(scratch), "LOGNAME": "someone"})
    assert out.split() == [str(scratch), str(scratch), "None"]         # HOME filled in; a user name existed already
    explicit = run_python(f"from kw.rt import offline\nprint(offline.apply({str(other)!r})['cache_root'])",
                          {"PATH": os.environ.get("PATH", ""), "TMPDIR": str(scratch)})
    assert explicit.strip() == os.path.join(str(other), "kw_cache") and (other / "kw_cache").is_dir()
    assert offline.plan(str(other))["HF_HOME"] == os.path.join(str(other), "kw_cache", "hf")


def test_the_libraries_obey_the_environment(tmp_path):
    """huggingface_hub, transformers and torch (the installed versions) read what apply() sets."""
    code = (
        "import json, os\n"
        "from kw.rt import offline\n"
        "offline.apply()\n"
        "offline.block_network()\n"
        "import torch, torch.hub\n"
        "import huggingface_hub.constants as hub\n"
        "import transformers\n"
        "from transformers.utils import hub as transformers_hub, is_offline_mode\n"
        "print(json.dumps({'offline': hub.HF_HUB_OFFLINE, 'transformers_offline': is_offline_mode(),\n"
        "    'telemetry_off': hub.HF_HUB_DISABLE_TELEMETRY, 'implicit_token_off': hub.HF_HUB_DISABLE_IMPLICIT_TOKEN,\n"
        "    'paths': [hub.HF_HOME, hub.HF_HUB_CACHE, hub.HF_ASSETS_CACHE, hub.HF_TOKEN_PATH, hub.HF_XET_CACHE,\n"
        "              transformers_hub.TRANSFORMERS_CACHE, transformers_hub.HF_MODULES_CACHE, torch.hub.get_dir()],\n"
        "    'blocked': offline.blocked_calls()}))\n")
    env = {"PATH": os.environ.get("PATH", ""), "TMPDIR": str(tmp_path), "HOME": str(tmp_path / "home")}
    found = json.loads(run_python(code, env).strip().splitlines()[-1])
    assert found["offline"] is True and found["transformers_offline"] is True
    assert found["telemetry_off"] is True and found["implicit_token_off"] is True
    cache_root = os.path.join(str(tmp_path), "kw_cache")
    for path in found["paths"]:
        assert path.startswith(cache_root + os.sep), path
    assert found["blocked"] in ([], [["socket.__new__", "family=30"]], [["socket.__new__", "family=10"]])   # AF_INET6: macOS 30, Linux 10
    assert not (tmp_path / "home").exists()


def test_block_network_refuses_sockets_lookups_and_requests(tmp_path):
    code = (
        "import http.client, json, socket, urllib.request\n"
        "from kw.rt import offline\n"
        "offline.block_network(); offline.block_network()\n"
        "results = {}\n"
        "def attempt(name, call):\n"
        "    try:\n"
        "        call(); results[name] = 'allowed'\n"
        "    except PermissionError:\n"
        "        results[name] = 'refused'\n"
        "    except Exception as exc:\n"
        "        results[name] = 'refused' if isinstance(getattr(exc, 'reason', None), PermissionError) else type(exc).__name__\n"
        "attempt('inet', lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM))\n"
        "attempt('inet6', lambda: socket.socket(socket.AF_INET6, socket.SOCK_DGRAM))\n"
        "attempt('default', lambda: socket.socket())\n"
        "attempt('getaddrinfo', lambda: socket.getaddrinfo('127.0.0.1', 80))\n"
        "attempt('gethostbyname', lambda: socket.gethostbyname('127.0.0.1'))\n"
        "attempt('create_connection', lambda: socket.create_connection(('127.0.0.1', 9), timeout=1))\n"
        "attempt('urlopen', lambda: urllib.request.urlopen('http://127.0.0.1:9/', timeout=1))\n"
        "attempt('http', lambda: http.client.HTTPConnection('127.0.0.1', 9, timeout=1).connect())\n"
        "attempt('socketpair', lambda: [end.close() for end in socket.socketpair()])\n"
        "attempt('unix', lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close())\n"
        "attempt('gethostname', socket.gethostname)\n"
        "print(json.dumps({'results': results, 'blocked': len(offline.blocked_calls())}))\n")
    found = json.loads(run_python(code, {"PATH": os.environ.get("PATH", ""), "TMPDIR": str(tmp_path)}))
    refused = {name for name, verdict in found["results"].items() if verdict == "refused"}
    allowed = {name for name, verdict in found["results"].items() if verdict == "allowed"}
    assert refused == {"inet", "inet6", "default", "getaddrinfo", "gethostbyname", "create_connection", "urlopen", "http"}, found
    assert allowed == {"socketpair", "unix", "gethostname"}, found
    assert found["blocked"] >= 8


def test_main_prepares_the_environment_before_anything_heavy():
    source = (REPO / "submission_template" / "main.py").read_text(encoding="utf-8")
    order = [source.index(mark) for mark in ('os.environ["HF_HUB_OFFLINE"] = "1"', "offline.apply()", "offline.block_network()",
                                             "from kw.rt import runner")]
    assert order == sorted(order)
    assert "sys.dont_write_bytecode = True" in source and "os._exit(0)" in source
    for heavy in ("import torch", "import transformers", "import peft", "import numpy", "from PIL"):
        assert heavy not in source
