"""Regression tests for the runtime defects V3-1 to V3-5 of the third independent verification (2026-11-28).

    .venv/bin/python -m pytest tests/test_runtime_fixes_v3.py -q

V3-1  pack_zip's code version: a shipped kw/rt file that git does not track (git-ignored ones included)
      makes it "+dirty", and assemble says which file.
V3-2  kw.rt.vlm.orient turns a photo exactly as ImageOps.exif_transpose does, also when an odd EXIF tag
      makes exif_transpose raise; runner.check_image and vlm.load_image agree on every such photo.
V3-3  the imports check follows the literal import forms its docstring names.
V3-4  the secrets scan folds bytes literals of a .py file as it folds str literals.
V3-5  the runner stops waiting for the generation child once it is done or has exited, although a
      process it forked still holds the pipe.
"""

import ast
import io
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from kw import kitcheck
from kw.paths import BASELINE_DIR, LAWS_JSONL, REPO
from kw.rt import runner, vlm

sys.path.insert(0, str(REPO / "tools"))
import assemble_submission  # noqa: E402
import pack_zip  # noqa: E402

PY = sys.executable
TOKEN = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYzAbCdEfGh"          # the shape of a token, not a real one
needs_wheelhouse = pytest.mark.skipif(not (BASELINE_DIR / "wheelhouse").is_dir(), reason="운영사 베이스라인의 wheelhouse 가 없습니다")


# ----------------------------------------------------------------------------------------------
# V3-1. Code version and files git does not track.

def git(repo, *arguments):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *arguments],
                          capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def small_repo(tmp_path, monkeypatch):
    """A git repository with the shape assemble reads from, committed and clean; both tools point at it."""
    repo = tmp_path / "repo"
    files = {".gitignore": "*.npz\n__pycache__/\n", "kw/__init__.py": "", "kw/rt/__init__.py": "", "kw/rt/a.py": "X = 1\n"}
    files.update({f"submission_template/{name}": "{}\n" for name in assemble_submission.TEMPLATE_FILES + ("kw_config.json", "assets.json")})
    for relative, text in files.items():
        (repo / relative).parent.mkdir(parents=True, exist_ok=True)
        (repo / relative).write_text(text, encoding="utf-8")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "start")
    monkeypatch.setattr(assemble_submission, "REPO", repo)
    monkeypatch.setattr(pack_zip, "REPO", repo)
    return repo


def test_a_shipped_ignored_file_makes_the_code_version_dirty(small_repo):
    head = git(small_repo, "rev-parse", "--short=12", "HEAD")
    assert assemble_submission.untracked_sources() == [] and pack_zip.code_version() == head
    (small_repo / "kw" / "rt" / "__pycache__").mkdir()
    (small_repo / "kw" / "rt" / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"\x00")
    assert pack_zip.code_version() == head                                 # caches are not shipped
    probe = small_repo / "kw" / "rt" / "probe.npz"
    probe.write_bytes(b"PK\x05\x06" + bytes(18))
    assert git(small_repo, "check-ignore", "kw/rt/probe.npz") == "kw/rt/probe.npz"
    assert git(small_repo, "status", "--porcelain") == ""                  # what the old check looked at
    assert assemble_submission.untracked_sources() == ["kw/rt/probe.npz"]
    assert pack_zip.code_version() == head + "+dirty"
    probe.unlink()
    (small_repo / "kw" / "rt" / "new.py").write_text("Y = 2\n", encoding="utf-8")
    assert assemble_submission.untracked_sources() == ["kw/rt/new.py"] and pack_zip.code_version() == head + "+dirty"
    (small_repo / "kw" / "rt" / "new.py").unlink()
    (small_repo / "kw" / "rt" / "a.py").write_text("X = 2\n", encoding="utf-8")
    assert assemble_submission.untracked_sources() == [] and pack_zip.code_version() == head + "+dirty"


def test_outside_git_there_is_no_code_version(tmp_path, monkeypatch):
    (tmp_path / "kw" / "rt").mkdir(parents=True)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.setattr(assemble_submission, "REPO", tmp_path)
    monkeypatch.setattr(pack_zip, "REPO", tmp_path)
    assert assemble_submission.untracked_sources() is None and pack_zip.code_version() == ""


@needs_wheelhouse
def test_pack_names_the_untracked_file_and_marks_the_report(tmp_path, monkeypatch):
    monkeypatch.setattr(assemble_submission, "untracked_sources", lambda: ["kw/rt/probe.npz"])
    report = pack_zip.pack("untracked", tmp_path / "untracked.zip", allow_fake=True, fake_model="echo-c6")
    assert report.ok, report.problems
    summary = json.loads((tmp_path / "untracked.zip.report.json").read_text(encoding="utf-8"))
    assert summary["code"].endswith("+dirty")
    assert any("kw/rt/probe.npz" in warning and "git" in warning for warning in summary["warnings"])


def test_shipped_sources_are_what_assemble_ships(tmp_path):
    built = assemble_submission.assemble(tmp_path / "sub", fake_model="echo-c6", laws=LAWS_JSONL, with_wheelhouse=False)
    shipped = {path.relative_to(tmp_path / "sub").as_posix() for path in (tmp_path / "sub" / "kw").rglob("*") if path.is_file()}
    sources = assemble_submission.shipped_sources()
    assert shipped == {name for name in sources if name.startswith("kw/")}
    assert built["n_runtime_files"] == sum(name.startswith("kw/rt/") for name in sources)


# ----------------------------------------------------------------------------------------------
# V3-2. EXIF orientation.

def _exif_block(entries, data=b""):
    """A little-endian TIFF block: IFD0 with the given (tag, type, count, value) entries, then data."""
    head = b"II*\x00" + struct.pack("<I", 8) + struct.pack("<H", len(entries))
    body = b"".join(struct.pack("<HHII", *entry) for entry in entries)
    return head + body + struct.pack("<I", 0) + data


def _odd_exif(orientation):
    """Make (0x010F, an ASCII tag) stored as one RATIONAL, plus an Orientation: exif_transpose raises on it."""
    data_at = 8 + 2 + 12 * 2 + 4
    return _exif_block([(0x010F, 5, 1, data_at), (0x0112, 3, 1, orientation)], struct.pack("<II", 1, 1))


def _gradient(size):
    from PIL import Image
    image = Image.new("RGB", size)
    image.putdata([((x * 7) % 256, (y * 11) % 256, (x + y) % 256) for y in range(size[1]) for x in range(size[0])])
    return image


def _jpeg(path, block, size=(120, 60)):
    _gradient(size).save(path, "JPEG", exif=b"Exif\x00\x00" + block)
    return path


@pytest.mark.parametrize("orientation", range(1, 9))
def test_orient_gives_exactly_what_exif_transpose_gives(tmp_path, orientation):
    from PIL import Image, ImageOps
    exif = Image.Exif()
    exif[0x0112] = orientation
    path = tmp_path / "photo.png"
    _gradient((40, 24)).save(path, "PNG", exif=exif)                      # lossless, so pixels compare exactly
    with Image.open(path) as one, Image.open(path) as two:
        mine, theirs = vlm.orient(one).convert("RGB"), ImageOps.exif_transpose(two).convert("RGB")
    assert mine.size == theirs.size == ((24, 40) if orientation >= 5 else (40, 24))
    assert mine.tobytes() == theirs.tobytes()
    assert vlm.load_image(path).tobytes() == theirs.tobytes()


@pytest.mark.parametrize("orientation", [3, 6, 8])
def test_odd_exif_tag_no_longer_loses_the_photo(tmp_path, orientation):
    from PIL import Image, ImageOps
    path = _jpeg(tmp_path / "odd.jpg", _odd_exif(orientation))
    with Image.open(path) as image, pytest.raises(AttributeError):
        ImageOps.exif_transpose(image)                                     # the library function still raises
    assert runner.check_image(path, 150_000_000) == (True, "", (120, 60))
    loaded = vlm.load_image(path)
    assert loaded.mode == "RGB" and loaded.size == ((60, 120) if orientation in (6, 8) else (120, 60))
    assert vlm.image_size(path) == loaded.size[::-1]                       # (height, width) from the header agrees


def test_random_exif_blocks_check_and_load_agree(tmp_path):
    """Whatever check_image passes, load_image loads, turned as the header-only image_size predicts."""
    import warnings
    from PIL import Image, ImageOps
    rng = random.Random(20261128)
    tags = (0x010F, 0x0110, 0x0131, 0x0132, 0x011A, 0x011B, 0x0128, 0x8769, 0x013B)
    passed = same_as_library = 0
    for case in range(150):
        data_at = 8 + 2 + 12 * 6 + 4
        entries = [(rng.choice(tags), rng.randint(1, 12), rng.randint(1, 4), rng.choice([data_at, rng.randint(0, 1 << 16)]))
                   for _ in range(rng.randint(1, 5))]
        entries.insert(rng.randint(0, len(entries)), (0x0112, 3, 1, rng.randint(1, 8)))
        entries.sort()
        path = tmp_path / f"case{case}.jpg"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                _jpeg(path, _exif_block(entries, bytes(rng.randrange(256) for _ in range(48))), size=(36, 20))
            except Exception:
                continue                                                   # Pillow refused to write this block
            ok, _reason, _size = runner.check_image(path, 150_000_000)
            if not ok:
                continue
            passed += 1
            loaded = vlm.load_image(path)
            assert loaded.size[::-1] == vlm.image_size(path), case
            try:
                with Image.open(path) as image:
                    expected = ImageOps.exif_transpose(image).convert("RGB")
            except Exception:
                continue
            same_as_library += 1
            assert loaded.tobytes() == expected.tobytes(), case
    assert passed >= 100 and same_as_library >= 50, (passed, same_as_library)


# ----------------------------------------------------------------------------------------------
# V3-3. Literal imports in the forms the imports check names.

def found_modules(code):
    visitor = pack_zip._ImportVisitor()
    visitor.visit(ast.parse(code))
    plain = {"builtins", "importlib", "importlib.util", "json", "pkgutil", "re", "runpy", "torch"}   # the import statements
    return sorted({module for _line, _level, module, _names, _nested in visitor.found} - plain)


@pytest.mark.parametrize("code", [
    "import builtins\nbuiltins.exec('import sklearn')\n",
    "import builtins\ngetattr(builtins, 'exec')('import sklearn')\n",
    "getattr(__builtins__, 'eval')('__import__(\"sklearn\")')\n",
    "import importlib\nload: object = importlib.import_module\nload('sklearn')\n",
    "import importlib\nload, other = importlib.import_module, 1\nload('sklearn')\n",
    "import importlib\n[load, other] = [importlib.import_module, 1]\nload('sklearn')\n",
    "from importlib import *\nimport_module('sklearn')\n",
    "from runpy import *\nrun_module('sklearn')\n",
    "def get():\n    return load('sklearn')\n\n\nimport importlib\nload = importlib.import_module\n",
    "import importlib\nfirst = importlib.import_module\nsecond = first\nsecond('sklearn')\n",
    "(load := __import__)('sklearn')\n",
    "if (load := __import__):\n    load('sklearn')\n",
    "run = exec\nrun('import sklearn')\n",
    "exec(b'import sk' b'learn')\n",
    "compile(source='import sklearn', filename='x', mode='exec')\n",
    "def outer():\n    import importlib\n    load = importlib.import_module\n    def inner():\n        return load('sklearn')\n    return inner\n",
], ids=["builtins.exec", "getattr-exec", "getattr-eval", "annotated-alias", "tuple-alias", "list-alias", "star-importlib",
        "star-runpy", "alias-below-use", "alias-of-alias", "walrus-call", "walrus-bind", "exec-alias", "exec-bytes",
        "compile-keyword", "enclosing-function-alias"])
def test_claimed_import_forms_are_found(code):
    assert found_modules(code) == ["sklearn"]


@pytest.mark.parametrize("code", [
    "def f():\n    load = __import__\n    return load('kw')\n\n\ndef g(load):\n    return load('x.json')\n",
    "import importlib\nload = importlib.import_module\n\n\ndef g(load, *rest, **named):\n    return load('x.json')\n",
    "import json\nload = __import__\nload = json.loads\nload('{\"a\": 1}')\n",
    "import re\nre.compile(r'CUDA out of memory|x')\nre.compile('abc|def')\n",
    "import torch\nmodel = torch.compile(object)\nmodel.eval()\n",
    "import importlib.util\nimportlib.util.find_spec('sklearn')\n",
    "import importlib\nload, other = 1, importlib.import_module\nload('x.json')\n",
], ids=["function-local-alias-stays-local", "parameter-hides-alias", "rebound-name", "regex-compile", "torch-compile",
        "find-spec-is-a-probe", "tuple-pairs-by-position"])
def test_other_calls_are_not_taken_for_imports(code):
    assert found_modules(code) in ([], ["kw"])


# ----------------------------------------------------------------------------------------------
# V3-4. Bytes literals in the secrets scan.

@pytest.mark.parametrize("code", [
    f'TOKEN = (b"{TOKEN[:10]}"\n         b"{TOKEN[10:]}")\n',
    f'TOKEN = b"{TOKEN[:10]}" + b"{TOKEN[10:]}"\n',
    f'TOKEN = b"".join([b"{TOKEN[:10]}", b"{TOKEN[10:]}"])\n',
    f'TOKEN = b"{TOKEN[::-1]}"[::-1]\n',
    "TOKEN = b'" + "".join(f"\\x{ord(char):02x}" for char in TOKEN) + "'\n",
    "HOME = b'/Users/' + b'someone'\n",
], ids=["bytes-over-two-lines", "bytes-plus", "bytes-join", "bytes-reversed", "bytes-hex-escapes", "bytes-home-path"])
def test_secrets_split_over_bytes_literals_are_found(code):
    found = pack_zip._scan([pack_zip._python_strings(code.encode("utf-8"))])
    assert {kind for kind, _text in found} & {"hf_token", "mac_home"}, found


def test_plain_bytes_literals_of_the_runtime_are_not_secrets():
    for path in sorted((REPO / "kw" / "rt").glob("*.py")):
        assert pack_zip._scan([pack_zip._python_strings(path.read_bytes())]) == set(), path.name


# ----------------------------------------------------------------------------------------------
# V3-5. The parent stops waiting once the generation child is done or gone.

HELPER_FAKES = r'''

# ---- fakes appended by tests/test_runtime_fixes_v3.py (test copy only) ----
import os as _os


def _fork_quiet_helper(seconds):
    """A forked helper that keeps the child's end of the pipe, like multiprocessing's fork start method."""
    if _os.fork() == 0:
        for fd in (0, 1, 2):
            _os.close(fd)
        time.sleep(seconds)
        _os._exit(0)


class FixDoneWithHelper(EchoC6):
    def generate(self, batch, max_new_tokens, max_time):
        _fork_quiet_helper(20)
        return super().generate(batch, max_new_tokens, max_time)


class FixExitWithHelper(EchoC6):
    """The first batch is answered and leaves a helper; the second call ends the child with code 5."""
    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls = 0

    def plan_batches(self, items, batch_size):
        return chunk(items, 2)

    def generate(self, batch, max_new_tokens, max_time):
        self.calls += 1
        if self.calls == 1:
            _fork_quiet_helper(20)
        if self.calls == 2:
            _os._exit(5)
        return super().generate(batch, max_new_tokens, max_time)


FAKES.update({"fix-done-helper": FixDoneWithHelper, "fix-exit-helper": FixExitWithHelper})
'''


@pytest.fixture(scope="module")
def helper_submission(tmp_path_factory):
    folder = tmp_path_factory.mktemp("v3_helper") / "sub"
    assemble_submission.assemble(folder, fake_model="echo-c6", laws=LAWS_JSONL, with_wheelhouse=False)
    with open(folder / "kw" / "rt" / "fakes.py", "a", encoding="utf-8") as handle:
        handle.write(HELPER_FAKES)
    return folder


def _photos(folder, n):
    from PIL import Image
    (folder / "images").mkdir(parents=True)
    ids = [f"{index:032x}" for index in range(n)]
    for one in ids:
        Image.new("RGB", (64, 48), (120, 130, 140)).save(folder / "images" / f"{one}.jpg", "JPEG")
    (folder / "manifest.jsonl").write_text("".join(json.dumps({"image_id": one}) + "\n" for one in ids), encoding="utf-8")


def _run(submission, tmp_path, fake, n=8):
    inp, out, home = tmp_path / "in", tmp_path / "out", tmp_path / "home"
    _photos(inp, n)
    home.mkdir()
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(home), "KWATER_SEED": "42", "PYTHONHASHSEED": "42",
           "KW_FAKE_MODEL": fake, "KW_TIME_BUDGET_SEC": "6"}
    started = time.monotonic()
    done = subprocess.run([PY, "main.py", "--input-dir", str(inp), "--output-dir", str(out)], cwd=submission, env=env,
                          capture_output=True, timeout=60)
    seconds = time.monotonic() - started
    log = (done.stdout + done.stderr).decode("utf-8", "replace")
    verdict = kitcheck.run_kit_script(inp, out)
    assert done.returncode == 0 and verdict.all_valid and verdict.total == n, log[-1500:]
    return seconds, log.split("실행 요약", 1)[1]


def test_a_done_child_is_not_waited_for_until_its_helper_lets_go(helper_submission, tmp_path):
    seconds, summary = _run(helper_submission, tmp_path, "fix-done-helper")
    assert summary.startswith(": ok 8") and "생성 프로세스 종료 코드 0" in summary, summary
    assert "강제 종료" not in summary and seconds < 5, (seconds, summary)


def test_a_child_that_exits_early_is_noticed_although_its_helper_holds_the_pipe(helper_submission, tmp_path):
    seconds, summary = _run(helper_submission, tmp_path, "fix-exit-helper")
    assert "not_reached 6 · ok 2 ·" in summary and "생성 프로세스 종료 코드 5" in summary, summary
    assert "강제 종료" not in summary and seconds < 5, (seconds, summary)
