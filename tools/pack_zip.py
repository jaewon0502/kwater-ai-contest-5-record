"""Pack the submission ZIP and check what the organiser kit does not check.

    .venv/bin/python tools/pack_zip.py --name NAME --out dist/NAME.zip [--fake-model NAME --allow-fake]
        [--model-dir P --adapter-dir P --prompt P] [--config-json JSON] [--laws P] [--wheelhouse P]
        [--assets-json P] [--readme P] [--fusion-probe P] [--link copy|hard] [--keep-folder]
    .venv/bin/python tools/pack_zip.py --check dist/NAME.zip [--allow-fake]

Dev-only (not shipped). Packing does four things:
  1. tools/assemble_submission.py builds the folder <out folder>/NAME/ : main.py, README.md, kw/rt,
     kw_config.json, assets.json, laws.jsonl, requirements.lock, wheelhouse/ (the five wheels of the
     organiser baseline unless --wheelhouse is given) and the model folders when they are given.
     assets.json and README.md are the templates unless --assets-json / --readme are given; the
     templates describe v0 (the organiser's base model with its public adapter, unmodified);
  2. the folder is checked (list below);
  3. its files are written to NAME.zip from inside the folder, so main.py is at the top of the ZIP;
  4. the ZIP is read back and checked again entry by entry, then its sha256 is printed and
     NAME.zip.report.json (size, sha256, configuration, code commit, CRC of every entry) is written
     next to it. The commit carries "+dirty" when a shipped source (kw/rt, kw/__init__.py, the
     template) is changed or is a file git does not track, git-ignored ones included; packing still
     succeeds and says so in the warnings. The folder is removed unless --keep-folder.
The same inputs give the same bytes: entries are sorted, stored without compression, and every
entry carries the same time and mode. A failed check leaves no ZIP and ends with exit code 1.

Checks (the kit covers only a part: main.py and assets.json at the top, links, repeated and
encrypted entries, the assets.json rules, and "-" lines or addresses in the lock):
  layout    main.py, assets.json and README.md at the top; no caches or Finder leftovers
  names     every path component, and the ZIP's own file name, matches [A-Za-z0-9_.-]
  links     regular files only: no symbolic links, no special files
  secrets   no token (hf_, sk-, ghp_, AKIA, ...), private key, e-mail address or personal path
            (/Users/, /home/<name>, ~/Downloads, /Volumes/<name>, /var/folders, /mnt/<c>/Users,
            /content/drive) in a text file (UTF-8, or UTF-16/32 with or without a byte order mark),
            in the str and bytes constants of a .py file after folding (concatenation, escapes,
            reversal), in a safetensors header, or in the member names and string arrays of an .npz
            (the A·B probe's info, stored as UTF-32); other binary files (pickles) are searched for
            credentials
  imports   every import of every shipped .py resolves to the standard library, a package of the
            scoring image (kit README section 8), a wheel in wheelhouse/ or a shipped module. Also
            the literal forms of importlib.import_module / __import__ / runpy.run_module /
            pkgutil.resolve_name (keyword argument, alias, getattr, folded string) and the code
            given to exec / eval / compile as a literal; _ImportVisitor lists the forms followed and
            those that are not (names computed at run time). Submodules and imported names of a wheel
            are looked up in the wheel; those of an image package in the same version installed here
  lock      requirements.lock lines are exactly "name==version --hash=sha256:<hex>"
  wheels    every locked package has a wheel with that sha256 whose tags fit CPython 3.12 on
            manylinux x86_64 (or py3-none-any); what a wheel requires is in the image or locked too
  assets    the kit's own manifest check (kit_local/kit/zipcheck.py); locked packages are declared;
            what assets.json says about the model matches what is shipped: an adapter "put on top"
            or the organiser's adapter "used unmodified" needs that adapter in the ZIP (sha256 of
            adapter_model.safetensors), and a model trained here (kw_train_meta.json) needs a data
            item that declares the training. A README.md left as the template is a warning then
  config    kw_config.json holds known keys; fake_model is empty unless --allow-fake; the model,
            adapter, prompt and statute paths are relative and inside the submission, and the files
            they name are in the ZIP. For a real model also: the hard stop of a 200-photo Public run
            and a 300-photo Private run stays 60 s inside the rules' limit (1800 s / 3600 s), photos
            as large as the largest training photo are decoded, the pixel range and max_new_tokens
            can produce an answer; header_thresholds needs header codes with numbers in [0, 1] and a
            model whose kw_train_meta.json names a v1h prompt_version (ending in "_h"); fusion_probe
            (A·B fusion) needs that file in the ZIP, loadable without pickle as kw.rt.fusion loads it,
            the 8 major codes in order, as many feature columns as the vision tower gives (hidden_size
            + out_hidden_size of the model's config.json, else 3584), finite values, std > 0, the
            probe's pixel range recorded in its info and equal to the config's, header_thresholds
            (hence a v1h model) and 0 <= fusion_weight_a <= 1; fusion_mode "prob" or "logit" and
            fusion_codes distinct header codes of the probe, neither set without fusion_probe;
            caselib_file (text modes caselib, caselib2, caselib2_outcome) needs that file, loadable for the
            mode (version 2 for caselib2 and caselib2_outcome), every article of it in the shipped statute
            file, and for caselib2_outcome at least one outcome sentence (outcome_min_prob in [0, 1]) and one
            assets.json data entry naming that file with its sha256 in the revision
  knobs    only when knobs.json is shipped (big/knobs.py; or --require-knobs): the slot is SLOT bytes of canonical
            ASCII JSON plus padding (knobs.encode), valid for the runtime (knobs.validate with the header codes of
            kw_config.json), every path it names is an entry, kw_config.json with the knobs "kw" overlay passes the
            config checks and the time guards, and assets.json does not hash-declare it. In a ZIP also: the slot entry
            is stored with flags 0, SLOT bytes in both headers, and its data ends where the next record starts
  size     at most 20,000,000,000 bytes
  archive   (ZIP only) no repeated or encrypted entry, every entry reads back with a correct CRC; with a knobs.json
            slot also every local header equals its central-directory entry (name, CRC, sizes, method, flags) and
            the entries tile the file up to the central directory (big/knobs_zip.raw_problems)
"""

import argparse
import ast
import dataclasses
import email.parser
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import io
import itertools
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import InvalidWheelFilename, canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version

REPO = Path(__file__).resolve().parents[1]
for _entry in (str(REPO), str(REPO / "tools")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import assemble_submission  # noqa: E402
from kw.rt import timebudget  # noqa: E402

KIT = REPO / "kit_local"
TEMPLATE_README = REPO / "submission_template" / "README.md"
SIZE_LIMIT = 20_000_000_000        # rules: ZIP "20GB 이하". The unit is not stated, so the smaller reading (10^9) is used.
REQUIRED_TOP = ("main.py", "assets.json", "README.md")
NAME_PART = re.compile(r"[A-Za-z0-9_.-]+")
JUNK_NAMES = {"__pycache__", ".DS_Store", "__MACOSX", ".git", ".ipynb_checkpoints", ".pytest_cache", "Thumbs.db"}
ZIP_TIME = (2026, 1, 1, 0, 0, 0)   # one fixed time for every entry (well inside the range a ZIP can carry)
ZIP_MODE = 0o100644

# The scoring image, read inside the container on 2026-11-28 (docs/ZIP_포장과_키트점검.md):
# Python 3.12.3, glibc 2.39, x86_64, pip 24.0.
TARGET_PYTHON = "3.12.3"
TARGET_GLIBC_MINOR = 39
MARKER_ENV = {
    "python_version": "3.12", "python_full_version": TARGET_PYTHON, "implementation_name": "cpython",
    "implementation_version": TARGET_PYTHON, "platform_python_implementation": "CPython", "os_name": "posix",
    "sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64", "platform_release": "",
    "platform_version": "", "extra": "",
}
# Distribution (kit README section 8) -> importable top-level names, where they are not simply the
# distribution name with "-" written as "_". Compared with the files of all 61 distributions in the
# scoring image (importlib.metadata) on 2026-11-28; every nvidia-* distribution installs into "nvidia".
IMPORT_NAMES = {
    "attrs": ("attr", "attrs"),
    "cuda-bindings": ("cuda",),
    "cuda-pathfinder": ("cuda",),
    "cuda-toolkit": (),
    "pillow": ("PIL",),
    "protobuf": ("google",),
    "pyyaml": ("yaml", "_yaml"),
    "rpds-py": ("rpds",),
    "setuptools": ("setuptools", "pkg_resources", "_distutils_hack"),
    "sympy": ("sympy", "isympy"),
    "torch": ("torch", "functorch", "torchgen"),
}
# Imports of modules that are not shipped, accepted because they sit inside a function that only a
# developer command line reaches (the check below still refuses them at module level).
DEV_ONLY_IMPORTS = {("kw/rt/laws.py", "kw.paths"), ("kw/rt/postprocess.py", "kw.paths")}
# Calls that import the module they are given, and the keyword that can carry its name.
IMPORT_CALLS = {"import_module": "name", "__import__": "name", "run_module": "mod_name", "resolve_name": "name"}
# Calls that run the code they are given (compile also takes it by the keyword "source").
CODE_CALLS = ("exec", "eval", "compile")
# Modules a from-import can take those functions from; `from M import *` binds the ones listed.
CALL_HOMES = {"importlib": ("__import__", "import_module"), "builtins": ("__import__", "compile", "eval", "exec"),
              "runpy": ("run_module",), "pkgutil": ("resolve_name",)}
_DOTTED_NAME = re.compile(r"[^\W\d]\w*(?:\.[^\W\d]\w*)*")

# What assets.json must agree with (check_assets).
ORGANISER_ADAPTER_SHA256 = "24037dbe4b3a6e165e5023031e16fc2fb4a0b34a7d536a0fcd628bc0cf743093"   # kwater-baseline adapter (docs/D1_베이스라인_실측.md)
TRAIN_META = "kw_train_meta.json"        # written next to every adapter by kw.train_lora, copied into a merged model
MERGE_INFO = "merge_info.json"           # written into a merged model by tools/merge_lora.py
ON_TOP = re.compile(r"어댑터[^.,;()]*?(얹|올려|붙여)")

# The rules (대회규정): Public 200장 · Private 300장, 패키지 설치부터 결과 저장까지 Public 30분 · Private 60분.
RULE_RUNS = (("Public", 200, 1800), ("Private", 300, 3600))
INSTALL_RESERVE_SEC = 60                 # install before main.py starts (16-21 s measured on the kit) and the final write
LARGEST_TRAINING_PIXELS = 34_159_711     # 7127 x 4793, the largest photo of the training set
TRAINED_MIN_PIXELS = 128 * 32 * 32       # the organiser adapter's min_pixels (vlm.MIN_PIXELS)
MIN_ANSWER_TOKENS = 16                   # fewer tokens cannot name one hazard code
SHORT_ANSWER_TOKENS = 64                 # the C9 header alone is 47 tokens

_SECRETS = re.compile(
    rb"(?P<hf_token>hf_[A-Za-z0-9]{20,})"
    rb"|(?P<api_key>(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,})"
    rb"|(?P<github_token>gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{22,})"
    rb"|(?P<aws_key>(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9]))"
    rb"|(?P<google_key>AIza[0-9A-Za-z_-]{35})"
    rb"|(?P<private_key>-----BEGIN [A-Z ]*PRIVATE KEY-----)"
    rb"|(?P<email>[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})"
    rb"|(?P<mac_home>(?<![A-Za-z0-9._-])/Users/[^/\s\"'\\<>]+)"       # not the path part of a web address
    rb"|(?P<linux_home>(?<![A-Za-z0-9._-])/home/[A-Za-z0-9._-]+)"
    rb"|(?P<tilde_home>(?<![A-Za-z0-9._-])~/(?:Downloads|Desktop|Documents|Library|Dropbox|OneDrive|Pictures|Movies|Music|iCloud|Google ?Drive)(?![A-Za-z0-9_]))"
    rb"|(?P<mac_volume>(?<![A-Za-z0-9._-])/Volumes/[^/\s\"'\\<>]+)"
    rb"|(?P<mac_temp>(?<![A-Za-z0-9._-])(?:/private)?/var/folders/[A-Za-z0-9_+-]{2}/)"
    rb"|(?P<wsl_home>(?<![A-Za-z0-9._-])/mnt/[A-Za-z]/Users/[^/\s\"'\\<>]+)"
    rb"|(?P<colab_drive>/content/g?drive)"
    rb"|(?P<windows_home>[A-Za-z]:\\{1,2}Users\\{1,2}[^\\\s\"']+)")
SECRET_WORDS = {
    "hf_token": "Hugging Face 토큰", "api_key": "sk- 로 시작하는 API 키", "github_token": "GitHub 토큰",
    "aws_key": "AWS 접근 키", "google_key": "Google API 키", "private_key": "개인 키", "email": "전자우편 주소",
    "mac_home": "맥 사용자 폴더 경로", "linux_home": "리눅스 사용자 폴더 경로", "tilde_home": "~ 아래 개인 폴더 경로",
    "mac_volume": "맥 외장 디스크 경로", "mac_temp": "맥 임시 폴더 경로", "wsl_home": "WSL 의 Windows 사용자 폴더 경로",
    "colab_drive": "Colab Drive 경로", "windows_home": "Windows 사용자 폴더 경로",
}
MASKED = {"hf_token", "api_key", "github_token", "aws_key", "google_key"}
# Patterns that random binary data does not produce by chance; the only ones used on binary files.
CREDENTIALS = {"hf_token", "api_key", "github_token", "aws_key", "google_key", "private_key"}
TEXT_READ_LIMIT = 64 << 20               # bytes of one file read whole (larger text files are streamed; binary ones cut here)
_CONTINUATION = re.compile(rb"\\\r?\n")
LOCK_LINE = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9][A-Za-z0-9.!+_-]*) --hash=sha256:([0-9a-f]{64})")
CHECKS = (("layout", "구성"), ("names", "이름"), ("links", "링크"), ("secrets", "비밀값·개인 경로"), ("imports", "import"),
          ("lock", "requirements.lock"), ("wheels", "wheelhouse"), ("assets", "assets.json"), ("config", "kw_config.json"),
          ("knobs", "knobs.json"), ("size", "크기"), ("archive", "ZIP 항목"))


class PackError(Exception):
    """The ZIP cannot be made or read as asked; the message says what to fix."""


@dataclasses.dataclass(frozen=True)
class Problem:
    check: str
    where: str
    message: str


@dataclasses.dataclass
class Report:
    label: str
    problems: list = dataclasses.field(default_factory=list)
    warnings: list = dataclasses.field(default_factory=list)
    notes: dict = dataclasses.field(default_factory=dict)       # check -> one line of what was looked at
    facts: dict = dataclasses.field(default_factory=dict)       # bytes, sha256, entries, config, seed

    @property
    def ok(self):
        return not self.problems

    def failed(self):
        return sorted({problem.check for problem in self.problems})

    def add(self, check, where, message):
        self.problems.append(Problem(check, where, message))


# ----------------------------------------------------------------------------------------------
# Two views with one interface: a folder, and the entries of a ZIP.

class FolderTree:
    """Everything below a folder that is not a directory, by POSIX path relative to the folder."""

    def __init__(self, root):
        self.root = Path(root)
        self.label = str(root)
        self.kinds, self.sizes, self.folders = {}, {}, []
        for folder, dirs, files in os.walk(self.root):
            kept = []
            for name in sorted(dirs + files):
                path = Path(folder) / name
                info = path.lstat()
                relative = path.relative_to(self.root).as_posix()
                if stat.S_ISDIR(info.st_mode):
                    kept.append(name)
                    self.folders.append(relative)
                    continue
                regular = stat.S_ISREG(info.st_mode)
                self.kinds[relative] = "file" if regular else "symlink" if stat.S_ISLNK(info.st_mode) else "special"
                self.sizes[relative] = info.st_size if regular else 0
            dirs[:] = kept                       # a symbolic link to a folder is an entry, not a folder to walk
        self.names = sorted(self.kinds)

    def open(self, name):
        return open(self.root / name, "rb")


class ZipTree:
    """The same view of a ZIP file. Directory entries are kept apart; a repeated name keeps its first entry."""

    def __init__(self, path):
        self.label = str(path)
        try:
            self.archive = zipfile.ZipFile(path)
        except (zipfile.BadZipFile, OSError) as exc:
            raise PackError(f"ZIP 을 열 수 없습니다: {path} ({type(exc).__name__})") from exc
        self.kinds, self.sizes, self.infos = {}, {}, {}
        self.folders, self.repeated, self.encrypted = [], [], []
        for info in self.archive.infolist():
            name = info.orig_filename
            if info.flag_bits & 1:
                self.encrypted.append(name)
            if name.endswith("/"):
                self.folders.append(name.rstrip("/"))
                continue
            if name in self.infos:
                self.repeated.append(name)
                continue
            kind = stat.S_IFMT(info.external_attr >> 16)
            self.kinds[name] = "file" if kind in (0, stat.S_IFREG) else "symlink" if kind == stat.S_IFLNK else "special"
            self.sizes[name] = info.file_size
            self.infos[name] = info
        self.names = sorted(self.kinds)

    def open(self, name):
        return self.archive.open(self.infos[name])


class _OverlayTree:
    """A tree with some files' bytes replaced (check_knobs: kw_config.json with the knobs kw overlay)."""

    def __init__(self, tree, replaced):
        self.tree, self.replaced = tree, dict(replaced)
        self.label, self.kinds, self.names = tree.label, tree.kinds, tree.names
        self.sizes = dict(tree.sizes, **{k: len(v) for k, v in self.replaced.items()})
        self.folders = tree.folders

    def open(self, name):
        if name in self.replaced:
            return io.BytesIO(self.replaced[name])
        return self.tree.open(name)


def read(tree, name):
    """Bytes of one regular entry."""
    with tree.open(name) as handle:
        return handle.read()


def _is_file(tree, name):
    return tree.kinds.get(name) == "file"


# ----------------------------------------------------------------------------------------------
# What the scoring image provides, and what the wheelhouse adds.

def base_image(readme=None):
    """{canonical distribution name: version} from section 8 of the kit README."""
    text = Path(readme or KIT / "README.txt").read_text(encoding="utf-8")
    parts = text.split("\n## 8.", 1)
    found = dict(re.findall(r"(?m)^[ \t]+([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+)[ \t]*$", parts[1])) if len(parts) == 2 else {}
    if not found:
        raise PackError("키트 README 8절에서 기본 이미지 패키지 목록을 읽지 못했습니다")
    return {canonicalize_name(name): version for name, version in found.items()}


def import_names(distribution):
    """Top-level module names a distribution of the scoring image installs."""
    name = canonicalize_name(distribution)
    if name.startswith("nvidia-"):
        return ("nvidia",)
    return IMPORT_NAMES.get(name, (name.replace("-", "_"),))


def target_tags():
    """Wheel tags pip accepts in the scoring image: CPython 3.12, glibc 2.39, x86_64."""
    platforms = [f"manylinux_2_{minor}_x86_64" for minor in range(TARGET_GLIBC_MINOR, 4, -1)]
    platforms += ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
    return frozenset(cpython_tags((3, 12), abis=["cp312"], platforms=platforms)) \
        | frozenset(compatible_tags((3, 12), interpreter="cp312", platforms=platforms))


@dataclasses.dataclass
class Wheel:
    entry: str                   # path inside the submission, e.g. wheelhouse/peft-0.17.1-py3-none-any.whl
    sha256: str
    name: str = ""               # canonical distribution name from the file name
    version: str = ""
    tags: frozenset = frozenset()
    files: frozenset = frozenset()
    requires: tuple = ()
    requires_python: str = ""
    error: str = ""
    data: bytes = dataclasses.field(default=b"", repr=False, compare=False)   # the wheel file, for module sources

    def source(self, dotted):
        """Source bytes of a pure-Python module or package in the wheel; None when it is not one."""
        path = dotted.replace(".", "/")
        with zipfile.ZipFile(io.BytesIO(self.data)) as archive:
            for name in (path + "/__init__.py", path + ".py"):
                if name in self.files:
                    return archive.read(name)
        return None

    def modules(self):
        """Top-level importable names in the wheel."""
        found = set()
        for path in self.files:
            first, _, rest = path.partition("/")
            if first.endswith((".dist-info", ".data")):
                continue
            if rest:
                found.add(first)
            elif first.endswith((".py", ".so")):
                found.add(first.split(".")[0])
        return found

    def has_module(self, dotted):
        path = dotted.replace(".", "/")
        return any(name in (path + ".py", path + "/__init__.py") or (name.startswith(path + ".") and name.endswith(".so"))
                   for name in self.files)


def load_wheels(tree):
    """A Wheel for every .whl directly under wheelhouse/ (hash, tags and metadata read from the file itself)."""
    wheels = []
    for entry in tree.names:
        if not (entry.startswith("wheelhouse/") and entry.endswith(".whl") and entry.count("/") == 1 and _is_file(tree, entry)):
            continue
        data = read(tree, entry)
        wheel = Wheel(entry, hashlib.sha256(data).hexdigest(), data=data)
        try:
            name, version, _build, tags = parse_wheel_filename(entry.split("/", 1)[1])
            wheel.name, wheel.version, wheel.tags = canonicalize_name(name), str(version), frozenset(tags)
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                wheel.files = frozenset(archive.namelist())
                meta = [item for item in wheel.files if item.endswith(".dist-info/METADATA") and item.count("/") == 1]
                if len(meta) != 1:
                    raise ValueError("METADATA 가 하나가 아닙니다")
                fields = email.parser.Parser().parsestr(archive.read(meta[0]).decode("utf-8", errors="replace"))
            inner = (canonicalize_name(fields.get("Name", "")), str(Version(fields.get("Version", ""))))
            if inner != (wheel.name, wheel.version):
                raise ValueError(f"파일 이름과 METADATA 가 다릅니다 ({inner[0]} {inner[1]})")
            wheel.requires = tuple(fields.get_all("Requires-Dist") or ())
            wheel.requires_python = fields.get("Requires-Python", "") or ""
        except (InvalidWheelFilename, InvalidVersion, zipfile.BadZipFile, ValueError, KeyError) as exc:
            wheel.error = f"{type(exc).__name__}: {exc}"[:200]
        wheels.append(wheel)
    return wheels


# ----------------------------------------------------------------------------------------------
# Checks. Each one adds Problems to the report and leaves one line in report.notes.

def check_layout(tree, report):
    for name in REQUIRED_TOP:
        if not _is_file(tree, name):
            report.add("layout", name, "ZIP 맨 위에 있어야 하는 파일이 없습니다")
    tops = {name.split("/", 1)[0] for name in tree.names}
    if not _is_file(tree, "main.py") and len(tops) == 1 and _is_file(tree, f"{next(iter(tops))}/main.py"):
        report.add("layout", next(iter(tops)) + "/", "폴더째 압축했습니다. 폴더 안에서 압축해 main.py 가 맨 위에 오게 하세요")
    for name in tree.names + tree.folders:
        parts = name.split("/")
        if JUNK_NAMES.intersection(parts) or parts[-1].endswith((".pyc", ".pyo")):
            report.add("layout", name, "넣으면 안 되는 파일입니다(캐시·Finder 흔적)")
    report.notes["layout"] = f"파일 {len(tree.names)}개, 맨 위 {len(tops)}개 항목"


def check_names(tree, report):
    for name in tree.names + tree.folders:
        bad = [part for part in name.split("/") if not NAME_PART.fullmatch(part) or part in (".", "..")]
        if bad:
            report.add("names", name, f"경로에 영문자·숫자·'_'·'.'·'-' 밖의 글자가 있습니다: {bad[0]!r}")
    report.notes["names"] = f"경로 {len(tree.names) + len(tree.folders)}개"


def check_links(tree, report):
    for name in tree.names:
        if tree.kinds[name] == "symlink":
            report.add("links", name, "심볼릭 링크입니다. 실제 파일을 넣으세요")
        elif tree.kinds[name] != "file":
            report.add("links", name, "일반 파일이 아닙니다")
    report.notes["links"] = f"일반 파일 {sum(kind == 'file' for kind in tree.kinds.values())}개"


def _scan(blocks, kinds=None):
    """{(kind, text)} of everything _SECRETS finds in a stream of byte blocks (only `kinds` when given)."""
    found, tail = set(), b""
    for block in blocks:
        data = tail + block
        for match in _SECRETS.finditer(data):
            if kinds is None or match.lastgroup in kinds:
                found.add((match.lastgroup, match.group(0).decode("utf-8", errors="replace")))
        tail = data[-512:]                      # a value cut by a block border is seen whole next time
    return found


def _wide_text(data):
    """The text of a UTF-16 / UTF-32 file (with or without a byte order mark), or None."""
    for bom, codec in ((b"\xff\xfe\x00\x00", "utf-32-le"), (b"\x00\x00\xfe\xff", "utf-32-be"),
                       (b"\xff\xfe", "utf-16-le"), (b"\xfe\xff", "utf-16-be")):
        if data.startswith(bom):
            try:
                return data[len(bom):].decode(codec)
            except UnicodeDecodeError:
                return None
    if len(data) < 4 or data.count(0) * 3 < len(data):
        return None                             # wide text of mostly ASCII is about half NUL bytes
    for codec in ("utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"):
        try:
            text = data.decode(codec)
        except UnicodeDecodeError:
            continue
        if text and sum(ch.isprintable() or ch in "\t\r\n" for ch in text) >= 0.95 * len(text):
            return text
    return None


def _fold(node):
    """The value of a string expression made of str or bytes literals (concatenation, f-string without
    fields, reversal [::-1], "sep".join([...])), or None. Bytes are read as UTF-8, as exec() reads them."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
        return node.value.decode("utf-8", errors="replace")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _fold(node.left), _fold(node.right)
        return left + right if left is not None and right is not None else None
    if isinstance(node, ast.JoinedStr):
        parts = [_fold(value) for value in node.values]
        return "".join(parts) if all(part is not None for part in parts) else None
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice) and node.slice.lower is None \
            and node.slice.upper is None and node.slice.step is not None:
        step = node.slice.step
        minus_one = (isinstance(step, ast.Constant) and step.value == -1) or (
            isinstance(step, ast.UnaryOp) and isinstance(step.op, ast.USub) and isinstance(step.operand, ast.Constant)
            and step.operand.value == 1)
        inner = _fold(node.value) if minus_one else None
        return inner[::-1] if inner is not None else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join" \
            and len(node.args) == 1 and not node.keywords and isinstance(node.args[0], (ast.List, ast.Tuple)):
        separator, parts = _fold(node.func.value), [_fold(item) for item in node.args[0].elts]
        return separator.join(parts) if separator is not None and all(part is not None for part in parts) else None
    return None


def _python_strings(source):
    """Every string a .py file spells, folded: what the bytes hide behind escapes, concatenation or reversal."""
    try:
        module = ast.parse(source.decode("utf-8-sig"))
    except (SyntaxError, UnicodeDecodeError, ValueError, RecursionError, MemoryError):
        return b""
    found = []
    for node in ast.walk(module):
        if isinstance(node, (ast.Constant, ast.BinOp, ast.JoinedStr, ast.Subscript, ast.Call)):
            try:
                value = _fold(node)
            except RecursionError:
                value = None
            if value:
                found.append(value)
    return "\n".join(found).encode("utf-8", errors="replace")


def _scan_file(tree, name):
    """(findings, kind of file) of one regular entry that is not a safetensors file."""
    with tree.open(name) as handle:
        head = handle.read(8192)
        if b"\x00" not in head:
            if tree.sizes.get(name, 0) > TEXT_READ_LIMIT:
                return _scan(itertools.chain([head], iter(lambda: handle.read(1 << 22), b""))), "text"
            data = head + handle.read()
            found = _scan([data])
            if _CONTINUATION.search(data):
                found |= _scan([_CONTINUATION.sub(b"", data)])     # a value split by a line continuation
            if name.endswith(".py"):
                found |= _scan([_python_strings(data)])
            return found, "text"
        data = head + handle.read(TEXT_READ_LIMIT - len(head))
    wide = _wide_text(data) if len(data) < TEXT_READ_LIMIT else None
    if wide is not None:
        return _scan([wide.encode("utf-8", errors="replace")]), "text"
    return _scan([data], CREDENTIALS), "binary"


def _safetensors_header(tree, name):
    """The JSON header of a safetensors file (tensor names and free-text metadata), or b""."""
    with tree.open(name) as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            return b""
        length = struct.unpack("<Q", prefix)[0]
        return handle.read(length) if 0 < length <= 100 * 2 ** 20 else b""


def _npz_text(tree, name):
    """Member names and the text of every string array (the A·B probe's `info` and `codes`) of an .npz,
    as UTF-8, or None when it does not load as one (numpy stores strings as UTF-32, which the binary
    scan cannot read). Arrays that need pickle are skipped; numeric arrays carry no text."""
    if tree.sizes.get(name, 0) > TEXT_READ_LIMIT:
        return None
    try:
        import numpy as np
        with np.load(io.BytesIO(read(tree, name)), allow_pickle=False) as data:
            parts = []
            for member in data.files:
                parts.append(member)
                try:
                    array = data[member]
                except ValueError:              # an object array: load_probe refuses it anyway
                    continue
                if array.dtype.kind == "U":
                    parts.extend(str(value) for value in array.reshape(-1).tolist())
                elif array.dtype.kind == "S":
                    parts.extend(value.decode("utf-8", errors="replace") for value in array.reshape(-1).tolist())
    except Exception:
        return None
    return "\n".join(parts).encode("utf-8", errors="replace")


def check_secrets(tree, report):
    counts = {"text": 0, "binary": 0, "header": 0, "npz": 0}
    for name in tree.names:
        if not _is_file(tree, name) or (name.startswith("wheelhouse/") and name.endswith(".whl")):
            continue                            # wheels are fixed by their sha256 instead
        if name.endswith(".safetensors"):
            found, kind_of_file = _scan([_safetensors_header(tree, name)]), "header"
        else:
            found, kind_of_file = _scan_file(tree, name)
            text = _npz_text(tree, name) if name.endswith(".npz") else None
            if text is not None:
                found, kind_of_file = found | _scan([text]), "npz"
        counts[kind_of_file] += 1
        for kind, text in sorted(found):
            shown = text[:6] + "…" if kind in MASKED else text[:80]
            report.add("secrets", name, f"{SECRET_WORDS[kind]}: {shown}")
    report.notes["secrets"] = (f"글 파일 {counts['text']}개, safetensors 머리말 {counts['header']}개"
                               + (f", 이진 파일 {counts['binary']}개(인증정보만)" if counts["binary"] else "")
                               + (f", npz {counts['npz']}개(배열 이름과 글 배열 전부)" if counts["npz"] else ""))


class _ImportVisitor(ast.NodeVisitor):
    """Every import of a module: (line, level, module, names, inside a function).

    Besides import statements: a call of importlib.import_module, __import__, runpy.run_module or
    pkgutil.resolve_name whose module name is a literal (also given by keyword, or folded from
    pieces), and the code that exec / eval / compile get as a literal. The function counts however it
    is named: as an attribute (importlib.import_module, builtins.exec), through getattr(x, "exec"), a
    from-import (with `as`, or `from importlib import *`), or an alias made by a plain, annotated,
    tuple or := assignment. A module-level alias holds in every function body, also one assigned below
    it; an alias made inside a function holds in that function only.
    Not followed: names computed at run time (variables and constants, %-formatting, .format(),
    f-string fields, loops), functions kept in containers or wrapped in other functions, and
    importlib.util.find_spec / exec_module.
    """

    def __init__(self):
        self.found = []
        self.depth = 0
        self.line = None               # line of the exec() call whose code is being read
        self.aliases = {}              # name -> the import or code function it is bound to, at this point
        self.module_aliases = {}       # the module-level aliases as they stand once the module has run

    def _add(self, node, level, module, names):
        self.found.append((self.line or node.lineno, level, module, names, self.depth > 0))

    def visit_Module(self, node):
        if self.line is None:          # the file itself, not code read from an exec() literal
            self.module_aliases = self._module_level_aliases(node)
        self.generic_visit(node)

    def _module_level_aliases(self, module):
        saved, self.aliases = self.aliases, {}

        def walk(node):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                return
            for child in ast.iter_child_nodes(node):
                walk(child)
            self._bind(node)

        walk(module)
        found, self.aliases = self.aliases, saved
        return found

    def _function(self, node):
        saved = self.aliases
        self.aliases = {**self.module_aliases, **saved}
        arguments = node.args
        for argument in arguments.posonlyargs + arguments.args + arguments.kwonlyargs + [arguments.vararg, arguments.kwarg]:
            if argument is not None:
                self.aliases.pop(argument.arg, None)       # a parameter hides an alias of the same name
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1
        self.aliases = saved

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _function

    def _bind(self, node):
        """Update the aliases for a node that binds names (from-import, assignment, :=)."""
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module in CALL_HOMES:
                for alias in node.names:
                    if alias.name == "*":
                        self.aliases.update({name: name for name in CALL_HOMES[node.module]})
                    elif alias.name in IMPORT_CALLS or alias.name in CODE_CALLS:
                        self.aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                self._bind_target(target, node.value)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            self._bind_target(node.target, node.value)

    def _bind_target(self, target, value):
        if isinstance(target, ast.Name):
            bound = self._function_of(value) if value is not None else None
            if bound:
                self.aliases[target.id] = bound
            else:
                self.aliases.pop(target.id, None)
        elif isinstance(target, (ast.Tuple, ast.List)):
            pairs = isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts) \
                and not any(isinstance(item, ast.Starred) for item in target.elts + value.elts)
            for index, item in enumerate(target.elts):
                self._bind_target(item, value.elts[index] if pairs else None)
        elif isinstance(target, ast.Starred):
            self._bind_target(target.value, None)

    def visit_Import(self, node):
        for alias in node.names:
            self._add(node, 0, alias.name, ())

    def visit_ImportFrom(self, node):
        self._add(node, node.level, node.module or "", tuple(alias.name for alias in node.names))
        self._bind(node)

    def visit_Assign(self, node):
        self._bind(node)
        self.generic_visit(node)

    visit_AnnAssign = visit_NamedExpr = visit_Assign

    def _function_of(self, node):
        """Which import or code function an expression names, or None."""
        if isinstance(node, ast.NamedExpr):
            return self._function_of(node.value)
        if isinstance(node, ast.Attribute) and (node.attr in IMPORT_CALLS or node.attr in CODE_CALLS):
            return node.attr
        if isinstance(node, ast.Name):
            if node.id in self.aliases:
                return self.aliases[node.id]
            return node.id if node.id == "__import__" or node.id in CODE_CALLS else None
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "getattr" and len(node.args) >= 2:
            name = _fold(node.args[1])
            return name if name in IMPORT_CALLS or name in CODE_CALLS else None
        return None

    def visit_Call(self, node):
        function = self._function_of(node.func)
        if function in IMPORT_CALLS:
            argument = node.args[0] if node.args else next(
                (keyword.value for keyword in node.keywords if keyword.arg == IMPORT_CALLS[function]), None)
            name = _fold(argument) if argument is not None else None
            if name and not name.startswith("."):
                if function == "resolve_name":   # "pkg.mod:attr" names a module; "a.b.c" only its first part surely
                    name = name.split(":", 1)[0] if ":" in name else name.split(".", 1)[0]
                if _DOTTED_NAME.fullmatch(name):   # anything else fails to import on every machine alike
                    self._add(node, 0, name, ())
        elif function in CODE_CALLS:
            argument = node.args[0] if node.args else next(
                (keyword.value for keyword in node.keywords if keyword.arg == "source"), None)
            code = _fold(argument) if argument is not None else None
            if code:
                try:
                    inner = ast.parse(code)
                except (SyntaxError, ValueError, RecursionError):
                    inner = None
                if inner is not None:
                    outer, self.line = self.line, self.line or node.lineno
                    self.visit(inner)
                    self.line = outer
        self.generic_visit(node)


def _module_names(module):
    """(names bound at module level, True when the module can provide other names as well)."""
    names, open_ended = set(), False
    stack = list(module.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            open_ended = open_ended or node.name == "__getattr__"
            continue
        if isinstance(node, ast.Import):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            open_ended = open_ended or any(alias.name == "*" for alias in node.names)
            names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Attribute) \
                and node.value.attr == "modules":
            open_ended = True                    # sys.modules[__name__] = a lazy module (transformers)
        stack.extend(ast.iter_child_nodes(node))
    for node in ast.walk(module):
        if isinstance(node, ast.Global):
            names.update(node.names)
    return names, open_ended


_PROBED = {}                 # (kind, module, name) -> True / False / None, kept for the life of the process
_PROBE_CODE = r'''
import importlib, json, sys
answers = []
for kind, module, name in json.loads(sys.stdin.read()):
    target = module if kind == "module" else module + "." + name
    try:
        loaded = importlib.import_module(module)
        if kind == "module" or name in dir(loaded) or hasattr(loaded, name):
            answers.append(True)
            continue
        importlib.import_module(target)
        answers.append(True)
    except ModuleNotFoundError as exc:
        answers.append(False if exc.name == target else None)
    except BaseException:
        answers.append(None)
print("KWPROBE " + json.dumps(answers))
'''


def _probe(queries):
    """Answer ("module", dotted, "") / ("name", dotted, name) queries by importing in a fresh interpreter
    of this environment: True, False, or None when the import fails for another reason."""
    todo = sorted({query for query in queries if query not in _PROBED})
    if todo:
        env = {key: value for key, value in os.environ.items() if key in ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL")}
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        try:
            done = subprocess.run([sys.executable, "-I", "-B", "-c", _PROBE_CODE], input=json.dumps(todo),
                                  capture_output=True, text=True, timeout=600, env=env)
            rows = [row for row in done.stdout.splitlines() if row.startswith("KWPROBE ")]
            answers = json.loads(rows[-1][len("KWPROBE "):]) if rows else []
        except (OSError, subprocess.SubprocessError, ValueError):
            answers = []
        for position, query in enumerate(todo):
            answer = answers[position] if position < len(answers) else None
            _PROBED[query] = answer if answer in (True, False) else None
    return {query: _PROBED.get(query) for query in queries}


def _installed_spec(dotted):
    """ModuleSpec of an installed module, found without importing it or its parents; None when absent."""
    parts = dotted.split(".")
    try:
        spec = importlib.machinery.PathFinder.find_spec(parts[0])
        for depth in range(1, len(parts)):
            if spec is None or not spec.submodule_search_locations:
                return None
            spec = importlib.machinery.PathFinder.find_spec(".".join(parts[:depth + 1]), list(spec.submodule_search_locations))
    except (ImportError, ValueError, OSError):
        return None
    return spec


def _installed_source(dotted):
    spec = _installed_spec(dotted)
    origin = getattr(spec, "origin", None) if spec is not None else None
    if not origin or not str(origin).endswith(".py"):
        return None                              # an extension module or a namespace package: not readable here
    try:
        return Path(origin).read_bytes()
    except OSError:
        return None


def _same_version_here(distribution, version):
    """True when this environment has the distribution installed in the given (public) version."""
    try:
        return Version(importlib.metadata.version(distribution)).public == Version(version).public
    except (importlib.metadata.PackageNotFoundError, InvalidVersion, ValueError, TypeError):
        return False


class _Package:
    """One third-party package as the scoring run will see it: a wheel of the submission, or an image package."""

    def __init__(self, label, has_module, source, probe_ok):
        self.label, self.has_module, self.source, self.probe_ok = label, has_module, source, probe_ok

    def names_missing(self, module, names):
        """[(name, decided)] of imported names the module does not provide; decided=False means "probe it"."""
        missing = []
        wanted = [name for name in names if name != "*" and not self.has_module(f"{module}.{name}")]
        if not wanted:
            return missing
        source = self.source(module)
        try:
            bound, open_ended = _module_names(ast.parse(source.decode("utf-8-sig"))) if source is not None else (set(), True)
        except (SyntaxError, UnicodeDecodeError, ValueError, RecursionError):
            bound, open_ended = set(), True
        for name in wanted:
            if name not in bound:
                missing.append((name, not open_ended))
        return missing


def check_imports(tree, report, wheels, base):
    files = {name for name in tree.names if _is_file(tree, name)}
    sources = sorted(name for name in files if name.endswith(".py"))
    parsed = {}
    for name in sources:
        try:
            parsed[name] = ast.parse(read(tree, name).decode("utf-8"), filename=name)
        except (SyntaxError, UnicodeDecodeError, ValueError) as exc:
            report.add("imports", name, f"파이썬 3.12 로 읽을 수 없습니다 ({type(exc).__name__}, {getattr(exc, 'lineno', '?')}행)")

    def local_file(dotted):
        path = dotted.replace(".", "/")
        return next((candidate for candidate in (path + ".py", path + "/__init__.py") if candidate in files), None)

    local_roots = {name[:-3] for name in files if name.endswith(".py") and "/" not in name}
    local_roots |= {name.split("/")[0] for name in files if name.count("/") == 1 and name.endswith("/__init__.py")}
    wheel_of = {module: wheel for wheel in wheels if not wheel.error for module in wheel.modules()}
    base_modules = {module for name in base for module in import_names(name)}
    stdlib = set(sys.stdlib_module_names)
    for root in sorted(local_roots & (stdlib | set(wheel_of) | base_modules)):
        report.add("imports", root, "제출물의 모듈 이름이 표준 라이브러리나 설치된 패키지의 이름을 가립니다")
    distribution_of = {module: name for name in base for module in import_names(name)}

    def third_party(root):
        """A _Package for a wheel of the submission or an image package installed here in the same version."""
        if root in wheel_of:
            wheel = wheel_of[root]
            return _Package(f"wheelhouse 의 {wheel.name} {wheel.version}", wheel.has_module, wheel.source,
                            _same_version_here(wheel.name, wheel.version))
        distribution = distribution_of.get(root)
        if distribution is None or root == "nvidia" or not _same_version_here(distribution, base[distribution]):
            return None
        return _Package(f"기본 이미지의 {distribution} {base[distribution]}", lambda dotted: _installed_spec(dotted) is not None,
                        _installed_source, True)

    packages, pending, unchecked = {}, [], set()
    n_imports = 0
    for name in sources:
        if name not in parsed:
            continue
        visitor = _ImportVisitor()
        visitor.visit(parsed[name])
        package = name.split("/")[:-1]
        for line, level, module, names, nested in visitor.found:
            n_imports += 1
            where = f"{name}:{line}"
            if level:
                if level - 1 > len(package) or not package:
                    report.add("imports", where, "상대 import 가 제출물 밖을 가리킵니다")
                    continue
                module = ".".join(package[:len(package) - (level - 1)] + ([module] if module else []))
            root = module.split(".")[0]
            if root in local_roots:
                target = local_file(module)
                parents = [".".join(module.split(".")[:n]) for n in range(1, module.count(".") + 1)]
                if target is None or any(local_file(parent) is None for parent in parents):
                    if nested and (name, module) in DEV_ONLY_IMPORTS:
                        continue
                    report.add("imports", where, f"제출물 안에 {module} 모듈이 없습니다")
                    continue
                bound, open_ended = _module_names(parsed[target]) if target in parsed else (set(), True)
                for item in names:
                    if item == "*" or open_ended or item in bound or local_file(f"{module}.{item}"):
                        continue
                    if nested and (name, f"{module}.{item}") in DEV_ONLY_IMPORTS:
                        continue
                    report.add("imports", where, f"제출물의 {module} 에 {item} 이(가) 없습니다")
            elif root in stdlib:
                continue
            elif root in wheel_of or root in base_modules:
                if root not in packages:
                    packages[root] = third_party(root)
                provider = packages[root]
                if provider is None:
                    unchecked.add(root)          # not installed here in the image's version: only the name is known
                    continue
                if module != root and not provider.has_module(module):
                    if root in wheel_of:             # the wheel's file list is what will be installed
                        report.add("imports", where, f"{provider.label} 에 {module} 모듈이 없습니다")
                    elif provider.probe_ok:
                        pending.append((where, ("module", module, ""), f"{provider.label} 에 {module} 모듈이 없습니다"))
                    continue
                for item, decided in provider.names_missing(module, names):
                    if provider.probe_ok:
                        pending.append((where, ("name", module, item), f"{provider.label} 의 {module} 에 {item} 이(가) 없습니다"))
                    elif decided:
                        report.add("imports", where, f"{provider.label} 의 {module} 에 {item} 이(가) 없습니다")
            else:
                report.add("imports", where, f"{root}: 표준 라이브러리·기본 이미지·wheelhouse·제출물 어디에도 없는 모듈입니다")
    # What the sources alone cannot settle (lazy modules, modules made at import time) is asked of a
    # fresh interpreter of this environment, which has the same versions; an unclear answer passes.
    answers = _probe([query for _, query, _ in pending])
    for where, query, message in pending:
        if answers.get(query) is False:
            report.add("imports", where, message)
    report.notes["imports"] = (f".py {len(sources)}개, import {n_imports}건"
                               + (f", 이름까지는 못 본 패키지 {', '.join(sorted(unchecked))}" if unchecked else ""))


def read_lock(tree, report):
    """[(canonical name, version, sha256, line)] of requirements.lock, or None when there is no such file."""
    if "requirements.lock" not in tree.kinds:
        return None
    if not _is_file(tree, "requirements.lock"):
        report.add("lock", "requirements.lock", "일반 파일이 아닙니다")
        return []
    raw = read(tree, "requirements.lock")
    rows = []
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        report.add("lock", "requirements.lock", "UTF-8 이 아닙니다")
        return rows
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()                              # the newline that ends the last line
    if not lines:
        report.add("lock", "requirements.lock", "비어 있습니다. 추가 패키지가 없으면 파일과 wheelhouse/ 를 모두 빼세요")
    seen = set()
    for number, line in enumerate(lines, 1):
        where = f"requirements.lock:{number}"
        match = LOCK_LINE.fullmatch(line)
        if match is None:
            if line.lstrip().startswith("-"):
                reason = "'-' 로 시작하는 줄은 쓸 수 없습니다(설치 옵션, 다음 줄로 넘긴 --hash)"
            elif "://" in line:
                reason = "주소(://)는 쓸 수 없습니다"
            else:
                reason = "'이름==버전 --hash=sha256:값' 꼴이 아닙니다(빈 줄·주석·줄 끝 공백·대문자 해시 포함)"
            report.add("lock", where, reason)
            continue
        name = canonicalize_name(match.group(1))
        if name in seen:
            report.add("lock", where, f"{name} 이(가) 두 번 나옵니다")
        seen.add(name)
        rows.append((name, match.group(2), match.group(3), line))
    report.notes["lock"] = f"{len(rows)}줄"
    return rows


def check_wheels(tree, report, rows, wheels, base):
    in_house = [name for name in tree.names if name.startswith("wheelhouse/")]
    if rows is None:
        if in_house:
            report.add("wheels", "wheelhouse/", "requirements.lock 이 없어 이 wheel 들은 설치되지 않습니다")
        report.notes["wheels"] = "requirements.lock 없음"
        return
    if not in_house:
        report.add("wheels", "wheelhouse/", "requirements.lock 이 있는데 wheelhouse/ 가 없습니다(E01)")
    known = {wheel.entry for wheel in wheels}
    for name in in_house:
        if name not in known:
            report.add("wheels", name, "wheelhouse/ 바로 아래의 .whl 파일만 넣을 수 있습니다")
    accepted = target_tags()
    locked_hashes = {digest for _, _, digest, _ in rows}
    for wheel in wheels:
        if wheel.error:
            report.add("wheels", wheel.entry, f"wheel 을 읽을 수 없습니다 ({wheel.error})")
            continue
        if not wheel.tags & accepted:
            tags = ", ".join(sorted(str(tag) for tag in wheel.tags))
            report.add("wheels", wheel.entry, f"채점 이미지(CPython 3.12, manylinux x86_64)에 설치할 수 없는 wheel 입니다: {tags}")
        if wheel.sha256 not in locked_hashes:
            report.add("wheels", wheel.entry, f"requirements.lock 에 이 파일의 해시가 없습니다 (sha256 {wheel.sha256[:12]}…)")
        try:
            if wheel.requires_python and not SpecifierSet(wheel.requires_python).contains(TARGET_PYTHON, prereleases=True):
                report.add("wheels", wheel.entry, f"파이썬 {TARGET_PYTHON} 에 설치할 수 없습니다 (Requires-Python {wheel.requires_python})")
        except InvalidSpecifier:
            report.add("wheels", wheel.entry, f"Requires-Python 을 읽을 수 없습니다: {wheel.requires_python!r}")
    by_hash = {wheel.sha256: wheel for wheel in wheels if not wheel.error}
    locked = {}
    for name, version, digest, line in rows:
        wheel = by_hash.get(digest)
        if wheel is None:
            same = [item for item in wheels if item.name == name]
            report.add("wheels", f"{name}=={version}",
                       f"wheelhouse 의 wheel 과 해시가 다릅니다 (lock {digest[:12]}…, 파일 {same[0].sha256[:12]}…)" if same
                       else "wheelhouse 에 이 패키지의 wheel 이 없습니다")
            continue
        try:
            same_version = Version(version) == Version(wheel.version)
        except InvalidVersion:
            same_version = False
        if wheel.name != name or not same_version:
            report.add("wheels", f"{name}=={version}", f"해시가 맞는 wheel 은 {wheel.name} {wheel.version} 입니다")
            continue
        locked[name] = wheel
    # pip runs with --require-hashes: a requirement that neither the image nor the lock satisfies stops the install (E02).
    for name, wheel in sorted(locked.items()):
        for text in wheel.requires:
            try:
                needed = Requirement(text)
            except InvalidRequirement:
                report.add("wheels", wheel.entry, f"의존성 표기를 읽을 수 없습니다: {text}")
                continue
            if needed.marker is not None and not needed.marker.evaluate(MARKER_ENV):
                continue
            other = canonicalize_name(needed.name)
            have = locked[other].version if other in locked else base.get(other)
            if have is None:
                report.add("wheels", wheel.entry, f"{text} 가 필요한데 기본 이미지에도 requirements.lock 에도 없습니다")
            elif not needed.specifier.contains(have, prereleases=True):
                source = "requirements.lock" if other in locked else "기본 이미지"
                report.add("wheels", wheel.entry, f"{text} 가 필요한데 {source}의 버전은 {have} 입니다")
    report.notes["wheels"] = f"wheel {len(wheels)}개, 잠근 패키지 {len(locked)}개"


def kit_zipcheck():
    """The organiser's zipcheck module, loaded from our copy of the kit without leaving a cache next to it."""
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec = importlib.util.spec_from_file_location("kwater_kit_zipcheck", KIT / "kit" / "zipcheck.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = keep
    return module


def check_assets(tree, report, rows):
    if not _is_file(tree, "assets.json"):
        report.notes["assets"] = "파일 없음"
        return                                   # already reported by the layout check
    zipcheck = kit_zipcheck()
    raw = read(tree, "assets.json")
    with tempfile.TemporaryDirectory(prefix="kw_pack_") as scratch:
        scratch = Path(scratch)
        (scratch / "assets.json").write_bytes(raw)
        if _is_file(tree, "requirements.lock"):
            (scratch / "requirements.lock").write_bytes(read(tree, "requirements.lock"))
        if any(name.startswith("wheelhouse/") for name in tree.names):
            (scratch / "wheelhouse").mkdir()
        try:
            seed, _has_lock = zipcheck.manifest(scratch)
        except zipcheck.SubmissionInvalid as exc:
            report.add("assets", "assets.json", f"키트 규칙 위반(E01): {exc}")
            return
    report.facts["seed"] = int(seed)
    data = json.loads(raw)
    kinds = [item["kind"] for item in data["assets"]]
    declared = " ".join(f"{item['name']} {item['revision']}" for item in data["assets"] if item["kind"] == "library")
    for name, version, _digest, _line in rows or []:
        spelled = "[-_.]".join(re.escape(part) for part in name.split("-"))
        written = rf"(?i)(?<![A-Za-z0-9_.-]){spelled}\s*(?:==|\s)\s*{re.escape(version)}(?!\.?[0-9])"
        if not re.search(written, declared):
            report.add("assets", "assets.json", f"wheelhouse 로 설치하는 {name}=={version} 이 library 항목에 적혀 있지 않습니다")
    if any(name.endswith(".safetensors") for name in tree.names) and "model" not in kinds:
        report.add("assets", "assets.json", "모델 가중치가 들어 있는데 kind 가 model 인 항목이 없습니다")
    check_declaration(tree, report, data["assets"])
    counts = ", ".join(f"{kind} {kinds.count(kind)}" for kind in ("model", "data", "library"))
    report.notes["assets"] = f"seed {seed}, 항목 {len(kinds)}개 ({counts})"


def _file_sha256(tree, name):
    digest = hashlib.sha256()
    with tree.open(name) as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def check_declaration(tree, report, assets):
    """What assets.json (and README.md) say about the model must match what is shipped.

    The templates describe v0: the base model with the organiser's public adapter on top, unmodified.
    A merged model, an own adapter or a model trained here (kw_train_meta.json) needs its own
    declaration (--assets-json); rules 3-4 ask for a truthful one and a reproduction check compares it.
    """
    cfg = _shipped_config(tree)
    if cfg is None or str(cfg.fake_model or "").strip():
        return                                   # no real model (a fake ZIP is for the kit only)
    model, adapter = _config_dir(cfg.model_dir), _config_dir(cfg.adapter_dir)
    models = [item for item in assets if item["kind"] == "model"]
    text = {id(item): " ".join(str(item[field]) for field in ("name", "source", "revision", "use")) for item in models}
    on_top = [item["name"] for item in models if ON_TOP.search(text[id(item)])]
    unmodified = [item["name"] for item in models
                  if "운영사" in text[id(item)] and "어댑터" in text[id(item)] and ("수정 없이" in text[id(item)] or "그대로" in text[id(item)])]
    shipped = bool(adapter) and _is_file(tree, f"{adapter}/adapter_config.json")
    weights = f"{adapter}/adapter_model.safetensors"
    digest = _file_sha256(tree, weights) if shipped and _is_file(tree, weights) else ""
    trained = [folder for folder in (adapter, model) if folder and _is_file(tree, f"{folder}/{TRAIN_META}")]
    merged = bool(model) and _is_file(tree, f"{model}/{MERGE_INFO}")
    if not shipped and (on_top or unmodified):
        claims = "LoRA 어댑터를 얹어 쓴다고" if on_top else "운영사 공개 어댑터를 수정 없이 쓴다고"
        report.add("assets", "assets.json", f"모델 항목({', '.join((on_top or unmodified)[:2])})이 {claims} 적었는데 이 제출물에는 어댑터가 없습니다"
                   f" (adapter_dir {cfg.adapter_dir!r}{', 병합 모델' if merged else ''}). 실제로 쓴 모델을 적은 assets.json 을 --assets-json 으로 주세요")
    elif shipped and unmodified and (digest != ORGANISER_ADAPTER_SHA256 or trained):
        report.add("assets", "assets.json", f"어댑터({adapter}/)가 운영사 공개 어댑터가 아닌데(adapter_model.safetensors sha256 "
                   f"{(digest or '없음')[:12]}…{', ' + TRAIN_META + ' 있음' if trained else ''}) 모델 항목({unmodified[0]})이 "
                   "운영사 어댑터를 수정 없이 쓴다고 적었습니다. 실제로 쓴 어댑터를 적은 assets.json 을 --assets-json 으로 주세요")
    if trained and not any(item["kind"] == "data" and "학습" in str(item["use"]) for item in assets):
        report.add("assets", "assets.json", f"직접 학습한 모델({trained[0]}/{TRAIN_META})인데 data 항목의 use 에 학습에 썼다는 말이 없습니다")
    organisers_v0 = shipped and digest == ORGANISER_ADAPTER_SHA256 and not trained and not merged
    if not organisers_v0 and _is_file(tree, "README.md") and TEMPLATE_README.is_file() \
            and read(tree, "README.md") == TEMPLATE_README.read_bytes():
        report.warnings.append("README.md 가 템플릿 그대로입니다. 템플릿은 기반 모델에 운영사 공개 어댑터를 얹은 v0 를 설명하므로, "
                               "이 제출물에 맞는 설명을 --readme 로 주세요")


def _shipped_config(tree):
    """The RuntimeConfig of the shipped kw_config.json, or None when it is missing or invalid."""
    if not _is_file(tree, "kw_config.json"):
        return None
    try:
        return assemble_submission.check_config(json.loads(read(tree, "kw_config.json").decode("utf-8")))
    except (ValueError, assemble_submission.AssembleError):
        return None


def _config_dir(value):
    """A path from kw_config.json as a submission-relative POSIX path, "" for none, None when it points outside."""
    text = str(value or "")
    if not text.strip():
        return ""
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        return None
    return "/".join(path.parts)


def check_config(tree, report, allow_fake):
    if not _is_file(tree, "kw_config.json"):
        report.add("config", "kw_config.json", "파일이 없습니다")
        return
    try:
        values = json.loads(read(tree, "kw_config.json").decode("utf-8"))
        cfg = assemble_submission.check_config(values)
    except (ValueError, assemble_submission.AssembleError) as exc:
        report.add("config", "kw_config.json", str(exc)[:200])
        return
    report.facts["config"] = values
    # The runtime joins these to the submission folder as they are: an absolute path or ".." makes it
    # look elsewhere (and read outside the folders it may read).
    paths = {}
    for name in ("model_dir", "adapter_dir", "prompt_file", "laws_file", "fusion_probe", "caselib_file"):
        paths[name] = _config_dir(getattr(cfg, name, ""))      # a kw/rt without fusion_probe / caselib_file has none
        if paths[name] is None:
            report.add("config", "kw_config.json", f"{name} 는 제출물 안의 상대 경로여야 합니다 (지금 {getattr(cfg, name)!r}). "
                                                   "실행 코드는 이 값을 그대로 써서 제출물 밖을 찾습니다")
    fake = str(cfg.fake_model or "").strip()
    if fake:
        if not allow_fake:
            report.add("config", "kw_config.json", f"fake_model 이 {fake!r} 입니다. 점검용 ZIP 이 아니면 비워야 합니다(--allow-fake)")
        report.notes["config"] = f"가짜 모델 {fake}"
        return
    if cfg.time_budget_sec:
        report.warnings.append(f"kw_config.json: time_budget_sec 가 {cfg.time_budget_sec} 입니다(시험용 항목). 자동 예산을 쓰려면 0")
    if cfg.allow_cpu:
        report.warnings.append("kw_config.json: allow_cpu 가 켜져 있습니다(초소형 시험 모델용 항목)")
    check_guards(cfg, report)
    if paths["model_dir"] == "":
        report.add("config", "kw_config.json", "model_dir 가 비어 있습니다")
    if paths["prompt_file"] == "":
        report.add("config", "kw_config.json", "prompt_file 이 비어 있습니다")
    if not paths["model_dir"] or not paths["prompt_file"] or paths["adapter_dir"] is None or paths["laws_file"] is None \
            or paths["fusion_probe"] is None or paths["caselib_file"] is None:
        report.notes["config"] = "실제 모델: 경로를 고친 뒤에 봅니다"
        return

    def need(path, what):
        if not _is_file(tree, path):
            report.add("config", path, f"{what} 파일이 ZIP 에 없습니다")
            return False
        if tree.sizes[path] == 0:
            report.add("config", path, f"{what} 파일이 비어 있습니다")
            return False
        return True

    model = paths["model_dir"]
    need(f"{model}/config.json", "모델 설정")
    need(f"{model}/preprocessor_config.json", "이미지 전처리 설정")
    need(f"{model}/tokenizer_config.json", "토크나이저 설정")
    if not (_is_file(tree, f"{model}/tokenizer.json") or _is_file(tree, f"{model}/vocab.json")):
        report.add("config", f"{model}/tokenizer.json", "토크나이저 파일이 ZIP 에 없습니다")
    weights = [name for name in tree.names
               if name.startswith(model + "/") and name.endswith(".safetensors") and name.count("/") == model.count("/") + 1]
    if not weights:
        report.add("config", model + "/", "모델 가중치(.safetensors)가 ZIP 에 없습니다")
    index = f"{model}/model.safetensors.index.json"
    if _is_file(tree, index):
        try:
            shards = sorted(set(json.loads(read(tree, index))["weight_map"].values()))
        except (ValueError, KeyError, AttributeError, TypeError):
            shards = []
            report.add("config", index, "가중치 색인을 읽을 수 없습니다")
        for shard in shards:
            need(f"{model}/{shard}", "가중치 조각")
    adapter = paths["adapter_dir"]
    if adapter:
        need(f"{adapter}/adapter_config.json", "어댑터 설정")
        if not (_is_file(tree, f"{adapter}/adapter_model.safetensors") or _is_file(tree, f"{adapter}/adapter_model.bin")):
            report.add("config", adapter + "/", "어댑터 가중치가 ZIP 에 없습니다")
    need(paths["prompt_file"], "시스템 프롬프트")
    if paths["laws_file"]:
        need(paths["laws_file"], "법령 조문")
    if getattr(cfg, "header_thresholds", None):
        check_header_model(tree, report, cfg, adapter or model)
    fusion_note = ""
    if paths["fusion_probe"] and need(paths["fusion_probe"], "A·B 결합 프로브"):
        fusion_note = check_fusion(tree, report, cfg, paths["fusion_probe"], model)
    if paths["caselib_file"] and need(paths["caselib_file"], "사례집"):
        try:
            from kw.rt import textmode
            parsed = json.loads(read(tree, paths["caselib_file"]).decode("utf-8"))
            if not isinstance(parsed, dict):        # load_casebook reads a str as a path; the runtime would not
                raise ValueError("사례집 JSON 이 객체가 아닙니다")
            book = textmode.load_casebook_for(getattr(cfg, "text_mode", "") or "", parsed)
            fusion_note += f", 사례집 {paths['caselib_file']} {textmode.casebook_size(book)}건"
            # every casebook article must be in the statute file this ZIP ships (caselib2 cites them as written)
            import tempfile
            from kw.rt.laws import LawIndex
            if paths["laws_file"] and _is_file(tree, paths["laws_file"]):
                with tempfile.NamedTemporaryFile(suffix=".jsonl") as handle:
                    handle.write(read(tree, paths["laws_file"]))
                    handle.flush()
                    index = LawIndex.load(handle.name)
            else:
                index = LawIndex.load(None)
            unknown = [a for a in textmode.casebook_articles(book) if not index.exists(a)]
            if unknown:
                report.add("config", paths["caselib_file"], f"사례집의 조문이 법령 파일에 없습니다: {', '.join(unknown)[:160]}")
            if getattr(cfg, "text_mode", "") == getattr(textmode, "CASELIB2_OUTCOME", None):
                outcomes = textmode.casebook_outcomes(book)
                if not outcomes:            # the mode would write the caselib2 lines
                    report.add("config", paths["caselib_file"], "text_mode caselib2_outcome 인데 사례집에 결과 구절(outcome)이 하나도 없습니다")
                fusion_note += f", 결과 구절 {outcomes}건 · P(Y) 문턱 {cfg.outcome_min_prob:g}"
                # assets.json must name this casebook by its sha256 (a v2 declaration or none would be untruthful)
                digest = hashlib.sha256(read(tree, paths["caselib_file"])).hexdigest()
                try:
                    declared = json.loads(read(tree, "assets.json")) if _is_file(tree, "assets.json") else None
                except (ValueError, UnicodeError):
                    declared = None
                if not assemble_submission.declares_casebook(declared, paths["caselib_file"], digest):
                    report.add("assets", "assets.json", f"data 항목 하나가 이름에 {paths['caselib_file']} 를, revision 에 넣은 사례집의 "
                                                         f"sha256({digest[:12]}…)을 적어야 합니다 (text_mode caselib2_outcome)")
        except (ValueError, UnicodeError, OSError) as exc:
            report.add("config", paths["caselib_file"], f"사례집을 읽을 수 없습니다: {str(exc)[:160]}")
    weight_bytes = sum(tree.sizes[name] for name in weights)
    report.notes["config"] = (f"실제 모델: {model}/ 가중치 {len(weights)}개 {weight_bytes / 1e9:.2f}GB"
                              + (f", 어댑터 {adapter}/" if adapter else ", 어댑터 없음") + fusion_note)


QWEN3VL4B_FEATURES = 1024 + 2560          # vision hidden_size + out_hidden_size of Qwen3-VL-4B (lastmean+mergermean)


def _vision_width(tree, model):
    """hidden_size + out_hidden_size of the vision_config in the shipped model's config.json, or None."""
    try:
        vision = json.loads(read(tree, f"{model}/config.json").decode("utf-8"))["vision_config"]
        width = vision["hidden_size"] + vision["out_hidden_size"]
    except (KeyError, TypeError, ValueError, UnicodeError, OSError, RecursionError):
        return None                         # OSError: a folder without config.json (need() reports it)
    return width if type(width) is int else None


def check_fusion(tree, report, cfg, path, model):
    """A·B fusion (cfg.fusion_probe): the shipped probe is what kw.rt.fusion applies at run time.
    Returns a short note for the config line."""
    from kw.rt import fusion, header
    from kw.rt.codes import MAJOR_CODES
    try:
        probe = fusion.load_probe(io.BytesIO(read(tree, path)), known_codes=header.header_codes(cfg))
    except Exception as exc:                # ProbeError; anything else is reported, not raised
        report.add("config", path, f"A·B 결합 프로브를 실행 코드처럼 읽을 수 없습니다: {exc}"[:300])
        return ""
    if probe.codes != tuple(MAJOR_CODES):
        report.add("config", path, f"프로브 코드가 주요 8종의 공식 순서와 다릅니다: {list(probe.codes)}")
    width = _vision_width(tree, model)
    expected = width if width is not None else QWEN3VL4B_FEATURES
    if probe.dim != expected:
        where = f"{model}/config.json 의 vision hidden_size + out_hidden_size" if width is not None else "Qwen3-VL-4B 의 값"
        report.add("config", path, f"프로브의 특징 차원 {probe.dim} 이 {where} {expected} 와 다릅니다")
    pixels = fusion.probe_pixels(probe)
    if pixels is None:
        report.add("config", path, f"프로브 info 에 특징을 뽑은 min/max_pixels 가 없습니다 (encoders.{probe.info.get('encoder', fusion.ENCODER)}.preproc). "
                                   "kw_config.json 의 화소 범위와 같은지 확인할 수 없습니다")
    elif pixels != (cfg.min_pixels, cfg.max_pixels):
        report.add("config", path, f"프로브는 min/max_pixels {pixels} 의 특징으로 학습했는데 kw_config.json 은 "
                                   f"{(cfg.min_pixels, cfg.max_pixels)} 입니다")
    if not getattr(cfg, "header_thresholds", None):
        report.add("config", "kw_config.json", "fusion_probe 가 있는데 header_thresholds 가 비어 있습니다. 임계값 없이는 결합값을 "
                                               "기록만 하고 출력에 쓰지 않습니다 (v1h 어댑터와 header_thresholds 를 함께 주세요)")
    if fusion.weight_value(cfg.fusion_weight_a) is None:            # check_config refuses it already; kept for clarity
        report.add("config", "kw_config.json", f"fusion_weight_a 가 0 이상 1 이하가 아닙니다 ({cfg.fusion_weight_a!r})")
    outside = assemble_submission.fusion_codes_outside(probe, cfg)
    if outside:                             # the runtime would turn fusion off over them
        report.add("config", "kw_config.json", f"fusion_codes 의 {', '.join(outside)} 는 프로브의 코드가 아닙니다 "
                                               f"(프로브 코드: {', '.join(probe.codes)})")
    mode = getattr(cfg, "fusion_mode", fusion.DEFAULT_MODE)
    codes = getattr(cfg, "fusion_codes", None) or []
    rule = (f", {mode}" if mode != fusion.DEFAULT_MODE else "") + (f", 결합 코드 {len(codes)}종" if codes else "")
    return f", A·B 결합 {path} (w={cfg.fusion_weight_a:g}, 차원 {probe.dim}{rule})"


def check_header_model(tree, report, cfg, folder):
    """header_thresholds makes the runtime write the v1h Y/N header itself, which only means something
    for a model trained on that format: the kw_train_meta.json of the shipped adapter (or of the merged
    model, which carries a copy) must name a prompt_version ending in "_h" ("_h_all11" with
    include_rare_codes)."""
    suffix = "_h_all11" if cfg.include_rare_codes is True else "_h"
    path = f"{folder}/{TRAIN_META}"
    version = None
    if _is_file(tree, path):
        try:
            meta = json.loads(read(tree, path).decode("utf-8"))
            version = meta.get("prompt_version") if isinstance(meta, dict) else None
        except (ValueError, UnicodeError):
            version = None
    if isinstance(version, str) and version.endswith(suffix):
        return
    known = f"prompt_version 이 {version!r} 입니다" if _is_file(tree, path) else "이 파일이 없어 어떤 형식으로 학습했는지 알 수 없습니다"
    report.add("config", path, f"kw_config.json 에 header_thresholds 가 있는데 {known}. 머리줄 임계값은 v1h 형식"
                               f"(prompt_version 이 {suffix} 로 끝남)으로 학습한 모델에만 씁니다")


def check_guards(cfg, report):
    """Values a real model's ZIP must not ship with: they make E04 possible or every line a fallback line.

    The time check repeats the runtime's arithmetic (kw.rt.timebudget, runner._hard_stop_at) for the
    rules' two runs and compares the moment of the hard stop with the rules' limit, not with the
    limits written in the configuration.
    """
    for label, photos, limit in RULE_RUNS:
        budget = timebudget.TimeBudget(cfg, photos, started_at=0.0, clock=lambda: 0.0,
                                       install_sec=0.0 if cfg.use_measured_install is True else None)
        grace = min(max(0, min(cfg.hard_stop_grace_sec, 3600)), 0.5 * budget.total)
        stop = budget.total + grace
        if stop > limit - INSTALL_RESERVE_SEC:
            report.add("config", "kw_config.json",
                       f"{label} {photos}장 실행이 시작 후 {stop:.0f}초까지 갈 수 있습니다(예산 {budget.total:.0f}초 + 강제 종료 여유 {grace:.0f}초). "
                       f"규정 상한 {limit}초에서 설치·저장 몫 {INSTALL_RESERVE_SEC}초를 빼면 {limit - INSTALL_RESERVE_SEC}초입니다(E04 위험). "
                       "public_limit_sec · private_limit_sec · public_max_images · install_allowance_sec · safety_margin_sec · "
                       "time_budget_sec · hard_stop_grace_sec 를 확인하세요")
    if cfg.hard_stop_grace_sec <= 0:
        report.add("config", "kw_config.json", "hard_stop_grace_sec 가 0 이라 멈춘 생성을 끊지 못합니다(E04 위험)")
    if cfg.isolate_generation is not True:
        report.warnings.append("kw_config.json: isolate_generation 이 꺼져 있어 생성 중 비정상 종료가 실행 전체의 실패(E03·E05)가 됩니다")
    if cfg.image_pixel_limit < LARGEST_TRAINING_PIXELS:
        report.add("config", "kw_config.json", f"image_pixel_limit 가 {cfg.image_pixel_limit:,} 로 학습 사진 중 가장 큰 사진"
                                               f"({LARGEST_TRAINING_PIXELS:,}픽셀)보다 작습니다. 그보다 큰 사진은 모델에 가지 않고 기본 줄이 됩니다")
    if cfg.min_pixels < 0 or cfg.max_pixels < max(1, cfg.min_pixels):
        report.add("config", "kw_config.json", f"max_pixels {cfg.max_pixels} · min_pixels {cfg.min_pixels} 로는 사진을 모델에 넣을 수 없습니다"
                                               "(모든 사진이 기본 줄)")
    elif cfg.max_pixels < TRAINED_MIN_PIXELS:
        report.warnings.append(f"kw_config.json: max_pixels 가 {cfg.max_pixels} 로 운영사 어댑터의 학습 범위(128×32×32 이상)보다 작습니다")
    if cfg.max_new_tokens < MIN_ANSWER_TOKENS:
        report.add("config", "kw_config.json", f"max_new_tokens 가 {cfg.max_new_tokens} 이라 어떤 답도 위험 유형까지 쓰지 못합니다(모든 사진이 기본 줄)")
    elif cfg.max_new_tokens < SHORT_ANSWER_TOKENS:
        report.warnings.append(f"kw_config.json: max_new_tokens 가 {cfg.max_new_tokens} 로 매우 작습니다(C9 머리말만 47토큰)")


KNOBS_HASHED = re.compile(r"knobs\.json\s+sha256:[0-9a-f]{64}")


def check_knobs(tree, report):
    """knobs.json (big/knobs.py), the one file tools/swap_knobs.py rewrites in place. Run when it is shipped (or
    required): the slot form, the runtime's validation with the header codes of kw_config.json, every path it names
    shipped, the kw overlay through the config checks and the time guards, and no hash of it in assets.json."""
    from big import knobs, knobs_zip
    name = knobs.NAME
    if not _is_file(tree, name):
        report.add("knobs", name, f"knobs.json 자리가 없습니다. big-p10 제출물은 꺼짐({{}})이라도 {knobs.SLOT}바이트 자리를 싣습니다")
        return
    try:
        data = knobs_zip.slot_form(read(tree, name))
    except knobs.KnobError as exc:
        report.add("knobs", name, f"자리 형식이 아닙니다(knobs.encode 의 결과여야 함): {exc}"[:300])
        return
    if _is_file(tree, "assets.json") and KNOBS_HASHED.search(read(tree, "assets.json").decode("utf-8", errors="replace")):
        report.add("knobs", "assets.json", "assets.json 이 knobs.json 의 sha256 을 적었습니다. 자리를 바꿀 때마다 틀린 값이 되므로 적지 않습니다")
    try:
        values = json.loads(read(tree, "kw_config.json").decode("utf-8")) if _is_file(tree, "kw_config.json") else None
    except (ValueError, UnicodeError):
        values = None
    if not isinstance(values, dict):
        report.add("knobs", "kw_config.json", "kw_config.json 을 읽을 수 없어 knobs 의 머리줄 코드를 정할 수 없습니다")
        return
    try:
        norm = knobs_zip.validate_names(data, tree.names, knobs_zip.header_codes(values))
    except knobs.KnobError as exc:
        report.add("knobs", name, f"실행 코드가 이 knobs 를 통째로 끕니다: {exc}"[:300])
        return
    for message in knobs_zip.term_file_problems(norm, tree.names, lambda n: read(tree, n)):
        report.add("knobs", name, f"실행 코드가 이 항을 모든 사진에서 끕니다: {message}"[:300])
    if norm.get("kw"):
        # the whole config check (values, time guards, and the shipped files the values need: casebook for the
        # text mode, its articles, outcome sentences, header model, fusion) on kw_config.json with the kw overlay
        effective = json.dumps(knobs_zip.effective_values(values, norm), ensure_ascii=False).encode("utf-8")
        overlay, plain = Report(report.label), Report(report.label)
        check_config(_OverlayTree(tree, {"kw_config.json": effective}), overlay, allow_fake=True)
        check_config(tree, plain, allow_fake=True)          # what the folder fails without the overlay is not knobs'
        base = {(p.where, p.message) for p in plain.problems}
        for problem in overlay.problems:
            if (problem.where, problem.message) not in base:
                report.add("knobs", f"{name} kw + {problem.where}", problem.message)
        for warning in overlay.warnings:
            if warning not in report.warnings and warning not in plain.warnings:
                report.warnings.append(f"knobs.json 의 kw 를 얹으면 {warning}")
    paths = knobs_zip.paths_named(norm)
    report.notes["knobs"] = (f"{knobs.SLOT}바이트 자리, " + (f"켜짐 ({', '.join(sorted(norm))})" if norm else "꺼짐({})")
                             + (f", 가리키는 경로 {len(paths)}개가 ZIP 에 있음" if paths else ""))


def check_knobs_archive(path, report):
    """The ZIP half of the knobs.json checks: the slot entry as tools/swap_knobs.py needs it (stored, flags 0, SLOT
    bytes in both headers, its data directly before the next record, CRC of its bytes), and every local header equal
    to its central-directory entry with the entries tiling the file (testzip compares only the central directory's
    CRC, so a half-done swap would pass it)."""
    from big import knobs_zip
    try:
        with open(path, "rb") as handle:
            knobs_zip.locate_slot(handle)
    except (knobs_zip.ZipFormatError, OSError) as exc:
        report.add("knobs", "knobs.json", f"제자리 교체용 자리가 아닙니다: {exc}"[:300])
    for where, message in knobs_zip.raw_problems(path):
        report.add("archive", where, f"바이트 배치가 write_zip 의 형태와 다릅니다: {message}"[:300])
    report.notes["archive"] += ", 로컬 머리말·중앙 디렉터리 대조"


def run_checks(tree, allow_fake=False, size_limit=SIZE_LIMIT, require_knobs=False):
    """Every check that needs only the contents (folder or ZIP). Returns a Report."""
    report = Report(tree.label)
    base = base_image()
    check_layout(tree, report)
    check_names(tree, report)
    check_links(tree, report)
    check_secrets(tree, report)
    wheels = load_wheels(tree)
    check_imports(tree, report, wheels, base)
    rows = read_lock(tree, report)
    if "lock" in report.failed():
        report.notes["wheels"] = "requirements.lock 을 고친 뒤에 봅니다"
    else:
        check_wheels(tree, report, rows, wheels, base)
    check_assets(tree, report, rows)
    check_config(tree, report, allow_fake)
    if require_knobs or "knobs.json" in tree.kinds:
        check_knobs(tree, report)
    total = sum(tree.sizes.values())
    if total > size_limit:
        report.add("size", tree.label, f"내용물만 {total:,}바이트로 상한 {size_limit:,}바이트를 넘습니다")
    report.notes["size"] = f"내용물 {total:,}바이트"
    report.facts["entries"] = len(tree.names)
    return report


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def check_zip(path, allow_fake=False, size_limit=SIZE_LIMIT, require_knobs=False):
    """All checks on a finished ZIP: the content checks through the ZIP's own entries, then size and CRCs."""
    path = Path(path)
    tree = ZipTree(path)
    size = path.stat().st_size
    try:
        broken = tree.archive.testzip()          # reads every entry once
    except (zipfile.BadZipFile, EOFError, NotImplementedError, RuntimeError, OSError) as exc:
        broken = type(exc).__name__
    if broken or tree.encrypted:
        # The contents cannot be read reliably, so the content checks are not run.
        report = Report(tree.label)
        for name in sorted(set(tree.encrypted)):
            report.add("archive", name, "암호가 걸린 항목입니다")
        if broken:
            report.add("archive", str(broken), "읽을 수 없거나 CRC 가 맞지 않는 항목입니다")
    else:
        report = run_checks(tree, allow_fake, size_limit, require_knobs)
    if not NAME_PART.fullmatch(path.name):
        report.add("names", path.name, "ZIP 파일 이름에도 영문자·숫자·'_'·'.'·'-' 만 쓸 수 있습니다")
    if size > size_limit:
        report.add("size", path.name, f"ZIP 이 {size:,}바이트로 상한 {size_limit:,}바이트를 넘습니다")
    report.notes["size"] = f"ZIP {size:,}바이트 ({size / 1e9:.3f}GB), 상한의 {100 * size / size_limit:.1f}%"
    for name in sorted(set(tree.repeated)):
        report.add("archive", name, "같은 경로가 두 번 들어 있습니다")
    names = set(tree.names)
    for name in tree.names:
        if any("/".join(name.split("/")[:n]) in names for n in range(1, name.count("/") + 1)):
            report.add("archive", name, "파일 아래에 다시 파일이 있습니다(경로 충돌)")
    report.notes["archive"] = f"항목 {len(tree.archive.infolist())}개의 CRC 확인"
    if require_knobs or "knobs.json" in tree.infos or "knobs.json" in tree.repeated:
        check_knobs_archive(path, report)
    report.facts.update(bytes=size, sha256=file_sha256(path), entries=len(tree.names),
                        crc32={name: f"{tree.infos[name].CRC:08x}" for name in tree.names})
    tree.archive.close()
    return report


# ----------------------------------------------------------------------------------------------
# Writing.

def write_zip(folder, target):
    """The regular files of `folder` as a ZIP at `target`: sorted, stored, one fixed time and mode. Returns the count."""
    folder = Path(folder)
    tree = FolderTree(folder)
    other = [name for name in tree.names if tree.kinds[name] != "file"]
    if other:
        raise PackError(f"일반 파일이 아닌 항목은 ZIP 에 넣지 않습니다: {other[0]}")
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name in tree.names:
            info = zipfile.ZipInfo(name, date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3               # Unix, whatever machine packs it
            info.external_attr = ZIP_MODE << 16
            info.file_size = tree.sizes[name]    # known before writing, so the ZIP64 choice depends on the size alone
            with open(folder / name, "rb") as source, archive.open(info, "w") as sink:
                shutil.copyfileobj(source, sink, 1 << 24)
    return len(tree.names)


def report_path(out):
    return Path(str(out) + ".report.json")


def code_version():
    """Commit of the repository, "+dirty" appended when the shipped sources differ from it; "" outside git.

    The shipped sources differ when a tracked one is changed, or when assemble ships a file under
    kw/rt that git does not track, git-ignored ones included (`git status` does not list those).
    """
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=12", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        changed = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "kw/__init__.py", "kw/rt", "submission_template"],
                                 capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""
    untracked = assemble_submission.untracked_sources()
    return head + ("+dirty" if changed or untracked is None or untracked else "")


def pack(name, out, allow_fake=False, keep_folder=False, size_limit=SIZE_LIMIT, **options):
    """Assemble, check, zip, check again. Returns the final Report; the ZIP exists only when report.ok.

    options go to assemble_submission.assemble (fake_model, model_dir, adapter_dir, prompt, laws,
    wheelhouse, assets_json, readme, config, link, fusion_probe, caselib).
    """
    out = Path(out).resolve()
    if not NAME_PART.fullmatch(name) or name in (".", ".."):
        raise PackError(f"--name 은 영문자·숫자·'_'·'.'·'-' 만 쓸 수 있습니다: {name!r}")
    if out.suffix != ".zip" or not NAME_PART.fullmatch(out.name):
        raise PackError(f"--out 의 파일 이름은 영문자·숫자·'_'·'.'·'-' 로 쓰고 .zip 으로 끝나야 합니다: {out.name}")
    folder = out.parent / name
    partial = out.with_name(out.name + ".partial")
    out.parent.mkdir(parents=True, exist_ok=True)
    for stale in (out, partial, report_path(out)):
        stale.unlink(missing_ok=True)            # a failed build must not leave an older ZIP under this name
    try:
        built = assemble_submission.assemble(folder, force=True, **options)
    except (assemble_submission.AssembleError, OSError, ValueError) as exc:
        raise PackError(f"제출 폴더를 만들지 못했습니다: {exc}") from exc
    report = run_checks(FolderTree(folder), allow_fake, size_limit)
    report.warnings.extend(built["notes"])
    if not report.ok:
        return report
    try:
        write_zip(folder, partial)
        final = check_zip(partial, allow_fake, size_limit)
        final.label = str(out)
        final.warnings.extend(built["notes"])
        if not final.ok:
            return final
        os.replace(partial, out)
    finally:
        partial.unlink(missing_ok=True)
    final.facts["name"] = name
    version = code_version()
    if version.endswith("+dirty"):
        final.warnings.append("실행 코드(kw/rt, submission_template)에 커밋되지 않은 변경이나 git 이 추적하지 않는 파일이 있습니다. "
                              "제출할 ZIP 이면 커밋한 뒤 다시 포장하세요")
    summary = {"name": name, "zip": out.name, **{key: final.facts.get(key) for key in ("bytes", "sha256", "entries", "seed", "config")},
               "code": version, "checks": {key: final.notes.get(key, "") for key, _ in CHECKS},
               "warnings": final.warnings, "crc32": final.facts.get("crc32")}
    report_path(out).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not keep_folder:
        shutil.rmtree(folder)
    return final


def print_report(report, title):
    print(f"{title}: {report.label}")
    failed = set(report.failed())
    for key, label in CHECKS:
        if key not in report.notes and key not in failed:
            continue
        print(f"  [{'실패' if key in failed else '통과'}] {label}: {report.notes.get(key, '')}")
        for problem in report.problems:
            if problem.check == key:
                print(f"         - {problem.where}: {problem.message}")
    for warning in report.warnings:
        print(f"  주의: {warning}")
    if "sha256" in report.facts:
        print(f"  크기 {report.facts['bytes']:,}바이트 · sha256 {report.facts['sha256']}")
    print("결과: " + ("모든 점검 통과" if report.ok else f"실패 {len(report.problems)}건 ({', '.join(report.failed())})"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="제출 ZIP 을 만들고, 키트가 보지 않는 것까지 점검한다")
    parser.add_argument("--name", help="제출물 이름 (제출 폴더 이름으로 씀)")
    parser.add_argument("--out", type=Path, help="만들 ZIP 경로 (예: dist/NAME.zip)")
    parser.add_argument("--check", type=Path, metavar="ZIP", help="새로 만들지 않고 이 ZIP 만 점검한다")
    parser.add_argument("--allow-fake", action="store_true", help="fake_model 이 채워진 점검용 ZIP 을 허용한다")
    parser.add_argument("--require-knobs", action="store_true", help="--check: knobs.json 자리(big/knobs.py)가 없으면 실패로 본다")
    parser.add_argument("--fake-model", default="", help="가짜 모델 이름 (점검용; kw.rt.fakes 참고)")
    parser.add_argument("--model-dir", type=Path, help="기반 모델(또는 병합 모델) 폴더")
    parser.add_argument("--adapter-dir", type=Path, help="LoRA 어댑터 폴더")
    parser.add_argument("--prompt", type=Path, help="시스템 프롬프트 파일")
    parser.add_argument("--laws", type=Path, help="법령 조문 파일 (기본: 운영사 laws.jsonl)")
    parser.add_argument("--wheelhouse", type=Path, help="wheel 폴더 (기본: 운영사 베이스라인의 wheelhouse)")
    parser.add_argument("--assets-json", type=Path, help="assets.json 을 이 파일로 바꾼다 (병합·직접 학습 모델이면 필수)")
    parser.add_argument("--readme", type=Path, help="README.md 를 이 파일로 바꾼다")
    parser.add_argument("--config-json", default="", help="kw_config.json 에 덮어쓸 항목 (JSON 객체)")
    parser.add_argument("--fusion-probe", type=Path, help="A·B 결합 프로브 .npz (--config-json 의 fusion_probe 이름으로 넣는다)")
    parser.add_argument("--caselib", type=Path, help="문장 모드 caselib·caselib2 의 사례집 JSON (--config-json 의 caselib_file 이름으로 그대로 넣는다)")
    parser.add_argument("--link", choices=("copy", "hard"), default="copy", help="모델 폴더를 제출 폴더에 넣는 방식")
    parser.add_argument("--keep-folder", action="store_true", help="ZIP 을 만든 뒤 제출 폴더를 지우지 않는다")
    args = parser.parse_args(argv)
    try:
        if args.check:
            if args.name or args.out:
                parser.error("--check 는 --name, --out 과 함께 쓰지 않습니다")
            if not args.check.is_file():
                raise PackError(f"ZIP 파일이 없습니다: {args.check}")
            report = check_zip(args.check, args.allow_fake, require_knobs=args.require_knobs)
            print_report(report, "포장 점검")
            return 0 if report.ok else 1
        if not args.name or not args.out:
            parser.error("--name 과 --out 이 필요합니다 (또는 --check ZIP)")
        config = json.loads(args.config_json) if args.config_json else {}
        report = pack(args.name, args.out, args.allow_fake, args.keep_folder, fake_model=args.fake_model,
                      model_dir=args.model_dir, adapter_dir=args.adapter_dir, prompt=args.prompt, laws=args.laws,
                      wheelhouse=args.wheelhouse, assets_json=args.assets_json, readme=args.readme, config=config,
                      link=args.link, fusion_probe=args.fusion_probe, caselib=args.caselib)
    except (PackError, ValueError) as exc:
        print(f"만들지 못했습니다: {exc}")
        return 1
    print_report(report, "제출 ZIP" if report.ok else "점검 실패(ZIP 을 만들지 않았습니다)")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
