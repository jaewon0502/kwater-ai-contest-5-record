"""Tests of tools/pack_zip.py: the ZIP is reproducible, and every packing check refuses its violation.

Each violation is planted in a copy of a clean fake-model submission folder. The folder is checked,
then zipped and checked again through the ZIP's own entries: both views must fail the same checks.

    .venv/bin/python -m pytest tests/test_pack_zip.py -q
"""

import hashlib
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from kw import kitcheck
from kw.paths import BASELINE_DIR, KIT_SAMPLE_INPUT, LAWS_JSONL, REPO

sys.path.insert(0, str(REPO / "tools"))
import pack_zip  # noqa: E402

PY = sys.executable
PACK = REPO / "tools" / "pack_zip.py"

pytestmark = pytest.mark.skipif(not (BASELINE_DIR / "wheelhouse").is_dir(), reason="운영사 베이스라인의 wheelhouse 가 없습니다")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="session")
def clean(tmp_path_factory):
    """A fake-model submission folder that passes every check. Never modified: tests work on copies.

    The statute file is cut to its first lines so that scanning a copy stays fast.
    """
    root = tmp_path_factory.mktemp("pack_zip")
    with open(LAWS_JSONL, encoding="utf-8") as handle:
        (root / "laws_head.jsonl").write_text("".join(line for _, line in zip(range(20), handle)), encoding="utf-8")
    pack_zip.assemble_submission.assemble(root / "clean", fake_model="echo-v1h", laws=root / "laws_head.jsonl")
    return root / "clean"


@pytest.fixture
def folder(clean, tmp_path):
    target = tmp_path / "sub"
    shutil.copytree(clean, target)
    return target


def check(folder, allow_fake=True):
    """Report for the folder, after asserting that the ZIP made from it fails exactly the same checks."""
    report = pack_zip.run_checks(pack_zip.FolderTree(folder), allow_fake)
    archive = folder.parent / "as_packed.zip"
    pack_zip.write_zip(folder, archive)
    packed = pack_zip.check_zip(archive, allow_fake)
    assert packed.failed() == report.failed(), [problem.message for problem in packed.problems + report.problems]
    return report


def messages(report, name):
    return " | ".join(f"{problem.where}: {problem.message}" for problem in report.problems if problem.check == name)


def append(path, text):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(text)


def edit_json(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def safetensors(path, metadata=None):
    """A file with a valid safetensors header and no tensor."""
    header = json.dumps({"__metadata__": metadata or {"format": "pt"}}).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header)


def add_wheel(folder, name, version, requires=(), tag="py3-none-any", requires_python=">=3.9", lock=True, declare=True):
    """A minimal wheel in wheelhouse/, with its lock line and its library entry in assets.json."""
    path = folder / "wheelhouse" / f"{name}-{version}-{tag}.whl"
    meta = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\nRequires-Python: {requires_python}\n"
    meta += "".join(f"Requires-Dist: {item}\n" for item in requires)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{name}/__init__.py", "")
        archive.writestr(f"{name}/tools.py", "VALUE = 1\n")
        archive.writestr(f"{name}-{version}.dist-info/METADATA", meta)
    if lock:
        append(folder / "requirements.lock", f"{name}=={version} --hash=sha256:{sha256(path)}\n")
    if declare:
        edit_json(folder / "assets.json", lambda data: data["assets"].append(
            {"kind": "library", "name": name, "source": "test", "revision": f"{name}=={version}", "license": "MIT", "use": "test"}))
    return path


# ----------------------------------------------------------------------------------------------
# The clean folder, and reproducibility.

def test_clean_folder_passes_every_check(folder):
    report = check(folder)
    assert report.ok, [f"{problem.check} {problem.where} {problem.message}" for problem in report.problems]
    assert set(report.notes) >= {"layout", "names", "links", "secrets", "imports", "lock", "wheels", "assets", "config", "size"}
    assert report.notes["lock"] == "5줄" and report.notes["wheels"] == "wheel 5개, 잠근 패키지 5개"
    assert report.facts["seed"] == 42 and report.facts["config"]["fake_model"] == "echo-v1h"


def test_packing_twice_gives_identical_bytes(tmp_path):
    one = pack_zip.pack("fake", tmp_path / "a" / "fake.zip", allow_fake=True, fake_model="echo-v1h", config={"fake_import_check": True})
    two = pack_zip.pack("fake", tmp_path / "b" / "fake.zip", allow_fake=True, fake_model="echo-v1h", config={"fake_import_check": True})
    assert one.ok and two.ok
    assert one.facts["sha256"] == two.facts["sha256"] == sha256(tmp_path / "a" / "fake.zip")
    assert (tmp_path / "a" / "fake.zip").read_bytes() == (tmp_path / "b" / "fake.zip").read_bytes()
    assert not (tmp_path / "a" / "fake").exists()                     # the folder is removed after packing
    summary = json.loads((tmp_path / "a" / "fake.zip.report.json").read_text(encoding="utf-8"))
    assert summary["sha256"] == one.facts["sha256"] and summary["bytes"] == (tmp_path / "a" / "fake.zip").stat().st_size
    with zipfile.ZipFile(tmp_path / "a" / "fake.zip") as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        assert names == sorted(names) and len(set(names)) == len(names)
        assert {"main.py", "assets.json", "README.md", "requirements.lock", "kw_config.json", "kw/rt/runner.py"} <= set(names)
        assert sum(name.startswith("wheelhouse/") for name in names) == 5
        assert not any(info.is_dir() for info in infos)               # packed from inside the folder, files only
        assert {info.date_time for info in infos} == {pack_zip.ZIP_TIME}
        assert {info.compress_type for info in infos} == {zipfile.ZIP_STORED}
        assert {info.external_attr >> 16 for info in infos} == {0o100644} and {info.create_system for info in infos} == {3}
        assert archive.read("requirements.lock") == (BASELINE_DIR / "requirements.lock").read_bytes()
        for name in names:
            if name.startswith("wheelhouse/"):
                assert archive.read(name) == (BASELINE_DIR / name).read_bytes()


def test_zip_bytes_ignore_file_times_and_modes(folder, tmp_path):
    pack_zip.write_zip(folder, tmp_path / "one.zip")
    for index, path in enumerate(sorted(folder.rglob("*"))):
        os.utime(path, (1_000_000_000 + 977 * index, 1_200_000_000 + 131 * index))
        if path.is_file():
            path.chmod(0o600 if index % 2 else 0o755)
    pack_zip.write_zip(folder, tmp_path / "two.zip")
    assert sha256(tmp_path / "one.zip") == sha256(tmp_path / "two.zip")
    append(folder / "README.md", "x")
    pack_zip.write_zip(folder, tmp_path / "three.zip")
    assert sha256(tmp_path / "three.zip") != sha256(tmp_path / "one.zip")


def test_fake_model_needs_allow_fake(folder):
    report = check(folder, allow_fake=False)
    assert report.failed() == ["config"] and "fake_model" in messages(report, "config")
    assert check(folder, allow_fake=True).ok


# ----------------------------------------------------------------------------------------------
# One planted violation per case: (what to do to the folder, the check that must fail, a word of its message).

TOKEN = "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7"         # 34 characters; the prefixes are added below


def _korean_name(folder):
    (folder / "kw" / "rt" / "메모.txt").write_text("x", encoding="utf-8")


def _space_in_name(folder):
    (folder / "my notes.txt").write_text("x", encoding="utf-8")


def _odd_folder_name(folder):
    (folder / "model(1)").mkdir()
    (folder / "model(1)" / "config.json").write_text("{}", encoding="utf-8")


def _cache_left_in(folder):
    (folder / "kw" / "__pycache__").mkdir()
    (folder / "kw" / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"\x00\x01")


def _plant(text, relative="kw/rt/codes.py"):
    return lambda folder: append(folder / relative, f"\n# {text}\n")


def _safetensors_with_path(folder):
    safetensors(folder / "extra" / "weights.safetensors", {"format": "pt", "run_dir": "/content/drive/MyDrive/kwater/run1"})
    edit_json(folder / "assets.json", lambda data: data["assets"].append(
        {"kind": "model", "name": "m", "source": "s", "revision": "r", "license": "l", "use": "u"}))


def _module(source, relative="kw/rt/extra.py"):
    def plant(folder):
        (folder / relative).parent.mkdir(parents=True, exist_ok=True)
        (folder / relative).write_text(source, encoding="utf-8")
    return plant


def _lock_text(change):
    def plant(folder):
        path = folder / "requirements.lock"
        path.write_bytes(change(path.read_bytes()))
    return plant


def _first_wheel(folder, prefix="tokenizers-"):
    return next(path for path in sorted((folder / "wheelhouse").iterdir()) if path.name.startswith(prefix))


def _wheel_bytes_changed(folder):
    with open(_first_wheel(folder), "ab") as handle:
        handle.write(b"\x00")


def _wheel_missing(folder):
    _first_wheel(folder).unlink()


def _wheel_for_another_platform(folder):
    wheel = _first_wheel(folder)
    wheel.rename(wheel.with_name("tokenizers-0.22.1-cp312-cp312-macosx_11_0_arm64.whl"))


def _wheel_for_another_python(folder):
    wheel = _first_wheel(folder)
    wheel.rename(wheel.with_name("tokenizers-0.22.1-cp311-cp311-manylinux_2_28_x86_64.whl"))


def _source_package_in_wheelhouse(folder):
    (folder / "wheelhouse" / "flash_attn-2.8.3.tar.gz").write_bytes(b"\x1f\x8b\x00")


def _lock_removed(folder):
    (folder / "requirements.lock").unlink()


def _wheelhouse_removed(folder):
    shutil.rmtree(folder / "wheelhouse")


def _assets(change):
    return lambda folder: edit_json(folder / "assets.json", change)


def _assets_duplicate_key(folder):
    (folder / "assets.json").write_text('{"schema_version": "1.0", "seed": 1, "seed": 2, "assets": []}', encoding="utf-8")


def _config(change):
    return lambda folder: edit_json(folder / "kw_config.json", change)


def _symlink(folder):
    os.symlink(folder / "laws.jsonl", folder / "laws_link.jsonl")


CASES = [
    # names
    ("korean file name", _korean_name, "names", "메모.txt"),
    ("space in a name", _space_in_name, "names", "my notes.txt"),
    ("bracket in a folder name", _odd_folder_name, "names", "model(1)"),
    # layout
    ("README.md missing", lambda folder: (folder / "README.md").unlink(), "layout", "README.md"),
    ("main.py missing", lambda folder: (folder / "main.py").unlink(), "layout", "main.py"),
    ("assets.json missing", lambda folder: (folder / "assets.json").unlink(), "layout", "assets.json"),
    ("cache left in", _cache_left_in, "layout", "__pycache__"),
    # secrets and personal paths
    ("hugging face token", _plant("HF_TOKEN=hf_" + TOKEN), "secrets", "Hugging Face"),
    ("sk- key", _plant("key = sk-" + TOKEN, "kw/rt/notes.txt"), "secrets", "sk-"),
    ("github token", _plant("ghp_" + TOKEN + "ab", "README.md"), "secrets", "GitHub"),
    ("aws key", _plant("AKIA" + "ABCDEFGHIJKLMNOP", "main.py"), "secrets", "AWS"),
    ("private key", _plant("-----BEGIN OPENSSH PRIVATE KEY-----", "laws.jsonl"), "secrets", "개인 키"),
    ("e-mail address", _plant("문의: someone" + "@" + "example.com", "README.md"), "secrets", "전자우편"),
    ("mac home path", _plant('MODEL = "/Users/' + 'someone/kwater/base_model"'), "secrets", "맥 사용자"),
    ("linux home path", _plant('{"base_model_name_or_path": "/home/' + 'someone/base_model"}', "kw/rt/law_defaults.json"), "secrets", "리눅스"),
    ("colab drive path", _plant("/content/" + "drive/MyDrive/kwater/adapter", "README.md"), "secrets", "Colab"),
    ("home path in a file address", _plant("file:///Users/" + "someone/model", "README.md"), "secrets", "맥 사용자"),
    ("windows home path", _plant("C:\\Users\\" + "someone\\model", "README.md"), "secrets", "Windows"),
    ("path in a safetensors header", _safetensors_with_path, "secrets", "Colab"),
    # imports
    ("import of scikit-learn", _module("import sklearn\n"), "imports", "sklearn"),
    ("from-import of scikit-learn inside a function",
     _module("def fit():\n    from sklearn.linear_model import LogisticRegression\n    return LogisticRegression\n"), "imports", "sklearn"),
    ("import of pandas", _module("import pandas as pd\n"), "imports", "pandas"),
    ("literal import_module", _module("import importlib\nscipy = importlib.import_module('scipy.special')\n"), "imports", "scipy"),
    ("dev-only local module at module level", _module("from kw import paths\n"), "imports", "paths"),
    ("local module that is not shipped", _module("import kw.scoring\n"), "imports", "kw.scoring"),
    ("local name that does not exist", _module("from kw.rt.codes import no_such_name\n"), "imports", "no_such_name"),
    ("relative import past the top", _module("from ... import something\n", "kw/extra.py"), "imports", "상대 import"),
    ("module missing from the wheel", _module("import transformers.models.no_such_model\n"), "imports", "transformers"),
    ("syntax error", _module("def broken(:\n"), "imports", "읽을 수 없습니다"),
    ("local module hides the standard library", _module("VALUE = 1\n", "json.py"), "imports", "가립니다"),
    # requirements.lock
    ("lock line starting with a dash", _lock_text(lambda raw: raw + b"--no-binary :all:\n"), "lock", "'-'"),
    ("hash on the next line", _lock_text(lambda raw: raw.replace(b" --hash", b" \\\n    --hash", 1)), "lock", "'-'"),
    ("address in the lock", _lock_text(lambda raw: raw + b"extra @ https://example.org/extra-1.0-py3-none-any.whl\n"), "lock", "주소"),
    ("blank line in the lock", _lock_text(lambda raw: raw.replace(b"\n", b"\n\n", 1)), "lock", "꼴이 아닙니다"),
    ("windows line ends", _lock_text(lambda raw: raw.replace(b"\n", b"\r\n")), "lock", "꼴이 아닙니다"),
    ("comment in the lock", _lock_text(lambda raw: b"# wheels\n" + raw), "lock", "꼴이 아닙니다"),
    ("same package twice", _lock_text(lambda raw: raw + raw.splitlines(keepends=True)[0]), "lock", "두 번"),
    # wheelhouse
    ("wheel whose hash differs", _wheel_bytes_changed, "wheels", "해시가 다릅니다"),
    ("wheel missing", _wheel_missing, "wheels", "wheel 이 없습니다"),
    ("wheel for another platform", _wheel_for_another_platform, "wheels", "macosx_11_0_arm64"),
    ("wheel for another python", _wheel_for_another_python, "wheels", "cp311"),
    ("wheel that is not locked", lambda folder: add_wheel(folder, "kwextra", "1.0", lock=False), "wheels", "해시가 없습니다"),
    ("source package in wheelhouse", _source_package_in_wheelhouse, "wheels", ".whl"),
    ("wheels without a lock", _lock_removed, "wheels", "설치되지 않습니다"),
    ("requirement not in the image", lambda folder: add_wheel(folder, "kwextra", "1.0", ["scikit-learn>=1.0"]), "wheels", "scikit-learn"),
    ("requirement newer than the image", lambda folder: add_wheel(folder, "kwextra", "1.0", ["numpy>=3"]), "wheels", "2.2.6"),
    ("wheel for a newer python", lambda folder: add_wheel(folder, "kwextra", "1.0", requires_python=">=3.13"), "wheels", "Requires-Python"),
    # assets.json
    ("asset field missing", _assets(lambda data: data["assets"][0].pop("license")), "assets", "E01"),
    ("seed is text", _assets(lambda data: data.update(seed="42")), "assets", "시드"),
    ("duplicate key in assets", _assets_duplicate_key, "assets", "E01"),
    ("locked library not declared",
     _assets(lambda data: data.update(assets=[item for item in data["assets"] if item["kind"] != "library"])), "assets", "transformers==4.57.1"),
    # kw_config.json
    ("unknown config key", _config(lambda data: data.update(no_such_key=1)), "config", "no_such_key"),
    ("config value of the wrong type", _config(lambda data: data.update(batch_size="16")), "config", "batch_size"),
    ("real model without its files", _config(lambda data: data.update(fake_model="")), "config", "base_model/config.json"),
]


@pytest.mark.parametrize("plant, expected, word", [case[1:] for case in CASES], ids=[case[0] for case in CASES])
def test_planted_violation_fails_its_check(folder, plant, expected, word):
    plant(folder)
    report = check(folder)
    assert expected in report.failed(), report.failed()
    assert word in messages(report, expected), messages(report, expected)
    # Nothing else fails, except that the kit's manifest check has a lock rule of its own ("-" lines and addresses).
    allowed = {"lock", "assets"} if expected == "lock" else {expected}
    assert set(report.failed()) <= allowed, report.problems


def test_symbolic_link_is_refused(folder, tmp_path):
    _symlink(folder)
    report = pack_zip.run_checks(pack_zip.FolderTree(folder), allow_fake=True)
    assert report.failed() == ["links"] and "laws_link.jsonl" in messages(report, "links")
    with pytest.raises(pack_zip.PackError):
        pack_zip.write_zip(folder, tmp_path / "never.zip")
    # A ZIP made elsewhere that carries a link entry.
    (folder / "laws_link.jsonl").unlink()
    pack_zip.write_zip(folder, tmp_path / "with_link.zip")
    with zipfile.ZipFile(tmp_path / "with_link.zip", "a") as archive:
        info = zipfile.ZipInfo("laws_link.jsonl", date_time=pack_zip.ZIP_TIME)
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, "laws.jsonl")
    packed = pack_zip.check_zip(tmp_path / "with_link.zip", allow_fake=True)
    assert packed.failed() == ["links"]


def test_symbolic_link_to_a_folder_is_an_entry_not_a_folder(folder):
    os.symlink(folder / "kw", folder / "kw_link", target_is_directory=True)
    tree = pack_zip.FolderTree(folder)
    assert tree.kinds["kw_link"] == "symlink" and not any(name.startswith("kw_link/") for name in tree.names)


def test_zip_packed_with_its_folder_is_refused(folder, tmp_path):
    with zipfile.ZipFile(tmp_path / "wrapped.zip", "w") as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, "my_submission/" + path.relative_to(folder).as_posix())
    report = pack_zip.check_zip(tmp_path / "wrapped.zip", allow_fake=True)
    assert "layout" in report.failed() and "폴더째" in messages(report, "layout")


def test_zip_file_name_follows_the_same_rule(folder, tmp_path):
    pack_zip.write_zip(folder, tmp_path / "제출물.zip")
    report = pack_zip.check_zip(tmp_path / "제출물.zip", allow_fake=True)
    assert report.failed() == ["names"] and "ZIP 파일 이름" in messages(report, "names")
    with pytest.raises(pack_zip.PackError):
        pack_zip.pack("fake", tmp_path / "my submission.zip", allow_fake=True, fake_model="echo-v1h")


def test_size_limit(folder, tmp_path):
    assert pack_zip.SIZE_LIMIT == 20_000_000_000
    pack_zip.write_zip(folder, tmp_path / "small.zip")
    size = (tmp_path / "small.zip").stat().st_size
    assert pack_zip.check_zip(tmp_path / "small.zip", allow_fake=True, size_limit=size).ok
    report = pack_zip.check_zip(tmp_path / "small.zip", allow_fake=True, size_limit=size - 1)
    assert report.failed() == ["size"] and f"{size:,}" in messages(report, "size")
    assert pack_zip.run_checks(pack_zip.FolderTree(folder), True, size_limit=1000).failed() == ["size"]


def test_repeated_and_damaged_entries(folder, tmp_path):
    pack_zip.write_zip(folder, tmp_path / "twice.zip")
    with pytest.warns(UserWarning), zipfile.ZipFile(tmp_path / "twice.zip", "a") as archive:
        archive.writestr("main.py", "print('other')\n")
    report = pack_zip.check_zip(tmp_path / "twice.zip", allow_fake=True)
    assert report.failed() == ["archive"] and "두 번" in messages(report, "archive")

    pack_zip.write_zip(folder, tmp_path / "damaged.zip")
    raw = bytearray((tmp_path / "damaged.zip").read_bytes())
    with zipfile.ZipFile(tmp_path / "damaged.zip") as archive:
        info = archive.getinfo("wheelhouse/peft-0.17.1-py3-none-any.whl")
    middle = info.header_offset + 30 + len(info.filename) + info.file_size // 2    # stored: the data follows the local header
    raw[middle] ^= 0xFF
    (tmp_path / "damaged.zip").write_bytes(bytes(raw))
    report = pack_zip.check_zip(tmp_path / "damaged.zip", allow_fake=True)
    assert report.failed() == ["archive"] and "peft-0.17.1" in messages(report, "archive")


# ----------------------------------------------------------------------------------------------
# What must keep passing.

def test_web_addresses_and_code_names_are_not_secrets(folder):
    append(folder / "README.md", "\nhttps://example.org/home/guide https://example.org/Users/list task-specific-heads-and-other-long-names\n"
                                 "hf_hub_download HF_HUB_OFFLINE risk-level-likelihood-severity x @ y\n")
    assert check(folder).ok


def test_allowed_imports_pass(folder):
    add_wheel(folder, "kwextra", "1.0", ["numpy>=1.17", "pywin32>=300; sys_platform == 'win32'", "torch>=2.0"])
    (folder / "kw" / "rt" / "extra.py").write_text(
        "import json, os.path\n"
        "import torch, torchvision, numpy as np, yaml, regex, psutil, einops, timm, safetensors.torch, sentencepiece\n"
        "from PIL import Image, ImageOps\n"
        "import jsonschema, huggingface_hub, tokenizers, accelerate, peft\n"
        "from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize\n"
        "from transformers import AutoProcessor\n"
        "import kwextra.tools\n"
        "from kwextra import tools\n"
        "from . import codes\n"
        "from .codes import active_codes\n"
        "from kw.rt import runner, postprocess\n"
        "def later():\n"
        "    import importlib\n"
        "    return importlib.import_module('kw.rt.laws')\n", encoding="utf-8")
    report = check(folder)
    assert report.ok, [f"{problem.check} {problem.where} {problem.message}" for problem in report.problems]
    assert report.notes["wheels"] == "wheel 6개, 잠근 패키지 6개"


def test_dev_only_imports_are_accepted_only_inside_functions(clean):
    tree = pack_zip.FolderTree(clean)
    for name, module in sorted(pack_zip.DEV_ONLY_IMPORTS):
        source = pack_zip.read(tree, name).decode("utf-8")
        assert "from kw import paths" in source and module == "kw.paths"
        assert not any(line.startswith(("from kw import paths", "import kw.paths")) for line in source.splitlines())
    assert "kw/paths.py" not in tree.names


def stand_in_assets(path, adapter=True):
    """The template's assets.json with the model items rewritten for a stand-in model (written to path)."""
    data = json.loads((REPO / "submission_template" / "assets.json").read_text(encoding="utf-8"))
    data["assets"][0]["use"] = "시험용 모델" + (" (시험용 어댑터를 얹어 추론)" if adapter else "")
    if adapter:
        data["assets"][1].update(name="시험용 LoRA 어댑터", source="이 시험이 만든 빈 safetensors", revision="test")
    else:
        del data["assets"][1]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def test_real_model_layout(tmp_path):
    model, adapter = tmp_path / "model", tmp_path / "adapter"
    for name in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json"):
        model.mkdir(exist_ok=True)
        (model / name).write_text("{}", encoding="utf-8")
    safetensors(model / "model-00001-of-00002.safetensors")
    safetensors(model / "model-00002-of-00002.safetensors")
    (model / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}), encoding="utf-8")
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"base_model_name_or_path": "/root/sh/base_model"}', encoding="utf-8")
    safetensors(adapter / "adapter_model.safetensors")
    (tmp_path / "prompt.txt").write_text("시스템 프롬프트", encoding="utf-8")
    declared = stand_in_assets(tmp_path / "assets.json")       # the adapter is not the organiser's: declare it as what it is
    before = {path: (sha256(path), path.stat().st_mtime_ns, stat.S_IMODE(path.stat().st_mode)) for path in sorted(model.iterdir())}

    out = tmp_path / "dist" / "real.zip"
    report = pack_zip.pack("real", out, model_dir=model, adapter_dir=adapter, prompt=tmp_path / "prompt.txt", link="hard",
                           keep_folder=True, assets_json=declared)
    assert report.ok, report.problems
    assert "가중치 2개" in report.notes["config"] and "어댑터 adapter/" in report.notes["config"]
    assert report.notes["secrets"].endswith("safetensors 머리말 3개")
    # Hard links share the file with the source: packing must leave the source as it was.
    assert before == {path: (sha256(path), path.stat().st_mtime_ns, stat.S_IMODE(path.stat().st_mode)) for path in sorted(model.iterdir())}
    assert (model / "config.json").stat().st_nlink == 2
    with zipfile.ZipFile(out) as archive:
        assert {"base_model/model-00002-of-00002.safetensors", "adapter/adapter_model.safetensors", "system_prompt.txt"} <= set(archive.namelist())

    folder = tmp_path / "dist" / "real"
    (folder / "base_model" / "model-00002-of-00002.safetensors").unlink()
    (folder / "system_prompt.txt").unlink()
    (folder / "adapter" / "adapter_model.safetensors").unlink()
    report = pack_zip.run_checks(pack_zip.FolderTree(folder))
    assert report.failed() == ["config"]
    text = messages(report, "config")
    assert "model-00002-of-00002.safetensors" in text and "system_prompt.txt" in text and "어댑터 가중치" in text


# ----------------------------------------------------------------------------------------------
# Regressions of the runtime fixes (R1, R2, R8, R9, R10 of the 2026-11-28 verification).

def stand_in_model(folder, adapter=None):
    """Small files that pass the model-layout checks; with adapter, also an adapter folder (optionally trained here)."""
    folder.mkdir(parents=True)
    for name in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json"):
        (folder / name).write_text("{}", encoding="utf-8")
    safetensors(folder / "model.safetensors")
    if adapter is None:
        return folder, None
    adapter_dir = folder.parent / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"peft_type": "LORA"}', encoding="utf-8")
    safetensors(adapter_dir / "adapter_model.safetensors", {"format": "pt", "which": adapter})
    if adapter == "trained":
        (adapter_dir / "kw_train_meta.json").write_text('{"format": 1}', encoding="utf-8")
    return folder, adapter_dir


def real_folder(clean, tmp_path, adapter=None, assets=None, readme=None, config=None):
    model, adapter_dir = stand_in_model(tmp_path / "model", adapter)
    (tmp_path / "prompt.txt").write_text("시스템 프롬프트", encoding="utf-8")
    pack_zip.assemble_submission.assemble(tmp_path / "sub", model_dir=model, adapter_dir=adapter_dir, prompt=tmp_path / "prompt.txt",
                                          laws=clean.parent / "laws_head.jsonl", assets_json=assets, readme=readme, config=config)
    return tmp_path / "sub"


def test_template_declaration_needs_the_organisers_adapter(clean, tmp_path, monkeypatch):
    """R1: the template's assets.json claims the organiser's adapter, put on top, unmodified."""
    report = check(real_folder(clean, tmp_path / "a"), allow_fake=False)                 # merged / own model, no adapter
    assert report.failed() == ["assets"] and "어댑터가 없습니다" in messages(report, "assets")
    report = check(real_folder(clean, tmp_path / "b", adapter="other"), allow_fake=False)  # someone else's adapter
    assert report.failed() == ["assets"] and "운영사 공개 어댑터가 아닌데" in messages(report, "assets")
    assert any("README.md 가 템플릿 그대로" in warning for warning in report.warnings)
    # The organiser's adapter itself (recognised by its sha256) is what the template describes: v0 passes.
    folder = real_folder(clean, tmp_path / "c", adapter="organiser")
    monkeypatch.setattr(pack_zip, "ORGANISER_ADAPTER_SHA256", sha256(folder / "adapter" / "adapter_model.safetensors"))
    report = check(folder, allow_fake=False)
    assert report.ok and not any("README" in warning for warning in report.warnings), report.problems


def test_own_model_needs_its_own_declaration_and_the_training_data(clean, tmp_path):
    """R1: an adapter trained here (kw_train_meta.json) must be declared as such, data item included."""
    report = check(real_folder(clean, tmp_path / "a", adapter="trained"), allow_fake=False)
    text = messages(report, "assets")
    assert "운영사 공개 어댑터가 아닌데" in text and "kw_train_meta.json" in text and "학습에 썼다는 말이 없습니다" in text
    declared = stand_in_assets(tmp_path / "assets.json")
    edit_json(declared, lambda data: data["assets"][1].update(use=data["assets"][1]["use"] + " (이 저장소에서 학습)"))
    edit_json(declared, lambda data: data["assets"][2].update(use=data["assets"][2]["use"] + ". LoRA 어댑터 학습에 사용"))
    (tmp_path / "README.md").write_text("# 직접 학습한 어댑터\n", encoding="utf-8")
    report = check(real_folder(clean, tmp_path / "b", adapter="trained", assets=declared, readme=tmp_path / "README.md"),
                   allow_fake=False)
    assert report.ok and not report.warnings, (report.problems, report.warnings)
    with zipfile.ZipFile(tmp_path / "b" / "as_packed.zip") as archive:
        assert archive.read("README.md") == "# 직접 학습한 어댑터\n".encode("utf-8")


def test_header_thresholds_need_a_v1h_model(clean, tmp_path):
    """Q3: with header_thresholds the runtime writes the v1h Y/N header itself, so the shipped adapter
    (or merged model) must have been trained on that format: kw_train_meta.json prompt_version ends in _h."""
    setting = {"header_thresholds": {"other": 0.4, "fall_height": 0.3}}
    report = check(real_folder(clean, tmp_path / "a", adapter="trained", config=setting), allow_fake=False)
    assert "header_thresholds" in messages(report, "config") and "prompt_version 이 None" in messages(report, "config")
    for name, version, ok in (("b", "v1c_h", True), ("c", "v1c", False), ("d", "v1_h", True), ("e", "v1_h_all11", False)):
        folder = real_folder(clean, tmp_path / name, adapter="trained", config=setting)
        edit_json(folder / "adapter" / "kw_train_meta.json", lambda data: data.update(prompt_version=version))
        report = check(folder, allow_fake=False)
        assert ("config" not in report.failed()) is ok, (version, report.problems)
    no_record = real_folder(clean, tmp_path / "f", assets=stand_in_assets(tmp_path / "f.json", adapter=False), config=setting)
    text = messages(check(no_record, allow_fake=False), "config")
    assert "base_model/kw_train_meta.json" in text and "이 파일이 없어" in text
    plain = real_folder(clean, tmp_path / "g", adapter="trained")                  # no setting: no such check
    assert "prompt_version" not in messages(check(plain, allow_fake=False), "config")


@pytest.mark.parametrize("field, value, ok", [
    ("model_dir", "/base_model", False), ("model_dir", "../sub/base_model", False), ("adapter_dir", "/adapter", False),
    ("prompt_file", "/system_prompt.txt", False), ("laws_file", "../laws.jsonl", False), ("model_dir", "", False),
    ("model_dir", "./base_model", True), ("model_dir", "base_model/", True),
])
def test_config_paths_must_stay_inside_the_submission(clean, tmp_path, field, value, ok):
    """R2: the runtime joins these paths to the submission folder unchanged; an absolute one looks elsewhere."""
    folder = real_folder(clean, tmp_path, assets=stand_in_assets(tmp_path / "assets.json", adapter=False))
    edit_json(folder / "kw_config.json", lambda data: data.update({field: value}))
    report = check(folder, allow_fake=False)
    assert report.ok is ok, report.problems
    if not ok:
        assert report.failed() == ["config"]


@pytest.mark.parametrize("values", [
    {"public_limit_sec": 100000}, {"safety_margin_sec": 0, "install_allowance_sec": 0}, {"public_max_images": 0},
    {"hard_stop_grace_sec": 3600}, {"hard_stop_grace_sec": 0}, {"time_budget_sec": 5000}, {"image_pixel_limit": 1},
    {"image_pixel_limit": 30_000_000}, {"max_pixels": 0}, {"max_pixels": 1000, "min_pixels": 2000}, {"max_new_tokens": 3},
], ids=lambda values: ",".join(f"{key}={value}" for key, value in values.items()))
def test_config_values_that_defeat_the_guards_are_refused(clean, tmp_path, values):
    """R10: a real model's ZIP that could pass the rules' time limit, or that sends no photo to the model."""
    folder = real_folder(clean, tmp_path, assets=stand_in_assets(tmp_path / "assets.json", adapter=False), config=values)
    report = check(folder, allow_fake=False)
    assert report.failed() == ["config"], report.problems
    assert any(key in problem.message for problem in report.problems for key in values), report.problems


def test_config_guards_accept_the_template_and_safe_overrides(clean, tmp_path):
    for name, values in (("default", {}), ("budget1000", {"time_budget_sec": 1000}), ("measured", {"use_measured_install": True}),
                         ("small", {"max_new_tokens": 40, "max_pixels": 64 * 32 * 32, "min_pixels": 16 * 32 * 32})):
        folder = real_folder(clean, tmp_path / name, assets=stand_in_assets(tmp_path / f"{name}.json", adapter=False), config=values)
        report = check(folder, allow_fake=False)
        assert report.ok, (name, report.problems)
    assert any("max_new_tokens" in warning for warning in report.warnings) and any("max_pixels" in warning for warning in report.warnings)


@pytest.mark.parametrize("code", [
    "import importlib\nimportlib.import_module(name='sklearn')\n",
    "from importlib import import_module as load\nload('sklearn')\n",
    "import importlib\nload = importlib.import_module\nload('sklearn')\n",
    "import importlib\ngetattr(importlib, 'import_module')('sklearn')\n",
    "import importlib\nimportlib.import_module('skl' + 'earn')\n",
    "import importlib\nimportlib.import_module('nraelks'[::-1])\n",
    "__import__(name='pandas')\n",
    "exec('import sklearn')\n",
    "import runpy\nrunpy.run_module(mod_name='sklearn')\n",
    "import pkgutil\npkgutil.resolve_name('sklearn.linear_model:LogisticRegression')\n",
    "import torch.this_module_does_not_exist\n",
    "from transformers import ThisClassDoesNotExist\n",
    "from transformers.models.qwen2_vl import no_such_submodule\n",
    "from PIL import NoSuchThing\n",
], ids=["keyword", "from-alias", "assigned-alias", "getattr", "concatenated", "reversed", "__import__-keyword", "exec",
        "run_module", "resolve_name", "image-package-submodule", "lazy-name-of-a-wheel", "wheel-submodule", "image-package-name"])
def test_imports_the_scoring_run_cannot_resolve(folder, code):
    """R8: literal dynamic imports, and submodules or names the installed versions do not have."""
    append(folder / "kw" / "rt" / "planted.py", code)
    report = check(folder)
    assert report.failed() == ["imports"] and "kw/rt/planted.py" in messages(report, "imports"), report.problems


def test_imports_the_installed_versions_have_pass(folder):
    append(folder / "kw" / "rt" / "planted.py",
           "import importlib.util\nimportlib.util.find_spec('sklearn')\n"              # a probe, not an import
           "from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, LogitsProcessor\n"
           "from PIL import Image, ImageOps, GifImagePlugin\nimport torch.nn.functional\nfrom peft import PeftModel\n"
           "def later():\n    import importlib\n    return importlib.import_module('kw.rt.' + 'codes')\n")
    report = check(folder)
    assert report.ok, report.problems


TOKEN = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYzAbCdEfGh"          # the shape of a token, not a real one


@pytest.mark.parametrize("relative, data", [
    ("notes.txt", "contact: someone@example.com\n".encode("utf-16")),
    ("notes.txt", "contact: someone@example.com\n".encode("utf-16-le")),
    ("notes.txt", "contact: someone@example.com\n".encode("utf-32")),
    ("blob.bin", b"\x00" * 64 + json.dumps({"hub_token": TOKEN}).encode() + b"\x00"),
    ("kw/rt/planted.py", f"X = 'hf_' '{TOKEN[3:]}'\n".encode()),
    ("kw/rt/planted.py", f"X = 'hf_' + '{TOKEN[3:]}'\n".encode()),
    ("kw/rt/planted.py", f"X = 'hf_\\\n{TOKEN[3:]}'\n".encode()),
    ("kw/rt/planted.py", ("X = '" + "".join(f"\\x{ord(char):02x}" for char in TOKEN) + "'\n").encode()),
    ("kw/rt/planted.py", f"X = '{TOKEN[::-1]}'[::-1]\n".encode()),
    ("kw/rt/planted.py", b"X = 'someone' + '@example.com'\n"),
    ("kw/rt/planted.py", b"X = '/Users/' + 'someone'\n"),
    ("notes.txt", f"token = hf_\\\n{TOKEN[3:]}\n".encode()),
    ("notes.txt", "~/Downloads/대회/run\n".encode()),
    ("notes.txt", b"/Volumes/MyDrive/run\n"),
    ("notes.txt", b"/private/var/folders/6s/abc/T/run\n"),
    ("meta.json", b'{"out": "/content/gdrive/MyDrive/run"}'),
    ("meta.json", b'{"out": "/mnt/c/Users/someone/run"}'),
], ids=["utf16-bom", "utf16-no-bom", "utf32-bom", "token-after-nul", "implicit-concatenation", "plus", "continuation",
        "hex-escapes", "reversed", "email-plus", "home-plus", "text-continuation", "tilde-downloads", "volumes",
        "var-folders", "colab-gdrive", "wsl-home"])
def test_secret_shapes_that_used_to_pass(folder, relative, data):
    """R9: personal data and credentials in the shapes the first version of the check did not read."""
    (folder / relative).write_bytes(data)
    report = check(folder)
    assert "secrets" in report.failed() and relative in messages(report, "secrets"), report.problems


def test_binary_files_are_searched_for_credentials_only(folder):
    """Random-looking bytes produce e-mail shapes by chance, so binary files are searched for credentials alone."""
    (folder / "weights.bin").write_bytes(b"\x00\x01x@y.zz\x00/Users/someone\x00" * 100)
    assert check(folder).ok


def test_scoring_image_tables():
    base = pack_zip.base_image()
    assert len(base) == 59 and base["torch"] == "2.11.0+cu128" and base["transformers"] == "4.52.4" and "scikit-learn" not in base
    assert pack_zip.import_names("Pillow") == ("PIL",) and pack_zip.import_names("PyYAML") == ("yaml", "_yaml")
    assert pack_zip.import_names("huggingface-hub") == ("huggingface_hub",) and pack_zip.import_names("nvidia-cudnn-cu12") == ("nvidia",)
    accepted = pack_zip.target_tags()

    def fits(name):
        return bool(pack_zip.parse_wheel_filename(name)[3] & accepted)

    for name in ("a-1-py3-none-any.whl", "a-1-py2.py3-none-any.whl", "a-1-cp312-cp312-manylinux_2_28_x86_64.whl",
                 "a-1-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl", "a-1-py3-none-manylinux_2_24_x86_64.whl",
                 "a-1-cp312-cp312-manylinux_2_39_x86_64.whl", "a-1-cp312-abi3-linux_x86_64.whl"):
        assert fits(name), name
    for name in ("a-1-cp311-cp311-manylinux_2_28_x86_64.whl", "a-1-cp313-cp313-manylinux_2_28_x86_64.whl",
                 "a-1-cp313-abi3-manylinux_2_28_x86_64.whl", "a-1-cp312-cp312-manylinux_2_40_x86_64.whl",
                 "a-1-cp312-cp312-musllinux_1_2_x86_64.whl", "a-1-cp312-cp312-manylinux_2_28_aarch64.whl",
                 "a-1-cp312-cp312-macosx_11_0_arm64.whl", "a-1-cp312-cp312-win_amd64.whl"):
        assert not fits(name), name


# ----------------------------------------------------------------------------------------------
# The command line, and the packed ZIP run the way the kit runs it (without the install step).

def run_tool(*arguments):
    return subprocess.run([PY, "-B", str(PACK), *arguments], capture_output=True, text=True, encoding="utf-8", cwd=REPO)


def test_command_line(tmp_path):
    out = tmp_path / "cli.zip"
    refused = run_tool("--name", "cli", "--out", str(out), "--fake-model", "echo-v1h")
    assert refused.returncode == 1 and "fake_model" in refused.stdout and not out.exists()
    assert (tmp_path / "cli" / "main.py").is_file()                   # the folder stays for inspection when a check fails

    made = run_tool("--name", "cli", "--out", str(out), "--fake-model", "echo-v1h", "--allow-fake")
    assert made.returncode == 0 and "모든 점검 통과" in made.stdout and out.is_file() and not (tmp_path / "cli").exists()
    assert sha256(out) in made.stdout

    assert run_tool("--check", str(out), "--allow-fake").returncode == 0
    strict = run_tool("--check", str(out))
    assert strict.returncode == 1 and "[실패] kw_config.json" in strict.stdout
    assert run_tool("--check", str(tmp_path / "nowhere.zip")).returncode == 1
    (tmp_path / "broken.zip").write_bytes(b"not a zip")
    assert run_tool("--check", str(tmp_path / "broken.zip")).returncode == 1
    assert run_tool("--name", "한글", "--out", str(tmp_path / "x.zip"), "--fake-model", "echo-v1h", "--allow-fake").returncode == 1
    assert run_tool("--name", "cli", "--out", str(tmp_path / "cli.tar"), "--fake-model", "echo-v1h", "--allow-fake").returncode == 1

    # A failed build removes the ZIP an earlier build left under the same name.
    assert out.is_file()
    assert run_tool("--name", "cli", "--out", str(out), "--fake-model", "echo-v1h").returncode == 1 and not out.exists()


@pytest.mark.skipif(not (KIT_SAMPLE_INPUT / "images").is_dir(), reason="키트 예시 사진이 없습니다")
def test_packed_zip_through_the_kit_steps(tmp_path):
    report = pack_zip.pack("fake", tmp_path / "fake.zip", allow_fake=True, fake_model="echo-v1h")
    assert report.ok
    zipcheck = pack_zip.kit_zipcheck()
    code, output, scratch = tmp_path / "code", tmp_path / "output", tmp_path / "scratch"
    for path in (code, output, scratch):
        path.mkdir()
    zipcheck.extract(tmp_path / "fake.zip", code)                     # the organiser's own entry checks and extraction
    assert zipcheck.manifest(code) == ("42", True)                    # "seed=42 lock=1"
    env = {key: value for key, value in os.environ.items() if not key.startswith("KW")}
    env.update(HOME=str(scratch), TMPDIR=str(scratch), KWATER_SEED="42", PYTHONHASHSEED="42")
    done = subprocess.run([PY, "main.py", "--input-dir", str(KIT_SAMPLE_INPUT), "--output-dir", str(output)],
                          cwd=code, env=env, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stdout + done.stderr
    assert sorted(path.name for path in output.iterdir()) == ["submission.jsonl"]
    verdict = kitcheck.run_kit_script(KIT_SAMPLE_INPUT, output)
    assert verdict.all_valid and verdict.total == 10, verdict.stdout
