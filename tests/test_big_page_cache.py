"""big/page_cache27.py: residency through mincore (Linux and macOS), and the refusal to evict where it cannot."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from big import page_cache27 as pc  # noqa: E402

needs_mincore = pytest.mark.skipif(pc._libc() is None, reason="no mincore here")


@needs_mincore
def test_a_file_just_written_and_read_is_resident(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(os.urandom(3 * pc.PAGE + 100))
    f.read_bytes()
    got = pc.report([tmp_path])
    assert got["supported"] and got["files"] == 1 and got["bytes"] == 3 * pc.PAGE + 100
    assert got["resident_fraction"] > 0.9 and got["unknown_files"] == 0


@needs_mincore
def test_empty_files_and_nested_folders(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "e.txt").write_text("")
    (tmp_path / "x.txt").write_text("x" * 10)
    got = pc.report([tmp_path])
    assert got["files"] == 2 and got["bytes"] == 10


def test_evict_refuses_without_linux(tmp_path, monkeypatch):
    monkeypatch.setattr(pc.sys, "platform", "darwin")
    assert pc.evict([tmp_path]) == {"supported": False, "reason": "platform darwin"}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")
def test_evict_on_linux(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(os.urandom(64 * pc.PAGE))
    got = pc.evict([tmp_path])
    assert got["supported"] and "evicted" in got


def test_cli_writes_json(tmp_path):
    (tmp_path / "a").write_text("abc")
    out = tmp_path / "r.json"
    assert pc.main(["report", str(tmp_path / "a"), "--json", str(out)]) == 0
    assert "supported" in json.loads(out.read_text())


def test_unknown_residency_is_never_called_evicted(tmp_path, monkeypatch):
    f = tmp_path / "a.bin"
    f.write_bytes(b"x" * 10000)
    got = pc.summarize([f], {f: None})
    assert got["resident_fraction"] is None and got["unknown_files"] == 1
    monkeypatch.setattr(pc.sys, "platform", "linux")
    monkeypatch.setattr(pc.os, "posix_fadvise", lambda *a: None, raising=False)
    monkeypatch.setattr(pc.os, "POSIX_FADV_DONTNEED", 4, raising=False)
    monkeypatch.setattr(pc, "report", lambda roots: {**pc.summarize([f], {f: None}), "supported": True})
    assert pc.evict([tmp_path])["evicted"] is False
