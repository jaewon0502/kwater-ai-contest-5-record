"""big/exl3gen.py tune-file reader, hgemm pin, queue drop; big/assemble27.check_tune_cache (CPU only).

tests/fixtures/tune27/l4_P1.bin is the coop_autotune_v1.bin that big/tune_probe.py tuned live on a Colab L4
(session det27 P1, 11/30): 94 keys, launch grid widths 32, 48 and 58.
"""
import hashlib
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from big import exl3gen  # noqa: E402
from big import assemble27  # noqa: E402
from tools.assemble_submission import AssembleError  # noqa: E402

L4_FILE = ROOT / "tests" / "fixtures" / "tune27" / "l4_P1.bin"


def header(fmt=1, size=32):
    return b"EX3ATUNE" + struct.pack("<II", fmt, size)


def record(key, tag=3, block=512, grid=58, conc=1):
    return struct.pack("<QiiiiII", key, tag, block, grid, conc, 0, 0)


def test_live_l4_file_is_accepted_with_mixed_grid_widths():
    data = L4_FILE.read_bytes()
    recs = exl3gen.tune_file_records(data)
    assert len(recs) == 94
    assert sorted({r[2] for r in recs.values()}) == [32, 48, 58]
    assert exl3gen.tune_records(L4_FILE) == 94
    assert exl3gen.tune_grid_max(L4_FILE) == 58
    assert assemble27.check_tune_cache(L4_FILE) == hashlib.sha256(data).hexdigest()


def test_embedded_second_header_skips_only_16_bytes():
    # two processes appended their first record at once: [H][R1][H][R2][R3] (coop_autotune.cu:156-166)
    data = header() + record(1, grid=58) + header() + record(2, grid=48) + record(3, grid=32)
    recs = exl3gen.tune_file_records(data)
    assert set(recs) == {struct.pack("<Q", k) for k in (1, 2, 3)}
    assert sorted(r[2] for r in recs.values()) == [32, 48, 58]


def test_last_record_per_key_wins():
    data = header() + record(7, grid=58) + record(7, grid=40)
    assert list(exl3gen.tune_file_records(data).values())[0][2] == 40


@pytest.mark.parametrize("data", [b"", b"EX3ATUNE", header(fmt=2) + record(1), b"XXXXXXXX" + header()[8:] + record(1),
                                  header(size=16) + record(1)])
def test_files_the_library_ignores(data):
    assert not exl3gen.tune_file_records(data)


def test_check_tune_cache_rejects(tmp_path):
    cases = {"missing": None, "format2": header(fmt=2) + record(1), "empty": header(),
             "grid_too_wide": header() + record(1, grid=60), "zero_conc": header() + record(1, conc=0),
             "size48": header(size=48) + record(1) + bytes(16)}
    for name, data in cases.items():
        path = tmp_path / f"{name}.bin"
        if data is not None:
            path.write_bytes(data)
        with pytest.raises(AssembleError):
            assemble27.check_tune_cache(path)


@pytest.mark.parametrize("raw,pin,noted", [(None, "", False), ("", "", False), ("0", "0", False), ("1", "1", False),
                                           (0, "0", False), (1, "1", False), (False, "", True), (True, "", True),
                                           ("yes", "", True), (2, "", True)])
def test_hgemm_pin(raw, pin, noted):
    got, note = exl3gen.hgemm_pin(raw)
    assert got == pin and bool(note) == noted


def test_exl3_config_keys_known():
    for key in ("tune_cache", "tune_cache_sha256", "hgemm_f16acc"):
        assert key in exl3gen.DEFAULTS


class FakeJob:
    def __init__(self, cache, fail=False):
        self.cache, self.fail, self.freed = cache, fail, False
        cache.free_list.pop()                      # holds a recurrent state slot

    def deallocate_pages(self):                     # like Job.deallocate_pages: a no-op once freed
        if self.freed:
            return
        if self.fail:
            self.fail = False                       # fails once (inside clear_queue), frees on the retry
            raise RuntimeError("deallocate_pages failed")
        self.freed = True
        self.cache.free_list.append(0)


class FakeCache:
    def __init__(self, slots):
        self.free_list = [0] * slots


class FailingEngine:
    """clear_queue as in exllamav3 1.6.7 (generator.py:632-643): frees job by job, empties the lists only at the end."""
    def __init__(self, cache, jobs):
        self.active_jobs, self.pending_jobs, self.max_batch_size = jobs[:2], jobs[2:], 16

    def clear_queue(self):
        for job in self.active_jobs + self.pending_jobs:
            job.deallocate_pages()
        self.active_jobs.clear()
        self.pending_jobs.clear()

    def num_remaining_jobs(self):
        return len(self.active_jobs) + len(self.pending_jobs)


def _gen(slots=16, fail_index=0, n_jobs=3):
    gen = object.__new__(exl3gen.EXL3Generator)
    gen.cache = FakeCache(slots)
    jobs = [FakeJob(gen.cache, fail=(i == fail_index)) for i in range(n_jobs)]
    gen.generator, gen.notes = FailingEngine(gen.cache, jobs), []
    return gen, jobs


def test_drop_queue_frees_every_job_when_clear_queue_stops_early(capsys):
    gen, jobs = _gen()
    gen._drop_queue("test")
    assert gen.generator.num_remaining_jobs() == 0
    assert all(job.freed for job in jobs) and len(gen.cache.free_list) == 16
    assert gen.generator.max_batch_size == 16
    assert gen.notes and "clear_queue test" in gen.notes[0]
    assert "엔진 큐를 비우다 오류" in capsys.readouterr().out


def test_drop_queue_lowers_concurrency_when_a_slot_stays_held():
    gen, jobs = _gen()
    jobs[1].deallocate_pages = lambda: (_ for _ in ()).throw(RuntimeError("still failing"))
    gen._drop_queue("test")
    assert gen.generator.num_remaining_jobs() == 0
    assert len(gen.cache.free_list) == 15 and gen.generator.max_batch_size == 15


def test_drop_queue_without_notes_or_cache_does_not_raise():
    gen, jobs = _gen()
    del gen.notes, gen.cache
    gen._drop_queue("test")
    assert gen.generator.num_remaining_jobs() == 0


def test_unfilled_placeholders(tmp_path):
    (tmp_path / "README.md").write_text("결과: <<채울 것: 두 번 실행>>\n", encoding="utf-8")
    (tmp_path / "assets.json").write_text('{"revision": "ADAPTER_REVISION"}', encoding="utf-8")
    assert assemble27.unfilled_placeholders(tmp_path) == [("README.md", "<<채울 것"), ("assets.json", "ADAPTER_REVISION")]
    (tmp_path / "README.md").write_text("cat <<'EOF'\n", encoding="utf-8")
    (tmp_path / "assets.json").write_text('{"revision": "469c9b06"}', encoding="utf-8")
    assert assemble27.unfilled_placeholders(tmp_path) == []


def test_zip_requires_tune_cache(tmp_path, monkeypatch):
    out = tmp_path / "sub"
    out.mkdir()
    (out / "README.md").write_text("ok\n", encoding="utf-8")
    (out / "assets.json").write_text("{}", encoding="utf-8")
    report = {"out": str(out), "exl3_config": {"tune_cache": "", "tune_cache_sha256": ""}}
    monkeypatch.setattr(assemble27, "build", lambda *a, **k: report)
    base = ["--out", str(out), "--model-dir", "m", "--wheel-dir", "w", "--triton-cache-tar", "t",
            "--thresholds", str(tmp_path / "th.json"), "--zip", str(tmp_path / "x.zip")]
    (tmp_path / "th.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="커널 선택 파일"):
        assemble27.main(base)


def _zip_folder(tmp_path, assets_text, monkeypatch, tar_members=None):
    """A fake built folder that passes the placeholder and tune checks, for the --zip checks after them."""
    import io
    import tarfile
    out = tmp_path / "sub"
    out.mkdir()
    (out / "README.md").write_text("ok\n", encoding="utf-8")
    (out / "assets.json").write_text(assets_text, encoding="utf-8")
    (out / "coop_autotune_v1.bin").write_bytes(b"x")
    with tarfile.open(out / "triton_cache.tar", "w") as tar:
        for name, data in (tar_members or {}).items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    report = {"out": str(out), "exl3_config": {"tune_cache": "coop_autotune_v1.bin", "tune_cache_sha256": "ab"}}
    monkeypatch.setattr(assemble27, "build", lambda *a, **k: report)
    (tmp_path / "th.json").write_text("{}", encoding="utf-8")
    return out, ["--out", str(out), "--model-dir", "m", "--wheel-dir", "w", "--triton-cache-tar", "t",
                 "--thresholds", str(tmp_path / "th.json"), "--zip", str(tmp_path / "x.zip")]


def test_shipped_hashes_match_the_folder(tmp_path):
    (tmp_path / "laws.jsonl").write_bytes(b"law\n")
    good = hashlib.sha256(b"law\n").hexdigest()
    (tmp_path / "assets.json").write_text(
        f'{{"a": "제출물 laws.jsonl sha256:{good}", "b": "릴리스 휠 sha256:{"0" * 64} (not in the folder)"}}',
        encoding="utf-8")
    assert assemble27.check_shipped_hashes(tmp_path) == 1          # only the "제출물" one is checked
    (tmp_path / "assets.json").write_text(
        f'{{"a": "제출물 laws.jsonl sha256:{"1" * 64}", "b": "제출물 model/x.safetensors sha256:{good}"}}',
        encoding="utf-8")
    with pytest.raises(AssembleError) as exc:
        assemble27.check_shipped_hashes(tmp_path)
    assert "laws.jsonl: sha256 differs" in str(exc.value) and "model/x.safetensors: not in the folder" in str(exc.value)


def test_zip_refuses_a_hash_that_does_not_match(tmp_path, monkeypatch):
    out, argv = _zip_folder(tmp_path, f'{{"a": "제출물 caselib.json sha256:{"2" * 64}"}}', monkeypatch)
    (out / "caselib.json").write_bytes(b"{}")
    with pytest.raises(SystemExit, match="caselib.json: sha256 differs"):
        assemble27.main(argv)


def test_triton_tar_report_against_the_manifest(tmp_path):
    import io
    import json
    import tarfile
    members = {"./K1/a.cubin": b"a", "./K1/a.json": b"j", "./K2/launcher.so": b"s"}
    tar_path = tmp_path / "t.tar"
    with tarfile.open(tar_path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"members": {"K1/a.cubin": sha(b"a"), "K1/a.json": sha(b"old"),
                                                "K3/gone.cubin": sha(b"g")}}), encoding="utf-8")
    r = assemble27.triton_tar_report(tar_path, manifest)
    assert r["n_files"] == 3 and r["by_extension"] == {"cubin": 1, "json": 1, "so": 1}
    assert r["tar_sha256"] == sha(tar_path.read_bytes())
    assert r["vs_first_zip"] == {"same": 1, "changed": ["K1/a.json"], "missing": ["K3/gone.cubin"],
                                 "added": ["K2/launcher.so"]}
    assert "vs_first_zip" not in assemble27.triton_tar_report(tar_path, tmp_path / "none.json")


def test_real_manifest_matches_the_first_zip_tar():
    tar_path = ROOT / "dist" / "zip27" / "submission" / "triton_cache.tar"
    if not (tar_path.is_file() and assemble27.TRITON_MANIFEST.is_file()):
        pytest.skip("first ZIP folder or manifest not here")
    r = assemble27.triton_tar_report(tar_path)
    assert r["n_files"] == 744 and r["vs_first_zip"]["same"] == 744
    assert not (r["vs_first_zip"]["changed"] or r["vs_first_zip"]["missing"] or r["vs_first_zip"]["added"])


def test_zip_refuses_a_triton_cache_missing_first_zip_files(tmp_path, monkeypatch, capsys):
    import json
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"members": {"K1/a.cubin": hashlib.sha256(b"a").hexdigest(),
                                                "K9/b.cubin": hashlib.sha256(b"b").hexdigest()}}), encoding="utf-8")
    monkeypatch.setattr(assemble27, "TRITON_MANIFEST", manifest)
    _, argv = _zip_folder(tmp_path, "{}", monkeypatch, tar_members={"./K1/a.cubin": b"a"})
    with pytest.raises(SystemExit, match="첫 ZIP 의 파일 1개가 없습니다"):
        assemble27.main(argv)
    assert '"missing": 1' in capsys.readouterr().out
