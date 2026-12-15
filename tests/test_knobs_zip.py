"""knobs.json slot in the ZIP (big/knobs_zip.py), the in-place swap (tools/swap_knobs.py) and pack_zip's knobs checks.

Small fake folders are zipped with the real writer (pack_zip.write_zip). A swapped ZIP must equal a fresh pack of the
same folder with the new knobs, byte for byte; every refusal leaves no output. The zip64 path runs through the real
writer with zipfile's zip64 threshold lowered (so offsets and sizes go to zip64 extras at a few KB), and once with a
real entry past 2^31 bytes (marked slow).

    .venv/bin/python -m pytest tests/test_knobs_zip.py -q
"""
import hashlib
import json
import shutil
import struct
import sys
import warnings
import zipfile
from pathlib import Path

import pytest

from big import knobs, knobs_zip
from kw.paths import BASELINE_DIR, LAWS_JSONL, REPO

sys.path.insert(0, str(REPO / "tools"))
import pack_zip  # noqa: E402
import swap_knobs  # noqa: E402

CODES = knobs_zip.header_codes({})
ON = {"kw": {"header_thresholds": {c: 0.45 for c in CODES}},
      "members": [{"name": "b0", "adapter_dir": "adapter_b0", "max_pixels": 393216, "weight": 1.0}],
      "knn": {"corpus": "knn/corpus.npz", "tower": "knn/siglip2"},
      "blend": {"members": 0.7, "knn": 0.3},
      "thresholds_single": {c: 0.5 for c in CODES}}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_folder(root, data=None, filler=0):
    """A small submission-shaped folder with the files ON names, and its knobs.json slot."""
    root = Path(root)
    root.mkdir(parents=True)
    (root / "main.py").write_text("print('fake')\n", encoding="utf-8")
    (root / "README.md").write_text("# fake\n", encoding="utf-8")
    (root / "assets.json").write_text(json.dumps({"assets": []}) + "\n", encoding="utf-8")
    (root / "kw_config.json").write_text(json.dumps({"header_thresholds": {c: 0.5 for c in CODES}}) + "\n", encoding="utf-8")
    (root / "adapter_b0").mkdir()
    (root / "adapter_b0" / "adapter_config.json").write_text("{}\n", encoding="utf-8")
    (root / "adapter_b0" / "adapter_model.safetensors").write_bytes(b"\0" * 16)
    (root / "knn" / "siglip2").mkdir(parents=True)
    (root / "knn" / "siglip2" / "config.json").write_text("{}\n", encoding="utf-8")
    (root / "knn" / "siglip2" / "model.safetensors").write_bytes(b"\0" * 16)
    (root / "knn" / "corpus.npz").write_bytes(bytes(range(256)) * 4)
    (root / "cls").mkdir()
    (root / "cls" / "manifest.json").write_text("{}\n", encoding="utf-8")
    if filler:
        (root / "big.bin").write_bytes((bytes(range(251)) * (filler // 251 + 1))[:filler])
    knobs_zip.install(root, data)
    return root


def build_zip(tmp_path, tag, data=None, filler=0):
    folder = make_folder(tmp_path / f"folder_{tag}", data, filler)
    target = tmp_path / f"{tag}.zip"
    pack_zip.write_zip(folder, target)
    return target


def slot_of(path):
    with open(path, "rb") as fh:
        return knobs_zip.locate_slot(fh)


def crcs(path):
    """(local CRC, central CRC) of knobs.json, read from the raw bytes."""
    slot = slot_of(path)
    with open(path, "rb") as fh:
        fh.seek(slot.header + knobs_zip.LOCAL_CRC)
        local = struct.unpack("<I", fh.read(4))[0]
        fh.seek(slot.entry.pos + knobs_zip.CD_CRC)
        central = struct.unpack("<I", fh.read(4))[0]
    return local, central


def write_json(path, data):
    Path(path).write_text(json.dumps(data), encoding="utf-8")
    return path


# ----------------------------------------------------------------------------------------------
# The slot in the folder (assembly).

def test_install_writes_the_off_slot(tmp_path):
    folder = make_folder(tmp_path / "f")
    raw = (folder / "knobs.json").read_bytes()
    assert raw == knobs.encode({}) and len(raw) == knobs.SLOT and raw.startswith(b"{} ") and raw.endswith(b" \n")
    assert knobs.load(folder, codes=CODES) == ({}, [])
    assert knobs_zip.slot_form(raw) == {}


def test_install_on_reads_back_as_validated(tmp_path):
    folder = make_folder(tmp_path / "f", ON)
    loaded, notes = knobs.load(folder, codes=CODES)
    assert notes == [] and loaded == knobs.validate(ON, root=folder, codes=CODES) and loaded["blend"]["knn"] == 0.3
    assert knobs_zip.paths_named(loaded) == ["adapter_b0", "knn/corpus.npz", "knn/siglip2"]


@pytest.mark.parametrize("data, word", [
    ({"plan": {"sec_hdr": {str(65536 + i): 1.0 for i in range(1000)}}}, "slot holds"),
    ({"bogus": 1}, "unknown keys"),
    (dict(ON, members=[dict(ON["members"][0], adapter_dir="adapter_zz")]), "not in the submission folder"),
    (dict(ON, thresholds_single={"C1": 0.5}), "header codes"),
])
def test_install_refuses_and_writes_nothing(tmp_path, data, word):
    with pytest.raises(knobs.KnobError, match=word):
        make_folder(tmp_path / "f", data)
    assert not (tmp_path / "f" / "knobs.json").exists()


def test_assemble27_install_knobs_and_cli_flag(tmp_path):
    from big import assemble27
    from tools import assemble_submission as asm
    folder = make_folder(tmp_path / "f")
    summary = assemble27.install_knobs(folder, ON)
    assert summary["on"] and summary["bytes"] == knobs.SLOT and summary["paths"][0] == "adapter_b0"
    assert (folder / "knobs.json").read_bytes() == knobs.encode(ON)
    with pytest.raises(asm.AssembleError, match="knobs.json: unknown keys"):
        assemble27.install_knobs(folder, {"bogus": 1})
    thresholds = write_json(tmp_path / "t.json", {c: 0.5 for c in CODES})
    with pytest.raises(SystemExit, match="--knobs"):
        assemble27.main(["--out", str(tmp_path / "o"), "--model-dir", str(tmp_path), "--wheel-dir", str(tmp_path),
                         "--triton-cache-tar", str(tmp_path / "x.tar"), "--thresholds", str(thresholds),
                         "--knobs", str(tmp_path / "missing.json")])


def test_slot_form_refuses_what_encode_would_not_write():
    assert knobs_zip.slot_form(knobs.encode(ON)) == ON
    pretty = json.dumps(ON, indent=1).encode("ascii")
    with pytest.raises(knobs.KnobError, match="slot form"):
        knobs_zip.slot_form(pretty + b" " * (knobs.SLOT - 1 - len(pretty)) + b"\n")
    with pytest.raises(knobs.KnobError, match="bytes"):
        knobs_zip.slot_form(knobs.encode({})[:-1])
    with pytest.raises(knobs.KnobError, match="ASCII"):
        knobs_zip.slot_form(b"\xff" + knobs.encode({})[1:])
    with pytest.raises(knobs.KnobError, match="JSON object"):
        knobs_zip.slot_form(b"[]" + knobs.encode({})[2:])


# ----------------------------------------------------------------------------------------------
# The swap.

def test_swap_equals_a_fresh_pack_with_the_new_knobs(tmp_path):
    source = build_zip(tmp_path, "a", {}, filler=5000)
    before = sha256(source)
    out = tmp_path / "b_swapped.zip"
    info = swap_knobs.swap(source, ON, out)
    fresh = build_zip(tmp_path, "b_fresh", ON, filler=5000)
    assert out.read_bytes() == fresh.read_bytes()
    assert sha256(source) == before                                     # the source is only read
    crc = knobs_zip.crc32(knobs.encode(ON))
    assert crcs(out) == (crc, crc) and crcs(source)[0] == crcs(source)[1] == knobs_zip.crc32(knobs.encode({}))
    side = json.loads(swap_knobs.sidecar_path(out).read_text(encoding="utf-8"))
    assert side == info and side["sha256"] == sha256(out) and side["bytes"] == out.stat().st_size
    assert side["old_crc32"] == f"{knobs_zip.crc32(knobs.encode({})):08x}" and side["new_crc32"] == f"{crc:08x}"
    assert side["old_knobs"] == {} and side["new_knobs"] == ON and side["on"] and side["cloned"] is (sys.platform == "darwin")
    assert not Path(str(out) + ".partial").exists()
    assert knobs_zip.raw_problems(out) == []
    with zipfile.ZipFile(out) as archive:
        assert archive.testzip() is None and archive.read("knobs.json") == knobs.encode(ON)
    # and back again: off restores the source bytes
    back = tmp_path / "c_back.zip"
    swap_knobs.swap(out, {}, back)
    assert sha256(back) == before


def test_swap_command_line(tmp_path, capsys):
    source = build_zip(tmp_path, "a")
    out = tmp_path / "b.zip"
    assert swap_knobs.main(["--zip", str(source), "--knobs", str(write_json(tmp_path / "k.json", ON)), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[0])["on"] is True
    assert swap_knobs.main(["--zip", str(source), "--knobs", str(tmp_path / "k.json"), "--out", str(out)]) == 1
    assert "이미 있습니다" in capsys.readouterr().out
    assert swap_knobs.main(["--zip", str(source), "--knobs", str(tmp_path / "k.json"), "--out", str(out), "--force"]) == 0


def _duplicate_slot(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                                  # zipfile warns about the duplicate name
        with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr(zipfile.ZipInfo("knobs.json", date_time=pack_zip.ZIP_TIME), knobs.encode({}))


def _compressed_slot(path):
    folder = path.parent / "folder_a"
    path.unlink()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in pack_zip.FolderTree(folder).names:
            archive.write(folder / name, name,
                          compress_type=zipfile.ZIP_DEFLATED if name == "knobs.json" else zipfile.ZIP_STORED)


def _no_slot(path):
    folder = path.parent / "folder_a"
    (folder / "knobs.json").unlink()
    pack_zip.write_zip(folder, path)


@pytest.mark.parametrize("data, damage, word", [
    ({"plan": {"sec_hdr": {str(65536 + i): 1.0 for i in range(1000)}}}, None, "slot holds"),
    ({"bogus": 1}, None, "unknown keys"),
    (dict(ON, knn={"corpus": "knn/missing.npz", "tower": "knn/siglip2"}), None, "not in the submission folder"),
    ([1, 2], None, "JSON 객체"),
    ({}, _duplicate_slot, "repeated entry names"),
    ({}, _compressed_slot, "compressed"),
    ({}, _no_slot, "no knobs.json slot"),
], ids=["too_long", "unknown_key", "path_missing", "not_object", "duplicate_names", "compressed_slot", "old_zip"])
def test_swap_refusals_leave_nothing(tmp_path, data, damage, word):
    source = build_zip(tmp_path, "a")
    if damage:
        damage(source)
    before = sha256(source)
    out = tmp_path / "b.zip"
    with pytest.raises(swap_knobs.SwapError, match=word):
        swap_knobs.swap(source, data, out)
    assert not out.exists() and not Path(str(out) + ".partial").exists() and not swap_knobs.sidecar_path(out).exists()
    assert sha256(source) == before


def test_swap_refuses_its_own_source_and_bad_names(tmp_path):
    source = build_zip(tmp_path, "a")
    with pytest.raises(swap_knobs.SwapError, match="원본과 같습니다"):
        swap_knobs.swap(source, {}, source, force=True)
    with pytest.raises(swap_knobs.SwapError, match="파일 이름"):
        swap_knobs.swap(source, {}, tmp_path / "새.zip")


# ----------------------------------------------------------------------------------------------
# Raw consistency: what testzip cannot see.

def _cd_only_crc_change(path, payload):
    """A half-done swap: the new data and the central directory's CRC, the local header left with the old CRC."""
    slot = slot_of(path)
    with open(path, "r+b") as fh:
        fh.seek(slot.data)
        fh.write(payload)
        fh.seek(slot.entry.pos + knobs_zip.CD_CRC)
        fh.write(struct.pack("<I", knobs_zip.crc32(payload)))


def test_cd_only_crc_change_passes_zipfile_but_not_pack_zip(tmp_path):
    path = build_zip(tmp_path, "a")
    _cd_only_crc_change(path, knobs.encode(ON))
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None and archive.read("knobs.json") == knobs.encode(ON)   # Python is satisfied
    problems = knobs_zip.raw_problems(path)
    assert [where for where, _ in problems] == ["knobs.json"] and "CRC" in problems[0][1]
    report = pack_zip.Report(str(path))
    report.notes["archive"] = ""
    pack_zip.check_knobs_archive(path, report)
    assert report.failed() == ["archive", "knobs"]
    with pytest.raises(swap_knobs.SwapError, match="local CRC"):
        swap_knobs.swap(path, {}, tmp_path / "b.zip")


def test_local_only_crc_change_fails_both(tmp_path):
    path = build_zip(tmp_path, "a")
    slot = slot_of(path)
    payload = knobs.encode(ON)
    with open(path, "r+b") as fh:
        fh.seek(slot.data)
        fh.write(payload)
        fh.seek(slot.header + knobs_zip.LOCAL_CRC)
        fh.write(struct.pack("<I", knobs_zip.crc32(payload)))
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() == "knobs.json"
    assert any("CRC" in message for _, message in knobs_zip.raw_problems(path))


def test_orphaned_bytes_are_seen(tmp_path):
    """The rejected append design leaves an old copy no central-directory entry owns: raw_problems names it."""
    path = build_zip(tmp_path, "a")
    raw = path.read_bytes()
    with open(path, "rb") as fh:
        directory = knobs_zip.read_directory(fh)
    drop = next(e for e in directory.entries if e.text == "cls/manifest.json")
    kept = [raw[e.pos:e.pos + e.length] for e in directory.entries if e is not drop]
    cd = b"".join(kept)
    eocd = struct.pack("<IHHHHIIH", knobs_zip.EOCD_SIG, 0, 0, len(kept), len(kept), len(cd), directory.cd_off, 0)
    path.write_bytes(raw[:directory.cd_off] + cd + eocd)
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None and "cls/manifest.json" not in archive.namelist()
    problems = knobs_zip.raw_problems(path)
    assert len(problems) == 1 and "unowned bytes" in problems[0][1]


def test_write_zip_output_is_consistent_without_a_slot_too(tmp_path):
    path = build_zip(tmp_path, "a", filler=3000)
    assert knobs_zip.raw_problems(path) == []


# ----------------------------------------------------------------------------------------------
# zip64.

def test_zip64_records_from_the_real_writer(tmp_path, monkeypatch):
    """zipfile with its zip64 threshold at 9000 bytes writes what it writes past 2^31 - 1: a zip64 end record and
    locator, the slot's local-header offset in a central zip64 extra, and zip64 sizes for big.bin (local and
    central). The swap then runs against those records with the threshold restored."""
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 9000)
    source = build_zip(tmp_path, "a", {}, filler=20000)
    fresh = build_zip(tmp_path, "b_fresh", ON, filler=20000)
    monkeypatch.undo()
    raw = source.read_bytes()
    slot = slot_of(source)
    assert slot.directory.zip64 and slot.header > 9000
    assert struct.unpack_from("<I", raw, slot.entry.pos + 42)[0] == knobs_zip.U32_MAX       # offset only in the extra
    assert struct.unpack_from("<I", raw, len(raw) - 42)[0] == knobs_zip.LOC64_SIG          # zip64 locator before the EOCD
    with open(source, "rb") as fh:
        big = next(e for e in knobs_zip.read_directory(fh).entries if e.text == "big.bin")
        local = knobs_zip.read_local(fh, big.offset)
    assert (local.raw_usize, local.usize, big.usize) == (knobs_zip.U32_MAX, 20000, 20000)
    assert knobs_zip.raw_problems(source) == []
    out = tmp_path / "b_swapped.zip"
    info = swap_knobs.swap(source, ON, out)
    assert info["slot"]["zip64"] and out.read_bytes() == fresh.read_bytes()
    crc = knobs_zip.crc32(knobs.encode(ON))
    assert crcs(out) == (crc, crc)


def _zip64_eocd_saturated_without_locator(raw):
    return raw[:-22 + 16] + struct.pack("<I", knobs_zip.U32_MAX) + raw[-2:]


def _comment(raw):
    return raw[:-2] + struct.pack("<H", 3) + b"abc"


def _offset_saturated_without_extra(raw):
    with open_bytes(raw) as fh:
        first = knobs_zip.read_directory(fh).entries[0]
    return raw[:first.pos + 42] + struct.pack("<I", knobs_zip.U32_MAX) + raw[first.pos + 46:]


def _locator_to_nowhere(raw):
    eocd = raw[-22:]
    locator = struct.pack("<IIQI", knobs_zip.LOC64_SIG, 0, 0, 1)        # points at offset 0, a local header
    return raw[:-22] + locator + eocd


def open_bytes(raw):
    import io
    return io.BytesIO(raw)


@pytest.mark.parametrize("craft, word", [
    (_zip64_eocd_saturated_without_locator, "no zip64 locator"),
    (_comment, "comment"),
    (_offset_saturated_without_extra, "without a zip64 extra"),
    (_locator_to_nowhere, "zip64"),
])
def test_directory_parser_refuses_crafted_records(tmp_path, craft, word):
    raw = build_zip(tmp_path, "a").read_bytes()
    with pytest.raises(knobs_zip.ZipFormatError, match=word):
        knobs_zip.read_directory(open_bytes(craft(raw)))


def test_zip64_extra_field_order():
    """The central zip64 extra holds only the saturated fields, in the order usize, csize, offset, disk."""
    name = b"knobs.json"
    extra = struct.pack("<HHQ", 1, 8, 5_000_000_000)                          # only the offset is saturated
    entry = struct.pack("<IHHHHHHIIIHHHHHII", knobs_zip.CD_SIG, 45, 45, 0, 0, 0, 0x5C21, 7, knobs.SLOT, knobs.SLOT,
                        len(name), len(extra), 0, 0, 0, 0o100644 << 16, knobs_zip.U32_MAX) + name + extra
    cd_off = 5_000_000_100
    z64 = struct.pack("<IQHHIIQQQQ", knobs_zip.EOCD64_SIG, 44, 45, 45, 0, 0, 1, 1, len(entry), cd_off)
    loc = struct.pack("<IIQI", knobs_zip.LOC64_SIG, 0, cd_off + len(entry), 1)
    eocd = struct.pack("<IHHHHIIH", knobs_zip.EOCD_SIG, 0, 0, 1, 1, len(entry), knobs_zip.U32_MAX, 0)

    class Sparse:
        """A file of cd_off zero bytes followed by the records, without the zeros in memory."""
        tail = entry + z64 + loc + eocd

        def __init__(self):
            self.pos = 0

        def seek(self, pos, whence=0):
            self.pos = cd_off + len(self.tail) + pos if whence == 2 else pos

        def tell(self):
            return self.pos

        def read(self, n):
            end = min(self.pos + n, cd_off + len(self.tail))
            zeros = max(0, min(end, cd_off) - self.pos)
            data = b"\0" * zeros + self.tail[max(self.pos + zeros - cd_off, 0):max(end - cd_off, 0)]
            self.pos += len(data)
            return data

    directory = knobs_zip.read_directory(Sparse())
    assert directory.zip64 and directory.cd_off == cd_off and directory.end == cd_off + len(entry)
    (e,) = directory.entries
    assert (e.text, e.offset, e.usize, e.csize, e.crc) == ("knobs.json", 5_000_000_000, knobs.SLOT, knobs.SLOT, 7)


@pytest.mark.slow
def test_zip64_with_a_real_entry_past_2_gib(tmp_path):
    """A 2.2 GB sparse big.bin before the slot: the real writer puts the slot's local header past 2^31 - 1."""
    if shutil.disk_usage(tmp_path).free < 12 * 10 ** 9:
        pytest.skip("needs about 7 GB free")
    size = 2_200_000_000
    source, fresh, out = tmp_path / "a.zip", tmp_path / "b_fresh.zip", tmp_path / "b_swapped.zip"
    try:
        for tag, data in (("a", {}), ("b_fresh", ON)):
            folder = make_folder(tmp_path / f"folder_{tag}", data)
            with open(folder / "big.bin", "wb") as handle:
                handle.truncate(size)                                        # sparse source; the ZIP holds real zeros
            pack_zip.write_zip(folder, tmp_path / f"{tag}.zip")
            shutil.rmtree(folder)
        slot = slot_of(source)
        assert slot.header > 2 ** 31 - 1 and slot.directory.zip64
        with open(source, "rb") as fh:
            fh.seek(slot.entry.pos + 42)
            raw_offset = struct.unpack("<I", fh.read(4))[0]
        assert raw_offset == knobs_zip.U32_MAX                                 # the offset sits in the zip64 extra
        assert knobs_zip.raw_problems(source) == []
        info = swap_knobs.swap(source, ON, out)
        assert info["slot"]["local_header"] > 2 ** 31 - 1
        assert info["sha256"] == pack_zip.file_sha256(fresh) == pack_zip.file_sha256(out)
        crc = knobs_zip.crc32(knobs.encode(ON))
        assert crcs(out) == (crc, crc)
    finally:
        for path in (source, fresh, out):
            path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------------------------
# pack_zip's knobs checks on both views (folder and ZIP), without the rest of the submission checks.

def knobs_report(folder, view):
    if view == "folder":
        tree = pack_zip.FolderTree(folder)
    else:
        target = folder.parent / "view.zip"
        pack_zip.write_zip(folder, target)
        tree = pack_zip.ZipTree(target)
    report = pack_zip.Report(tree.label)
    pack_zip.check_knobs(tree, report)
    return report


def plant(folder, raw):
    (folder / "knobs.json").write_bytes(raw)
    return folder


@pytest.mark.parametrize("view", ["folder", "zip"])
@pytest.mark.parametrize("raw, where, word", [
    (knobs.encode({}), None, "꺼짐"),
    (knobs.encode(ON), None, "켜짐"),
    (json.dumps(ON, indent=1).encode() + b" " * (knobs.SLOT - 1 - len(json.dumps(ON, indent=1))) + b"\n", "knobs.json", "자리 형식"),
    (knobs.encode({})[:-1], "knobs.json", "자리 형식"),
    (knobs.encode({"bogus": 1}), "knobs.json", "unknown keys"),
    (knobs.encode(dict(ON, classifier={"manifest": "cls/none.json"}, blend={"members": 0.7, "knn": 0.2, "classifier": 0.1})),
     "knobs.json", "not in the submission folder"),
    (knobs.encode({"kw": {"hard_stop_grace_sec": 400}}), "knobs.json kw + kw_config.json", "E04"),
    (knobs.encode({"kw": {"max_new_tokens": 8}}), "knobs.json kw + kw_config.json", "max_new_tokens"),
    (knobs.encode({"kw": {"text_mode": "bogus"}}), "knobs.json kw + kw_config.json", "text_mode"),
], ids=["off", "on", "pretty", "short", "unknown", "path", "grace", "tokens", "text_mode"])
def test_pack_zip_knobs_checks(tmp_path, view, raw, where, word):
    report = knobs_report(plant(make_folder(tmp_path / "f"), raw), view)
    if where is None:
        assert report.ok and word in report.notes["knobs"]
    else:
        assert report.failed() == ["knobs"] and report.problems[0].where == where
        assert word in report.problems[0].message


def test_pack_zip_refuses_a_hash_of_the_slot_in_assets(tmp_path):
    folder = make_folder(tmp_path / "f")
    (folder / "assets.json").write_text(json.dumps({"assets": [{"revision": "제출물 knobs.json sha256:" + "a" * 64}]},
                                                   ensure_ascii=False), encoding="utf-8")
    report = knobs_report(folder, "folder")
    assert [(p.check, p.where) for p in report.problems] == [("knobs", "assets.json")]


def test_effective_values_keep_field_types():
    assert knobs_zip.effective_values({"batch_size": 50}, {"kw": {"outcome_min_prob": 1, "batch_size": 8}}) == \
        {"batch_size": 8, "outcome_min_prob": 1.0}
    assert type(knobs_zip.effective_values({}, {"kw": {"outcome_min_prob": 1}})["outcome_min_prob"]) is float


# ----------------------------------------------------------------------------------------------
# The whole pack_zip check on a fake-model submission (needs the organiser baseline's wheelhouse, as test_pack_zip).

needs_baseline = pytest.mark.skipif(not (BASELINE_DIR / "wheelhouse").is_dir(), reason="운영사 베이스라인의 wheelhouse 가 없습니다")


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    root = tmp_path_factory.mktemp("knobs_full")
    with open(LAWS_JSONL, encoding="utf-8") as handle:
        (root / "laws_head.jsonl").write_text("".join(line for _, line in zip(range(20), handle)), encoding="utf-8")
    pack_zip.assemble_submission.assemble(root / "clean", fake_model="echo-v1h", laws=root / "laws_head.jsonl")
    return root / "clean"


@needs_baseline
def test_full_check_of_a_zip_without_slot_is_unchanged(clean, tmp_path):
    path = tmp_path / "old.zip"
    pack_zip.write_zip(clean, path)
    report = pack_zip.check_zip(path, allow_fake=True)
    assert report.ok and "knobs" not in report.notes
    assert report.notes["archive"] == f"항목 {report.facts['entries']}개의 CRC 확인"
    required = pack_zip.check_zip(path, allow_fake=True, require_knobs=True)
    assert set(required.failed()) == {"knobs"}


@needs_baseline
def test_full_check_and_full_swap_of_a_zip_with_slot(clean, tmp_path):
    folder = tmp_path / "sub"
    shutil.copytree(clean, folder)
    knobs_zip.install(folder, {})
    source = tmp_path / "fake.zip"
    pack_zip.write_zip(folder, source)
    report = pack_zip.check_zip(source, allow_fake=True, require_knobs=True)
    assert report.ok, [(p.check, p.where, p.message) for p in report.problems]
    assert "꺼짐" in report.notes["knobs"] and report.notes["archive"].endswith("대조")
    new = {"max3_rank": "margin", "kw": {"batch_size": 8}}
    out = tmp_path / "fake_on.zip"
    info = swap_knobs.swap(source, new, out, check_full=True, allow_fake=True)
    assert info["check_full"] and info["sha256"] == pack_zip.file_sha256(out)
    knobs_zip.install(folder, new)
    fresh = tmp_path / "fresh.zip"
    pack_zip.write_zip(folder, fresh)
    assert out.read_bytes() == fresh.read_bytes()
    _cd_only_crc_change(out, knobs.encode({}))
    broken = pack_zip.check_zip(out, allow_fake=True)
    assert set(broken.failed()) == {"archive", "knobs"}
    assert pack_zip.main(["--check", str(out), "--allow-fake"]) == 1
    assert pack_zip.main(["--check", str(fresh), "--allow-fake", "--require-knobs"]) == 0


# ----------------------------------------------------------------------------------------------
# Review fixes (12/02)

def test_paths_are_compared_case_for_case_even_on_a_case_insensitive_disk(tmp_path):
    folder = make_folder(tmp_path / "f")
    names = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    for member_dir, corpus, tower in (("Adapter_B0", "knn/corpus.npz", "knn/siglip2"),
                                      ("adapter_b0", "knn/Corpus.npz", "knn/siglip2"),
                                      ("adapter_b0", "knn/corpus.npz", "KNN/siglip2")):
        data = dict(ON, members=[dict(ON["members"][0], adapter_dir=member_dir)],
                    knn={"corpus": corpus, "tower": tower})
        with pytest.raises(knobs.KnobError, match="case for case"):
            knobs_zip.validate_names(data, names, CODES)
        with pytest.raises(knobs.KnobError, match="case for case"):
            knobs_zip.validate_folder(data, folder)
    for bad in (".", "./adapter_b0", "adapter_b0/", "adapter_b0//x", "adapter_b0\\x"):
        with pytest.raises(knobs.KnobError, match="relative path"):
            knobs.validate(dict(ON, members=[dict(ON["members"][0], adapter_dir=bad)]), root=folder, codes=CODES)
    assert knobs_zip.validate_names(ON, names, CODES)["members"][0]["adapter_dir"] == "adapter_b0"


def test_vision_dtype_knob_and_float_fields():
    base = {k: v for k, v in ON.items()}
    on = knobs.validate(dict(base, knn=dict(ON["knn"], dtype="float32")))
    assert on["knn"]["dtype"] == "float32" and "dtype" not in knobs.validate(ON)["knn"]
    with pytest.raises(knobs.KnobError, match="knn.dtype"):
        knobs.validate(dict(base, knn=dict(ON["knn"], dtype="bf16")))
    with pytest.raises(knobs.KnobError, match="differ"):
        knobs.validate(dict(base, knn=dict(ON["knn"], dtype="float16"),
                            classifier={"manifest": "cls/manifest.json", "dtype": "float32"},
                            blend={"members": 0.7, "knn": 0.2, "classifier": 0.1}))
    got = knobs.validate({"kw": {"outcome_min_prob": 1}})["kw"]["outcome_min_prob"]
    assert got == 1.0 and type(got) is float


def test_default_swap_runs_the_content_checks_and_leaves_nothing(tmp_path):
    source = build_zip(tmp_path, "a")
    before = sha256(source)
    for data, word in (({"kw": {"hard_stop_grace_sec": 400}}, "E04"), ({"kw": {"max_new_tokens": 8}}, "max_new_tokens")):
        out = tmp_path / "b.zip"
        with pytest.raises(swap_knobs.SwapError, match=word):
            swap_knobs.swap(source, data, out)                       # no --check-full
        assert not out.exists() and not Path(str(out) + ".partial").exists()
    assert sha256(source) == before


def test_swap_never_deletes_its_source_or_a_leftover_partial(tmp_path):
    built = build_zip(tmp_path, "a")
    source = tmp_path / "b.zip.partial"
    built.rename(source)
    before = sha256(source)
    with pytest.raises(swap_knobs.SwapError, match="작업 파일"):
        swap_knobs.swap(source, {}, tmp_path / "b.zip")
    assert sha256(source) == before
    other = build_zip(tmp_path, "c")
    leftover = tmp_path / "d.zip.partial"
    leftover.write_bytes(b"left")
    with pytest.raises(swap_knobs.SwapError, match="남아 있습니다"):
        swap_knobs.swap(other, {}, tmp_path / "d.zip")
    assert leftover.read_bytes() == b"left"
    swap_knobs.swap(other, {}, tmp_path / "d.zip", force=True)
    assert not leftover.exists() and (tmp_path / "d.zip").is_file()


def test_pack_check_reads_the_casebook_the_overlaid_text_mode_needs(tmp_path):
    from big import assemble27
    folder = make_folder(tmp_path / "f")
    (folder / "kw_config.json").write_text(json.dumps({"header_thresholds": {c: 0.5 for c in CODES}, "text_mode": "caselib2",
                                                       "caselib_file": "caselib.json"}) + "\n", encoding="utf-8")
    shutil.copyfile(assemble27.CASELIB, folder / "caselib.json")       # a v2 casebook: caselib2 reads it, caselib does not
    plain = knobs_report(plant(folder, knobs.encode({"kw": {"header_thresholds": {c: 0.45 for c in CODES}}})), "folder")
    assert plain.ok, [(p.where, p.message) for p in plain.problems]
    report = knobs_report(plant(folder, knobs.encode({"kw": {"text_mode": "caselib"}})), "folder")
    assert report.failed() == ["knobs"]
    assert report.problems[0].where == "knobs.json kw + caselib.json" and "사례집" in report.problems[0].message


def test_term_file_problems_name_what_the_runtime_would_miss(tmp_path):
    folder = make_folder(tmp_path / "f")
    names = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    read = lambda n: (folder / n).read_bytes()
    norm = knobs_zip.validate_names(ON, names, CODES)
    assert knobs_zip.term_file_problems(norm, names, read) == []
    less = [n for n in names if n not in ("adapter_b0/adapter_model.safetensors", "knn/siglip2/model.safetensors")]
    assert knobs_zip.term_file_problems(norm, less, read) == [
        "members b0: adapter_b0/adapter_model.safetensors is not shipped",
        "knn.tower: knn/siglip2/model.safetensors is not shipped"]
    manifest = {"format": "kw_cls_v1", "members": [{"weights": "cls/s0.safetensors"}]}
    (folder / "cls" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with_cls = dict(ON, classifier={"manifest": "cls/manifest.json"}, blend={"members": 0.7, "knn": 0.2, "classifier": 0.1})
    norm = knobs_zip.validate_names(with_cls, names, CODES)
    assert knobs_zip.term_file_problems(norm, names, read) == ["classifier member 0: weights 'cls/s0.safetensors' is not a shipped file"]
    (folder / "cls" / "s0.safetensors").write_bytes(b"\0")
    names.append("cls/s0.safetensors")
    assert knobs_zip.term_file_problems(norm, names, read) == []
    (folder / "cls" / "manifest.json").write_text("{}", encoding="utf-8")
    assert knobs_zip.term_file_problems(norm, names, read) == ["classifier.manifest cls/manifest.json: not a kw_cls_v1 / kw_cls_v2 JSON object"]


def test_a_member_with_only_adapter_model_bin_is_shipped_enough(tmp_path):
    folder = make_folder(tmp_path / "f")
    names = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    names = [n for n in names if n != "adapter_b0/adapter_model.safetensors"] + ["adapter_b0/adapter_model.bin"]
    norm = knobs_zip.validate_names(ON, names, CODES)
    assert knobs_zip.term_file_problems(norm, names, lambda n: (folder / n).read_bytes()) == []


def test_swap_validates_with_the_big_knobs_py_the_zip_ships(tmp_path):
    """An older ZIP's big/knobs.py (e1709a6: no knn dtype) would turn a newer key's knobs off at run time."""
    import subprocess
    try:
        old = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "show", "e1709a6:big/knobs.py"],
                             check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("commit e1709a6 not reachable")
    folder = make_folder(tmp_path / "f")
    (folder / "big").mkdir()
    (folder / "big" / "knobs.py").write_bytes(old)
    source = tmp_path / "old.zip"
    pack_zip.write_zip(folder, source)
    new = dict(ON, knn=dict(ON["knn"], dtype="float32"))
    with pytest.raises(swap_knobs.SwapError, match="ZIP 에 실린 big/knobs.py"):
        swap_knobs.swap(source, new, tmp_path / "b.zip")
    assert not (tmp_path / "b.zip").exists()
    swap_knobs.swap(source, ON, tmp_path / "c.zip")                    # what the old module knows still swaps
    (folder / "big" / "knobs.py").write_bytes((Path(__file__).resolve().parents[1] / "big" / "knobs.py").read_bytes())
    current = tmp_path / "cur.zip"
    pack_zip.write_zip(folder, current)
    swap_knobs.swap(current, new, tmp_path / "d.zip")
