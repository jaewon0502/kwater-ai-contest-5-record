"""Rewrite knobs.json inside a built submission ZIP, in place of its fixed-size slot (big-p10; dev-only, not shipped).

    .venv/bin/python tools/swap_knobs.py --zip dist/A.zip --knobs NEW.json --out dist/B.zip [--check-full] [--allow-fake]

The ZIP must have been packed with a knobs.json slot (big/assemble27.py writes one, {} when off). The new knobs are
validated as the runtime validates them (big/knobs.validate), against the ZIP's own entries (every path a knob names
must be shipped; a swap cannot add files) and the header codes of the ZIP's kw_config.json, then encoded with the
same knobs.encode the assembly uses, so the result is byte-identical to a fresh pack of the same folder with the new
knobs. Steps (02_검증 zip.md section 3):

  1. APFS clone of the ZIP to <out>.partial (cp -c; a plain copy with a note where cloning is not available)
  2. parse the end record (zip64 locator and end record when present) and the central directory: unique names,
     exactly one knobs.json, stored, flags 0, SLOT bytes; its local header agrees (name, flags, method, CRC, sizes),
     its data ends where the next record starts, and the old bytes match the CRC
  3. write the new SLOT bytes and the new CRC in the local header and the central directory (SLOT + 8 bytes), fsync
  4. verify: same size, the central directory differs only in that CRC, every local header still equals its
     central-directory entry, zipfile reads the new knobs.json back; --check-full also runs pack_zip's full check
     (two reads of the whole ZIP: testzip and sha256)
  5. os.replace to --out (never over the source), then <out>.swap.json: old/new CRC, old/new knobs, the slot's
     offsets and the new ZIP's size and sha256

A failed step leaves no .partial and --out as it was (absent, unless --force named an existing file); the source
ZIP is only read.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _entry in (str(REPO), str(REPO / "tools")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from big import knobs, knobs_zip  # noqa: E402

NAME_PART = r"[A-Za-z0-9_.-]+"          # pack_zip.NAME_PART: the kit's rule for every path part and the ZIP's name


class SwapError(Exception):
    """The swap cannot be done as asked; the message says why. Nothing is left at --out."""


def sidecar_path(out):
    return Path(str(out) + ".swap.json")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def clone(source, target):
    """Copy source to target as an APFS clone (copy-on-write; instant, no extra space). Returns True when cloned,
    False when the file system cannot clone and a full copy was made instead."""
    if sys.platform == "darwin":
        # cp -c falls back to a full copy (exit 0) across volumes: a clone needs the same device
        same = os.stat(source).st_dev == os.stat(Path(target).parent).st_dev
        done = subprocess.run(["cp", "-c", str(source), str(target)], capture_output=True, text=True)
        if done.returncode == 0:
            return same
        Path(target).unlink(missing_ok=True)
    shutil.copyfile(source, target)
    return False


def read_zip_view(path):
    """(entry names, kw_config.json object) of a ZIP, through zipfile."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = [info.orig_filename for info in archive.infolist() if not info.orig_filename.endswith("/")]
            values = json.loads(archive.read("kw_config.json").decode("utf-8"))
    except (zipfile.BadZipFile, KeyError, ValueError, UnicodeError, OSError) as exc:
        raise SwapError(f"ZIP 의 파일 목록이나 kw_config.json 을 읽을 수 없습니다: {type(exc).__name__}: {exc}"[:300]) from None
    if not isinstance(values, dict):
        raise SwapError("kw_config.json 이 JSON 객체가 아닙니다")
    return names, values


def new_payload(data, names, values, shipped=None):
    """(normalised knobs, SLOT bytes) of the new knobs, validated for this ZIP: by this repository's big/knobs.py and,
    when the ZIP ships one, by its own big/knobs.py (the code that reads the slot at run time; an older ZIP may not
    know a newer key). Raises SwapError."""
    codes = knobs_zip.header_codes(values)
    try:
        norm = knobs_zip.validate_names(data, names, codes)
        payload = knobs.encode(data)
    except knobs.KnobError as exc:
        raise SwapError(f"새 knobs 를 실행 코드가 받지 않습니다: {exc}"[:400]) from None
    if shipped is not None:
        try:
            knobs_zip.validate_names_shipped(shipped, data, names, codes)
            if shipped.encode(data) != payload:
                raise SwapError("ZIP 에 실린 big/knobs.py 가 이 knobs 를 다른 바이트로 씁니다")
        except SwapError:
            raise
        except Exception as exc:               # the shipped module's own KnobError, or anything it raises
            raise SwapError(f"ZIP 에 실린 big/knobs.py 가 이 knobs 를 받지 않습니다(실행 때 통째로 꺼짐): "
                            f"{type(exc).__name__}: {exc}"[:400]) from None
    return norm, payload


def read_shipped_knobs(path):
    """The ZIP's big/knobs.py as a module, or None when it ships none."""
    with zipfile.ZipFile(path) as archive:
        try:
            source = archive.read("big/knobs.py")
        except KeyError:
            return None
    try:
        return knobs_zip.shipped_knobs(lambda: source)
    except Exception as exc:
        raise SwapError(f"ZIP 에 실린 big/knobs.py 를 읽을 수 없습니다: {type(exc).__name__}: {exc}"[:300]) from None


def _cd_bytes(fh, directory):
    fh.seek(directory.cd_off)
    return fh.read(directory.cd_size)


def write_slot(path, payload):
    """Steps 2-3 on the clone: locate and check the slot, write payload and its CRC in both headers. Returns
    (slot before the write, central directory bytes before the write)."""
    crc = knobs_zip.crc32(payload)
    with open(path, "r+b") as fh:
        slot = knobs_zip.locate_slot(fh)
        before = _cd_bytes(fh, slot.directory)
        fh.seek(slot.data)
        fh.write(payload)
        fh.seek(slot.header + knobs_zip.LOCAL_CRC)
        fh.write(struct.pack("<I", crc))
        fh.seek(slot.entry.pos + knobs_zip.CD_CRC)
        fh.write(struct.pack("<I", crc))
        fh.flush()
        os.fsync(fh.fileno())
    return slot, before


def verify(path, payload, slot, cd_before):
    """Step 4 (without the full check). Raises SwapError on the first difference from what was written."""
    crc = knobs_zip.crc32(payload)
    if os.path.getsize(path) != slot.directory.size:
        raise SwapError("교체 뒤 파일 크기가 바뀌었습니다")
    with open(path, "rb") as fh:
        try:
            after = knobs_zip.locate_slot(fh)
        except knobs_zip.ZipFormatError as exc:
            raise SwapError(f"교체 뒤 자리를 다시 읽지 못했습니다: {exc}") from None
        cd_after = _cd_bytes(fh, after.directory)
    if (after.header, after.data, after.entry.pos) != (slot.header, slot.data, slot.entry.pos):
        raise SwapError("교체 뒤 자리의 위치가 다릅니다")
    if after.old != payload or after.entry.crc != crc or after.local.crc != crc:
        raise SwapError("교체 뒤 자리의 내용이나 CRC 가 쓴 값과 다릅니다")
    lo = slot.entry.pos - slot.directory.cd_off + knobs_zip.CD_CRC
    changed = [i for i, (a, b) in enumerate(zip(cd_before, cd_after)) if a != b]
    if len(cd_before) != len(cd_after) or any(not lo <= i < lo + 4 for i in changed):
        raise SwapError("중앙 디렉터리가 knobs.json 의 CRC 밖에서도 바뀌었습니다")
    problems = knobs_zip.raw_problems(path)
    if problems:
        raise SwapError(f"교체 뒤 로컬 머리말과 중앙 디렉터리가 맞지 않습니다: {problems[:3]}")
    try:
        with zipfile.ZipFile(path) as archive:
            back = archive.read(knobs.NAME)
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        raise SwapError(f"zipfile 로 새 knobs.json 을 읽지 못했습니다: {type(exc).__name__}: {exc}") from None
    if back != payload:
        raise SwapError("zipfile 이 읽은 knobs.json 이 쓴 값과 다릅니다")


def full_check(path, allow_fake):
    """pack_zip.check_zip on the clone (testzip, sha256 and every content check), with assemble27's lazy-peft rule.
    Returns the report; raises SwapError when it fails."""
    import pack_zip
    report = knobs_zip.lazy_peft_to_warnings(pack_zip.check_zip(path, allow_fake, require_knobs=True))
    pack_zip.print_report(report, "교체한 ZIP 점검")
    if report.problems:
        raise SwapError(f"pack_zip 점검 실패 {len(report.problems)}건 ({', '.join(report.failed())})")
    return report


def swap(source, data, out, check_full=False, allow_fake=False, force=False):
    """Swap knobs.json of source to data, writing out (and its sidecar). Returns the sidecar dict. Raises SwapError."""
    source, out = Path(source).resolve(), Path(out).resolve()
    if not source.is_file():
        raise SwapError(f"ZIP 이 없습니다: {source}")
    if out.suffix != ".zip" or not re.fullmatch(NAME_PART, out.name):
        raise SwapError(f"--out 의 파일 이름은 영문자·숫자·'_'·'.'·'-' 로 쓰고 .zip 으로 끝나야 합니다: {out.name}")
    if out == source:
        raise SwapError("--out 이 원본과 같습니다. 원본은 그대로 두고 새 이름으로 씁니다")
    if out.exists() and not force:
        raise SwapError(f"{out.name} 이 이미 있습니다 (--force 로 덮어씀)")
    if not isinstance(data, dict):
        raise SwapError("새 knobs 는 JSON 객체여야 합니다")
    names, values = read_zip_view(source)
    norm, payload = new_payload(data, names, values, read_shipped_knobs(source))
    with open(source, "rb") as fh:                     # refuse before cloning when the source has no usable slot
        try:
            knobs_zip.locate_slot(fh)
        except knobs_zip.ZipFormatError as exc:
            raise SwapError(f"원본 ZIP 의 knobs.json 자리를 쓸 수 없습니다: {exc}") from None
    partial = out.with_name(out.name + ".partial")
    if partial.resolve() == source:
        raise SwapError("원본이 새 ZIP 의 작업 파일(.partial) 이름과 같습니다. 다른 --out 을 씁니다")
    if partial.exists():
        if not force:
            raise SwapError(f"{partial.name} 이 남아 있습니다(앞선 교체가 끝나지 않음). 확인 뒤 지우거나 --force")
        partial.unlink()
    try:
        cloned = clone(source, partial)
        try:
            slot, cd_before = write_slot(partial, payload)
        except knobs_zip.ZipFormatError as exc:
            raise SwapError(f"복제본의 knobs.json 자리를 쓸 수 없습니다: {exc}") from None
        try:
            old_knobs = json.loads(slot.old.decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            old_knobs = None
        verify(partial, payload, slot, cd_before)
        content_check(partial)                       # cheap (reads knobs.json, kw_config.json and the names only)
        checked = full_check(partial, allow_fake) if check_full else None
        sha = checked.facts["sha256"] if checked is not None else file_sha256(partial)
        os.replace(partial, out)
    except OSError as exc:
        raise SwapError(f"파일을 쓰거나 읽지 못했습니다: {type(exc).__name__}: {exc}"[:300]) from None
    finally:
        partial.unlink(missing_ok=True)
    info = {"source": source.name, "out": out.name, "bytes": slot.directory.size, "sha256": sha,
            "old_crc32": f"{slot.entry.crc:08x}", "new_crc32": f"{knobs_zip.crc32(payload):08x}",
            "old_knobs": old_knobs, "new_knobs": data, "on": bool(norm), "sections": sorted(norm),
            "slot": {"local_header": slot.header, "data": slot.data, "central_entry": slot.entry.pos,
                     "zip64": slot.directory.zip64},
            "cloned": cloned, "check_full": bool(check_full),
            "warnings": checked.warnings if checked is not None else []}
    try:
        sidecar_path(out).write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise SwapError(f"{out.name} 은 썼지만 기록 파일을 쓰지 못했습니다: {type(exc).__name__}: {exc}"[:300]) from None
    return info


def content_check(path):
    """pack_zip.check_knobs on the swapped ZIP without reading its data: the kw overlay through the whole config check
    and the time guards, every named path shipped. Raises SwapError on a problem (the default path, not only
    --check-full)."""
    import pack_zip
    report = pack_zip.Report(str(path))
    tree = pack_zip.ZipTree(path)
    try:
        pack_zip.check_knobs(tree, report)
    finally:
        tree.archive.close()
    if report.problems:
        raise SwapError("새 knobs 를 얹은 설정이 점검에 걸립니다: " + "; ".join(p.message for p in report.problems)[:400])


def main(argv=None):
    parser = argparse.ArgumentParser(description="제출 ZIP 의 knobs.json 자리를 제자리에서 바꾼다 (big/knobs.py)")
    parser.add_argument("--zip", type=Path, required=True, help="knobs.json 자리가 있는 ZIP (읽기만 함)")
    parser.add_argument("--knobs", type=Path, required=True, help="새 knobs JSON 파일")
    parser.add_argument("--out", type=Path, required=True, help="새 ZIP 경로 (원본과 다른 이름)")
    parser.add_argument("--check-full", action="store_true", help="교체한 ZIP 에 pack_zip --check 전체를 돌린다 (ZIP 을 두 번 읽음)")
    parser.add_argument("--allow-fake", action="store_true", help="--check-full: fake_model 점검용 ZIP 을 허용한다")
    parser.add_argument("--force", action="store_true", help="--out 이 이미 있으면 덮어쓴다")
    args = parser.parse_args(argv)
    try:
        try:
            data = json.loads(args.knobs.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SwapError(f"--knobs {args.knobs}: {exc}") from None
        info = swap(args.zip, data, args.out, check_full=args.check_full, allow_fake=args.allow_fake, force=args.force)
    except SwapError as exc:
        print(f"바꾸지 못했습니다: {exc}")
        return 1
    print(json.dumps({k: info[k] for k in ("out", "bytes", "sha256", "old_crc32", "new_crc32", "on", "sections", "cloned")},
                     ensure_ascii=False))
    if not info["cloned"]:
        print("주의: 이 파일 시스템에서는 복제(cp -c)가 되지 않아 ZIP 전체를 복사했습니다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
