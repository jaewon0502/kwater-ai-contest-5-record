"""knobs.json in the submission folder and in the built ZIP (dev-only, never shipped; big-p10, 12/02).

The runtime contract is big/knobs.py. This module holds what the assembly (big/assemble27.py), the in-place swap
(tools/swap_knobs.py) and the packing checks (tools/pack_zip.py) share:

  folder   install(folder, data)    write knobs.json as knobs.encode(data) (SLOT bytes; {} = off) after validating
                                    data against the folder's files and the header codes of its kw_config.json
  values   header_codes(values)     the header codes of a kw_config.json object (kw.rt.header.header_codes)
           slot_form(raw)           the knobs of a slot's bytes; refuses anything but canonical JSON + padding
           validate_names(...)      knobs.validate against a ZIP's file list (paths must name shipped entries)
           effective_values(...)    kw_config.json overlaid with the knobs "kw" section, field types kept
  ZIP      read_directory(fh)       EOCD (+ zip64 locator and end record) and every central-directory entry
           read_local(fh, offset)   one local file header, zip64 sizes resolved
           locate_slot(fh)          the knobs.json entry with every check of the swap design (zip.md section 3)
           raw_problems(path)       every local header against its central-directory entry, and the byte layout

Byte layout written by tools/pack_zip.write_zip (zipfile, ZIP_STORED, allowZip64, sizes known before writing): sorted
entries from offset 0, each local header immediately followed by its data, no data descriptors (flags 0), then the
central directory, then (when an offset passes 2^31 - 1) the zip64 end record and locator, then the 22-byte end
record without a comment. raw_problems holds a ZIP to exactly that layout.
"""
import json
import struct
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from big import knobs

EOCD_SIG = 0x06054B50
LOC64_SIG = 0x07064B50
EOCD64_SIG = 0x06064B50
CD_SIG = 0x02014B50
LOCAL_SIG = 0x04034B50
ZIP64_EXTRA = 0x0001
U16_MAX, U32_MAX = 0xFFFF, 0xFFFFFFFF
CD_CRC = 16          # offset of the CRC-32 in a central-directory entry
LOCAL_CRC = 14       # offset of the CRC-32 in a local file header


class ZipFormatError(ValueError):
    """The ZIP is not one this module can rewrite or vouch for; the message says where."""


# ----------------------------------------------------------------------------------------------
# Values

def header_codes(values):
    """The header codes (in line order) of a kw_config.json object: 8, or 11 with include_rare_codes."""
    from kw.rt import header
    return list(header.header_codes(values if isinstance(values, dict) else {}))


def crc32(data):
    return zlib.crc32(data) & U32_MAX


def slot_form(raw):
    """The JSON object a slot holds. Raises knobs.KnobError unless raw is exactly knobs.encode(json.loads(raw)):
    SLOT bytes, ASCII, canonical JSON, spaces, a final newline."""
    if len(raw) != knobs.SLOT:
        raise knobs.KnobError(f"knobs.json is {len(raw)} bytes; the slot is {knobs.SLOT}")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise knobs.KnobError("knobs.json is not ASCII") from None
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise knobs.KnobError(f"knobs.json is not JSON ({exc})"[:200]) from None
    if not isinstance(data, dict):
        raise knobs.KnobError("knobs.json must hold a JSON object")
    if knobs.encode(data) != raw:
        raise knobs.KnobError("knobs.json is not in the slot form (canonical JSON, spaces, a final newline)")
    return data


def _skeleton(root, names):
    """Empty files (and their folders) at every name below root: the extracted folder as far as exists() can tell."""
    root = Path(root)
    for name in names:
        parts = PurePosixPath(name).parts
        if not parts or name.startswith("/") or ".." in parts or "\\" in name:
            raise knobs.KnobError(f"ZIP entry {name!r} is not a relative path inside the submission")
        target = root.joinpath(*parts)
        try:
            if name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
        except OSError as exc:
            raise knobs.KnobError(f"ZIP entry {name!r} collides with another entry ({type(exc).__name__})") from None


def validate_names(data, names, codes):
    """knobs.validate(data) with every path checked against a ZIP's entry names (an entry or a folder of entries
    exists, as on the extracted folder). Returns the normalised knobs; raises knobs.KnobError."""
    with tempfile.TemporaryDirectory(prefix="kw_knobs_") as tmp:
        _skeleton(tmp, names)
        return knobs.validate(data, root=tmp, codes=codes)


def shipped_knobs(read_source):
    """The big/knobs.py a ZIP ships, loaded as its own module (the runtime of that ZIP validates with it, not with this
    repository's): read_source() -> its bytes, or None when the ZIP has none."""
    import importlib.util
    source = read_source()
    if source is None:
        return None
    with tempfile.TemporaryDirectory(prefix="kw_shipped_knobs_") as tmp:
        path = Path(tmp) / "shipped_knobs.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("kw_shipped_knobs", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def validate_names_shipped(module, data, names, codes):
    """validate_names with the ZIP's own knobs module (shipped_knobs). Raises that module's KnobError."""
    with tempfile.TemporaryDirectory(prefix="kw_knobs_") as tmp:
        _skeleton(tmp, names)
        return module.validate(data, root=tmp, codes=codes)


def validate_folder(data, folder):
    """knobs.validate(data) against a submission folder: its files and the header codes of its kw_config.json."""
    folder = Path(folder)
    try:
        values = json.loads((folder / "kw_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise knobs.KnobError(f"kw_config.json of {folder} cannot be read ({type(exc).__name__})") from None
    return knobs.validate(data, root=folder, codes=header_codes(values))


def effective_values(kw_values, norm):
    """kw_config.json values overlaid with the normalised knobs "kw" section, every value of the field's type (a
    float field given as 1 becomes 1.0, as knobs.validate already normalises it for the runtime overlay)."""
    out = dict(kw_values)
    for key, value in (norm.get("kw") or {}).items():
        out[key] = float(value) if knobs.KW_KEYS.get(key) is float else value
    return out


def term_file_problems(norm, names, read):
    """What a knobs path must hold for the runtime to use it, checked on entry names (a ZIP or a folder listing):
    a member's PEFT files, the kNN corpus file and tower files, the classifier manifest (kw_cls_v1) and every
    member weights file it names. read(name) -> bytes. Returns messages (empty = fine). The folder check at assembly
    (big/assemble27.check_terms) also builds the runtime's own term objects (sha256, shapes)."""
    names = set(names)
    out = []
    for m in norm.get("members", []):
        if f"{m['adapter_dir']}/adapter_config.json" not in names:
            out.append(f"members {m['name']}: {m['adapter_dir']}/adapter_config.json is not shipped")
        if not any(f"{m['adapter_dir']}/{w}" in names for w in ("adapter_model.safetensors", "adapter_model.bin")):
            out.append(f"members {m['name']}: {m['adapter_dir']}/adapter_model.safetensors is not shipped")
    if "knn" in norm:
        k = norm["knn"]
        if k["corpus"] not in names:
            out.append(f"knn.corpus {k['corpus']}: not a shipped file")
        for leaf in ("config.json", "model.safetensors"):
            if f"{k['tower']}/{leaf}" not in names:
                out.append(f"knn.tower: {k['tower']}/{leaf} is not shipped")
    if "classifier" in norm:
        path = norm["classifier"]["manifest"]
        try:
            manifest = json.loads(read(path).decode("utf-8")) if path in names else None
        except (ValueError, UnicodeError, OSError):
            manifest = None
        if not isinstance(manifest, dict) or manifest.get("format") not in ("kw_cls_v1", "kw_cls_v2"):
            out.append(f"classifier.manifest {path}: not a kw_cls_v1 / kw_cls_v2 JSON object")
        else:
            for i, member in enumerate(manifest.get("members") or []):
                weights = member.get("weights") if isinstance(member, dict) else None
                if not isinstance(weights, str) or weights not in names:
                    out.append(f"classifier member {i}: weights {weights!r} is not a shipped file")
    return out


def paths_named(norm):
    """The submission paths the normalised knobs name, in a fixed order."""
    found = [m["adapter_dir"] for m in norm.get("members", [])]
    if "knn" in norm:
        found += [norm["knn"]["corpus"], norm["knn"]["tower"]]
    if "classifier" in norm:
        found.append(norm["classifier"]["manifest"])
    return found


def install(folder, data=None):
    """Write knobs.json into a built submission folder: knobs.encode(data), data = {} (off) when None. Validated
    against the folder's files and kw_config.json first, and read back with knobs.load (the runtime's reader) after.
    Returns a summary; raises knobs.KnobError (nothing written) when data is outside the contract or does not fit."""
    folder = Path(folder)
    data = {} if data is None else data
    norm = validate_folder(data, folder)
    payload = knobs.encode(data)
    path = folder / knobs.NAME
    try:
        path.write_bytes(payload)
    except OSError as exc:
        raise knobs.KnobError(f"knobs.json cannot be written ({type(exc).__name__}: {exc})") from None
    codes = header_codes(json.loads((folder / "kw_config.json").read_text(encoding="utf-8")))
    loaded, notes = knobs.load(folder, codes=codes)
    if notes or loaded != norm:
        path.unlink()
        raise knobs.KnobError(f"knobs.json does not read back as validated ({'; '.join(notes) or 'different values'})")
    return {"bytes": len(payload), "crc32": f"{crc32(payload):08x}", "on": bool(norm), "sections": sorted(norm),
            "paths": paths_named(norm)}


# ----------------------------------------------------------------------------------------------
# Raw ZIP structures

@dataclass(frozen=True)
class Entry:
    """One central-directory entry. pos is its absolute offset in the file; sizes and offset are zip64-resolved."""
    pos: int
    length: int
    name: bytes
    flags: int
    method: int
    crc: int
    csize: int
    usize: int
    offset: int

    @property
    def text(self):
        return self.name.decode("utf-8" if self.flags & 0x800 else "cp437")


@dataclass(frozen=True)
class Local:
    pos: int
    name: bytes
    flags: int
    method: int
    crc: int
    csize: int
    usize: int
    raw_csize: int
    raw_usize: int
    data: int            # absolute offset of the entry's data


@dataclass(frozen=True)
class Directory:
    size: int            # file size
    cd_off: int
    cd_size: int
    end: int             # where the central directory must end: the zip64 end record, or the end record
    zip64: bool
    entries: tuple


def _extra_field(extra, tag):
    """The data of one extra field, or None. Raises ZipFormatError on a malformed extra block."""
    p = 0
    while p < len(extra):
        if p + 4 > len(extra):
            raise ZipFormatError("extra field header runs past the extra block")
        field, size = struct.unpack_from("<HH", extra, p)
        if p + 4 + size > len(extra):
            raise ZipFormatError("extra field runs past the extra block")
        if field == tag:
            return extra[p + 4:p + 4 + size]
        p += 4 + size
    return None


def _read_exact(fh, offset, n):
    fh.seek(offset)
    data = fh.read(n)
    if len(data) != n:
        raise ZipFormatError(f"file ends inside a record at {offset}")
    return data


def read_directory(fh):
    """The central directory of an open ZIP (binary, seekable). Raises ZipFormatError."""
    fh.seek(0, 2)
    size = fh.tell()
    if size < 22:
        raise ZipFormatError("too short for a ZIP")
    eocd_pos = size - 22
    sig, disk, cd_disk, n_disk, n_total, cd_size, cd_off, comment = struct.unpack("<IHHHHIIH", _read_exact(fh, eocd_pos, 22))
    if sig != EOCD_SIG or comment != 0:
        raise ZipFormatError("the end record is not the last 22 bytes (a comment or trailing bytes)")
    if disk != 0 or cd_disk != 0 or n_disk != n_total:
        raise ZipFormatError("multi-disk archive")
    zip64 = False
    end = eocd_pos
    if eocd_pos >= 20:
        loc = _read_exact(fh, eocd_pos - 20, 20)
        zip64 = struct.unpack_from("<I", loc)[0] == LOC64_SIG
    if zip64:
        _, loc_disk, z64_off, disks = struct.unpack("<IIQI", loc)
        if loc_disk != 0 or disks != 1:
            raise ZipFormatError("zip64 locator names more than one disk")
        if z64_off + 56 > eocd_pos - 20:
            raise ZipFormatError("zip64 end record offset is past the locator")
        rec = _read_exact(fh, z64_off, 56)
        sig64, rec_size, _made, _need, disk64, cd_disk64, n_disk64, n_total64, cd_size64, cd_off64 = \
            struct.unpack("<IQHHIIQQQQ", rec)
        if sig64 != EOCD64_SIG:
            raise ZipFormatError("zip64 locator does not point at a zip64 end record")
        if z64_off + 12 + rec_size != eocd_pos - 20:
            raise ZipFormatError("zip64 end record is not followed by the locator")
        if disk64 != 0 or cd_disk64 != 0 or n_disk64 != n_total64:
            raise ZipFormatError("multi-disk zip64 archive")
        for small, big, limit in ((n_total, n_total64, U16_MAX), (cd_size, cd_size64, U32_MAX), (cd_off, cd_off64, U32_MAX)):
            if small != limit and small != big:
                raise ZipFormatError("end record and zip64 end record disagree")
        n_total, cd_size, cd_off, end = n_total64, cd_size64, cd_off64, z64_off
    elif n_total == U16_MAX or cd_size == U32_MAX or cd_off == U32_MAX:
        raise ZipFormatError("end record is saturated but there is no zip64 locator")
    if cd_off + cd_size != end:
        raise ZipFormatError(f"central directory ({cd_off} + {cd_size}) does not end where the end records start ({end})")
    cd = _read_exact(fh, cd_off, cd_size)
    entries, p = [], 0
    while p < cd_size:
        if p + 46 > cd_size:
            raise ZipFormatError("central directory ends inside an entry")
        (sig, _made, _need, flags, method, _time, _date, crc, csize, usize, nlen, xlen, clen, dstart, _iattr, _eattr,
         offset) = struct.unpack_from("<IHHHHHHIIIHHHHHII", cd, p)
        if sig != CD_SIG:
            raise ZipFormatError(f"no central-directory signature at {cd_off + p}")
        length = 46 + nlen + xlen + clen
        if p + length > cd_size:
            raise ZipFormatError("central-directory entry runs past the directory")
        name = bytes(cd[p + 46:p + 46 + nlen])
        extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
        wanted = (usize == U32_MAX, csize == U32_MAX, offset == U32_MAX, dstart == U16_MAX)
        if any(wanted):
            z = _extra_field(extra, ZIP64_EXTRA)
            if z is None:
                raise ZipFormatError(f"{name!r}: saturated field without a zip64 extra")
            values, q = [], 0
            for need, width in zip(wanted, (8, 8, 8, 4)):
                if need:
                    if q + width > len(z):
                        raise ZipFormatError(f"{name!r}: zip64 extra too short")
                    values.append(struct.unpack_from("<Q" if width == 8 else "<I", z, q)[0])
                    q += width
                else:
                    values.append(None)
            usize = values[0] if wanted[0] else usize
            csize = values[1] if wanted[1] else csize
            offset = values[2] if wanted[2] else offset
            dstart = values[3] if wanted[3] else dstart
        if dstart != 0:
            raise ZipFormatError(f"{name!r}: entry on another disk")
        entries.append(Entry(cd_off + p, length, name, flags, method, crc, csize, usize, offset))
        p += length
    if len(entries) != n_total:
        raise ZipFormatError(f"end record counts {n_total} entries, the directory holds {len(entries)}")
    return Directory(size, cd_off, cd_size, end, zip64, tuple(entries))


def read_local(fh, offset):
    """The local file header at offset, zip64 sizes resolved. Raises ZipFormatError."""
    sig, _need, flags, method, _time, _date, crc, csize, usize, nlen, xlen = \
        struct.unpack("<IHHHHHIIIHH", _read_exact(fh, offset, 30))
    if sig != LOCAL_SIG:
        raise ZipFormatError(f"no local header signature at {offset}")
    name = _read_exact(fh, offset + 30, nlen)
    extra = _read_exact(fh, offset + 30 + nlen, xlen)
    raw_csize, raw_usize = csize, usize
    if usize == U32_MAX or csize == U32_MAX:
        z = _extra_field(extra, ZIP64_EXTRA)
        if z is None or len(z) < 16:
            raise ZipFormatError(f"{name!r}: local header saturated without a zip64 extra of both sizes")
        usize, csize = struct.unpack_from("<QQ", z, 0)
    return Local(offset, name, flags, method, crc, csize, usize, raw_csize, raw_usize, offset + 30 + nlen + xlen)


@dataclass(frozen=True)
class Slot:
    directory: Directory
    entry: Entry
    local: Local
    old: bytes           # the slot's current data

    @property
    def header(self):     # H: the local header
        return self.local.pos

    @property
    def data(self):       # D: the slot's data
        return self.local.data


def locate_slot(fh):
    """The knobs.json entry of an open ZIP, after every check of the swap design (zip.md section 3, steps 3-6).
    Raises ZipFormatError naming the first check that fails."""
    directory = read_directory(fh)
    seen, repeated = set(), []
    for e in directory.entries:
        if e.name in seen:
            repeated.append(e.text)
        seen.add(e.name)
    if repeated:
        raise ZipFormatError(f"repeated entry names {sorted(set(repeated))[:5]}")
    name = knobs.NAME.encode("ascii")
    found = [e for e in directory.entries if e.name == name]
    if not found:
        raise ZipFormatError("no knobs.json slot (a ZIP packed before big-p10)")
    e = found[0]
    if e.method != 0:
        raise ZipFormatError(f"knobs.json is compressed (method {e.method}); the slot must be stored")
    if e.flags != 0:
        raise ZipFormatError(f"knobs.json has flags {e.flags:#06x}; the slot needs 0 (no encryption, no data descriptor)")
    if e.csize != knobs.SLOT or e.usize != knobs.SLOT:
        raise ZipFormatError(f"knobs.json is {e.usize} bytes ({e.csize} stored); the slot is {knobs.SLOT}")
    local = read_local(fh, e.offset)
    if local.name != e.name:
        raise ZipFormatError("knobs.json: the local header names another file")
    if (local.flags, local.method) != (e.flags, e.method):
        raise ZipFormatError("knobs.json: local header flags or method differ from the central directory")
    if local.crc != e.crc:
        raise ZipFormatError(f"knobs.json: local CRC {local.crc:08x} differs from the central directory's {e.crc:08x}")
    if (local.csize, local.usize) != (knobs.SLOT, knobs.SLOT):
        raise ZipFormatError("knobs.json: local header sizes differ from the slot")
    later = [x.offset for x in directory.entries if x.offset > e.offset]
    following = min(later) if later else directory.cd_off
    if local.data + knobs.SLOT != following:
        raise ZipFormatError(f"knobs.json: data ends at {local.data + knobs.SLOT}, the next record starts at {following}")
    old = _read_exact(fh, local.data, knobs.SLOT)
    if crc32(old) != e.crc:
        raise ZipFormatError("knobs.json: the slot's bytes do not match its CRC")
    return Slot(directory, e, local, old)


def raw_problems(path):
    """[(entry, message)] for a ZIP not laid out as write_zip lays it out: a local header that differs from its
    central-directory entry (name, CRC, sizes, method, flags), bytes before, between or after the entries that no
    entry owns (an orphaned older copy), or overlapping entries. Reads headers only. [] when consistent."""
    problems = []
    try:
        with open(path, "rb") as fh:
            directory = read_directory(fh)
            entries = sorted(directory.entries, key=lambda x: x.offset)
            cursor = 0
            for e in entries:
                where = e.text
                if cursor is not None and e.offset != cursor:
                    kind = "unowned bytes before" if e.offset > cursor else "overlap with the previous entry at"
                    problems.append((where, f"{kind} its local header ({cursor} .. {e.offset})"))
                try:
                    local = read_local(fh, e.offset)
                except ZipFormatError as exc:
                    problems.append((where, str(exc)))
                    cursor = None                # its end is unknown: the next gap is not checked
                    continue
                for label, a, b in (("name", local.name, e.name), ("flags", local.flags, e.flags),
                                    ("method", local.method, e.method), ("CRC", local.crc, e.crc),
                                    ("stored size", local.csize, e.csize), ("size", local.usize, e.usize)):
                    if a != b:
                        shown = (f"{a:08x} / {b:08x}" if label == "CRC" else f"{a!r} / {b!r}")
                        problems.append((where, f"local header {label} differs from the central directory ({shown})"))
                cursor = local.data + e.csize
            if cursor is not None and cursor != directory.cd_off:
                problems.append(("(central directory)", f"entries end at {cursor}, the central directory starts at "
                                                        f"{directory.cd_off}"))
    except (ZipFormatError, OSError) as exc:
        problems.append(("(archive)", f"{type(exc).__name__}: {exc}"))
    return problems


def lazy_peft_to_warnings(report):
    """big/assemble27.py's rule, for a report of pack_zip.check_zip on a 27B ZIP: the kw/rt/vlm.py import of peft
    sits in the transformers loader the ExLlamaV3 submission never calls, so that one problem becomes a warning."""
    lazy = [x for x in report.problems if x.check == "imports" and x.where.startswith("kw/rt/vlm.py")
            and "peft" in (x.where + " " + x.message)]
    for x in lazy:
        report.problems.remove(x)
        report.warnings.append(f"{x.where}: {x.message} (ExLlamaV3 제출에서는 부르지 않는 transformers 경로)")
    return report
