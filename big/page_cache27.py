"""How much of a folder sits in the Linux page cache, and evicting it, so a rehearsal can time a first read from disk.

Phase 0-1 (03_계획/세션_프롬프트_20261130/1_큰모델_안전판_런타임.md): the gate is "L4, 200 photos, install to end,
first disk read included". In the rehearsal the folder was just written or downloaded, so every byte is cached and a
run measures a warm read. Before the cold run big/sandbox_final27.sh calls `evict` on the submission folder:
os.sync(), then posix_fadvise(POSIX_FADV_DONTNEED) on every file (no root needed; clean pages only, hence the
sync), and `report` before and after reads the residency of every file with mincore(2) on a read-only mapping.
On a memory-backed file system (tmpfs) nothing can be evicted and the report says so: the cold time is then not a
first read and must not be reported as one.

    python big/page_cache27.py report --json before.json /work/submission
    python big/page_cache27.py evict  --json after.json  /work/submission

evict needs Linux (posix_fadvise); report also works on macOS (mincore). Elsewhere they write {"supported": false}.
"""
import argparse
import ctypes
import ctypes.util
import json
import mmap
import os
import sys
from pathlib import Path

PAGE = mmap.PAGESIZE


def files_under(roots):
    out = []
    for root in roots:
        root = Path(root)
        if root.is_file():
            out.append(root)
            continue
        for dirpath, _, names in os.walk(root):
            out.extend(Path(dirpath) / n for n in sorted(names))
    return [p for p in out if p.is_file() and not p.is_symlink()]


def _libc():
    """libc with mmap / munmap / mincore typed (Linux, and macOS for `report` only), else None."""
    if not (sys.platform.startswith("linux") or sys.platform == "darwin"):
        return None
    libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long)
    libc.munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte))
    return libc


def resident_bytes(path, libc):
    """Bytes of the file in the page cache (mincore over a read-only shared mapping), or None on failure."""
    size = path.stat().st_size
    if size == 0:
        return 0
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            return None
        try:
            pages = (size + PAGE - 1) // PAGE
            vec = (ctypes.c_ubyte * pages)()
            if libc.mincore(ctypes.c_void_p(addr), size, vec) != 0:
                return None
            return min(size, sum(v & 1 for v in vec) * PAGE)
        finally:
            libc.munmap(ctypes.c_void_p(addr), size)
    finally:
        os.close(fd)


def fs_type(path):
    """File system type of the mount holding path, from /proc/mounts (longest matching mount point)."""
    try:
        best, kind = "", None
        target = os.path.realpath(path)
        for line in Path("/proc/mounts").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3 and (target == parts[1] or target.startswith(parts[1].rstrip("/") + "/")) \
                    and len(parts[1]) > len(best):
                best, kind = parts[1], parts[2]
        return kind
    except OSError:
        return None


def meminfo_cached_kib():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("Cached:"):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return None


def summarize(files, resident):
    """{"files", "bytes", "resident_bytes", "resident_fraction", "largest": [...]} from {path: resident or None}."""
    total = sum(p.stat().st_size for p in files)
    known = [p for p in files if resident.get(p) is not None]
    res = sum(resident[p] for p in known)
    largest = sorted(files, key=lambda p: p.stat().st_size, reverse=True)[:5]
    unknown = len(files) - len(known)
    return {"files": len(files), "bytes": total, "resident_bytes": res, "unknown_files": unknown,
            # None when any file's residency could not be read: a low fraction must never come from missing data
            "resident_fraction": None if unknown else (round(res / total, 4) if total else 0.0),
            "largest": [{"file": str(p), "bytes": p.stat().st_size, "resident_bytes": resident.get(p)} for p in largest]}


def report(roots):
    libc = _libc()
    files = files_under(roots)
    if libc is None:
        return {"supported": False, "reason": f"platform {sys.platform}"}
    out = summarize(files, {p: resident_bytes(p, libc) for p in files})
    out.update(supported=True, fs_type={str(r): fs_type(r) for r in roots}, meminfo_cached_kib=meminfo_cached_kib())
    return out


def evict(roots):
    if not hasattr(os, "posix_fadvise") or not sys.platform.startswith("linux"):
        return {"supported": False, "reason": f"platform {sys.platform}"}
    os.sync()
    failed = []
    for p in files_under(roots):
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as exc:
            failed.append(f"{p}: {exc}")
        finally:
            os.close(fd)
    out = report(roots)
    out["fadvise_failed"] = failed[:10]
    out["evicted"] = out["unknown_files"] == 0 and out["resident_fraction"] is not None and out["resident_fraction"] < 0.05
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("cmd", choices=("report", "evict"))
    p.add_argument("roots", nargs="+")
    p.add_argument("--json", type=Path, required=True)
    a = p.parse_args(argv)
    out = report(a.roots) if a.cmd == "report" else evict(a.roots)
    a.json.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out.get(k) for k in ("supported", "files", "bytes", "resident_fraction", "evicted", "fs_type")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
