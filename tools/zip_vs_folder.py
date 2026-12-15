"""Compare a submission ZIP with a `sha256sum` listing of a submission folder (made elsewhere, e.g. Colab).

    .venv/bin/python tools/zip_vs_folder.py dist/v1b_normal.zip data/expb/rehearsal/v1b/folder_sha256_normal.txt

Dev-only. The listing has lines "<sha256>  ./<path>" (colab/rehearse_v1.sh writes them). Every ZIP entry
must appear in the listing with the same sha256 and vice versa. Exit 0 when they match, 1 otherwise.
"""

import hashlib
import sys
import zipfile


def zip_hashes(path):
    out = {}
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            digest = hashlib.sha256()
            with z.open(info) as handle:
                for block in iter(lambda: handle.read(1 << 24), b""):
                    digest.update(block)
            out[info.filename] = digest.hexdigest()
    return out


def listing_hashes(path):
    out = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            digest, name = line.rstrip("\n").split(None, 1)
            name = name.lstrip("*")
            out[name[2:] if name.startswith("./") else name] = digest
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    z, f = zip_hashes(argv[0]), listing_hashes(argv[1])
    only_zip, only_folder = sorted(set(z) - set(f)), sorted(set(f) - set(z))
    differ = sorted(n for n in set(z) & set(f) if z[n] != f[n])
    print(f"ZIP {len(z)} files · folder {len(f)} files · same {len(set(z) & set(f)) - len(differ)}")
    for label, names in (("ZIP only", only_zip), ("folder only", only_folder), ("different", differ)):
        if names:
            print(f"{label}: {', '.join(names[:20])}{' …' if len(names) > 20 else ''}")
    ok = not (only_zip or only_folder or differ)
    print("MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
