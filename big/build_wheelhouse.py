"""Build wheelhouse/ + requirements.lock for the ExLlamaV3 test submission (run online, on the Colab VM).

    python big/build_wheelhouse.py --out SUBMISSION_DIR

* Every wheel is downloaded by exact file name and checked against the sha256 written here
  (resolved on the Mac on 2026-11-29 with pip download --python-version 3.12 for Linux x86-64).
* The ExLlamaV3 release wheel is named exllamav3-1.6.7+cu128.torch2.11.0-cp312-...: the "+" is outside
  the file-name characters the rules allow ([A-Za-z0-9_.-]). It is repacked without the local version
  label (same files, version 1.6.7, dist-info renamed, RECORD rewritten) as exllamav3-1.6.7-cp312-cp312-
  linux_x86_64.whl.
* Packages already in the scoring image (torch, numpy, pillow, safetensors, tokenizers, pyyaml,
  typing-extensions) are not shipped: they satisfy ExLlamaV3's requirements as they are.
Writes SUBMISSION_DIR/wheelhouse/*.whl, SUBMISSION_DIR/requirements.lock and prints one JSON line.
"""

import argparse
import base64
import hashlib
import json
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

EXL3 = {
    "name": "exllamav3", "version": "1.6.7",
    "file": "exllamav3-1.6.7+cu128.torch2.11.0-cp312-cp312-linux_x86_64.whl",
    "url": "https://github.com/turboderp-org/exllamav3/releases/download/v1.6.7/"
           "exllamav3-1.6.7%2Bcu128.torch2.11.0-cp312-cp312-linux_x86_64.whl",
    "sha256": "84f48c3449dc045a80dd30d5710054ac8afe854a335a0f6f97559d16bf5edce5",
    "size": 163446913,
}
DEPS = [  # (name, version, file, sha256)
    ("annotated-types", "0.8.0", "annotated_types-0.8.0-py3-none-any.whl",
     "f072f4d804ea359e4eaf198b1af7a8b0943881a87f31bb764f8bf219bb9419e0"),
    ("llguidance", "1.9.1", "llguidance-1.9.1-cp39-abi3-manylinux_2_31_x86_64.whl",
     "dfac6021d9c4c5ef16b3a1d336c05ca5e8208ff30dec29d1c63ebcafbee3a346"),
    ("marisa-trie", "1.4.1", "marisa_trie-1.4.1-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
     "4d51bdd22a7238ef4d681effd7c224a267ddae054b64b1cec9ce95bbcd2b6a88"),
    ("markdown-it-py", "4.3.0", "markdown_it_py-4.3.0-py3-none-any.whl",
     "7aa1511a46c39138de78d9eba92ce47e63124d8003fc98b3a351909e04239efa"),
    ("mdurl", "0.1.2", "mdurl-0.1.2-py3-none-any.whl",
     "84008a41e51615a49fc9966191ff91509e3c40b939176e643fd50a5c2196b8f8"),
    ("ninja", "1.13.2", "ninja-1.13.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
     "65a24341b5ac09fcadcc37082660be40a94174e51a937fabf6e2cae26225fa2c"),
    ("pydantic", "2.14.4", "pydantic-2.14.4-py3-none-any.whl",
     "653a2ad9f6d8858529c77c72717d0ea991d6c6837fe683246b2f4b2bbfc3fadc"),
    ("pydantic-core", "2.50.5", "pydantic_core-2.50.5-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
     "470bbc2495367f60d3ca849a8039e4c164701d10637e7743f4427d92651bdb6d"),
    ("pygments", "2.21.0", "pygments-2.21.0-py3-none-any.whl",
     "2363c69b61c4a97c838da3b130dcd6468f4848992b21a82f2a63ec34377137d9"),
    ("rich", "15.0.0", "rich-15.0.0-py3-none-any.whl",
     "33bd4ef74232fb73fe9279a257718407f169c09b78a87ad3d296f548e27de0bb"),
    ("typing-inspection", "0.4.5", "typing_inspection-0.4.5-py3-none-any.whl",
     "bc210535442b39e1bf2805e0c7a17dfd6a4ace760c84c7f7d16245d23a6b1c39"),
]
NAME_OK = re.compile(r"^[A-Za-z0-9_.-]+$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, target):
    request = urllib.request.Request(url, headers={"User-Agent": "wheel-fetch"})
    with urllib.request.urlopen(request, timeout=600) as response, open(target, "wb") as sink:
        while block := response.read(1 << 20):
            sink.write(block)


def pypi_url(name, version, file):
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=60) as response:
        data = json.load(response)
    for entry in data["urls"]:
        if entry["filename"] == file:
            return entry["url"]
    raise RuntimeError(f"{file} is not on PyPI for {name}=={version}")


def record_hash(data):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def repack(source, target, version):
    """source wheel -> target wheel with METADATA Version = version and the dist-info folder renamed."""
    with zipfile.ZipFile(source) as src:
        names = src.namelist()
        old = next(n.split("/")[0] for n in names if n.split("/")[0].endswith(".dist-info"))
        new = f"{old.split('-')[0]}-{version}.dist-info"
        records = []
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                if info.filename == f"{old}/RECORD":
                    continue
                data = src.read(info.filename)
                name = info.filename
                if name.startswith(old + "/"):
                    name = new + name[len(old):]
                    if name == f"{new}/METADATA":
                        data, n = re.subn(rb"(?m)^Version: .*$", f"Version: {version}".encode(), data, count=1)
                        if n != 1:
                            raise RuntimeError("METADATA has no Version line")
                out = zipfile.ZipInfo(name, date_time=info.date_time)
                out.external_attr = info.external_attr
                out.compress_type = zipfile.ZIP_DEFLATED
                dst.writestr(out, data)
                if not name.endswith("/"):
                    records.append(f"{name},{record_hash(data)},{len(data)}")
            records.append(f"{new}/RECORD,,")
            out = zipfile.ZipInfo(f"{new}/RECORD", date_time=(2026, 11, 13, 0, 0, 0))
            out.compress_type = zipfile.ZIP_DEFLATED
            dst.writestr(out, "\n".join(records) + "\n")
    return old, new


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", default="")
    args = parser.parse_args(argv)
    out = Path(args.out)
    house = out / "wheelhouse"
    house.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else house
    cache.mkdir(parents=True, exist_ok=True)
    started = time.time()
    lines, shipped = [], []
    for name, version, file, digest in DEPS:
        path = house / file
        if not path.is_file() or sha256(path) != digest:
            fetch(pypi_url(name, version, file), path)
        got = sha256(path)
        if got != digest:
            raise SystemExit(f"sha256 mismatch for {file}: {got}")
        lines.append(f"{name}=={version} --hash=sha256:{digest}")
        shipped.append({"file": file, "bytes": path.stat().st_size, "sha256": digest})
    raw = cache / EXL3["file"]
    if not raw.is_file() or sha256(raw) != EXL3["sha256"]:
        fetch(EXL3["url"], raw)
    if sha256(raw) != EXL3["sha256"]:
        raise SystemExit("sha256 mismatch for the ExLlamaV3 release wheel")
    target = house / f"exllamav3-{EXL3['version']}-cp312-cp312-linux_x86_64.whl"
    old, new = repack(raw, target, EXL3["version"])
    if raw.parent == house:
        raw.unlink()
    digest = sha256(target)
    lines.append(f"exllamav3=={EXL3['version']} --hash=sha256:{digest}")
    shipped.append({"file": target.name, "bytes": target.stat().st_size, "sha256": digest,
                    "repacked_from": EXL3["file"], "release_sha256": EXL3["sha256"], "dist_info": [old, new]})
    bad = [p.name for p in house.iterdir() if not NAME_OK.match(p.name)]
    if bad:
        raise SystemExit(f"file names outside [A-Za-z0-9_.-]: {bad}")
    (out / "requirements.lock").write_text("\n".join(sorted(lines)) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "seconds": round(time.time() - started, 1), "wheels": shipped,
                      "total_bytes": sum(w["bytes"] for w in shipped)}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
