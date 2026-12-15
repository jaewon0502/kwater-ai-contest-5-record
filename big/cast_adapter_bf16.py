"""fp32 PEFT adapter folder -> bf16 copy: the cast of big/sandbox_train27.sh step 4 (the python heredoc under the
"# epoch adapters as bf16" comment, same code) as a script. Dev-only (not shipped). CPU is enough.

The fold-0 run (code 47fd93d) kept only the fp32 epoch tar; its bf16 copy dist/l4_inputs/f0_e3_bf16.tar was made by
hand on the Mac on 11/29 with no command kept (docs/27B_재현.md step 6-1). Re-made with this code on 2026-11-30:
adapter_model.safetensors sha256 556830a786308f53... equal, side files equal (the tar bytes differ: mtimes).

    # fp32 epoch tar (one top folder, e.g. epoch-3/) -> tar of <folder>-bf16/ (what big/sandbox_l4.sh takes)
    python big/cast_adapter_bf16.py --src-tar dist/big27/mirror/epoch-3.tar --out-tar dist/l4_inputs/f0_e3_bf16.tar
    # same cast, then compare every file's sha256 with an existing bf16 tar instead of writing one
    python big/cast_adapter_bf16.py --src-tar dist/big27/mirror/epoch-3.tar --check dist/l4_inputs/f0_e3_bf16.tar
    # folder -> folder (exactly the sandbox step)
    python big/cast_adapter_bf16.py --src-dir RUN/epoch-3 --out-dir RUN/epoch-3-bf16
"""
import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path


def cast_dir(src, dst):
    """big/sandbox_train27.sh step 4 (bf16 heredoc): every *.safetensors as bf16 (metadata format pt), every other
    file copied."""
    import torch
    from safetensors.torch import load_file, save_file
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.name.endswith(".safetensors"):
            save_file({k: v.to(torch.bfloat16).contiguous() for k, v in load_file(str(f)).items()}, str(dst / f.name),
                      metadata={"format": "pt"})
        elif f.is_file():
            shutil.copy2(f, dst / f.name)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tar_digests(path):
    with tarfile.open(path) as t:
        return {m.name.removeprefix("./"): hashlib.sha256(t.extractfile(m).read()).hexdigest()
                for m in t.getmembers() if m.isfile()}


def main():
    p = argparse.ArgumentParser()
    s = p.add_mutually_exclusive_group(required=True)
    s.add_argument("--src-tar", type=Path, help="fp32 adapter tar with one top folder")
    s.add_argument("--src-dir", type=Path, help="fp32 adapter folder")
    o = p.add_mutually_exclusive_group(required=True)
    o.add_argument("--out-tar", type=Path)
    o.add_argument("--out-dir", type=Path)
    o.add_argument("--check", type=Path, help="existing bf16 tar to compare with (nothing is written outside a temp dir)")
    a = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="kw_cast_") as tmp:
        tmp = Path(tmp)
        if a.src_tar:
            with tarfile.open(a.src_tar) as t:
                tops = {m.name.removeprefix("./").split("/")[0] for m in t.getmembers() if m.name.strip("./")}
                if len(tops) != 1:
                    raise SystemExit(f"{a.src_tar}: expected one top folder, found {sorted(tops)}")
                t.extractall(tmp / "src", filter="data")
            name = tops.pop()
            src = tmp / "src" / name
        else:
            src, name = a.src_dir, a.src_dir.name
        if a.out_dir:
            cast_dir(src, a.out_dir)
            print(json.dumps({"out_dir": str(a.out_dir), "files": {f.name: sha(f) for f in sorted(a.out_dir.iterdir())}}, indent=1))
            return 0
        out = tmp / f"{name}-bf16"
        cast_dir(src, out)
        mine = {f"{out.name}/{f.name}": sha(f) for f in sorted(out.iterdir()) if f.is_file()}
        if a.check:
            have = tar_digests(a.check)
            same = mine == have
            print(json.dumps({"check": str(a.check), "identical_files": same,
                              "differ": sorted(k for k in set(mine) | set(have) if mine.get(k) != have.get(k)),
                              "files": mine}, ensure_ascii=False, indent=1))
            return 0 if same else 1
        a.out_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(a.out_tar, "w") as t:
            t.add(out, arcname=out.name)
        print(json.dumps({"out_tar": str(a.out_tar), "files": mine}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
