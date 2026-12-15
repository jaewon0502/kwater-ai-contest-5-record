"""The original bf16 rows of lm_head for the header's " Y" / " N" tokens, for exl3gen's exact_yn_head (2-1).

    python -m big.extract_yn_head --model-dir /work/models/Qwen3.8-27B --out yn_head.safetensors
    python -m big.extract_yn_head --repo Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
        --out yn_head.safetensors          # reads only the two rows (HTTP range requests on the Hub file)

Writes "rows" (2, hidden) bfloat16 and "ids" [y_id, n_id] (int64), plus a JSON line with the sha256 of the
output and where the rows came from (for assets.json). The token ids default to the header plan's (" Y" 783,
" N" 443 in the Qwen3.8 tokenizer); pass --tokenizer to look them up instead.
Run where the weights may go (Colab, an HF sandbox): it reads model weights.
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

KEY = "lm_head.weight"


def _header(read):
    n = struct.unpack("<Q", read(0, 8))[0]
    return n, json.loads(read(8, n))


def rows_from_reader(read, ids):
    n, header = _header(read)
    meta = header[KEY]
    if meta["dtype"] != "BF16":
        raise SystemExit(f"{KEY} is {meta['dtype']}, expected BF16")
    rows_total, hidden = meta["shape"]
    start = 8 + n + meta["data_offsets"][0]
    out = []
    for i in ids:
        if not 0 <= i < rows_total:
            raise SystemExit(f"token id {i} outside {rows_total} rows")
        out.append(read(start + i * hidden * 2, hidden * 2))
    return out, hidden


def main(argv=None):
    p = argparse.ArgumentParser(description="original lm_head rows of the y/n tokens")
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--repo")
    p.add_argument("--revision")
    p.add_argument("--ids", default="783,443", help="y_id,n_id")
    p.add_argument("--tokenizer", type=Path, help="tokenizer.json: take the ids of ' Y' and ' N' from it")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    ids = [int(x) for x in args.ids.split(",")]
    if args.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.tokenizer))
        ids = [tok.encode(" Y", add_special_tokens=False).ids, tok.encode(" N", add_special_tokens=False).ids]
        if any(len(x) != 1 for x in ids):
            raise SystemExit(f"' Y' / ' N' are not single tokens: {ids}")
        ids = [x[0] for x in ids]

    if args.model_dir:
        index = json.loads((args.model_dir / "model.safetensors.index.json").read_text())
        shard = args.model_dir / index["weight_map"][KEY]
        with open(shard, "rb") as f:
            def read(offset, size):
                f.seek(offset)
                return f.read(size)
            raw, hidden = rows_from_reader(read, ids)
        source = {"model_dir": str(args.model_dir), "shard": shard.name}
    else:
        if not (args.repo and args.revision):
            raise SystemExit("give --model-dir, or --repo with --revision")
        import requests
        from huggingface_hub import hf_hub_download, hf_hub_url
        index = json.loads(Path(hf_hub_download(args.repo, "model.safetensors.index.json", revision=args.revision)).read_text())
        url = hf_hub_url(args.repo, index["weight_map"][KEY], revision=args.revision)
        session = requests.Session()

        def read(offset, size):
            r = session.get(url, headers={"Range": f"bytes={offset}-{offset + size - 1}"}, timeout=60)
            r.raise_for_status()
            if len(r.content) != size:
                raise SystemExit(f"range read returned {len(r.content)} bytes, wanted {size}")
            return r.content
        raw, hidden = rows_from_reader(read, ids)
        source = {"repo": args.repo, "revision": args.revision, "shard": index["weight_map"][KEY]}

    import torch
    from safetensors.torch import save_file
    rows = torch.stack([torch.frombuffer(bytearray(b), dtype=torch.bfloat16) for b in raw])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file({"rows": rows.contiguous(), "ids": torch.tensor(ids, dtype=torch.int64)}, str(args.out))
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps({"out": str(args.out), "sha256": digest, "ids": ids, "hidden": hidden, **source}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
