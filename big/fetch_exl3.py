"""Fetch and verify the EXL3 4.00bpw folder shipped in the 27B ZIP (model/). Dev-only (not shipped).

The Mac download on 11/29 (models/Qwen3.8-27B-exl3-4.00bpw, dist/model_download.log) left no command and no hash
list in the repository. The 17 hashes below are those of the folder shipped in kwater_27b_v1.zip
(dist/zip27/folder_sha256_mac.txt, ./model/*), so --verify on that same copy only shows it has not changed since.
What ties the copy to the Hub is the download record huggingface_hub left in its .cache/huggingface/download/*.metadata
(commit 113cf7ab... and the etag of every file): the three LFS files (the two weight shards and tokenizer.json) equal
their etag, which is the sha256, and the other 14, stored in git, equal theirs as git blob ids (sha1 of
"blob <size>\\0" + bytes); 17 of 17, checked 2026-11-30 (02_검증/토큰개선_20261130/통합_문서/v2/check_exl3_etags.py).
The download path (--out) of this script has not been run.

    python big/fetch_exl3.py --out models/Qwen3.8-27B-exl3-4.00bpw          # download at the pinned revision, then verify
    python big/fetch_exl3.py --verify models/Qwen3.8-27B-exl3-4.00bpw       # verify only (no network)

Provenance (what the repository can and cannot say)
    repo      turboderp/Qwen3.8-27B-exl3, branch 4.00bpw, commit 113cf7ab958054860e43fb7f3063b1af19171095
    made by   the repository owner (turboderp), not by this team; quantization_config.json: exl3 1.4.2, 4.0 bits,
              head 6 bits, calibration 250 rows x 2048 columns, codebook mul1 (calibration data not checked)
    licence   model card front matter "apache-2.0"; LICENSE file byte-identical to Qwen/Qwen3.8-27B's (sha256 bbedc3fd...)
    base      not recorded by the quantizer (quantization_config.json names no base commit). tokenizer.json, merges.txt,
              vocab.json, LICENSE, preprocessor_config.json equal the training revision 37561816... (models/Qwen3.8-27B-meta);
              chat_template.jinja and tokenizer_config.json do not (the training revision has {% generation %} blocks and a
              response_template the EXL3 copy lacks), so the EXL3 files may have been made from an earlier commit of
              Qwen/Qwen3.8-27B. Whether the weights differ between those commits was not checked (needs the Hub history).
              big/exl3gen.py writes the chat template itself, so the template difference does not reach the output.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ID = "turboderp/Qwen3.8-27B-exl3"
REVISION = "113cf7ab958054860e43fb7f3063b1af19171095"
EXPECTED = {
    ".gitattributes": "34448b82c17d60fec9b65b1f093c115ddbaadc04beb1b0140b6bfed2e012a930",
    "LICENSE": "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
    "README.md": "57e4bdb258ee1a7d2635c5174ebd4e56abe392505cdb5f8bbb356b0dc4293641",
    "chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    "config.json": "dab9abc478e1b1b928ef354f27a26fc90e8191a4a3ce5f3d19aa21558216b267",
    "crc32.txt": "b42dd291f5f98b05807e458f5b47849969a9b3326acbf0c97d28b05826740b83",
    "generation_config.json": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "model-00001-of-00002.safetensors": "b1e7fcc53a2bb211460ebb65e329cdb7a5af8bd819dcbcd89e06f0ccc041e590",
    "model-00002-of-00002.safetensors": "c6d72f51b0cd99510239b264fef37bc26c950e6843f35421ce4830d4f87f8c05",
    "model.safetensors.index.json": "c3111b8308db5396b1eed054967cf7dfbfc2508764f8813aebbaaf4a05860bc2",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "quantization_config.json": "c85767fc0bd991d1b7ddebe52feeb9a556216883de2cdb3f679ce85f989e29e0",
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def verify(folder):
    folder = Path(folder)
    got = {n: sha(folder / n) if (folder / n).is_file() else None for n in EXPECTED}
    extra = sorted(p.name for p in folder.iterdir() if p.is_file() and p.name not in EXPECTED)
    bad = sorted(n for n in EXPECTED if got[n] != EXPECTED[n])
    print(json.dumps({"folder": str(folder), "files": len(EXPECTED), "ok": not bad, "mismatch_or_missing": bad,
                      "extra_files": extra}, ensure_ascii=False, indent=1))
    return 0 if not bad else 1


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out")
    g.add_argument("--verify")
    a = p.parse_args()
    if a.verify:
        return verify(a.verify)
    from huggingface_hub import snapshot_download
    snapshot_download(REPO_ID, revision=REVISION, local_dir=a.out, allow_patterns=sorted(EXPECTED))
    return verify(a.out)


if __name__ == "__main__":
    sys.exit(main())
