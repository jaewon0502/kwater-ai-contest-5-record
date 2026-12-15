"""Build knn/corpus.npz, the kNN term's corpus (big/vision_terms27.py, format kw_knn_v1). Mac, dev-only.

    KW_DATA_DIR=../06_코드/data .venv/bin/python tools/build_knn_corpus.py --out ../06_코드_big/dist/p10/knn/corpus.npz \
        --tower ../06_코드_big/dist/p10/knn/siglip2

Rows: the cached SigLIP2-512 pooled embeddings of the 1,045 provided photos (data/emb/siglip2-so400m-512@ceea1cba__
stretch512-slow/val/pooled.npy, ids.json order), L2-normalised. Labels: data/val/all/truth.jsonl read with
kw.scoring.load_truth, the hazard keys over ALL_CODES, then the MAJOR_CODES columns (kw.expa.run.load_dataset's rule).
Only counts are printed. meta records the source files (paths relative to the project folder) with their sha256, the
embedding cache's meta.json, and the tower's sha256 when --tower is given. A sidecar corpus.npz.sha256.json is written.
"""
import argparse
import datetime
import json
import os
import sys
import unicodedata
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from big import vision_terms27 as vt  # noqa: E402
from kw import scoring  # noqa: E402
from kw.paths import DATA, VAL_DIR  # noqa: E402
from kw.rt.codes import ALL_CODES, MAJOR_CODES  # noqa: E402

EMB_NAME = "siglip2-so400m-512@ceea1cba__stretch512-slow"


def labels(truth_path, image_ids):
    """(n, 8) uint8 in MAJOR_CODES order for image_ids, as kw.expa.run.load_dataset builds y."""
    gold = scoring.load_truth(truth_path)
    if set(gold) != set(image_ids):
        raise SystemExit(f"{truth_path} and the embedding ids list different photos")
    truth = np.array([[code in gold[i]["hazards"] for code in ALL_CODES] for i in image_ids], dtype=bool)
    return truth[:, [ALL_CODES.index(code) for code in MAJOR_CODES]].astype(np.uint8)


def project_relative(path):
    """The path relative to the project folder (no user name in the shipped meta); NFC on both sides, since macOS
    hands out Korean folder names in either normal form."""
    path = Path(unicodedata.normalize("NFC", str(Path(path).resolve())))
    base = Path(unicodedata.normalize("NFC", str(REPO.parent.resolve())))
    return os.path.relpath(path, base) if base in path.parents else path.name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--emb-dir", type=Path, default=DATA / "emb" / EMB_NAME / "val")
    ap.add_argument("--truth", type=Path, default=VAL_DIR / "all" / "truth.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tower", type=Path, help="the exported tower folder: its config and sha256 go into meta")
    args = ap.parse_args(argv)

    pooled = np.load(args.emb_dir / "pooled.npy", allow_pickle=False)
    image_ids = json.loads((args.emb_dir / "ids.json").read_text(encoding="utf-8"))["image_ids"]
    emb_meta = json.loads((args.emb_dir / "meta.json").read_text(encoding="utf-8"))
    if pooled.shape != (len(image_ids), 1152) or emb_meta.get("encoder") != "siglip2-so400m-512":
        raise SystemExit(f"unexpected embedding cache: {pooled.shape}, {emb_meta.get('encoder')}")
    y = labels(args.truth, image_ids)
    sources = {project_relative(p): vt.sha256_file(p) for p in
               (args.emb_dir / "pooled.npy", args.emb_dir / "ids.json", args.emb_dir / "meta.json", args.truth)}
    meta = {"encoder": "siglip2-so400m-512", "hf_name": emb_meta.get("hf_name"), "revision": emb_meta.get("revision"),
            "feature": "pooled (pooler_output, the MAP head), L2-normalised", "preproc": emb_meta.get("preproc_tag"),
            "image_size": 512, "sources": sources, "embedding_meta": emb_meta,
            "labels": "truth.jsonl hazards keys over ALL_CODES -> MAJOR_CODES columns (kw.expa.run.load_dataset)",
            "built": datetime.date.today().isoformat(), "tool": "tools/build_knn_corpus.py"}
    if args.tower is not None:
        side = json.loads(vt.sidecar_path(args.tower / "model.safetensors").read_text(encoding="utf-8"))
        meta["tower"] = {"sha256": side["sha256"], "bytes": side["bytes"],
                         "config": json.loads((args.tower / "config.json").read_text(encoding="utf-8"))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    side = vt.write_corpus(args.out, pooled, y, image_ids, meta)
    norms = np.linalg.norm(pooled.astype(np.float64), axis=1)
    print(json.dumps({"out": str(args.out), "bytes": side["bytes"], "sha256": side["sha256"], "rows": len(image_ids),
                      "dim": int(pooled.shape[1]), "raw_norm_min": round(float(norms.min()), 3),
                      "raw_norm_max": round(float(norms.max()), 3),
                      "positives_per_code": dict(zip(MAJOR_CODES, y.sum(0).tolist())),
                      "photos_without_code": int((y.sum(1) == 0).sum())}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
