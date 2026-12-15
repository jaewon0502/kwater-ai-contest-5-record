"""Runtime-path kNN embeddings against the corpus rows of the same photos (big/vision_terms27.py). Dev-only.

    .venv/bin/python tools/knn_equivalence.py --root ../06_코드_big/dist/p10 --images ../06_코드/data/val/fold0/images \
        --n 8 --device cpu --dtype float32

Takes the first N photos of --images by sorted file name (image_id = file stem, each must be a corpus row), embeds them
through the runtime's own functions (decode_items -> KnnTerm.embed: exif/RGB, PIL bilinear 512 stretch, slow-processor
arithmetic, SiglipVisionModel from the exported tower, pooler_output, L2) and reports
    cosine to the photo's own corpus row (min / median / max; the target is min >= --min-cos, 0.999),
    whether each photo's top-1 neighbour in the corpus is itself,
    max |K(runtime embedding) - K(corpus row)| with and without self-exclusion,
    and, unless --no-compute-terms, that compute_terms gives the same K as the decomposed path.
Exit status 0 when min cosine >= --min-cos and every top-1 is the photo itself, 1 otherwise. On the L4 run it with
--device cuda --dtype float16 (and float32) to measure the fp16 drift knn.md risk 5 asks for.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from big import vision_terms27 as vt  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True, help="folder the corpus / tower paths are relative to")
    ap.add_argument("--corpus", default="knn/corpus.npz")
    ap.add_argument("--tower", default="knn/siglip2")
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--batch-size", type=int, default=vt.BATCH_SIZE)
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--no-compute-terms", action="store_true")
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args(argv)

    conf = {"corpus": args.corpus, "tower": args.tower}
    term = vt.KnnTerm(conf, args.root)
    photos = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:args.n]
    items = [(p.stem, str(p)) for p in photos]
    missing = [i for i, _ in items if i not in term.row_of]
    if missing:
        raise SystemExit(f"{len(missing)} photos are not corpus rows: {missing[:3]}")
    dev, dt = vt.resolve_device(args.device, args.dtype)

    t0 = time.monotonic()
    decoded, bad = vt.decode_items(items, term.keys())
    t1 = time.monotonic()
    ids = [i for i, _ in items if i in decoded]
    emb, failures, secs = term.embed(ids, decoded, dev, dt, args.batch_size)
    failures.update(bad)
    rows = {i: term.emb[term.row_of[i]].astype(np.float64) for i in emb}
    cos = {i: float(emb[i] @ rows[i]) for i in emb}
    live = term.search(emb)
    live_self = term.search(emb, exclude_ids="self")
    ref = term.search(rows)
    ref_self = term.search(rows, exclude_ids="self")
    dk = max(float(np.abs(live[i]["K"] - ref[i]["K"]).max()) for i in emb) if emb else None
    dk_self = max(float(np.abs(live_self[i]["K"] - ref_self[i]["K"]).max()) for i in emb) if emb else None
    top1_self = {i: live[i]["top1"][1] == i for i in emb}
    report = {"device": dev, "dtype": str(dt).replace("torch.", ""), "photos": [i for i, _ in items],
              "n_embedded": len(emb), "failures": failures,
              "cos_min": min(cos.values()) if cos else None, "cos_median": float(np.median(list(cos.values()))) if cos else None,
              "cos_max": max(cos.values()) if cos else None, "cos": cos,
              "top1_is_self": all(top1_self.values()) and len(top1_self) == len(items),
              "top1_cos_runtime": {i: live[i]["top1"][0] for i in emb},
              "top2_cos_runtime_excluding_self": {i: live_self[i]["top1"][0] for i in emb},
              "max_abs_dK": dk, "max_abs_dK_excluding_self": dk_self,
              "seconds": {"decode": round(t1 - t0, 3), **secs,
                          "embed_per_photo": round(secs["embed"] / max(1, len(emb)), 3)},
              "corpus_sha256": term.corpus_sha256, "tower_sha256": term.tower_sha256}
    if not args.no_compute_terms:
        terms, stats = vt.compute_terms(items, {"knn": conf}, args.root, device=dev, dtype=dt,
                                        batch_size=args.batch_size)
        same = [i for i in emb if i in terms and np.allclose(terms[i]["knn"], live[i]["K"], rtol=0, atol=1e-9)]
        report["compute_terms"] = {"same_K_as_decomposed": len(same) == len(emb) == len(terms),
                                   "n_terms": len(terms), "seconds": stats["seconds"], "notes": stats["notes"]}
    report["pass"] = bool(report["cos_min"] is not None and report["cos_min"] >= args.min_cos and report["top1_is_self"])
    text = json.dumps(report, indent=1, ensure_ascii=False)
    print(text)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
