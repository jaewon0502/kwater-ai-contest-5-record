"""Gemini plan item 4 (planning 12/02): clean an external set (AI Hub 71407 crops) before training.

    python tools/ext_dedupe.py --ext EXT_DIR --out OUT_DIR [--thresh 0.93] [--weights-dir SIGLIP2_DIR] [--device auto]

EXT_DIR holds head_labels.jsonl, train_ext.jsonl and crops/<sample_id>.jpg (labeler L1' / XL output). Every crop is
embedded with the SigLIP2-so400m-512 vision tower (pooled, the loader and eval preprocessing of tools/train_img_clf.py,
which match the provided-photo cache data/emb/siglip2-so400m-512@ceea1cba__stretch512-slow to cos >= 0.9999997).
Two rules, cosine on L2-normalised pooled embeddings:
  1. consecutive frames: inside one video (sample_id without its last _frame part), positive frames first, then frame
     order; a frame is dropped when it is above --thresh to a frame of the same video already kept, so when duplicates
     disagree the positive one stays (planning 12/02, the scenario rule "unsure means positive");
  2. near the organizer set: a crop above --thresh to any provided training photo (the cached embeddings) is dropped.
OUT_DIR gets head_labels.jsonl and train_ext.jsonl with only the kept rows (same lines, same order), crops/ as
symlinks to the kept crops, embeddings.npy + embeddings_ids.json (every crop, for audit) and report.json (counts per
rule, code and role). Counts only: no photo or label text leaves the files.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw import paths  # noqa: E402

THRESH = 0.93
ORG_EMB = paths.DATA / "emb" / "siglip2-so400m-512@ceea1cba__stretch512-slow" / "val"


def video_key(sample_id):
    """AH71407_H-220805_A26_N-01_001_0005 -> (AH71407_H-220805_A26_N-01_001, 5)."""
    head, _, frame = sample_id.rpartition("_")
    return (head, int(frame)) if frame.isdigit() else (sample_id, 0)


def select(ids, emb, org, thresh=THRESH, positive=None):
    """(kept ids, dropped {id: reason}). emb rows follow ids; org: provided-photo embeddings (rows); all L2-normalised.
    positive: ids whose label is positive (visited first inside their video, so a duplicate pair keeps the positive)."""
    positive = positive or set()
    dropped = {}
    near = (emb @ org.T).max(axis=1) if len(org) else np.full(len(ids), -1.0)
    for i, sid in enumerate(ids):
        if near[i] > thresh:
            dropped[sid] = "near_organizer"
    by_video = {}
    for i, sid in enumerate(ids):
        by_video.setdefault(video_key(sid)[0], []).append(i)
    for rows in by_video.values():
        kept = []
        for i in sorted(rows, key=lambda r: (ids[r] not in positive, video_key(ids[r])[1])):
            if ids[i] in dropped:
                continue
            if kept and float((emb[kept] @ emb[i]).max()) > thresh:
                dropped[ids[i]] = "consecutive_duplicate"
                continue
            kept.append(i)
    return [s for s in ids if s not in dropped], dropped


def embed(crop_paths, weights_dir=None, device="auto", batch_size=8):
    import torch
    from tools import train_img_clf as clf
    spec = clf.BACKBONES["siglip2"]
    wdir, _src = clf.resolve_weights(spec, weights_dir, allow_download=False)
    pp = clf.read_preprocess(wdir, spec)
    dev = clf.pick_device(device)
    model = clf.build_backbone(spec, wdir).to(dev).eval()
    out = []
    with torch.no_grad():
        for n in range(0, len(crop_paths), batch_size):
            x = torch.stack([clf.eval_transform(clf.load_photo(p), pp) for p in crop_paths[n:n + batch_size]]).to(dev)
            out.append(model(pixel_values=x).pooler_output.float().cpu().numpy())
    e = np.concatenate(out) if out else np.zeros((0, 1152), dtype=np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def run(ext, out, thresh=THRESH, weights_dir=None, device="auto", org_dir=ORG_EMB, embed_fn=embed, reuse=False):
    ext, out = Path(ext), Path(out)
    heads = [json.loads(l) for l in (ext / "head_labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [h["sample_id"] for h in heads]
    cache = out / "embeddings.npy"
    if reuse and cache.is_file() and json.loads((out / "embeddings_ids.json").read_text()) == ids:
        emb = np.load(cache).astype(np.float64)          # the embeddings of an earlier run on the same rows
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    else:
        emb = embed_fn([ext / "crops" / f"{s}.jpg" for s in ids], weights_dir, device)
    org = np.load(Path(org_dir) / "pooled.npy").astype(np.float64)
    org = org / np.linalg.norm(org, axis=1, keepdims=True)
    positive = {h["sample_id"] for h in heads if h.get("role") == "pos"}
    kept, dropped = select(ids, emb.astype(np.float64), org, thresh, positive)
    for old in (out / "crops").glob("*.jpg") if (out / "crops").is_dir() else []:
        if old.stem not in set(kept):
            old.unlink()                                  # a rerun with another rule: drop links no longer kept
    keep = set(kept)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    for name in ("head_labels.jsonl", "train_ext.jsonl"):
        lines = [l for l in (ext / name).read_text(encoding="utf-8").splitlines() if l.strip()]
        (out / name).write_text("".join(l + "\n" for l in lines if json.loads(l)["sample_id"] in keep), encoding="utf-8")
    for s in kept:
        link = out / "crops" / f"{s}.jpg"
        if not link.exists():
            link.symlink_to((ext / "crops" / f"{s}.jpg").resolve())
    np.save(out / "embeddings.npy", emb.astype(np.float16))
    (out / "embeddings_ids.json").write_text(json.dumps(ids) + "\n", encoding="utf-8")
    role = {h["sample_id"]: (h.get("code"), h.get("role")) for h in heads}
    count = lambda sids: {f"{c}:{r}": sum(role[s] == (c, r) for s in sids) for c, r in sorted(set(role.values()), key=str)}  # noqa: E731
    report = {"thresh": thresh, "rows": len(ids), "kept": len(kept),
              "dropped": {why: sum(v == why for v in dropped.values()) for why in ("near_organizer", "consecutive_duplicate")},
              "kept_by_code_role": count(kept), "dropped_by_code_role": count(list(dropped)),
              "train_ext_kept": sum(1 for _ in (out / "train_ext.jsonl").read_text().splitlines()),
              "videos": len({video_key(s)[0] for s in ids}), "videos_kept": len({video_key(s)[0] for s in kept})}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="dedupe an external set (consecutive frames, near the organizer set)")
    ap.add_argument("--ext", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thresh", type=float, default=THRESH)
    ap.add_argument("--weights-dir", type=Path)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--reuse-embeddings", action="store_true", help="use OUT/embeddings.npy of an earlier run on the same rows")
    args = ap.parse_args(argv)
    print(json.dumps(run(args.ext, args.out, args.thresh, args.weights_dir, args.device, reuse=args.reuse_embeddings),
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
