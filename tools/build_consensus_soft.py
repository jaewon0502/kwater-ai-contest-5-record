"""c1 member of the B200 bundle (02_검증/다음개선_조사_20261201/p10_design.md §2b): organizer-consensus soft targets.

    python tools/build_consensus_soft.py --out DIR [--emb EMB_DIR] [--train TRAIN] [--folds FOLDS] [--json SUMMARY]

For each run (f0, f1, f2: the rows outside that fold; all: every row) and each of its training photos i:
    q_c(i) = sum_j w_ij y_c(j) over the k = 10 nearest other training photos j by cosine similarity of the SigLIP2-512
             pooled embeddings, w = softmax(sim / T), T = 0.05; i itself is never its own neighbour, and photos of the
             held-out fold are never neighbours (no fold leak)
    t_c(i) = 0.7 y_c(i) + 0.3 q_c(i)   for c in fall_height, slip_trip, struck_by_lifting, other
Writes DIR/soft_{f0,f1,f2,all}.jsonl ({"sample_id", "targets", "source"}, the kw.soft_targets format), each checked
with kw.soft_targets.load_soft_targets(..., allow_positive_below_one=True) against that run's own training rows.
Label positives go below 1 (0.7 + 0.3 q), so the recipe passes --soft-allow-positive.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw import paths  # noqa: E402
from kw.rt import header  # noqa: E402

CODES = ("fall_height", "slip_trip", "struck_by_lifting", "other")
K, T, LAM = 10, 0.05, 0.3
EMB = paths.DATA / "emb" / "siglip2-so400m-512@ceea1cba__stretch512-slow" / "val"
SOURCE = "c1 organizer consensus: t = 0.7 y + 0.3 q, q = SigLIP2-512 pooled kNN label mean (k 10, T 0.05) over this run's training rows"


def knn_q(emb, labels, k=K, temp=T):
    """q[i] = softmax(sim/T)-weighted label mean of the k nearest other rows (cosine on L2-normalised rows)."""
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sim = e @ e.T
    np.fill_diagonal(sim, -np.inf)
    idx = np.argsort(-sim, axis=1)[:, :k]
    s = np.take_along_axis(sim, idx, axis=1) / temp
    w = np.exp(s - s.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    return np.einsum("ik,ikc->ic", w, labels[idx])


def build(out_dir, emb_dir=EMB, train_path=None, folds_path=None):
    from kw.soft_targets import load_soft_targets
    from kw.train_lora import decision_answers, load_fold_of, load_rows, select_rows
    train_path = train_path or paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl"
    folds_path = folds_path or REPO / "splits" / "folds_v1_k3_seed42.json"
    rows = load_rows(train_path)
    codes = list(header.header_codes())
    answers = {r["sample_id"]: a for r, a in zip(rows, decision_answers(rows))}
    image_ids = json.loads((Path(emb_dir) / "ids.json").read_text())["image_ids"]
    pooled = np.load(Path(emb_dir) / "pooled.npy").astype(np.float64)
    with open(paths.VAL_DIR / "idmap.csv", encoding="utf-8") as f:
        to_sid = {r["image_id"]: r["sample_id"] for r in csv.DictReader(f)}
    emb_of = {to_sid[i]: pooled[n] for n, i in enumerate(image_ids) if i in to_sid}
    missing = [r["sample_id"] for r in rows if r["sample_id"] not in emb_of]
    if missing:
        raise SystemExit(f"{len(missing)} training rows have no embedding (e.g. {missing[0]})")
    fold_of, n_folds = load_fold_of(folds_path)
    col = [codes.index(c) for c in CODES]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"k": K, "T": T, "lam": LAM, "codes": CODES, "emb": str(emb_dir), "runs": {}}
    for run, holdout in [(f"f{k}", k) for k in range(n_folds)] + [("all", None)]:
        run_rows = select_rows(rows, fold_of, holdout)
        sids = [r["sample_id"] for r in run_rows]
        y = np.array([[float(answers[s][j]) for j in col] for s in sids])
        q = knn_q(np.stack([emb_of[s] for s in sids]), y)
        t = np.clip((1 - LAM) * y + LAM * q, 0.0, 1.0)
        path = out_dir / f"soft_{run}.jsonl"
        path.write_text("".join(json.dumps({"sample_id": s, "targets": {c: round(float(t[i, n]), 6) for n, c in enumerate(CODES)},
                                            "source": SOURCE}) + "\n" for i, s in enumerate(sids)), encoding="utf-8")
        loaded, skipped = load_soft_targets(path, run_rows, [answers[s] for s in sids], codes, allow_positive_below_one=True)
        assert len(loaded) == len(sids) and skipped == 0, (run, len(loaded), skipped)
        pos, neg = y == 1, y == 0
        summary["runs"][run] = {"rows": len(sids), "holdout": holdout,
                                "per_code": {c: {"positives": int(pos[:, n].sum()),
                                                 "mean_t_positive": round(float(t[pos[:, n], n].mean()), 4) if pos[:, n].any() else None,
                                                 "mean_t_negative": round(float(t[neg[:, n], n].mean()), 4),
                                                 "negatives_t_ge_0.1": int((t[neg[:, n], n] >= 0.1).sum())}
                                             for n, c in enumerate(CODES)}}
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="c1 organizer-consensus soft targets (SigLIP2-512 kNN)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--emb", type=Path, default=EMB)
    ap.add_argument("--train", type=Path)
    ap.add_argument("--folds", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    summary = build(args.out, args.emb, args.train, args.folds)
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
