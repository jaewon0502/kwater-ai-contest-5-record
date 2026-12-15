"""Phase 2-2 of LoRA_cls_v2: the 200-photo set that decides whether a teacher is usable, and that decision.

    KW_DATA_DIR=<data> python tools/cls_v2_teacher.py select --json SET.json
    KW_DATA_DIR=<data> python tools/cls_v2_teacher.py screen --set SET.json --teacher TEACHER.jsonl [--json OUT]

Pre-registered in 02_검증/분류_v2_20261130/prereg_2-2.md (written before any teacher is run).

select  200 photos of the 1,045 out-of-fold photos, in a fixed order (sha256 of "cls_v2_teacher_set:" + image_id),
        by quota: 60 with two or more codes, 40 with other alone, 25 with struck_by_lifting alone, 35 with one other
        major code, 40 with no code. Only ids and counts are written; no photo is opened.
screen  TEACHER.jsonl has one line per photo: {"image_id": ..., "probs": {code: P(Y) for the 8 major codes}}. On the
        set, against the original labels, with the 27B OOF header probabilities on the same photos as the reference:
          a  weak codes: mean AP over other and struck_by_lifting, teacher − 27B > 0;
          b  second codes: recall@k on photos with two or more codes (k = the photo's number of label codes;
             share of label codes among the top-k probabilities), teacher − 27B >= +0.05;
          c  sanity: teacher macro AP over the 8 codes >= 27B's − 0.10.
        PASS = c and (a or b). Paired photo bootstraps (2,000, seed 0) of a and b are reported, not used.
        Reading only: label-negative (photo, code) pairs with teacher P > 0.85 per 200 photos (the soft-target rule
        needs two teachers to agree on those).
Text records only. Dev-only (not shipped).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw.rt.codes import MAJOR_CODES  # noqa: E402

QUOTA = (("multi", 60), ("other_only", 40), ("struck_only", 25), ("one_other_code", 35), ("none", 40))
WEAK = ("other", "struck_by_lifting")
A_MIN, B_MIN, C_MAX_DROP, HIGH_P = 0.0, 0.05, 0.10, 0.85
N_BOOT, SEED = 2000, 0


def _key(image_id):
    return hashlib.sha256(("cls_v2_teacher_set:" + image_id).encode()).hexdigest()


def group_of(codes):
    if len(codes) >= 2:
        return "multi"
    if not codes:
        return "none"
    return {"other": "other_only", "struck_by_lifting": "struck_only"}.get(codes[0], "one_other_code")


def select(ids, y):
    """[(image_id, group)] of the set, quota order; y (n, 8) bool in MAJOR_CODES order."""
    order = sorted(range(len(ids)), key=lambda i: _key(ids[i]))
    picked = []
    for group, n in QUOTA:
        rows = [i for i in order if group_of([c for c, v in zip(MAJOR_CODES, y[i]) if v]) == group][:n]
        if len(rows) < n:
            raise ValueError(f"{group}: {len(rows)} < {n}")
        picked += [(ids[i], group) for i in rows]
    return picked


def _ap(y, p):
    from sklearn.metrics import average_precision_score
    return [float(average_precision_score(y[:, j], p[:, j])) if y[:, j].any() else None for j in range(y.shape[1])]


def recall_at_k(y, p):
    multi = np.flatnonzero(y.sum(1) >= 2)
    if not len(multi):
        return float("nan")
    out = []
    for i in multi:
        k = int(y[i].sum())
        top = set(np.argsort(-p[i], kind="stable")[:k].tolist())
        out.append(len(top & set(np.flatnonzero(y[i]).tolist())) / k)
    return float(np.mean(out))


def weak_ap(y, p):
    idx = [MAJOR_CODES.index(c) for c in WEAK]
    aps = _ap(y[:, idx], p[:, idx])
    return float(np.mean([a for a in aps if a is not None]))


def macro_ap(y, p):
    aps = [a for a in _ap(y, p) if a is not None]
    return float(np.mean(aps))


def screen(y, p_teacher, p_27b):
    a = weak_ap(y, p_teacher) - weak_ap(y, p_27b)
    b = recall_at_k(y, p_teacher) - recall_at_k(y, p_27b)
    c = macro_ap(y, p_teacher) - macro_ap(y, p_27b)
    rng = np.random.default_rng(SEED)
    boot_a, boot_b = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if not all(y[i][:, MAJOR_CODES.index(w)].any() for w in WEAK):
            continue
        boot_a.append(weak_ap(y[i], p_teacher[i]) - weak_ap(y[i], p_27b[i]))
        boot_b.append(recall_at_k(y[i], p_teacher[i]) - recall_at_k(y[i], p_27b[i]))
    high = int(((p_teacher > HIGH_P) & ~y).sum())
    ok_a, ok_b, ok_c = a > A_MIN, b >= B_MIN, c >= -C_MAX_DROP
    pct = lambda v, q: round(float(np.nanpercentile(v, q)), 4)  # noqa: E731
    return {
        "rule": f"PASS = c and (a or b); a: weak-code AP diff > {A_MIN}; b: recall@k diff >= {B_MIN}; c: macro AP diff >= -{C_MAX_DROP}",
        "verdict": "pass" if ok_c and (ok_a or ok_b) else "fail",
        "a_weak_ap": {"teacher": round(weak_ap(y, p_teacher), 4), "b27": round(weak_ap(y, p_27b), 4), "diff": round(a, 4),
                      "ok": bool(ok_a), "boot": [pct(boot_a, 2.5), pct(boot_a, 97.5)]},
        "b_recall_at_k_multi": {"teacher": round(recall_at_k(y, p_teacher), 4), "b27": round(recall_at_k(y, p_27b), 4),
                                "diff": round(b, 4), "ok": bool(ok_b), "boot": [pct(boot_b, 2.5), pct(boot_b, 97.5)]},
        "c_macro_ap": {"teacher": round(macro_ap(y, p_teacher), 4), "b27": round(macro_ap(y, p_27b), 4), "diff": round(c, 4),
                       "ok": bool(ok_c)},
        "reading_label_negative_high_p_per_200": round(200 * high / len(y), 1),
        "n_photos": int(len(y)), "n_multi": int((y.sum(1) >= 2).sum()),
    }


def load_27b():
    from tools import cls_v2_band as band
    from kw.expa import run as expa
    y, prob, _pred, _thr, _ = band.load(band.OOF)
    ds = expa.load_dataset()
    rows = np.flatnonzero(np.isin(ds.folds["k3"], [0, 1, 2]))
    ids = [ds.image_ids[i] for i in rows]
    return ids, y, prob


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--json", type=Path, required=True)
    q = sub.add_parser("screen")
    q.add_argument("--set", type=Path, required=True)
    q.add_argument("--teacher", type=Path, required=True)
    q.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    ids, y, prob = load_27b()
    if args.cmd == "select":
        picked = select(ids, y)
        row = {i: n for n, i in enumerate(ids)}
        sub_y = y[[row[i] for i, _g in picked]]
        out = {"rule": "quota " + ", ".join(f"{g} {n}" for g, n in QUOTA) + "; order sha256('cls_v2_teacher_set:' + image_id)",
               "image_ids": [i for i, _g in picked], "groups": {g: n for g, n in QUOTA},
               "positives_per_code": dict(zip(MAJOR_CODES, sub_y.sum(0).astype(int).tolist()))}
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in out.items() if k != "image_ids"}, ensure_ascii=False))
        return 0
    chosen = json.loads(args.set.read_text(encoding="utf-8"))["image_ids"]
    teacher = {}
    for line in args.teacher.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            teacher[r["image_id"]] = [float(r["probs"][c]) for c in MAJOR_CODES]
    missing = [i for i in chosen if i not in teacher]
    if missing:
        raise SystemExit(f"교사 기록에 없는 사진 {len(missing)}장 (예: {missing[0]})")
    row = {i: n for n, i in enumerate(ids)}
    idx = [row[i] for i in chosen]
    report = screen(y[idx], np.array([teacher[i] for i in chosen]), prob[idx])
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"VERDICT {report['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
