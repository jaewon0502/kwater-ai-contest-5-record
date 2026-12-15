"""Fold-0 checks on this Mac after an HF fold-0 job (prereg_seed2.md 2-0, prereg_ext27.md 2-0). Dev-only; text records.

    python tools/fold0_gate.py envcheck --here RAW --record RAW [--json OUT]
    python tools/fold0_gate.py harm --b0 RAW --cand RAW [--average] --min X [--json OUT]

Both compare macro AP×70 on the photos the two records share (kw.infer_cls_v2 measures fold 0 on the 347 training-row
photos; the HF B0 record and kw.infer_val have all 348; the s2f0 envcheck of 11/30 stopped on that difference), and
refuse fewer than MIN_COMMON shared photos or a missing header probability.
envcheck  |here − record| <= 0.3 → pass, else stop_env.
harm      cand (or, with --average, the per-photo mean of b0 and cand) − b0 >= X → continue, else stop_harm.
          Readings: per-code AP difference, bootstrap (2,000, seed 0), and per code the mean P(Y) on label-negative and
          label-positive photos for b0 and cand (a prior shift shows as a rise on the negatives).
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
from kw.rt.codes import MAJOR_CODES  # noqa: E402
from tools import next27_compare as nc  # noqa: E402

ENV_MAX, MIN_COMMON, N_BOOT = 0.3, 340, 2000


def _probs(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            hp = r.get("header_probs") or {}
            if not all(isinstance(hp.get(c), (int, float)) for c in MAJOR_CODES):
                raise SystemExit(f"{path}: {r['image_id']} 머리줄 확률이 빠졌습니다")
            out[r["image_id"]] = [float(hp[c]) for c in MAJOR_CODES]
    return out


def _truth(ids):
    gold = {}
    for line in (paths.VAL_DIR / "all" / "truth.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["image_id"]] = set(r.get("hazards") or {})
    return np.array([[int(c in gold[i]) for c in MAJOR_CODES] for i in ids])


def common(a, b):
    """(ids, A, B, y) on the photos both records have, in sorted order."""
    pa, pb = _probs(a), _probs(b)
    ids = sorted(set(pa) & set(pb))
    if len(ids) < MIN_COMMON:
        raise SystemExit(f"공통 사진이 {len(ids)}장뿐입니다 ({a}, {b})")
    return ids, np.array([pa[i] for i in ids]), np.array([pb[i] for i in ids]), _truth(ids), (len(pa), len(pb))


def macro(y, p):
    return nc._macro(nc._ap(y, p))


def boot(y, a, b):
    rng = np.random.default_rng(0)
    present = [j for j in range(y.shape[1]) if y[:, j].any()]
    d = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if all(y[i, j].any() for j in present):
            d.append(macro(y[i], a[i]) - macro(y[i], b[i]))
    return {"lo": round(float(np.percentile(d, 2.5)), 3), "hi": round(float(np.percentile(d, 97.5)), 3), "n": len(d)}


def cmd_envcheck(args):
    ids, here, rec, y, n = common(args.here, args.record)
    diff = macro(y, here) - macro(y, rec)
    return {"rule": f"|here − record| <= {ENV_MAX} macro AP×70 on the shared photos", "photos": len(ids),
            "photos_each": {"here": n[0], "record": n[1]}, "here": round(macro(y, here), 3), "record": round(macro(y, rec), 3),
            "diff": round(diff, 3), "verdict": "pass" if abs(diff) <= ENV_MAX else "stop_env"}


def prior_shift(y, p):
    neg = {c: (round(float(p[y[:, j] == 0, j].mean()), 4) if (y[:, j] == 0).any() else None) for j, c in enumerate(MAJOR_CODES)}
    pos = {c: (round(float(p[y[:, j] == 1, j].mean()), 4) if (y[:, j] == 1).any() else None) for j, c in enumerate(MAJOR_CODES)}
    return {"mean_p_label_negative": neg, "mean_p_label_positive": pos}


def cmd_harm(args):
    ids, b0, cand, y, n = common(args.b0, args.cand)
    test = (b0 + cand) / 2 if args.average else cand
    diff = macro(y, test) - macro(y, b0)
    per = {c: (None if a is None or b is None else round(a - b, 4)) for c, a, b in zip(MAJOR_CODES, nc._ap(y, test), nc._ap(y, b0))}
    report = {"rule": (f"{'mean(b0, cand)' if args.average else 'cand'} − b0 >= {args.min} macro AP×70 on the shared photos "
                       "→ continue, else stop_harm"),
              "verdict": "continue" if diff >= args.min else "stop_harm", "photos": len(ids),
              "photos_each": {"b0": n[0], "cand": n[1]},
              "macro_ap70": {"b0": round(macro(y, b0), 3), "cand": round(macro(y, cand), 3),
                             **({"mean": round(macro(y, test), 3)} if args.average else {})},
              "diff": round(diff, 3), "boot": boot(y, test, b0), "per_code_ap_diff": per,
              "reading_prior_shift": {"b0": prior_shift(y, b0), "cand": prior_shift(y, cand)}}
    if args.average:
        report["reading_cand_alone_minus_b0"] = round(macro(y, cand) - macro(y, b0), 3)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("envcheck")
    e.add_argument("--here", type=Path, required=True)
    e.add_argument("--record", type=Path, required=True)
    e.add_argument("--json", type=Path)
    h = sub.add_parser("harm")
    h.add_argument("--b0", type=Path, required=True)
    h.add_argument("--cand", type=Path, required=True)
    h.add_argument("--average", action="store_true", help="b0 와 cand 의 평균을 b0 와 견줌 (시드2)")
    h.add_argument("--min", type=float, required=True, help="이 값 이상이면 continue")
    h.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    report = cmd_envcheck(args) if args.cmd == "envcheck" else cmd_harm(args)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"VERDICT {report['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
