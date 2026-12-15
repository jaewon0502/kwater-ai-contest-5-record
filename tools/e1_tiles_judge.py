"""E1 tile re-view (02_검증/타일재검_E1_20261201/prereg_e1_tiles.md): target list, G-INF judgement and the null
simulation, on the 52.19 EXL3 OOF raws. Dev-only (not shipped); text records only, no photo is opened.

    python tools/e1_tiles_judge.py targets [--json OUT]                      # target photos, tile boxes, control list
    python tools/e1_tiles_judge.py judge --tiles 0=RAW --tiles 1=RAW --tiles 2=RAW --control RAW [--json OUT]
    python tools/e1_tiles_judge.py nullsim [--draws 200] [--json OUT]

Primary arm (prereg §8, changed before any tile value for the 22-minute limit): photos above 393,216 px, ordered by
min_abs_d (the smallest |logit p − logit t_k| over the 8 codes, t_k the fold's nested threshold), the first
floor(0.25 × photos of the fold) per fold; 2×2 tiles with 10% overlap; z = 0.5·logit p_full + 0.5·mean logit p_tile on the 8 codes
of target photos; nested thresholds refitted with the shipped rule (tools/q21b_judge.nested_candidate). G-INF: strict
Δ >= +0.6, group bootstrap (idmap group_id, 2,000, seed 0) 2.5% > 0, lenient Δ >= 0, no code below −0.5 point
(70/8 × F1 difference).
"""
import argparse
import csv
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw import paths  # noqa: E402
from kw.rt.codes import MAJOR_CODES  # noqa: E402

BUDGET_PX = 393216
DELTA, W_TILE, OVERLAP, SHARE = 0.693, 0.5, 0.10, 0.25
PRIMARY = "top25_d"
STRICT_MIN, LENIENT_MIN, CODE_MIN = 0.6, 0.0, -0.5
CONTROL_N, CONTROL_MAX = 50, 0.01
N_BOOT, SEED, CLIP = 2000, 0, 1e-6
OOF = REPO.parent / "06_코드_big" / "dist" / "oof27" / "oof_raw"
EV27 = REPO.parent / "06_코드_big" / "dist" / "ev27"


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), CLIP, 1 - CLIP)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def tile_boxes(width, height, overlap=OVERLAP):
    """2×2 tiles whose neighbours overlap by `overlap` of the photo side: [x0, y0, x1, y1] in pixels, order
    top-left, top-right, bottom-left, bottom-right."""
    tw, th = math.ceil((1 + overlap) / 2 * width), math.ceil((1 + overlap) / 2 * height)
    return [[x0, y0, x0 + tw, y0 + th] for y0 in (0, height - th) for x0 in (0, width - tw)]


# ----------------------------------------------------------------------------- base records

class Base:
    """The 52.19 judgement: ds, full-length probabilities and nested decisions, rows of folds 0-2, sizes, groups."""

    def __init__(self, oof=OOF):
        from kw.expa import run as expa
        from tools import q21b_judge as qj
        self.qj = qj
        self.ds = expa.load_dataset()
        self.fold_all = np.asarray(self.ds.folds["k3"])
        self.prob_all = self._load(oof)
        self.rows = np.flatnonzero(np.isin(self.fold_all, [0, 1, 2]))
        self.ids = [self.ds.image_ids[i] for i in self.rows]
        self.fold = self.fold_all[self.rows]
        y_all = np.asarray(self.ds.y)
        major = [list(self.ds.codes).index(c) for c in MAJOR_CODES] if y_all.shape[1] != len(MAJOR_CODES) else list(range(8))
        self.y = y_all[self.rows][:, major].astype(bool)
        size, group = {}, {}
        with open(paths.VAL_DIR / "idmap.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                size[r["image_id"]] = (int(r["width"]), int(r["height"]))
                group[r["image_id"]] = r["group_id"]
        self.wh = np.array([size[i] for i in self.ids])
        groups = [group[i] for i in self.ids]
        self.group_index = {g: np.flatnonzero(np.array(groups) == g) for g in dict.fromkeys(groups)}
        self.pred, self.per_fold = self.nested(self.prob)
        self.thr = np.array([[self.per_fold[k]["thresholds"][c] for c in MAJOR_CODES] for k in self.fold])

    def _load(self, oof):
        with tempfile.TemporaryDirectory() as tmp:
            for k in range(3):
                target = Path(tmp) / f"f{k}" / "hdr"
                target.mkdir(parents=True)
                (target / "raw.jsonl").write_bytes((Path(oof) / f"f{k}" / "hdr" / "raw.jsonl").read_bytes())
            prob, missing = self.qj.load_header(self.ds, self.fold_all, "f{fold}", "hdr", runs=Path(tmp))
        if missing:
            raise SystemExit(f"머리줄 확률이 빠진 기록 {len(missing)}개")
        return np.asarray(prob, dtype=np.float64)

    @property
    def prob(self):
        """(n, 8) probabilities of the rows of folds 0-2."""
        return self.prob_all[self.rows][:, :len(MAJOR_CODES)]

    def nested(self, prob_rows):
        """Shipped rule on (n, 8) row probabilities: (pred (n, 8) bool, per-fold thresholds)."""
        full = self.prob_all.copy()
        full[np.ix_(self.rows, range(len(MAJOR_CODES)))] = prob_rows
        pred, per_fold = self.qj.nested_candidate(self.ds, full, full, self.fold_all, fixed_weight=0.0)
        return np.asarray(pred)[self.rows][:, :len(MAJOR_CODES)].astype(bool), per_fold


def min_abs_d(base):
    return np.abs(logit(base.prob) - logit(base.thr)).min(1)


def scale(base):
    return np.sqrt(base.wh[:, 0] * base.wh[:, 1] / BUDGET_PX)


def _top_share(base, key, ascending):
    """Per fold, the first floor(SHARE × photos of the fold) photos above 393,216 px ordered by key (ties: image_id)."""
    px = base.wh[:, 0] * base.wh[:, 1]
    out = np.zeros(len(base.ids), dtype=bool)
    for k in (0, 1, 2):
        rows = [i for i in np.flatnonzero(base.fold == k) if px[i] > BUDGET_PX]
        rows.sort(key=lambda i: ((key[i] if ascending else -key[i]), base.ids[i]))
        out[rows[: int(SHARE * (base.fold == k).sum())]] = True
    return out


def targets(base, delta=DELTA, mode=PRIMARY):
    """(mask a, mask b, target mask) over the rows; mode top25_d (primary), top25_scale, a|b, a or b."""
    px = base.wh[:, 0] * base.wh[:, 1]
    a = px > 4 * BUDGET_PX
    b = (px > BUDGET_PX) & (min_abs_d(base) <= delta)
    if mode == "top25_d":
        return a, b, _top_share(base, min_abs_d(base), ascending=True)
    if mode == "top25_scale":
        return a, b, _top_share(base, scale(base), ascending=False)
    return a, b, {"a|b": a | b, "a": a, "b": b}[mode]


def combine(p_full, tile_logit, target, w=W_TILE, cols=None, pool="mean"):
    """Row probabilities after mixing: z = (1 − w) logit p_full + w pool_t(logit p_tile) on target rows (and `cols`).
    tile_logit is (n, 4, 8) with NaN on non-target rows."""
    z = logit(p_full).copy()
    r = np.flatnonzero(target)
    tr = tile_logit[r]
    tl = tr.max(axis=1) if pool == "max" else tr.mean(axis=1)
    cols = np.arange(len(MAJOR_CODES)) if cols is None else np.asarray(cols)
    z[np.ix_(r, cols)] = (1 - w) * z[np.ix_(r, cols)] + w * tl[:, cols]
    return sigmoid(z)


# ----------------------------------------------------------------------------- scoring

def _f1_per_code(y, pred, idx=None):
    if idx is not None:
        y, pred = y[idx], pred[idx]
    tp = (pred & y).sum(0)
    den = 2 * tp + (pred & ~y).sum(0) + (~pred & y).sum(0)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


def strict70(y, pred, idx=None):
    return 70.0 * float(_f1_per_code(y, pred, idx).mean())


def lenient70(y, pred, idx=None):
    from kw.expb_q18 import lenient_truth
    return strict70(lenient_truth(y, pred), pred, idx)


def ap70(y, prob):
    from sklearn.metrics import average_precision_score
    v = [average_precision_score(y[:, j], prob[:, j]) for j in range(y.shape[1]) if y[:, j].any()]
    return 70.0 * float(np.mean(v))


def boot_groups(base, a, b, n=N_BOOT, seed=SEED, groups=True):
    """Percentiles of strict(a) − strict(b) over resampled groups (or photos)."""
    rng = np.random.default_rng(seed)
    units = list(base.group_index.values()) if groups else [np.array([i]) for i in range(len(base.y))]
    d = []
    for _ in range(n):
        pick = rng.integers(0, len(units), len(units))
        idx = np.concatenate([units[i] for i in pick])
        d.append(strict70(base.y, a, idx) - strict70(base.y, b, idx))
    return {"lo": round(float(np.percentile(d, 2.5)), 3), "hi": round(float(np.percentile(d, 97.5)), 3),
            "mean": round(float(np.mean(d)), 3), "n": n}


def gate(base, prob, n_boot=N_BOOT, with_photo_boot=True):
    pred, per_fold = base.nested(prob)
    y, b0 = base.y, base.pred
    s, l_ = strict70(y, pred) - strict70(y, b0), lenient70(y, pred) - lenient70(y, b0)
    points = {c: round(70.0 / 8 * float(d), 3) for c, d in zip(MAJOR_CODES, _f1_per_code(y, pred) - _f1_per_code(y, b0))}
    bg = boot_groups(base, pred, b0, n=n_boot)
    ok = s >= STRICT_MIN and bg["lo"] > 0 and l_ >= LENIENT_MIN and min(points.values()) >= CODE_MIN
    out = {"verdict": "pass" if ok else "fail",
           "strict": {"cand": round(strict70(y, pred), 4), "base": round(strict70(y, b0), 4), "diff": round(s, 3), "boot_group": bg},
           "lenient": {"cand": round(lenient70(y, pred), 3), "base": round(lenient70(y, b0), 3), "diff": round(l_, 3)},
           "code_points": points, "worst_code_points": min(points.values()),
           "reading_ap70_diff": round(ap70(y, prob) - ap70(y, base.prob), 3),
           "reading_cells_changed": int((pred != b0).sum()),
           "reading_cells_changed_per_code": dict(zip(MAJOR_CODES, (pred != b0).sum(0).astype(int).tolist())),
           "thresholds": {str(k): v["thresholds"] for k, v in per_fold.items()}}
    if with_photo_boot:
        out["reading_boot_photo"] = boot_groups(base, pred, b0, n=n_boot, groups=False)
    return out, pred


# ----------------------------------------------------------------------------- commands

def cmd_targets(args):
    base = Base()
    arms = {m: targets(base, mode=m)[2] for m in (PRIMARY, "top25_scale", "a|b")}
    t = arms[PRIMARY]
    union = np.logical_or.reduce(list(arms.values()))
    near_cells = np.abs(logit(base.prob) - logit(base.thr)) <= DELTA
    d, sc = min_abs_d(base), scale(base)
    per_fold = {str(k): {"photos": int((base.fold == k).sum()),
                         **{m: int((v & (base.fold == k)).sum()) for m, v in arms.items()},
                         "union": int((union & (base.fold == k)).sum()),
                         "primary_max_min_abs_d": round(float(d[t & (base.fold == k)].max()), 3)} for k in (0, 1, 2)}
    jobs = []
    for i in np.flatnonzero(union):
        w, h = (int(v) for v in base.wh[i])
        jobs.append({"image_id": base.ids[i], "fold": int(base.fold[i]), "width": w, "height": h, "boxes": tile_boxes(w, h),
                     "min_abs_d": round(float(d[i]), 4), "scale": round(float(sc[i]), 4),
                     "arms": [m for m, v in arms.items() if v[i]]})
    control = []
    for k in (0, 1, 2):
        ids_k = sorted(j["image_id"] for j in jobs if j["fold"] == k and PRIMARY in j["arms"])
        control += ids_k[: CONTROL_N // 3 + (1 if k < CONTROL_N % 3 else 0)]
    tile_px = np.array([(bx[2] - bx[0]) * (bx[3] - bx[1]) for j in jobs if PRIMARY in j["arms"] for bx in j["boxes"][:1]])
    return {"rule": ("primary top25_d: photos > 393,216 px by min_abs_d ascending, floor(0.25 x photos) per fold; "
                     "jobs = union with top25_scale and a|b (exploratory); 2x2 tiles, 10% overlap"),
            "n_photos": len(base.ids), "n_primary": int(t.sum()), "n_union": int(union.sum()), "n_tiles_union": int(4 * union.sum()),
            "per_fold": per_fold,
            "band_cells": {"all": int(near_cells.sum()), "in_primary": int(near_cells[t].sum()),
                           "per_code_all": dict(zip(MAJOR_CODES, near_cells.sum(0).astype(int).tolist())),
                           "per_code_in_primary": dict(zip(MAJOR_CODES, near_cells[t].sum(0).astype(int).tolist()))},
            "primary_tiles_still_downscaled": int((tile_px > BUDGET_PX).sum()), "control_image_ids": control, "jobs": jobs}


def _tile_matrix(base, tile_raws, target):
    """(n, 4, 8) logits of the tiles of target rows, NaN elsewhere, and the target photos with a missing tile; refuses
    unreadable records. A record's "box", when present, must be tile_boxes(W, H)[tile] (prereg §1 geometry)."""
    pos = {i: n for n, i in enumerate(base.ids)}
    out = np.full((len(base.ids), 4, len(MAJOR_CODES)), np.nan)
    bad_boxes = []
    for path in dict.fromkeys(tile_raws.values()):
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            hp = r.get("header_probs") or {}
            if r["image_id"] not in pos or not all(isinstance(hp.get(c), (int, float)) for c in MAJOR_CODES):
                raise SystemExit(f"{path}: 타일 기록이 이상합니다 ({r.get('image_id')})")
            i, j = pos[r["image_id"]], int(r["tile"])
            if "box" in r and [int(v) for v in r["box"]] != tile_boxes(*(int(v) for v in base.wh[i]))[j]:
                bad_boxes.append(r["image_id"])
            out[i, j] = logit([hp[c] for c in MAJOR_CODES])
    missing = [base.ids[i] for i in np.flatnonzero(target) if np.isnan(out[i]).any()]
    if bad_boxes:
        raise SystemExit(f"타일 상자가 prereg 1절 기하(tile_boxes)와 다릅니다: {len(bad_boxes)}개 (예: {bad_boxes[0]})")
    return out, missing


def control_check(base, control_raw):
    pos = {i: n for n, i in enumerate(base.ids)}
    d = []
    for line in Path(control_raw).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            p = np.array([r["header_probs"][c] for c in MAJOR_CODES])
            d.append(np.abs(p - base.prob[pos[r["image_id"]]]))
    d = np.array(d)
    return {"photos": len(d), "mean_abs_dp": round(float(d.mean()), 5), "max_abs_dp": round(float(d.max()), 4),
            "ok": bool(len(d) >= CONTROL_N and d.mean() <= CONTROL_MAX)}


def permutation_null(base, prob_full, tl, target, observed, n=200, seed=SEED):
    """Share of 200 within-fold, within-code shuffles of Δz over target rows with strict Δ >= observed."""
    rng = np.random.default_rng(seed)
    z0 = logit(prob_full)
    dz = np.zeros_like(z0)
    r_all = np.flatnonzero(target)
    dz[r_all] = W_TILE * (tl[r_all].mean(axis=1) - z0[r_all])
    hits = []
    for _ in range(n):
        z = z0.copy()
        for k in (0, 1, 2):
            r = np.flatnonzero(target & (base.fold == k))
            for c in range(len(MAJOR_CODES)):
                z[r, c] = z0[r, c] + dz[rng.permutation(r), c]
        pred, _ = base.nested(sigmoid(z))
        hits.append(strict70(base.y, pred) - strict70(base.y, base.pred))
    return {"n": n, "share_ge_observed": round(float(np.mean(np.array(hits) >= observed)), 3),
            "p95": round(float(np.percentile(hits, 95)), 3)}


def cmd_judge(args):
    base = Base()
    _a, _b, t = targets(base)
    if len(args.tiles) == 1 and "=" not in args.tiles[0]:
        raws = {"all": args.tiles[0]}                  # one tiles.jsonl for every fold
    else:
        raws = dict(x.split("=", 1) for x in args.tiles)
        if sorted(raws) != ["0", "1", "2"]:
            raise SystemExit("--tiles 는 파일 하나 또는 fold 0, 1, 2 를 하나씩 받아야 합니다")
    tl, missing = _tile_matrix(base, raws, t)
    ctrl = control_check(base, args.control)
    report = {"prereg": "02_검증/타일재검_E1_20261201/prereg_e1_tiles.md", "n_target": int(t.sum()), "control": ctrl,
              "missing_tiles": missing[:20], "n_missing_tiles": len(missing)}
    if missing or not ctrl["ok"]:
        report["verdict"] = "invalid"
        return report
    main, pred = gate(base, combine(base.prob, tl, t))
    report.update(main)
    arms = {"Y3_max": dict(pool="max"), "Y4_w0.25": dict(w=0.25), "Y5_w0.75": dict(w=0.75),
            "Y6_fall_only": dict(cols=[MAJOR_CODES.index("fall_height")])}
    explo = {}
    for name, kw in arms.items():
        explo[name] = gate(base, combine(base.prob, tl, t, **kw), n_boot=500, with_photo_boot=False)[0]
    for name, mode in (("Y1_top25_scale", "top25_scale"), ("Y2_a_or_b", "a|b")):
        tm = targets(base, mode=mode)[2]
        if np.isnan(tl[tm]).any():
            explo[name] = None                          # tiles of that arm's photos were not measured
            continue
        explo[name] = gate(base, combine(base.prob, tl, tm), n_boot=500, with_photo_boot=False)[0]
    report["exploratory_not_judged"] = {k: {"verdict_if_primary": v["verdict"], "strict_diff": v["strict"]["diff"],
                                           "lenient_diff": v["lenient"]["diff"], "worst_code": v["worst_code_points"],
                                           "ap70_diff": v["reading_ap70_diff"]} if v else None for k, v in explo.items()}
    report["reading_permutation_null"] = permutation_null(base, base.prob, tl, t, main["strict"]["diff"])
    report["reading_ev27_control"] = ev27_control(base)
    return report


def ev27_control(base):
    """Nested strict of the ev27 re-run (same fold adapters, another run) against the OOF raws, when present."""
    try:
        recs = {}
        for k in (0, 1, 2):
            for line in (EV27 / f"ev_f{k}" / "raw.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if isinstance(r.get("header_probs"), dict):
                        recs[r["image_id"]] = [r["header_probs"][c] for c in MAJOR_CODES]
        prob = np.array([recs[i] for i in base.ids])
    except (OSError, KeyError):
        return None
    out, _ = gate(base, prob, n_boot=500, with_photo_boot=False)
    return {"strict_diff": out["strict"]["diff"], "lenient_diff": out["lenient"]["diff"], "boot_group": out["strict"]["boot_group"]}


def cmd_nullsim(args):
    base = Base()
    _a, _b, t = targets(base)
    rng = np.random.default_rng(args.seed)
    z0 = logit(base.prob)
    settings = [(s, 0.0) for s in (0.25, 0.5, 1.0, 2.0)] + [(0.5, -1.0), (0.5, 1.0)]
    out = {"prereg": "prereg_e1_tiles.md §5", "n_target": int(t.sum()), "draws": args.draws, "boot": 500, "settings": []}
    for sigma, bias in settings:
        passes, diffs, flips = 0, [], 0
        for _ in range(args.draws):
            tl = np.full((len(base.ids), 4, len(MAJOR_CODES)), np.nan)
            r = np.flatnonzero(t)
            tl[r] = z0[r][:, None, :] + bias + rng.normal(0.0, sigma, size=(len(r), 4, len(MAJOR_CODES)))
            g, _ = gate(base, combine(base.prob, tl, t), n_boot=500, with_photo_boot=False)
            passes += g["verdict"] == "pass"
            diffs.append(g["strict"]["diff"])
            flips += (np.sign(g["strict"]["diff"]) * np.sign(g["reading_ap70_diff"])) < 0
        out["settings"].append({"sigma": sigma, "bias": bias, "false_pass_rate": round(passes / args.draws, 4),
                                "strict_diff_mean": round(float(np.mean(diffs)), 3),
                                "strict_diff_p5_p95": [round(float(np.percentile(diffs, 5)), 3), round(float(np.percentile(diffs, 95)), 3)],
                                "ap_f1_sign_disagree": round(flips / args.draws, 4)})
    out["reading_rule"] = "false pass >= 5% in any setting → tell the planning session before data"
    out["flag"] = any(s["false_pass_rate"] >= 0.05 for s in out["settings"])
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("targets")
    a.add_argument("--json", type=Path)
    j = sub.add_parser("judge")
    j.add_argument("--tiles", action="append", required=True, metavar="RAW | FOLD=RAW")
    j.add_argument("--control", type=Path, required=True)
    j.add_argument("--json", type=Path)
    s = sub.add_parser("nullsim")
    s.add_argument("--draws", type=int, default=200)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    report = {"targets": cmd_targets, "judge": cmd_judge, "nullsim": cmd_nullsim}[args.cmd](args)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    short = {k: v for k, v in report.items() if k not in ("jobs", "thresholds")}
    print(json.dumps(short, ensure_ascii=False, indent=1)[:6000])
    if "verdict" in report:
        print(f"VERDICT {report['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
