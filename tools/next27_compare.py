"""Gates of the next 27B training run (03_계획/다음학습_설계/설계.md 4절): a candidate against the baseline B0.

    KW_DATA_DIR=../06_코드/data python tools/next27_compare.py ap --cand CAND_F0_RAW --base BASE_F0_RAW [--json out.json]
    KW_DATA_DIR=../06_코드/data python tools/next27_compare.py nested --cand 0=R0 --cand 1=R1 --cand 2=R2 \
        --base 0=B0 --base 1=B1 --base 2=B2 [--json out.json]

ap (fold-0 gate): macro AP×70 over the 8 major codes and the five-code AP×70 (fall, slip, caught, struck, other) of
two kw.infer_val header-only raw.jsonl files of the same fold (tools/q21_judge.py functions: same photos, same truth,
same sklearn call), the per-code AP difference, and a paired photo bootstrap (2,000 resamples, seed 0) of the
macro difference. GATE: candidate − base ≥ +1.0 macro AP×70 and five-code difference ≥ −1.0.

nested (3-fold gate): for each side, the nested out-of-fold decision of big/judge27.py select (per fold, thresholds =
foldmean of the other two folds, at most 3 codes, no fusion), its scores (all / core / core_main, as judge27), the
per-code F1 difference, and a paired photo bootstrap of the macro F1×70 difference with each side's nested decisions
fixed. GATE: all − all_base ≥ +1.5 and the bootstrap 2.5% point > 0. The same decisions are also scored under the
rev.94 multi-answer rule ("lenient": kw.expb_q18.lenient_truth, the reading used for 4B), with its own bootstrap on
the same resamples; reported alongside, the strict gate is unchanged.

Both print the numbers and the gate verdict; nothing here picks among variants. Reads text records only, never photos.
Dev-only (not shipped).
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw import paths  # noqa: E402
from kw.rt.codes import MAJOR_CODES  # noqa: E402

FIVE = ("fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting", "other")
N_BOOT, SEED = 2000, 0
GATE_AP, GATE_FIVE = 1.0, -1.0
GATE_NESTED = 1.5


def _ap(y, p):
    from sklearn.metrics import average_precision_score
    return [float(average_precision_score(y[:, j], p[:, j])) if y[:, j].any() else None for j in range(y.shape[1])]


def _macro(aps, codes=MAJOR_CODES):
    v = [a for a, c in zip(aps, MAJOR_CODES) if c in codes and a is not None]
    return 70.0 * sum(v) / len(v) if v else float("nan")      # no code with a positive photo: undefined


def cmd_ap(args):
    from tools import q21_judge as qj
    folds_file = args.folds_file or Path(os.environ.get("KW_FOLDS") or paths.SPLITS / "folds_v1_k3_seed42.json")
    ids = qj.fold_photos(args.fold, folds_file, paths.VAL_DIR / "idmap.csv")
    y = np.array(qj.truth_matrix(ids, paths.VAL_DIR / "all" / "truth.jsonl"))
    pc, mc = qj.probability_matrix(args.cand, ids)
    pb, mb = qj.probability_matrix(args.base, ids)
    pc, pb = np.array(pc), np.array(pb)
    ac, ab = _ap(y, pc), _ap(y, pb)
    rng = np.random.default_rng(SEED)
    present = [j for j in range(y.shape[1]) if y[:, j].any()]      # codes without a positive stay out of the macro
    diffs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(ids), len(ids))
        if not all(y[idx, j].any() for j in present):
            continue
        diffs.append(_macro(_ap(y[idx], pc[idx])) - _macro(_ap(y[idx], pb[idx])))
    diffs = np.array(diffs) if diffs else np.array([np.nan])
    d_macro = _macro(ac) - _macro(ab)
    d_five = _macro(ac, FIVE) - _macro(ab, FIVE)
    report = {
        "fold": args.fold, "n_photos": len(ids), "missing_header_probs": {"cand": mc, "base": mb},
        "cand": {"macro_ap70": round(_macro(ac), 3), "five_ap70": round(_macro(ac, FIVE), 3)},
        "base": {"macro_ap70": round(_macro(ab), 3), "five_ap70": round(_macro(ab, FIVE), 3)},
        "diff": {"macro_ap70": round(d_macro, 3), "five_ap70": round(d_five, 3),
                 "per_code_ap": {c: (None if a is None or b is None else round(a - b, 4)) for c, a, b in zip(MAJOR_CODES, ac, ab)}},
        "boot_macro_diff": {"mean": round(float(diffs.mean()), 3), "lo": round(float(np.percentile(diffs, 2.5)), 3),
                            "hi": round(float(np.percentile(diffs, 97.5)), 3), "n": int(np.isfinite(diffs).sum())},
        "gate": {"rule": f"macro diff >= +{GATE_AP} and five-code diff >= {GATE_FIVE}",
                 "pass": bool(d_macro >= GATE_AP and d_five >= GATE_FIVE)},
    }
    return report


def _nested(ds, fold, raws):
    from tools import q21b_judge as qj
    with tempfile.TemporaryDirectory() as tmp:
        for k, path in raws.items():
            target = Path(tmp) / f"f{k}" / "hdr"
            target.mkdir(parents=True)
            (target / "raw.jsonl").write_bytes(Path(path).read_bytes())
        prob, missing = qj.load_header(ds, fold, "f{fold}", "hdr", runs=tmp)
    pred, per_fold = qj.nested_candidate(ds, prob, prob, fold, fixed_weight=0.0)
    return pred, qj.scores_block(ds, pred), per_fold, missing


def macro_f1_70(y, pred, idx=None):
    """Mean over the 8 major codes of 2tp / (2tp + fp + fn), times 70 (a code with no positive and no prediction
    counts 0, as when sklearn's f1 meets an empty class; checked against judge27's score on the full rows)."""
    if idx is not None:
        y, pred = y[idx], pred[idx]
    tp = (pred & (y == 1)).sum(0)
    fp = (pred & (y == 0)).sum(0)
    fn = (~pred & (y == 1)).sum(0)
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return 70.0 * float(f1.mean())


def cmd_nested(args):
    from kw.expa import run as expa
    ds = expa.load_dataset()
    fold = ds.folds["k3"]
    cand = dict(x.split("=", 1) for x in args.cand)
    base = dict(x.split("=", 1) for x in args.base)
    if sorted(cand) != ["0", "1", "2"] or sorted(base) != ["0", "1", "2"]:
        raise SystemExit("--cand 와 --base 는 fold 0, 1, 2 를 하나씩 받아야 합니다")
    pc, sc, fc, mc = _nested(ds, fold, cand)
    pb, sb, fb, mb = _nested(ds, fold, base)
    rows = np.flatnonzero(np.isin(fold, [0, 1, 2]))
    major = [list(ds.codes).index(c) for c in MAJOR_CODES] if hasattr(ds, "codes") else list(range(len(MAJOR_CODES)))
    y = np.asarray(ds.y)[:, major] if np.asarray(ds.y).shape[1] != len(MAJOR_CODES) else np.asarray(ds.y)
    yc, ycand, ybase = y[rows], np.asarray(pc)[rows][:, :len(MAJOR_CODES)], np.asarray(pb)[rows][:, :len(MAJOR_CODES)]
    check_c, check_b = macro_f1_70(yc, ycand), macro_f1_70(yc, ybase)
    if abs(check_c - sc["all"]) > 0.05 or abs(check_b - sb["all"]) > 0.05:
        raise SystemExit(f"부트스트랩용 F1 이 judge27 점수와 다릅니다 ({check_c:.3f} vs {sc['all']}, {check_b:.3f} vs {sb['all']})")
    from kw.expb_q18 import lenient_truth
    tc, tb = lenient_truth(yc, ycand), lenient_truth(yc, ybase)
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(rows), len(rows)) for _ in range(N_BOOT)]
    diffs = np.array([macro_f1_70(yc, ycand, i) - macro_f1_70(yc, ybase, i) for i in draws])
    ldiffs = np.array([macro_f1_70(tc, ycand, i) - macro_f1_70(tb, ybase, i) for i in draws])
    lc, lb = macro_f1_70(tc, ycand), macro_f1_70(tb, ybase)
    d_all = sc["all"] - sb["all"]
    report = {
        "inputs": {"cand": cand, "base": base}, "missing_header_probs": {"cand": mc, "base": mb},
        "cand": sc, "base": sb,
        "diff": {"all": round(d_all, 3), "core": round(sc["core"] - sb["core"], 3),
                 "core_main": round(sc["core_main"] - sb["core_main"], 3),
                 "per_code_f1": {c: round(sc["f1"][c] - sb["f1"][c], 4) for c in MAJOR_CODES}},
        "boot_all_diff": {"mean": round(float(diffs.mean()), 3), "lo": round(float(np.percentile(diffs, 2.5)), 3),
                          "hi": round(float(np.percentile(diffs, 97.5)), 3), "n": int(np.isfinite(diffs).sum())},
        "lenient": {"cand": round(lc, 3), "base": round(lb, 3), "diff": round(lc - lb, 3),
                    "boot_diff": {"mean": round(float(ldiffs.mean()), 3), "lo": round(float(np.percentile(ldiffs, 2.5)), 3),
                                  "hi": round(float(np.percentile(ldiffs, 97.5)), 3)}},
        "thresholds": {"cand": {k: v["thresholds"] for k, v in fc.items()}, "base": {k: v["thresholds"] for k, v in fb.items()}},
        "gate": {"rule": f"all diff >= +{GATE_NESTED} and bootstrap 2.5% > 0",
                 "pass": bool(d_all >= GATE_NESTED and float(np.percentile(diffs, 2.5)) > 0)},
    }
    return report


PROBE_R_MIN = 0.5        # resolution probe: 1024 − 384 macro AP×70 at least this, bootstrap 2.5% > 0
PROBE_D_MIN = 0.12       # decision fit: in-sample decision CE at least this (prereg M9 rule)
EPS = 1e-6


def decision_ce(raw_paths):
    """(mean decision CE over the 8 major codes, per-code CE, n photos, n without header_probs) of kw.infer_val
    raw.jsonl files against data/val/all/truth.jsonl (-log p of the gold answer, P clipped to [1e-6, 1 - 1e-6]).
    A record without all 8 header probabilities counts as P(Y) = 0, the tools/q21_judge.py rule, and is counted."""
    gold = {}
    for line in (paths.VAL_DIR / "all" / "truth.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["image_id"]] = set(r.get("hazards") or {})
    ys, ps, missing = [], [], 0
    for raw in raw_paths:
        for line in Path(raw).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            hp = r.get("header_probs") or {}
            missing += int(not all(isinstance(hp.get(c), (int, float)) for c in MAJOR_CODES))
            ys.append([int(c in gold[r["image_id"]]) for c in MAJOR_CODES])
            ps.append([float(hp.get(c, 0.0)) for c in MAJOR_CODES])
    y, p = np.array(ys), np.clip(np.array(ps), EPS, 1 - EPS)
    ll = np.where(y == 1, -np.log(p), -np.log(1 - p))
    return float(ll.mean()), {c: round(float(v), 4) for c, v in zip(MAJOR_CODES, ll.mean(0))}, int(len(y)), missing


def cmd_probe(args):
    """Stage 0 of 실행절차.md: the B0 fold-0 adapter at 384 and at 1024 visual tokens (fold 0), and on its own training
    photos (folds 1 and 2). Writes the two gates the later sessions read (session_next27.sh "requires")."""
    run = Path(args.runs)
    raw = lambda tag: run / f"val_{tag}_{args.hdr}" / "raw.jsonl"   # noqa: E731
    missing = [str(raw(t)) for t in ("p384", "p1024", "pin1", "pin2") if not raw(t).is_file()]
    if missing:
        raise SystemExit(f"탐침 결과가 없습니다: {missing}")
    ap = cmd_ap(argparse.Namespace(cand=raw("p1024"), base=raw("p384"), fold=0, folds_file=None))
    r_pass = bool(ap["diff"]["macro_ap70"] >= PROBE_R_MIN and ap["boot_macro_diff"]["lo"] > 0)
    ce_in, per_in, n_in, miss_in = decision_ce([raw("pin1"), raw("pin2")])
    ce_out, per_out, n_out, miss_out = decision_ce([raw("p384")])
    d_pass = bool(ce_in >= PROBE_D_MIN)
    report = {
        "r1024": {"pass": r_pass, "rule": f"p1024 − p384 macro AP×70 >= +{PROBE_R_MIN} and bootstrap 2.5% > 0",
                  "p384": ap["base"], "p1024": ap["cand"], "diff": ap["diff"], "boot": ap["boot_macro_diff"]},
        "dmix": {"pass": d_pass, "rule": f"in-sample decision CE (folds 1-2, fold-0 adapter) >= {PROBE_D_MIN}",
                 "in_sample_ce": round(ce_in, 4), "in_sample_per_code": per_in, "n_in": n_in,
                 "out_of_fold_ce": round(ce_out, 4), "out_of_fold_per_code": per_out, "n_out": n_out,
                 "n_missing_header_probs": {"in": miss_in, "out": miss_out}},
    }
    report["any"] = {"pass": r_pass or d_pass}
    if args.hf_ref:
        env = cmd_ap(argparse.Namespace(cand=raw("p384"), base=Path(args.hf_ref), fold=0, folds_file=None))
        report["env_eval_shift"] = {"note": "p384 (this runtime) − the HF A100 val_e3_hdr of the same adapter; reading only",
                                    "diff": env["diff"]["macro_ap70"], "boot": env["boot_macro_diff"]}
    report["gate"] = {"rule": "r1024 / dmix (see each)", "pass": report["any"]["pass"]}
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="다음 27B 학습 후보의 관문 판정 (설계.md 4절)")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("probe", help="0단계 탐침: 해상도 1024, 판정 토큰 적합도 → gates.json")
    q.add_argument("--runs", type=Path, required=True, help="탐침 세션의 결과 폴더 ($KW_PERSIST/runs/<이름>)")
    q.add_argument("--hdr", default="hdr47")
    q.add_argument("--hf-ref", type=Path, help="같은 어댑터의 HF A100 val_e3_hdr raw.jsonl (환경 차이 읽기용)")
    q.add_argument("--json", type=Path)
    a = sub.add_parser("ap", help="fold 0 관문: macro AP×70")
    a.add_argument("--cand", type=Path, required=True)
    a.add_argument("--base", type=Path, required=True)
    a.add_argument("--fold", type=int, default=0)
    a.add_argument("--folds-file", type=Path)
    a.add_argument("--json", type=Path)
    n = sub.add_parser("nested", help="3 fold 관문: 중첩 macro F1×70")
    n.add_argument("--cand", action="append", required=True, metavar="FOLD=RAW")
    n.add_argument("--base", action="append", required=True, metavar="FOLD=RAW")
    n.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    report = {"ap": cmd_ap, "nested": cmd_nested, "probe": cmd_probe}[args.cmd](args)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    g = report["gate"]
    print(f"관문 ({g['rule']}): {'통과' if g['pass'] else '못 넘음'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
