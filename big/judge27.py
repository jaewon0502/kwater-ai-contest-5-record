"""27B on EXL3: quantization loss against the bf16 reference, and the header thresholds out of fold (branch big-exl3).

    KW_DATA_DIR=../06_코드/data python -m big.judge27 loss --ref dist/big27/out/val_e3_hdr/raw.jsonl \
        --run e3=dist/l4_measure/out/val_f0_e3_exl3/raw.jsonl --run e3yn=dist/l4_measure/out/val_f0_e3_exl3yn/raw.jsonl
    KW_DATA_DIR=../06_코드/data python -m big.judge27 select --raw 0=F0.jsonl --raw 1=F1.jsonl --raw 2=F2.jsonl \
        --out dist/oof27/select.json

loss (03_계획/양자화_로직.md 4절): per candidate, macro AP×70 and the five-code AP×70 (tools/q21_judge.py, same
photos and truth), the loss against the reference, and the decision cells that differ from the reference
(348 photos × 8 codes) at the v1b thresholds and at 0.5, plus the largest |ΔP(Y)|.
With --base LABEL=RAW (the same photos WITHOUT the adapter, e.g. 4.00bpw alone = Q0) each run also gets
"adapter_effect": how much of the adapter's change it shows, measured against --effect-ref (default A = 4.00bpw +
adapter at run time). The reference must share the base's quantizer: with an unquantized reference the base's own
quantization error enters both sides and biases the slope (docs/27B_합친판_양자화.md 3절). Photos without header
probabilities in the base or the reference are left out and counted.
With --bootstrap N each run also gets "paired_delta" (its macro AP×70 minus the reference's over photo-group
resamples: the same draw for both, near-duplicate groups of splits/groups_v1.csv kept together), and --pair X-Y adds
the same for any two runs (e.g. M-A). --thresholds counts flipped cells at the shipped thresholds too; --fold picks
the fold (default 0).
select: the shipped thresholds = foldmean over the three folds of the EXL3 out-of-fold P(Y) (no fusion), and the
nested estimate of the score with them: tools/q21b_judge.py's functions (inner_score, thresholds_from), weight 0.
Dev-only (not shipped). Reads text records only, never photos.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw.rt.codes import MAJOR_CODES  # noqa: E402

V1B = REPO / "colab" / "v1" / "v1b.json"


def _probs(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            hp = r.get("header_probs")
            out[r["image_id"]] = ([float(hp[c]) for c in MAJOR_CODES]
                                  if isinstance(hp, dict) and all(isinstance(hp.get(c), (int, float)) for c in MAJOR_CODES)
                                  else None)
    return out


def effect_retention(pr, pc, pb, eps=1e-4):
    """How much of the adapter's change (ref − base) a run keeps, per cell in logit space.

    slope: least-squares slope of (run − base) on (ref − base), 1 = all of it, 0 = none; corr: their Pearson
    correlation; adapter_flips: cells the adapter moves across 0.5 (base and ref on different sides), and
    flips_kept: how many of those the run puts on ref's side."""
    lg = lambda p: np.log(np.clip(p, eps, 1 - eps)) - np.log(np.clip(1 - p, eps, 1 - eps))  # noqa: E731
    d_ref, d_run = (lg(pr) - lg(pb)).ravel(), (lg(pc) - lg(pb)).ravel()
    ss = float((d_ref * d_ref).sum())
    corr = float(np.corrcoef(d_ref, d_run)[0, 1]) if ss > 0 and float(d_run.std()) > 0 else 0.0
    moved = ((pr >= 0.5) != (pb >= 0.5)).ravel()
    kept = (((pc >= 0.5) == (pr >= 0.5)).ravel() & moved)
    return {"slope": round(float((d_run * d_ref).sum()) / ss, 4) if ss > 0 else None, "corr": round(corr, 4),
            "adapter_flips": int(moved.sum()), "flips_kept": int(kept.sum()),
            "mean_abs_effect": round(float(np.abs(pr - pb).mean()), 5)}


def paired_bootstrap(y, pr, pc, groups, n=1000, seed=0):
    """Macro AP×70 of pc minus pr over n group resamples (the same draw for both). y, pr, pc: (photos, 8) arrays;
    groups: a group label per photo. A code without a positive in a draw is left out of both means of that draw."""
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    labels = sorted(set(groups))
    members = {g: [i for i, x in enumerate(groups) if x == g] for g in labels}
    deltas = []
    for _ in range(n):
        idx = [i for g in rng.choice(labels, size=len(labels), replace=True) for i in members[g]]
        yy, a, b = y[idx], pr[idx], pc[idx]
        keep = [j for j in range(y.shape[1]) if yy[:, j].any()]
        ap_a = np.mean([average_precision_score(yy[:, j], a[:, j]) for j in keep])
        ap_b = np.mean([average_precision_score(yy[:, j], b[:, j]) for j in keep])
        deltas.append(70 * (ap_b - ap_a))
    d = np.array(deltas)
    return {"n": n, "mean": round(float(d.mean()), 3), "sd": round(float(d.std(ddof=1)), 3),
            "p2.5": round(float(np.percentile(d, 2.5)), 3), "p97.5": round(float(np.percentile(d, 97.5)), 3)}


def fold_groups(image_ids, idmap_path, groups_path):
    """Near-duplicate group per image_id (idmap sample_id -> groups_v1.csv group_id); the photo itself if absent."""
    import csv
    with open(idmap_path, encoding="utf-8", newline="") as f:
        sample_of = {r["image_id"]: r["sample_id"] for r in csv.DictReader(f)}
    with open(groups_path, encoding="utf-8", newline="") as f:
        group_of = {r["sample_id"]: r["group_id"] for r in csv.DictReader(f)}
    return [group_of.get(sample_of.get(i, i), i) for i in image_ids]


def cmd_loss(args):
    from tools import q21_judge as qj
    runs = {"ref": args.ref, **dict(x.split("=", 1) for x in args.run)}
    # AP through the tool's own CLI path (same photos, truth and sklearn call as the fold-0 comparisons)
    argv = ["ap"] + sum((["--run", f"{k}={v}"] for k, v in runs.items()), []) + ["--baseline", "ref",
            "--fold", str(args.fold), "--folds-file", str(args.folds_file), "--idmap", str(args.idmap),
            "--truth", str(args.truth), "--json", str(args.json_ap)]
    qj.main(argv)
    table = json.loads(Path(args.json_ap).read_text(encoding="utf-8"))["runs"]
    thr = json.loads(V1B.read_text(encoding="utf-8"))["config"]["normal"]["header_thresholds"]
    t = np.array([thr[c] for c in MAJOR_CODES])
    t_own = None
    if args.thresholds:
        own = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
        own = own.get("header_thresholds", own)
        t_own = np.array([own[c] for c in MAJOR_CODES])
    ref = _probs(args.ref)
    ids = sorted(i for i, p in ref.items() if p is not None)
    pr = np.array([ref[i] for i in ids])
    probs = {label: _probs(raw) for label, raw in runs.items()}
    effect = None
    if args.base:
        base_label, base_raw = args.base.split("=", 1)
        eref = args.effect_ref
        if eref not in runs:
            raise SystemExit(f"--effect-ref {eref}: no run with that label (it must share the base's quantizer, e.g. A)")
        got = _probs(base_raw)
        used = [i for i in ids if got.get(i) is not None and probs[eref].get(i) is not None]
        effect = {"base": base_label, "effect_ref": eref, "photos": used, "base_missing": len(ids) - len(used),
                  "pb": np.array([got[i] for i in used]), "pe": np.array([probs[eref][i] for i in used])}
    boot = None
    if args.bootstrap or args.pair:
        fold_ids = qj.fold_photos(args.fold, args.folds_file, args.idmap)
        boot = {"y": np.array(qj.truth_matrix(fold_ids, args.truth)),
                "groups": fold_groups(fold_ids, args.idmap, args.groups),
                "p": {label: np.array(qj.probability_matrix(raw, fold_ids)[0]) for label, raw in runs.items()},
                "n": args.bootstrap or 1000}
    report = {}
    for label, raw in runs.items():
        if label == "ref":
            continue
        cand = probs[label]
        missing = [i for i in ids if cand.get(i) is None]
        pc = np.array([cand.get(i) or [0.0] * len(MAJOR_CODES) for i in ids])
        report[label] = {
            "macro_ap70": table[label]["macro_ap70"], "loss_vs_ref": round(table["ref"]["macro_ap70"] - table[label]["macro_ap70"], 3),
            "five_ap70": round(table[label]["five_ap70"], 3),
            "flips_v1b_thresholds": int(((pr >= t) != (pc >= t)).sum()),
            "flips_0.5": int(((pr >= 0.5) != (pc >= 0.5)).sum()),
            "cells": int(pr.size), "max_abs_dp": round(float(np.abs(pr - pc).max()), 4),
            "mean_abs_dp": round(float(np.abs(pr - pc).mean()), 5), "missing_header_probs": len(missing)}
        if t_own is not None:
            report[label]["flips_thresholds"] = int(((pr >= t_own) != (pc >= t_own)).sum())
        if effect is not None and label != effect["effect_ref"]:
            run_p = np.array([cand.get(i) or [0.0] * len(MAJOR_CODES) for i in effect["photos"]])
            report[label]["adapter_effect"] = {"base": effect["base"], "effect_ref": effect["effect_ref"],
                                               "photos": len(effect["photos"]), "base_missing": effect["base_missing"],
                                               **effect_retention(effect["pe"], run_p, effect["pb"])}
        if args.bootstrap:
            report[label]["paired_delta"] = paired_bootstrap(boot["y"], boot["p"]["ref"], boot["p"][label], boot["groups"],
                                                             n=boot["n"])
    if args.pair:
        report["pairs"] = {}
        for spec in args.pair:
            x, y_ = spec.split("-", 1)
            if x not in runs or y_ not in runs:
                raise SystemExit(f"--pair {spec}: both labels must be runs (or ref)")
            report["pairs"][spec] = paired_bootstrap(boot["y"], boot["p"][y_], boot["p"][x], boot["groups"], n=boot["n"])
    report["ref_macro_ap70"] = table["ref"]["macro_ap70"]
    report["fold"] = args.fold
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for label, r in report.items():
        if isinstance(r, dict) and "macro_ap70" in r:
            print(f"{label:>10}: AP×70 {r['macro_ap70']:.2f} (손실 {r['loss_vs_ref']:+.2f}) · 다섯 코드 {r['five_ap70']} · "
                  f"뒤집힌 칸 {r['flips_v1b_thresholds']}/{r['cells']} (v1b 임계값), {r['flips_0.5']} (0.5)"
                  + (f", {r['flips_thresholds']} (--thresholds)" if "flips_thresholds" in r else "")
                  + f" · |ΔP| 최대 {r['max_abs_dp']} 평균 {r['mean_abs_dp']}")
            if "paired_delta" in r:
                b = r["paired_delta"]
                print(f"{'':>10}  짝지은 차이 vs ref(사진 묶음 부트스트랩 {b['n']}회): 평균 {b['mean']:+.2f} · 표준편차 {b['sd']:.2f} · "
                      f"95% {b['p2.5']:+.2f} ~ {b['p97.5']:+.2f}")
            if "adapter_effect" in r:
                e = r["adapter_effect"]
                print(f"{'':>10}  어댑터 효과({e['effect_ref']} − {e['base']} 대비, 사진 {e['photos']}): 기울기 {e['slope']} · "
                      f"상관 {e['corr']} · 어댑터가 뒤집은 칸 {e['adapter_flips']} 중 유지 {e['flips_kept']}")
    for spec, b in report.get("pairs", {}).items():
        print(f"{spec:>10}: 짝지은 차이(사진 묶음 부트스트랩 {b['n']}회) 평균 {b['mean']:+.2f} · 표준편차 {b['sd']:.2f} · "
              f"95% {b['p2.5']:+.2f} ~ {b['p97.5']:+.2f}")
    return 0


def cmd_select(args):
    from kw.expa import run as expa
    from tools import q21b_judge as qj
    ds = expa.load_dataset()
    fold = ds.folds["k3"]
    staging = Path(args.out).parent / "oof_raw"
    for spec in args.raw:
        k, path = spec.split("=", 1)
        target = staging / f"f{k}" / "hdr"
        target.mkdir(parents=True, exist_ok=True)
        (target / "raw.jsonl").write_bytes(Path(path).read_bytes())
    prob, missing = qj.load_header(ds, fold, "f{fold}", "hdr", runs=staging)
    pred, per_fold = qj.nested_candidate(ds, prob, prob, fold, fixed_weight=0.0)
    thr = qj.thresholds_from(prob, ds.y, fold, list(qj.FOLDS))
    shipped = {c: round(float(x), 6) for c, x in zip(MAJOR_CODES, thr)}
    report = {"inputs": dict(x.split("=", 1) for x in args.raw), "missing_header_probs": missing,
              "nested": {"scores": qj.scores_block(ds, pred), "per_fold": per_fold},
              "header_thresholds": shipped,
              "rule": "foldmean over folds 0-2 of the EXL3 out-of-fold P(Y) (kw.expa.probe), no fusion, at most 3 codes"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    s = report["nested"]["scores"]
    print(f"중첩 OOF: all {s['all']:.2f} · core {s['core']:.2f} · core_main {s['core_main']:.2f}")
    print("내보낼 임계값:", json.dumps(shipped, ensure_ascii=False))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="27B EXL3: quantization loss and thresholds")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("loss")
    a.add_argument("--ref", required=True)
    a.add_argument("--run", action="append", default=[], metavar="LABEL=RAW")
    a.add_argument("--base", metavar="LABEL=RAW", help="same photos without the adapter: adds adapter_effect per run")
    a.add_argument("--effect-ref", default="A", metavar="LABEL",
                   help="the run whose change from --base is the adapter effect; it must share the base's quantizer "
                        "(4.00bpw + adapter at run time, label A by default)")
    a.add_argument("--bootstrap", type=int, default=0, metavar="N", help="paired group bootstrap of ΔAP×70 vs --ref")
    a.add_argument("--pair", action="append", default=[], metavar="X-Y",
                   help="paired group bootstrap of X minus Y (run labels or ref); N from --bootstrap, else 1000")
    a.add_argument("--thresholds", type=Path, help="also count flipped cells at these header thresholds (thresholds.json)")
    a.add_argument("--fold", type=int, default=0)
    a.add_argument("--groups", type=Path, default=REPO / "splits" / "groups_v1.csv")
    a.add_argument("--folds-file", type=Path, default=REPO / "splits" / "folds_v1_k3_seed42.json")
    a.add_argument("--idmap", type=Path, required=True)
    a.add_argument("--truth", type=Path, required=True)
    a.add_argument("--json-ap", type=Path, default=Path("dist/loss_ap.json"))
    a.add_argument("--out", type=Path, default=Path("dist/loss27.json"))
    s = sub.add_parser("select")
    s.add_argument("--raw", action="append", required=True, metavar="FOLD=RAW")
    s.add_argument("--out", type=Path, default=Path("dist/oof27/select.json"))
    args = p.parse_args(argv)
    return cmd_loss(args) if args.cmd == "loss" else cmd_select(args)


if __name__ == "__main__":
    sys.exit(main())
