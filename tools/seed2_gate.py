"""Seed-2 output average (02_검증/분류_v2_20261130/prereg_seed2.md): the B0 adapter and a second adapter trained with
seed 1042 only, their header P(Y) averaged at inference. Dev-only (not shipped); text records only.

    python tools/seed2_gate.py average --a RAW --b RAW --out RAW
    python tools/seed2_gate.py fold0 --b0 RAW --s2 RAW [--json OUT]
    python tools/seed2_gate.py final --s2 0=RAW --s2 1=RAW --s2 2=RAW --b0-check RAW --work DIR [--b0 0=RAW ...] \
        [--json OUT] [--select OUT]

average  per photo and code the arithmetic mean of the two header_probs (the same photos, all 8 codes in both).
fold0    2-0 (bf16, the s2f0 sandbox): mean(b0, s2) − b0 macro AP×70 >= 0 → continue (else stop_harm). Readings:
         s2 alone − b0.
final    2-1 (EXL3 4.00bpw on L4): B0 = the three EXL3 OOF raws of the 52.19 judgement (default
         06_코드_big/dist/oof27/oof_raw/f{k}/hdr/raw.jsonl); --b0-check = B0 fold 0 measured again in the s2 L4 job,
         |macro AP×70 − the OOF raw| <= 0.3 or stop_drift. Averages written under --work; nested thresholds refitted
         with the shipped rule (per-code best threshold per fold, foldmean of the other two folds, at most 3 codes:
         tools/next27_compare.py nested, which reproduces 52.19). Adopt when strict >= +0.5, bootstrap 2.5% > 0,
         lenient >= −0.3 and no code below −1.0 point (70/8 × F1 difference). --select writes the shipping thresholds
         (foldmean over the three folds of the averaged OOF) in select.json's form.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw.rt.codes import MAJOR_CODES  # noqa: E402
from tools import next27_compare as nc  # noqa: E402

STRICT_MIN, LENIENT_MIN, CODE_DROP_MAX, DRIFT_MAX, HARM_MIN = 0.5, -0.3, 1.0, 0.3, 0.0
B0_OOF = REPO.parent / "06_코드_big" / "dist" / "oof27" / "oof_raw"
SEED2 = 1042


def _records(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["image_id"]] = r
    return out


def average(a, b, out):
    """Write the per-photo, per-code mean of two raw.jsonl files' header_probs; refuse a photo or code missing in
    either. Returns the number of photos."""
    ra, rb = _records(a), _records(b)
    if set(ra) != set(rb):
        raise SystemExit(f"사진이 다릅니다: {len(set(ra) ^ set(rb))}장 ({a}, {b})")
    lines = []
    for image_id in sorted(ra):
        pa, pb = ra[image_id].get("header_probs") or {}, rb[image_id].get("header_probs") or {}
        bad = [c for c in MAJOR_CODES if not isinstance(pa.get(c), (int, float)) or not isinstance(pb.get(c), (int, float))]
        if bad:
            raise SystemExit(f"{image_id}: 머리줄 확률이 없습니다 {bad}")
        lines.append(json.dumps({"image_id": image_id, "header_probs": {c: (float(pa[c]) + float(pb[c])) / 2 for c in MAJOR_CODES}}))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def _ap(cand, base, fold):
    return nc.cmd_ap(argparse.Namespace(cand=Path(cand), base=Path(base), fold=fold, folds_file=None))


def _missing(rep):
    return sum(len(v) if isinstance(v, (list, tuple)) else int(v or 0) for v in rep["missing_header_probs"].values())


def cmd_fold0(args):
    with tempfile.TemporaryDirectory() as tmp:
        avg = Path(tmp) / "avg_f0.jsonl"
        average(args.b0, args.s2, avg)
        ap_avg, ap_s2 = _ap(avg, args.b0, 0), _ap(args.s2, args.b0, 0)
    diff = ap_avg["diff"]["macro_ap70"]
    verdict = "invalid" if _missing(ap_s2) else ("continue" if diff >= HARM_MIN else "stop_harm")
    return {"rule": f"prereg_seed2 2-0: mean(b0, s2) − b0 macro AP×70 >= {HARM_MIN} → continue, else stop_harm",
            "verdict": verdict, "seed2": SEED2,
            "macro_ap70": {"b0": ap_avg["base"]["macro_ap70"], "s2": ap_s2["cand"]["macro_ap70"], "avg": ap_avg["cand"]["macro_ap70"]},
            "avg_minus_b0": {"macro_ap70": diff, "per_code_ap": ap_avg["diff"]["per_code_ap"], "boot": ap_avg["boot_macro_diff"]},
            "reading_s2_minus_b0": {"macro_ap70": ap_s2["diff"]["macro_ap70"], "boot": ap_s2["boot_macro_diff"]},
            "missing_header_probs": ap_s2["missing_header_probs"]}


def ship_thresholds(raws):
    """(shipping thresholds, nested thresholds per fold) of the shipped rule on these three raw files: per-code best
    threshold on each fold (kw.expb_q18.strict_fold_optimum), logit foldmean over all three (ship) and over the
    other two (nested)."""
    from kw.expa import run as expa
    from kw.expb_q18 import foldmean, strict_fold_optimum
    from tools import q21b_judge as qj
    ds = expa.load_dataset()
    fold = np.asarray(ds.folds["k3"])
    with tempfile.TemporaryDirectory() as tmp:
        for k, path in raws.items():
            target = Path(tmp) / f"f{k}" / "hdr"
            target.mkdir(parents=True)
            (target / "raw.jsonl").write_bytes(Path(path).read_bytes())
        prob, _missing = qj.load_header(ds, fold, "f{fold}", "hdr", runs=tmp)
    y_all = np.asarray(ds.y)
    major = [list(ds.codes).index(c) for c in MAJOR_CODES] if y_all.shape[1] != len(MAJOR_CODES) else list(range(8))
    prob = np.asarray(prob)[:, :len(MAJOR_CODES)]
    optima = np.array([strict_fold_optimum(prob[fold == k], y_all[fold == k][:, major].astype(bool)) for k in (0, 1, 2)])
    nested, ship = foldmean(optima, [0, 1, 2])
    return ({c: round(float(t), 6) for c, t in zip(MAJOR_CODES, ship)},
            {str(k): {c: round(float(t), 6) for c, t in zip(MAJOR_CODES, nested[k])} for k in (0, 1, 2)})


def _pairs(items):
    out = dict(x.split("=", 1) for x in items or [])
    return out


def cmd_final(args):
    s2 = _pairs(args.s2)
    b0 = _pairs(args.b0) or {str(k): str(B0_OOF / f"f{k}" / "hdr" / "raw.jsonl") for k in (0, 1, 2)}
    if sorted(s2) != ["0", "1", "2"] or sorted(b0) != ["0", "1", "2"]:
        raise SystemExit("--s2 (와 --b0) 는 fold 0, 1, 2 를 하나씩 받아야 합니다")
    drift = _ap(args.b0_check, b0["0"], 0)
    report = {"rule": (f"prereg_seed2 2-1: |B0 f0 here − OOF raw| <= {DRIFT_MAX} macro AP×70 else stop_drift; adopt when "
                       f"strict >= +{STRICT_MIN}, bootstrap 2.5% > 0, lenient >= {LENIENT_MIN}, every code >= "
                       f"-{CODE_DROP_MAX} point (70/8 x F1 difference); else keep"),
              "seed2": SEED2, "inputs": {"s2": s2, "b0": b0, "b0_check": str(args.b0_check)},
              "drift_b0_f0": {"diff": drift["diff"]["macro_ap70"], "here": drift["cand"]["macro_ap70"],
                              "oof": drift["base"]["macro_ap70"]}}
    if abs(drift["diff"]["macro_ap70"]) > DRIFT_MAX or _missing(drift):
        report["verdict"] = "stop_drift"
        return report
    work = Path(args.work)
    avg = {}
    for k in ("0", "1", "2"):
        avg[k] = str(work / f"avg_f{k}.jsonl")
        average(b0[k], s2[k], avg[k])
    nested = nc.cmd_nested(argparse.Namespace(cand=[f"{k}={v}" for k, v in avg.items()], base=[f"{k}={v}" for k, v in b0.items()]))
    alone = nc.cmd_nested(argparse.Namespace(cand=[f"{k}={v}" for k, v in s2.items()], base=[f"{k}={v}" for k, v in b0.items()]))
    points = {c: round(70.0 / len(MAJOR_CODES) * nested["diff"]["per_code_f1"][c], 3) for c in MAJOR_CODES}
    worst = min(points.values())
    strict, lo, lenient = nested["diff"]["all"], nested["boot_all_diff"]["lo"], nested["lenient"]["diff"]
    ok = strict >= STRICT_MIN and lo > 0 and lenient >= LENIENT_MIN and worst >= -CODE_DROP_MAX
    missing = _missing(nested) + _missing(alone)
    ship, nested_thr = ship_thresholds(avg)
    for k, thr in nested_thr.items():   # the foldmean here must be the rule next27_compare.nested used
        used = nested["thresholds"]["cand"][int(k)] if int(k) in nested["thresholds"]["cand"] else nested["thresholds"]["cand"][k]
        if any(abs(thr[c] - used[c]) > 1e-5 for c in MAJOR_CODES):
            raise SystemExit(f"fold {k}: foldmean 임계값이 nested 판정의 것과 다릅니다")
    per_fold = {}
    for k in ("0", "1", "2"):
        a_avg, a_s2 = _ap(avg[k], b0[k], int(k)), _ap(s2[k], b0[k], int(k))
        per_fold[k] = {"b0": a_avg["base"]["macro_ap70"], "s2": a_s2["cand"]["macro_ap70"], "avg": a_avg["cand"]["macro_ap70"]}
    report.update({
        "verdict": "invalid" if missing else ("adopt" if ok else "keep"),
        "strict": {"avg": nested["cand"]["all"], "b0": nested["base"]["all"], "diff": strict, "boot": nested["boot_all_diff"]},
        "lenient": nested["lenient"], "code_points": points, "worst_code_points": worst,
        "n_codes": {"avg": nested["cand"].get("n_codes"), "b0": nested["base"].get("n_codes")},
        "reading_s2_alone": {"strict": alone["cand"]["all"], "strict_diff": alone["diff"]["all"],
                             "lenient": alone["lenient"]["cand"], "lenient_diff": alone["lenient"]["diff"]},
        "reading_macro_ap70_per_fold": per_fold,
        "shipping_thresholds_avg": ship, "nested_thresholds_avg": nested_thr,
        "missing_header_probs": {"avg": nested["missing_header_probs"], "s2": alone["missing_header_probs"]},
    })
    if args.select and report["verdict"] == "adopt":
        Path(args.select).write_text(json.dumps({
            "rule": "mean of B0 and seed-2 EXL3 out-of-fold P(Y); foldmean over folds 0-2 (kw.expa.probe), at most 3 codes",
            "inputs": {"b0": b0, "s2": s2}, "header_thresholds": ship,
            "nested": {"scores": nested["cand"], "per_fold": {k: {"thresholds": v} for k, v in nested_thr.items()}},
            "gate": str(args.json) if args.json else None}, indent=1) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("average")
    a.add_argument("--a", type=Path, required=True)
    a.add_argument("--b", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("fold0")
    f.add_argument("--b0", type=Path, required=True)
    f.add_argument("--s2", type=Path, required=True)
    f.add_argument("--json", type=Path)
    g = sub.add_parser("final")
    g.add_argument("--s2", action="append", required=True, metavar="FOLD=RAW")
    g.add_argument("--b0", action="append", metavar="FOLD=RAW", help="기본: 52.19 판의 EXL3 OOF 원자료")
    g.add_argument("--b0-check", type=Path, required=True, help="같은 L4 작업에서 다시 잰 B0 fold 0")
    g.add_argument("--work", type=Path, required=True, help="평균 원자료를 쓸 폴더")
    g.add_argument("--json", type=Path)
    g.add_argument("--select", type=Path, help="adopt 일 때 배포 임계값 (select.json 형식)")
    args = p.parse_args(argv)
    if args.cmd == "average":
        print(average(args.a, args.b, args.out))
        return 0
    report = cmd_fold0(args) if args.cmd == "fold0" else cmd_final(args)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"VERDICT {report['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
