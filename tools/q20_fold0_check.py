"""Q20 check: does the all-data adapter predict fewer hazards than the fold adapter the thresholds came from?

    .venv/bin/python tools/q20_fold0_check.py [--runs data/expb/runs] [--epoch 3] [--out data/expb/q20_check]

Dev-only. Reads the four bench200 header-only records of colab/session_q16q17.sh step 0b
(runs/expB_v1h_v1c_{f0,all}/bench200_e3_q20_{hdr47,forced47}/raw.jsonl) and compares, on the bench200 photos
that fold 0's adapter trained on (folds 1 and 2 of splits/folds_v1_k3_seed42.json), per code: mean P(Y), and the
number of Y lines. Plan 03_계획 §5 Q20 (11/28 밤): if the prediction counts differ by more than 10 % it is a §7
signal. The forced pair (v1b thresholds) is the shipped condition and decides; the unforced pair is context.
Also reports the fold-0 held-out bench200 photos separately (there the fold adapter has not seen the photo).
Exit code 0 always; the verdict is in the report.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw.expa import run as expa  # noqa: E402

CODES = ("fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting",
         "electrical_energy", "fire_explosion", "chemical_exposure", "other")
LIMIT = 0.10


def load(path):
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        yes = set()
        for part in (r.get("text") or "").splitlines():
            code, _, value = part.partition(":")
            if code.strip() in CODES and value.strip() == "Y":
                yes.add(code.strip())
        rows[r["image_id"]] = {"p": r.get("header_probs") or {}, "y": yes}
    return rows


def compare(fold_rows, all_rows, ids):
    table, n_f0, n_all = {}, 0, 0
    for code in CODES:
        pf = [fold_rows[i]["p"].get(code) for i in ids]
        pa = [all_rows[i]["p"].get(code) for i in ids]
        yf = sum(code in fold_rows[i]["y"] for i in ids)
        ya = sum(code in all_rows[i]["y"] for i in ids)
        n_f0, n_all = n_f0 + yf, n_all + ya
        ok = [k for k in range(len(ids)) if pf[k] is not None and pa[k] is not None]
        table[code] = {
            "mean_p_f0": float(np.mean([pf[k] for k in ok])) if ok else None,
            "mean_p_all": float(np.mean([pa[k] for k in ok])) if ok else None,
            "n_y_f0": yf, "n_y_all": ya,
        }
    rel = (n_all - n_f0) / n_f0 if n_f0 else None
    photos_f0 = sum(bool(fold_rows[i]["y"]) for i in ids)
    photos_all = sum(bool(all_rows[i]["y"]) for i in ids)
    return {"n_photos": len(ids), "per_code": table, "n_y_f0": n_f0, "n_y_all": n_all, "rel_diff": rel,
            "photos_with_hazard_f0": photos_f0, "photos_with_hazard_all": photos_all}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, default=REPO / "data" / "expb" / "runs")
    p.add_argument("--epoch", type=int, default=3)
    p.add_argument("--out", type=Path, default=REPO / "data" / "expb" / "q20_check")
    args = p.parse_args(argv)
    ds = expa.load_dataset()
    fold_of = dict(zip(ds.image_ids, ds.folds["k3"].tolist()))
    result = {}
    for tag in ("forced47", "hdr47"):
        f0 = load(args.runs / "expB_v1h_v1c_f0" / f"bench200_e{args.epoch}_q20_{tag}" / "raw.jsonl")
        al = load(args.runs / "expB_v1h_v1c_all" / f"bench200_e{args.epoch}_q20_{tag}" / "raw.jsonl")
        common = sorted(set(f0) & set(al))
        unknown = [i for i in common if i not in fold_of]
        trained = [i for i in common if fold_of.get(i) in (1, 2)]
        held = [i for i in common if fold_of.get(i) == 0]
        result[tag] = {"n_common": len(common), "n_unknown_id": len(unknown),
                       "trained_by_f0": compare(f0, al, trained), "held_out_of_f0": compare(f0, al, held)}
    decisive = result["forced47"]["trained_by_f0"]["rel_diff"]
    result["verdict"] = {"rel_diff_forced_trained": decisive, "limit": LIMIT,
                         "signal": decisive is not None and abs(decisive) > LIMIT}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# Q20 fold-0 adapter vs all-data adapter on bench200 (header only)", ""]
    for tag in ("forced47", "hdr47"):
        for part in ("trained_by_f0", "held_out_of_f0"):
            r = result[tag][part]
            rel = "n/a" if r["rel_diff"] is None else f"{r['rel_diff']:+.1%}"
            lines += [f"## {tag} · {part} ({r['n_photos']} photos)", "",
                      f"Y lines f0 {r['n_y_f0']} · all {r['n_y_all']} ({rel}); photos with a hazard f0 "
                      f"{r['photos_with_hazard_f0']} · all {r['photos_with_hazard_all']}", "",
                      "| code | mean P(Y) f0 | mean P(Y) all | Y f0 | Y all |", "|---|---|---|---|---|"]
            for code, c in r["per_code"].items():
                mf = "n/a" if c["mean_p_f0"] is None else f"{c['mean_p_f0']:.3f}"
                ma = "n/a" if c["mean_p_all"] is None else f"{c['mean_p_all']:.3f}"
                lines.append(f"| {code} | {mf} | {ma} | {c['n_y_f0']} | {c['n_y_all']} |")
            lines.append("")
    v = result["verdict"]
    lines.append(f"Verdict (forced, photos fold 0 trained on): {v['rel_diff_forced_trained']:+.1%} → "
                 f"{'SIGNAL (> 10 %)' if v['signal'] else 'within 10 %'}"
                 if v["rel_diff_forced_trained"] is not None else "Verdict: no predictions to compare")
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
