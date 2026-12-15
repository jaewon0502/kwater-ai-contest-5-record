"""Export experiment A's per-fold probes (each fitted without its fold), for header-forced fusion runs (Q16).

    .venv/bin/python tools/export_fold_probes.py [--out data/expa/splits4d9c/fold_probes] [--jobs 4]

Dev-only. kw.expa.probe.cross_fit fits fold k's probe on the other folds with seed 42 + 1000 * k; this
refits exactly that, checks that the refit reproduces the stored out-of-fold probabilities of fold k
(data/expa/splits4d9c/oof/qwen3vl4b-tower__lastmean_mergermean__k3.npz) to 1e-9, and saves
probe_a_f{k}.npz in the format kw.rt.fusion.load_probe reads (info copied from the all-data probe, so the
encoder and pixel range are recorded, plus the fold it excludes). Exit 1 if a refit does not reproduce.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw.expa import probe, run as expa  # noqa: E402

INPUTS = [("qwen3vl4b-tower", "lastmean+mergermean")]
ALL_PROBE = REPO / "data" / "expa" / "splits4d9c" / "probe_qwen3vl4b-tower__lastmean_mergermean.npz"
OOF = REPO / "data" / "expa" / "splits4d9c" / "oof" / "qwen3vl4b-tower__lastmean_mergermean__k3.npz"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=REPO / "data" / "expa" / "splits4d9c" / "fold_probes")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args(argv)
    ds = expa.load_dataset()
    fold = ds.folds["k3"]
    ids, x = expa.features_of(INPUTS)
    if ids != ds.image_ids:
        raise SystemExit("embedding cache is not in idmap order")
    oof = np.load(OOF, allow_pickle=False)
    order = {i: n for n, i in enumerate(oof["image_ids"].tolist())}
    oof_prob = oof["prob"][[order[i] for i in ds.image_ids]]
    base = probe.load_model(ALL_PROBE)
    base_info = {k: v for k, v in base.items() if k not in ("W", "b", "mean", "std", "thresholds", "codes")}
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for k in sorted(set(fold.tolist())):
        train, held = fold != k, fold == k
        model = probe.fit_probe(x[train], ds.y[train], ds.groups[train], seed=expa.SEED + 1000 * k, n_jobs=args.jobs)
        diff = float(np.max(np.abs(probe.apply_probe(x[held], model) - oof_prob[held])))
        keep = {name: model[name] for name in ("W", "b", "mean", "std", "thresholds", "codes")}
        keep.update(base_info)
        keep.update(name=f"{base_info.get('name', 'probe')} fold {k} held out", excludes_fold=int(k), split="k3",
                    n_train=int(train.sum()), chosen=model["chosen"],
                    thresholds_from="inner OOF of the training folds (not used by fusion; header_thresholds decide)")
        path = args.out / f"probe_a_f{k}.npz"
        probe.save_model(path, keep)
        loaded = probe.load_model(path)
        diff_saved = float(np.max(np.abs(probe.apply_probe(x[held], loaded) - oof_prob[held])))
        report[f"f{k}"] = {"path": str(path), "max_abs_diff_vs_oof": diff, "after_save": diff_saved,
                           "n_train": int(train.sum()), "n_held": int(held.sum())}
        print(f"fold {k}: max |refit - stored OOF| = {diff:.2e} (after save {diff_saved:.2e}) -> {path.name}", flush=True)
    (args.out / "export_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    bad = [k for k, r in report.items() if r["after_save"] > 1e-9]
    if bad:
        print(f"refit does not reproduce the stored OOF for {bad}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
