"""Photo-subset tar for big/hf_sandbox_l4b.sh (KW_L4_DATA): the step that was done by hand on 11/29 21:35
(dist/l4_inputs/data_f0_bench.tar, data_f12.tar; docs/27B_재현.md step 9). Dev-only (not shipped).

    # check that the computed member list equals an existing tar (reads tar member names only, no pixels)
    KW_DATA_DIR=../06_코드/data python big/make_l4_subset.py --folds 1 2 --check dist/l4_inputs/data_f12.tar
    KW_DATA_DIR=../06_코드/data python big/make_l4_subset.py --folds 0 --bench --check dist/l4_inputs/data_f0_bench.tar
    # write a new tar (on the machine that holds data/val). The tar holds provided data: the chosen photos and,
    # whatever --folds is, val/idmap.csv and val/all/truth.jsonl (all 1,045 label rows, evidence and prevention text
    # included). Keep it on this Mac or the same account's Colab/Drive; a private HF sandbox only with the user's
    # go-ahead for that run, no repo or bucket, killed after it (big/hf_sandbox_l4b.sh). Delete it after the
    # competition (rules FAQ). docs/27B_재현.md "먼저 알아 둘 것" has the rule.
    KW_DATA_DIR=../06_코드/data python big/make_l4_subset.py --folds 1 2 --out dist/l4_inputs/data_f12.tar

Paths: the folds file is this repository's splits/folds_v1_k3_seed42.json; the photos are $KW_DATA_DIR/val (default
<repo>/data/val, as kw/paths.py; on the Mac the big-exl3 worktree reads the main worktree's ../06_코드/data).
Members: val/idmap.csv, val/all/truth.jsonl, and val/fold<k5>/images/<image_id>.jpg for every photo whose
3-fold number (splits/folds_v1_k3_seed42.json) is in --folds; with --bench also val/bench200/{manifest,truth}.jsonl
and its images. The k5 folder of a photo is the idmap "fold" column (data/val is laid out by the 5-fold file).
Checked 2026-11-30 against the two hand-made tars: identical member lists (699 and 552 files).
"""
import argparse
import csv
import json
import os
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VAL = Path(os.environ.get("KW_DATA_DIR") or REPO / "data") / "val"
K3 = REPO / "splits" / "folds_v1_k3_seed42.json"


def members(folds, bench):
    k3 = json.loads(K3.read_text(encoding="utf-8"))["fold_of"]
    rows = list(csv.DictReader((VAL / "idmap.csv").open(encoding="utf-8")))
    names = ["val/idmap.csv", "val/all/truth.jsonl"]
    for r in rows:
        if k3[r["sample_id"]] in folds:
            names.append(f"val/fold{r['fold']}/images/{r['image_id']}.jpg")
    if bench:
        names += ["val/bench200/manifest.jsonl", "val/bench200/truth.jsonl"]
        names += sorted(f"val/bench200/images/{p.name}" for p in (VAL / "bench200" / "images").glob("*.jpg"))
    return names


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", required=True)
    p.add_argument("--bench", action="store_true")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", type=Path)
    g.add_argument("--out", type=Path)
    a = p.parse_args()
    if not (VAL / "idmap.csv").is_file():
        raise SystemExit(f"no {VAL / 'idmap.csv'}: set KW_DATA_DIR to the folder that holds val/")
    want = members(set(a.folds), a.bench)
    if a.check:
        with tarfile.open(a.check) as t:
            have = sorted(m.name for m in t.getmembers() if m.isfile())
        print(json.dumps({"tar": str(a.check), "computed": len(want), "in_tar": len(have),
                          "identical_member_list": sorted(want) == have,
                          "only_computed": sorted(set(want) - set(have))[:5], "only_tar": sorted(set(have) - set(want))[:5]},
                         ensure_ascii=False, indent=1))
        return 0 if sorted(want) == have else 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(a.out, "w") as t:
        for name in want:
            t.add(VAL.parent / name, arcname=name)
    print(json.dumps({"out": str(a.out), "files": len(want)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
