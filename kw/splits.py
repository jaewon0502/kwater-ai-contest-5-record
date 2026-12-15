"""Multi-label stratified group K-fold over the groups from kw.groups (contract C4).

    .venv/bin/python -m kw.splits build                  # groups_v1.csv + folds for K=5 and K=3, seed 42
    .venv/bin/python -m kw.splits build --k 5 --seed 42  # one fold file only
    .venv/bin/python -m kw.splits table                  # per-fold tables (markdown) for the files on disk

Dev-only (not shipped). Folds are numbered 0..K-1; "fold k" means the photos that are held out
for validation when the model is trained on the other K-1 folds.

    from kw import splits
    fold_of = splits.load_folds()        # {sample_id: fold}, default splits/folds_v1_k5_seed42.json
    group_of = splits.load_groups()      # {sample_id: group_id}

How folds are made: every group is one indivisible unit. A greedy pass places the groups (largest
first) where the imbalance grows least, then single moves and pairwise swaps are applied while they
lower the imbalance; this is repeated from several seeded orders and the best result is kept.
Imbalance = weighted squared relative deviation, per fold, of: photo count, no_visible count,
positives of each of the 8 major codes and the photo count of each source family, plus a large
penalty for every (fold, major code) cell with no positive.
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from kw.paths import SPLITS
from kw.rt.codes import KOREAN_NAME, MAJOR_CODES, RARE_CODES

VERSION = "v1"
DEFAULT_K = 5
DEFAULT_SEED = 42
BUILD_KS = (5, 3)                 # K=3 is the plan's fallback when one training run is too expensive
GROUPS_CSV = SPLITS / f"groups_{VERSION}.csv"

FAMILIES = ("S", "stage", "ADD", "SBE", "CNEW", "SBC")
RESTARTS = 12                     # seeded restarts of greedy + local search
SWAP_TOP = 80                     # pairwise swaps are tried among this many largest groups
W_SIZE, W_NO_VISIBLE, W_CODE, W_FAMILY = 3.0, 1.0, 1.0, 0.3
EMPTY_CELL_PENALTY = 1000.0       # a major code with no validation positive in some fold


def folds_path(k=DEFAULT_K, seed=DEFAULT_SEED):
    return SPLITS / f"folds_{VERSION}_k{k}_seed{seed}.json"


# ----------------------------------------------------------------------------- readers

def load_groups(path=None):
    """{sample_id: group_id} from splits/groups_v1.csv."""
    path = Path(path) if path else GROUPS_CSV
    with open(path, encoding="utf-8", newline="") as handle:
        return {row["sample_id"]: row["group_id"] for row in csv.DictReader(handle)}


def load_group_rows(path=None):
    """The full groups file as a list of dicts (sample_id, group_id, family, rule)."""
    path = Path(path) if path else GROUPS_CSV
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_folds(path=None):
    """{sample_id: fold} from a folds file (default: K=5, seed 42)."""
    path = Path(path) if path else folds_path()
    data = json.loads(path.read_text(encoding="utf-8"))
    fold_of = {sample_id: int(fold) for sample_id, fold in data["fold_of"].items()}
    k = int(data["n_folds"])
    if set(fold_of.values()) != set(range(k)):
        raise ValueError(f"{path.name}: fold numbers are not exactly 0..{k - 1}")
    return fold_of


# ----------------------------------------------------------------------------- fold construction

def _features(row):
    """Per-photo counts that the folds should share evenly, in a fixed order."""
    feats = {"photos": 1, "no_visible": int(row["status"] != "hazard")}
    for code in MAJOR_CODES:
        feats[code] = int(code in row["codes"])
    for fam in FAMILIES:
        feats["fam:" + fam] = int(row["family"] == fam)
    return feats


def _weight(name):
    if name == "photos":
        return W_SIZE
    if name == "no_visible":
        return W_NO_VISIBLE
    if name.startswith("fam:"):
        return W_FAMILY
    return W_CODE


class _Balance:
    """Running per-fold totals and the imbalance cost; small enough to recompute cell by cell."""

    def __init__(self, names, totals, k):
        self.names = names
        self.k = k
        self.target = [totals[n] / k for n in names]
        self.weight = [_weight(n) for n in names]
        self.must_have = [n in MAJOR_CODES and totals[n] > 0 for n in names]
        self.sums = [[0] * len(names) for _ in range(k)]

    def cell(self, j, value):
        t = self.target[j]
        if t == 0:
            return 0.0
        cost = self.weight[j] * ((value - t) / t) ** 2
        if self.must_have[j] and value == 0:
            cost += EMPTY_CELL_PENALTY
        return cost

    def fold_cost(self, f):
        return sum(self.cell(j, v) for j, v in enumerate(self.sums[f]))

    def total(self):
        return sum(self.fold_cost(f) for f in range(self.k))

    def delta_add(self, f, vec, sign=1):
        """Cost change of fold f when vec is added (sign=1) or removed (sign=-1)."""
        d = 0.0
        for j, v in enumerate(vec):
            if v:
                d += self.cell(j, self.sums[f][j] + sign * v) - self.cell(j, self.sums[f][j])
        return d

    def apply(self, f, vec, sign=1):
        row = self.sums[f]
        for j, v in enumerate(vec):
            if v:
                row[j] += sign * v


def _assign(group_ids, vecs, names, totals, k, order):
    """Greedy placement in `order`, then moves and swaps until nothing improves. Returns (cost, {group: fold})."""
    bal = _Balance(names, totals, k)
    fold = {}
    for g in order:
        best = min(range(k), key=lambda f: (bal.delta_add(f, vecs[g]), f))
        fold[g] = best
        bal.apply(best, vecs[g])
    eps = 1e-12
    # Singles are balanced by moves alone; swaps matter for groups too big to move without hurting fold size.
    swappable = sorted(group_ids, key=lambda g: (-vecs[g][0], g))[:SWAP_TOP]
    improved = True
    while improved:
        improved = False
        for g in group_ids:                                   # single moves
            a = fold[g]
            gain_out = bal.delta_add(a, vecs[g], -1)
            best_f, best_d = a, -eps
            for f in range(k):
                if f == a:
                    continue
                d = gain_out + bal.delta_add(f, vecs[g])
                if d < best_d:
                    best_f, best_d = f, d
            if best_f != a:
                bal.apply(a, vecs[g], -1)
                bal.apply(best_f, vecs[g])
                fold[g] = best_f
                improved = True
        for i, g in enumerate(swappable):                     # pairwise swaps among the larger groups
            for h in swappable[i + 1:]:
                a, b = fold[g], fold[h]
                if a == b:
                    continue
                before = bal.fold_cost(a) + bal.fold_cost(b)
                bal.apply(a, vecs[g], -1); bal.apply(b, vecs[g])
                bal.apply(b, vecs[h], -1); bal.apply(a, vecs[h])
                if bal.fold_cost(a) + bal.fold_cost(b) < before - eps:
                    fold[g], fold[h] = b, a
                    improved = True
                else:                                         # undo
                    bal.apply(b, vecs[g], -1); bal.apply(a, vecs[g])
                    bal.apply(a, vecs[h], -1); bal.apply(b, vecs[h])
    return bal.total(), fold


def make_folds(rows, group_of, k=DEFAULT_K, seed=DEFAULT_SEED):
    """{sample_id: fold} with no group split across folds. Deterministic for a given (rows, groups, k, seed)."""
    names = list(_features(rows[0]))
    members = defaultdict(list)
    for row in rows:
        members[group_of[row["sample_id"]]].append(row)
    group_ids = sorted(members)                               # fixed iteration order
    if len(group_ids) < k:
        raise ValueError("fewer groups than folds")
    vecs = {}
    for g in group_ids:
        total = Counter()
        for row in members[g]:
            total.update(_features(row))
        vecs[g] = [total[n] for n in names]
    totals = {n: sum(vecs[g][j] for g in group_ids) for j, n in enumerate(names)}

    rng = random.Random(seed)                                 # .random() is stable across Python versions
    best = None
    for restart in range(RESTARTS):
        # Largest groups first; within that, a seeded jitter gives each restart a different order.
        jitter = {g: rng.random() for g in group_ids}
        if restart == 0:
            order = sorted(group_ids, key=lambda g: (-vecs[g][0], g))
        else:
            order = sorted(group_ids, key=lambda g: (-vecs[g][0] * (0.5 + jitter[g]), g))
        cost, fold = _assign(group_ids, vecs, names, totals, k, order)
        if best is None or cost < best[0] - 1e-12:
            best = (cost, fold)
    fold = best[1]

    # Renumber folds by first appearance in file order, so the labels do not depend on search details.
    relabel = {}
    fold_of = {}
    for row in rows:
        f = fold[group_of[row["sample_id"]]]
        relabel.setdefault(f, len(relabel))
        fold_of[row["sample_id"]] = relabel[f]
    return fold_of


def write_folds(fold_of, k, seed, path=None):
    path = Path(path) if path else folds_path(k, seed)
    payload = {"version": VERSION, "seed": seed, "n_folds": k, "fold_of": fold_of}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    return path


# ----------------------------------------------------------------------------- checks and tables

def check(rows, group_of, fold_of, k):
    """Raise if the split breaks contract C4; return {code: [positives per fold]} for the major codes."""
    ids = [row["sample_id"] for row in rows]
    if sorted(fold_of) != sorted(ids):
        raise ValueError("fold file does not cover exactly the training sample_ids")
    if sorted(group_of) != sorted(ids):
        raise ValueError("groups file does not cover exactly the training sample_ids")
    folds_of_group = defaultdict(set)
    for sid in ids:
        folds_of_group[group_of[sid]].add(fold_of[sid])
    spanning = sorted(g for g, fs in folds_of_group.items() if len(fs) > 1)
    if spanning:
        raise ValueError(f"groups spanning two folds: {spanning[:5]}")
    positives = {code: [0] * k for code in MAJOR_CODES}
    for row in rows:
        for code in row["codes"]:
            if code in positives:
                positives[code][fold_of[row["sample_id"]]] += 1
    return positives


def fold_table(rows, group_of, fold_of, k):
    """Markdown table: one row per fold with photos, groups, no_visible, positives per code, family mix."""
    positives = check(rows, group_of, fold_of, k)
    per = [{"photos": 0, "groups": set(), "no_visible": 0, "fam": Counter(), "rare": []} for _ in range(k)]
    for row in rows:
        f = fold_of[row["sample_id"]]
        per[f]["photos"] += 1
        per[f]["groups"].add(group_of[row["sample_id"]])
        per[f]["no_visible"] += int(row["status"] != "hazard")
        per[f]["fam"][row["family"]] += 1
        for code in row["codes"]:
            if code in RARE_CODES:
                per[f]["rare"].append(f"{code}({row['sample_id']})")
    short = {"fall_height": "fall", "slip_trip": "slip", "caught_in_machine": "caught", "struck_by_lifting": "struck",
             "electrical_energy": "elec", "fire_explosion": "fire", "chemical_exposure": "chem", "other": "other"}
    head = ["fold", "사진", "그룹", "위험없음"] + [short[c] for c in MAJOR_CODES] + list(FAMILIES) + ["희귀 코드 사진"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for f in range(k):
        cells = [str(f), str(per[f]["photos"]), str(len(per[f]["groups"])), str(per[f]["no_visible"])]
        cells += [str(positives[c][f]) + ("(!)" if positives[c][f] == 0 else "") for c in MAJOR_CODES]
        cells += [str(per[f]["fam"][fam]) for fam in FAMILIES]
        cells.append(", ".join(per[f]["rare"]) or "-")
        lines.append("| " + " | ".join(cells) + " |")
    total = ["합계", str(len(rows)), str(len(set(group_of.values()))), str(sum(p["no_visible"] for p in per))]
    total += [str(sum(positives[c])) for c in MAJOR_CODES]
    total += [str(sum(p["fam"][fam] for p in per)) for fam in FAMILIES] + [""]
    lines.append("| " + " | ".join(total) + " |")
    empty = [(c, f) for c in MAJOR_CODES for f in range(k) if positives[c][f] == 0]
    if empty:
        lines.append("")
        lines.append("검증 쪽 양성이 0인 칸(!): " + ", ".join(f"{KOREAN_NAME[c]}({c}) fold {f}" for c, f in empty))
    return "\n".join(lines)


def largest_groups_table(group_of, fold_of, top=12):
    size = Counter(group_of.values())
    fold = {group_of[s]: f for s, f in fold_of.items()}
    lines = ["| 그룹 | 사진 | fold |", "|---|---|---|"]
    for g, n in sorted(size.items(), key=lambda kv: (-kv[1], kv[0]))[:top]:
        lines.append(f"| {g} | {n} | {fold[g]} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- CLI

def build(ks=BUILD_KS, seed=DEFAULT_SEED, log=sys.stderr):
    """Rebuild splits/groups_v1.csv, then one folds file per K. Returns the written paths."""
    from kw import groups
    group_of = groups.build_groups(log=log)
    rows = groups.load_rows()
    written = [GROUPS_CSV]
    for k in ks:
        fold_of = make_folds(rows, group_of, k=k, seed=seed)
        check(rows, group_of, fold_of, k)
        written.append(write_folds(fold_of, k, seed))
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kw.splits", description="그룹 단위 검증 분할을 만들고 표로 확인한다.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_build = sub.add_parser("build", help="groups_v1.csv 와 fold 파일을 다시 만든다")
    p_build.add_argument("--k", type=int, nargs="+", default=None, help="fold 수 (기본: 5 와 3 둘 다)")
    p_build.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_table = sub.add_parser("table", help="fold별 표를 마크다운으로 출력한다")
    p_table.add_argument("--k", type=int, nargs="+", default=None)
    p_table.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    if args.cmd == "build":
        for path in build(tuple(args.k) if args.k else BUILD_KS, args.seed):
            print(f"저장: {path.relative_to(SPLITS.parent)}")
        return 0

    from kw import groups
    rows = groups.load_rows()
    group_of = load_groups()
    for k in (tuple(args.k) if args.k else BUILD_KS):
        path = folds_path(k, args.seed)
        fold_of = load_folds(path)
        print(f"### K={k}, seed {args.seed} ({path.name})\n")
        print(fold_table(rows, group_of, fold_of, k))
        print()
        print(largest_groups_table(group_of, fold_of))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
