"""Fourth adversarial pass over the validation split and data/val (kw.groups, kw.splits, kw.evalinput).

    .venv/bin/python -m pytest tests/adversarial/test_adv_splits_w4.py -q                        # defects show as xfailed
    .venv/bin/python -m pytest tests/adversarial/test_adv_splits_w4.py -q --runxfail             # defects show as failures
    .venv/bin/python -m pytest tests/adversarial/test_adv_splits_w4.py -q -m "slow or not slow"  # plus the from-scratch rebuild (~15 min)

Part 1 records what was tried and passed: every split invariant recomputed from the files without kw, a rebuild
of the split from nothing (DINOv2 features and all 545,490 pair scores into a temporary folder), and a search for
near-identical label sentences across folds that includes the prevention sentences.

Part 2 holds the defects found on 2026-11-28 (fourth pass), each xfail(strict=True): green while open, XPASS
(red) once fixed, which is the moment to delete the mark.

Photos are handled by script only: nothing here prints or stores pixels or label text.
"""

import csv
import hashlib
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
TRAIN = REPO.parent / "00_원자료" / "data" / "kwater-train"
SPLITS = REPO / "splits"
VAL = REPO / "data" / "val"
WORK = REPO / "data" / "work" / "splits"
TRAIN_FMT = REPO / "data" / "train_fmt"
MAJOR = ("fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting", "electrical_energy",
         "fire_explosion", "chemical_exposure", "other")

needs_train = pytest.mark.skipif(not (TRAIN / "train.jsonl").is_file(), reason="학습 데이터(kwater-train)가 없습니다")
needs_val = pytest.mark.skipif(not (VAL / "idmap.csv").is_file(), reason="data/val 을 아직 만들지 않았습니다")


def defect(severity, text):
    return pytest.mark.xfail(strict=True, reason=f"{severity}: {text}")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def rows():
    return [json.loads(line) for line in (TRAIN / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def folds(k):
    return json.loads((SPLITS / f"folds_v1_k{k}_seed42.json").read_text(encoding="utf-8"))["fold_of"]


def groups_file():
    with open(SPLITS / "groups_v1.csv", encoding="utf-8", newline="") as handle:
        return {r["sample_id"]: r["group_id"] for r in csv.DictReader(handle)}


# ============================================================================= part 1: what was tried (passes)

@needs_train
@pytest.mark.parametrize("k", (5, 3))
def test_split_invariants_recomputed_without_kw(rows, k):
    """Every sample once, group_id = first member in file order, no group in two folds, every major code in every fold."""
    ids = [r["sample_id"] for r in rows]
    pos = {s: n for n, s in enumerate(ids)}
    gof, fo = groups_file(), folds(k)
    assert sorted(gof) == sorted(ids) == sorted(fo)
    members = defaultdict(list)
    for s in ids:
        members[gof[s]].append(s)
    assert all(g == min(m, key=pos.get) for g, m in members.items())
    assert all(len({fo[s] for s in m}) == 1 for m in members.values())
    for code in MAJOR:
        per = [sum(1 for r in rows if fo[r["sample_id"]] == f and code in r["target"]["hazards"]) for f in range(k)]
        assert min(per) >= 1, (code, per)
    sizes = [sum(1 for s in ids if fo[s] == f) for f in range(k)]
    assert max(sizes) - min(sizes) <= 1


@needs_train
def test_label_sentences_including_prevention_have_no_near_identical_pair(rows):
    """evidence / prevention / scene_note / scene_evidence sentences (10+ characters) of two different photos:
    character-trigram Jaccard below 0.8 everywhere (measured maximum 0.758, a prevention pair)."""
    sentences = []
    for k, r in enumerate(rows):
        t = r["target"]
        texts = [h[key] for h in t["hazards"].values() for key in ("evidence", "prevention")]
        texts += [t.get("scene_evidence") or "", (r.get("notes") or {}).get("scene_note") or ""]
        for text in texts:
            s = re.sub(r"\s+", "", text)
            if len(s) >= 10:
                sentences.append((k, frozenset(s[i:i + 3] for i in range(len(s) - 2))))
    vocab = {}
    for _, grams in sentences:
        for g in grams:
            vocab.setdefault(g, len(vocab))
    m = np.zeros((len(sentences), len(vocab)), dtype=np.float32)
    for row, (_, grams) in enumerate(sentences):
        m[row, [vocab[g] for g in grams]] = 1
    inter = m @ m.T
    size = m.sum(axis=1)
    jac = inter / np.maximum(size[:, None] + size[None, :] - inter, 1)
    owner = np.array([k for k, _ in sentences])
    jac[owner[:, None] == owner[None, :]] = 0
    assert float(jac.max()) < 0.8


@needs_train
@pytest.mark.slow
def test_split_rebuilt_from_nothing_is_bit_identical(tmp_path):
    """Features and every pair score extracted again into a temporary WORK folder: matrices bit-identical to the cache,
    groups and both fold files byte-identical to splits/ (measured 838 s on the M2 Pro)."""
    script = (
        "import sys, numpy as np; from pathlib import Path; from kw import groups, splits\n"
        "work = Path(sys.argv[1]); work.mkdir(parents=True, exist_ok=True); ref_dir = groups.WORK\n"
        "groups.WORK = work; groups.LINKS_CSV = work / 'links_v1.csv'\n"
        "rows = groups.load_rows(); scores = groups.pair_scores(rows, force=True, log=None)\n"
        "ref = np.load(ref_dir / f'pairs_v1_{groups._cache_key(rows)}.npz')\n"
        "for name in ('cls', 'sym', 'crop', 'phash', 'dhash', 'phash_region', 'size'):\n"
        "    assert np.asarray(scores[name]).tobytes() == ref[name].tobytes(), name\n"
        "g = groups.groups_from_links(rows, groups.find_links(rows, scores))\n"
        "groups.write_groups(rows, g, work / 'groups_v1.csv')\n"
        "for k in (5, 3):\n"
        "    splits.write_folds(splits.make_folds(rows, g, k=k, seed=42), k, 42, work / f'folds_v1_k{k}_seed42.json')\n"
    )
    if not sorted(WORK.glob("pairs_v1_*.npz")):
        pytest.skip("쌍 점수 캐시가 없어 비교할 기준이 없습니다")
    subprocess.run([".venv/bin/python", "-B", "-c", script, str(tmp_path)], cwd=REPO, check=True, timeout=3600)
    for name in ("groups_v1.csv", "folds_v1_k5_seed42.json", "folds_v1_k3_seed42.json"):
        assert (tmp_path / name).read_bytes() == (SPLITS / name).read_bytes(), name


# ============================================================================= part 2: defects (xfail strict)

# W4-SPL-1 (fixed 2026-11-28 by `make convert`; docs/분할기준.md 9 now names data/train_fmt too): now a guard.
@pytest.mark.skipif(not TRAIN_FMT.is_dir(), reason="data/train_fmt 가 없습니다")
def test_training_folders_carry_the_current_folds():
    current = {5: folds(5), 3: folds(3)}
    sha = {5: sha256(SPLITS / "folds_v1_k5_seed42.json"), 3: sha256(SPLITS / "folds_v1_k3_seed42.json")}
    checked = 0
    for train in sorted(TRAIN_FMT.glob("*/train.jsonl")):
        stats = json.loads((train.parent / "stats.json").read_text(encoding="utf-8"))
        for column, spec in (stats.get("fold_columns") or {}).items():
            assert spec["sha256"] == sha[int(column[-1])], (train.parent.name, column)
        for line in train.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert row.get("fold") == current[5][row["sample_id"]], (train.parent.name, "fold")
            for k in (5, 3):
                if f"fold_k{k}" in row:
                    assert row[f"fold_k{k}"] == current[k][row["sample_id"]], (train.parent.name, k)
        checked += 1
    assert checked


# Fixed 2026-11-28 (W4-SPL-2): the canonical split files were committed with the wave 4 integration, the xfail
# marker was removed and the test now guards it (HEAD is what tools/make_code_bundle.sh ships to Colab).
def test_the_canonical_split_files_are_committed():
    for name in ("groups_v1.csv", "folds_v1_k5_seed42.json", "folds_v1_k3_seed42.json"):
        head = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:splits/{name}"], capture_output=True, check=True).stdout
        assert head == (SPLITS / name).read_bytes(), name


@pytest.mark.skipif(not sorted(WORK.glob("pairs_v1_*.npz")), reason="쌍 점수 캐시가 없습니다")
@defect("low", "W4-SPL-3: np.savez writes the caches in place, so an interrupted build leaves a truncated .npz; "
               "_load_cache then raises BadZipFile instead of treating it as missing, and every later "
               "`kw.splits build` stops until the file is deleted by hand")
def test_a_truncated_cache_is_treated_as_missing(tmp_path):
    from kw import groups
    rows = groups.load_rows()
    src = sorted(WORK.glob("pairs_v1_*.npz"))[-1]
    broken = tmp_path / src.name
    with open(src, "rb") as handle:
        broken.write_bytes(handle.read(4_000_000))
    assert groups._load_cache(broken, rows, log=None) is None


@needs_train
@defect("low", "W4-SPL-4: `kw.evalinput verify` reports every other broken input as a failed item, but a "
               "build_info.json that is not valid JSON (an interrupted Drive copy) ends it with a JSONDecodeError traceback")
def test_verify_reports_a_broken_build_info_instead_of_crashing(tmp_path, monkeypatch):
    from kw import evalinput
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    out = tmp_path / "val"
    out.mkdir()
    (out / "build_info.json").write_text('{"digest": "abc"', encoding="utf-8")
    report = evalinput.verify(out_dir=out, log=None)
    assert not report.ok
