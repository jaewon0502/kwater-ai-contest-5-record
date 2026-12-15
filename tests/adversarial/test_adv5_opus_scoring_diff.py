"""Differential test: kw.scoring.score against an independent reference (adv5_opus_scoring_oracle).

The reference takes validity from the organiser's check_output.py executed unchanged, and the
formula straight from the rule text. Random submissions are seeded and built from the real truth
file data/val/all/truth.jsonl (skipped when it is absent).

    .venv/bin/python -m pytest tests/adversarial/test_adv5_opus_scoring_diff.py -q
    .venv/bin/python tests/adversarial/test_adv5_opus_scoring_diff.py 3000      # long run, prints a summary
"""

import json
import math
import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO))

import adv5_opus_scoring_oracle as ref  # noqa: E402
from kw import scoring  # noqa: E402

TRUTH_ALL = REPO / "data" / "val" / "all" / "truth.jsonl"
CODES = ref.CODES
LIK = (("최하", 1), ("하", 2), ("중", 3), ("상", 4), ("최상", 5))
SEV = (("소", 1), ("중", 2), ("대", 3), ("최대", 4))
BANDS = ((3, "매우낮음"), (6, "낮음"), (8, "보통"), (12, "약간높음"), (15, "높음"), (20, "매우높음"))

pytestmark = pytest.mark.skipif(not TRUTH_ALL.exists(), reason="data/val/all/truth.jsonl not built")


def band(score):
    return next(g for top, g in BANDS if score <= top)


def risk_level(rng, broken=None):
    (lg, ls), (sg, ss) = rng.choice(LIK), rng.choice(SEV)
    r = {"likelihood": {"grade": lg, "score": ls}, "severity": {"grade": sg, "score": ss},
         "risk": {"grade": band(ls * ss), "score": ls * ss}}
    if broken == "product":
        r["risk"]["score"] = ls * ss + 1 if ls * ss < 20 else 19
    elif broken == "band":
        r["risk"]["grade"] = rng.choice([g for _, g in BANDS if g != band(ls * ss)])
    elif broken == "pair":
        r["likelihood"]["grade"] = rng.choice([g for g, s in LIK if s != ls])
    elif broken == "float":
        r["likelihood"]["score"] = float(ls)
        r["risk"]["score"] = float(ls * ss)
    return r


def hazard_item(rng, broken=None):
    return {"evidence": "바닥에 케이블이 늘어져 있다.", "prevention": "케이블을 정리한다.",
            "references": [{"kind": "law", "id": "OSH-3"}], "risk_level": risk_level(rng, broken)}


def pred_obj(rng, image_id, codes, broken=None):
    if not codes:
        return {"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard",
                "hazards": {}, "scene_evidence": "통로에 적치물이 없다."}
    hz = {}
    for k, c in enumerate(codes):
        hz[c] = hazard_item(rng, broken if k == 0 else None)
    return {"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": hz}


def random_codes(rng):
    n = rng.choices([0, 1, 2, 3], weights=[3, 5, 3, 1])[0]
    pool = list(CODES) + ["other", "fall_height", "slip_trip"]
    return list(dict.fromkeys(rng.sample(pool, n)))[:3]


SCHEMA_BREAKS = ("extra_top", "no_scene", "scene_with_hazard", "long_evidence", "newline", "refs4",
                 "bad_law", "version", "status_case", "four_codes", "empty_hazard", "bool_score",
                 "nan", "dupkey", "unknown_code", "upper_id")


def schema_broken_line(rng, image_id, truth_obj):
    kind = rng.choice(SCHEMA_BREAKS)
    obj = pred_obj(rng, image_id, random_codes(rng) or ["fall_height"])
    if kind == "extra_top":
        obj["confidence"] = 0.5
    elif kind == "no_scene":
        obj = pred_obj(rng, image_id, [])
        del obj["scene_evidence"]
    elif kind == "scene_with_hazard":
        obj["scene_evidence"] = "x"
    elif kind == "long_evidence":
        next(iter(obj["hazards"].values()))["evidence"] = "가" * 241
    elif kind == "newline":
        next(iter(obj["hazards"].values()))["prevention"] = "정리\n한다"
    elif kind == "refs4":
        next(iter(obj["hazards"].values()))["references"] = [{"kind": "law", "id": "OSH-3"}] * 4
    elif kind == "bad_law":
        next(iter(obj["hazards"].values()))["references"] = [{"kind": "law", "id": "OSH-3조"}]
    elif kind == "version":
        obj["schema_version"] = "1"
    elif kind == "status_case":
        obj["status"] = "Hazard"
    elif kind == "four_codes":
        obj = pred_obj(rng, image_id, ["fall_height", "slip_trip", "other", "fire_explosion"])
    elif kind == "empty_hazard":
        obj["hazards"] = {}
    elif kind == "bool_score":
        next(iter(obj["hazards"].values()))["risk_level"]["severity"] = {"grade": "소", "score": True}
    elif kind == "unknown_code":
        obj["hazards"]["fall"] = hazard_item(rng)
        obj["hazards"] = dict(list(obj["hazards"].items())[-3:])
    elif kind == "upper_id":
        obj["image_id"] = image_id.upper()
    text = json.dumps(obj, ensure_ascii=False)
    if kind == "nan":
        text = text.replace('"score": 1', '"score": NaN', 1).replace('"score": 2', '"score": NaN', 1)
        if "NaN" not in text:
            text = text[:-1] + ', "x": NaN}'
    elif kind == "dupkey":
        text = text[:-1] + ', "status": "hazard"}'
    return text


def build_lines(rng, universe, truth, extra_ids):
    """Lines for one random submission (list of str), plus the planted cases for the record."""
    lines = []
    for image_id in universe:
        kind = rng.choices(
            ["copy", "rand", "drop", "dup", "badrisk", "schema", "float", "garbage", "nonobj", "crlf_blank"],
            weights=[30, 30, 6, 4, 5, 8, 3, 2, 2, 2])[0]
        tobj = truth[image_id]
        if kind == "copy":
            lines.append(json.dumps(tobj, ensure_ascii=False))
        elif kind == "rand":
            lines.append(json.dumps(pred_obj(rng, image_id, random_codes(rng)), ensure_ascii=False))
        elif kind == "drop":
            pass
        elif kind == "dup":
            lines.append(json.dumps(tobj, ensure_ascii=False))
            lines.append(json.dumps(pred_obj(rng, image_id, random_codes(rng)), ensure_ascii=False))
        elif kind == "badrisk":
            lines.append(json.dumps(pred_obj(rng, image_id, random_codes(rng) or ["slip_trip"],
                                             broken=rng.choice(["product", "band", "pair"])), ensure_ascii=False))
        elif kind == "schema":
            lines.append(schema_broken_line(rng, image_id, tobj))
        elif kind == "float":
            lines.append(json.dumps(pred_obj(rng, image_id, random_codes(rng) or ["other"], broken="float"),
                                    ensure_ascii=False))
        elif kind == "garbage":
            lines.append(json.dumps(tobj, ensure_ascii=False)[:-7])          # cut off
        elif kind == "nonobj":
            lines.append(rng.choice(['[1, 2]', '"%s"' % image_id, '3', 'null', 'true', '[{"image_id": "%s"}]' % image_id]))
        elif kind == "crlf_blank":
            lines.append(json.dumps(tobj, ensure_ascii=False) + "\r")
            lines.append("   \t")
    for image_id in extra_ids:                       # truth ids outside the manifest, or unknown ids
        lines.append(json.dumps(pred_obj(rng, image_id, random_codes(rng)), ensure_ascii=False))
    rng.shuffle(lines)
    return lines


def to_files(rng, lines):
    """Split lines into 1-3 files with random BOM / trailing newline / CRLF; returns list of bytes."""
    k = rng.choices([1, 2, 3], weights=[6, 3, 1])[0]
    parts = [[] for _ in range(k)]
    for line in lines:
        parts[rng.randrange(k)].append(line)
    out = []
    for part in parts:
        sep = rng.choice(["\n", "\n", "\r\n"])
        body = sep.join(part) + (sep if rng.random() < 0.8 else "")
        raw = body.encode("utf-8")
        if rng.random() < 0.15:
            raw = ref.BOM + raw
        if rng.random() < 0.03:
            raw = ref.BOM + ref.BOM + raw                              # double BOM: first line unreadable
        if rng.random() < 0.02:
            raw = raw + b"\xff\n"                                     # not UTF-8: E06 for this file
        if rng.random() < 0.02:
            raw = raw + b'{"image_id": ["a"]}\n'                       # kit dies before the count
        out.append(raw)
    return out


def make_case(seed, truth_all, ids_all):
    rng = random.Random(seed)
    n = rng.choice([5, 12, 30, 60])
    # Always keep the rare-code photos available so rare codes appear in truth now and then.
    rare_ids = [i for i in ids_all if set(truth_all[i]["hazards"]) & set(ref.RARE)]
    chosen = rng.sample(ids_all, n)
    if rng.random() < 0.3:
        chosen += [i for i in rare_ids if i not in chosen][: rng.randint(1, 3)]
    truth = {i: truth_all[i] for i in chosen}
    manifest = None
    extra = []
    if rng.random() < 0.4:
        manifest = rng.sample(chosen, max(1, len(chosen) - rng.randint(0, len(chosen) // 3)))
        extra = [i for i in chosen if i not in manifest][:3]
    if rng.random() < 0.3:
        extra.append("%032x" % rng.getrandbits(128))
    universe = manifest if manifest is not None else chosen
    lines = build_lines(rng, universe, truth, extra)
    return truth, manifest, to_files(rng, lines)


def compare(seed, truth_all, ids_all, tmp):
    truth, manifest, raws = make_case(seed, truth_all, ids_all)
    tdir = Path(tmp) / f"s{seed}"
    tdir.mkdir(parents=True, exist_ok=True)
    tpath = tdir / "truth.jsonl"
    tpath.write_text("".join(json.dumps(truth[i], ensure_ascii=False) + "\n" for i in truth), encoding="utf-8")
    paths = []
    for k, raw in enumerate(raws):
        p = tdir / f"pred{k}.jsonl"
        p.write_bytes(raw)
        paths.append(p)
    got = scoring.score(paths, tpath, manifest_ids=manifest)
    want = ref.reference_score(raws, truth, manifest)
    problems = []
    if not math.isclose(got["rule_score"], want["rule_score"], abs_tol=1e-9):
        problems.append(("rule_score", got["rule_score"], want["rule_score"]))
    if not math.isclose(got["major8_score"], want["major8_score"], abs_tol=1e-9):
        problems.append(("major8_score", got["major8_score"], want["major8_score"]))
    for key in ("rule_codes", "major8_codes", "n_images", "n_valid", "n_exact_match"):
        if got[key] != want[key]:
            problems.append((key, got[key], want[key]))
    for c in CODES:
        g, w = got["per_code"][c], want["per_code"][c]
        if (g["tp"], g["fp"], g["fn"]) != (w["tp"], w["fp"], w["fn"]) or (g["f1"] is None) != (w["f1"] is None):
            problems.append(("per_code", c, g, w))
    for key, value in want["risk_agreement"].items():
        gv = got["risk_agreement"][key]
        if (gv is None) != (value is None) or (value is not None and not math.isclose(gv, value, abs_tol=1e-12)):
            problems.append(("risk_agreement", key, gv, value))
    want_fe = {str(paths[k]) for k in want["file_errors"]}
    if set(got["file_errors"]) != want_fe:
        problems.append(("file_errors", sorted(got["file_errors"]), sorted(want_fe)))
    if got["n_valid"] + got["n_invalid"] + got["n_missing"] != got["n_images"]:
        problems.append(("partition", got["n_valid"], got["n_invalid"], got["n_missing"], got["n_images"]))
    if got["exact_match"] is not None and not math.isclose(got["exact_match"], got["n_exact_match"] / got["n_images"]):
        problems.append(("exact_match", got["exact_match"]))
    return problems


@pytest.fixture(scope="module")
def truth_all():
    t = ref.load_truth_codes(TRUTH_ALL)
    return t, sorted(t)


@pytest.mark.parametrize("block", range(6))
def test_random_submissions_match_reference(block, truth_all, tmp_path):
    t, ids = truth_all
    bad = {}
    for seed in range(block * 100, block * 100 + 100):
        problems = compare(seed, t, ids, tmp_path)
        if problems:
            bad[seed] = problems
    assert not bad, json.dumps({k: v[:3] for k, v in list(bad.items())[:5]}, ensure_ascii=False, default=str)


def test_real_truth_perturbations(truth_all, tmp_path):
    """Whole 1,045-line truth: drop / duplicate / break risk / rare codes / extra ids / split in folds."""
    t, ids = truth_all
    rng = random.Random(7)
    base = [json.dumps(t[i], ensure_ascii=False) for i in ids]
    cases = {}
    lines = list(base)
    for k in sorted(rng.sample(range(len(lines)), 40), reverse=True):
        del lines[k]
    cases["drop40"] = ["\n".join(lines) + "\n"]
    lines = list(base) + rng.sample(base, 25)
    cases["dup25"] = ["\n".join(lines) + "\n"]
    lines = list(base)
    for k in rng.sample(range(len(lines)), 30):
        obj = json.loads(lines[k])
        if obj["hazards"]:
            c = next(iter(obj["hazards"]))
            obj["hazards"][c]["risk_level"]["risk"]["score"] += 1
        lines[k] = json.dumps(obj, ensure_ascii=False)
    cases["badrisk30"] = ["\n".join(lines) + "\n"]
    lines = []
    for i in ids:
        obj = json.loads(json.dumps(t[i]))
        if obj["hazards"] and len(obj["hazards"]) < 3 and rng.random() < 0.05:
            obj["hazards"][rng.choice(ref.RARE)] = hazard_item(rng)
        lines.append(json.dumps(obj, ensure_ascii=False))
    cases["rare_fp"] = ["\n".join(lines) + "\n"]
    cases["extra_ids"] = ["\n".join(base + [json.dumps(pred_obj(rng, "%032x" % rng.getrandbits(128), ["other"]))
                                            for _ in range(20)]) + "\n"]
    folds = [base[k::5] for k in range(5)]
    cases["five_files"] = ["\n".join(f) + "\n" for f in folds]
    cases["five_files_no_newline_bom"] = [("﻿" if k % 2 else "") + "\n".join(f) for k, f in enumerate(folds)]
    cases["four_of_five"] = ["\n".join(f) + "\n" for f in folds[:4]]
    cases["fold_twice"] = ["\n".join(folds[0]) + "\n", "\n".join(folds[0]) + "\n"]
    bad = {}
    for name, texts in cases.items():
        raws = [x.encode("utf-8") for x in texts]
        d = tmp_path / name
        d.mkdir()
        paths = []
        for k, raw in enumerate(raws):
            (d / f"p{k}.jsonl").write_bytes(raw)
            paths.append(d / f"p{k}.jsonl")
        got = scoring.score(paths, TRUTH_ALL)
        want = ref.reference_score(raws, t)
        if not math.isclose(got["rule_score"], want["rule_score"], abs_tol=1e-9) or got["n_valid"] != want["n_valid"] \
                or not math.isclose(got["major8_score"], want["major8_score"], abs_tol=1e-9):
            bad[name] = (got["rule_score"], want["rule_score"], got["n_valid"], want["n_valid"])
    assert not bad, bad


if __name__ == "__main__":
    import tempfile
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
    t = ref.load_truth_codes(TRUTH_ALL)
    ids = sorted(t)
    n_bad, stats = 0, {"files": 0, "manifest": 0, "file_errors": 0, "zero": 0}
    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(start, start + n):
            problems = compare(seed, t, ids, tmp)
            truth, manifest, raws = make_case(seed, t, ids)
            stats["files"] += len(raws)
            stats["manifest"] += manifest is not None
            if problems:
                n_bad += 1
                if n_bad <= 5:
                    print(seed, json.dumps(problems[:3], ensure_ascii=False, default=str)[:600])
    print(f"cases {n} (seeds {start}..{start + n - 1}), mismatching {n_bad}, files {stats['files']}, "
          f"with manifest {stats['manifest']}")
