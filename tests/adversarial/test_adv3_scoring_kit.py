"""Adversarial tests for kw.scoring and kw.kitcheck by a third independent verifier (2026-11-28).

    .venv/bin/python -m pytest tests/adversarial/test_adv3_scoring_kit.py -q                         # open defects show as xfailed
    .venv/bin/python -m pytest tests/adversarial/test_adv3_scoring_kit.py -q --runxfail              # open defects show as failures
    .venv/bin/python -m pytest tests/adversarial/test_adv3_scoring_kit.py -q -m "slow or not slow"   # also the 1,000-case run

Part 1 scores seeded random submissions with a reference written from the rule text alone
(00_원자료/대회규정_원문.md, 정량 평가) and compares every number with kw.scoring. Validity in the
reference is the organiser's own loop: kit_local/kit/check_output.py is exec'd once to get its
validator / risk_problem / unique objects and the per-line loop below is a copy of the script's.
Part 2 perturbs the real data/val/all/truth.jsonl and checks closed-form scores.
Part 3 runs the organiser script unchanged (subprocess) next to the kw.kitcheck port on odd inputs.
Tests marked xfail(strict=True) reproduce an open defect: green while it is open, XPASS once fixed.
The scorer fixer (2026-11-28) fixed ADV3-1 and ADV3-3 and resolved ADV3-2 in the docstring; their markers are gone.
"""

import json
import math
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from kw import kitcheck, scoring

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "kit_local/kit/check_output.py"
TRUTH = ROOT / "data/val/all/truth.jsonl"
IDMAP = ROOT / "data/val/idmap.csv"
MIB = 1024 ** 2
BOM = b"\xef\xbb\xbf"
ALL = ("fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting", "electrical_energy",
       "drowning_inundation", "fire_explosion", "confined_space", "chemical_exposure",
       "thermal_weather", "other")
RARE = {"confined_space", "drowning_inundation", "thermal_weather"}
L = [("최하", 1), ("하", 2), ("중", 3), ("상", 4), ("최상", 5)]
S = [("소", 1), ("중", 2), ("대", 3), ("최대", 4)]
BANDS = [(3, "매우낮음"), (6, "낮음"), (8, "보통"), (12, "약간높음"), (15, "높음"), (20, "매우높음")]

pytestmark = pytest.mark.skipif(not TRUTH.is_file(), reason="data/val/all/truth.jsonl 이 없습니다 (python -m kw.evalinput build)")


def open_defect(severity, text):
    return pytest.mark.xfail(strict=True, reason=f"{severity}: {text}")


# --------------------------------------------------------------------------- reference scorer

def _kit_namespace(tmp):
    """Module-level objects of the organiser script (it exits at "submission.jsonl 이 없습니다")."""
    inp, out = tmp / "kit_in", tmp / "kit_out"
    inp.mkdir()
    out.mkdir()
    (inp / "manifest.jsonl").write_text("", encoding="utf-8")
    ns = {"__file__": str(KIT), "__name__": "kit_ns"}
    argv, sys.argv = sys.argv, ["check_output.py", str(inp), str(out)]
    try:
        exec(compile(KIT.read_text(encoding="utf-8"), str(KIT), "exec"), ns)
    except SystemExit:
        pass
    finally:
        sys.argv = argv
    return ns


@pytest.fixture(scope="module")
def kit_ns(tmp_path_factory):
    return _kit_namespace(tmp_path_factory.mktemp("kitns"))


def ref_kit_valid(ns, ids, raw):
    """The organiser loop from `if raw.startswith(BOM)` on -> {image_id: obj} of the valid lines.
    Raises TypeError where the organiser script raises it (unhashable image_id)."""
    if raw.startswith(BOM):
        raw = raw[3:]
    wanted = set(ids)
    lines_by_id = {}
    for line in raw.split(b"\n"):
        line = line.rstrip(b"\r")
        if not line.strip():
            continue
        try:
            obj = json.loads(line.decode("utf-8"), object_pairs_hook=ns["unique"])
            image_id = obj.get("image_id") if isinstance(obj, dict) else None
        except (ValueError, RecursionError):
            obj, image_id = None, None
        if obj is None:
            continue
        if image_id not in wanted:
            continue
        if len(line) > MIB:
            lines_by_id.setdefault(image_id, []).append(None)
            continue
        lines_by_id.setdefault(image_id, []).append(obj)
    valid = {}
    for image_id in ids:
        got = lines_by_id.get(image_id)
        if not got or len(got) > 1 or got[0] is None:
            continue
        if list(ns["validator"].iter_errors(got[0])) or ns["risk_problem"](got[0]):
            continue
        valid[image_id] = got[0]
    return valid


def ref_score(ns, file_bytes, truth_path, manifest_ids=None):
    """Rule text: per code F1 = 2TP/(2TP+FP+FN) over all photos, mean over codes that occur in truth or
    prediction, x 70. Invalid line / no line = no prediction. Each file is one run: a non-UTF-8 file or one
    that stops the organiser script adds no line; each file loses its own BOM; lines are pooled."""
    truth = {}
    for line in Path(truth_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            truth[obj["image_id"]] = obj
    universe = list(manifest_ids) if manifest_ids is not None else list(truth)
    pooled = []
    for raw in file_bytes:
        try:
            raw.decode("utf-8")
            ref_kit_valid(ns, list(truth), raw)
        except (UnicodeDecodeError, TypeError):
            continue
        pooled.extend((raw[3:] if raw.startswith(BOM) else raw).split(b"\n"))
    valid = ref_kit_valid(ns, universe, b"\n" + b"\n".join(pooled))

    def macro(drop_rare):
        per = {}
        for c in ALL:
            if drop_rare and c in RARE:
                continue
            t = {i for i in universe if c in truth[i]["hazards"]}
            p = {i for i in universe if i in valid and c in valid[i]["hazards"]}
            per[c] = (len(t & p), len(p - t), len(t - p))
        used = [c for c, (tp, fp, fn) in per.items() if tp + fp + fn]
        value = sum(2 * per[c][0] / (2 * per[c][0] + per[c][1] + per[c][2]) for c in used) / len(used) if used else 0.0
        return per, used, value

    per, used, value = macro(False)
    _, used8, value8 = macro(True)
    gaps = [(abs(truth[i]["hazards"][c]["risk_level"]["likelihood"]["score"] - h["risk_level"]["likelihood"]["score"]),
             abs(truth[i]["hazards"][c]["risk_level"]["severity"]["score"] - h["risk_level"]["severity"]["score"]))
            for i in universe if i in valid for c, h in valid[i]["hazards"].items() if c in truth[i]["hazards"]]

    def rate(axis, tol):
        return sum(g[axis] <= tol for g in gaps) / len(gaps) if gaps else None

    return {"rule_score": 70 * value, "major8_score": 70 * value8, "rule_codes": used, "major8_codes": used8,
            "per_code": per, "n_valid": len([i for i in universe if i in valid]), "n_images": len(universe),
            "risk": {"likelihood_exact": rate(0, 0), "likelihood_within1": rate(0, 1),
                     "severity_exact": rate(1, 0), "severity_within1": rate(1, 1), "n": len(gaps)}}


# --------------------------------------------------------------------------- random submissions

def _risk(rng, bad):
    lg, ls = rng.choice(L)
    sg, ss = rng.choice(S)
    p = ls * ss
    grade = next(g for top, g in BANDS if p <= top)
    rk = {"grade": grade, "score": p}
    if bad:
        kind = rng.randrange(3)
        if kind == 0:
            rk["score"] = p + 1 if p < 20 else p - 1
        elif kind == 1:
            rk["grade"] = rng.choice([g for _, g in BANDS if g != grade])
        else:
            lg = rng.choice([g for g, _ in L if g != lg])
    return {"likelihood": {"grade": lg, "score": ls}, "severity": {"grade": sg, "score": ss}, "risk": rk}


def _line(rng, image_id, truth_obj, p_bad, p_four):
    if truth_obj is not None and rng.random() < 0.25:
        return dict(json.loads(json.dumps(truth_obj)), image_id=image_id)
    if rng.random() < p_four:
        codes = rng.sample(ALL, 4)
    else:
        pool = list(ALL)
        if truth_obj is not None and truth_obj["hazards"] and rng.random() < 0.6:
            pool = list(truth_obj["hazards"]) + rng.sample(ALL, 2)
        codes = list(dict.fromkeys(rng.sample(pool, min(rng.choice([0, 0, 1, 1, 1, 2, 3]), len(pool)))))[:3]
    if not codes:
        return {"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {},
                "scene_evidence": "위험이 보이지 않는다."}
    hazards = {}
    for c in codes:
        h = {"evidence": "바닥에 자재가 있다.", "prevention": "자재를 치운다.",
             "references": [{"kind": "law", "id": "OSH-3"}], "risk_level": _risk(rng, rng.random() < p_bad)}
        if truth_obj is not None and c in truth_obj["hazards"] and rng.random() < 0.5:
            h["risk_level"] = json.loads(json.dumps(truth_obj["hazards"][c]["risk_level"]))
        hazards[c] = h
    return {"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": hazards}


def random_case(rng, rows):
    """Lines for a random subset with dropped / duplicated / invalid lines, extra ids and garbage, split into
    1-3 files with LF or CRLF, optional final newline, optional BOM, and sometimes a whole broken file."""
    by_id = {r["image_id"]: r for r in rows}
    ids = list(by_id)
    subset = ids if rng.random() < 0.3 else rng.sample(ids, rng.randint(1, len(ids)))
    manifest = sorted(rng.sample(ids, rng.randint(1, len(ids)))) if rng.random() < 0.3 else None
    p_drop, p_dup, p_bad, p_four = (rng.choice(v) for v in ([0, .02, .2], [0, .01, .1], [0, .02, .2], [0, .01, .1]))
    lines = []
    for i in subset:
        if rng.random() < p_drop:
            continue
        lines.append(json.dumps(_line(rng, i, by_id[i], p_bad, p_four), ensure_ascii=rng.random() < 0.3))
        if rng.random() < p_dup:
            lines.append(json.dumps(_line(rng, i, by_id[i], p_bad, p_four), ensure_ascii=False))
    for _ in range(rng.choice([0, 0, 1, 3])):
        lines.append(json.dumps(_line(rng, "%032x" % rng.getrandbits(128), None, 0, 0), ensure_ascii=False))
    for _ in range(rng.choice([0, 0, 1])):
        lines.append(rng.choice(["{not json", "[1,2]", "null", "", "   ", '"x"', "{}", '{"a":1,"a":2}']))
    rng.shuffle(lines)
    chunks = [[] for _ in range(rng.choice([1, 1, 1, 2, 3]))]
    for ln in lines:
        chunks[rng.randrange(len(chunks))].append(ln)
    files = []
    for chunk in chunks:
        eol = rng.choice(["\n", "\n", "\r\n"])
        raw = (eol.join(chunk) + (eol if rng.random() < 0.7 else "")).encode("utf-8")
        r = rng.random()
        if r < 0.1:
            raw = BOM + raw
        elif r < 0.14:
            raw = BOM + BOM + raw
        elif r < 0.18:
            raw += b"\xff\n"                      # not UTF-8: that run is E06
        elif r < 0.22:
            raw += b'{"image_id": ["x"]}\n'      # stops the organiser script
        elif r < 0.25:
            raw = b""
        files.append(raw)
    if rng.random() < 0.05:
        files.append(files[0])                   # the same run passed twice
    return files, manifest


def compare(ns, tmp, tag, files, truth_path, manifest):
    paths = []
    for k, raw in enumerate(files):
        p = tmp / f"{tag}_{k}.jsonl"
        p.write_bytes(raw)
        paths.append(p)
    got = scoring.score(paths, truth_path, manifest_ids=manifest)
    ref = ref_score(ns, files, truth_path, manifest)
    diffs = []
    for key in ("rule_score", "major8_score"):
        if not math.isclose(got[key], ref[key], rel_tol=0, abs_tol=1e-9):
            diffs.append((key, got[key], ref[key]))
    for key in ("rule_codes", "major8_codes", "n_valid", "n_images"):
        if list(got[key]) != list(ref[key]) if isinstance(ref[key], list) else got[key] != ref[key]:
            diffs.append((key, got[key], ref[key]))
    for code, counts in ref["per_code"].items():
        row = got["per_code"][code]
        if (row["tp"], row["fp"], row["fn"]) != counts:
            diffs.append((code, (row["tp"], row["fp"], row["fn"]), counts))
    for key, value in ref["risk"].items():
        other = got["risk_agreement"][key]
        same = other == value if value is None or key == "n" else other is not None and math.isclose(other, value, abs_tol=1e-12)
        if not same:
            diffs.append(("risk." + key, other, value))
    if got["n_valid"] + got["n_invalid"] + got["n_missing"] != got["n_images"]:
        diffs.append(("partition", got["n_valid"], got["n_invalid"], got["n_missing"], got["n_images"]))
    return diffs


def _rows():
    return [json.loads(line) for line in TRUTH.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run_random(ns, tmp, seed, n, small_max, big_share):
    rows_all = _rows()
    rng = random.Random(seed)
    failures = []
    for t in range(n):
        if rng.random() < big_share:
            rows = rows_all if rng.random() < 0.2 else rng.sample(rows_all, rng.randint(20, 300))
        else:
            rows = rng.sample(rows_all, rng.randint(1, small_max))
        truth_path = tmp / f"truth_{t}.jsonl"
        truth_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        files, manifest = random_case(rng, rows)
        diffs = compare(ns, tmp, f"c{t}", files, truth_path, manifest)
        if diffs:
            failures.append((t, diffs[:4]))
    return failures


@pytest.mark.parametrize("seed", [301, 302])
def test_random_submissions_match_reference(kit_ns, tmp_path, seed):
    failures = _run_random(kit_ns, tmp_path, seed, n=150, small_max=12, big_share=0.1)
    assert not failures, failures[:3]


@pytest.mark.slow
def test_random_submissions_match_reference_1000(kit_ns, tmp_path):
    failures = _run_random(kit_ns, tmp_path, 303, n=1000, small_max=12, big_share=0.4)
    assert not failures, failures[:3]


# --------------------------------------------------------------------------- perturbations of the real truth

def _body(rows, eol="\n", final=True):
    text = eol.join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows)
    return (text + eol if final else text).encode("utf-8")


def closed_form(support, fn=None, fp=None, drop_rare=False):
    fn, fp, f1s = fn or {}, fp or {}, []
    for c in ALL:
        if drop_rare and c in RARE:
            continue
        tp = support.get(c, 0) - fn.get(c, 0)
        denominator = 2 * tp + fp.get(c, 0) + fn.get(c, 0)
        if denominator:
            f1s.append(2 * tp / denominator)
    return 70 * sum(f1s) / len(f1s)


def _codes(rows):
    return Counter(c for r in rows for c in r["hazards"])


def test_perturbations_of_real_truth(tmp_path):
    rows = _rows()
    support = _codes(rows)

    def run(name, *bodies, **kw):
        paths = []
        for k, raw in enumerate(bodies):
            p = tmp_path / f"{name}_{k}.jsonl"
            p.write_bytes(raw)
            paths.append(p)
        return scoring.score(paths, TRUTH, **kw)

    # five fold files, alternating CRLF, a BOM on two of them, one without a final newline
    fold_of = {line.split(",")[0]: int(line.split(",")[2]) for line in IDMAP.read_text(encoding="utf-8").splitlines()[1:]}
    folds = [[r for r in rows if fold_of[r["image_id"]] == k] for k in range(5)]
    parts = [(BOM if k in (1, 3) else b"") + _body(folds[k], "\r\n" if k % 2 else "\n", final=k != 2) for k in range(5)]
    r = run("folds", *parts)
    assert (r["rule_score"], r["major8_score"], r["n_valid"]) == (70.0, 70.0, 1045)

    dropped = [rows[0], rows[1], rows[5]]
    r = run("drop", _body([x for x in rows if x not in dropped]))
    assert r["rule_score"] == pytest.approx(closed_form(support, fn=_codes(dropped)), abs=1e-12)
    assert r["major8_score"] == pytest.approx(closed_form(support, fn=_codes(dropped), drop_rare=True), abs=1e-12)
    assert (r["n_missing"], r["n_invalid"]) == (3, 0)

    r = run("dup", _body(rows + [rows[0]]))
    assert r["rule_score"] == pytest.approx(closed_form(support, fn=_codes(rows[:1])), abs=1e-12)

    bad = json.loads(json.dumps(rows[0]))
    first = next(iter(bad["hazards"]))
    bad["hazards"][first]["risk_level"]["risk"]["score"] += 1
    r = run("band", _body([bad] + rows[1:]))
    assert r["rule_score"] == pytest.approx(closed_form(support, fn=_codes(rows[:1])), abs=1e-12)
    assert r["n_invalid"] == 1

    # the only confined_space TP lost, a thermal_weather FP on a clear photo
    cs = next(x for x in rows if "confined_space" in x["hazards"])
    clear = next(x for x in rows if x["status"] == "no_visible_hazard")
    changed = []
    for x in rows:
        if x is cs:
            y = json.loads(json.dumps(x))
            del y["hazards"]["confined_space"]
            if not y["hazards"]:
                y = {"schema_version": "1.0", "image_id": x["image_id"], "status": "no_visible_hazard",
                     "hazards": {}, "scene_evidence": "없다."}
            changed.append(y)
        elif x is clear:
            changed.append({"schema_version": "1.0", "image_id": x["image_id"], "status": "hazard",
                            "hazards": {"thermal_weather": next(iter(rows[0]["hazards"].values()))}})
        else:
            changed.append(x)
    r = run("rare", _body(changed))
    assert r["rule_score"] == pytest.approx(closed_form(support, fn={"confined_space": 1}, fp={"thermal_weather": 1}), abs=1e-12)
    assert r["major8_score"] == 70.0

    extra = dict(json.loads(json.dumps(rows[0])), image_id="f" * 32)
    r = run("extra", _body(rows + [extra]) + b"garbage\n[1]\n")
    assert (r["rule_score"], r["n_stray"]) == (70.0, 3)

    r = run("xdup", _body(rows[:600]), _body(rows[599:]))
    assert r["rule_score"] == pytest.approx(closed_form(support, fn=_codes(rows[599:600])), abs=1e-12)

    for name, tail in (("utf8", b"\xff\n"), ("unhashable", b'{"image_id":[1]}\n')):
        r = run(name, _body(rows[:1000]), _body(rows[1000:]) + tail)
        assert r["rule_score"] == pytest.approx(closed_form(support, fn=_codes(rows[1000:])), abs=1e-12), name
        assert list(r["file_errors"]) == [str(tmp_path / f"{name}_1.jsonl")], name

    r = run("bom2", _body(rows[:1000]), BOM + BOM + _body(rows[1000:]))
    assert r["rule_score"] == pytest.approx(closed_form(support, fn=_codes(rows[1000:1001])), abs=1e-12)


def test_code_absent_from_truth_adds_a_zero_term(tmp_path):
    fold0 = ROOT / "data/val/fold0/truth.jsonl"
    rows = [json.loads(line) for line in fold0.read_text(encoding="utf-8").splitlines() if line.strip()]
    support = _codes(rows)
    absent = [c for c in ALL if c not in support]
    assert absent, "fold0 holds every code; pick another fold"
    target = next(x for x in rows if len(x["hazards"]) == 1)
    changed = json.loads(json.dumps(target))
    changed["hazards"][absent[0]] = next(iter(changed["hazards"].values()))
    pred = tmp_path / "pred.jsonl"
    pred.write_bytes(_body([changed if x is target else x for x in rows]))
    r = scoring.score([pred], fold0)
    assert r["rule_score"] == pytest.approx(closed_form(support, fp={absent[0]: 1}), abs=1e-12)
    assert absent[0] in r["rule_codes"] and r["per_code"][absent[0]]["f1"] == 0.0


# --------------------------------------------------------------------------- hand-made risk agreement

def _hz(ls, ss):
    p = ls * ss
    return {"evidence": "e", "prevention": "p", "references": [],
            "risk_level": {"likelihood": {"grade": dict((s, g) for g, s in L)[ls], "score": ls},
                           "severity": {"grade": dict((s, g) for g, s in S)[ss], "score": ss},
                           "risk": {"grade": next(g for top, g in BANDS if p <= top), "score": p}}}


def _ln(image_id, hazards):
    if not hazards:
        return {"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {}, "scene_evidence": "s"}
    return {"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": hazards}


def test_risk_agreement_hand_made(tmp_path):
    ids = ["%032x" % k for k in range(1, 5)]
    truth = [_ln(ids[0], {"slip_trip": _hz(2, 3), "fall_height": _hz(4, 4)}), _ln(ids[1], {"other": _hz(5, 2)}),
             _ln(ids[2], {}), _ln(ids[3], {"fire_explosion": _hz(1, 1)})]
    wrong_band = _ln(ids[1], {"other": _hz(5, 2)})
    wrong_band["hazards"]["other"]["risk_level"]["risk"]["grade"] = "낮음"     # invalid: not a TP
    pred = [_ln(ids[0], {"slip_trip": _hz(3, 3), "fall_height": _hz(1, 1), "other": _hz(2, 2)}), wrong_band,
            _ln(ids[2], {"slip_trip": _hz(5, 4)}),                             # FP on a clear photo: not counted
            json.loads(json.dumps(_ln(ids[3], {"fire_explosion": _hz(2, 3)})).replace('"score": 2', '"score": 2.0'))]
    truth_path, pred_path = tmp_path / "t.jsonl", tmp_path / "p.jsonl"
    truth_path.write_bytes(_body(truth))
    pred_path.write_bytes(_body(pred))
    r = scoring.score([pred_path], truth_path)
    # TP hazards: slip (L 2->3, S 3->3), fall (L 4->1, S 4->1), fire (L 1->2.0, S 1->3)
    assert r["risk_agreement"] == pytest.approx({"likelihood_exact": 0.0, "likelihood_within1": 2 / 3,
                                                 "severity_exact": 1 / 3, "severity_within1": 1 / 3, "n": 3})
    # slip 2/3, fall 1, other 0 (TP 0, FP 1, FN 1), fire 1
    assert r["rule_score"] == pytest.approx(70 * (2 / 3 + 1 + 0 + 1) / 4)
    assert (r["n_valid"], r["n_invalid"]) == (3, 1)


# --------------------------------------------------------------------------- organiser script vs kw.kitcheck

KIDS = ["%032x" % (k * 7919 + 1) for k in range(4)]


def _good(image_id):
    return json.dumps({"schema_version": "1.0", "image_id": image_id, "status": "hazard",
                       "hazards": {"slip_trip": _hz(2, 3)}}, ensure_ascii=False)


def _pad(text, total):
    raw = text.encode("utf-8")
    return raw[:-1] + b" " * (total - len(raw)) + b"}"


def _deep(n):
    return "[" * n + "]" * n


G0, G1, G2 = (_good(i) for i in KIDS[:3])
ODD = {
    "non_object_lines": "\n".join([G0, "[]", "null", "1", '"x"', "true", "{}", G1]).encode(),
    "unhashable_list_id": "\n".join([G0, '{"image_id": [1]}', G1]).encode(),
    "unhashable_dict_id": "\n".join([G0, '{"image_id": {"a": 1}}', G1]).encode(),
    "unhashable_in_dup_key_line": "\n".join([G0, '{"image_id": [1], "image_id": [2]}', G1]).encode(),
    "mib_exact": _pad(G0, MIB) + b"\n" + G1.encode(),
    "mib_plus_1": _pad(G0, MIB + 1) + b"\n" + G1.encode(),
    "mib_exact_crlf": _pad(G0, MIB) + b"\r\n" + G1.encode() + b"\r\n",
    "mib_exact_many_cr": _pad(G0, MIB) + b"\r\r\r\n" + G1.encode(),
    "mib_plus_1_and_dup": _pad(G0, MIB + 1) + b"\n" + G0.encode() + b"\n" + G1.encode(),
    "mib_multibyte": _pad(G0.replace('"evidence": "e"', '"evidence": "' + "가" * 80 + '"', 1), MIB + 1) + b"\n" + G1.encode(),
    "crlf": (G0 + "\r\n" + G1 + "\r\n" + G2 + "\r\n").encode(),
    "lone_cr_separator": (G0 + "\r" + G1 + "\n" + G2).encode(),
    "bom": BOM + (G0 + "\n" + G1).encode(),
    "double_bom": BOM + BOM + (G0 + "\n" + G1).encode(),
    "bom_second_line": (G0 + "\n").encode() + BOM + G1.encode(),
    "nan_score": (G0.replace('"score": 2', '"score": NaN', 1) + "\n" + G1).encode(),
    "infinity_score": (G0.replace('"score": 2', '"score": Infinity', 1) + "\n" + G1).encode(),
    "nan_extra_key": (G0[:-1] + ', "x": NaN}\n' + G1).encode(),
    "float_scores": (G0.replace('"score": 2', '"score": 2.0').replace('"score": 6', '"score": 6.0') + "\n" + G1).encode(),
    "exponent_scores": (G0.replace('"score": 2', '"score": 2e0').replace('"score": 6', '"score": 0.6e1') + "\n" + G1).encode(),
    "bool_score": (G0.replace('"score": 2', '"score": true', 1) + "\n" + G1).encode(),
    "huge_int_score": (G0.replace('"score": 2', '"score": ' + "9" * 5000, 1) + "\n" + G1).encode(),
    "vt_ff_lines": (G0 + "\n\x0b\n\x0c\n \t \n" + G1).encode(),
    "fs_gs_nbsp_lines": (G0 + "\n\x1c\n\x1d\n \n　\n" + G1).encode(),
    "nul_line": (G0 + "\n\x00\n" + G1).encode(),
    "trailing_garbage": (G0 + " x\n" + G1).encode(),
    "two_objects_one_line": (G0 + G1 + "\n" + G2).encode(),
    "dup_key_nested": (G0.replace('"grade": "하"', '"grade": "하", "grade": "하"', 1) + "\n" + G1).encode(),
    "dup_key_escaped": (G0[:-1] + ', "image\\u005fid": "%s"}\n' % KIDS[0] + G1).encode(),
    "escaped_id": (G0.replace('"%s"' % KIDS[0], '"' + "".join("\\u%04x" % ord(c) for c in KIDS[0]) + '"') + "\n" + G1).encode(),
    "uppercase_id": (_good(KIDS[0].upper()) + "\n" + G1).encode(),
    "empty": b"",
    "only_blank_lines": b"\n\n\r\n",
    "invalid_utf8": (G0 + "\n").encode() + b"\xff\n" + G1.encode(),
    "utf8_encoded_surrogate": (G0 + "\n").encode() + b"\xed\xa0\x80\n" + G1.encode(),
    "overlong_utf8": (G0 + "\n").encode() + b"\xc0\xaf\n" + G1.encode(),
    "surrogate_in_valid_text": (G0.replace('"evidence": "e"', '"evidence": "e\\ud800"') + "\n" + G1).encode(),
}
for _d in (1000, 3000, 20000, 100000):
    ODD[f"deep_{_d}_status"] = (G0.replace('"status": "hazard"', '"status": ' + _deep(_d), 1) + "\n" + G1).encode()
    ODD[f"deep_{_d}_extra_key"] = (G0[:-1] + ', "zz": ' + _deep(_d) + "}\n" + G1).encode()
    ODD[f"deep_{_d}_line"] = (G0 + "\n" + _deep(_d) + "\n" + G1).encode()


def _dirs(tmp, raw, ids=KIDS):
    inp, out = tmp / "in", tmp / "out"
    inp.mkdir()
    out.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    (out / "submission.jsonl").write_bytes(raw)
    return inp, out


@pytest.mark.parametrize("name", sorted(ODD))
def test_kit_and_port_agree_on_odd_inputs(tmp_path, name):
    inp, out = _dirs(tmp_path, ODD[name])
    kit = kitcheck.run_kit_script(inp, out)
    port = kitcheck.validate_output_dir(inp, out)
    if kit.valid == -1:            # E06 before the count, or the script died before it
        assert port.n_valid == 0 and port.file_error, (kit.stdout[-300:], port.file_error)
    else:
        assert port.n_valid == kit.valid, kit.stdout[-300:]


def test_kit_and_port_agree_on_repeated_manifest_id(tmp_path):
    inp, out = _dirs(tmp_path, (G0 + "\n" + G1 + "\n").encode(), [KIDS[0], KIDS[0], KIDS[1]])
    kit = kitcheck.run_kit_script(inp, out)
    assert (kit.valid, kit.total) == (3, 3)
    assert kitcheck.validate_output_dir(inp, out).n_valid == 3


# --------------------------------------------------------------------------- open defects

SURROGATE_STATUS = (G0 + "\n" + G1.replace('"status": "hazard"', '"status": "\\udc80"') + "\n").encode()


# Fixed 2026-11-28 (ADV3-1, scorer fixer): run_kit_script pins -X utf8 and decodes with backslashreplace;
# the xfail marker was removed, the test now guards the fix.
def test_run_kit_script_survives_non_utf8_kit_output(tmp_path, monkeypatch):
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("LANG", "C")
    inp, out = _dirs(tmp_path, SURROGATE_STATUS)
    kit = kitcheck.run_kit_script(inp, out)
    assert (kit.valid, kit.total) == (1, 4)


def test_kit_script_dies_after_count_on_lone_high_surrogate(tmp_path):
    """Precondition of the next test: the organiser script itself exits 1 with a traceback (neither 0 nor 20)."""
    raw = (G0 + "\n" + G1.replace('"status": "hazard"', '"status": "\\ud800"') + "\n").encode()
    inp, out = _dirs(tmp_path, raw)
    kit = kitcheck.run_kit_script(inp, out)
    assert kit.exit_code == 1 and "UnicodeEncodeError" in kit.stdout and kit.valid == 1


# Resolved 2026-11-28 (ADV3-2, scorer fixer) by the docstring route the issue allowed: a death AFTER the count is
# not E06 (kit_local/run_local.sh maps only exit 20 to E06, the count is already printed, and the rules void that
# line alone), so kw.scoring's docstring and assumptions now limit "a line that stops the kit script" to the case
# before the count. The test was turned around to guard that: the file is scored as a normal run.
def test_scoring_scores_a_file_that_stops_the_kit_after_the_count_as_a_normal_run(tmp_path):
    truth = tmp_path / "t.jsonl"
    truth.write_bytes((G0 + "\n" + G1 + "\n").encode())
    pred = tmp_path / "p.jsonl"
    pred.write_bytes((G0 + "\n" + G1.replace('"status": "hazard"', '"status": "\\ud800"') + "\n").encode())
    report = scoring.score([pred], truth)
    assert (report["file_error"], report["file_errors"], report["n_valid"]) == ("", {}, 1)
    assert list(report["invalid"]) == [KIDS[1]]


# Fixed 2026-11-28 (ADV3-3, scorer fixer): --pred uses action="extend"; the xfail marker was removed.
def test_cli_repeated_pred_is_not_silently_dropped(tmp_path):
    rows = _rows()
    first, second, report = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "r.json"
    first.write_bytes(_body(rows[:500]))
    second.write_bytes(_body(rows[500:]))
    proc = subprocess.run([sys.executable, "-m", "kw.scoring", "--pred", str(first), "--pred", str(second),
                           "--truth", str(TRUTH), "--json", str(report)], capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 2 or json.loads(report.read_text(encoding="utf-8"))["rule_score"] == 70.0
