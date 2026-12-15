"""Adversarial tests for kw.scoring and kw.kitcheck, written by an independent verifier (2026-11-28).

    .venv/bin/python -m pytest tests/adversarial/test_adv_scoring.py -q              # known defects show as xfailed
    .venv/bin/python -m pytest tests/adversarial/test_adv_scoring.py -q --runxfail   # known defects show as failures

Part 1 compares kw.scoring with a scorer written from the rule text alone (adv_scoring_ref.py) on seeded
random submissions, on damaged copies of the real truth file, with scikit-learn as a third opinion and
on two cases worked out by hand. Part 2 compares the port in kw.kitcheck with the organiser's
check_output.py on odd lines. These tests pass today and guard against regressions.

Part 3 reproduces the defects found. Each test states the behaviour that would be right and is marked
xfail(strict=True): the suite stays green while the defect exists, and the test turns red (XPASS) as
soon as it is fixed, which is the signal to delete the marker.
"""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))   # adv_scoring_ref sits next to this file

import adv_scoring_ref as ref  # noqa: E402
from kw import kitcheck, scoring  # noqa: E402

REAL_TRUTH = ref.REPO / "data" / "val" / "all" / "truth.jsonl"
IDS = [f"{i:032x}" for i in range(1, 10)]


def write_truth(path, truth, ids):
    path.write_bytes(ref.dump_lines(truth[i] for i in ids))
    return path


def kit_dirs(tmp_path, manifest_ids, raw):
    inp, out = tmp_path / "input", tmp_path / "output"
    inp.mkdir(exist_ok=True), out.mkdir(exist_ok=True)
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in manifest_ids), encoding="utf-8")
    (out / "submission.jsonl").write_bytes(raw)
    return inp, out


def organiser_process(inp, out):
    """The organiser script in its own process, exactly as kit_local/run_local.sh starts it."""
    return subprocess.run([sys.executable, "-I", str(ref.KIT_SCRIPT), str(inp), str(out)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def hazard_line(image_id, risks):
    """risks: {code: (likelihood, severity)}; an empty dict is a no_visible_hazard line."""
    if not risks:
        return {"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {},
                "scene_evidence": "위험이 보이지 않는다."}
    return {"schema_version": "1.0", "image_id": image_id, "status": "hazard",
            "hazards": {code: {"evidence": "근거 문장이다.", "risk_level": ref.risk_level(*pair), "prevention": "예방 문장이다."}
                        for code, pair in risks.items()}}


# =========================================================================== part 1: the scorer

def test_single_file_random_submissions_match_the_reference(tmp_path):
    """400 seeded submissions: wrong codes, every broken-line kind of the rules, odd separators, BOM, manifest subsets."""
    failures = []
    for seed in range(400):
        rng = random.Random(seed)
        ids, truth, lines = ref.build_case(rng)
        raw = ref.join_lines(rng, lines, odd_separators=rng.random() < 0.3)
        if rng.random() < 0.1:
            raw = ref.BOM + raw
        scored = ids
        if len(ids) > 1 and rng.random() < 0.2:
            scored = rng.sample(ids, rng.randint(1, len(ids) - 1))
        truth_path = write_truth(tmp_path / "truth.jsonl", truth, ids)
        pred = tmp_path / "pred.jsonl"
        pred.write_bytes(raw)
        report = scoring.score([pred], truth_path, manifest_ids=None if scored is ids else scored)
        problems = ref.differences(report, ref.reference_score(truth, ref.kit_valid(scored, raw), scored), len(scored))
        if problems:
            failures.append((seed, problems[:3]))
    assert not failures, failures[:5]


def test_several_files_random_submissions_match_the_reference(tmp_path):
    """300 seeded cases spread over 2-4 files: each file is read on its own (own BOM, own last line), lines pooled."""
    failures = []
    for seed in range(100000, 100300):
        rng = random.Random(seed)
        ids, truth, lines = ref.build_case(rng)
        parts = [[] for _ in range(rng.randint(2, 4))]
        for raw in lines:
            parts[rng.randrange(len(parts))].append(raw)
        paths, blobs = [], []
        for n, part in enumerate(parts):
            blob = ref.join_lines(rng, part, odd_separators=rng.random() < 0.3)
            if rng.random() < 0.15:
                blob = ref.BOM + blob
            path = tmp_path / f"pred{n}.jsonl"
            path.write_bytes(blob)
            paths.append(path)
            blobs.append(blob)
        # One BOM per file is the file's own; the empty first line keeps kit_valid from removing a second one.
        pooled = b"\n" + b"\n".join(b[3:] if b.startswith(ref.BOM) else b for b in blobs)
        truth_path = write_truth(tmp_path / "truth.jsonl", truth, ids)
        report = scoring.score(paths, truth_path)
        problems = ref.differences(report, ref.reference_score(truth, ref.kit_valid(ids, pooled), ids), len(ids))
        if problems:
            failures.append((seed, problems[:3]))
    assert not failures, failures[:5]


@pytest.mark.skipif(not REAL_TRUTH.is_file(), reason="data/val is not built on this machine")
@pytest.mark.parametrize("seed", range(4))
def test_damaged_copies_of_the_real_truth_match_the_reference(tmp_path, seed):
    """The 1,045 gold lines with lines dropped, repeated, given a wrong risk band, a fourth code, a rare code,
    extra ids, spread over several files. Nothing is printed but counts."""
    truth = {}
    for text in REAL_TRUTH.read_text(encoding="utf-8").splitlines():
        if text.strip():
            obj = json.loads(text)
            truth[obj["image_id"]] = obj
    ids = list(truth)
    rng = random.Random(seed)
    lines = []
    for i in ids:
        obj = json.loads(json.dumps(truth[i]))
        r = rng.random()
        if r < 0.03:
            continue
        hazards = obj["hazards"]
        if hazards and r < 0.10:                               # one code swapped for another
            hazards[rng.choice([c for c in ref.MAJOR if c not in hazards])] = hazards.pop(sorted(hazards)[0])
        elif hazards and r < 0.13:                             # wrong band: the photo has no prediction
            risk = hazards[sorted(hazards)[0]]["risk_level"]["risk"]
            risk["grade"] = rng.choice([g for _, g in ref.BANDS if g != risk["grade"]])
        elif hazards and r < 0.15:
            obj = ref.break_object(rng, obj, "four_codes")
        elif r < 0.17:                                         # a rare code that the truth does not have
            rare = rng.choice(sorted(ref.RARE))
            if not hazards:
                obj = ref.make_line(rng, i, [rare])
            elif len(hazards) < 3:
                hazards.setdefault(rare, ref.hazard(rng))
        elif hazards and r < 0.40:                             # other risk scores, still a valid line
            first = sorted(hazards)[0]
            hazards[first]["risk_level"] = ref.risk_level(rng.randint(1, 5), rng.randint(1, 4))
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        lines.append(raw)
        if rng.random() < 0.02:
            lines.append(raw)                                  # the same photo twice: both lines are void
    for _ in range(5):
        lines.append(json.dumps(ref.make_line(rng, ref.random_id(rng), ["other"]), ensure_ascii=False).encode("utf-8"))
    rng.shuffle(lines)
    parts = [[] for _ in range(1 + seed)]
    for raw in lines:
        parts[rng.randrange(len(parts))].append(raw)
    paths, blobs = [], []
    for n, part in enumerate(parts):
        blob = b"\r\n".join(part) if n % 2 else b"\n".join(part) + b"\n"
        path = tmp_path / f"pred{n}.jsonl"
        path.write_bytes(blob)
        paths.append(path)
        blobs.append(blob)
    report = scoring.score(paths, REAL_TRUTH)
    reference = ref.reference_score(truth, ref.kit_valid(ids, b"\n".join(blobs)), ids)
    assert ref.differences(report, reference, len(ids)) == []
    assert 0 < report["rule_score"] < 70 and report["n_invalid"] > 0 and report["n_missing"] > 0 and report["n_stray"] == 5


def test_scikit_learn_gives_the_same_macro_f1():
    """A third opinion on the formula: per-label F1 of scikit-learn, averaged over the labels that occur."""
    np = pytest.importorskip("numpy")
    metrics = pytest.importorskip("sklearn.metrics")
    for seed in range(150):
        rng = random.Random(seed)
        ids = [f"{i:032x}" for i in range(rng.choice([1, 4, 20, 60]))]
        pool = rng.sample(ref.ALL, rng.randint(1, 11))
        truth = {i: ref.draw_codes(rng, pool, 0.3) for i in ids}
        pred = {i: ref.draw_codes(rng, rng.sample(ref.ALL, rng.randint(1, 11)), 0.3) for i in ids}
        y_true = np.array([[code in truth[i] for code in ref.ALL] for i in ids], dtype=int)
        y_pred = np.array([[code in pred[i] for code in ref.ALL] for i in ids], dtype=int)
        f1 = metrics.f1_score(y_true, y_pred, average=None, zero_division=0)
        occurs = (y_true.sum(axis=0) + y_pred.sum(axis=0)) > 0
        expected = float(f1[occurs].mean()) * 70 if occurs.any() else 0.0
        major = np.array([code in ref.MAJOR for code in ref.ALL]) & occurs
        expected_major = float(f1[major].mean()) * 70 if major.any() else 0.0
        report = scoring.score_code_sets(truth, pred)
        assert report["rule_score"] == pytest.approx(expected, abs=1e-9), seed
        assert report["major8_score"] == pytest.approx(expected_major, abs=1e-9), seed


def test_risk_agreement_by_hand(tmp_path):
    truth = [hazard_line(IDS[0], {"fall_height": (3, 2), "other": (1, 1)}), hazard_line(IDS[1], {"slip_trip": (5, 4)}),
             hazard_line(IDS[2], {"other": (2, 2)}), hazard_line(IDS[3], {"fire_explosion": (4, 3)}), hazard_line(IDS[4], {})]
    pred = [hazard_line(IDS[0], {"fall_height": (3, 2), "other": (3, 4)}),   # hits: gaps (0, 0) and (2, 3)
            hazard_line(IDS[1], {"slip_trip": (4, 3), "other": (1, 1)}),     # hit: gaps (1, 1); the false alarm is not counted
            hazard_line(IDS[2], {"fall_height": (2, 2)}),                    # a miss and a false alarm: not counted
            hazard_line(IDS[3], {"fire_explosion": (1, 3)}),                 # hit: gaps (3, 0)
            hazard_line(IDS[4], {"other": (5, 4)})]                          # false alarm on a clear photo
    truth_path = tmp_path / "truth.jsonl"
    truth_path.write_bytes(ref.dump_lines(truth))
    pred_path = tmp_path / "pred.jsonl"
    pred_path.write_bytes(ref.dump_lines(pred))
    report = scoring.score([pred_path], truth_path)
    # likelihood gaps 0, 2, 1, 3 -> exact 1/4, within one 2/4; severity gaps 0, 3, 1, 0 -> exact 2/4, within one 3/4
    assert report["risk_agreement"] == {"likelihood_exact": 0.25, "likelihood_within1": 0.5,
                                        "severity_exact": 0.5, "severity_within1": 0.75, "n": 4}
    # fall_height 1/1/0 -> 2/3, other 1/2/1 -> 2/5, slip_trip and fire_explosion 1
    assert report["rule_score"] == pytest.approx((2 / 3 + 2 / 5 + 1 + 1) / 4 * 70)
    assert report["n_exact_match"] == 2

    # 3 x 4 = 12 is 약간높음: with the wrong grade photo 1 is void and its two hits leave the statistic
    pred[0]["hazards"]["other"]["risk_level"]["risk"]["grade"] = "매우낮음"
    pred_path.write_bytes(ref.dump_lines(pred))
    report = scoring.score([pred_path], truth_path)
    assert report["n_invalid"] == 1
    assert report["risk_agreement"] == {"likelihood_exact": 0.0, "likelihood_within1": 0.5,
                                        "severity_exact": 0.5, "severity_within1": 1.0, "n": 2}


def test_major8_by_hand(tmp_path):
    truth = [hazard_line(IDS[0], {"fall_height": (3, 2), "confined_space": (3, 2)}),
             hazard_line(IDS[1], {"drowning_inundation": (3, 2)}), hazard_line(IDS[2], {"slip_trip": (3, 2)})]
    pred = [hazard_line(IDS[0], {"fall_height": (3, 2)}), hazard_line(IDS[1], {"other": (3, 2)}),
            hazard_line(IDS[2], {"slip_trip": (3, 2), "thermal_weather": (1, 1)})]
    truth_path = tmp_path / "truth.jsonl"
    truth_path.write_bytes(ref.dump_lines(truth))
    pred_path = tmp_path / "pred.jsonl"
    pred_path.write_bytes(ref.dump_lines(pred))
    report = scoring.score([pred_path], truth_path)
    # all 11 eligible: fall 1, slip 1, confined 0, drowning 0, other 0, thermal 0 -> 2/6; the 8 major: fall, slip, other -> 2/3
    assert report["rule_score"] == pytest.approx(2 / 6 * 70)
    assert report["major8_score"] == pytest.approx(2 / 3 * 70)
    assert len(report["rule_codes"]) == 6 and report["major8_codes"] == ["fall_height", "slip_trip", "other"]


# =========================================================================== part 2: the port of the organiser script

def odd_lines():
    """(name, line bytes) for odd single lines; B is the id of the second manifest photo."""
    b = IDS[1]
    good = json.dumps(hazard_line(b, {"fall_height": (1, 2)}), ensure_ascii=False)
    clear = json.dumps(hazard_line(b, {}), ensure_ascii=False)
    raw = good.encode("utf-8")
    yield "valid", raw
    for name, text in [("array", "[]"), ("array_with_id", '["%s"]' % b), ("string_id", '"%s"' % b), ("zero", "0"),
                       ("false", "false"), ("empty_string", '""'), ("null", "null"), ("empty_object", "{}"),
                       ("bare_nan", "NaN"), ("bare_infinity", "-Infinity"),
                       ("id_null", '{"image_id": null}'), ("id_number", '{"image_id": 5}'), ("id_nan", '{"image_id": NaN}'),
                       ("id_true", '{"image_id": true}')]:
        yield name, text.encode("utf-8")
    yield "nan_score", good.replace('"score": 1', '"score": NaN', 1).encode("utf-8")
    yield "nan_extra_field", clear.replace('"hazards": {}', '"hazards": {}, "x": NaN').encode("utf-8")
    yield "float_score_1.0", good.replace('"score": 1', '"score": 1.0').encode("utf-8")       # equals const 1: valid
    yield "exponent_score", good.replace('"score": 2', '"score": 2e0').encode("utf-8")        # valid as well
    yield "overflow_score", good.replace('"score": 1', '"score": 1e400', 1).encode("utf-8")
    yield "bool_score", good.replace('"score": 1', '"score": true', 1).encode("utf-8")
    yield "leading_zero", good.replace('"score": ', '"score": 0', 1).encode("utf-8")
    yield "huge_integer", ('{"image_id":"%s","n":' % b).encode() + b"9" * 5000 + b"}"
    yield "duplicate_key_same_value", good.replace('"1.0"', '"1.0", "image_id": "%s"' % b).encode("utf-8")
    yield "exactly_one_mib", raw + b" " * (ref.MIB - len(raw))
    yield "one_mib_plus_cr", raw + b" " * (ref.MIB - len(raw)) + b"\r"                         # CR is dropped first
    yield "one_byte_over_one_mib", raw + b" " * (ref.MIB - len(raw) + 1)
    yield "over_one_mib_unknown_id", b"{" + b" " * ref.MIB + b"}"
    yield "over_one_mib_not_json", b"x" * (ref.MIB + 5)
    yield "cr_before", b"\r" + raw
    yield "two_cr_after", raw + b"\r\r"
    yield "bom_in_the_middle", ref.BOM + raw
    yield "form_feed_joined", raw + b"\x0c" + clear.encode("utf-8")
    yield "nel_joined", raw + b"\xc2\x85" + clear.encode("utf-8")
    yield "nesting_600", b"[" * 600 + b"]" * 600
    yield "nesting_100000", b"[" * 100000 + b"]" * 100000
    yield "nested_status", ('{"image_id":"%s","status":' % b).encode() + b"[" * 900 + b"]" * 900 + b"}"
    yield "lone_surrogate_in_valid_text", clear.replace("위험이", "\\ud83d").encode("utf-8")   # the kit calls it valid
    yield "nul_escape_in_text", clear.replace("위험이", "\\u0000").encode("utf-8")
    yield "raw_nul_byte", raw[:-1] + b"\x00}"
    yield "id_with_space", good.replace(b, b + " ").encode("utf-8")
    yield "id_31_characters", good.replace(b, b[:31]).encode("utf-8")
    yield "status_capitalised", clear.replace("no_visible_hazard", "No_visible_hazard").encode("utf-8")


@pytest.mark.parametrize("name,line", list(odd_lines()), ids=[name for name, _ in odd_lines()])
def test_port_counts_odd_lines_like_the_organiser_process(tmp_path, name, line):
    ids = IDS[:3]
    around = [hazard_line(IDS[0], {"slip_trip": (2, 1)}), hazard_line(IDS[2], {})]
    raw = ref.dump_lines(around[:1]) + line + b"\n" + ref.dump_lines(around[1:])
    inp, out = kit_dirs(tmp_path, ids, raw)
    proc = organiser_process(inp, out)
    first = proc.stdout.splitlines()[0] if proc.stdout else proc.stderr[-200:]
    port = kitcheck.validate_output_dir(inp, out)
    assert first == f"유효 결과 {port.n_valid}/{port.total}", (name, first, port.invalid, port.stray)
    assert port.n_valid == len(ref.kit_valid(ids, raw))
    run = kitcheck.run_kit_script(inp, out)
    assert (run.valid, run.total, run.exit_code) == (port.n_valid, 3, proc.returncode)


def test_port_counts_random_files_like_the_organiser_script(tmp_path):
    """300 seeded files (broken lines, odd separators, one or two BOMs, a file that is not UTF-8, an empty file)."""
    failures = []
    for seed in range(300):
        rng = random.Random(seed)
        ids, _, lines = ref.build_case(rng)
        raw = ref.join_lines(rng, lines, odd_separators=rng.random() < 0.3)
        r = rng.random()
        raw = ref.BOM + raw if r < 0.08 else ref.BOM * 2 + raw if r < 0.11 else raw + b"\xff" if r < 0.13 else b"" if r < 0.15 else raw
        inp, out = kit_dirs(tmp_path, ids, raw)
        script = ref.run_organiser_script(inp, out)
        port = kitcheck.validate_output_dir(inp, out)
        if script[0] == "count":
            same = (port.n_valid, port.total) == script[1:] and bool(port.file_error) == (script[1] == 0)
        else:
            same = script[0] == "e06" and bool(port.file_error) and port.n_valid == 0
        if not same:
            failures.append((seed, script, port.n_valid, port.total, port.file_error))
    assert not failures, failures[:5]


def test_organiser_process_crash_after_the_count_keeps_the_count(tmp_path):
    """A lone surrogate in a reported value kills the organiser script while it prints the reasons (exit 1).
    The count line is already out by then; kw.kitcheck must still read it and must not call the file clean."""
    line = ('{"image_id":"%s","status":"\\ud800"}' % IDS[1]).encode("utf-8")
    raw = ref.dump_lines([hazard_line(IDS[0], {})]) + line + b"\n"
    inp, out = kit_dirs(tmp_path, IDS[:2], raw)
    proc = organiser_process(inp, out)
    assert proc.returncode == 1 and "UnicodeEncodeError" in proc.stderr and proc.stdout.startswith("유효 결과 1/2")
    run = kitcheck.run_kit_script(inp, out)
    assert (run.valid, run.total, run.all_valid) == (1, 2, False)
    assert kitcheck.validate_output_dir(inp, out).n_valid == 1


# =========================================================================== part 3: defects (fixed 2026-11-28, now guards)

# Fixed 2026-11-28 (S2-1): the xfail marker was removed, the test now guards the fix.
def test_defect_two_boms_are_not_both_removed(tmp_path):
    truth = [hazard_line(IDS[0], {"fall_height": (3, 2)}), hazard_line(IDS[1], {"slip_trip": (3, 2)}),
             hazard_line(IDS[2], {"other": (3, 2)}), hazard_line(IDS[3], {})]
    truth_path = tmp_path / "truth.jsonl"
    truth_path.write_bytes(ref.dump_lines(truth))
    raw = ref.BOM + ref.BOM + ref.dump_lines(truth)
    inp, out = kit_dirs(tmp_path, IDS[:4], raw)
    proc = organiser_process(inp, out)
    assert proc.stdout.startswith("유효 결과 3/4")           # the organiser script: line 1 cannot be read
    assert kitcheck.validate_output_dir(inp, out).n_valid == 3
    report = scoring.score([out / "submission.jsonl"], truth_path)
    assert report["n_valid"] == 3                             # before the fix: 4
    assert report["rule_score"] == pytest.approx(2 / 3 * 70)  # before the fix: 70.0 (fall_height is a miss for the kit)


# Fixed 2026-11-28 (S2-4): the xfail marker was removed, the test now guards the fix.
def test_defect_unhashable_image_id_is_a_clean_file_for_the_port(tmp_path):
    raw = ref.dump_lines([hazard_line(IDS[0], {"fall_height": (3, 2)}), hazard_line(IDS[1], {})]) + b'{"image_id": []}\n'
    inp, out = kit_dirs(tmp_path, IDS[:2], raw)
    proc = organiser_process(inp, out)
    assert proc.returncode == 1 and "유효 결과" not in proc.stdout and "TypeError" in proc.stderr
    assert kitcheck.run_kit_script(inp, out).all_valid is False
    port = kitcheck.validate_output_dir(inp, out)
    assert not port.ok                                        # before the fix: ok was True with 2/2 valid


# Fixed 2026-11-28 (S2-5): the xfail marker was removed, the test now guards the fix.
def test_defect_repeated_manifest_id_is_counted_once_by_the_port(tmp_path):
    raw = ref.dump_lines([hazard_line(IDS[0], {})])
    inp, out = kit_dirs(tmp_path, [IDS[0], IDS[0]], raw)
    assert organiser_process(inp, out).stdout.startswith("유효 결과 2/2")
    port = kitcheck.validate_output_dir(inp, out)
    assert (port.n_valid, port.total) == (2, 2)               # before the fix: (1, 2), so port.ok was False


def cli_input_errors(tmp_path):
    truth = tmp_path / "truth.jsonl"
    truth.write_bytes(ref.dump_lines([hazard_line(IDS[0], {"other": (1, 1)}), hazard_line(IDS[1], {})]))
    base = ["--pred", str(truth), "--truth", str(truth)]
    manifest = tmp_path / "manifest.jsonl"
    idmap = tmp_path / "idmap.csv"
    deep = tmp_path / "deep.jsonl"
    return {
        "manifest_id_is_a_list": (lambda: manifest.write_text('{"image_id": ["a"]}\n', encoding="utf-8"),
                                  base + ["--manifest", str(manifest)]),
        "manifest_ids_of_two_types": (lambda: manifest.write_text('{"image_id": 5}\n{"image_id": "zz"}\n', encoding="utf-8"),
                                      base + ["--manifest", str(manifest)]),
        "truth_line_nested_too_deep": (lambda: deep.write_bytes(truth.read_bytes() + b"[" * 100000 + b"]" * 100000 + b"\n"),
                                       ["--pred", str(truth), "--truth", str(deep)]),
        "idmap_not_utf8": (lambda: idmap.write_bytes(b"image_id,sample_id\n" + IDS[0].encode() + b",\xff\xfe\n"),
                           base + ["--idmap", str(idmap)]),
        "json_path_below_a_file": (lambda: None, base + ["--json", str(truth / "sub" / "out.json")]),
    }


# Fixed 2026-11-28 (S2-6): the xfail marker was removed, the test now guards the fix.
@pytest.mark.parametrize("case",["manifest_id_is_a_list", "manifest_ids_of_two_types", "truth_line_nested_too_deep",
                                  "idmap_not_utf8", "json_path_below_a_file"])
def test_defect_cli_input_error_ends_in_a_traceback(tmp_path, case):
    prepare, args = cli_input_errors(tmp_path)[case]
    prepare()
    proc = subprocess.run([sys.executable, "-m", "kw.scoring", *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", cwd=ref.REPO)
    assert "Traceback" not in proc.stderr and proc.returncode == 2, (proc.returncode, proc.stderr[-300:])
