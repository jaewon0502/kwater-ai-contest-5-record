"""Second independent verification of kw.scoring and kw.kitcheck (verifier 2, 2026-11-28).

    .venv/bin/python -m pytest tests/adversarial/test_adv2_scoring_diff.py -q
    .venv/bin/python -m pytest tests/adversarial/test_adv2_scoring_diff.py -q --runxfail   # defects show as failures

The oracle (adv2_scoring_oracle.py) was written from the rule text and the organiser's check_output.py
before kw/scoring.py was read. Part 1 compares the two on seeded random submissions (one or several
files, cross-file duplicates, BOMs, CRLF, missing final newlines), on damaged copies of the real truth
file, and on cases worked out by hand; it also runs the organiser script next to the kw.kitcheck port
on odd inputs. Part 1 passes today and guards against regressions. Part 2 holds the defects this pass
found that tests/adversarial/test_adv_scoring.py does not already cover (xfail, strict).
"""

import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import adv2_scoring_oracle as oracle  # noqa: E402
from kw import kitcheck, scoring  # noqa: E402

REPO = oracle.ROOT
REAL_TRUTH = REPO / "data" / "val" / "all" / "truth.jsonl"
FOLD_TRUTHS = [REPO / "data" / "val" / f"fold{k}" / "truth.jsonl" for k in range(5)]
BOM = b"\xef\xbb\xbf"
MIB = 1024 ** 2
LIK = ["최하", "하", "중", "상", "최상"]
SEV = ["소", "중", "대", "최대"]
BANDS = [(3, "매우낮음"), (6, "낮음"), (8, "보통"), (12, "약간높음"), (15, "높음"), (20, "매우높음")]

needs_data = pytest.mark.skipif(not REAL_TRUTH.exists(), reason="data/val is not built (python -m kw.evalinput build)")


# --------------------------------------------------------------------------- line builders

def risk(l, s, broken=None):
    p = l * s
    r = {"likelihood": {"grade": LIK[l - 1], "score": l}, "severity": {"grade": SEV[s - 1], "score": s},
         "risk": {"grade": next(g for t, g in BANDS if p <= t), "score": p}}
    if broken == "product":
        r["risk"]["score"] = p + 1 if p < 20 else p - 1
    elif broken == "band":
        r["risk"]["grade"] = next(g for _, g in BANDS if g != r["risk"]["grade"])
    elif broken == "pair":
        r["likelihood"]["grade"] = LIK[l % 5]
    return r


def line(image_id, risks, broken=None):
    """risks: {code: (likelihood, severity)}; {} is a no_visible_hazard line. broken spoils the first hazard."""
    if not risks:
        return {"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {},
                "scene_evidence": "위험이 보이지 않는다."}
    hz = {}
    for k, (code, (l, s)) in enumerate(risks.items()):
        hz[code] = {"evidence": "근거 문장.", "risk_level": risk(l, s, broken if k == 0 else None), "prevention": "조치 문장."}
    return {"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": hz}


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def write_lines(path, objs):
    path.write_text("".join(dumps(o) + "\n" for o in objs), encoding="utf-8")
    return path


def random_risks(rng, codes):
    return {c: (rng.randint(1, 5), rng.randint(1, 4)) for c in codes}


def random_lines(rng, truth, ids):
    """Seeded submission lines (str) for `ids`: copies, random codes, broken lines, duplicates, strays."""
    out = []
    p_copy = rng.random()
    for iid in ids:
        if rng.random() < 0.08:
            continue
        if rng.random() < p_copy:
            codes = list(truth[iid])
        else:
            pool = oracle.CODES if rng.random() < 0.3 else oracle.CODES[:7]
            codes = rng.sample(pool, rng.choice([0, 0, 1, 1, 1, 2, 3]))
        kind = rng.random()
        if kind < 0.04:
            out.append(dumps(line(iid, random_risks(rng, codes or ["other"]), rng.choice(["product", "band", "pair"]))))
        elif kind < 0.06:
            out.append(dumps(line(iid, random_risks(rng, rng.sample(oracle.CODES, 4)))))
        elif kind < 0.08:
            out.append(dumps(line(iid, random_risks(rng, codes)))[:-3])
        elif kind < 0.11:
            out.append(dumps(line(iid, random_risks(rng, codes))))
            out.append(dumps(line(iid, random_risks(rng, rng.sample(oracle.CODES, rng.randint(0, 3))))))
        elif kind < 0.12:
            o = line(iid, random_risks(rng, codes))
            o["status"] = "no_visible_hazard" if codes else "hazard"
            out.append(dumps(o))
        else:
            out.append(dumps(line(iid, random_risks(rng, codes))))
    if rng.random() < 0.3:
        out.append(dumps(line("f" * 32, {"slip_trip": (1, 1)})))
    if rng.random() < 0.2:
        out.append("not json")
    rng.shuffle(out)
    return out


def to_files(rng, tmp_path, tag, lines, nfiles):
    """Spread lines over nfiles files with random separators, BOMs and final newlines."""
    raws, paths = [], []
    for j in range(nfiles):
        sep = "\r\n" if rng.random() < 0.2 else "\n"
        body = sep.join(lines[j::nfiles]) + (sep if rng.random() < 0.6 else "")
        raw = body.encode("utf-8")
        if rng.random() < 0.3:
            raw = BOM + raw
        p = tmp_path / f"{tag}_{j}.jsonl"
        p.write_bytes(raw)
        raws.append(raw)
        paths.append(p)
    return raws, paths


def assert_same(exp, got, label):
    e = (exp["rule_score"] or 0.0) if exp["n_valid"] else 0.0       # empty case: kw.scoring documents 0.0
    e8 = (exp["major8_score"] or 0.0) if exp["n_valid"] else 0.0
    assert math.isclose(e, got["rule_score"], abs_tol=1e-9), (label, e, got["rule_score"])
    assert math.isclose(e8, got["major8_score"], abs_tol=1e-9), (label, e8, got["major8_score"])
    assert exp["n_valid"] == got["n_valid"], label
    for code, (tp, fp, fn) in exp["per_code"].items():
        row = got["per_code"][code]
        assert (tp, fp, fn) == (row["tp"], row["fp"], row["fn"]), (label, code)
    r, g = exp["risk"], got["risk_agreement"]
    assert r["n"] == g["n"], label
    if r["n"]:
        for num, key in ((r["lik_ex"], "likelihood_exact"), (r["lik_w1"], "likelihood_within1"),
                         (r["sev_ex"], "severity_exact"), (r["sev_w1"], "severity_within1")):
            assert math.isclose(num / r["n"], g[key]), (label, key)


# =========================================================================== part 1: guards (pass today)

@needs_data
def test_random_submissions_one_or_several_files_match_the_oracle(tmp_path):
    rows = [json.loads(t) for t in REAL_TRUTH.read_text(encoding="utf-8").splitlines() if t.strip()]
    for seed in range(400):
        rng = random.Random(seed)
        sample = rng.sample(rows, rng.choice([3, 10, 30, 80]))
        tpath = write_lines(tmp_path / f"t{seed}.jsonl", sample)
        truth = {r["image_id"]: list(r["hazards"]) for r in sample}
        lines = random_lines(rng, truth, list(truth))
        raws, paths = to_files(rng, tmp_path, f"p{seed}", lines, rng.choice([1, 1, 2, 3, 5]))
        assert_same(oracle.score(raws, tpath), scoring.score(paths, tpath), seed)


@needs_data
def test_damaged_copies_of_the_real_truth_match_the_oracle(tmp_path):
    objs = [json.loads(t) for t in REAL_TRUTH.read_text(encoding="utf-8").splitlines() if t.strip()]
    for seed in range(12):
        rng = random.Random(5000 + seed)
        out = []
        p_drop, p_dup, p_band, p_rare, p_swap = (rng.random() * 0.2 for _ in range(5))
        for o in objs:
            o = json.loads(json.dumps(o))
            if rng.random() < p_drop:
                continue
            if o["hazards"] and rng.random() < p_band:
                rl = o["hazards"][next(iter(o["hazards"]))]["risk_level"]
                rl["risk"]["score"] += 1
            if len(o["hazards"]) < 3 and rng.random() < p_rare:
                o["status"] = "hazard"
                o.pop("scene_evidence", None)
                o["hazards"][rng.choice(["confined_space", "drowning_inundation", "thermal_weather"])] = {
                    "evidence": "근거.", "prevention": "조치.", "risk_level": risk(2, 2)}
            if o["hazards"] and rng.random() < p_swap:
                c = next(iter(o["hazards"]))
                o["hazards"][rng.choice([k for k in oracle.MAJOR8 if k not in o["hazards"]])] = o["hazards"].pop(c)
            if o["hazards"] and rng.random() < 0.15:
                o["hazards"][next(iter(o["hazards"]))]["risk_level"] = risk(rng.randint(1, 5), rng.randint(1, 4))
            out.append(o)
            if rng.random() < p_dup:
                out.append(o)
        for k in range(rng.randint(0, 4)):
            extra = json.loads(json.dumps(objs[0]))
            extra["image_id"] = f"{k:032x}"
            out.append(extra)
        rng.shuffle(out)
        raws, paths = to_files(rng, tmp_path, f"d{seed}", [json.dumps(o, ensure_ascii=False) for o in out],
                               rng.choice([1, 2, 5]))
        manifest = None
        if rng.random() < 0.4:
            manifest = sorted(rng.sample([o["image_id"] for o in objs], rng.randint(50, 600)))
        assert_same(oracle.score(raws, REAL_TRUTH, manifest), scoring.score(paths, REAL_TRUTH, manifest_ids=manifest), seed)


def test_hand_worked_cases(tmp_path):
    A, B, C, D = "a" * 32, "b" * 32, "c" * 32, "d" * 32
    truth = write_lines(tmp_path / "truth.jsonl", [line(A, {"slip_trip": (3, 2)}),
                                                   line(B, {"fall_height": (2, 3), "other": (1, 1)}),
                                                   line(C, {}), line(D, {"thermal_weather": (2, 2)})])
    # slip 1, fall 1, other 0 (FN), electrical 0 (FP), thermal 0 (FN): rule 2/5, major8 2/4
    p1 = write_lines(tmp_path / "p1.jsonl", [line(A, {"slip_trip": (4, 2)}), line(B, {"fall_height": (5, 1)}),
                                             line(C, {"electrical_energy": (1, 1)}), line(D, {})])
    r = scoring.score([p1], truth)
    assert (r["rule_score"], r["major8_score"]) == (pytest.approx(28.0), pytest.approx(35.0))
    assert r["risk_agreement"] == {"likelihood_exact": 0.0, "likelihood_within1": 0.5, "severity_exact": 0.5,
                                   "severity_within1": 0.5, "n": 2}
    # B's line breaks the risk band: B predicts nothing, fall becomes FN, risk agreement over A only
    p2 = write_lines(tmp_path / "p2.jsonl", [line(A, {"slip_trip": (4, 2)}), line(B, {"fall_height": (5, 1)}, "band"),
                                             line(C, {"electrical_energy": (1, 1)}), line(D, {})])
    r = scoring.score([p2], truth)
    assert (r["rule_score"], r["major8_score"], r["n_invalid"]) == (pytest.approx(14.0), pytest.approx(17.5), 1)
    assert r["risk_agreement"]["n"] == 1 and r["risk_agreement"]["likelihood_within1"] == 1.0
    # a rare code nobody has: one F1=0 term in the rule score, nothing in major8
    p4 = write_lines(tmp_path / "p4.jsonl", [line(A, {"slip_trip": (3, 2), "confined_space": (1, 1)}),
                                             line(B, {"fall_height": (2, 3), "other": (1, 1)}), line(C, {}),
                                             line(D, {"thermal_weather": (2, 2)})])
    r = scoring.score([p4], truth)
    assert (r["rule_score"], r["major8_score"]) == (pytest.approx(56.0), pytest.approx(70.0))
    # the same id in two files: both lines void
    p6a = write_lines(tmp_path / "p6a.jsonl", [line(A, {"slip_trip": (3, 2)}), line(B, {"fall_height": (2, 3), "other": (1, 1)})])
    p6b = write_lines(tmp_path / "p6b.jsonl", [line(A, {"slip_trip": (3, 2)}), line(C, {}), line(D, {"thermal_weather": (2, 2)})])
    r = scoring.score([p6a, p6b], truth)
    assert r["rule_score"] == pytest.approx(52.5) and list(r["invalid"]) == [A]
    # first file without final newline, second with BOM and CRLF, stray located in the second file
    p7a, p7b = tmp_path / "p7a.jsonl", tmp_path / "p7b.jsonl"
    p7a.write_bytes((dumps(line(A, {"slip_trip": (3, 2)})) + "\n" + dumps(line(B, {"fall_height": (2, 3), "other": (1, 1)}))).encode())
    p7b.write_bytes(BOM + (dumps(line(C, {})) + "\r\ngarbage\r\n" + dumps(line(D, {"thermal_weather": (2, 2)}))).encode())
    r = scoring.score([p7a, p7b], truth)
    assert r["rule_score"] == 70.0 and r["n_valid"] == 4
    assert r["stray"] == [{"file": str(p7b), "line": 2, "reason": "JSON 으로 읽을 수 없는 줄"}]


@needs_data
def test_fold_truths_pool_to_70_and_reports_are_byte_identical(tmp_path):
    runs = []
    for k in range(2):
        out = tmp_path / f"r{k}"
        cmd = [sys.executable, "-m", "kw.scoring", "--pred", *map(str, FOLD_TRUTHS), "--truth", str(REAL_TRUTH),
               "--idmap", str(REPO / "data" / "val" / "idmap.csv"), "--json", str(out / "a.json"), "--md", str(out / "a.md")]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=REPO)
        assert proc.returncode == 0, proc.stderr[-300:]
        runs.append(((out / "a.json").read_bytes(), (out / "a.md").read_bytes()))
    assert runs[0] == runs[1]
    report = json.loads(runs[0][0])
    assert (report["rule_score"], report["major8_score"], report["n_valid"]) == (70.0, 70.0, 1045)


def _odd_inputs():
    rng = random.Random(7)
    a, b, c = "a" * 32, "b" * 32, "c" * 32
    ok_a, ok_b, ok_c = dumps(line(a, {"slip_trip": (2, 3)})), dumps(line(b, {})), dumps(line(c, {"fall_height": (3, 3), "other": (1, 2)}))
    del rng

    def pad(text, n):
        body = text.encode()
        return b"{" + b" " * (n - len(body)) + body[1:]

    o = json.loads(ok_a)
    o["hazards"]["slip_trip"]["risk_level"]["likelihood"]["score"] = 2.0
    o["hazards"]["slip_trip"]["risk_level"]["risk"]["score"] = 6.0
    floats = dumps(o)
    nan_risk = ok_a.replace('"score":6}', '"score":NaN}')
    return {
        "non_object_lines": ("[1,2]\n\"s\"\n123\nnull\ntrue\n{}\n" + ok_a + "\n").encode(),
        "mib_exact": pad(ok_a, MIB) + b"\n" + ok_b.encode(),
        "mib_plus_one": pad(ok_a, MIB + 1) + b"\n" + ok_b.encode(),
        "mib_plus_cr": pad(ok_a, MIB) + b"\r\n" + ok_b.encode(),
        "mib_plus_space": pad(ok_a, MIB) + b" \n" + ok_b.encode(),
        "mib_over_with_second_line": pad(ok_a, MIB + 1) + b"\n" + ok_a.encode() + b"\n" + ok_b.encode(),
        "mib_bom_first_line": BOM + pad(ok_a, MIB) + b"\n" + ok_b.encode(),
        "crlf": (ok_a + "\r\n" + ok_b + "\r\n").encode(),
        "cr_only": (ok_a + "\r" + ok_b + "\r").encode(),
        "cr_cr_lf": (ok_a + "\r\r\n" + ok_b + "\r\r\n").encode(),
        "bom": BOM + (ok_a + "\n" + ok_b).encode(),
        "bom_twice": BOM + BOM + (ok_a + "\n" + ok_b).encode(),
        "bom_mid": (ok_a + "\n").encode() + BOM + ok_b.encode(),
        "nan_risk_score_plus_good_line": (nan_risk + "\n" + ok_a + "\n" + ok_b).encode(),
        "nan_id": ('{"image_id": NaN}\n' + ok_a).encode(),
        "infinity_id": ('{"image_id": -Infinity}\n' + ok_a).encode(),
        "u2028_between_objects": (ok_a + " " + ok_b + "\n").encode(),
        "nel_between_objects": (ok_a + "\u0085" + ok_b + "\n").encode(),
        "form_feed_and_vt_lines": (ok_a + "\n\x0c\n\x0b\n" + ok_b).encode(),
        "form_feed_prefix": ("\x0c" + ok_a + "\n" + ok_b).encode(),
        "tab_space_padding": ("\t " + ok_a + " \t\n" + ok_b).encode(),
        "dup_key_line_plus_good_line": (ok_a.replace('{"schema_version":"1.0",', '{"schema_version":"1.0","schema_version":"1.0",', 1)
                                        + "\n" + ok_a + "\n").encode(),
        "deep_nesting": b"[" * 200000 + b"]" * 200000 + b"\n" + ok_a.encode(),
        "huge_int": ('{"image_id": ' + "9" * 5000 + "}\n" + ok_a).encode(),
        "float_scores_are_valid": (floats + "\n" + ok_b).encode(),
        "empty": b"",
        "whitespace_only": b" \n\t\n\r\n",
        "surrogate_escape_in_text": (ok_b.replace("위험이", "\\ud800") + "\n" + ok_a).encode(),
        "all_three": (ok_a + "\n" + ok_b + "\n" + ok_c + "\n").encode(),
    }


@pytest.mark.parametrize("name", sorted(_odd_inputs()))
def test_port_and_organiser_script_count_odd_inputs_alike(tmp_path, name):
    raw = _odd_inputs()[name]
    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir(), out.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ("a" * 32, "b" * 32, "c" * 32)))
    (out / "submission.jsonl").write_bytes(raw)
    run = kitcheck.run_kit_script(inp, out)
    port = kitcheck.validate_output_dir(inp, out)
    kit_valid = run.valid if run.valid >= 0 else 0         # -1: E06 before the count line
    assert (kit_valid, run.all_valid) == (port.n_valid, port.ok), (run.stdout[-300:], port.invalid)
    assert port.n_valid == len(oracle.valid_predictions(["a" * 32, "b" * 32, "c" * 32], oracle.lines_of(raw)))


# =========================================================================== part 2: defects (xfail, strict)

@needs_data
# Fixed 2026-11-28 (S2-2): the xfail marker was removed, the test now guards the fix.
def test_defect_one_bad_byte_in_one_fold_file_zeroes_every_fold(tmp_path):
    paths = []
    for k, src in enumerate(FOLD_TRUTHS):
        p = tmp_path / f"f{k}.jsonl"
        p.write_bytes(src.read_bytes() + (b"\xff" if k == 3 else b""))
        paths.append(p)
    report = scoring.score(paths, REAL_TRUTH)
    assert report["n_valid"] == 1045 - 209                  # before the fix: 0 (all photos invalid)
    assert report["rule_score"] > 0                          # before the fix: 0.0
