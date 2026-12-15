"""Hand-made scorer cases (numbers worked out by hand from the rule text) and kit-vs-port probes.

    .venv/bin/python -m pytest tests/adversarial/test_adv5_opus_scoring_cases.py -q
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO))

import adv5_opus_scoring_oracle as ref  # noqa: E402
from kw import kitcheck, scoring  # noqa: E402

LIK = {1: "최하", 2: "하", 3: "중", 4: "상", 5: "최상"}
SEV = {1: "소", 2: "중", 3: "대", 4: "최대"}
BANDS = ((3, "매우낮음"), (6, "낮음"), (8, "보통"), (12, "약간높음"), (15, "높음"), (20, "매우높음"))


def iid(n):
    return f"{n:032x}"


def rl(l, s):
    p = l * s
    return {"likelihood": {"grade": LIK[l], "score": l}, "severity": {"grade": SEV[s], "score": s},
            "risk": {"grade": next(g for top, g in BANDS if p <= top), "score": p}}


def line(n, hazards):
    """hazards: {code: (likelihood, severity)}; empty -> no_visible_hazard."""
    if not hazards:
        return json.dumps({"schema_version": "1.0", "image_id": iid(n), "status": "no_visible_hazard",
                           "hazards": {}, "scene_evidence": "위험 없음"}, ensure_ascii=False)
    return json.dumps({"schema_version": "1.0", "image_id": iid(n), "status": "hazard",
                       "hazards": {c: {"evidence": "근거", "prevention": "조치", "references": [],
                                       "risk_level": rl(*ls)} for c, ls in hazards.items()}},
                      ensure_ascii=False)


def write(path, lines, end="\n"):
    path.write_text(end.join(lines) + end, encoding="utf-8")
    return path


def test_formula_and_major8_by_hand(tmp_path):
    truth = write(tmp_path / "t.jsonl", [
        line(1, {"fall_height": (3, 2)}),
        line(2, {"confined_space": (2, 2)}),
        line(3, {}),
        line(4, {"slip_trip": (2, 1), "other": (4, 4)}),
    ])
    pred = write(tmp_path / "p.jsonl", [
        line(1, {"fall_height": (3, 2)}),
        line(2, {"fall_height": (1, 1)}),
        line(3, {"thermal_weather": (1, 1)}),
        line(4, {"slip_trip": (4, 2)}),
    ])
    r = scoring.score([pred], truth)
    # fall_height 2/3, slip_trip 1, confined_space 0, thermal_weather 0, other 0
    assert r["rule_codes"] == ["fall_height", "slip_trip", "confined_space", "thermal_weather", "other"]
    assert math.isclose(r["rule_score"], 70 * (2 / 3 + 1) / 5)
    assert r["major8_codes"] == ["fall_height", "slip_trip", "other"]
    assert math.isclose(r["major8_score"], 70 * (2 / 3 + 1) / 3)
    assert r["per_code"]["caught_in_machine"]["f1"] is None
    assert r["n_exact_match"] == 1


def test_risk_agreement_by_hand(tmp_path):
    truth = write(tmp_path / "t.jsonl", [
        line(1, {"fall_height": (3, 2)}),
        line(2, {"slip_trip": (2, 1), "other": (4, 4)}),
        line(3, {}),
        line(4, {"electrical_energy": (1, 1)}),
        line(5, {"fire_explosion": (5, 4)}),
    ])
    p5 = line(5, {"fire_explosion": (5, 4)})
    pred = write(tmp_path / "p.jsonl", [
        line(1, {"fall_height": (3, 2)}),                       # gaps (0, 0)
        line(2, {"slip_trip": (4, 2), "other": (5, 3)}),        # gaps (2, 1) and (1, 1)
        line(3, {"fall_height": (2, 2)}),                       # FP, no truth risk
        line(4, {"electrical_energy": (1, 1)}).replace('"score": 1}}', '"score": 2}}', 1),  # bad product
        p5, p5,                                                  # duplicate: both invalid
    ])
    r = scoring.score([pred], truth)
    ra = r["risk_agreement"]
    assert ra["n"] == 3
    assert math.isclose(ra["likelihood_exact"], 1 / 3) and math.isclose(ra["likelihood_within1"], 2 / 3)
    assert math.isclose(ra["severity_exact"], 1 / 3) and math.isclose(ra["severity_within1"], 1.0)
    assert r["n_valid"] == 3 and r["n_invalid"] == 2 and r["n_missing"] == 0


def test_float_scores_are_valid_and_agree(tmp_path):
    truth = write(tmp_path / "t.jsonl", [line(1, {"fall_height": (3, 2)})])
    obj = json.loads(line(1, {"fall_height": (3, 2)}))
    obj["hazards"]["fall_height"]["risk_level"]["likelihood"]["score"] = 3.0
    obj["hazards"]["fall_height"]["risk_level"]["risk"]["score"] = 6.0
    pred = write(tmp_path / "p.jsonl", [json.dumps(obj, ensure_ascii=False)])
    kit = ref.organiser_check([iid(1)], pred.read_bytes())
    assert kit["count"] == 1
    r = scoring.score([pred], truth)
    assert r["n_valid"] == 1 and r["risk_agreement"]["likelihood_exact"] == 1.0


def test_fold_files_pool_like_one_file(tmp_path):
    lines_t = [line(n, {"fall_height": (3, 2)} if n % 3 else {}) for n in range(1, 31)]
    truth = write(tmp_path / "t.jsonl", lines_t)
    lines_p = [line(n, {"fall_height": (2, 2)} if n % 2 else {}) for n in range(1, 31)]
    one = scoring.score([write(tmp_path / "one.jsonl", lines_p)], truth)
    parts = [lines_p[k::3] for k in range(3)]
    p0 = tmp_path / "a.jsonl"
    p0.write_bytes("\n".join(parts[0]).encode())                          # no trailing newline
    p1 = tmp_path / "b.jsonl"
    p1.write_bytes(b"\xef\xbb\xbf" + "\r\n".join(parts[1]).encode() + b"\r\n")   # BOM + CRLF
    p2 = write(tmp_path / "c.jsonl", parts[2])
    many = scoring.score([p0, p1, p2], truth)
    assert math.isclose(one["rule_score"], many["rule_score"]) and many["n_valid"] == 30
    assert many["file_errors"] == {}
    # The same id in two files: both lines invalid (documented pooling rule).
    dup = scoring.score([p0, p1, p2, write(tmp_path / "d.jsonl", [lines_p[0]])], truth)
    assert dup["n_valid"] == 29


def test_cli_exit_codes(tmp_path):
    truth = write(tmp_path / "t.jsonl", [line(1, {"fall_height": (3, 2)})])
    pred = write(tmp_path / "p.jsonl", [line(1, {"fall_height": (3, 2)})])
    py = str(REPO / ".venv" / "bin" / "python")
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"}
    ok = subprocess.run([py, "-m", "kw.scoring", "--pred", str(pred), "--truth", str(truth),
                         "--json", str(tmp_path / "o.json")], cwd=REPO, capture_output=True, text=True, env=env)
    assert ok.returncode == 0 and json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))["rule_score"] == 70
    bad = subprocess.run([py, "-m", "kw.scoring", "--pred", str(pred), "--truth", str(tmp_path / "none.jsonl")],
                         cwd=REPO, capture_output=True, text=True, env=env)
    assert bad.returncode == 2


# --------------------------------------------------------------------------- kit vs port

def _kit_vs_port(tmp_path, ids, raw):
    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids))
    (out / "submission.jsonl").write_bytes(raw)
    return kitcheck.run_kit_script(inp, out), kitcheck.validate_bytes(ids, raw)


ODD = {
    "non_object_lines": b'[]\n[1]\n"s"\n1\nnull\ntrue\n{}\n' + line(1, {}).encode() + b"\n",
    "crlf_and_lone_cr": (line(1, {}) + "\r\n" + line(2, {}) + "\r\r\n").encode(),
    "lone_cr_only": (line(1, {}) + "\r" + line(2, {})).encode(),
    "bom_start": b"\xef\xbb\xbf" + line(1, {}).encode(),
    "double_bom": b"\xef\xbb\xbf\xef\xbb\xbf" + line(1, {}).encode() + b"\n" + line(2, {}).encode(),
    "bom_mid": line(1, {}).encode() + b"\n\xef\xbb\xbf" + line(2, {}).encode(),
    "nan_score": line(1, {"fall_height": (3, 2)}).replace('"score": 6', '"score": NaN').encode() + b"\n"
                 + line(2, {}).encode(),
    "infinity_extra": line(1, {}).replace("}", ', "x": Infinity}', 1).encode() + b"\n" + line(2, {}).encode(),
    "huge_int": line(1, {"fall_height": (3, 2)}).replace('"score": 6', '"score": ' + "9" * 5000).encode()
                + b"\n" + line(2, {}).encode(),
    "nested_dup_key": line(1, {"fall_height": (3, 2)}).replace('"evidence": "근거"', '"evidence": "근거", "evidence": "x"').encode()
                      + b"\n" + line(2, {}).encode(),
    "lone_surrogate_text": line(1, {"fall_height": (3, 2)}).replace('"근거"', '"\\udc80"').encode() + b"\n"
                           + line(2, {}).encode(),
    "lone_surrogate_code": line(1, {"fall_height": (3, 2)}).replace('"fall_height"', '"\\udc80"').encode()
                           + b"\n" + line(2, {}).encode(),
    "vt_ff_blank": b"\x0b\x0c\n" + line(1, {}).encode() + b"\n \t\n",
    "exactly_1mib": None,     # built below
    "over_1mib": None,
    "over_1mib_by_cr": None,
}


def _padded(n, size, tail=b""):
    base = line(n, {}).encode()
    pad = size - len(base)
    return base[:-1] + b" " * pad + b"}" + tail


ODD["exactly_1mib"] = _padded(1, 1024 ** 2) + b"\n" + line(2, {}).encode()
ODD["over_1mib"] = _padded(1, 1024 ** 2 + 1) + b"\n" + line(2, {}).encode()
ODD["over_1mib_by_cr"] = _padded(1, 1024 ** 2, b"\r\r") + b"\n" + line(2, {}).encode()


@pytest.mark.parametrize("name", sorted(ODD))
def test_port_count_matches_organiser_on_odd_input(name, tmp_path):
    ids = [iid(1), iid(2)]
    kit, port = _kit_vs_port(tmp_path, ids, ODD[name])
    assert kit.valid == port.n_valid, (kit.valid, port.n_valid, kit.stdout[-300:])


def test_unhashable_image_id_kit_dies_port_reports_e06(tmp_path):
    """Documents the chosen reading: the kit script dies (exit 1, no count) and the port calls the whole
    file E06. Note that run_local.sh maps only exit code 20 to E06, so the kit flow itself prints
    "RESULT OK" for this file; the server's outcome is unknown."""
    raw = line(1, {}).encode() + b'\n{"image_id": ["x"]}\n' + line(2, {}).encode()
    kit, port = _kit_vs_port(tmp_path, [iid(1), iid(2)], raw)
    assert kit.valid == -1 and kit.exit_code == 1          # no count, traceback
    assert port.n_valid == 0 and port.file_error            # port: whole file unusable


def _deep_raw(d):
    bad = ('{"schema_version":"1.0","image_id":"%s","status":%s,"hazards":{},"scene_evidence":"x"}'
           % (iid(1), "[" * d + "]" * d))
    return bad.encode() + b"\n" + line(2, {}).encode()


@pytest.mark.xfail(reason="DEFECT adv5-L1 (low): near the C recursion limit the organiser script and the "
                          "port give different, call-stack-dependent outcomes", strict=False)
def test_deep_nesting_kit_and_port_agree(tmp_path):
    """At depth 9996 (this Mac) the organiser script dies inside jsonschema (repr of the instance hits the
    C recursion limit) before printing the count, while the in-process port counts the line as invalid
    and the other line as valid. Run as `python -c`, the port itself raises the same RecursionError
    (validate_bytes does not catch it), so kw.formatcheck reports "점검을 실행하지 못했습니다" at 9993."""
    disagreements = []
    for d in range(9990, 9998):
        (tmp_path / str(d)).mkdir()
        kit, port = _kit_vs_port(tmp_path / str(d), [iid(1), iid(2)], _deep_raw(d))
        if kit.valid != port.n_valid:
            disagreements.append(("kit_vs_port", d, kit.valid, port.n_valid))
        probe = subprocess.run(
            [sys.executable, "-c", "import sys; from kw import kitcheck; "
             "print(kitcheck.validate_output_dir(sys.argv[1], sys.argv[2]).n_valid)",
             str(tmp_path / str(d) / "in"), str(tmp_path / str(d) / "out")],
            cwd=REPO, capture_output=True, text=True, env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
        if probe.returncode != 0:
            disagreements.append(("port_raises", d, probe.stderr.strip().splitlines()[-1][:80]))
    assert disagreements == [], disagreements
