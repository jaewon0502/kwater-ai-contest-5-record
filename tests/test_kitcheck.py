"""The port in kw.kitcheck must agree with the organiser's check_output.py on every fixture."""
import json
import os

import pytest

from kw import kitcheck
from kw.rt.risk import build_risk_level

IDS = [f"{i:032x}" for i in range(1, 9)]


def hazard_line(image_id, code="slip_trip", evidence="바닥에 케이블이 늘어져 있다.", prevention="케이블을 정리한다.",
                likelihood=2, severity=1, refs=("OSH-3",)):
    item = {"evidence": evidence, "risk_level": build_risk_level(likelihood, severity), "prevention": prevention}
    if refs:
        item["references"] = [{"kind": "law", "id": r} for r in refs]
    return {"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": {code: item}}


def clear_line(image_id, text="보행 통로에 적치물이 없다."):
    return {"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {}, "scene_evidence": text}


def dump(lines):
    return "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines).encode("utf-8")


def cases():
    good = [hazard_line(IDS[0]), clear_line(IDS[1])] + [clear_line(i) for i in IDS[2:]]
    yield "all_valid", dump(good), 8
    bad_band = hazard_line(IDS[0], likelihood=3, severity=3)
    bad_band["hazards"]["slip_trip"]["risk_level"]["risk"]["grade"] = "보통"       # 9 is 약간높음
    yield "wrong_band", dump([bad_band] + good[1:]), 7
    yield "too_long", dump([hazard_line(IDS[0], evidence="가" * 241)] + good[1:]), 7
    yield "newline", dump([hazard_line(IDS[0], evidence="첫 줄\n둘째 줄")] + good[1:]), 7
    yield "blank_text", dump([hazard_line(IDS[0], prevention="   ")] + good[1:]), 7
    yield "duplicate_id", dump(good + [clear_line(IDS[1])]), 7
    yield "missing_line", dump(good[:-1]), 7
    yield "four_refs", dump([hazard_line(IDS[0], refs=("OSH-3", "OSH-4", "OSH-5", "OSH-6"))] + good[1:]), 7
    yield "hazard_with_scene", dump([dict(hazard_line(IDS[0]), scene_evidence="x")] + good[1:]), 7
    yield "broken_json", b"{not json}\n" + dump(good[1:]), 7
    yield "bom", b"\xef\xbb\xbf" + dump(good), 8


@pytest.mark.parametrize("name,raw,expected", list(cases()))
def test_port_matches_kit(tmp_path, name, raw, expected):
    inp, out = tmp_path / "input", tmp_path / "output"
    inp.mkdir(), out.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in IDS), encoding="utf-8")
    (out / "submission.jsonl").write_bytes(raw)
    ported = kitcheck.validate_output_dir(inp, out)
    kit = kitcheck.run_kit_script(inp, out)
    assert ported.n_valid == expected, (name, ported.invalid, ported.stray)
    assert kit.valid == expected, (name, kit.stdout)
    assert kit.total == ported.total == len(IDS)


def test_second_file_in_output_is_e06(tmp_path):
    inp, out = tmp_path / "input", tmp_path / "output"
    inp.mkdir(), out.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in IDS), encoding="utf-8")
    (out / "submission.jsonl").write_bytes(dump([clear_line(i) for i in IDS]))
    (out / "debug.log").write_text("x", encoding="utf-8")
    ported = kitcheck.validate_output_dir(inp, out)
    kit = kitcheck.run_kit_script(inp, out)
    assert ported.file_error and ported.n_valid == 0
    assert kit.exit_code == 20 and kit.valid == -1


def dirs(tmp_path, ids, raw):
    inp, out = tmp_path / "input", tmp_path / "output"
    inp.mkdir(parents=True), out.mkdir(parents=True)
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    (out / "submission.jsonl").write_bytes(raw)
    return inp, out


@pytest.mark.parametrize("bad", ['{"image_id": ["x"]}', '{"image_id": {"x": 1}}'])
def test_image_id_list_or_object_stops_the_kit_and_fails_the_port(tmp_path, bad):
    # Every manifest photo has a valid line; line 9 makes the kit script die (TypeError) before the count.
    inp, out = dirs(tmp_path, IDS, dump([clear_line(i) for i in IDS]) + bad.encode("utf-8") + b"\n")
    kit = kitcheck.run_kit_script(inp, out)
    assert (kit.exit_code, kit.valid, kit.all_valid) == (1, -1, False) and "TypeError" in kit.stdout
    port = kitcheck.validate_output_dir(inp, out)
    assert (port.n_valid, port.ok) == (0, False) and "9행" in port.file_error
    assert port.invalid == {i: port.file_error for i in IDS}


def test_repeated_manifest_id_is_counted_like_the_kit(tmp_path):
    # Manifest A, A, B and lines A, B, C: the kit counts A once per manifest entry -> 3/3.
    inp, out = dirs(tmp_path, [IDS[0], IDS[0], IDS[1]], dump([clear_line(i) for i in IDS[:3]]))
    kit = kitcheck.run_kit_script(inp, out)
    port = kitcheck.validate_output_dir(inp, out)
    assert (kit.valid, kit.total, kit.all_valid) == (3, 3, True)
    assert (port.n_valid, port.total, port.ok) == (3, 3, True)


def test_exit_code_is_not_the_verdict(tmp_path):
    inp, out = tmp_path / "input", tmp_path / "output"
    inp.mkdir(), out.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in IDS), encoding="utf-8")
    (out / "submission.jsonl").write_bytes(dump([clear_line(IDS[0])]))
    kit = kitcheck.run_kit_script(inp, out)
    assert kit.exit_code == 0 and kit.valid == 1 and not kit.all_valid


# ----------------------------------------------------------------------------- regressions of verifier pass 3 (ADV3-1, ADV3-2)

# The caller's locale used to pick the kit child's stdout encoding. "C" is UTF-8 mode (surrogateescape),
# en_US.UTF-8 is strict UTF-8, ISO8859-1 cannot even encode the Korean count line. A machine without one
# of these locales falls back to C, so the test still runs there.
CALLER_LOCALES = ["C", "en_US.UTF-8", "en_US.ISO8859-1"]
# What the kit does after printing the count, now the same under every caller locale (run_kit_script pins
# -X utf8): \udc80 is written as the raw byte 0x80 (exit 0), \ud800 cannot be written at all (exit 1).
SURROGATE_EXIT = {"\\udc80": 0, "\\ud800": 1}


@pytest.mark.parametrize("caller_locale", CALLER_LOCALES)
@pytest.mark.parametrize("escape", sorted(SURROGATE_EXIT))
def test_adv3_1_kit_count_is_read_whatever_the_locale(tmp_path, monkeypatch, caller_locale, escape):
    for name in [n for n in os.environ if n.startswith("LC_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("LC_ALL", caller_locale)
    monkeypatch.setenv("LANG", caller_locale)
    # Line 2 is schema-invalid; its status is a lone surrogate written as a JSON escape, which the kit
    # quotes when it lists the reasons, after "유효 결과 1/8".
    bad = json.dumps(hazard_line(IDS[1]), ensure_ascii=False).replace('"status": "hazard"', f'"status": "{escape}"')
    assert bad.count(escape) == 1
    inp, out = dirs(tmp_path, IDS, dump([hazard_line(IDS[0])]) + bad.encode("utf-8") + b"\n")
    kit = kitcheck.run_kit_script(inp, out)
    assert (kit.valid, kit.total, kit.all_valid) == (1, 8, False), kit.stdout
    assert kit.exit_code == SURROGATE_EXIT[escape], kit.stdout
    assert not any(0xD800 <= ord(ch) <= 0xDFFF for ch in kit.stdout)
    if escape == "\\udc80":
        assert "\\x80" in kit.stdout        # the stray byte, shown instead of raising UnicodeDecodeError
    else:
        assert "UnicodeEncodeError" in kit.stdout
    # The port agrees on the count, and a death after the count is not E06 (the line alone is invalid).
    port = kitcheck.validate_output_dir(inp, out)
    assert (port.n_valid, port.file_error) == (1, "")
    assert port.invalid[IDS[1]].startswith("스키마 오류: status")
