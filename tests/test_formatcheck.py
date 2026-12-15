"""kw.formatcheck: every deliberately broken output must be caught, and the verdict must come from "유효 결과 N/N".

    .venv/bin/python -m pytest tests/test_formatcheck.py -q
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata

import pytest

from kw import formatcheck, kitcheck
from kw.paths import KIT_CHECK_OUTPUT, KIT_DIR, KIT_SAMPLE_INPUT, KIT_SCHEMA, LAWS_JSONL, RAW, REPO, TRAIN_JSONL
from kw.rt import config
from kw.rt.codes import ALL_CODES, MAJOR_CODES, RARE_CODES
from kw.rt.risk import build_risk_level

IDS = [f"{i:032x}" for i in range(1, 9)]
N = len(IDS)


# ---------------------------------------------------------------- builders

def hazard_item(evidence="바닥에 케이블이 늘어져 있다.", prevention="케이블을 정리한다.", likelihood=2, severity=1, refs=("OSH-3",)):
    item = {"evidence": evidence, "risk_level": build_risk_level(likelihood, severity), "prevention": prevention}
    if refs is not None:
        item["references"] = [r if isinstance(r, dict) else {"kind": "law", "id": r} for r in refs]
    return item


def hazard_line(image_id, code="slip_trip", **kwargs):
    return {"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": {code: hazard_item(**kwargs)}}


def clear_line(image_id, text="보행 통로에 적치물이 없다."):
    return {"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {}, "scene_evidence": text}


def dump(lines, **kwargs):
    kwargs.setdefault("ensure_ascii", False)
    return "".join(json.dumps(x, **kwargs) + "\n" for x in lines).encode("utf-8")


def good_lines():
    return [hazard_line(IDS[0])] + [clear_line(i) for i in IDS[1:]]


def with_first(line):
    """A full output whose first line is `line` and whose other seven lines are valid."""
    return dump([line] + good_lines()[1:])


@pytest.fixture
def laws(tmp_path):
    """A statute file with the shape of the provided laws.jsonl and five articles."""
    rows = [
        {"record_type": "article", "article": "제3조", "status": "active"},
        {"record_type": "paragraph", "article": "제3조", "paragraph": 1, "status": "active"},
        {"record_type": "article", "article": "제4조의2", "status": "active"},
        {"record_type": "article", "article": "제43조", "status": "active"},
        {"record_type": "article", "article": "제71조", "status": "deleted"},
        {"record_type": "article", "article": "제336조", "status": "moved"},
        {"record_type": "supplement", "article": None},
    ]
    path = tmp_path / "laws.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def make_dirs(tmp_path, raw, ids=IDS):
    inp, out = tmp_path / "input", tmp_path / "output"
    inp.mkdir(), out.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    if raw is not None:
        (out / "submission.jsonl").write_bytes(raw)
    return inp, out


def run(tmp_path, raw, laws, codes="major", ids=IDS):
    inp, out = make_dirs(tmp_path, raw, ids)
    return formatcheck.check(inp, out, codes=codes, laws_path=laws)


def kinds(issues):
    return [issue.kind for issue in issues]


# ---------------------------------------------------------------- outputs that pass

def test_valid_output_passes(tmp_path, laws):
    report = run(tmp_path, dump(good_lines()), laws)
    assert report.ok
    assert (report.kit.valid, report.kit.total, report.n_manifest) == (N, N, N)
    assert f"유효 결과 {N}/{N}" in report.kit.stdout
    assert report.reasons == {} and report.extra_errors == [] and report.warnings == []


def test_check_never_touches_the_output_directory(tmp_path, laws):
    raw = dump(good_lines())
    inp, out = make_dirs(tmp_path, raw)
    formatcheck.check(inp, out, laws_path=laws)
    assert sorted(os.listdir(out)) == ["submission.jsonl"]
    assert (out / "submission.jsonl").read_bytes() == raw


def test_exactly_240_and_480_characters_pass(tmp_path, laws):
    lines = [hazard_line(IDS[0], evidence="가" * 240, prevention="나" * 480), clear_line(IDS[1], "다" * 240)]
    report = run(tmp_path, dump(lines + good_lines()[2:]), laws)
    assert report.ok and report.kit.valid == N
    at_cap = [(w.image_id, w.where) for w in report.warnings if w.kind == "text_at_cap"]
    assert at_cap == [(IDS[0], "hazards.slip_trip.evidence"), (IDS[0], "hazards.slip_trip.prevention"), (IDS[1], "scene_evidence")]


def test_one_below_the_cap_gives_no_warning(tmp_path, laws):
    report = run(tmp_path, with_first(hazard_line(IDS[0], evidence="가" * 239, prevention="나" * 479)), laws)
    assert report.ok and report.warnings == []


def kit_example_lines():
    """The two example lines printed in the kit's own README (section 5)."""
    text = (KIT_DIR / "README.txt").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip().startswith('{"schema_version"')]


def test_kit_example_lines_pass(tmp_path, laws):
    examples = kit_example_lines()
    assert [x["status"] for x in examples] == ["hazard", "no_visible_hazard"]
    report = run(tmp_path, dump(examples), laws, ids=[x["image_id"] for x in examples])
    assert report.ok and (report.kit.valid, report.kit.total) == (2, 2)
    assert report.extra_errors == [] and report.warnings == []


def test_all_clear_output_for_the_kit_sample_input_passes(tmp_path, laws):
    if not (KIT_SAMPLE_INPUT / "manifest.jsonl").is_file():
        pytest.skip("kit sample-input is absent")
    ids = kitcheck.read_manifest(KIT_SAMPLE_INPUT)
    out = tmp_path / "output"
    out.mkdir()
    (out / "submission.jsonl").write_bytes(dump([clear_line(i) for i in ids]))
    report = formatcheck.check(KIT_SAMPLE_INPUT, out, laws_path=laws)
    assert report.ok and (report.kit.valid, report.kit.total) == (10, 10)


# ---------------------------------------------------------------- broken outputs the kit must catch

FOUR_CODES = {"schema_version": "1.0", "image_id": IDS[0], "status": "hazard",
              "hazards": {c: hazard_item() for c in ("fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting")}}
WRONG_BAND = hazard_line(IDS[0], likelihood=3, severity=3)
WRONG_BAND["hazards"]["slip_trip"]["risk_level"]["risk"]["grade"] = "보통"    # 3 x 3 = 9 is 약간높음

NAN_SCORE, INF_SCORE, BOOL_SCORE = hazard_line(IDS[0]), hazard_line(IDS[0]), hazard_line(IDS[0])
NAN_SCORE["hazards"]["slip_trip"]["risk_level"]["risk"]["score"] = float("nan")       # json.dumps writes NaN
INF_SCORE["hazards"]["slip_trip"]["risk_level"]["risk"]["score"] = float("inf")       # json.dumps writes Infinity
BOOL_SCORE["hazards"]["slip_trip"]["risk_level"]["severity"]["score"] = True
EXTRA_FIELD = hazard_line(IDS[0])
EXTRA_FIELD["hazards"]["slip_trip"]["confidence"] = 0.9
NO_SCENE = clear_line(IDS[0])
del NO_SCENE["scene_evidence"]
ONE_LINE = json.dumps(clear_line(IDS[0]), ensure_ascii=False)
REST = dump(good_lines()[1:])

BROKEN = [
    # name, output bytes, the photo that must be invalid, a fragment of the reason
    ("line_over_1mib", (ONE_LINE[:-1] + " " * 2 ** 20 + "}\n").encode("utf-8") + REST, IDS[0], "1 MiB 초과"),
    ("duplicate_json_key", (ONE_LINE[:-1] + ', "status": "no_visible_hazard"}\n').encode("utf-8") + REST, IDS[0], "예측 없음"),
    ("nan_score", with_first(NAN_SCORE), IDS[0], "risk_level.risk.score: type"),
    ("infinity_score", with_first(INF_SCORE), IDS[0], "risk_level.risk.score: type"),
    ("bool_score", with_first(BOOL_SCORE), IDS[0], "risk_level.severity: oneOf"),
    ("unspecified_field_in_hazard", with_first(EXTRA_FIELD), IDS[0], "hazards.slip_trip: additionalProperties"),
    ("unspecified_top_level_field", with_first(dict(clear_line(IDS[0]), note="x")), IDS[0], "additionalProperties"),
    ("hazard_with_scene_evidence", with_first(dict(hazard_line(IDS[0]), scene_evidence="x")), IDS[0], "스키마 오류"),
    ("no_visible_hazard_without_scene_evidence", with_first(NO_SCENE), IDS[0], "required"),
    ("no_visible_hazard_with_hazards", with_first(dict(clear_line(IDS[0]), hazards=hazard_line(IDS[0])["hazards"])), IDS[0], "hazards: maxProperties"),
    ("hazard_status_without_hazards", with_first(dict(hazard_line(IDS[0]), hazards={})), IDS[0], "hazards: minProperties"),
    ("status_outside_the_two_values", with_first(dict(clear_line(IDS[0]), status="safe")), IDS[0], "status: enum"),
    ("wrong_schema_version", with_first(dict(clear_line(IDS[0]), schema_version="1")), IDS[0], "schema_version: const"),
    ("uppercase_image_id", with_first(clear_line(IDS[0].replace("1", "A"))), IDS[0], "예측 없음"),
    ("reference_kind_outside_the_enum", with_first(hazard_line(IDS[0], refs=({"kind": "statute", "id": "OSH-3"},))), IDS[0], "references.0.kind: enum"),
    ("lowercase_law_id", with_first(hazard_line(IDS[0], refs=("osh-3",))), IDS[0], "references.0.id: pattern"),
    ("law_id_with_article_text", with_first(hazard_line(IDS[0], refs=("제3조",))), IDS[0], "references.0.id"),
    ("evidence_241", with_first(hazard_line(IDS[0], evidence="가" * 241)), IDS[0], "hazards.slip_trip.evidence: maxLength"),
    ("prevention_481", with_first(hazard_line(IDS[0], prevention="가" * 481)), IDS[0], "hazards.slip_trip.prevention: maxLength"),
    ("scene_evidence_241", with_first(clear_line(IDS[0], "가" * 241)), IDS[0], "scene_evidence: maxLength"),
    ("newline_in_text", with_first(hazard_line(IDS[0], evidence="첫 줄\n둘째 줄")), IDS[0], "hazards.slip_trip.evidence: not"),
    ("carriage_return_in_text", with_first(hazard_line(IDS[0], prevention="첫 줄\r둘째 줄")), IDS[0], "hazards.slip_trip.prevention: not"),
    ("control_char_bell", with_first(hazard_line(IDS[0], evidence="경고\u0007음")), IDS[0], "hazards.slip_trip.evidence: not"),
    ("control_char_tab", with_first(hazard_line(IDS[0], prevention="탭\t문자")), IDS[0], "hazards.slip_trip.prevention: not"),
    ("control_char_del", with_first(clear_line(IDS[0], "삭제\u007f문자")), IDS[0], "scene_evidence: not"),
    ("whitespace_only_text", with_first(hazard_line(IDS[0], prevention="   ")), IDS[0], "hazards.slip_trip.prevention: pattern"),
    ("ideographic_space_only_text", with_first(clear_line(IDS[0], "\u3000\u3000")), IDS[0], "scene_evidence: pattern"),
    ("empty_text", with_first(hazard_line(IDS[0], evidence="")), IDS[0], "hazards.slip_trip.evidence: pattern"),
    ("four_hazard_codes", with_first(FOUR_CODES), IDS[0], "hazards: maxProperties"),
    ("three_by_three_labelled_botong", with_first(WRONG_BAND), IDS[0], "위험성 수준 오류"),
    ("four_references", with_first(hazard_line(IDS[0], refs=("OSH-3", "OSH-43", "OSH-4-2", "OSH-71"))), IDS[0], "references: maxItems"),
    ("same_image_id_on_two_lines", dump(good_lines() + [clear_line(IDS[3])]), IDS[3], "두 번 이상"),
    ("missing_line", dump(good_lines()[:-1]), IDS[-1], "예측 없음"),
    ("unknown_hazard_code", with_first(hazard_line(IDS[0], code="falling")), IDS[0], "hazards: enum"),
    ("broken_json_line", b"{not json}\n" + dump(good_lines()[1:]), IDS[0], "예측 없음"),
]


@pytest.mark.parametrize("name,raw,bad_id,fragment", BROKEN, ids=[case[0] for case in BROKEN])
def test_broken_line_is_caught_by_the_kit_count(tmp_path, laws, name, raw, bad_id, fragment):
    report = run(tmp_path, raw, laws)
    assert not report.ok
    # The verdict is the count line: one photo short of the manifest, although the script exits 0.
    assert (report.kit.valid, report.kit.total) == (N - 1, N)
    assert f"유효 결과 {N - 1}/{N}" in report.kit.stdout
    assert report.kit.exit_code == 0 and not report.kit.all_valid
    assert list(report.reasons) == [bad_id] and fragment in report.reasons[bad_id]
    # Nothing but the kit decided this: the port agrees and no extra error was needed.
    assert report.port_valid == N - 1 and report.extra_errors == []


def test_two_files_in_the_output_directory(tmp_path, laws):
    inp, out = make_dirs(tmp_path, dump(good_lines()))
    (out / "debug.log").write_text("x", encoding="utf-8")
    report = formatcheck.check(inp, out, laws_path=laws)
    assert not report.ok
    assert report.kit.valid == -1 and "유효 결과" not in report.kit.stdout and report.kit.exit_code == 20
    assert "E06" in report.kit.stdout and "외 항목" in report.file_error
    assert set(report.reasons) == set(IDS) and report.extra_errors == []


def test_subdirectory_in_the_output_directory(tmp_path, laws):
    inp, out = make_dirs(tmp_path, dump(good_lines()))
    (out / "cache").mkdir()
    report = formatcheck.check(inp, out, laws_path=laws)
    assert not report.ok and report.kit.valid == -1 and report.file_error


def test_missing_submission_file(tmp_path, laws):
    report = run(tmp_path, None, laws)
    assert not report.ok and report.kit.valid == -1 and "없습니다" in report.file_error


def test_missing_output_directory(tmp_path, laws):
    inp, out = make_dirs(tmp_path, None)
    out.rmdir()
    report = formatcheck.check(inp, out, laws_path=laws)
    assert not report.ok and report.kit.valid == -1 and report.file_error and set(report.reasons) == set(IDS)


def test_not_utf8_is_e06(tmp_path, laws):
    report = run(tmp_path, dump(good_lines()) + "한글".encode("cp949") + b"\n", laws)
    assert not report.ok and report.kit.valid == -1 and "UTF-8" in report.file_error


def test_partly_valid_output_is_not_ok_although_the_kit_exits_0(tmp_path, laws):
    report = run(tmp_path, dump(good_lines()[:3]), laws)
    assert report.kit.exit_code == 0 and "OK 채점 대상입니다" in report.kit.stdout
    assert (report.kit.valid, report.kit.total) == (3, N)
    assert not report.ok
    assert list(report.reasons) == IDS[3:] and report.extra_errors == []


def test_no_valid_line_at_all(tmp_path, laws):
    report = run(tmp_path, dump([hazard_line(i, evidence="가" * 241) for i in IDS]), laws)
    assert not report.ok and (report.kit.valid, report.kit.total) == (0, N) and report.kit.exit_code == 20
    assert report.extra_errors == []      # 0/8 from the kit and 0/8 from the port is not a mismatch
    text = formatcheck.render(report)
    assert "E06" in text and f"무효 사진 {N}건" in text and "maxLength" in text and "판정: 불합격" in text


def test_render_cuts_long_lists_and_says_so(tmp_path, laws):
    ids = [f"{i:032x}" for i in range(1, 31)]
    report = run(tmp_path, dump([clear_line(ids[0])]), laws, ids=ids)
    text = formatcheck.render(report, limit=5)
    assert "유효 결과 1/30" in text and "무효 사진 29건" in text and "외 24건" in text
    assert text.count("예측 없음(줄 없음)") == 5 + 1      # five listed here, one example in the kit's own output


# ---------------------------------------------------------------- extra errors (the kit accepts these lines)

def test_unknown_article_id_is_an_extra_error(tmp_path, laws):
    report = run(tmp_path, with_first(hazard_line(IDS[0], refs=("OSH-3", "OSH-9999"))), laws)
    assert (report.kit.valid, report.kit.total) == (N, N) and report.kit.all_valid    # the kit sees nothing wrong
    assert not report.ok
    assert [(e.kind, e.image_id, e.where) for e in report.extra_errors] == [("unknown_law", IDS[0], "hazards.slip_trip.references[1]")]
    assert "OSH-9999" in report.extra_errors[0].message


@pytest.mark.parametrize("ref_id", ["OSH-03", "OSH-4-02", "OSH-3-1", "OSH-0"])
def test_non_canonical_article_id_is_unknown(tmp_path, laws, ref_id):
    report = run(tmp_path, with_first(hazard_line(IDS[0], refs=(ref_id,))), laws)
    assert report.kit.all_valid and not report.ok and kinds(report.extra_errors) == ["unknown_law"]


@pytest.mark.parametrize("code", RARE_CODES)
def test_rare_code_is_an_extra_error_under_major(tmp_path, laws, code):
    raw = with_first(hazard_line(IDS[0], code=code))
    report = run(tmp_path, raw, laws, codes="major")
    assert report.kit.all_valid and not report.ok
    assert [(e.kind, e.image_id, e.where) for e in report.extra_errors] == [("code_not_allowed", IDS[0], f"hazards.{code}")]


@pytest.mark.parametrize("code", RARE_CODES)
def test_rare_code_is_allowed_under_all(tmp_path, laws, code):
    report = run(tmp_path, with_first(hazard_line(IDS[0], code=code)), laws, codes="all")
    assert report.ok and report.extra_errors == []


@pytest.mark.parametrize("code", MAJOR_CODES)
def test_major_codes_are_allowed_by_default(tmp_path, laws, code):
    assert run(tmp_path, with_first(hazard_line(IDS[0], code=code)), laws).ok


def test_unknown_codes_argument_is_rejected(tmp_path, laws):
    with pytest.raises(ValueError):
        run(tmp_path, dump(good_lines()), laws, codes="minor")


def test_extra_checks_skip_lines_the_kit_rejects(tmp_path, laws):
    line = hazard_line(IDS[0], code="confined_space", evidence="가" * 241, refs=("OSH-9999",))
    report = run(tmp_path, with_first(line), laws)
    assert not report.ok and report.kit.valid == N - 1 and report.extra_errors == []


def test_kit_and_port_disagreement_is_an_extra_error(tmp_path, laws, monkeypatch):
    def port_that_loses_a_line(input_dir, output_dir):
        result = kitcheck.Validation(ids=list(IDS))
        result.valid = {i: clear_line(i) for i in IDS[1:]}
        result.invalid = {IDS[0]: "포팅본만 무효로 봄"}
        return result
    monkeypatch.setattr(kitcheck, "validate_output_dir", port_that_loses_a_line)
    report = run(tmp_path, dump(good_lines()), laws)
    assert report.kit.all_valid and not report.ok and kinds(report.extra_errors) == ["kit_port_mismatch"]


def test_ok_is_decided_by_the_kit_count_and_the_extra_errors_only():
    def report(valid, total, exit_code=0, n_manifest=N, port_valid=N, extra_errors=()):
        kit = kitcheck.KitRun(exit_code=exit_code, valid=valid, total=total, stdout="")
        return formatcheck.Report(input_dir="in", output_dir="out", codes="major", n_manifest=n_manifest, n_law_ids=690,
                                  kit=kit, port_valid=port_valid, extra_errors=list(extra_errors))
    assert report(N, N).ok
    assert not report(N - 1, N).ok                      # exit code 0 and a port that says N: still not a pass
    assert not report(-1, N).ok                         # no count line
    assert not report(N, N, n_manifest=N + 1).ok        # N/N must be the manifest size
    assert not report(0, 0, n_manifest=0).ok            # an empty manifest never passes
    assert not report(N, N, extra_errors=[formatcheck.Issue("unknown_law", IDS[0], "", "x")]).ok
    assert report(N, N, port_valid=0).ok                # the port explains, it does not decide


def test_kit_crash_is_not_a_pass(tmp_path, laws):
    # The organiser script itself raises TypeError on an unhashable image_id, so it prints no count.
    raw = dump(good_lines()) + b'{"image_id": []}\n'
    report = run(tmp_path, raw, laws)
    assert report.kit.valid == -1 and report.kit.exit_code not in (0, 20)
    # Either the port foresees the crash (file_error, every photo invalid) or the gate flags the missing verdict.
    assert not report.ok
    assert kinds(report.extra_errors) == ["kit_no_verdict"] or (report.file_error and report.extra_errors == [])


# ---------------------------------------------------------------- warnings (the gate still passes)

def test_bom_is_a_warning(tmp_path, laws):
    report = run(tmp_path, b"\xef\xbb\xbf" + dump(good_lines()), laws)
    assert report.ok and report.kit.valid == N and kinds(report.warnings) == ["bom"]


def test_crlf_is_a_warning(tmp_path, laws):
    report = run(tmp_path, dump(good_lines()).replace(b"\n", b"\r\n"), laws)
    assert report.ok and kinds(report.warnings) == ["crlf"] and f"{N}개" in report.warnings[0].message


def test_case_and_catalog_references_are_warnings(tmp_path, laws):
    refs = ({"kind": "case", "id": "B0000000000001/ABCDEFGHIJ0123456789"}, {"kind": "catalog", "id": "C0123456789abcd"}, "OSH-3")
    report = run(tmp_path, with_first(hazard_line(IDS[0], refs=refs)), laws)
    assert report.ok and report.kit.valid == N
    assert [(w.kind, w.where) for w in report.warnings] == [("non_law_reference", "hazards.slip_trip.references[0]"),
                                                           ("non_law_reference", "hazards.slip_trip.references[1]")]


def test_duplicate_reference_inside_one_hazard_is_a_warning(tmp_path, laws):
    report = run(tmp_path, with_first(hazard_line(IDS[0], refs=("OSH-3", "OSH-43", "OSH-3"))), laws)
    assert report.ok and [(w.kind, w.where) for w in report.warnings] == [("duplicate_reference", "hazards.slip_trip.references[2]")]


def test_same_reference_in_two_hazards_is_not_a_duplicate(tmp_path, laws):
    line = hazard_line(IDS[0])
    line["hazards"]["fall_height"] = hazard_item(evidence="난간이 없다.", prevention="난간을 설치한다.")
    report = run(tmp_path, with_first(line), laws)
    assert report.ok and report.warnings == []


def test_evidence_identical_to_prevention_is_a_warning(tmp_path, laws):
    report = run(tmp_path, with_first(hazard_line(IDS[0], evidence="케이블을 정리한다.", prevention="케이블을 정리한다. ")), laws)
    assert report.ok and [(w.kind, w.where) for w in report.warnings] == [("evidence_equals_prevention", "hazards.slip_trip")]


@pytest.mark.parametrize("ref_id,status", [("OSH-71", "deleted"), ("OSH-336", "moved")])
def test_deleted_or_moved_article_fails_the_gate(tmp_path, laws, ref_id, status):
    # kw.rt.laws never cites an article that is not in force, so such a line comes from a broken pipeline
    report = run(tmp_path, with_first(hazard_line(IDS[0], refs=(ref_id,))), laws)
    assert report.kit.all_valid and not report.ok and report.warnings == []
    assert kinds(report.extra_errors) == ["inactive_law"] and status in report.extra_errors[0].message


def test_stray_lines_are_warnings(tmp_path, laws):
    raw = dump(good_lines()) + b"{not json}\n" + dump([clear_line("f" * 32)])
    report = run(tmp_path, raw, laws)
    assert report.ok and report.kit.valid == N
    assert [(w.kind, w.where) for w in report.warnings] == [("stray_line", f"{N + 1}행"), ("stray_line", f"{N + 2}행")]


def test_replacement_character_is_a_warning(tmp_path, laws):
    report = run(tmp_path, with_first(hazard_line(IDS[0], evidence="난간이 없\ufffd")), laws)
    assert report.ok and [(w.kind, w.where) for w in report.warnings] == [("broken_char", "hazards.slip_trip.evidence")]


def test_lone_surrogate_is_a_warning_and_the_report_still_prints(tmp_path, laws, capsys):
    raw = dump([hazard_line(IDS[0])]).replace("늘어져".encode("utf-8"), b"\\ud83d") + dump(good_lines()[1:])
    inp, out = make_dirs(tmp_path, raw)
    assert formatcheck.main(["--input-dir", str(inp), "--output-dir", str(out), "--laws", str(laws),
                             "--json", str(tmp_path / "report.json")]) == 0
    assert "broken_char" in capsys.readouterr().out
    assert kinds(formatcheck.check(inp, out, laws_path=laws).warnings) == ["broken_char"]


def test_float_score_passes_the_kit_but_is_a_warning(tmp_path, laws):
    line = hazard_line(IDS[0])
    line["hazards"]["slip_trip"]["risk_level"] = {"likelihood": {"grade": "하", "score": 2.0}, "severity": {"grade": "소", "score": 1},
                                                 "risk": {"grade": "매우낮음", "score": 2.0}}
    report = run(tmp_path, with_first(line), laws)
    assert report.ok and report.kit.valid == N
    assert [(w.kind, w.where) for w in report.warnings] == [("non_integer_score", "hazards.slip_trip.risk_level.likelihood.score"),
                                                           ("non_integer_score", "hazards.slip_trip.risk_level.risk.score")]


@pytest.mark.parametrize("refs", [None, ()])
def test_hazard_without_references_passes(tmp_path, laws, refs):
    report = run(tmp_path, with_first(hazard_line(IDS[0], refs=refs)), laws)
    assert report.ok and report.warnings == []


def test_unreadable_article_value_in_the_statute_file_is_a_warning(tmp_path, laws):
    with open(laws, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"record_type": "article", "article": "부칙", "status": "active"}, ensure_ascii=False) + "\n")
    report = run(tmp_path, dump(good_lines()), laws)
    assert report.ok and kinds(report.warnings) == ["law_file_unparsed"]


# ---------------------------------------------------------------- how length is counted

@pytest.mark.parametrize("name,text,code_points,passes", [
    ("astral_240", "\U0001F600" * 240, 240, True),         # 480 UTF-16 units, 960 UTF-8 bytes: still 240
    ("astral_241", "\U0001F600" * 241, 241, False),
    ("nfd_hangul_80", unicodedata.normalize("NFD", "각") * 80, 240, True),      # 80 syllables a reader sees, 240 counted
    ("nfd_hangul_81", unicodedata.normalize("NFD", "각") * 81, 243, False),     # 81 syllables are already too long
    ("combining_acute_120", "e\u0301" * 120, 240, True),
    ("combining_acute_121", "e\u0301" * 121, 242, False),
    ("nfc_hangul_240", "각" * 240, 240, True),
])
def test_length_is_counted_in_code_points(tmp_path, laws, name, text, code_points, passes):
    assert len(text) == code_points
    report = run(tmp_path, with_first(clear_line(IDS[0], text)), laws)
    assert report.kit.valid == (N if passes else N - 1)
    assert f"유효 결과 {report.kit.valid}/{N}" in report.kit.stdout
    assert report.ok is passes
    if not passes:
        assert "scene_evidence: maxLength" in report.reasons[IDS[0]]
        assert f"지금 {code_points}자" in report.kit.stdout          # the kit reports the same count


def test_escaped_surrogate_pair_counts_as_one_character(tmp_path, laws):
    raw = dump([clear_line(IDS[0], "\U0001F600" * 240)] + good_lines()[1:], ensure_ascii=True)
    assert b"\\ud83d\\ude00" in raw
    report = run(tmp_path, raw, laws)
    assert report.ok and report.kit.valid == N and kinds(report.warnings) == ["text_at_cap"]


# ---------------------------------------------------------------- drift between our constants and the kit

def test_the_kit_copy_we_run_is_the_organiser_original():
    original = RAW / "kwater-local-kit" / "kit"
    if not original.is_dir():
        pytest.skip("the organiser's kit folder is absent")
    for path in (KIT_CHECK_OUTPUT, KIT_SCHEMA):
        assert path.read_bytes() == (original / path.name).read_bytes(), path.name


def test_caps_and_codes_agree_with_the_kit_schema():
    schema = json.loads(KIT_SCHEMA.read_text(encoding="utf-8"))
    assert formatcheck.text_caps() == (config.EVIDENCE_MAX, config.PREVENTION_MAX) == (240, 480)
    assert tuple(schema["properties"]["hazards"]["propertyNames"]["enum"]) == ALL_CODES
    assert formatcheck.CODE_SETS == {"major": MAJOR_CODES, "all": ALL_CODES}
    assert (len(MAJOR_CODES), len(ALL_CODES)) == (8, 11)


@pytest.mark.parametrize("article,expected", [
    ("제43조", "OSH-43"), ("제4조의2", "OSH-4-2"), (43, "OSH-43"), ("43", "OSH-43"), ("4-2", "OSH-4-2"),
    ("4의2", "OSH-4-2"), (" 제221조의5 ", "OSH-221-5"), ("제043조", "OSH-43"),
    ("부칙", None), (None, None), ("", None), ("제3조제1항", None),
])
def test_osh_id(article, expected):
    assert formatcheck.osh_id(article) == expected


def test_synthetic_statute_file(laws):
    status, unparsed = formatcheck.load_law_status(laws)
    assert status == {"OSH-3": "active", "OSH-4-2": "active", "OSH-43": "active", "OSH-71": "deleted", "OSH-336": "moved"}
    assert unparsed == 0


def test_empty_statute_file_is_a_tool_error(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        formatcheck.load_law_status(path)


# ---------------------------------------------------------------- the provided data

needs_laws = pytest.mark.skipif(not LAWS_JSONL.is_file(), reason="provided laws.jsonl is absent")
needs_train = pytest.mark.skipif(not (LAWS_JSONL.is_file() and TRAIN_JSONL.is_file()), reason="provided data is absent")


@needs_laws
def test_provided_statute_file_has_690_article_ids():
    status, unparsed = formatcheck.load_law_status()
    assert len(status) == 690 and unparsed == 0
    counts = {s: sum(1 for v in status.values() if v == s) for s in sorted(set(status.values()))}
    assert counts == {"active": 669, "deleted": 18, "moved": 3}
    assert status["OSH-43"] == status["OSH-4-2"] == status["OSH-3"] == "active"
    assert status["OSH-71"] == "deleted" and status["OSH-610"] == "moved"
    assert "OSH-675" not in status and "OSH-0" not in status
    assert all(re.fullmatch(r"OSH-[1-9][0-9]*(-[1-9][0-9]*)?", law_id) for law_id in status)


@needs_laws
def test_baseline_osh_pattern_gives_the_same_ids():
    """osh() in the baseline main.py, applied to the same file, must give the same 690 ids."""
    pattern = re.compile(r"(?:제)?(\d+)(?:조)?(?:의(\d+))?")
    ids = set()
    for line in LAWS_JSONL.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        match = pattern.fullmatch(str(row.get("article", "")).strip())
        if match:
            ids.add(f"OSH-{int(match.group(1))}" + (f"-{int(match.group(2))}" if match.group(2) else ""))
    assert ids == set(formatcheck.load_law_status()[0])


@needs_laws
def test_default_statute_file_is_used(tmp_path):
    report = run(tmp_path, with_first(hazard_line(IDS[0], refs=("OSH-674", "OSH-675"))), None)
    assert report.n_law_ids == 690 and not report.ok
    assert [(e.kind, e.where) for e in report.extra_errors] == [("unknown_law", "hazards.slip_trip.references[1]")]


def training_targets_as_submission():
    lines = []
    for text in TRAIN_JSONL.read_text(encoding="utf-8").splitlines():
        if not text.strip():
            continue
        row = json.loads(text)
        image_id = hashlib.md5(("kwater-val-v1:" + row["sample_id"]).encode("utf-8")).hexdigest()   # CONTRACTS C3
        lines.append(dict(row["target"], image_id=image_id))
    return lines


@needs_train
def test_training_labels_pass_with_all_codes(tmp_path):
    lines = training_targets_as_submission()
    report = run(tmp_path, dump(lines), None, codes="all", ids=[x["image_id"] for x in lines])
    assert (report.kit.valid, report.kit.total, report.n_manifest) == (1045, 1045, 1045)
    assert "유효 결과 1045/1045" in report.kit.stdout
    assert report.ok and report.extra_errors == [] and report.warnings == []


@needs_train
def test_training_labels_under_major_flag_exactly_the_rare_codes(tmp_path):
    lines = training_targets_as_submission()
    report = run(tmp_path, dump(lines), None, codes="major", ids=[x["image_id"] for x in lines])
    assert report.kit.all_valid and not report.ok
    assert kinds(report.extra_errors) == ["code_not_allowed"] * 3
    assert sorted(e.where for e in report.extra_errors) == sorted(f"hazards.{c}" for c in RARE_CODES)


# ---------------------------------------------------------------- command line

def cli(tmp_path, raw, laws, *extra):
    inp, out = make_dirs(tmp_path, raw)
    return formatcheck.main(["--input-dir", str(inp), "--output-dir", str(out), "--laws", str(laws), *extra]), inp, out


def test_cli_exit_0_on_a_valid_output(tmp_path, laws, capsys):
    code, _, _ = cli(tmp_path, dump(good_lines()), laws)
    text = capsys.readouterr().out
    assert code == 0 and f"유효 결과 {N}/{N}" in text and "판정: 통과" in text


def test_cli_exit_1_when_the_kit_exits_0_on_a_partly_valid_output(tmp_path, laws, capsys):
    code, _, _ = cli(tmp_path, with_first(hazard_line(IDS[0], evidence="가" * 241)), laws)
    text = capsys.readouterr().out
    assert code == 1 and f"유효 결과 {N - 1}/{N}" in text and "판정: 불합격" in text
    assert "키트 종료 코드 0" in text and IDS[0] in text


def test_cli_exit_1_on_an_extra_error_and_0_with_codes_all(tmp_path, laws, capsys):
    raw = with_first(hazard_line(IDS[0], code="thermal_weather"))
    code, inp, out = cli(tmp_path, raw, laws)
    assert code == 1 and "code_not_allowed" in capsys.readouterr().out
    assert formatcheck.main(["--input-dir", str(inp), "--output-dir", str(out), "--laws", str(laws), "--codes", "all"]) == 0


def test_cli_exit_1_on_an_unknown_article(tmp_path, laws, capsys):
    code, _, _ = cli(tmp_path, with_first(hazard_line(IDS[0], refs=("OSH-9999",))), laws)
    text = capsys.readouterr().out
    assert code == 1 and f"유효 결과 {N}/{N}" in text and "unknown_law" in text


def test_cli_exit_0_with_warnings_only(tmp_path, laws, capsys):
    code, _, _ = cli(tmp_path, b"\xef\xbb\xbf" + dump(good_lines()), laws)
    text = capsys.readouterr().out
    assert code == 0 and "[bom]" in text and "경고 1건" in text


def test_cli_exit_1_on_two_files(tmp_path, laws, capsys):
    inp, out = make_dirs(tmp_path, dump(good_lines()))
    (out / "notes.txt").write_text("x", encoding="utf-8")
    assert formatcheck.main(["--input-dir", str(inp), "--output-dir", str(out), "--laws", str(laws)]) == 1
    assert "E06" in capsys.readouterr().out


def test_cli_json_report_is_complete_and_byte_identical_on_rerun(tmp_path, laws, capsys):
    raw = with_first(hazard_line(IDS[0], evidence="가" * 240, refs=("OSH-9999", "OSH-71")))
    first, second = tmp_path / "a" / "report.json", tmp_path / "b" / "report.json"
    code, inp, out = cli(tmp_path, raw, laws, "--json", str(first))
    assert code == 1
    assert formatcheck.main(["--input-dir", str(inp), "--output-dir", str(out), "--laws", str(laws), "--json", str(second)]) == 1
    assert first.read_bytes() == second.read_bytes()
    data = json.loads(first.read_text(encoding="utf-8"))
    assert data["ok"] is False and data["codes"] == "major" and data["allowed_codes"] == list(MAJOR_CODES)
    assert (data["kit"]["valid"], data["kit"]["total"], data["kit"]["all_valid"], data["n_manifest"]) == (N, N, True, N)
    assert [e["kind"] for e in data["extra_errors"]] == ["unknown_law", "inactive_law"]
    assert [w["kind"] for w in data["warnings"]] == ["text_at_cap"]
    assert data["reasons"] == {} and data["port"] == {"valid": N, "file_error": "", "stray": []}
    assert sorted(os.listdir(out)) == ["submission.jsonl"]


def test_cli_refuses_a_json_path_inside_the_output_directory(tmp_path, laws, capsys):
    inp, out = make_dirs(tmp_path, dump(good_lines()))
    for target in (out / "report.json", out / "sub" / "report.json"):
        assert formatcheck.main(["--input-dir", str(inp), "--output-dir", str(out), "--laws", str(laws), "--json", str(target)]) == 2
    assert sorted(os.listdir(out)) == ["submission.jsonl"]
    assert "출력 폴더 안" in capsys.readouterr().err


def test_cli_exit_2_when_the_check_cannot_run(tmp_path, laws, capsys):
    inp, out = make_dirs(tmp_path, dump(good_lines()))
    assert formatcheck.main(["--input-dir", str(tmp_path / "nowhere"), "--output-dir", str(out), "--laws", str(laws)]) == 2
    assert formatcheck.main(["--input-dir", str(inp), "--output-dir", str(out), "--laws", str(tmp_path / "no_laws.jsonl")]) == 2
    assert capsys.readouterr().err.count("점검을 실행하지 못했습니다") == 2


def test_module_runs_as_a_command(tmp_path, laws):
    """The documented one-line command, in a fresh interpreter: the exit code is the gate."""
    inp, out = make_dirs(tmp_path, dump(good_lines()[:5]))
    command = [sys.executable, "-m", "kw.formatcheck", "--input-dir", str(inp), "--output-dir", str(out), "--laws", str(laws)]
    failed = subprocess.run(command, cwd=REPO, capture_output=True, text=True, encoding="utf-8")
    assert failed.returncode == 1 and f"유효 결과 5/{N}" in failed.stdout and "판정: 불합격" in failed.stdout
    (out / "submission.jsonl").write_bytes(dump(good_lines()))
    passed = subprocess.run(command, cwd=REPO, capture_output=True, text=True, encoding="utf-8")
    assert passed.returncode == 0 and f"유효 결과 {N}/{N}" in passed.stdout and "판정: 통과" in passed.stdout
