"""Text mode caselib2_outcome (02_검증/토큰개선_20261130/outc27): caselib2, plus the chosen case's "outcome" sentence
appended to an evidence that has no outcome cue, gated by the photo's recorded header P(Y) (kw_config
outcome_min_prob; 0.0 = no gate, the 27B ZIP sets 0.5). caselib2 itself must not change by a byte, and must ignore
an "outcome" field in its casebook."""
import copy
import json
import math
import re
import struct
import sys
import types
from pathlib import Path

import pytest

from kw.paths import LAWS_JSONL, REPO
from kw.rt import config as rtconfig
from kw.rt import postprocess, runner, textmode

sys.path.insert(0, str(REPO / "tools"))
try:
    import assemble_submission                                  # noqa: E402
    import make_v1_config                                       # noqa: E402
    import pack_zip                                             # noqa: E402
finally:
    sys.path.remove(str(REPO / "tools"))


def _first(*paths):
    return next((path for path in paths if path.exists()), paths[0])


V2 = REPO.parent / "03_계획" / "사례집_v2.json"
SHIPPED_V2 = REPO / "submission_v1t" / "caselib_v2.json"
OUTCOME_BOOK = REPO / "submission_v1t" / "caselib_v2_outcome.json"          # what the ZIP ships as caselib.json
AUDIT_BOOK = REPO.parent / "02_검증" / "토큰개선_20261130" / "outc27" / "casebook_v2_outcome.json"
# cases whose outcome sentence was reworded after the review of 2026-11-30 (통합/review_reader; match words unchanged)
REWORDED = ("ST-FLOOR", "ST-PASS", "CM-ROTATE", "CM-SAW", "FE-HOT", "FH-ROOF", "OT-DEMO", "OT-TIP", "SL-FORK", "CH-DUST")
ASSETS27_TEMPLATE = REPO / "big" / "assets27.template.json"


def _outcome_assets27(tmp_path):
    """The assets.json the 27B assembler writes for --text-mode caselib2_outcome (big-outcome keeps the template on
    caselib2 and rewrites its casebook item at build time, big/assemble27.py outcome_assets)."""
    from big import assemble27
    path = Path(tmp_path) / "assets27_outcome.json"
    path.write_text(assemble27.outcome_assets(ASSETS27_TEMPLATE, OUTCOME_BOOK), encoding="utf-8")
    return path
# 27B bench200 rehearsal outputs (raw + shipped submission) and the shipped folder: here or in the 06_코드_big tree
FINAL27 = _first(REPO / "dist" / "final27" / "out", REPO.parent / "06_코드_big" / "dist" / "final27" / "out")
ZIP27 = _first(REPO / "dist" / "zip27" / "submission", REPO.parent / "06_코드_big" / "dist" / "zip27" / "submission")
GENERIC = tuple(postprocess.GENERIC_EVIDENCE.values())
OUTCOME = textmode.CASELIB2_OUTCOME


def _risk():
    return {"likelihood": {"grade": "하", "score": 2}, "severity": {"grade": "대", "score": 3},
            "risk": {"grade": "낮음", "score": 6}}


def _item(evidence, prevention="원래 예방수칙.", *ids):
    return {"evidence": evidence, "risk_level": _risk(), "prevention": prevention,
            "references": [{"kind": "law", "id": i} for i in ids or ("OSH-43",)]}


def _line(image_id, hazards):
    return {"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": hazards}


def _clear(image_id):
    return {"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {},
            "scene_evidence": "벽과 바닥이 보인다."}


def _book(**over):
    cases = [
        {"id": "FH-1", "code": "fall_height", "match": {"any": ["개구부"]}, "article": "OSH-43", "articles": ["OSH-43"],
         "prevention": "개구부에 난간을 설치한다.", "outcome": "가장자리에서 발을 헛디디면 아래로 떨어질 수 있다."},
        {"id": "FH-KEEP", "code": "fall_height", "match": {"any": ["사다리차"]}, "action": "keep"},
        {"id": "ST-1", "code": "slip_trip", "match": {"any": ["바닥"]}, "article": "OSH-3", "articles": ["OSH-3", "OSH-4"],
         "prevention": "바닥의 자재를 치운다."},                                    # no outcome sentence
    ]
    data = {"version": 2, "cases": cases}
    data.update(over)
    return data


def _ids(n):
    return [f"{i:032x}" for i in range(1, n + 1)]


APPENDABLE = "바닥 개구부가 열려 있다."
JOINED = APPENDABLE + " 가장자리에서 발을 헛디디면 아래로 떨어질 수 있다."


# ----------------------------------------------------------------------------- registration and loading

def test_mode_is_registered_as_a_casebook_mode():
    assert textmode.CASELIB2_OUTCOME == "caselib2_outcome"
    assert textmode.CASELIB2_OUTCOME in textmode.MODES and textmode.CASELIB2_OUTCOME in textmode.CASEBOOK_MODES
    assert textmode.MODES[:9] == ("normal", "min_text", "no_refs", "min_scene", "augment", "min_evidence",
                                  "min_lowconf", "caselib", "caselib2")       # older names and order unchanged


def test_caselib2_reads_exactly_what_it_read_before():
    data = _book()
    plain = textmode.load_casebook_for(textmode.CASELIB2, data)
    stripped = copy.deepcopy(data)
    for case in stripped["cases"]:
        case.pop("outcome", None)
    assert plain == textmode.load_casebook_for(textmode.CASELIB2, stripped)
    assert all("outcome" not in case for cases in plain["by_code"].values() for case in cases)
    assert textmode.casebook_outcomes(plain) == 0


def test_outcome_loader_keeps_the_sentence_and_none_when_absent():
    book = textmode.load_casebook_for(textmode.CASELIB2_OUTCOME, _book())
    cases = {case["id"]: case for found in book["by_code"].values() for case in found}
    assert cases["FH-1"]["outcome"] == "가장자리에서 발을 헛디디면 아래로 떨어질 수 있다."
    assert cases["ST-1"]["outcome"] is None and cases["FH-KEEP"]["outcome"] is None
    assert textmode.casebook_outcomes(book) == 1


@pytest.mark.parametrize("bad", ["두 줄\n문장이다.", " 앞에 공백이 있다.", "문장 끝이 없다", "", "가" * 240 + ".", 3])
def test_outcome_loader_refuses_a_malformed_sentence_but_caselib2_ignores_it(bad):
    data = _book()
    data["cases"][0]["outcome"] = bad
    with pytest.raises(ValueError):
        textmode.load_casebook_for(textmode.CASELIB2_OUTCOME, data)
    textmode.load_casebook_for(textmode.CASELIB2, data)                       # caselib2 never reads outcome


def test_outcome_on_a_keep_case_is_refused():
    data = _book()
    data["cases"][1]["outcome"] = "떨어질 수 있다."
    with pytest.raises(ValueError):
        textmode.load_casebook_for(textmode.CASELIB2_OUTCOME, data)


def test_version_check_names_the_mode():
    with pytest.raises(ValueError, match="caselib2_outcome"):
        textmode.load_casebook_for(textmode.CASELIB2_OUTCOME, {"version": 1, "cases": []})


def test_outcome_check_refuses_exactly_the_kit_schema_forbidden_characters():
    assert textmode._SCHEMA_FORBIDDEN == postprocess.SCHEMA_FORBIDDEN          # the same character set as the kit schema
    schema = re.compile("[" + postprocess.SCHEMA_FORBIDDEN + "]")
    for point in range(0x10000):
        char = chr(point)
        expected = bool(schema.match(char)) or 0xD800 <= point <= 0xDFFF      # plus lone surrogates (no UTF-8)
        assert bool(textmode._OUTCOME_FORBIDDEN.match(char)) == expected, hex(point)


@pytest.mark.parametrize("point", [0x00, 0x1F, 0x7F, 0x80, 0x85, 0x90, 0x9F, 0x2028, 0x2029, 0xD800, 0xDFFF])
def test_an_outcome_with_a_kit_forbidden_character_inside_is_refused(point):
    data = _book()
    data["cases"][0]["outcome"] = "가장자리에서" + chr(point) + "발을 헛디디면 아래로 떨어질 수 있다."
    with pytest.raises(ValueError, match="outcome"):
        textmode.load_casebook_for(OUTCOME, data)
    textmode.load_casebook_for(textmode.CASELIB2, data)                       # caselib2 never reads outcome


@pytest.mark.parametrize("point", [0xA0, 0xA1, 0x3000, 0x2027, 0x202A])
def test_an_outcome_with_a_kit_valid_character_inside_still_loads_and_appends(point):
    data = _book()
    data["cases"][0]["outcome"] = "가장자리에서" + chr(point) + "발을 헛디디면 아래로 떨어질 수 있다."
    lines = [_line(_ids(1)[0], {"fall_height": _item(APPENDABLE)})]
    new, info = _apply(lines, OUTCOME, data)
    assert info["evidence_appended"] == 1 and info["lines_kept_on_error"] == 0
    assert not postprocess.line_problem(new[0])


def test_assemble_refuses_a_casebook_whose_outcome_has_a_kit_forbidden_character(tmp_path):
    data = json.loads(OUTCOME_BOOK.read_text(encoding="utf-8"))
    case = next(case for case in data["cases"] if case["id"] == "ST-FLOOR")
    case["outcome"] = case["outcome"][:5] + chr(0x85) + case["outcome"][5:]
    bad = tmp_path / "caselib_bad.json"
    bad.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    config = {"text_mode": OUTCOME, "caselib_file": "caselib.json", "outcome_min_prob": 0.5}
    with pytest.raises(assemble_submission.AssembleError, match="사례집"):
        assemble_submission.assemble(tmp_path / "a", fake_model="echo-v1h", with_wheelhouse=False, config=config, caselib=bad)


def test_outcome_sentences_follow_the_writing_rules():
    """One sentence each, ending '수 있다.', no number, Hangul, spaces and sentence punctuation only; the 10 reworded
    sentences are named in the author note, and the two slip_trip ones no longer claim objects on the floor."""
    shipped = json.loads(OUTCOME_BOOK.read_text(encoding="utf-8"))
    outcomes = {case["id"]: case["outcome"] for case in shipped["cases"] if "outcome" in case}
    assert len(outcomes) == 46
    for cid, text in outcomes.items():
        assert text.endswith("수 있다.") and text.count(".") == 1, cid
        assert all("가" <= ch <= "힣" or ch in " .," for ch in text), cid
        assert len(text) <= 60, cid
    for cid in REWORDED:
        assert cid in shipped["author_note"]
    assert "바닥의 물건" not in outcomes["ST-FLOOR"] and "바닥의 물건" not in outcomes["ST-PASS"]


def test_shipped_outcome_casebook_is_v2_plus_one_outcome_per_text_case():
    shipped = json.loads(OUTCOME_BOOK.read_text(encoding="utf-8"))
    v2 = json.loads(SHIPPED_V2.read_text(encoding="utf-8"))               # = 03_계획/사례집_v2.json (test_textmode_caselib2)
    assert len(shipped["cases"]) == len(v2["cases"]) == 47
    for old, new in zip(v2["cases"], shipped["cases"]):
        assert {k: v for k, v in old.items() if k != "outcome_proposal"} == {k: v for k, v in new.items() if k != "outcome"}
        assert ("outcome" in new) == (old.get("action") != "keep")
    if AUDIT_BOOK.is_file():                    # the audit's file: same cases but for the 10 reworded outcome sentences
        audit = json.loads(AUDIT_BOOK.read_text(encoding="utf-8"))
        assert [case["id"] for case in audit["cases"]] == [case["id"] for case in shipped["cases"]]
        for old, new in zip(audit["cases"], shipped["cases"]):
            assert {k: v for k, v in old.items() if k != "outcome"} == {k: v for k, v in new.items() if k != "outcome"}
            assert (old.get("outcome") != new.get("outcome")) == (new["id"] in REWORDED)
        assert {key for key in set(audit) | set(shipped) if audit.get(key) != shipped.get(key)} == \
               {"author_note", "rule", "written", "cases"}
    book = textmode.load_casebook_for(OUTCOME, OUTCOME_BOOK)
    assert textmode.casebook_size(book) == 47 and textmode.casebook_outcomes(book) == 46
    assert textmode.load_casebook_for(textmode.CASELIB2, OUTCOME_BOOK) == textmode.load_casebook_for(textmode.CASELIB2, SHIPPED_V2)
    if LAWS_JSONL.is_file():
        from kw.rt.laws import LawIndex
        index = LawIndex.load(LAWS_JSONL)
        assert [a for a in textmode.casebook_articles(book) if not index.exists(a)] == []


# ----------------------------------------------------------------------------- behaviour on synthetic lines

def _apply(lines, mode, data=None, **options):
    book = textmode.load_casebook_for(mode, data or _book())
    return textmode.apply(lines, mode, check=postprocess.line_problem, casebook=book, generic=GENERIC, **options)


def test_appends_only_where_the_rule_allows():
    ids = _ids(7)
    lines = [
        _line(ids[0], {"fall_height": _item("바닥 개구부가 열려 있다.")}),                       # appended
        _line(ids[1], {"fall_height": _item("개구부 가장자리에서 떨어질 수 있다.")}),             # has a cue
        _line(ids[2], {"fall_height": _item("개구부가 열려 있고 난간이 없다")}),                  # no sentence end
        _line(ids[3], {"fall_height": _item("개구부" + "가" * 230 + ".")}),                      # over 240 once joined
        _line(ids[4], {"fall_height": _item("사다리차가 서 있다.")}),                            # keep case
        _line(ids[5], {"fall_height": _item(postprocess.GENERIC_EVIDENCE["fall_height"]),        # generic evidence
                       "slip_trip": _item("바닥에 자재가 놓여 있다.", "x.", "OSH-3")}),           # case without outcome
        _clear(ids[6]),
    ]
    new, info = _apply(lines, textmode.CASELIB2_OUTCOME)
    plain, _ = _apply(lines, textmode.CASELIB2)
    ev = lambda out, i, code="fall_height": out[i]["hazards"][code]["evidence"]
    assert ev(new, 0) == "바닥 개구부가 열려 있다. 가장자리에서 발을 헛디디면 아래로 떨어질 수 있다."
    for i in (1, 2, 3, 4, 5):
        assert ev(new, i) == lines[i]["hazards"]["fall_height"]["evidence"]
    assert new[5]["hazards"]["slip_trip"]["evidence"] == lines[5]["hazards"]["slip_trip"]["evidence"]
    assert new[6] == lines[6]
    assert info["evidence_appended"] == 1 and info["evidence_has_outcome"] == 1
    assert info["skipped_no_sentence_end"] == 1 and info["skipped_over_limit"] == 1
    assert info["evidence_no_outcome_text"] == 1 and info["items_kept_keep_rule"] == 1 and info["items_kept_generic"] == 1
    # everything but the appended evidence equals caselib2
    for a, b in zip(new, plain):
        a2 = copy.deepcopy(a)
        for code, item in a2.get("hazards", {}).items():
            item["evidence"] = b["hazards"][code]["evidence"]
        assert a2 == b
    assert all(not postprocess.line_problem(line) for line in new)


def test_without_outcome_fields_the_mode_writes_the_caselib2_lines():
    data = _book()
    for case in data["cases"]:
        case.pop("outcome", None)
    lines = [_line(_ids(1)[0], {"fall_height": _item("바닥 개구부가 열려 있다.")})]
    new, _ = _apply(lines, textmode.CASELIB2_OUTCOME, data)
    plain, _ = _apply(lines, textmode.CASELIB2, data)
    assert new == plain


def test_a_line_whose_rewrite_fails_the_check_is_kept():
    lines = [_line(_ids(1)[0], {"fall_height": _item("바닥 개구부가 열려 있다.")})]
    book = textmode.load_casebook_for(textmode.CASELIB2_OUTCOME, _book())
    new, info = textmode.apply(lines, textmode.CASELIB2_OUTCOME, check=lambda _line: "rejected", casebook=book,
                               generic=GENERIC)
    assert new == lines and info["lines_kept_on_error"] == 1


def test_describe_has_a_line_for_the_mode():
    _, info = _apply([_line(_ids(1)[0], {"fall_height": _item("바닥 개구부가 열려 있다.")})], textmode.CASELIB2_OUTCOME)
    assert "결과 구절을 붙인 항목 1개" in textmode.describe(info)


# ----------------------------------------------------------------------------- the gate (outcome_min_prob)

def _one_per_photo(n):
    ids = _ids(n)
    return ids, [_line(i, {"fall_height": _item(APPENDABLE)}) for i in ids]


def _evidence(lines):
    return [line["hazards"]["fall_height"]["evidence"] for line in lines]


def test_gate_zero_is_no_gate_whatever_is_recorded():
    ids, lines = _one_per_photo(5)
    probs = {ids[0]: {"fall_height": 0.9}, ids[1]: {"fall_height": 0.1}, ids[2]: {},
             ids[3]: {"fall_height": float("nan")}}                                # ids[4]: nothing recorded
    ungated, _ = _apply(lines, OUTCOME)                                            # the rule as delivered
    for recorded in (probs, None):
        new, info = _apply(lines, OUTCOME, probs=recorded, outcome_min_prob=0.0)
        assert _evidence(new) == [JOINED] * 5 and new == ungated
        assert (info["evidence_appended"], info["skipped_below_min_prob"], info["skipped_no_prob"]) == (5, 0, 0)
        assert info["outcome_min_prob"] == 0.0


def test_gate_half_appends_only_at_or_above_it():
    ids, lines = _one_per_photo(7)
    probs = {ids[0]: {"fall_height": 0.9}, ids[1]: {"fall_height": 0.5}, ids[2]: {"fall_height": 0.4999999},
             ids[3]: {"fall_height": 0.1}, ids[4]: {"slip_trip": 0.9},              # no number for this code
             ids[5]: {"fall_height": float("nan")}, ids[6]: {"fall_height": float("inf")}}
    new, info = _apply(lines, OUTCOME, probs=probs, outcome_min_prob=0.5)
    assert _evidence(new) == [JOINED, JOINED] + [APPENDABLE] * 5
    assert (info["evidence_appended"], info["skipped_below_min_prob"], info["skipped_no_prob"]) == (2, 2, 3)
    assert info["outcome_min_prob"] == 0.5
    # prevention and references are caselib2's on every line, gated or not
    plain, _ = _apply(lines, textmode.CASELIB2)
    for a, b in zip(new, plain):
        assert {k: v for k, v in a["hazards"]["fall_height"].items() if k != "evidence"} == \
               {k: v for k, v in b["hazards"]["fall_height"].items() if k != "evidence"}
    assert all(not postprocess.line_problem(line) for line in new)


@pytest.mark.parametrize("gate, p, appended", [
    (0.5, 0.5, True), (0.5, math.nextafter(0.5, 0.0), False), (0.5, math.nextafter(0.5, 1.0), True),
    (0.3, 0.3, True), (1.0, 1.0, True), (1.0, 0.999999, False), (0.5, 1, True), (0.5, 0, False),
])
def test_the_boundary_value_itself_passes_the_gate(gate, p, appended):
    ids, lines = _one_per_photo(1)
    new, info = _apply(lines, OUTCOME, probs={ids[0]: {"fall_height": p}}, outcome_min_prob=gate)
    assert (_evidence(new)[0] == JOINED) is appended
    assert info["evidence_appended"] + info["skipped_below_min_prob"] == 1 and info["skipped_no_prob"] == 0


_NO_PROBABILITY = {                       # image id -> the probs handed to the mode
    "nothing recorded": lambda i: None,
    "no photo recorded": lambda i: {},
    "another photo only": lambda i: {"0" * 32: {"fall_height": 0.9}},
    "probs not a dict": lambda i: "0.9",
    "photo not a dict": lambda i: {i: [0.9]},
    "photo without numbers": lambda i: {i: {}},
    "other code only": lambda i: {i: {"slip_trip": 0.9}},
    "value None": lambda i: {i: {"fall_height": None}},
    "value a string": lambda i: {i: {"fall_height": "0.9"}},
    "value a bool": lambda i: {i: {"fall_height": True}},
    "value a list": lambda i: {i: {"fall_height": [0.9]}},
    "value NaN": lambda i: {i: {"fall_height": float("nan")}},
    "value +inf": lambda i: {i: {"fall_height": float("inf")}},
    "value -inf": lambda i: {i: {"fall_height": float("-inf")}},
    "value too large for a float": lambda i: {i: {"fall_height": 10 ** 400}},
}


@pytest.mark.parametrize("case", sorted(_NO_PROBABILITY))
def test_a_missing_or_non_finite_probability_never_appends_under_a_gate(case):
    ids, lines = _one_per_photo(1)
    recorded = _NO_PROBABILITY[case](ids[0])
    new, info = _apply(lines, OUTCOME, probs=recorded, outcome_min_prob=0.5)
    assert _evidence(new) == [APPENDABLE]
    assert (info["evidence_appended"], info["skipped_no_prob"], info["skipped_below_min_prob"]) == (0, 1, 0)
    # prevention and references still come from the case
    assert new[0]["hazards"]["fall_height"]["prevention"] == "개구부에 난간을 설치한다."


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan"), float("inf"), True, "0.5", None, 10 ** 400])
def test_a_gate_outside_zero_to_one_is_refused(bad):
    ids, lines = _one_per_photo(1)
    with pytest.raises(ValueError, match="outcome_min_prob"):
        _apply(lines, OUTCOME, probs={ids[0]: {"fall_height": 0.9}}, outcome_min_prob=bad)
    with pytest.raises(ValueError, match="outcome_min_prob"):
        textmode.outcome_gate(bad)


def test_gate_counts_only_items_the_text_rule_would_append():
    ids = _ids(2)
    lines = [_line(ids[0], {"fall_height": _item("개구부 끝에서 떨어질 수 있다.")}),             # has a cue
             _line(ids[1], {"fall_height": _item("개구부가 열려 있다")})]                       # no sentence end
    _, info = _apply(lines, OUTCOME, probs={i: {"fall_height": 0.1} for i in ids}, outcome_min_prob=0.5)
    assert (info["evidence_has_outcome"], info["skipped_no_sentence_end"], info["skipped_below_min_prob"]) == (1, 1, 0)


def test_describe_names_the_gate():
    ids, lines = _one_per_photo(1)
    _, info = _apply(lines, OUTCOME, probs={ids[0]: {"fall_height": 0.2}}, outcome_min_prob=0.5)
    line = textmode.describe(info)
    assert "결과 구절을 붙인 항목 0개" in line and "P(Y) 문턱 0.5 미만 1개" in line and "확률 기록 없음 0개" in line


# ----------------------------------------------------------------------------- runner wiring

def test_runner_loads_the_casebook_and_applies_the_mode(tmp_path):
    (tmp_path / "caselib.json").write_text(json.dumps(_book(), ensure_ascii=False), encoding="utf-8")
    cfg = rtconfig.RuntimeConfig(text_mode=textmode.CASELIB2_OUTCOME, caselib_file="caselib.json")
    run = types.SimpleNamespace(cfg=cfg, root=str(tmp_path), casebook=None)
    runner._load_casebook(run)
    assert run.casebook is not None and run.casebook["n"] == 3
    lines = [_line(_ids(1)[0], {"fall_height": _item("바닥 개구부가 열려 있다.")})]
    out = runner._apply_text_mode(cfg, lines, check=postprocess.line_problem, casebook=run.casebook)
    assert out[0]["hazards"]["fall_height"]["evidence"].endswith("떨어질 수 있다.")
    cfg2 = rtconfig.RuntimeConfig(text_mode=textmode.CASELIB2, caselib_file="caselib.json")
    run2 = types.SimpleNamespace(cfg=cfg2, root=str(tmp_path), casebook=None)
    runner._load_casebook(run2)
    out2 = runner._apply_text_mode(cfg2, lines, check=postprocess.line_problem, casebook=run2.casebook)
    assert out2[0]["hazards"]["fall_height"]["evidence"] == "바닥 개구부가 열려 있다."


def test_runner_hands_the_header_probabilities_to_caselib2_outcome():
    records = {"a": {"header_probs": {"fall_height": 0.4}, "fused_probs": {"fall_height": 0.8}},
               "b": {"header_probs": {"fall_height": 0.6}}, "c": {"header_probs": None}, "d": {}}
    raw = dict.fromkeys(records, "text")

    def run(mode, fused=False):
        return types.SimpleNamespace(cfg=rtconfig.RuntimeConfig(text_mode=mode), records=records, fusion_applied=fused)
    assert runner._text_mode_probs(run(OUTCOME), raw) == {"a": {"fall_height": 0.4}, "b": {"fall_height": 0.6}}
    assert runner._text_mode_probs(run(OUTCOME, True), raw) == {"a": {"fall_height": 0.8}, "b": {"fall_height": 0.6}}
    assert runner._text_mode_probs(run(textmode.CASELIB2), raw) is None             # caselib2 gets none, as before


def test_runner_applies_the_gate_of_the_config(capsys):
    ids, lines = _one_per_photo(3)
    book = textmode.load_casebook_for(OUTCOME, _book())
    probs = {ids[0]: {"fall_height": 0.6}, ids[1]: {"fall_height": 0.4}}             # ids[2]: nothing recorded
    gated = rtconfig.RuntimeConfig(text_mode=OUTCOME, caselib_file="caselib.json", outcome_min_prob=0.5)
    out = runner._apply_text_mode(gated, lines, check=postprocess.line_problem, probs=probs, casebook=book)
    assert _evidence(out) == [JOINED, APPENDABLE, APPENDABLE]
    assert "P(Y) 문턱 0.5 미만 1개" in capsys.readouterr().out
    ungated = rtconfig.RuntimeConfig(text_mode=OUTCOME, caselib_file="caselib.json")
    assert ungated.outcome_min_prob == 0.0
    assert _evidence(runner._apply_text_mode(ungated, lines, check=postprocess.line_problem, probs=probs,
                                             casebook=book)) == [JOINED] * 3
    broken = rtconfig.RuntimeConfig(text_mode=OUTCOME, caselib_file="caselib.json", outcome_min_prob=float("nan"))
    assert runner._apply_text_mode(broken, lines, check=postprocess.line_problem, probs=probs, casebook=book) == lines
    assert f"문장 모드 {OUTCOME} 적용 실패" in capsys.readouterr().out


def test_the_gate_is_read_from_kw_config_and_the_environment(tmp_path, monkeypatch):
    import dataclasses
    names = [f.name for f in dataclasses.fields(rtconfig.RuntimeConfig)]
    assert names[-2:] == ["caselib_file", "outcome_min_prob"]                     # appended; older names unchanged
    path = tmp_path / "kw_config.json"
    path.write_text(json.dumps({"text_mode": OUTCOME, "caselib_file": "caselib.json", "outcome_min_prob": 0.5}), encoding="utf-8")
    assert rtconfig.RuntimeConfig.load(path).outcome_min_prob == 0.5
    monkeypatch.setenv("KW_OUTCOME_MIN_PROB", "0.25")
    assert rtconfig.RuntimeConfig.load(path).outcome_min_prob == 0.25


# ----------------------------------------------------------------------------- assembling and packing

def test_assemble_config_check_of_the_gate():
    base = {"text_mode": OUTCOME, "caselib_file": "caselib.json"}
    for gate in (0.0, 0.5, 1.0):
        assert assemble_submission.check_config(dict(base, outcome_min_prob=gate)).outcome_min_prob == gate
    assert assemble_submission.check_config(base).outcome_min_prob == 0.0
    for bad in (-0.5, 1.5, float("nan"), float("inf")):
        with pytest.raises(assemble_submission.AssembleError, match="outcome_min_prob"):
            assemble_submission.check_config(dict(base, outcome_min_prob=bad))
    with pytest.raises(assemble_submission.AssembleError, match="outcome_min_prob"):
        assemble_submission.check_config(dict(base, outcome_min_prob=1))                  # an int: not the declared float
    with pytest.raises(assemble_submission.AssembleError, match="outcome_min_prob"):      # the gate of another mode
        assemble_submission.check_config({"text_mode": "caselib2", "caselib_file": "caselib.json", "outcome_min_prob": 0.5})
    with pytest.raises(assemble_submission.AssembleError, match="caselib_file"):
        assemble_submission.check_config({"text_mode": OUTCOME, "outcome_min_prob": 0.5})
    assert assemble_submission.check_config({"text_mode": "caselib2", "caselib_file": "caselib.json",
                                             "outcome_min_prob": 0.0}).text_mode == "caselib2"


@pytest.mark.skipif(not LAWS_JSONL.is_file(), reason="provided laws.jsonl not on this machine")
def test_assemble_ships_the_outcome_casebook_and_refuses_one_without_outcome_sentences(tmp_path):
    config = {"text_mode": OUTCOME, "caselib_file": "caselib.json", "outcome_min_prob": 0.5}
    report = assemble_submission.assemble(tmp_path / "a", fake_model="echo-v1h", with_wheelhouse=False, config=config,
                                          caselib=OUTCOME_BOOK)
    out = Path(report["out"])
    assert (out / "caselib.json").read_bytes() == OUTCOME_BOOK.read_bytes()
    written = json.loads((out / "kw_config.json").read_text(encoding="utf-8"))
    assert (written["text_mode"], written["outcome_min_prob"]) == (OUTCOME, 0.5)
    assert any("결과 구절 46건 · P(Y) 문턱 0.5" in note for note in report["notes"])
    with pytest.raises(assemble_submission.AssembleError, match="결과 구절"):
        assemble_submission.assemble(tmp_path / "b", fake_model="echo-v1h", with_wheelhouse=False, config=config,
                                     caselib=SHIPPED_V2)
    with pytest.raises(assemble_submission.AssembleError, match="사례집"):                # a v1 casebook: version check
        assemble_submission.assemble(tmp_path / "c", fake_model="echo-v1h", with_wheelhouse=False, config=config,
                                     caselib=REPO / "submission_v1t" / "caselib_v1.json")


def _stand_in_model(folder):
    folder.mkdir(parents=True)
    for name in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json"):
        (folder / name).write_text("{}", encoding="utf-8")
    header = json.dumps({"__metadata__": {"format": "pt"}}).encode("utf-8")
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    return folder


@pytest.mark.skipif(not LAWS_JSONL.is_file(), reason="provided laws.jsonl not on this machine")
def test_pack_zip_reads_the_outcome_casebook_from_the_tree(tmp_path):
    model = _stand_in_model(tmp_path / "model")
    (tmp_path / "prompt.txt").write_text("시스템 프롬프트", encoding="utf-8")
    config = {"text_mode": OUTCOME, "caselib_file": "caselib.json", "outcome_min_prob": 0.5}
    report = assemble_submission.assemble(tmp_path / "sub", model_dir=model, prompt=tmp_path / "prompt.txt",
                                          with_wheelhouse=False, config=config, caselib=OUTCOME_BOOK,
                                          assets_json=_outcome_assets27(tmp_path))
    folder = Path(report["out"])

    def config_check():
        checked = pack_zip.Report("t")
        pack_zip.check_config(pack_zip.FolderTree(folder), checked, allow_fake=False)
        return checked
    checked = config_check()
    assert not [p for p in checked.problems if p.where in ("caselib.json", "assets.json")], checked.problems
    assert "사례집 caselib.json 47건, 결과 구절 46건 · P(Y) 문턱 0.5" in checked.notes["config"]
    (folder / "caselib.json").write_bytes(SHIPPED_V2.read_bytes())                 # a casebook without outcome sentences
    checked = config_check()
    assert any(p.where == "caselib.json" and "결과 구절" in p.message for p in checked.problems)
    (folder / "caselib.json").write_bytes((REPO / "submission_v1t" / "caselib_v1.json").read_bytes())   # version 1
    checked = config_check()
    assert any(p.where == "caselib.json" and "version" in p.message for p in checked.problems)
    data = json.loads(OUTCOME_BOOK.read_text(encoding="utf-8"))                   # an article the statute file lacks
    data["cases"][0]["article"] = data["cases"][0]["articles"][0] = "OSH-9999"
    (folder / "caselib.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    checked = config_check()
    assert any(p.where == "caselib.json" and "OSH-9999" in p.message for p in checked.problems)
    config_path = folder / "kw_config.json"                                         # a gate outside [0, 1]
    values = json.loads(config_path.read_text(encoding="utf-8"))
    config_path.write_text(json.dumps(dict(values, outcome_min_prob=1.5)), encoding="utf-8")
    (folder / "caselib.json").write_bytes(OUTCOME_BOOK.read_bytes())
    checked = config_check()
    assert any(p.where == "kw_config.json" and "outcome_min_prob" in p.message for p in checked.problems)


def test_declares_casebook_needs_one_data_entry_with_the_sha256():
    digest = "ab" * 32
    entry = {"kind": "data", "name": "사례집 (caselib.json)", "revision": f"sha256:{digest}"}
    assert assemble_submission.declares_casebook({"assets": [entry]}, "caselib.json", digest)
    assert not assemble_submission.declares_casebook({"assets": [entry]}, "caselib.json", "cd" * 32)       # another file
    assert not assemble_submission.declares_casebook({"assets": [entry, dict(entry)]}, "caselib.json", digest)   # two
    assert not assemble_submission.declares_casebook({"assets": [dict(entry, kind="library")]}, "caselib.json", digest)
    assert not assemble_submission.declares_casebook({"assets": [dict(entry, name="사례집")]}, "caselib.json", digest)
    for broken in (None, [], {}, {"assets": None}, {"assets": ["x"]}):
        assert not assemble_submission.declares_casebook(broken, "caselib.json", digest)


@pytest.mark.skipif(not LAWS_JSONL.is_file(), reason="provided laws.jsonl not on this machine")
def test_pack_zip_needs_assets_json_to_declare_the_shipped_outcome_casebook(tmp_path):
    """A caselib2_outcome ZIP whose assets.json does not name the shipped casebook by its sha256 fails pack_zip's config
    check (the 4B text variant's assets.json declares casebook v2; the template declares none; a casebook swapped after
    the build). caselib2 ZIPs are not asked for it."""
    model = _stand_in_model(tmp_path / "model")
    (tmp_path / "prompt.txt").write_text("시스템 프롬프트", encoding="utf-8")

    def build(name, config, caselib, assets_json):
        report = assemble_submission.assemble(tmp_path / name, model_dir=model, prompt=tmp_path / "prompt.txt",
                                              with_wheelhouse=False, config=config, caselib=caselib, assets_json=assets_json)
        return Path(report["out"])

    def declaration_problems(folder):
        checked = pack_zip.Report("t")
        pack_zip.check_config(pack_zip.FolderTree(folder), checked, allow_fake=False)
        return [p for p in checked.problems if p.where == "assets.json"]
    outcome = {"text_mode": OUTCOME, "caselib_file": "caselib.json", "outcome_min_prob": 0.5}
    folder = build("ok", outcome, OUTCOME_BOOK, _outcome_assets27(tmp_path))
    assert declaration_problems(folder) == []
    data = json.loads(OUTCOME_BOOK.read_text(encoding="utf-8"))
    (folder / "caselib.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")   # same cases, other bytes
    found = declaration_problems(folder)
    assert len(found) == 1 and "caselib.json" in found[0].message and "sha256" in found[0].message
    for name, assets_json in (("v1t2", REPO / "submission_v1t2" / "assets.json"), ("template", None)):
        assert declaration_problems(build(name, outcome, OUTCOME_BOOK, assets_json)), name
    plain = {"text_mode": "caselib2", "caselib_file": "caselib.json"}
    assert declaration_problems(build("caselib2", plain, SHIPPED_V2, None)) == []


def test_make_v1_config_derives_the_gated_outcome_variant():
    v1b = json.loads((REPO / "colab" / "v1" / "v1b.json").read_text(encoding="utf-8"))
    out = make_v1_config.derive(v1b, "v1b_clo", OUTCOME)
    normal = out["config"]["normal"]
    assert (normal["text_mode"], normal["caselib_file"], normal["outcome_min_prob"]) == (OUTCOME, "caselib.json", 0.5)
    assert out["caselib_src"] == "submission_v1t/caselib_v2_outcome.json" and (REPO / out["caselib_src"]).is_file()
    plain = make_v1_config.derive(v1b, "v1b_cl2x", "caselib2")                     # caselib2: unchanged, no gate
    assert "outcome_min_prob" not in plain["config"]["normal"] and plain["caselib_src"] == "submission_v1t/caselib_v2.json"


def test_assemble27_builds_the_gated_outcome_mode_and_declares_its_casebook():
    from big import assemble27
    if getattr(assemble27, "TEXT_MODE", "caselib2") != OUTCOME:
        # The 27B build switches to this mode only with the separate assemble27 change (README27, assets template and
        # big/assemble27.py together); until the owner decides to ship the mode, the build stays on caselib2.
        pytest.skip("big/assemble27.py still builds caselib2 (the outcome mode is opt-in for the 27B build)")
    thresholds ={code: 0.4 for code in ("fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting",
                                         "electrical_energy", "fire_explosion", "chemical_exposure", "other")}
    values = assemble27.kw_config(thresholds)
    assert (values["text_mode"], values["caselib_file"], values["outcome_min_prob"]) == (OUTCOME, "caselib.json", 0.5)
    assert assemble27.asm.check_config(values).outcome_min_prob == 0.5
    assert assemble27.CASELIB == OUTCOME_BOOK
    assemble27.check_casebook_declared(assemble27.ASSETS, assemble27.CASELIB)    # the template names this file by sha256
    with pytest.raises(assemble27.asm.AssembleError, match="caselib.json"):
        assemble27.check_casebook_declared(assemble27.ASSETS, SHIPPED_V2)
    assemble27.asm.check_assets(json.loads(assemble27.ASSETS.read_text(encoding="utf-8")))
    readme = assemble27.README.read_text(encoding="utf-8")
    assert "caselib2_outcome" in readme and "outcome_min_prob" in readme and "`caselib2`로" not in readme


# ----------------------------------------------------------------------------- real files (skipped when absent)

needs_real = pytest.mark.skipif(not ((FINAL27 / "raw_strict1.jsonl").is_file() and (ZIP27 / "kw_config.json").is_file()),
                                reason="27B bench200 outputs or the shipped config are not here")


def _rebuild(raw_name):
    """(finished lines, recorded P(Y) per photo) of a 27B bench200 run, as runner._write builds them."""
    from kw.rt import header
    from kw.rt.laws import LawIndex
    cfg = rtconfig.RuntimeConfig.load(ZIP27 / "kw_config.json")
    laws = LawIndex.load(ZIP27 / cfg.laws_file)
    raws = [json.loads(x) for x in (FINAL27 / raw_name).read_text(encoding="utf-8").splitlines() if x.strip()]
    shipped = [json.loads(x) for x in (FINAL27 / raw_name.replace("raw_", "submission_")).read_text(encoding="utf-8").splitlines()]
    ids = [line["image_id"] for line in shipped]
    thresholds = header.effective_thresholds(cfg)
    codes = {r["image_id"]: header.threshold_codes(r["header_probs"], thresholds, cfg.max_hazards) for r in raws}
    lines, _ = postprocess.finalize(ids, {r["image_id"]: r["text"] for r in raws}, cfg, laws, codes_by_id=codes)
    return lines, {r["image_id"]: r["header_probs"] for r in raws if r.get("header_probs")}


def _bytes(lines):
    return b"".join(postprocess.dump_line(line).encode("utf-8") + b"\n" for line in lines)


@needs_real
@pytest.mark.parametrize("run", ["strict1", "strict2"])
def test_caselib2_still_writes_the_shipped_bytes(run):
    lines, probs = _rebuild(f"raw_{run}.jsonl")
    shipped = (FINAL27 / f"submission_{run}.jsonl").read_bytes()
    for book_path in (SHIPPED_V2, OUTCOME_BOOK):               # the outcome casebook is neutral under caselib2
        book = textmode.load_casebook_for(textmode.CASELIB2, book_path)
        new, _ = textmode.apply(lines, textmode.CASELIB2, check=postprocess.line_problem, casebook=book, generic=GENERIC)
        assert _bytes(new) == shipped
    # caselib2_outcome with a casebook that has no outcome sentence writes the caselib2 lines too
    book = textmode.load_casebook_for(OUTCOME, SHIPPED_V2)
    new, _ = textmode.apply(lines, OUTCOME, check=postprocess.line_problem, casebook=book, generic=GENERIC, probs=probs,
                            outcome_min_prob=0.5)
    assert _bytes(new) == shipped


@needs_real
@pytest.mark.parametrize("run, gate, appended, gated", [
    ("strict1", 0.0, 143, 0), ("strict1", 0.5, 120, 23), ("strict2", 0.0, 144, 0), ("strict2", 0.5, 119, 25),
])
def test_outcome_mode_on_the_27b_bench200_output(run, gate, appended, gated):
    lines, probs = _rebuild(f"raw_{run}.jsonl")
    book = textmode.load_casebook_for(textmode.CASELIB2_OUTCOME, OUTCOME_BOOK)
    new, info = textmode.apply(lines, textmode.CASELIB2_OUTCOME, check=postprocess.line_problem, casebook=book,
                               generic=GENERIC, probs=probs, outcome_min_prob=gate)
    plain, _ = textmode.apply(lines, textmode.CASELIB2, check=postprocess.line_problem,
                              casebook=textmode.load_casebook_for(textmode.CASELIB2, SHIPPED_V2), generic=GENERIC)
    assert (info["evidence_appended"], info["skipped_below_min_prob"], info["skipped_no_prob"]) == (appended, gated, 0)
    assert info["lines_kept_on_error"] == 0 and info["skipped_over_limit"] == info["skipped_no_sentence_end"] == 0
    assert all(not postprocess.line_problem(line) for line in new)
    grown = 0
    for a, b in zip(new, plain):
        assert a["status"] == b["status"] and list(a["hazards"]) == list(b["hazards"])
        assert a.get("scene_evidence") == b.get("scene_evidence")
        for code, item in a["hazards"].items():
            old = b["hazards"][code]
            assert item["evidence"] == old["evidence"] or item["evidence"].startswith(old["evidence"] + " ")
            assert len(item["evidence"]) <= 240
            assert {k: v for k, v in item.items() if k != "evidence"} == {k: v for k, v in old.items() if k != "evidence"}
            if item["evidence"] != old["evidence"]:
                grown += 1
                assert gate == 0.0 or probs[a["image_id"]][code] >= gate
    assert grown == appended


@needs_real
@pytest.mark.skipif(not AUDIT_BOOK.is_file(), reason="the audit's casebook is not here")
@pytest.mark.parametrize("run", ["strict1", "strict2"])
def test_the_reworded_sentences_go_to_the_same_items_as_the_audit_casebook(run):
    """The 10 rewordings keep the match words and fit within 240 characters, so the gate figures measured on the audit
    casebook (outc27 verify/1_*) still describe the shipped one: same appended items, same summary, at either gate."""
    lines, probs = _rebuild(f"raw_{run}.jsonl")

    def appended(book_path, gate):
        book = textmode.load_casebook_for(OUTCOME, book_path)
        new, info = textmode.apply(lines, OUTCOME, check=postprocess.line_problem, casebook=book, generic=GENERIC,
                                   probs=probs, outcome_min_prob=gate)
        grown = {(a["image_id"], code) for a, b in zip(new, lines) for code in a["hazards"]
                 if a["hazards"][code]["evidence"] != b["hazards"][code]["evidence"]}
        return grown, info
    for gate in (0.0, 0.5):
        assert appended(OUTCOME_BOOK, gate) == appended(AUDIT_BOOK, gate)
