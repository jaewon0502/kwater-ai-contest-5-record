"""Text mode caselib2_refs (12/06, J adapter): caselib2's case choice, but a chosen text case changes only the item's
references; the model's prevention, evidence and everything else stay byte-identical."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kw.paths import REPO
from kw.rt import postprocess, runner, textmode

CASEBOOK = REPO / "submission_v1t" / "caselib_v2_4.json"
GENERIC = tuple(postprocess.GENERIC_EVIDENCE.values())
J_RENDERS = Path("/private/tmp/claude-501/s/155010150911/scratchpad/render_j")


def _risk():
    return {"likelihood": {"grade": "하", "score": 2}, "severity": {"grade": "대", "score": 3},
            "risk": {"grade": "낮음", "score": 6}}


def _item(evidence, prevention="원래 예방수칙.", *ids):
    return {"evidence": evidence, "risk_level": _risk(), "prevention": prevention,
            "references": [{"kind": "law", "id": i} for i in ids or ("OSH-43",)]}


def _line(image_id, hazards):
    return {"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": hazards}


def _case(**over):
    case = {"id": "X-1", "code": "fall_height", "match": {"any": ["개구부"]}, "article": "OSH-43",
            "articles": ["OSH-43"], "prevention": "개구부에 난간을 설치한다."}
    case.update(over)
    return case


def _book():
    return textmode.load_casebook2({"cases": [
        _case(id="A", match={"any": ["사다리"], "not": ["사다리차"]}, articles=["OSH-24"], article="OSH-24", prevention="사다리 문장."),
        _case(id="B", match={"all": [["끝", "개구부"], ["난간"]]}, articles=["OSH-43", "OSH-13"], prevention="끝 문장."),
        {"id": "K", "code": "other", "action": "keep", "match": {"any": ["뒤집"]}},
        _case(id="C", code="other", match={"any": ["뒤집", "기울"]}, articles=["OSH-52"], article="OSH-52", prevention="기타 문장."),
    ]})


def _lines():
    generic = postprocess.GENERIC_EVIDENCE["fall_height"]
    return [
        _line("a", {"fall_height": _item("사다리 위에서 작업하고 개구부 난간이 없다.", "모델 예방수칙 a.", "OSH-3")}),
        _line("b", {"fall_height": _item("사다리차 옆 개구부 끝에 난간이 없다.", "모델 예방수칙 b.")}),
        _line("c", {"fall_height": _item("바닥이 젖어 있다.")}),
        _line("d", {"other": _item("차량이 뒤집혀 기울어 있다.", "원래.", "OSH-52")}),
        _line("e", {"fall_height": _item(generic)}),
        {"schema_version": "1.0", "image_id": "f", "status": "no_visible_hazard", "hazards": {}, "scene_evidence": "x."},
    ]


def test_only_references_change_and_the_choice_is_caselib2s():
    book, lines = _book(), _lines()
    before = copy.deepcopy(lines)
    out, summary = textmode.apply(lines, textmode.CASELIB2_REFS, casebook=book, generic=GENERIC)
    full, full_summary = textmode.apply(lines, textmode.CASELIB2, casebook=book, generic=GENERIC)
    assert lines == before
    assert out[0]["hazards"]["fall_height"]["prevention"] == "모델 예방수칙 a."
    assert out[0]["hazards"]["fall_height"]["references"] == [{"kind": "law", "id": "OSH-24"}]
    assert out[1]["hazards"]["fall_height"]["prevention"] == "모델 예방수칙 b."
    assert out[1]["hazards"]["fall_height"]["references"] == [{"kind": "law", "id": "OSH-43"}, {"kind": "law", "id": "OSH-13"}]
    assert out[2:] == lines[2:]
    # every item: references are caselib2's, every other field is the input's
    for a, b, c in zip(lines, out, full):
        assert set(b) == set(a) and all(b[k] == a[k] for k in a if k != "hazards")
        for code, item in a.get("hazards", {}).items():
            assert b["hazards"][code]["references"] == c["hazards"][code]["references"]
            assert {k: v for k, v in b["hazards"][code].items() if k != "references"} == \
                   {k: v for k, v in item.items() if k != "references"}
    keys = ("items", "items_changed", "items_kept_no_case", "items_kept_keep_rule", "items_kept_generic", "by_case")
    assert [summary[k] for k in keys] == [full_summary[k] for k in keys]
    assert summary["mode"] == textmode.CASELIB2_REFS and "evidence_appended" not in summary
    assert "출처를 사례의 조문으로 바꾼 항목 2개" in textmode.describe(summary)


def test_same_references_count_as_unchanged_and_a_rejected_line_is_kept():
    book = textmode.load_casebook2({"cases": [_case()]})
    same = [_line("a", {"fall_height": _item("개구부가 열려 있다.", "모델.", "OSH-43")})]
    out, summary = textmode.apply(same, textmode.CASELIB2_REFS, casebook=book)
    assert out == same and summary["items_changed"] == 0 and summary["lines_changed"] == 0
    other = [_line("a", {"fall_height": _item("개구부가 열려 있다.", "모델.", "OSH-3")})]
    out, summary = textmode.apply(other, textmode.CASELIB2_REFS, check=lambda line: "too long", casebook=book)
    assert out == other and summary["lines_kept_on_error"] == 1
    with pytest.raises(ValueError, match="casebook"):
        textmode.apply(other, textmode.CASELIB2_REFS)


def test_a_malformed_item_keeps_its_line():
    book = textmode.load_casebook2({"cases": [_case()]})
    bad = [_line("a", {"fall_height": {"evidence": "개구부가 열려 있다.", "risk_level": _risk(), "prevention": 3}})]
    out, summary = textmode.apply(bad, textmode.CASELIB2_REFS, casebook=book)
    assert out == bad and summary["lines_kept_on_error"] == 1


def test_mode_is_registered_as_a_version_2_casebook_mode():
    assert textmode.CASELIB2_REFS in textmode.MODES
    assert textmode.CASELIB2_REFS in textmode.CASEBOOK_MODES and textmode.CASELIB2_REFS in textmode.CASEBOOK2_MODES
    book = textmode.load_casebook_for(textmode.CASELIB2_REFS, CASEBOOK)
    assert book == textmode.load_casebook_for(textmode.CASELIB2, CASEBOOK)
    with pytest.raises(ValueError, match="version"):
        textmode.load_casebook_for(textmode.CASELIB2_REFS, REPO / "submission_v1t" / "caselib_v1.json")


def test_runner_loads_the_casebook_and_applies_the_mode(tmp_path):
    (tmp_path / "caselib.json").write_bytes(CASEBOOK.read_bytes())
    cfg = SimpleNamespace(text_mode=textmode.CASELIB2_REFS, caselib_file="caselib.json")
    run = SimpleNamespace(cfg=cfg, root=str(tmp_path), casebook=None)
    runner._load_casebook(run)
    assert run.casebook == textmode.load_casebook_for(textmode.CASELIB2_REFS, CASEBOOK)
    lines = _lines()
    got = runner._apply_text_mode(cfg, lines, casebook=run.casebook)
    expected, _ = textmode.apply(lines, textmode.CASELIB2_REFS, casebook=run.casebook, generic=GENERIC)
    assert got == expected
    # a missing casebook: the runner writes the normal lines
    assert runner._apply_text_mode(cfg, lines, casebook=None) == lines


def test_j_renders_get_caselib2_references_and_their_own_prevention():
    """On the J adapter's 3-fold renders (B200 analysis, 12/06) the mode equals: normal lines with the references of
    the caselib2_outcome render (same v2.4 casebook, same choice)."""
    if not (J_RENDERS / "f0" / "normal.jsonl").is_file():
        pytest.skip("J renders of the B200 analysis are not on this machine")
    book = textmode.load_casebook_for(textmode.CASELIB2_REFS, CASEBOOK)
    total = changed = 0
    for fold in ("f0", "f1", "f2"):
        normal = [json.loads(l) for l in (J_RENDERS / fold / "normal.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        outc = [json.loads(l) for l in (J_RENDERS / fold / "caselib2_outcome.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        out, summary = textmode.apply(normal, textmode.CASELIB2_REFS, check=postprocess.line_problem, casebook=book,
                                      generic=GENERIC)
        assert summary["lines_kept_on_error"] == 0
        for a, b, c in zip(normal, out, outc):
            for code, item in a.get("hazards", {}).items():
                total += 1
                assert b["hazards"][code]["prevention"] == item["prevention"]
                assert b["hazards"][code]["evidence"] == item["evidence"]
                assert b["hazards"][code].get("references") == c["hazards"][code].get("references")
                changed += b["hazards"][code].get("references") != item.get("references")
    assert total > 900 and changed > 400
