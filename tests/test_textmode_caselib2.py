"""Text mode caselib2 (사례집 v2, 03_계획/사례집_v2_규칙.md): cases keyed by id and chosen by the words of each
hazard item's evidence. Only prevention and references of a chosen text case change; the references become the
case's 1-2 articles. The shipped casebook is 03_계획/사례집_v2.json verbatim."""
import copy
import importlib.util
import json
import os
import subprocess
import sys

import pytest

from kw import kitcheck
from kw.paths import KIT_SAMPLE_INPUT, REPO
from kw.rt import postprocess, textmode
from kw.rt.laws import LawIndex

CASEBOOK = REPO / "submission_v1t" / "caselib_v2.json"
PLANNING = REPO.parent / "03_계획" / "사례집_v2.json"
REFERENCE = REPO.parent / "02_검증" / "사례집_v2_도구" / "select_v2.py"
GENERIC = tuple(postprocess.GENERIC_EVIDENCE.values())
sys.path.insert(0, str(REPO / "tools"))
try:
    import assemble_submission                                  # noqa: E402
finally:
    sys.path.remove(str(REPO / "tools"))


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


# ----------------------------------------------------------------------------- load_casebook2

def test_shipped_casebook_is_the_planning_file_and_loads():
    if PLANNING.is_file():
        assert CASEBOOK.read_bytes() == PLANNING.read_bytes()
    book = textmode.load_casebook2(CASEBOOK)
    assert book["n"] == 47 and set(book["by_code"]) <= set(postprocess.GENERIC_EVIDENCE)
    assert sum(case["keep"] for cases in book["by_code"].values() for case in cases) == 1
    assert textmode.casebook_size(book) == 47 and textmode.load_casebook_for(textmode.CASELIB2, CASEBOOK) == book


def test_every_casebook_article_is_in_the_shipped_statute_file():
    from kw.paths import LAWS_JSONL
    if not LAWS_JSONL.is_file():
        pytest.skip("provided laws.jsonl not on this machine")
    index = LawIndex.load(LAWS_JSONL)                 # the laws_file every v1 ZIP ships (assemble checks the same)
    assert [a for a in textmode.casebook_articles(textmode.load_casebook2(CASEBOOK)) if not index.exists(a)] == []


@pytest.mark.parametrize("bad", [
    {"id": "X 1"}, {"id": ""}, {"code": "falling"}, {"match": {}}, {"match": {"any": []}}, {"match": {"any": [""]}},
    {"match": {"any": ["a"], "none": ["b"]}}, {"match": {"all": [[]]}}, {"match": {"all": ["개구부"]}},
    {"action": "drop"}, {"articles": []}, {"articles": ["OSH-43", "OSH-43"]}, {"articles": ["OSH-43", "OSH-44", "OSH-45"]},
    {"article": "OSH-44"}, {"articles": ["43"], "article": "43"}, {"prevention": " 앞뒤 공백 "}, {"prevention": "두\n줄"},
    {"prevention": "가" * 481},
])
def test_malformed_casebook_is_refused(bad):
    with pytest.raises(ValueError):
        textmode.load_casebook2({"cases": [_case(**bad)]})


def test_repeated_id_and_empty_casebooks_are_refused_and_keep_cases_need_no_text():
    with pytest.raises(ValueError, match="id"):
        textmode.load_casebook2({"cases": [_case(), _case()]})
    with pytest.raises(ValueError, match="case list"):
        textmode.load_casebook2({"cases": []})
    with pytest.raises(ValueError):
        textmode.load_casebook2([_case()])
    keep = {"id": "K-1", "code": "other", "action": "keep", "match": {"any": ["뒤집"]}}
    book = textmode.load_casebook2({"cases": [keep, _case(articles=["OSH-43", "OSH-13"])]})
    assert book["articles"] == ("OSH-13", "OSH-43") and book["by_code"]["other"][0]["keep"]


# ----------------------------------------------------------------------------- the rule

def test_first_matching_case_wins_keep_and_generic_leave_the_item():
    book = textmode.load_casebook2({"cases": [
        _case(id="A", match={"any": ["사다리"], "not": ["사다리차"]}, articles=["OSH-24"], article="OSH-24", prevention="사다리 문장."),
        _case(id="B", match={"all": [["끝", "개구부"], ["난간"]]}, articles=["OSH-43", "OSH-13"], prevention="끝 문장."),
        {"id": "K", "code": "other", "action": "keep", "match": {"any": ["뒤집"]}},
        _case(id="C", code="other", match={"any": ["뒤집", "기울"]}, articles=["OSH-52"], article="OSH-52", prevention="기타 문장."),
    ]})
    generic = postprocess.GENERIC_EVIDENCE["fall_height"]
    lines = [
        _line("a", {"fall_height": _item("사다리 위에서 작업하고 개구부 난간이 없다.")}),     # A (first) wins over B
        _line("b", {"fall_height": _item("사다리차 옆 개구부 끝에 난간이 없다.")}),           # A excluded by not -> B
        _line("c", {"fall_height": _item("바닥이 젖어 있다.")}),                             # no case
        _line("d", {"other": _item("차량이 뒤집혀 기울어 있다.", "원래.", "OSH-52")}),         # keep rule first
        _line("e", {"fall_height": _item(generic)}),                                        # generic evidence
        {"schema_version": "1.0", "image_id": "f", "status": "no_visible_hazard", "hazards": {}, "scene_evidence": "x."},
    ]
    before = copy.deepcopy(lines)
    out, summary = textmode.apply(lines, textmode.CASELIB2, casebook=book, generic=GENERIC)
    assert lines == before
    assert out[0]["hazards"]["fall_height"]["prevention"] == "사다리 문장."
    assert out[0]["hazards"]["fall_height"]["references"] == [{"kind": "law", "id": "OSH-24"}]
    assert out[1]["hazards"]["fall_height"]["references"] == [{"kind": "law", "id": "OSH-43"}, {"kind": "law", "id": "OSH-13"}]
    assert out[2:] == lines[2:]
    for a, b in zip(lines, out):
        for code in a["hazards"]:
            assert b["hazards"][code]["evidence"] == a["hazards"][code]["evidence"]
            assert b["hazards"][code]["risk_level"] == a["hazards"][code]["risk_level"]
    assert (summary["items"], summary["items_changed"], summary["items_kept_no_case"], summary["items_kept_keep_rule"],
            summary["items_kept_generic"]) == (5, 2, 1, 1, 1)
    assert summary["by_case"] == {"A": 1, "B": 1, "K": 1}


def test_a_rejected_rewrite_keeps_the_line_and_no_casebook_raises():
    book = textmode.load_casebook2({"cases": [_case()]})
    lines = [_line("a", {"fall_height": _item("개구부가 열려 있다.")})]
    out, summary = textmode.apply(lines, textmode.CASELIB2, check=lambda line: "too long", casebook=book)
    assert out == lines and summary["lines_kept_on_error"] == 1
    with pytest.raises(ValueError, match="casebook"):
        textmode.apply(lines, textmode.CASELIB2)
    with pytest.raises(ValueError, match="casebook"):
        textmode.apply(lines, textmode.CASELIB2, casebook={("fall_height", "OSH-43"): "x."})


def _fold_lines():
    lines = []
    for k in (0, 1, 2):
        path = REPO / "data" / "expb" / "runs" / f"expB_v1h_v1c_f{k}" / "val_e3" / "output" / "submission.jsonl"
        if not path.is_file():
            pytest.skip("3-fold outputs of 실험 B are not on this machine")
        lines += [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return lines


def test_three_fold_outputs_match_the_reference_implementation():
    """The 문장 갈래 reference (select_v2.py) and the shipped mode give the same lines on the 1,045 3-fold outputs
    of the shipped 4B: 562 hazard items, 537 rewritten, 21 without a case, 4 under the keep rule (사례집_v2_점검.md)."""
    if not REFERENCE.is_file():
        pytest.skip("reference implementation not present")
    spec = importlib.util.spec_from_file_location("select_v2", REFERENCE)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    lines = _fold_lines()
    book = textmode.load_casebook2(CASEBOOK)
    out, summary = textmode.apply(lines, textmode.CASELIB2, check=postprocess.line_problem, casebook=book, generic=GENERIC)
    ref_out, ref_summary = ref.apply(lines, ref.load(str(CASEBOOK)), GENERIC, check=postprocess.line_problem)
    assert out == ref_out
    assert (summary["items"], summary["items_changed"], summary["items_kept_no_case"], summary["items_kept_keep_rule"],
            summary["lines_kept_on_error"]) == (562, 537, 21, 4, 0) == (ref_summary["items"], ref_summary["changed"],
                                                                       ref_summary["kept_no_case"], ref_summary["kept_keep_rule"], 0)
    for a, b in zip(lines, out):
        assert (a["status"], list(a.get("hazards") or {}), a.get("scene_evidence")) == (b["status"], list(b.get("hazards") or {}), b.get("scene_evidence"))
        if a["status"] != "hazard":
            assert a == b
        for code, item in a["hazards"].items():
            assert (b["hazards"][code]["evidence"], b["hazards"][code]["risk_level"]) == (item["evidence"], item["risk_level"])


# ----------------------------------------------------------------------------- assemble checks

def test_assemble_accepts_caselib_file_with_either_casebook_mode_only():
    cfg = assemble_submission.check_config({"text_mode": textmode.CASELIB2, "caselib_file": "caselib.json"})
    assert cfg.text_mode == textmode.CASELIB2
    with pytest.raises(assemble_submission.AssembleError, match="caselib_file"):
        assemble_submission.check_config({"text_mode": textmode.CASELIB2})
    with pytest.raises(assemble_submission.AssembleError, match="caselib_file"):
        assemble_submission.check_config({"text_mode": "augment", "caselib_file": "caselib.json"})


def test_assemble_refuses_a_v1_casebook_for_caselib2_and_the_reverse(tmp_path):
    v1 = REPO / "submission_v1t" / "caselib_v1.json"
    with pytest.raises(assemble_submission.AssembleError, match="사례집"):
        assemble_submission.assemble(tmp_path / "a", fake_model="echo-v1h", with_wheelhouse=False,
                                     config={"text_mode": textmode.CASELIB2, "caselib_file": "caselib.json"}, caselib=v1)
    with pytest.raises(assemble_submission.AssembleError, match="사례집"):
        assemble_submission.assemble(tmp_path / "b", fake_model="echo-v1h", with_wheelhouse=False,
                                     config={"text_mode": textmode.CASELIB, "caselib_file": "caselib.json"}, caselib=CASEBOOK)


# ----------------------------------------------------------------------------- through main.py

needs_kit = pytest.mark.skipif(not (KIT_SAMPLE_INPUT / "images").is_dir(), reason="kit sample photos not present")


def _assemble(tmp_path, name, config, caselib=None):
    out = tmp_path / f"sub_{name}"
    cmd = [sys.executable, "-B", str(REPO / "tools" / "assemble_submission.py"), "--out", str(out),
           "--fake-model", "echo-v1h", "--no-wheelhouse", "--config-json", json.dumps(config)]
    if caselib:
        cmd += ["--caselib", str(caselib)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out


def _run(sub, tmp_path, name):
    out = tmp_path / f"out_{name}"
    out.mkdir()
    env = {**os.environ, "HOME": str(tmp_path), "TMPDIR": str(tmp_path), "KWATER_SEED": "42", "PYTHONHASHSEED": "42"}
    proc = subprocess.run([sys.executable, "main.py", "--input-dir", str(KIT_SAMPLE_INPUT), "--output-dir", str(out)],
                          cwd=sub, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    kit = kitcheck.run_kit_script(KIT_SAMPLE_INPUT, out)
    assert kit.all_valid and kit.valid == 10, kit.stdout
    lines = [json.loads(l) for l in (out / "submission.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return {l["image_id"]: l for l in lines}, proc.stdout


@needs_kit
def test_caselib2_end_to_end_equals_the_mode_applied_to_the_normal_lines(tmp_path):
    """Through main.py the shipped casebook gives exactly textmode.apply(normal lines): every other field stays
    byte-identical, and the casebook file is shipped verbatim."""
    thresholds = json.loads((REPO / "colab" / "v1" / "v1b.json").read_text(encoding="utf-8"))["config"]["normal"]["header_thresholds"]
    normal, _ = _run(_assemble(tmp_path, "normal", {"header_thresholds": thresholds}), tmp_path, "normal")
    sub = _assemble(tmp_path, "caselib2", {"header_thresholds": thresholds, "text_mode": textmode.CASELIB2,
                                           "caselib_file": "caselib.json"}, caselib=CASEBOOK)
    assert (sub / "caselib.json").read_bytes() == CASEBOOK.read_bytes()
    moded, stdout = _run(sub, tmp_path, "caselib2")
    ids = sorted(normal)
    expected, _ = textmode.apply([normal[i] for i in ids], textmode.CASELIB2, check=postprocess.line_problem,
                                 casebook=textmode.load_casebook2(CASEBOOK), generic=GENERIC)
    assert [moded[i] for i in ids] == expected
    assert "사례집: caselib.json 47건 (caselib2)" in stdout and f"문장 모드 {textmode.CASELIB2}: 위험 항목" in stdout


def test_load_casebook_for_refuses_a_version_mix_up_by_name():
    v1 = REPO / "submission_v1t" / "caselib_v1.json"
    with pytest.raises(ValueError, match="version"):
        textmode.load_casebook_for(textmode.CASELIB2, v1)
    with pytest.raises(ValueError, match="version 2"):
        textmode.load_casebook_for(textmode.CASELIB, CASEBOOK)
    assert textmode.casebook_size(textmode.load_casebook_for(textmode.CASELIB, v1)) == 45
    with pytest.raises(ValueError):
        textmode.load_casebook_for("normal", CASEBOOK)

