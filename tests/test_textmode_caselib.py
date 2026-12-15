"""Text mode caselib (지금_할_일.md 제출 갈래 2번): fixed prevention sentences from a casebook keyed by
(hazard code, first cited article). Only prevention and references of matched items change."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kw import kitcheck
from kw.paths import KIT_SAMPLE_INPUT, REPO
from kw.rt import textmode
from kw.rt.config import PREVENTION_MAX, RuntimeConfig

CASEBOOK = REPO / "submission_v1t" / "caselib_v1.json"
sys.path.insert(0, str(REPO / "tools"))
try:
    import assemble_submission                                  # noqa: E402
finally:
    sys.path.remove(str(REPO / "tools"))


def _risk(score=6):
    return {"likelihood": {"grade": "하", "score": 2}, "severity": {"grade": "대", "score": 3},
            "risk": {"grade": "낮음", "score": score}}


def _line(image_id, hazards):
    return {"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": hazards}


def _item(evidence, prevention, *ids):
    return {"evidence": evidence, "risk_level": _risk(), "prevention": prevention,
            "references": [{"kind": "law", "id": i} for i in ids]}


# ----------------------------------------------------------------------------- load_casebook

def test_shipped_casebook_loads_and_is_the_planning_file_verbatim():
    book = textmode.load_casebook(CASEBOOK)
    assert len(book) == 45
    assert all(0 < len(text) <= PREVENTION_MAX for text in book.values())
    planning = REPO.parent / "03_계획" / "사례집_v1.json"
    if planning.is_file():                                      # the repo copy must stay byte-identical
        assert planning.read_bytes() == CASEBOOK.read_bytes()


@pytest.mark.parametrize("case, message", [
    ({"code": "fall_height", "article": "제43조", "prevention": "x."}, "bad article"),
    ({"code": "Fall", "article": "OSH-43", "prevention": "x."}, "bad code"),
    ({"code": "fall_height", "article": "OSH-43", "prevention": ""}, "prevention"),
    ({"code": "fall_height", "article": "OSH-43", "prevention": " x."}, "prevention"),
    ({"code": "fall_height", "article": "OSH-43", "prevention": "x.\ny."}, "prevention"),
    ({"code": "fall_height", "article": "OSH-43", "prevention": "가" * (PREVENTION_MAX + 1)}, "prevention"),
])
def test_malformed_casebook_is_refused(case, message):
    with pytest.raises(ValueError, match=message):
        textmode.load_casebook({"cases": [case]})


def test_duplicate_and_empty_casebooks_are_refused():
    case = {"code": "fall_height", "article": "OSH-43", "prevention": "덮개를 고정한다."}
    with pytest.raises(ValueError, match="twice"):
        textmode.load_casebook({"cases": [case, dict(case)]})
    with pytest.raises(ValueError, match="no case list"):
        textmode.load_casebook({"cases": []})
    assert textmode.load_casebook({"cases": [dict(case, article="OSH-4-2")]}) == {("fall_height", "OSH-4-2"): "덮개를 고정한다."}


# ----------------------------------------------------------------------------- apply

BOOK = {("fall_height", "OSH-43"): "사례집 추락 문구.", ("slip_trip", "OSH-3"): "사례집 전도 문구."}


def test_matched_items_get_the_casebook_prevention_and_only_their_first_reference():
    lines = [
        _line("a", {"fall_height": _item("난간이 없다.", "난간을 설치한다.", "OSH-43", "OSH-42"),
                    "other": _item("기울었다.", "보강한다.", "OSH-52")}),
        _line("b", {"slip_trip": _item("자재가 널려 있다.", "정리한다.", "OSH-22")}),       # (slip_trip, OSH-22) not in BOOK
        {"schema_version": "1.0", "image_id": "c", "status": "no_visible_hazard", "hazards": {}, "scene_evidence": "벽이다."},
    ]
    before = copy.deepcopy(lines)
    out, summary = textmode.apply(lines, textmode.CASELIB, casebook=BOOK)
    assert lines == before                                           # input untouched
    a = out[0]["hazards"]
    assert a["fall_height"] == dict(before[0]["hazards"]["fall_height"], prevention="사례집 추락 문구.",
                                    references=[{"kind": "law", "id": "OSH-43"}])
    assert a["other"] == before[0]["hazards"]["other"]
    assert out[1] is lines[1] and out[2] is lines[2]
    assert list(out[0]) == list(before[0]) and list(a) == list(before[0]["hazards"])     # key order kept
    assert summary["items"] == 3 and summary["items_in_casebook"] == 1 and summary["items_changed"] == 1
    assert summary["references_trimmed"] == 1 and summary["lines_changed"] == 1
    assert "사례집에 있는 1개" in textmode.describe(summary)


def test_first_reference_decides_and_non_law_references_never_match():
    lines = [_line("a", {"fall_height": _item("e.", "p.", "OSH-42", "OSH-43")}),
             _line("b", {"fall_height": {"evidence": "e.", "risk_level": _risk(), "prevention": "p.",
                                         "references": [{"kind": "doc", "id": "OSH-43"}]}}),
             _line("c", {"fall_height": {"evidence": "e.", "risk_level": _risk(), "prevention": "p."}})]
    out, summary = textmode.apply(lines, textmode.CASELIB, casebook=BOOK)
    assert out == lines and summary["items_in_casebook"] == 0


def test_a_line_the_check_rejects_or_that_breaks_keeps_its_text():
    lines = [_line("a", {"fall_height": _item("e.", "p.", "OSH-43")}), _line("b", {"slip_trip": "not an object"})]
    out, summary = textmode.apply(lines, textmode.CASELIB, check=lambda line: "too long", casebook=BOOK)
    assert out == lines and summary["lines_kept_on_error"] == 2


def test_caselib_without_a_casebook_raises():
    with pytest.raises(ValueError, match="casebook"):
        textmode.apply([], textmode.CASELIB)
    with pytest.raises(ValueError, match="casebook"):
        textmode.apply([], textmode.CASELIB, casebook={})


# ----------------------------------------------------------------------------- assemble checks

def test_assemble_requires_caselib_file_with_the_mode_and_only_with_it():
    with pytest.raises(assemble_submission.AssembleError, match="caselib_file"):
        assemble_submission.check_config({"text_mode": textmode.CASELIB})
    with pytest.raises(assemble_submission.AssembleError, match="caselib_file"):
        assemble_submission.check_config({"text_mode": "normal", "caselib_file": "caselib.json"})
    cfg = assemble_submission.check_config({"text_mode": textmode.CASELIB, "caselib_file": "caselib.json"})
    assert cfg.caselib_file == "caselib.json" and RuntimeConfig().caselib_file == ""


def test_assemble_refuses_a_missing_or_bad_casebook(tmp_path):
    config = {"text_mode": textmode.CASELIB, "caselib_file": "caselib.json"}
    with pytest.raises(assemble_submission.AssembleError, match="--caselib"):
        assemble_submission.assemble(tmp_path / "a", fake_model="echo-v1h", with_wheelhouse=False, config=config)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"cases": [{"code": "fall_height", "article": "43", "prevention": "x."}]}), encoding="utf-8")
    with pytest.raises(assemble_submission.AssembleError, match="사례집"):
        assemble_submission.assemble(tmp_path / "b", fake_model="echo-v1h", with_wheelhouse=False, config=config, caselib=bad)
    with pytest.raises(assemble_submission.AssembleError, match="caselib_file"):
        assemble_submission.assemble(tmp_path / "c", fake_model="echo-v1h", with_wheelhouse=False,
                                     config=dict(config, caselib_file="/tmp/caselib.json"), caselib=CASEBOOK)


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
    return {l["image_id"]: l for l in lines}, proc.stdout, out / "submission.jsonl"


@needs_kit
def test_caselib_end_to_end(tmp_path):
    """The shipped casebook through main.py (forked child): matched items get the casebook prevention and their
    first reference only; evidence, codes, risk levels and no_visible_hazard lines are byte-identical."""
    thresholds = json.loads((REPO / "colab" / "v1" / "v1b.json").read_text(encoding="utf-8"))["config"]["normal"]["header_thresholds"]
    normal, _, _ = _run(_assemble(tmp_path, "normal", {"header_thresholds": thresholds}), tmp_path, "normal")
    sub = _assemble(tmp_path, "caselib", {"header_thresholds": thresholds, "text_mode": textmode.CASELIB,
                                          "caselib_file": "caselib.json"}, caselib=CASEBOOK)
    assert (sub / "caselib.json").read_bytes() == CASEBOOK.read_bytes()
    moded, stdout, _ = _run(sub, tmp_path, "caselib")
    book = textmode.load_casebook(CASEBOOK)
    matched = 0
    for image_id, line in moded.items():
        base = normal[image_id]
        assert line["status"] == base["status"] and list(line["hazards"]) == list(base["hazards"])
        if line["status"] != "hazard":
            assert line == base
        for code, item in line["hazards"].items():
            before = base["hazards"][code]
            assert item["evidence"] == before["evidence"] and item["risk_level"] == before["risk_level"]
            first = (before.get("references") or [{}])[0]
            text = book.get((code, first.get("id"))) if first.get("kind") == "law" else None
            if text is None:
                assert item == before
            else:
                matched += 1
                assert item == dict(before, prevention=text, references=[first])
    assert matched, "echo-v1h cited no casebook article; test is vacuous"
    assert f"문장 모드 {textmode.CASELIB}: 위험 항목" in stdout and "사례집: caselib.json 45건" in stdout


@needs_kit
def test_caselib_with_its_casebook_missing_at_run_time_writes_normal_lines(tmp_path):
    thresholds = {"fall_height": 0.3}
    _, _, normal_file = _run(_assemble(tmp_path, "normal", {"header_thresholds": thresholds}), tmp_path, "normal")
    sub = _assemble(tmp_path, "caselib", {"header_thresholds": thresholds, "text_mode": textmode.CASELIB,
                                          "caselib_file": "caselib.json"}, caselib=CASEBOOK)
    os.chmod(sub, 0o755)
    (sub / "caselib.json").unlink()
    _, stdout, moded_file = _run(sub, tmp_path, "caselib")
    assert moded_file.read_bytes() == normal_file.read_bytes()
    assert "사례집을 읽지 못했습니다" in stdout


# ----------------------------------------------------------------------------- review fixes (2026-11-29)

@pytest.mark.parametrize("bad", [
    {"cases": [{"code": "fall_height\n", "article": "OSH-43", "prevention": "x."}]},
    {"cases": [{"code": "fall_height", "article": "OSH-43\n", "prevention": "x."}]},
    {"cases": [{"code": "not_a_code", "article": "OSH-43", "prevention": "x."}]},
])
def test_load_casebook_matches_whole_codes_and_articles_only(bad):
    with pytest.raises(ValueError):
        textmode.load_casebook(bad)


def test_load_casebook_refuses_json_that_is_not_an_object():
    for parsed in ([1, 2], "cases", 3):
        with pytest.raises(ValueError, match="casebook"):
            textmode.load_casebook(parsed if not isinstance(parsed, str) else {"cases": parsed})
    with pytest.raises(ValueError, match="JSON object"):
        textmode.load_casebook([{"code": "fall_height"}])


@pytest.mark.parametrize("name", [" caselib.json", "caselib.json ", "kw_config.json", "laws.jsonl", "sub/caselib.json",
                                  "caselib.txt"])
def test_caselib_file_must_be_a_free_json_name_at_the_root(name):
    with pytest.raises(assemble_submission.AssembleError):
        assemble_submission.check_config({"text_mode": textmode.CASELIB, "caselib_file": name})


def test_assemble_refuses_casebook_articles_missing_from_the_statute_file(tmp_path):
    book = tmp_path / "book.json"
    book.write_text(json.dumps({"cases": [{"code": "fall_height", "article": "OSH-9999", "prevention": "x."}]}),
                    encoding="utf-8")
    with pytest.raises(assemble_submission.AssembleError, match="OSH-9999"):
        assemble_submission.assemble(tmp_path / "a", fake_model="echo-v1h", with_wheelhouse=False,
                                     config={"text_mode": textmode.CASELIB, "caselib_file": "caselib.json"}, caselib=book)


@pytest.mark.parametrize("name", ["Assets.json", "KW_CONFIG.json", "Laws.jsonl"])
def test_caselib_file_name_guard_is_case_insensitive(name):
    with pytest.raises(assemble_submission.AssembleError):
        assemble_submission.check_config({"text_mode": textmode.CASELIB, "caselib_file": name})


def test_casebook_articles_are_checked_against_the_index_the_runtime_uses(tmp_path):
    """Without laws_file the runtime uses the packaged default index, so an article outside it never matches."""
    from kw.rt.laws import LawIndex
    packaged = LawIndex.load(None)
    outside = next(f"OSH-{n}" for n in range(1, 700) if not packaged.exists(f"OSH-{n}"))
    book = tmp_path / "book.json"
    book.write_text(json.dumps({"cases": [{"code": "fall_height", "article": outside, "prevention": "x."}]}), encoding="utf-8")
    with pytest.raises(assemble_submission.AssembleError, match=outside):
        assemble_submission.assemble(tmp_path / "a", fake_model="echo-v1h", with_wheelhouse=False, caselib=book,
                                     config={"text_mode": textmode.CASELIB, "caselib_file": "caselib.json", "laws_file": ""})
