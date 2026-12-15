"""Regression tests for the defects an independent verifier reproduced in kw.rt.postprocess, kw.rt.laws,
kw.rt.header and kw.formatcheck (2026-11-28). One test (or a few) per issue id; each fails on the code
before the fix.

    .venv/bin/python -m pytest tests/test_postprocess_regressions.py -q
"""
import json
import os
import subprocess
import sys

import pytest

from kw import formatcheck, kitcheck
from kw.paths import BASELINE_DIR, DATA, LAWS_JSONL, REPO
from kw.rt import header
from kw.rt import postprocess as pp
from kw.rt.codes import MAJOR_CODES
from kw.rt.config import RuntimeConfig
from kw.rt.laws import LawIndex, find_refs, normalise_ref

ID = "0123456789abcdef0123456789abcdef"
A = {"code": "fall_height", "evidence": "작업자가 난간 없는 단부에 서 있다.", "prevention": "단부에 안전난간을 설치한다.",
     "likelihood_score": 4, "severity_score": 3}
B = {"code": "slip_trip", "evidence": "통로 바닥에 호스가 엉켜 있다.", "prevention": "호스를 정리해 통로를 확보한다.",
     "likelihood_score": 3, "severity_score": 2}
C = {"code": "other", "evidence": "거푸집 자재가 기울어 있다.", "prevention": "자재를 눕혀 쌓고 고정한다.",
     "likelihood_score": 3, "severity_score": 2}


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def codes(raw, cfg=None, override=None, laws=None):
    return list(pp.to_line(ID, raw, cfg, laws, override)[0]["hazards"])


@pytest.fixture(scope="module")
def laws():
    if not LAWS_JSONL.is_file():
        pytest.skip("법령 파일(kwater-baseline/assets/laws.jsonl)이 없습니다")
    return LawIndex.load(LAWS_JSONL)


# ---------------------------------------------------------------- PP-ECHO-01

PROMPTS = [REPO / "prompts" / f"system_prompt_{name}.txt" for name in ("v1", "v1c", "v1_h", "v1c_h", "v1_all11")]
PROMPTS.append(BASELINE_DIR / "system_prompt.txt")


@pytest.mark.parametrize("prompt", PROMPTS, ids=lambda path: path.name)
@pytest.mark.parametrize("separator", ["\n", " ", ""], ids=["newline", "space", "nothing"])
def test_echo_01_prompt_example_before_the_answer(prompt, separator, laws):
    if not prompt.is_file():
        pytest.skip(f"{prompt} 이 없습니다")
    example = next(line for line in prompt.read_text(encoding="utf-8").splitlines() if line.startswith('{"scene_state"'))
    body = example + separator + compact({"scene_state": "hazard", "hazards": [B], "scene_note": "통로"})
    for raw in (body, header.build_header(["slip_trip"]) + body):
        line, info = pp.to_line(ID, raw, None, laws)
        assert list(line["hazards"]) == ["slip_trip"] and not info["fell_back"]
        assert line["hazards"]["slip_trip"]["evidence"] == B["evidence"]
        assert line["hazards"]["slip_trip"]["prevention"] == B["prevention"]


def test_echo_01_choice_between_several_objects(laws):
    answer = compact({"scene_state": "hazard", "hazards": [A, B]})
    # a whole answer beats a bare item or a code list written before it, whatever their order
    assert codes('<think>{"code": "other"} 는 아니다.</think>\n' + answer, laws=laws) == ["fall_height", "slip_trip"]
    assert codes("분석 결과 {fall_height, other}\n" + answer, laws=laws) == ["fall_height", "slip_trip"]
    # two whole answers: the later one is the model's last word
    draft = compact({"scene_state": "hazard", "hazards": [C]})
    assert codes(draft + "\n수정:\n" + answer, laws=laws) == ["fall_height", "slip_trip"]
    # bare items written one per line are one answer
    assert codes(compact(A) + "\n" + compact(B), laws=laws) == ["fall_height", "slip_trip"]
    # the clean single-object path is untouched
    line, info = pp.to_line(ID, answer, None, laws)
    assert info["parse"] == "clean" and list(line["hazards"]) == ["fall_height", "slip_trip"]


# ---------------------------------------------------------------- PP-BRACE-02

def test_brace_02_item_without_closing_brace_keeps_the_later_items(laws):
    text = compact({"scene_state": "hazard", "hazards": [A, B, C]}).replace("},{", ",{", 1)
    line, info = pp.to_line(ID, text, None, laws)
    assert list(line["hazards"]) == ["fall_height", "slip_trip", "other"] and info["parse"] == "repaired"
    assert line["hazards"]["slip_trip"]["evidence"] == B["evidence"]


def test_brace_02_on_every_training_target_with_two_items_or_more(laws):
    path = DATA / "train_fmt" / "c6_v1c" / "train.jsonl"
    if not path.is_file():
        pytest.skip(f"{path} 이 없습니다 (python -m kw.convert build --format c6 --prompt v1c)")
    rows = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines() if row.strip()]
    damaged = [row for row in rows if "},{" in row["target"]]
    assert len(damaged) > 150                         # measured: 184 photos with two or more items
    for row in damaged:
        assert codes(row["target"].replace("},{", ",{", 1), laws=laws) == row["codes"], row["sample_id"]


# ---------------------------------------------------------------- PP-STORM-03

@pytest.mark.parametrize("storm", [",{" * 45, ",[" * 45, "," + "{" * 45, ',{"code":' * 45, ',{"a":[' * 60, "[" * 300],
                         ids=["comma_brace", "comma_bracket", "braces", "code_keys", "nested", "brackets"])
def test_storm_03_runaway_openers_keep_the_items(storm, laws):
    text = compact({"scene_state": "hazard", "hazards": [A, B, C]})[:-2] + storm
    line, info = pp.to_line(ID, text, None, laws)
    assert list(line["hazards"]) == ["fall_height", "slip_trip", "other"], info["parse"]
    assert pp.line_problem(line) == ""


# ---------------------------------------------------------------- PP-PAIRS-04

@pytest.mark.parametrize("make", [lambda p: list(p.items()), lambda p: sorted(p.items(), key=lambda kv: -kv[1]),
                                  lambda p: [(code, value > 0.5) for code, value in p.items()], lambda p: [0, 1]],
                         ids=["items", "sorted_items", "bool_pairs", "indices"])
def test_pairs_04_override_that_names_no_code_is_refused(make, laws):
    probs = {"fall_height": 0.91, "slip_trip": 0.04, "other": 0.02}
    line, info = pp.to_line(ID, compact({"scene_state": "hazard", "hazards": [A]}), None, laws, make(probs))
    assert list(line["hazards"]) == ["fall_height"] and info["override_ignored"] and info["code_source"] == "body"


def test_pairs_04_accepted_shapes_still_work(laws):
    raw = compact({"scene_state": "hazard", "hazards": [A]})
    assert codes(raw, override=["slip_trip"], laws=laws) == ["slip_trip"]
    assert codes(raw, override=[], laws=laws) == []
    assert codes(raw, override={"slip_trip": True, "other": False}, laws=laws) == ["slip_trip"]
    line, info = pp.to_line(ID, raw, None, laws, ["slip_trip", 3, None])          # usable entries win; the rest is dropped
    assert list(line["hazards"]) == ["slip_trip"] and not info["override_ignored"]
    assert [reason for reason, _ in info["dropped"]] == ["unknown_code", "unknown_code", "not_in_override"]


# ---------------------------------------------------------------- LAWS-BUCHIK-05 (and the other citation readings)

@pytest.mark.parametrize("cited", ["부칙 제2조", "부칙 제3조(경과조치)", "산업안전보건기준에 관한 규칙 부칙 제2조", "OSH-43-100", "OSH-1e2",
                                   "제43조의0", "제43조의100", "근로기준법 제50조", "화재의 예방 및 안전관리에 관한 법률 제17조",
                                   "예산 43조원", "2인 1조로 작업"])
def test_laws_05_citation_that_is_not_an_article_of_the_rule(cited, laws):
    assert normalise_ref(cited) is None and find_refs(cited) == []
    raw = {"scene_state": "hazard", "hazards": [dict(A, references=[cited])]}
    line, info = pp.to_line(ID, raw, {"max_refs": 3}, laws)
    assert info["n_refs_dropped"] == 1 and info["n_refs_default"] == 1           # the citation is dropped, defaults are used
    assert [r["id"] for r in line["hazards"]["fall_height"]["references"]] == laws.default_refs("fall_height", 3)


def test_laws_05_rule_articles_are_still_read(laws):
    assert [normalise_ref(s) for s in ("OSH-43", "osh 43", "제43조", "제4조의2", "43", "OSH-43.", "제43조에 따라")] == \
        ["OSH-43", "OSH-43", "OSH-43", "OSH-4-2", "OSH-43", "OSH-43", "OSH-43"]
    assert find_refs("산업안전보건기준에 관한 규칙 제3조(전도의 방지), 제4조(작업장의 청결)") == ["OSH-3", "OSH-4"]
    assert find_refs("규칙 제43조, 부칙 제2조") == ["OSH-43"]
    assert find_refs("산업안전보건법 제38조, 산업안전보건기준에 관한 규칙 제42조") == ["OSH-42"]
    assert len(laws) == 669


# ---------------------------------------------------------------- PP-FWCOLON-06

def test_fwcolon_06_full_width_colon_in_the_body(laws):
    text = compact({"scene_state": "hazard", "hazards": [A], "scene_note": "현장"})
    for damaged in (text.replace('"code":', '"code"：'), text.replace('":', '"：')):
        line, info = pp.to_line(ID, damaged, None, laws)
        assert list(line["hazards"]) == ["fall_height"] and line["hazards"]["fall_height"]["evidence"] == A["evidence"]
    # the pattern salvage reads it too
    assert codes("code： fall_height\nevidence： 단부에 난간이 없다", laws=laws) == ["fall_height"]


# ---------------------------------------------------------------- PRIOR-KEYED-NEG-07

@pytest.mark.parametrize("raw", [
    {code: code == "slip_trip" for code in MAJOR_CODES},
    compact({code: "Y" if code == "slip_trip" else "N" for code in MAJOR_CODES}),
    {"scene_state": "hazard", "hazards": {"fall_height": None, "slip_trip": True, "other": 0}},
    {"scene_state": "hazard", "hazards": [{"fall_height": "no", "slip_trip": "yes"}]},
], ids=["bool_map", "yn_text", "null_and_zero", "keyed_in_list"])
def test_keyed_neg_07_explicit_negatives_are_not_hazards(raw, laws):
    line, _ = pp.to_line(ID, raw, None, laws)
    assert list(line["hazards"]) == ["slip_trip"]
    assert line["hazards"]["slip_trip"]["evidence"] == pp.GENERIC_EVIDENCE["slip_trip"]     # "Y" is not a sentence


def test_keyed_neg_07_all_negative_is_a_clear_line(laws):
    line, info = pp.to_line(ID, {"scene_state": "no_visible_hazard", "hazards": {c: False for c in MAJOR_CODES},
                                 "scene_note": "정리된 통로이다."}, None, laws)
    assert line["status"] == "no_visible_hazard" and line["scene_evidence"] == "정리된 통로이다." and not info["fell_back"]


# ---------------------------------------------------------------- PRIOR-NUMPY-08

def test_numpy_08_numpy_decisions_are_used(laws):
    np = pytest.importorskip("numpy")
    raw = compact({"scene_state": "hazard", "hazards": [A, B]})
    probs = np.array([0.1, 0.9])
    for override in (dict(zip(["fall_height", "slip_trip"], probs > 0.5)), np.array(["slip_trip"])):
        line, info = pp.to_line(ID, raw, None, laws, override)
        assert list(line["hazards"]) == ["slip_trip"] and info["code_source"] == "override" and not info["override_ignored"]
    line, info = pp.to_line(ID, raw, None, laws, probs > 0.5)                 # a bare mask names no code
    assert info["override_ignored"] and list(line["hazards"]) == ["fall_height", "slip_trip"]


# ---------------------------------------------------------------- PRIOR-HEADER-09

def test_header_09_cut_header_keeps_its_y_lines(laws):
    lines = header.build_header(["slip_trip"]).splitlines(keepends=True)
    for kept in range(1, 8):
        line, info = pp.to_line(ID, "".join(lines[:kept]), None, laws)
        want = ["slip_trip"] if kept >= 2 else []
        assert list(line["hazards"]) == want and not info["header_found"], kept
        assert info["header_partial"] == bool(want) and info["parse"] == ("header_partial" if want else "failed"), kept
    lines_, summary = pp.finalize([ID], {ID: "".join(lines[:4])}, None, laws)
    assert summary["n_header_partial"] == 1 and summary["n_header_used"] == 0 and summary["n_filled_from_header"] == 1
    # with a JSON body the contract stands: an incomplete header leaves the decision to the body
    assert codes("".join(lines[:4]) + compact({"scene_state": "hazard", "hazards": [A]}), laws=laws) == ["fall_height"]


def test_header_09_prompt_sentence_is_not_a_header_line(laws):
    prompt = REPO / "prompts" / "system_prompt_v1c_h.txt"
    sentence = next(line for line in prompt.read_text(encoding="utf-8").splitlines() if "`fall_height: N`" in line)
    raw = sentence + "\n" + header.build_header(["fall_height"]) + compact({"scene_state": "hazard", "hazards": [A]})
    line, info = pp.to_line(ID, raw, None, laws)
    assert list(line["hazards"]) == ["fall_height"] and info["code_source"] == "header"
    # what the header reader keeps accepting
    clean = header.build_header(["slip_trip"])
    for text in (clean.replace("\n", " "), "".join(f"1. **{x.split(': ')[0]}**: {x.split(': ')[1]}\n" for x in clean.splitlines()),
                 "".join(f'- "{x.split(": ")[0]}": "{x.split(": ")[1]}",\n' for x in clean.splitlines())):
        assert header.parse_header(text)[0] == {code: code == "slip_trip" for code in MAJOR_CODES}


# ---------------------------------------------------------------- PRIOR-GATE-10

def _folder(tmp_path, ids, lines):
    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    pp.write_submission(out, lines)
    return inp, out


def _good(laws, *ids):
    return [pp.to_line(i, compact({"scene_state": "hazard", "hazards": [A]}), None, laws)[0] for i in ids]


def test_gate_10_repeated_manifest_id_agrees_with_the_kit(laws, tmp_path):
    a, b = "a" * 32, "b" * 32
    inp, out = _folder(tmp_path, [a, b, a], _good(laws, a, b))
    report = formatcheck.check(inp, out)
    assert (report.kit.valid, report.kit.total) == (3, 3) and report.port_valid == 3
    assert report.ok and [w.kind for w in report.warnings] == ["duplicate_manifest_id"]


def test_gate_10_article_not_in_force_fails_the_gate(laws, tmp_path):
    a, b = "a" * 32, "b" * 32
    lines = _good(laws, a, b)
    lines[0]["hazards"]["fall_height"]["references"] = [{"kind": "law", "id": "OSH-208"}]
    inp, out = _folder(tmp_path, [a, b], lines)
    report = formatcheck.check(inp, out)
    assert report.kit.all_valid and not report.ok and [e.kind for e in report.extra_errors] == ["inactive_law"]


@pytest.mark.parametrize("broken", ["manifest", "laws"])
def test_gate_10_unreadable_input_exits_2(broken, laws, tmp_path):
    a = "a" * 32
    inp, out = _folder(tmp_path, [a], _good(laws, a))
    extra = []
    if broken == "manifest":
        with open(inp / "manifest.jsonl", "a", encoding="utf-8") as handle:
            handle.write("[1]\n")
    else:
        (tmp_path / "laws.jsonl").write_text('[1, 2]\n{"article": "제43조", "record_type": "article", "status": "active"}\n',
                                             encoding="utf-8")
        extra = ["--laws", str(tmp_path / "laws.jsonl")]
    proc = subprocess.run([sys.executable, "-m", "kw.formatcheck", "--input-dir", str(inp), "--output-dir", str(out), *extra],
                          capture_output=True, text=True, cwd=REPO)
    assert proc.returncode == 2 and "Traceback" not in proc.stderr and "점검을 실행하지 못했습니다" in proc.stderr


def test_gate_10_json_report_is_refused_inside_the_output_folder_by_identity(laws, tmp_path):
    a = "a" * 32
    inp, out = _folder(tmp_path, [a], _good(laws, a))
    (tmp_path / "link").symlink_to(out, target_is_directory=True)
    for target in (tmp_path / "link" / "report.json", out, tmp_path / "OUT" / "report.json"):
        if target.parent.name == "OUT" and not target.parent.exists():
            continue                                  # a case-sensitive volume: OUT is another folder
        assert formatcheck.main(["--input-dir", str(inp), "--output-dir", str(out), "--json", str(target)]) == 2
    assert sorted(os.listdir(out)) == ["submission.jsonl"]


# ---------------------------------------------------------------- PRIOR-LOW-BUNDLE-11

@pytest.mark.parametrize("value,on", [("false", False), ("0", False), ("no", False), ("", False), ([], False), (None, False),
                                      ("true", True), ("1", True), (True, True), (1, True)])
def test_bundle_11_rare_switch_read_from_text(value, on):
    assert pp.include_rare_codes({"include_rare_codes": value}) is on
    assert header.header_codes({"include_rare_codes": value}) == (header.header_codes({"include_rare_codes": True}) if on else MAJOR_CODES)


@pytest.mark.parametrize("override", ["fall_height,slip_trip", ["fall_height,slip_trip"], [0, 1]], ids=["csv", "csv_in_list", "indices"])
def test_bundle_11_override_without_a_code_is_flagged(override, laws):
    line, info = pp.to_line(ID, compact({"scene_state": "hazard", "hazards": [A, B]}), None, laws, override)
    assert info["override_ignored"] and list(line["hazards"]) == ["fall_height", "slip_trip"]


def test_bundle_11_codes_by_id_that_is_not_a_mapping_is_counted(laws):
    ids = ["a" * 32, "b" * 32]
    lines, summary = pp.finalize(ids, {i: compact({"scene_state": "hazard", "hazards": [A]}) for i in ids}, None, laws,
                                 [["slip_trip"], ["slip_trip"]])
    assert [list(line["hazards"]) for line in lines] == [["fall_height"], ["fall_height"]]
    assert summary["n_override_ignored"] == 2 and summary["n_override_used"] == 0


@pytest.mark.parametrize("code", ["fall_height.", "fall_height (높이차 추락)", "fall_height: 추락", "1. fall_height", "<fall_height>",
                                  "fall_height​", "﻿fall_height", "ｆａｌｌ＿ｈｅｉｇｈｔ", "Fall Height"])
def test_bundle_11_decorated_code_value(code, laws):
    assert codes(compact({"scene_state": "hazard", "hazards": [dict(A, code=code)]}), laws=laws) == ["fall_height"]


@pytest.mark.parametrize("code", ["fall_height_risk", "fall_height/slip_trip", "fall", "electric_shock"])
def test_bundle_11_value_that_names_no_single_code(code, laws):
    assert codes(compact({"scene_state": "hazard", "hazards": [dict(A, code=code), B]}), laws=laws) == ["slip_trip"]


def test_bundle_11_items_with_their_own_code_under_other_keys(laws):
    for hazards in ({"0": A, "1": B}, {"items": [A, B]}, [{"hazard": A}, {"hazard": B}]):
        assert codes(compact({"scene_state": "hazard", "hazards": hazards}), laws=laws) == ["fall_height", "slip_trip"]


@pytest.mark.parametrize("limit", [0, 1, 2])
def test_bundle_11_max_refs_caps_cited_references(limit, laws):
    raw = {"scene_state": "hazard", "hazards": [dict(A, references=["OSH-43", "OSH-42", "OSH-44"])]}
    line, _ = pp.to_line(ID, raw, {"max_refs": limit}, laws)
    assert [r["id"] for r in line["hazards"]["fall_height"].get("references", [])] == ["OSH-43", "OSH-42", "OSH-44"][:limit]


@pytest.mark.parametrize("text,want", [("!" * 250 + " 작업자가 단부에 서 있다.", "작업자가 단부에 서 있다."),
                                       ("́" * 300 + "가", "가"), ("- " * 200 + "실제 근거 문장이다.", "실제 근거 문장이다."),
                                       ("!" * 300, "")])
def test_bundle_11_clipped_text_keeps_words(text, want):
    assert pp.clean_text(text, 240)[0] == want


def test_bundle_11_build_header_reads_a_bool_mapping():
    assert header.build_header({"fall_height": False, "slip_trip": True}) == header.build_header(["slip_trip"])
    with pytest.raises(ValueError):
        header.build_header({"slip_trip": 0.9})


def test_bundle_11_finalize_never_raises():
    class Outputs:
        def get(self, key):
            return None

        def __iter__(self):
            raise RuntimeError("backing store gone")

    lines, summary = pp.finalize([ID], Outputs())
    assert len(lines) == 1 and summary["n_unused_raw"] == 0


@pytest.mark.parametrize("state", ["folder", "read_only"])
def test_bundle_11_write_submission_replaces_what_is_in_the_way(state, laws, tmp_path):
    out = tmp_path / "out"
    target = out / "submission.jsonl"
    if state == "folder":
        (target / "inner").mkdir(parents=True)
    else:
        out.mkdir()
        target.write_text("old\n", encoding="utf-8")
        target.chmod(0o444)
    lines = _good(laws, ID)
    pp.write_submission(out, lines)
    assert sorted(os.listdir(out)) == ["submission.jsonl"] and json.loads(target.read_text(encoding="utf-8")) == lines[0]


def test_bundle_11_cli_uses_the_row_with_an_answer(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "manifest.jsonl").write_text(json.dumps({"image_id": ID}) + "\n", encoding="utf-8")
    rows = [{"image_id": ID, "text": None}, {"image_id": ID, "text": compact({"scene_state": "hazard", "hazards": [A]})},
            {"image_id": ID, "text": compact({"scene_state": "hazard", "hazards": [B]})}]
    (tmp_path / "raw.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert pp.main(["--input-dir", str(tmp_path / "in"), "--raw", str(tmp_path / "raw.jsonl"), "--output-dir", str(tmp_path / "out")]) == 0
    assert list(json.loads((tmp_path / "out" / "submission.jsonl").read_text(encoding="utf-8"))["hazards"]) == ["fall_height"]


def test_bundle_11_whole_corpus_still_passes_the_organiser_script(laws, tmp_path):
    """Every shape touched by the fixes, through finalize, judged by the organiser's own script."""
    ids, raws = [], {}
    shapes = [compact({"scene_state": "hazard", "hazards": [A, B, C]}).replace("},{", ",{", 1),
              compact({"scene_state": "hazard", "hazards": [A, B, C]})[:-2] + ",[" * 45,
              compact({code: "Y" if code == "other" else "N" for code in MAJOR_CODES}),
              header.build_header(["slip_trip"])[:40], compact({"scene_state": "hazard", "hazards": [A]}).replace('":', '"：'),
              '{"scene_state":"hazard|no_visible_hazard","hazards":[{"code":"코드"}]}\n' + compact({"scene_state": "hazard", "hazards": [B]})]
    for n, raw in enumerate(shapes * 3):
        image_id = f"{n:032x}"
        ids.append(image_id)
        raws[image_id] = raw
    lines, summary = pp.finalize(ids, raws, None, laws)
    inp, out = _folder(tmp_path, ids, lines)
    run = kitcheck.run_kit_script(inp, out)
    assert run.all_valid and run.total == len(ids), run.stdout
    assert summary["n_selfcheck_failed"] == 0 and summary["n_internal_errors"] == 0 and summary["n_fell_back_to_no_visible"] == 0
    assert formatcheck.check(inp, out).ok
