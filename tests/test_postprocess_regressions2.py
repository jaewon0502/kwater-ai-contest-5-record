"""Regression tests for the second round of verifier findings on kw.rt.postprocess and kw.rt.laws
(2026-11-28, issues PP-1 to PP-5 and LAW-1 to LAW-3). Each issue test fails on the code before the fix;
the sweep and the training-target checks guard the fix itself (no code added, clean answers untouched).

    .venv/bin/python -m pytest tests/test_postprocess_regressions2.py -q
"""
import json
import random

import pytest

from kw.paths import DATA, LAWS_JSONL
from kw.rt import postprocess as pp
from kw.rt.header import build_header
from kw.rt.laws import LawIndex, find_refs, normalise_ref

ID = "fedcba9876543210fedcba9876543210"
CODES = ["slip_trip", "fall_height", "other"]
ITEMS = [{"code": code, "evidence": f"{n}번 위험 근거가 사진에서 보인다.", "prevention": f"{n}번 예방 조치를 한다.",
          "likelihood_score": 3, "severity_score": 2} for n, code in enumerate(CODES, 1)]
STRUCTURAL = ["{", "}", "[", "]", ",", ":", '"', "'", "\\", " ", "\n"]


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


CLEAN = compact({"scene_state": "hazard", "hazards": ITEMS, "scene_note": "작업 현장 장면이다."})


@pytest.fixture(scope="module")
def laws():
    if not LAWS_JSONL.is_file():
        pytest.skip("법령 파일(kwater-baseline/assets/laws.jsonl)이 없습니다")
    return LawIndex.load(LAWS_JSONL)


def run(raw, laws, cfg=None):
    return pp.to_line(ID, raw, cfg, laws)


def assert_model_items(line, codes=CODES):
    assert list(line["hazards"]) == codes
    for code in codes:
        item = next(item for item in ITEMS if item["code"] == code)
        assert line["hazards"][code]["evidence"] == item["evidence"]
        assert line["hazards"][code]["prevention"] == item["prevention"]


def edits(text, begin=0, end=None):
    """Every single-character edit inside text[begin:end]: delete, insert a structural character, swap."""
    end = len(text) if end is None else end
    for i in range(begin, end):
        yield f"del@{i}", text[:i] + text[i + 1:]
    for i in range(begin, end + 1):
        for ch in STRUCTURAL:
            yield f"ins{ch!r}@{i}", text[:i] + ch + text[i:]
    for i in range(begin, min(end, len(text) - 1)):
        if text[i] != text[i + 1]:
            yield f"swap@{i}", text[:i] + text[i + 1] + text[i] + text[i + 2:]


def intact(text, n, code):
    """The item's code field and its evidence are still written exactly as the model wrote them."""
    return f'"code":"{code}","evidence":"{ITEMS[n]["evidence"]}"' in text


# ---------------------------------------------------------------- PP-1, PP-3: a damaged scene_state value

SLIPS = {
    "missing_closing_quote": CLEAN.replace('"scene_state":"hazard",', '"scene_state":"hazard,', 1),
    "escaped_closing_quote": CLEAN.replace('"scene_state":"hazard",', '"scene_state":"hazard\\",', 1),
    "single_quote_opening": CLEAN.replace('"scene_state":"hazard",', '"scene_state":\'"hazard",', 1),
    "bracket_opening": CLEAN.replace('"scene_state":"hazard",', '"scene_state":["hazard",', 1),
    "brace_opening": CLEAN.replace('"scene_state":"hazard",', '"scene_state":{"hazard",', 1),
}


@pytest.mark.parametrize("name", sorted(SLIPS))
def test_pp1_damaged_scene_state_keeps_the_items(name, laws):
    line, info = run(SLIPS[name], laws)
    assert_model_items(line)
    assert info["parse"] == "repaired" and info["salvaged"] and not info["fell_back"]
    assert info["n_text_replaced"] == 0 and pp.line_problem(line) == ""


def test_pp1_items_under_the_key_left_by_the_swallowed_string(laws):
    obj, level, _ = pp._parse_raw(SLIPS["missing_closing_quote"])
    assert level == "repaired" and "None" in obj                     # the shape the reader leaves behind
    signal, candidates, _ = pp._collect(obj)
    assert [pp._canonical_code(token) for token, _ in candidates] == CODES


@pytest.mark.parametrize("name", sorted(SLIPS))
def test_pp3_damaged_scene_state_keeps_the_model_sentences_under_v1h(name, laws):
    line, info = run(build_header(CODES) + SLIPS[name], laws)
    assert_model_items(line)                                         # body order first, model sentences
    assert info["code_source"] == "header" and info["n_filled"] == 0 and info["n_text_replaced"] == 0


def test_pp1_every_edit_of_the_scene_state_keeps_the_intact_items(laws):
    begin = CLEAN.index('"scene_state"')
    end = CLEAN.index('"hazards"')
    checked = 0
    for name, text in edits(CLEAN, begin, end):
        if not all(intact(text, n, code) for n, code in enumerate(CODES)):
            continue
        for head in ("", build_header(CODES)):
            line, info = run(head + text, laws)
            assert set(line["hazards"]) == set(CODES), (name, head != "")
            assert all(line["hazards"][code]["evidence"] == ITEMS[n]["evidence"] for n, code in enumerate(CODES)), name
            checked += 1
    assert checked > 300


def test_pp1_clean_answer_with_items_under_an_unknown_key(laws):
    line, info = run(compact({"scene_state": "hazard", "items": ITEMS[:2], "scene_note": "현장"}), laws)
    assert_model_items(line, CODES[:2])
    assert info["parse"] == "clean"
    # said no_visible_hazard and still listed usable items: written as hazard and flagged, as for "hazards"
    line, info = run(compact({"scene_state": "no_visible_hazard", "findings": ITEMS[:1]}), laws)
    assert list(line["hazards"]) == ["slip_trip"] and info["state_conflict"]
    # a list of plain code names under an unknown top-level key is not hazard content
    line, info = run(compact({"scene_state": "no_visible_hazard", "checked": CODES, "scene_note": "안전하다."}), laws)
    assert line["status"] == "no_visible_hazard" and not info["fell_back"]


# ---------------------------------------------------------------- PP-2: the fallback counter

def test_pp2_unsaveable_items_are_counted_as_fallen_back(laws):
    rare = [{"code": "confined_space", "evidence": "맨홀 안에서 작업한다.", "prevention": "환기한다."}]
    clean = compact({"scene_state": "hazard", "hazards": rare, "scene_note": "맨홀"})
    damaged = clean.replace('"scene_state":"hazard",', '"scene_state":"hazard,', 1)
    cut = damaged[:damaged.index('"prevention"')]
    answers = {"clean_rare": clean, "damaged_rare": damaged, "damaged_and_cut": cut,
               "no_hazard": compact({"scene_state": "no_visible_hazard", "hazards": [], "scene_note": "정돈된 현장이다."}),
               # a clean answer is the model's decision and is never searched, even if its note names a code
               "note_names_a_code": compact({"scene_state": "no_visible_hazard", "hazards": [],
                                             "scene_note": "code: slip_trip 표지가 붙어 있다."})}
    lost = {"clean_rare", "damaged_rare", "damaged_and_cut"}
    ids = {name: f"{n:032x}" for n, name in enumerate(sorted(answers), 1)}
    for name, raw in answers.items():
        line, info = run(raw, laws)
        assert line["status"] == "no_visible_hazard"
        assert info["fell_back"] is (name in lost), name
    lines, summary = pp.finalize(sorted(ids.values()), {ids[k]: v for k, v in answers.items()}, None, laws)
    assert summary["n_fell_back_to_no_visible"] == len(lost)
    assert sorted(summary["fell_back_ids"]) == sorted(ids[k] for k in lost)


def test_pp1_escaped_code_text_inside_a_sentence_adds_no_code(laws):
    sentence = '표지에 {"code": "other"} 라고 적혀 있다.'
    answer = compact({"scene_state": "hazard", "hazards": [dict(ITEMS[0], prevention=sentence)], "scene_note": sentence})
    for raw in (answer, answer[:-3], answer.replace('"scene_state":"hazard",', '"scene_state":"hazard,', 1)):
        line, _ = run(raw, laws)
        assert list(line["hazards"]) == ["slip_trip"], raw[-40:]
    clear = compact({"scene_state": "no_visible_hazard", "hazards": [], "scene_note": sentence})
    for raw in (clear, clear[:-8]):                                  # whole, and cut inside the note
        line, info = run(raw, laws)
        assert line["status"] == "no_visible_hazard" and not info["fell_back"], raw[-40:]


def test_pp2_photos_zeroed_by_a_damaged_body_are_counted(laws):
    # whatever a damaged answer loses, a no_visible line written for text that holds hazard items is counted
    ids, raws = [], {}
    for n, (name, text) in enumerate(edits(CLEAN)):
        if n % 7:
            continue
        ids.append(f"{n:032x}")
        raws[ids[-1]] = text
    lines, summary = pp.finalize(ids, raws, None, laws)
    zeroed = sum(1 for line in lines if not line["hazards"])
    assert summary["n_fell_back_to_no_visible"] == zeroed


# ---------------------------------------------------------------- PP-4: a stray closer after the first item

A, B, C = (compact(item) for item in ITEMS)
STRAYS = {
    "brace_after_first_item": '{"scene_state":"hazard","hazards":[' + A + "}," + B + "," + C + '],"scene_note":"현장"}',
    "bracket_after_first_item": '{"scene_state":"hazard","hazards":[' + A + "]," + B + "," + C + '],"scene_note":"현장"}',
    "hazards_as_object": '{"scene_state":"hazard","hazards":' + A + "," + B + "," + C + '],"scene_note":"현장"}',
    "answer_closed_after_first_item": '{"scene_state":"hazard","hazards":[' + A + "]}," + B + "," + C + "]}",
    "blank_lines_between": '{"scene_state":"hazard","hazards":[' + A + "}\n\n" + B + " ,\n" + C + "]}",
}


@pytest.mark.parametrize("name", sorted(STRAYS))
def test_pp4_items_after_a_stray_closer_are_kept(name, laws):
    line, info = run(STRAYS[name], laws)
    assert_model_items(line)
    assert info["parse"] == "repaired" and info["dropped"] == []
    line, info = run(build_header(CODES) + STRAYS[name], laws)
    assert_model_items(line)
    assert info["n_text_replaced"] == 0


def test_pp4_merge_skips_repeated_codes_and_keeps_three(laws):
    again = compact(dict(ITEMS[0], evidence="반복된 문장이다."))
    line, info = run('{"scene_state":"hazard","hazards":[' + A + "}," + again + "," + B + "]}", laws)
    assert_model_items(line, CODES[:2])                              # the first item of a code wins
    extra = compact({"code": "electrical_energy", "evidence": "전선이 노출되어 있다.", "prevention": "전선을 정리한다."})
    line, info = run('{"scene_state":"hazard","hazards":[' + A + "," + B + "}," + C + "," + extra + "]}", laws)
    assert list(line["hazards"]) == CODES and ["over_max", "electrical_energy"] in info["dropped"]


def test_pp4_items_after_text_are_not_merged(laws):
    answer = compact({"scene_state": "hazard", "hazards": [ITEMS[0]], "scene_note": "현장"})
    line, info = run(answer + "\n참고: " + B, laws)
    assert list(line["hazards"]) == ["slip_trip"] and info["parse"] == "extracted"
    # an earlier draft does not leak into the final answer either
    draft = compact({"scene_state": "hazard", "hazards": [ITEMS[2]]})
    line, info = run(draft + "\n수정:\n" + answer, laws)
    assert list(line["hazards"]) == ["slip_trip"]


# ---------------------------------------------------------------- PP-5: the code under another key

@pytest.mark.parametrize("key", ["hazard", "name", "id", "hazard_name", "위험"])
def test_pp5_code_named_under_another_key(key, laws):
    item = {key: "slip_trip", "evidence": "바닥에 물기가 있다.", "prevention": "물기를 닦는다."}
    for hazards in ([item], item):
        line, info = run(compact({"scene_state": "hazard", "hazards": hazards}), laws)
        assert list(line["hazards"]) == ["slip_trip"], (key, info["dropped"])
        assert line["hazards"]["slip_trip"]["evidence"] == "바닥에 물기가 있다."


def test_pp5_only_one_whole_code_value_counts(laws):
    def dropped(item):
        line, info = run(compact({"scene_state": "hazard", "hazards": [item]}), laws)
        return list(line["hazards"]), info["dropped"]
    # two fields naming two codes: no code
    assert dropped({"name": "slip_trip", "id": "fall_height", "evidence": "물기가 있다."})[0] == []
    # a sentence or a reference is never read as the code
    assert dropped({"evidence": "slip_trip", "prevention": "닦는다."})[0] == []
    assert dropped({"name": "1", "references": "slip_trip", "evidence": "물기가 있다."})[0] == []
    # a code inside a longer value is not a whole value
    assert dropped({"name": "slip_trip 위험", "evidence": "물기가 있다."})[0] == []
    # the code field still wins when there is one
    assert dropped({"code": "other", "name": "slip_trip", "evidence": "자재가 있다."})[0] == ["other"]


# ---------------------------------------------------------------- the fix itself: every single-character edit

@pytest.mark.parametrize("v1h", [False, True], ids=["c6", "v1h"])
def test_single_character_edits_keep_every_intact_item(v1h, laws):
    head = build_header(CODES) if v1h else ""
    n_edits = 0
    for name, text in edits(CLEAN):
        n_edits += 1
        line, _ = run(head + text, laws)
        assert set(line["hazards"]) <= set(CODES), name
        for n, code in enumerate(CODES):
            if f'"code":"{code}"' in text:
                assert code in line["hazards"], (name, code)
            if intact(text, n, code):             # the model sentence is kept (a stray quote after it may stay)
                assert ITEMS[n]["evidence"] in line["hazards"][code]["evidence"], (name, code)
        assert pp.line_problem(line) == ""
    assert n_edits > 5000


@pytest.mark.parametrize("folder", ["c6_v1c", "v1h_v1c"])
def test_training_targets_clean_unchanged_and_damage_adds_no_code(folder, laws):
    path = DATA / "train_fmt" / folder / "train.jsonl"
    if not path.is_file():
        pytest.skip(f"{path} 이 없습니다 (python -m kw.convert build --format ... --prompt v1c)")
    rows = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines() if row.strip()]
    rng = random.Random("regressions2:" + folder)
    for row in rows:
        target = row["target"]
        line, info = run(target, laws)
        body = json.loads(target[target.index("{"):])
        assert list(line["hazards"]) == row["codes"] and info["parse"] == "clean" and not info["fell_back"]
        for item in body["hazards"]:
            assert line["hazards"][item["code"]]["evidence"] == pp.clean_text(item["evidence"], 240)[0]
        for _ in range(3):
            i = rng.randrange(len(target))
            damaged = rng.choice([target[:i], target[:i] + rng.choice(STRUCTURAL) + target[i:], target[:i] + target[i + 1:]])
            assert set(run(damaged, laws)[0]["hazards"]) <= set(row["codes"]), (row["sample_id"], i)


# ---------------------------------------------------------------- LAW-1: long article numbers

@pytest.mark.parametrize("cited", ["제10043조", "제100043조", "제 10043 조", "산업안전보건기준에 관한 규칙 제20043조",
                                   "제12345조의2", "규칙 제99999조"])
def test_law1_long_article_number_is_not_cut(cited, laws):
    assert normalise_ref(cited) is None and find_refs(cited) == []
    raw = compact({"scene_state": "hazard", "hazards": [dict(ITEMS[0], references=[cited])]})
    line, info = run(raw, laws)
    assert line["hazards"]["slip_trip"]["references"] == [{"kind": "law", "id": laws.default_refs("slip_trip", 1)[0]}]
    assert info["n_refs_dropped"] == 1


def test_law1_ordinary_article_numbers_still_read():
    assert [normalise_ref(t) for t in ("제43조", "제 43 조", "제4조의2", "43조", "제1조", "제9999조", "규칙 제43조(...)")] == \
        ["OSH-43", "OSH-43", "OSH-4-2", "OSH-43", "OSH-1", "OSH-9999", "OSH-43"]
    assert find_refs("제3조, 제4조의2 및 제43조") == ["OSH-3", "OSH-4-2", "OSH-43"]


# ---------------------------------------------------------------- LAW-2: team phrases

@pytest.mark.parametrize("text", ["2인 1조로 작업한다", "2인  1조로 작업한다", "2 인 1조로 작업한다", "3명 1조로 작업한다",
                                  "2인1조", "２인 １조"])
def test_law2_team_phrases_are_not_articles(text):
    assert find_refs(text) == []


def test_law2_article_next_to_a_team_phrase_is_still_read():
    assert find_refs("2인 1조로 작업하고 제38조에 따라 작업계획서를 작성한다") == ["OSH-38"]
    assert find_refs("제38조에 따라 3명 1조로 작업한다") == ["OSH-38"]


# ---------------------------------------------------------------- LAW-3: words in 법 that are no statute

@pytest.mark.parametrize("text,want", [("작업 방법 제38조", ["OSH-38"]), ("공법에 따른 제43조", ["OSH-43"]),
                                       ("보호구 착용법 제32조", ["OSH-32"]), ("작업방법 제38조", ["OSH-38"]),
                                       ("기법상 제42조", ["OSH-42"]), ("사용법 제32조", ["OSH-32"])])
def test_law3_ordinary_words_in_beop_keep_the_rule_article(text, want):
    assert find_refs(text) == want


@pytest.mark.parametrize("text", ["산업안전보건법 제38조", "법 제38조, 제39조", "민법 제750조", "건설기술 진흥법 제62조",
                                  "근로기준법 제76조", "중대재해 처벌 등에 관한 법률 제4조", "항공법 제10조",
                                  "산업안전보건법 시행규칙 제3조"])
def test_law3_statute_names_still_exclude_their_articles(text):
    assert find_refs(text) == []
