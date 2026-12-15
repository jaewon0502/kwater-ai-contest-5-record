"""Text mode "augment" (Q19, 21번 문서 8절 시험 1 ①+②): only appends fixed sentences, never changes anything else.

Unit tests build lines by hand. The end-to-end tests read B's out-of-fold outputs (1,045 photos) and the v1b
rehearsal output (bench200) under KW_DATA_DIR and skip when those files are absent.
"""
import copy
import json
import sys

import pytest

from kw import formatcheck, paths
from kw.rt import textmode
from kw.rt.config import EVIDENCE_MAX, PREVENTION_MAX
from kw.rt.laws import LawIndex
from kw.rt.postprocess import clean_text, dump_line, line_problem
from kw.rt.risk import build_risk_level

AUG = textmode.AUGMENT
DEFAULT_LAW = {"fall_height": "OSH-43", "slip_trip": "OSH-3", "caught_in_machine": "OSH-87",
               "struck_by_lifting": "OSH-14", "electrical_energy": "OSH-301", "fire_explosion": "OSH-241",
               "chemical_exposure": "OSH-4-2", "other": "OSH-52"}
PLAIN_EVIDENCE = "바닥 판재 아래로 큰 공간이 열려 있다."         # no outcome cue, no "other" subtype word
B_RUNS = [paths.DATA / "expb" / "runs" / f"expB_v1h_v1c_f{k}" / "val_e3" for k in range(3)]
BENCH_OUT = paths.DATA / "expb" / "rehearsal" / "v1b" / "out_bench_normal_a" / "submission.jsonl"
BENCH_IN = paths.VAL_DIR / "bench200"


def item(evidence=PLAIN_EVIDENCE, prevention="작업 전에 상태를 점검한다.", laws=("OSH-43",), score=(3, 4)):
    out = {"evidence": evidence, "risk_level": build_risk_level(*score), "prevention": prevention}
    if laws is not None:
        out["references"] = [{"kind": "law", "id": law} for law in laws]
    return out


def hazard_line(hazards, n=0):
    return {"schema_version": "1.0", "image_id": f"{n:032x}", "status": "hazard", "hazards": hazards}


def clear_line(n=0, scene="굴착기와 흙막이가 있는 굴착 공간 내부 모습이다."):
    return {"schema_version": "1.0", "image_id": f"{n:032x}", "status": "no_visible_hazard", "hazards": {},
            "scene_evidence": scene}


def augment_one(code, it):
    new, summary = textmode.apply([hazard_line({code: it})], AUG)
    return new[0]["hazards"][code], summary


def measure_noun(law):
    return textmode.MEASURES[law][0][0]


def without_texts(line):
    """The line with every evidence / prevention text blanked: what must stay byte-identical."""
    line = copy.deepcopy(line)
    for it in line["hazards"].values():
        it["evidence"] = it["prevention"] = ""
    return dump_line(line)


# ---------------------------------------------------------------------------------------------- ①

@pytest.mark.parametrize("code", sorted(textmode.OUTCOME))
def test_outcome_sentence_is_appended_per_code(code):
    law = DEFAULT_LAW[code]
    prevention = f"{measure_noun(law)} 상태를 확인한다."
    new, summary = augment_one(code, item(prevention=prevention, laws=(law,)))
    assert new["evidence"] == PLAIN_EVIDENCE + " " + textmode.OUTCOME[code]
    assert new["prevention"] == prevention                      # ② not needed: a measure noun is there
    assert (summary["evidence_appended"], summary["prevention_appended"], summary["prevention_has_measure"]) == (1, 0, 1)


@pytest.mark.parametrize("cue", textmode.OUTCOME_CUES)
def test_evidence_with_an_outcome_cue_is_left_alone(cue):
    evidence = f"바닥에 케이블이 있어 {cue} 상태이다."
    new, summary = augment_one("slip_trip", item(evidence=evidence, prevention="케이블을 정리한다.", laws=("OSH-3",)))
    assert new["evidence"] == evidence
    assert (summary["evidence_appended"], summary["evidence_has_outcome"]) == (0, 1)


@pytest.mark.parametrize("evidence, subtype", [
    ("굴착기 버킷 아래에 작업자가 서 있다.", "equipment"),
    ("흙막이 없이 깊게 판 굴착면 옆에 작업자가 있다.", "excavation"),
    ("거푸집 동바리가 한쪽으로 휘어 있다.", "structure"),
    ("바닥에서 위로 솟은 철근에 보호캡이 없다.", "rebar"),
    ("작업 구역 표지판이 없다.", "fallback"),
    ("굴착기 옆 흙막이 벽체에서 철근이 솟아 있다.", "equipment"),     # first subtype in OTHER_SUBTYPES order wins
    ("흙막이 벽체가 바깥쪽으로 밀려 있다.", "excavation"),             # excavation before structure
])
def test_other_subtype_chooses_the_outcome_sentence(evidence, subtype):
    assert textmode.other_subtype(evidence)[0] == subtype
    new, summary = augment_one("other", item(evidence=evidence, prevention="구조검토를 한다.", laws=("OSH-52",)))
    sentence = dict((name, s) for name, _, s in textmode.OTHER_SUBTYPES).get(subtype, textmode.OTHER_FALLBACK[1])
    assert new["evidence"] == evidence + " " + sentence
    assert summary["other_subtypes"] == {subtype: 1}


def test_rare_code_gets_no_outcome_sentence():
    new, summary = augment_one("confined_space", item(laws=("OSH-619",)))
    assert new["evidence"] == PLAIN_EVIDENCE
    assert summary["evidence_no_sentence"] == 1 and summary["prevention_no_article"] == 1


# ---------------------------------------------------------------------------------------------- ②

@pytest.mark.parametrize("law", sorted(textmode.MEASURES))
def test_measure_sentence_is_appended_when_no_noun_of_the_article_is_there(law):
    code = next(c for c, l in DEFAULT_LAW.items() if l == law)
    evidence = "작업자가 떨어질 수 있는 상태이다."                 # has an outcome cue: ① stays out of the way
    prevention = "작업 전에 상태를 살핀다."
    if code == "other":
        evidence = "거푸집이 기울어 무너질 수 있는 상태이다."      # structure subtype: the 제52조 sentence fits
    new, summary = augment_one(code, item(evidence=evidence, prevention=prevention, laws=(law,)))
    assert new["prevention"] == prevention + " " + textmode.MEASURES[law][1]
    assert new["evidence"] == evidence
    assert (summary["evidence_appended"], summary["prevention_appended"]) == (0, 1)
    for noun in textmode.MEASURES[law][0]:                      # any one noun keeps the prevention as it is
        kept, summary = augment_one(code, item(evidence=evidence, prevention=f"{noun}를 한다.", laws=(law,)))
        assert kept["prevention"] == f"{noun}를 한다." and summary["prevention_has_measure"] == 1


def test_other_about_equipment_or_excavation_gets_no_article_52_sentence():
    for evidence in ("굴착기 작업반경 안에 작업자가 있다.", "토사가 쌓인 굴착면 가장자리에 작업자가 있다."):
        new, summary = augment_one("other", item(evidence=evidence, prevention="출입을 통제한다.", laws=("OSH-52",)))
        assert new["prevention"] == "출입을 통제한다."
        assert summary["prevention_skip_other"] == 1
        assert summary["evidence_appended"] == 1                # ① still applies


def test_article_without_a_measure_sentence_and_several_references():
    new, summary = augment_one("fall_height", item(laws=("OSH-56",)))
    assert new["prevention"] == "작업 전에 상태를 점검한다." and summary["prevention_no_article"] == 1
    new, _ = augment_one("fall_height", item(laws=("OSH-56", "OSH-43")))      # the first article that has one
    assert new["prevention"].endswith(textmode.MEASURES["OSH-43"][1])
    new, summary = augment_one("fall_height", item(prevention="자재를 정리한다.", laws=("OSH-43", "OSH-3")))
    assert new["prevention"] == "자재를 정리한다." and summary["prevention_has_measure"] == 1   # 제3조's noun is there
    new, summary = augment_one("fall_height", item(laws=None))
    assert new["prevention"] == "작업 전에 상태를 점검한다." and summary["prevention_no_article"] == 1


# ------------------------------------------------------------------------------------- limits, ends

def test_evidence_limit_is_never_exceeded():
    sentence = textmode.OUTCOME["fall_height"]
    room = EVIDENCE_MAX - len(sentence) - 1
    fits = "가" * (room - 1) + "."                                   # exactly EVIDENCE_MAX after appending
    new, summary = augment_one("fall_height", item(evidence=fits, prevention="안전난간을 설치한다."))
    assert new["evidence"] == fits + " " + sentence and len(new["evidence"]) == EVIDENCE_MAX
    too_long = "가" * room + "."
    new, summary = augment_one("fall_height", item(evidence=too_long, prevention="안전난간을 설치한다."))
    assert new["evidence"] == too_long and summary["skipped_over_limit"] == 1 and summary["evidence_appended"] == 0


def test_prevention_limit_is_never_exceeded():
    sentence = textmode.MEASURES["OSH-43"][1]
    room = PREVENTION_MAX - len(sentence) - 1
    fits = "가" * (room - 1) + "."
    new, _ = augment_one("fall_height", item(evidence="떨어질 수 있다.", prevention=fits))
    assert new["prevention"] == fits + " " + sentence and len(new["prevention"]) == PREVENTION_MAX
    too_long = "가" * room + "."
    new, summary = augment_one("fall_height", item(evidence="떨어질 수 있다.", prevention=too_long))
    assert new["prevention"] == too_long and summary["skipped_over_limit"] == 1


def test_text_that_does_not_end_a_sentence_is_left_alone():
    new, summary = augment_one("fall_height", item(evidence="판재 아래로 공간이 열려 있고", prevention="상태를 살피고"))
    assert new["evidence"] == "판재 아래로 공간이 열려 있고" and new["prevention"] == "상태를 살피고"
    assert summary["skipped_no_sentence_end"] == 2
    new, _ = augment_one("fall_height", item(evidence="공간이 열려 있다(사진 왼쪽).", prevention="살핀다!"))
    assert new["evidence"].startswith("공간이 열려 있다(사진 왼쪽). ") and new["prevention"].startswith("살핀다! ")


# ------------------------------------------------------------------------------------- invariants

def mixed_lines():
    return [
        clear_line(1),
        hazard_line({"fall_height": item(), "slip_trip": item(prevention="통로를 살핀다.", laws=("OSH-3",), score=(4, 2))}, 2),
        hazard_line({"other": item(evidence="굴착기 붐 아래에 작업자가 있다.", laws=("OSH-52",))}, 3),
        clear_line(4, scene="."),
        hazard_line({"electrical_energy": item(evidence="분전함 문이 열려 감전될 수 있다.", prevention="절연덮개를 씌운다.",
                                               laws=("OSH-301",))}, 5),
    ]


def test_only_evidence_and_prevention_grow():
    lines = mixed_lines()
    before = copy.deepcopy(lines)
    new, summary = textmode.apply(lines, AUG, check=line_problem)
    assert lines == before                                       # input untouched
    assert [l["image_id"] for l in new] == [l["image_id"] for l in lines]
    for old, now in zip(lines, new):
        assert list(now) == list(old)
        if old["status"] == "no_visible_hazard":
            assert now == old                                     # ③ is not part of this mode
            continue
        assert without_texts(now) == without_texts(old)
        for code, it in old["hazards"].items():
            assert now["hazards"][code]["evidence"].startswith(it["evidence"])
            assert now["hazards"][code]["prevention"].startswith(it["prevention"])
        assert line_problem(now) == ""
    assert summary["lines_changed"] == 2 and summary["lines_kept_on_error"] == 0
    assert (summary["evidence_appended"], summary["prevention_appended"]) == (3, 2)


def test_applying_twice_changes_nothing_more():
    once, _ = textmode.apply(mixed_lines(), AUG)
    twice, summary = textmode.apply(once, AUG)
    assert twice == once and summary["lines_changed"] == 0     # every added sentence carries its own cue / noun


def test_a_line_that_fails_keeps_its_normal_text():
    broken = hazard_line({"fall_height": item(evidence=None)}, 7)
    missing = hazard_line({"slip_trip": {k: v for k, v in item().items() if k != "prevention"}}, 8)
    lines = [broken, missing] + mixed_lines()
    new, summary = textmode.apply(lines, AUG)
    assert new[0] == broken and new[1] == missing
    assert summary["lines_kept_on_error"] == 2 and summary["lines_changed"] == 2


def test_check_rejection_keeps_the_normal_line():
    lines = mixed_lines()
    new, summary = textmode.apply(lines, AUG, check=lambda line: "가짜 사유" if line["image_id"].endswith("2") else "")
    assert new[1] == lines[1] and new[2] != lines[2]
    assert summary["lines_kept_on_error"] == 1


def test_sentences_are_clean_schema_text():
    sentences = (list(textmode.OUTCOME.values()) + [s for _, _, s in textmode.OTHER_SUBTYPES] + [textmode.OTHER_FALLBACK[1]]
                 + [s for _, s in textmode.MEASURES.values()])
    assert len(sentences) == 7 + 4 + 1 + 8
    for sentence in sentences:
        assert clean_text(sentence, EVIDENCE_MAX) == (sentence, False)
        assert sentence.endswith("다.")
    for sentence in list(textmode.OUTCOME.values()) + [s for _, _, s in textmode.OTHER_SUBTYPES] + [textmode.OTHER_FALLBACK[1]]:
        assert textmode.has_outcome(sentence)
    for law, (nouns, sentence) in textmode.MEASURES.items():
        assert any(noun in sentence for noun in nouns), law


def test_measures_come_from_the_provided_statute_file():
    if not paths.LAWS_JSONL.is_file():
        pytest.skip("laws.jsonl of the baseline not present")
    laws = LawIndex.load(paths.LAWS_JSONL)
    texts = {}
    for raw in paths.LAWS_JSONL.read_text(encoding="utf-8").splitlines():
        record = json.loads(raw)
        if record.get("record_type") == "article" and record.get("status") == "active":
            texts[laws.normalise(record["article"])] = record["text"]
    for law, (nouns, _) in textmode.MEASURES.items():
        assert laws.exists(law), law
        assert any(noun in texts[law] for noun in nouns), law
    # the article every major code cites by default has a measure sentence
    for code, law in DEFAULT_LAW.items():
        assert laws.default_refs(code, 1) == [law] and law in textmode.MEASURES


def test_mode_list_and_config_check():
    assert AUG in textmode.MODES
    sys.path.insert(0, str(paths.REPO / "tools"))
    try:
        import assemble_submission
    finally:
        sys.path.remove(str(paths.REPO / "tools"))
    assert assemble_submission.check_config({"text_mode": AUG}).text_mode == AUG
    assert assemble_submission.check_config({"text_mode": ""}).text_mode == ""
    with pytest.raises(assemble_submission.AssembleError, match="text_mode"):
        assemble_submission.check_config({"text_mode": "agument"})


def test_describe_names_the_counts():
    _, summary = textmode.apply(mixed_lines(), AUG)
    assert textmode.describe(summary).startswith(f"문장 모드 {AUG}: 결과 문장 3개 · 조문 조치 문장 2개")
    _, summary = textmode.apply(mixed_lines(), "no_refs")
    assert textmode.describe(summary) == "문장 모드 no_refs: 바꾼 문장 0개 · 뺀 출처 4개"


# ------------------------------------------------------------------------------------- real outputs

def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def check_real(tmp_path, lines, manifest_ids, input_dir=None):
    new, summary = textmode.apply(lines, AUG, check=line_problem)
    assert len(new) == len(lines)
    for old, now in zip(lines, new):
        assert now["image_id"] == old["image_id"] and now["status"] == old["status"]
        assert without_texts(now) == without_texts(old)          # codes, order, risk levels, references, scene
        for code, it in old["hazards"].items():
            grown = now["hazards"][code]
            assert grown["evidence"].startswith(it["evidence"]) and len(grown["evidence"]) <= EVIDENCE_MAX
            assert grown["prevention"].startswith(it["prevention"]) and len(grown["prevention"]) <= PREVENTION_MAX
        assert line_problem(now) == ""
    if input_dir is None:
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        (input_dir / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in manifest_ids),
                                                  encoding="utf-8")
    out = tmp_path / "output"
    out.mkdir()
    (out / "submission.jsonl").write_text("".join(dump_line(l) + "\n" for l in new), encoding="utf-8")
    report = formatcheck.check(input_dir, out, laws_path=paths.LAWS_JSONL if paths.LAWS_JSONL.is_file() else None)
    assert report.ok and report.kit.valid == len(manifest_ids), formatcheck.render(report)
    return summary


def test_b_out_of_fold_outputs_1045(tmp_path):
    files = [run / "output" / "submission.jsonl" for run in B_RUNS]
    if not all(f.is_file() for f in files):
        pytest.skip("B out-of-fold outputs (data/expb/runs/expB_v1h_v1c_f*/val_e3) not present")
    lines = [l for f in files for l in read_jsonl(f)]
    ids = [r["image_id"] for run in B_RUNS for r in read_jsonl(run / "input" / "manifest.jsonl")]
    assert len(lines) == len(ids) == 1045
    summary = check_real(tmp_path, lines, ids)
    # 21번 문서 8절: 근거 526, 수칙 103, 기타의 장비·굴착 사진 27개는 건너뜀
    assert (summary["evidence_appended"], summary["prevention_appended"], summary["prevention_skip_other"]) == (526, 103, 27)
    assert summary["skipped_over_limit"] == summary["lines_kept_on_error"] == 0


def test_v1b_rehearsal_bench200(tmp_path):
    if not BENCH_OUT.is_file() or not (BENCH_IN / "manifest.jsonl").is_file():
        pytest.skip("v1b rehearsal output or data/val/bench200 not present")
    lines = read_jsonl(BENCH_OUT)
    ids = [r["image_id"] for r in read_jsonl(BENCH_IN / "manifest.jsonl")]
    summary = check_real(tmp_path, lines, ids, input_dir=BENCH_IN)
    assert summary["lines_kept_on_error"] == 0
