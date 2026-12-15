"""kw.scoring against the rule text: hand-computed cases (a-g) and a brute-force reference on 300 random cases.

    .venv/bin/python -m pytest tests/test_scoring.py -q

Rule text: "출력 1번 위험 유형의 Macro F1 x 70. 코드별로 전체 사진의 F1 = 2TP/(2TP+FP+FN)을 구하고, 정답 또는
예측에 한 번이라도 나온 코드만 평균합니다 (정답에 없는 코드를 예측하면 그 코드는 F1 0)".
Every expected number below is derived by hand in the comment next to it.
"""
import hashlib
import json
import random
import subprocess
import sys
from fractions import Fraction

import pytest

from kw import kitcheck, scoring
from kw.paths import REPO, TRAIN_JSONL
from kw.rt.codes import ALL_CODES, MAJOR_CODES, RARE_CODES
from kw.rt.risk import build_risk_level

# Typed out from the rules (출력 형식 > 위험 유형 코드) so the reference does not depend on kw.rt.codes.
OFFICIAL_CODES = ["fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting", "electrical_energy",
                  "drowning_inundation", "fire_explosion", "confined_space", "chemical_exposure", "thermal_weather",
                  "other"]
RARE = ["confined_space", "drowning_inundation", "thermal_weather"]

P = [None] + [f"{i:032x}" for i in range(1, 10)]   # P[1] .. P[9]: image_ids of the hand-made cases


def hazard_line(image_id, codes, risk=None):
    """A valid hazard line. risk: {code: (likelihood, severity)}, default (3, 2)."""
    hazards = {}
    for code in codes:
        likelihood, severity = (risk or {}).get(code, (3, 2))
        hazards[code] = {"evidence": "근거 문장이다.", "risk_level": build_risk_level(likelihood, severity),
                         "prevention": "예방 문장이다."}
    return {"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": hazards}


def clear_line(image_id):
    return {"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {},
            "scene_evidence": "위험이 보이지 않는다."}


def line(image_id, codes, risk=None):
    return hazard_line(image_id, codes, risk) if codes else clear_line(image_id)


def wrong_band_line(image_id, codes):
    """likelihood 3 x severity 3 = 9 is 약간높음; labelling it 보통 makes the whole line invalid."""
    obj = hazard_line(image_id, codes, {code: (3, 3) for code in codes})
    obj["hazards"][codes[0]]["risk_level"]["risk"]["grade"] = "보통"
    return obj


def dump(lines):
    return "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines).encode("utf-8")


def write(path, lines):
    path.write_bytes(dump(lines))
    return path


def run(tmp_path, truth_lines, *pred_files, **kwargs):
    """Score lists of line objects; each element of pred_files is one prediction file."""
    truth = write(tmp_path / "truth.jsonl", truth_lines)
    preds = [write(tmp_path / f"pred{k}.jsonl", lines) for k, lines in enumerate(pred_files)]
    return scoring.score(preds, truth, **kwargs)


def core(report):
    """The report without the parts that name input files."""
    return {key: value for key, value in report.items() if key not in ("inputs", "stray")}


def counts(report, code):
    row = report["per_code"][code]
    return row["tp"], row["fp"], row["fn"]


def test_code_tables_match_the_rules():
    assert list(ALL_CODES) == OFFICIAL_CODES
    assert sorted(RARE_CODES) == sorted(RARE)
    assert list(MAJOR_CODES) == [code for code in OFFICIAL_CODES if code not in RARE] and len(MAJOR_CODES) == 8


# ----------------------------------------------------------------------------- a

def test_a_code_absent_from_truth_enters_the_average_with_f1_zero(tmp_path):
    truth = [line(P[1], ["fall_height"]), line(P[2], ["slip_trip"])]

    # Exact predictions: fall TP1 -> F1 1, slip TP1 -> F1 1. Macro = (1 + 1) / 2 = 1 -> 70.
    clean = run(tmp_path, truth, [line(P[1], ["fall_height"]), line(P[2], ["slip_trip"])])
    assert clean["rule_score"] == 70.0
    assert clean["rule_codes"] == ["fall_height", "slip_trip"]

    # One extra code that no truth line has:
    #   fall_height     TP1 FP0 FN0 -> 2/2 = 1
    #   slip_trip       TP1 FP0 FN0 -> 2/2 = 1
    #   fire_explosion  TP0 FP1 FN0 -> 0/1 = 0     (enters the average although truth never has it)
    # Macro = (1 + 1 + 0) / 3 = 2/3 -> 70 x 2/3 = 46.666...
    extra = run(tmp_path, truth, [line(P[1], ["fall_height"]), line(P[2], ["slip_trip", "fire_explosion"])])
    assert extra["per_code"]["fire_explosion"] == {"tp": 0, "fp": 1, "fn": 0, "f1": 0.0, "support": 0, "predicted": 1}
    assert extra["rule_codes"] == ["fall_height", "slip_trip", "fire_explosion"]
    assert extra["rule_score"] == pytest.approx(140 / 3, abs=1e-12)
    assert extra["fp_ids"]["fire_explosion"] == [P[2]]
    # A code that occurs nowhere is not part of the average and has no F1.
    assert extra["per_code"]["other"] == {"tp": 0, "fp": 0, "fn": 0, "f1": None, "support": 0, "predicted": 0}


# ----------------------------------------------------------------------------- b

def test_b_no_visible_photo_correct_changes_nothing_false_alarm_adds_fp(tmp_path):
    truth = [line(P[1], ["fall_height"]), line(P[2], ["slip_trip"])]
    pred = [line(P[1], ["fall_height"]), clear_line(P[2])]
    # Base: fall TP1 -> 1; slip TP0 FN1 -> 0. Macro = 1/2 -> 35.
    base = run(tmp_path, truth, pred)
    assert base["rule_score"] == 35.0

    # Add a no_visible_hazard photo that is predicted as no_visible_hazard: no TP, FP or FN anywhere.
    correct = run(tmp_path, truth + [clear_line(P[3])], pred + [clear_line(P[3])])
    assert correct["per_code"] == base["per_code"]
    assert correct["rule_score"] == 35.0 and correct["n_images"] == 3
    assert correct["status_confusion"]["no_visible_hazard"] == {"hazard": 0, "no_visible_hazard": 1, "no_prediction": 0}

    # False alarm with a code that truth has elsewhere: fall TP1 FP1 FN0 -> 2/(2+1) = 2/3; slip 0.
    # Macro = (2/3 + 0) / 2 = 1/3 -> 70/3 = 23.333...
    alarm = run(tmp_path, truth + [clear_line(P[3])], pred + [line(P[3], ["fall_height"])])
    assert counts(alarm, "fall_height") == (1, 1, 0)
    assert alarm["fp_ids"]["fall_height"] == [P[3]]
    assert alarm["rule_score"] == pytest.approx(70 / 3, abs=1e-12)
    assert alarm["status_confusion"]["no_visible_hazard"] == {"hazard": 1, "no_visible_hazard": 0, "no_prediction": 0}

    # False alarm with a code truth never has: fall 1, slip 0, other TP0 FP1 -> 0.
    # Macro = (1 + 0 + 0) / 3 = 1/3 -> 23.333...
    new_code = run(tmp_path, truth + [clear_line(P[3])], pred + [line(P[3], ["other"])])
    assert counts(new_code, "other") == (0, 1, 0)
    assert new_code["rule_score"] == pytest.approx(70 / 3, abs=1e-12)


# ----------------------------------------------------------------------------- c

def test_c_rare_code_only_in_truth_lowers_rule_score_not_major8(tmp_path):
    # rule (11 codes): fall TP1 -> 1; confined_space TP0 FN1 -> 0. Macro = 1/2 -> 35.
    # major8 (rare codes removed from truth and prediction): only fall is left -> 1 -> 70.
    report = run(tmp_path, [line(P[1], ["fall_height"]), line(P[2], ["confined_space"])],
                 [line(P[1], ["fall_height"]), clear_line(P[2])])
    assert counts(report, "confined_space") == (0, 0, 1)
    assert report["rule_score"] == 35.0 and report["rule_codes"] == ["fall_height", "confined_space"]
    assert report["major8_score"] == 70.0 and report["major8_codes"] == ["fall_height"]

    # The rare code sits next to a major code on one photo and is not predicted:
    # rule: fall 1, slip 1, drowning_inundation FN1 -> 0. Macro = 2/3 -> 46.666...; major8: (1 + 1) / 2 -> 70.
    mixed = run(tmp_path, [line(P[1], ["fall_height"]), line(P[2], ["slip_trip", "drowning_inundation"])],
                [line(P[1], ["fall_height"]), line(P[2], ["slip_trip"])])
    assert mixed["rule_score"] == pytest.approx(140 / 3, abs=1e-12)
    assert mixed["major8_score"] == 70.0

    # A rare code predicted where truth has none: rule gets an F1 0 term, major8 does not see it.
    # rule: fall 1, thermal_weather FP1 -> 0. Macro = 1/2 -> 35; major8: fall 1 -> 70.
    predicted = run(tmp_path, [line(P[1], ["fall_height"])], [line(P[1], ["fall_height", "thermal_weather"])])
    assert predicted["rule_score"] == 35.0 and predicted["major8_score"] == 70.0


# ----------------------------------------------------------------------------- d

def test_d_invalid_line_and_missing_line_are_no_prediction(tmp_path):
    truth = [line(P[1], ["fall_height"]), line(P[2], ["slip_trip"]), line(P[3], ["other"]), clear_line(P[4])]
    # P1 valid and right. P2 names the right code but 3x3 is labelled "보통" -> the line is invalid.
    # P3 has no line. P4 valid and right.
    #   fall_height TP1         -> 1
    #   slip_trip   TP0 FN1     -> 0   (P2 counts as no prediction)
    #   other       TP0 FN1     -> 0   (P3 counts as no prediction)
    # Macro = (1 + 0 + 0) / 3 = 1/3 -> 23.333...
    report = run(tmp_path, truth, [line(P[1], ["fall_height"]), wrong_band_line(P[2], ["slip_trip"]), clear_line(P[4])])
    assert (report["n_images"], report["n_valid"], report["n_invalid"], report["n_missing"]) == (4, 2, 1, 1)
    assert list(report["invalid"]) == [P[2]] and "위험성 수준 오류" in report["invalid"][P[2]]
    assert report["missing_ids"] == [P[3]]
    assert counts(report, "slip_trip") == (0, 0, 1) and counts(report, "other") == (0, 0, 1)
    assert report["fn_ids"]["slip_trip"] == [P[2]] and report["fn_ids"]["other"] == [P[3]]
    assert report["rule_score"] == pytest.approx(70 / 3, abs=1e-12)
    assert report["status_confusion"]["hazard"] == {"hazard": 1, "no_visible_hazard": 0, "no_prediction": 2}
    assert report["n_exact_match"] == 2          # P1 and P4
    assert not report["file_error"]

    # Same scores as when both photos say "nothing here" in valid lines.
    explicit = run(tmp_path, truth, [line(P[1], ["fall_height"]), clear_line(P[2]), clear_line(P[3]), clear_line(P[4])])
    assert explicit["per_code"] == report["per_code"]
    assert explicit["rule_score"] == report["rule_score"] and explicit["major8_score"] == report["major8_score"]

    # The band error is what cost the point: with the right grade P2 is a TP.
    # fall 1, slip 1, other 0 -> Macro 2/3 -> 46.666...
    fixed = run(tmp_path, truth, [line(P[1], ["fall_height"]), hazard_line(P[2], ["slip_trip"], {"slip_trip": (3, 3)}),
                                  clear_line(P[4])])
    assert fixed["rule_score"] == pytest.approx(140 / 3, abs=1e-12)

    # The report says that this treatment is an assumption about the server.
    assert any("예측 없음" in text and "확인하지 못했다" in text for text in report["assumptions"])


def test_missing_line_on_a_no_visible_photo_costs_no_f1_but_is_not_a_match(tmp_path):
    # P1 fall predicted right; P2 is no_visible_hazard in truth and has no line.
    # fall TP1 -> 1 and no other code appears: Macro 1 -> 70. The missing line is visible only in
    # n_missing, the status table and exact_match (1 of 2), not in the F1.
    report = run(tmp_path, [line(P[1], ["fall_height"]), clear_line(P[2])], [line(P[1], ["fall_height"])])
    assert report["rule_score"] == 70.0 and report["n_missing"] == 1
    assert report["status_confusion"]["no_visible_hazard"] == {"hazard": 0, "no_visible_hazard": 0, "no_prediction": 1}
    assert report["n_exact_match"] == 1 and report["exact_match"] == 0.5


def test_missing_reason_matches_kitcheck():
    check = kitcheck.validate_bytes([P[1], P[2]], dump([clear_line(P[1])]))
    assert check.invalid == {P[2]: scoring.MISSING_REASON}
    assert kitcheck.validate_bytes([P[1]], b"{not json}\n").file_error == scoring.NO_VALID_ERROR


# ----------------------------------------------------------------------------- e

@pytest.mark.skipif(not TRAIN_JSONL.exists(), reason="제공 학습 데이터가 없음")
def test_e_training_labels_against_themselves_score_70(tmp_path):
    rows = [json.loads(text) for text in TRAIN_JSONL.read_text(encoding="utf-8").splitlines() if text.strip()]
    assert len(rows) == 1045
    lines = []
    for row in rows:
        target = dict(row["target"])
        target["image_id"] = hashlib.md5(("kwater-val-v1:" + row["sample_id"]).encode()).hexdigest()
        lines.append(target)
    ids = [target["image_id"] for target in lines]
    assert len(set(ids)) == 1045

    check = kitcheck.validate_bytes(ids, dump(lines))
    sample_of = {target["image_id"]: row["sample_id"] for target, row in zip(lines, rows)}
    bad = {sample_of[image_id]: reason for image_id, reason in check.invalid.items()}
    assert not bad and not check.stray, f"학습 라벨 중 kitcheck 무효 {len(bad)}건: {bad}"
    assert check.n_valid == 1045

    truth = write(tmp_path / "truth.jsonl", lines)
    report = scoring.score([truth], truth)
    assert report["rule_score"] == 70.0 and report["major8_score"] == 70.0    # exactly, not approximately
    assert f"{report['rule_score']:.2f}" == "70.00" and f"{report['major8_score']:.2f}" == "70.00"
    assert len(report["rule_codes"]) == 11 and len(report["major8_codes"]) == 8
    assert (report["n_images"], report["n_valid"], report["n_invalid"], report["n_missing"], report["n_stray"]) == (1045, 1045, 0, 0, 0)
    assert report["exact_match"] == 1.0
    # Code counts as verified in 02_검증/데이터_베이스라인_검증.md.
    assert {code: row["support"] for code, row in report["per_code"].items()} == {
        "fall_height": 224, "slip_trip": 317, "caught_in_machine": 48, "struck_by_lifting": 72, "electrical_energy": 47,
        "drowning_inundation": 1, "fire_explosion": 44, "confined_space": 1, "chemical_exposure": 19,
        "thermal_weather": 1, "other": 168}
    assert all(row["fp"] == 0 and row["fn"] == 0 and row["f1"] == 1.0 for row in report["per_code"].values())
    assert report["status_confusion"] == {"hazard": {"hazard": 730, "no_visible_hazard": 0, "no_prediction": 0},
                                          "no_visible_hazard": {"hazard": 0, "no_visible_hazard": 315, "no_prediction": 0}}
    assert report["risk_agreement"] == {"likelihood_exact": 1.0, "likelihood_within1": 1.0, "severity_exact": 1.0,
                                        "severity_within1": 1.0, "n": 942}

    # The same labels split over five files (as five folds would be) are still scored once: 70.00.
    parts = [write(tmp_path / f"fold{k}.jsonl", lines[k::5]) for k in range(5)]
    folds = scoring.score(parts, truth)
    assert folds["rule_score"] == 70.0 and folds["major8_score"] == 70.0 and folds["n_valid"] == 1045


# ----------------------------------------------------------------------------- f

F_TRUTH = [line(P[1], ["fall_height"]), line(P[2], ["slip_trip"]), line(P[3], ["other"]), clear_line(P[4]),
           line(P[5], ["fall_height", "slip_trip"])]
F_PRED = [line(P[1], ["fall_height"]), line(P[2], ["other"]), line(P[3], ["other"]), clear_line(P[4]),
          line(P[5], ["fall_height"])]


def test_f_several_files_score_like_their_concatenation(tmp_path):
    #   fall_height TP2 (P1, P5)           -> 1
    #   slip_trip   TP0 FN2 (P2, P5)       -> 0
    #   other       TP1 (P3) FP1 (P2)      -> 2/(2+1) = 2/3
    # Macro = (1 + 0 + 2/3) / 3 = 5/9 -> 70 x 5/9 = 38.888...
    one = run(tmp_path, F_TRUTH, F_PRED)
    assert one["rule_score"] == pytest.approx(350 / 9, abs=1e-12)

    three = run(tmp_path, F_TRUTH, F_PRED[:2], F_PRED[2:3], F_PRED[3:])
    assert core(three) == core(one)

    # Not the mean of per-file scores: file 1 alone would be scored on its own codes only.
    # A file without a final newline and a file that starts with a BOM must not glue or break lines.
    truth = write(tmp_path / "truth.jsonl", F_TRUTH)
    first = tmp_path / "a.jsonl"
    first.write_bytes(dump(F_PRED[:2]).rstrip(b"\n"))
    second = tmp_path / "b.jsonl"
    second.write_bytes(b"\xef\xbb\xbf" + dump(F_PRED[2:]))
    assert core(scoring.score([first, second], truth)) == core(one)
    assert core(scoring.score([second, first], truth)) == core(one)


def test_f_cross_file_duplicate_invalidates_both_lines(tmp_path):
    # P1 is written (correctly) in both files -> P1 has no valid line at all.
    #   fall_height TP1 (P5) FN1 (P1)      -> 2/(2+1) = 2/3
    #   slip_trip   TP0 FN2                -> 0
    #   other       TP1 FP1                -> 2/3
    # Macro = (2/3 + 0 + 2/3) / 3 = 4/9 -> 70 x 4/9 = 31.111...
    across = run(tmp_path, F_TRUTH, F_PRED[:2], [F_PRED[0]] + F_PRED[2:])
    assert list(across["invalid"]) == [P[1]] and "두 번 이상" in across["invalid"][P[1]]
    assert (across["n_valid"], across["n_invalid"], across["n_missing"]) == (4, 1, 0)
    assert counts(across, "fall_height") == (1, 0, 1) and across["fn_ids"]["fall_height"] == [P[1]]
    assert across["rule_score"] == pytest.approx(280 / 9, abs=1e-12)

    # Exactly what happens when the duplicate sits inside one file.
    inside = run(tmp_path, F_TRUTH, F_PRED + [F_PRED[0]])
    assert core(inside) == core(across)


# ----------------------------------------------------------------------------- g

G_TRUTH = {P[1]: ["fall_height"], P[2]: ["fall_height", "slip_trip"], P[3]: ["slip_trip"], P[4]: [],
           P[5]: ["other"], P[6]: ["slip_trip", "other"], P[7]: []}
G_PRED = {P[1]: ["fall_height"], P[2]: ["fall_height"], P[3]: ["slip_trip", "electrical_energy"], P[4]: ["slip_trip"],
          P[5]: [], P[6]: ["slip_trip", "other"], P[7]: []}
# Truth risk is (likelihood 3, severity 2) everywhere; the predicted pairs below are for the true positives.
G_PRED_RISK = {P[1]: {"fall_height": (3, 2)}, P[2]: {"fall_height": (4, 2)}, P[3]: {"slip_trip": (5, 4)},
               P[6]: {"slip_trip": (3, 3), "other": (2, 1)}}


def test_g_worked_example_seven_photos_four_codes(tmp_path):
    # photo  truth              prediction            fall   slip   other  electrical
    # P1     fall               fall                  TP
    # P2     fall, slip         fall                  TP     FN
    # P3     slip               slip, electrical             TP            FP
    # P4     (no_visible)       slip                         FP
    # P5     other              (no_visible)                        FN
    # P6     slip, other        slip, other                  TP     TP
    # P7     (no_visible)       (no_visible)
    #
    #   fall_height        TP2 FP0 FN0 -> 4/(4+0+0) = 1
    #   slip_trip          TP2 FP1 FN1 -> 4/(4+1+1) = 2/3
    #   other              TP1 FP0 FN1 -> 2/(2+0+1) = 2/3
    #   electrical_energy  TP0 FP1 FN0 -> 0/(0+1+0) = 0
    # Macro F1 = (1 + 2/3 + 2/3 + 0) / 4 = (7/3) / 4 = 7/12 = 0.58333...
    # Score = 70 x 7/12 = 490/12 = 40.8333...   (all four are major codes, so major8 is the same)
    report = run(tmp_path, [line(i, codes) for i, codes in G_TRUTH.items()],
                 [line(i, codes, G_PRED_RISK.get(i)) for i, codes in G_PRED.items()])
    assert counts(report, "fall_height") == (2, 0, 0)
    assert counts(report, "slip_trip") == (2, 1, 1)
    assert counts(report, "other") == (1, 0, 1)
    assert counts(report, "electrical_energy") == (0, 1, 0)
    assert report["per_code"]["fall_height"]["f1"] == 1.0
    assert report["per_code"]["slip_trip"]["f1"] == pytest.approx(2 / 3, abs=1e-15)
    assert report["per_code"]["other"]["f1"] == pytest.approx(2 / 3, abs=1e-15)
    assert report["per_code"]["electrical_energy"]["f1"] == 0.0
    assert report["per_code"]["slip_trip"]["support"] == 3 and report["per_code"]["slip_trip"]["predicted"] == 3
    assert report["rule_codes"] == ["fall_height", "slip_trip", "electrical_energy", "other"]
    assert report["rule_macro_f1"] == pytest.approx(7 / 12, abs=1e-15)
    assert report["rule_score"] == pytest.approx(490 / 12, abs=1e-12)
    assert f"{report['rule_score']:.4f}" == "40.8333"
    assert report["major8_score"] == report["rule_score"]

    assert report["fp_ids"]["slip_trip"] == [P[4]] and report["fn_ids"]["slip_trip"] == [P[2]]
    assert report["fp_ids"]["electrical_energy"] == [P[3]] and report["fn_ids"]["other"] == [P[5]]

    # Status: truth hazard = P1 P2 P3 P5 P6 (predicted hazard x4, no_visible x1 = P5);
    #         truth no_visible = P4 P7 (predicted hazard x1 = P4, no_visible x1 = P7).
    assert report["status_confusion"] == {"hazard": {"hazard": 4, "no_visible_hazard": 1, "no_prediction": 0},
                                          "no_visible_hazard": {"hazard": 1, "no_visible_hazard": 1, "no_prediction": 0}}
    # Exact code set: P1, P6, P7 -> 3 of 7.
    assert report["n_exact_match"] == 3 and report["exact_match"] == pytest.approx(3 / 7, abs=1e-15)

    # Risk agreement over the 5 true positives, truth (3, 2):
    #   P1 fall (3,2): L +0 S +0     P2 fall (4,2): L +1 S +0     P3 slip (5,4): L +2 S +2
    #   P6 slip (3,3): L +0 S +1     P6 other (2,1): L -1 S -1
    # likelihood exact 2/5, within 1 4/5; severity exact 2/5, within 1 4/5.
    assert report["risk_agreement"] == {"likelihood_exact": 0.4, "likelihood_within1": 0.8,
                                        "severity_exact": 0.4, "severity_within1": 0.8, "n": 5}

    # The file-free entry point gives the same numbers.
    direct = scoring.score_code_sets(G_TRUTH, G_PRED)
    assert all(direct[key] == report[key] for key in direct)


# ----------------------------------------------------------------------------- brute-force reference

def reference_score(truth, pred):
    """Macro F1 x 70 straight from the rule text, in exact fractions.

    truth: {image_id: list of codes}. pred: {image_id: list of codes, or None when there is no usable line}.
    """
    f1_of_codes_that_appear = []
    for code in OFFICIAL_CODES:
        tp = fp = fn = 0
        for image_id in truth:
            in_truth = code in truth[image_id]
            in_prediction = pred[image_id] is not None and code in pred[image_id]
            if in_truth and in_prediction:
                tp += 1
            if in_prediction and not in_truth:
                fp += 1
            if in_truth and not in_prediction:
                fn += 1
        if tp + fp + fn == 0:          # the code appears in neither truth nor prediction: not averaged
            continue
        f1_of_codes_that_appear.append(Fraction(2 * tp, 2 * tp + fp + fn))
    if not f1_of_codes_that_appear:    # nothing to average: kw.scoring documents this case as 0
        return Fraction(0)
    return 70 * sum(f1_of_codes_that_appear) / len(f1_of_codes_that_appear)


def without_rare(codes_by_id):
    return {image_id: None if codes is None else [code for code in codes if code not in RARE]
            for image_id, codes in codes_by_id.items()}


INVALID_KINDS = ["four_codes", "wrong_band", "hazard_without_codes", "clear_with_codes", "newline_text",
                 "extra_field", "unknown_code"]


def invalid_line(rng, image_id, kind, codes):
    codes = codes or ["other"]
    if kind == "four_codes":
        return hazard_line(image_id, rng.sample(OFFICIAL_CODES, 4))
    if kind == "wrong_band":
        return wrong_band_line(image_id, codes)
    if kind == "hazard_without_codes":
        return dict(hazard_line(image_id, codes), hazards={})
    if kind == "clear_with_codes":
        return dict(clear_line(image_id), hazards=hazard_line(image_id, codes)["hazards"])
    obj = hazard_line(image_id, codes)
    if kind == "newline_text":
        obj["hazards"][codes[0]]["evidence"] = "첫 줄\n둘째 줄"
    elif kind == "extra_field":
        obj["confidence"] = 0.9
    elif kind == "unknown_code":
        obj["hazards"]["collision_contact"] = obj["hazards"].pop(codes[0])
    else:
        raise AssertionError(kind)
    return obj


def random_risk(rng, codes):
    return {code: (rng.randint(1, 5), rng.randint(1, 4)) for code in codes}


def random_case(rng):
    """One random truth / prediction pair and what the generator knows about it (never asks kw.kitcheck)."""
    n = rng.randint(1, 9)
    ids = [f"{k:032x}" for k in rng.sample(range(1, 100000), n)]
    pool = rng.sample(OFFICIAL_CODES, rng.randint(1, 5))
    all_clear = rng.random() < 0.06            # reaches the empty case now and then
    truth, truth_risk = {}, {}
    for image_id in ids:
        codes = [] if all_clear or rng.random() < 0.3 else rng.sample(pool, rng.randint(1, min(3, len(pool))))
        truth[image_id], truth_risk[image_id] = codes, random_risk(rng, codes)

    # entries: (JSON text, the truth photo it names or None, whether the line is valid on its own), in the
    # order they were made
    pred, pred_risk, entries, kinds = {}, {}, [], {}
    cut_names_missing = False
    n_invalid = n_missing = n_stray = 0
    for image_id in ids:
        kind = kinds[image_id] = rng.choices(["valid", "missing", "invalid", "duplicate"], [70, 8, 16, 6])[0]
        codes = [code for code in truth[image_id] if rng.random() < 0.75]
        if not all_clear and len(codes) < 3 and rng.random() < 0.3:
            codes.append(rng.choice([code for code in OFFICIAL_CODES if code not in codes]))
        risk = {code: truth_risk[image_id][code] if code in truth_risk[image_id] and rng.random() < 0.4
                else (rng.randint(1, 5), rng.randint(1, 4)) for code in codes}
        if kind == "valid":
            pred[image_id], pred_risk[image_id] = codes, risk
            entries.append((json.dumps(line(image_id, codes, risk), ensure_ascii=False), image_id, True))
            continue
        pred[image_id] = None
        if kind == "missing":
            n_missing += 1
            continue
        n_invalid += 1
        if kind == "duplicate":                # two lines that would each be valid
            entries.append((json.dumps(line(image_id, codes, risk), ensure_ascii=False), image_id, True))
            entries.append((json.dumps(line(image_id, truth[image_id]), ensure_ascii=False), image_id, True))
        else:
            entries.append((json.dumps(invalid_line(rng, image_id, rng.choice(INVALID_KINDS), codes), ensure_ascii=False),
                            image_id, False))

    # Lines that belong to no photo: they must change nothing but n_stray.
    if rng.random() < 0.3:
        entries.append((json.dumps(line(f"{rng.randrange(100000, 200000):032x}", [rng.choice(OFFICIAL_CODES)])), None, False))
        n_stray += 1
    if rng.random() < 0.2:
        cut = '{"schema_version": "1.0", "image_id": "' + ids[0] + '", "status": '   # cut off mid-object
        entries.append((cut, None, False))
        n_stray += 1
        cut_names_missing = kinds[ids[0]] == "missing"
        if cut_names_missing:                  # the cut-off line names the photo: reported invalid, not missing
            n_missing, n_invalid = n_missing - 1, n_invalid + 1
    if rng.random() < 0.1:
        entries.append(("[1, 2, 3]", None, False))
        n_stray += 1
    for _ in range(rng.randint(0, 2)):
        entries.append((rng.choice(["", "   "]), None, False))   # blank lines are ignored

    rng.shuffle(entries)
    n_files = rng.randint(1, 3)
    files = [[] for _ in range(n_files)]
    for entry in entries:
        files[rng.randrange(n_files)].append(entry)
    blobs, alone_e06 = [], []
    for part in files:
        texts = [text for text, _, _ in part]
        newline = rng.choice(["\n", "\n", "\r\n"])
        blob = newline.join(texts).encode("utf-8")
        if texts and rng.random() < 0.7:
            blob += newline.encode()
        if rng.random() < 0.1:
            blob = b"\xef\xbb\xbf" + blob
        blobs.append(blob)
        # As its own run the file is E06 when no photo has exactly one line there that is valid on its own.
        named = {}
        for _, image_id, valid_alone in part:
            if image_id is not None:
                named.setdefault(image_id, []).append(valid_alone)
        alone_e06.append(not any(flags == [True] for flags in named.values()))
    return {"ids": ids, "truth": truth, "truth_risk": truth_risk, "pred": pred, "pred_risk": pred_risk,
            "blobs": blobs, "alone_e06": alone_e06, "cut_names_missing": cut_names_missing,
            "n_invalid": n_invalid, "n_missing": n_missing, "n_stray": n_stray}


def test_reference_agrees_on_300_random_cases(tmp_path):
    rng = random.Random(20261127)
    seen = {"invalid": 0, "missing": 0, "stray": 0, "several_files": 0, "empty": 0, "rare_changes_score": 0,
            "no_valid_line": 0, "imperfect": 0, "one_file_e06_others_scored": 0,
            "cut_line_names_a_missing_photo": 0}
    for number in range(300):
        case = random_case(rng)
        folder = tmp_path / f"{number:03d}"
        folder.mkdir()
        truth_path = write(folder / "truth.jsonl", [line(i, case["truth"][i], case["truth_risk"][i]) for i in case["ids"]])
        pred_paths = []
        for k, blob in enumerate(case["blobs"]):
            pred_paths.append(folder / f"pred{k}.jsonl")
            pred_paths[-1].write_bytes(blob)
        report = scoring.score(pred_paths, truth_path)
        truth, pred = case["truth"], case["pred"]

        expected_rule = reference_score(truth, pred)
        expected_major = reference_score(without_rare(truth), without_rare(pred))
        assert abs(Fraction(report["rule_score"]) - expected_rule) < Fraction(1, 10 ** 9), number
        assert abs(Fraction(report["major8_score"]) - expected_major) < Fraction(1, 10 ** 9), number

        for code in OFFICIAL_CODES:
            fp = sorted(i for i in truth if pred[i] is not None and code in pred[i] and code not in truth[i])
            fn = sorted(i for i in truth if code in truth[i] and (pred[i] is None or code not in pred[i]))
            tp = sum(1 for i in truth if pred[i] is not None and code in pred[i] and code in truth[i])
            row = report["per_code"][code]
            assert (row["tp"], row["fp"], row["fn"]) == (tp, len(fp), len(fn)), (number, code)
            assert (row["support"], row["predicted"]) == (tp + len(fn), tp + len(fp)), (number, code)
            assert report["fp_ids"][code] == fp and report["fn_ids"][code] == fn, (number, code)

        n = len(case["ids"])
        n_valid = n - case["n_invalid"] - case["n_missing"]
        assert (report["n_images"], report["n_valid"], report["n_invalid"], report["n_missing"], report["n_stray"]) == (
            n, n_valid, case["n_invalid"], case["n_missing"], case["n_stray"]), number
        e06_files = {str(path) for path, e06 in zip(pred_paths, case["alone_e06"]) if e06}
        assert set(report["file_errors"]) == e06_files, number
        assert all(reason == scoring.NO_VALID_ERROR for reason in report["file_errors"].values()), number
        assert bool(report["file_error"]) == (n_valid == 0 or bool(e06_files)), number
        assert report["n_exact_match"] == sum(1 for i in truth if pred[i] is not None and set(pred[i]) == set(truth[i])), number
        assert sum(sum(row.values()) for row in report["status_confusion"].values()) == n, number
        assert sum(row["no_prediction"] for row in report["status_confusion"].values()) == n - n_valid, number
        assert report["status_confusion"]["hazard"]["hazard"] == sum(1 for i in truth if truth[i] and pred[i]), number

        gaps = [(abs(case["truth_risk"][i][code][0] - case["pred_risk"][i][code][0]),
                 abs(case["truth_risk"][i][code][1] - case["pred_risk"][i][code][1]))
                for i in truth if pred[i] is not None for code in pred[i] if code in truth[i]]
        risk = report["risk_agreement"]
        assert risk["n"] == len(gaps) == sum(row["tp"] for row in report["per_code"].values()), number
        if gaps:
            assert risk["likelihood_exact"] == sum(1 for gap in gaps if gap[0] == 0) / len(gaps), number
            assert risk["likelihood_within1"] == sum(1 for gap in gaps if gap[0] <= 1) / len(gaps), number
            assert risk["severity_exact"] == sum(1 for gap in gaps if gap[1] == 0) / len(gaps), number
            assert risk["severity_within1"] == sum(1 for gap in gaps if gap[1] <= 1) / len(gaps), number
        else:
            assert risk["likelihood_exact"] is None and risk["severity_within1"] is None, number

        seen["invalid"] += case["n_invalid"] > 0
        seen["missing"] += case["n_missing"] > 0
        seen["stray"] += case["n_stray"] > 0
        seen["several_files"] += len(case["blobs"]) > 1
        seen["empty"] += not report["rule_codes"]
        seen["rare_changes_score"] += expected_rule != expected_major
        seen["no_valid_line"] += n_valid == 0
        seen["imperfect"] += 0 < expected_rule < 70
        seen["one_file_e06_others_scored"] += bool(e06_files) and n_valid > 0
        seen["cut_line_names_a_missing_photo"] += case["cut_names_missing"]
    # The random cases must actually exercise the branches they are meant to cover.
    assert seen["invalid"] >= 100 and seen["missing"] >= 60 and seen["stray"] >= 100, seen
    assert seen["several_files"] >= 150 and seen["imperfect"] >= 150, seen
    assert seen["empty"] >= 5 and seen["rare_changes_score"] >= 40 and seen["no_valid_line"] >= 5, seen
    assert seen["one_file_e06_others_scored"] >= 40 and seen["cut_line_names_a_missing_photo"] >= 1, seen


# ----------------------------------------------------------------------------- edges

def test_empty_case_scores_zero_with_no_codes_in_the_average(tmp_path):
    # No code in truth or prediction: nothing to average. Defined as Macro F1 0 -> score 0, and the
    # list of averaged codes is empty so the case cannot be mistaken for a real 0.
    report = run(tmp_path, [clear_line(P[1]), clear_line(P[2])], [clear_line(P[1]), clear_line(P[2])])
    assert report["rule_score"] == 0.0 and report["major8_score"] == 0.0
    assert report["rule_codes"] == [] and report["major8_codes"] == []
    assert all(row["f1"] is None for row in report["per_code"].values())
    assert report["exact_match"] == 1.0
    assert report["risk_agreement"] == {"likelihood_exact": None, "likelihood_within1": None, "severity_exact": None,
                                        "severity_within1": None, "n": 0}
    assert any("코드가 하나도 없으면" in text for text in report["assumptions"])

    # Only rare codes in play: rule has a code to average (FN -> 0), major8 has none (-> 0 by the same definition).
    rare_only = run(tmp_path, [line(P[1], ["thermal_weather"])], [clear_line(P[1])])
    assert rare_only["rule_score"] == 0.0 and rare_only["rule_codes"] == ["thermal_weather"]
    assert rare_only["major8_score"] == 0.0 and rare_only["major8_codes"] == []


def test_truth_file_must_be_valid(tmp_path):
    pred = write(tmp_path / "pred.jsonl", [line(P[1], ["fall_height"])])
    with pytest.raises(scoring.ScoringInputError, match="위험성 수준 오류"):
        scoring.score([pred], write(tmp_path / "t1.jsonl", [wrong_band_line(P[1], ["fall_height"])]))
    with pytest.raises(scoring.ScoringInputError, match="두 번 이상"):
        scoring.score([pred], write(tmp_path / "t2.jsonl", [line(P[1], ["fall_height"]), clear_line(P[1])]))
    with pytest.raises(scoring.ScoringInputError, match="스키마 오류"):    # a raw training line: image_id is not 32 hex
        scoring.score([pred], write(tmp_path / "t3.jsonl", [line("S16C159", ["fall_height"])]))
    broken = tmp_path / "t4.jsonl"
    broken.write_bytes(dump([line(P[1], ["fall_height"])]) + b"{not json}\n")
    with pytest.raises(scoring.ScoringInputError, match="2행"):
        scoring.score([pred], broken)
    empty = tmp_path / "t5.jsonl"
    empty.write_bytes(b"\n")
    with pytest.raises(scoring.ScoringInputError, match="비어"):
        scoring.score([pred], empty)
    with pytest.raises(scoring.ScoringInputError, match="예측 파일"):
        scoring.score([], write(tmp_path / "t6.jsonl", [line(P[1], ["fall_height"])]))


def test_manifest_limits_the_photos_scored(tmp_path):
    truth = [line(P[1], ["fall_height"]), line(P[2], ["slip_trip"]), line(P[3], ["other"])]
    pred = [line(P[1], ["fall_height"]), line(P[2], ["slip_trip"]), line(P[3], ["fire_explosion"])]
    # All three photos: fall 1, slip 1, other FN -> 0, fire FP -> 0. Macro = 2/4 -> 35.
    assert run(tmp_path, truth, pred)["rule_score"] == 35.0
    # Manifest = P1 and P2 only: fall 1, slip 1 -> 70. The P3 line is outside the manifest: a stray line.
    part = run(tmp_path, truth, pred, manifest_ids=[P[1], P[2]])
    assert part["rule_score"] == 70.0 and part["n_images"] == 2 and part["n_stray"] == 1
    assert part["stray"][0]["line"] == 3 and "manifest" in part["stray"][0]["reason"]
    assert part["inputs"]["n_truth"] == 3 and part["inputs"]["manifest_given"] is True
    with pytest.raises(scoring.ScoringInputError, match="정답 파일에 없습니다"):
        run(tmp_path, truth, pred, manifest_ids=[P[1], P[9]])
    with pytest.raises(scoring.ScoringInputError, match="두 번 이상"):
        run(tmp_path, truth, pred, manifest_ids=[P[1], P[1]])


def test_stray_lines_are_counted_and_located(tmp_path):
    truth = write(tmp_path / "truth.jsonl", [line(P[1], ["fall_height"]), clear_line(P[2])])
    first = tmp_path / "a.jsonl"
    first.write_bytes(dump([line(P[1], ["fall_height"])]) + b"{not json}\n")
    second = write(tmp_path / "b.jsonl", [clear_line(P[2]), line(P[8], ["other"])])
    report = scoring.score([first, second], truth)
    # Stray lines do not touch the score: fall TP1 -> 70.
    assert report["rule_score"] == 70.0 and report["n_stray"] == 2 and report["n_invalid"] == 0
    assert report["stray"] == [{"file": str(first), "line": 2, "reason": "JSON 으로 읽을 수 없는 줄"},
                               {"file": str(second), "line": 2, "reason": "manifest 에 없는 image_id"}]


def test_prediction_file_that_is_not_utf8_scores_zero(tmp_path):
    truth = write(tmp_path / "truth.jsonl", [line(P[1], ["fall_height"])])
    pred = tmp_path / "pred.jsonl"
    pred.write_bytes(json.dumps(line(P[1], ["fall_height"]), ensure_ascii=False).encode("cp949") + b"\n")
    report = scoring.score([pred], truth)
    # The server treats this as E06 (whole run 0). Here: every photo is "no prediction" -> fall FN1 -> 0.
    assert "UTF-8" in report["file_error"]
    assert report["rule_score"] == 0.0 and report["n_valid"] == 0 and report["n_invalid"] == 1
    assert report["file_errors"] == {str(pred): report["file_error"]}   # one file: the reason alone, no file name


def test_line_over_one_mebibyte_is_no_prediction(tmp_path):
    truth = write(tmp_path / "truth.jsonl", [line(P[1], ["fall_height"]), line(P[2], ["slip_trip"])])
    pred = tmp_path / "pred.jsonl"
    padded = json.dumps(line(P[1], ["fall_height"]), ensure_ascii=False).encode("utf-8") + b" " * 2 ** 20
    pred.write_bytes(padded + b"\n" + dump([line(P[2], ["slip_trip"])]))
    report = scoring.score([pred], truth)
    # P1's line is right but longer than 1 MiB: fall FN1 -> 0; slip TP1 -> 1. Macro 1/2 -> 35.
    assert report["rule_score"] == 35.0 and report["n_invalid"] == 1 and report["n_missing"] == 0
    assert "1 MiB" in report["invalid"][P[1]]


def test_idmap_adds_sample_ids(tmp_path):
    idmap = tmp_path / "idmap.csv"
    idmap.write_text("image_id,sample_id,fold,group_id,source_image,width,height\n"
                     f"{P[1]},S1C001,0,g1,images/000001.png,10,10\n{P[2]},S1C002,1,g2,images/000002.png,10,10\n",
                     encoding="utf-8")
    truth = [line(P[1], ["fall_height"]), line(P[2], ["slip_trip"])]
    report = run(tmp_path, truth, [line(P[1], ["other"]), clear_line(P[2])], idmap_path=idmap)
    assert report["fp_ids"]["other"] == [P[1]] and report["fp_sample_ids"]["other"] == ["S1C001"]
    assert report["fn_sample_ids"]["fall_height"] == ["S1C001"] and report["fn_sample_ids"]["slip_trip"] == ["S1C002"]
    assert "S1C002" in scoring.format_markdown(report)
    with pytest.raises(scoring.ScoringInputError, match="idmap 에 없는"):
        run(tmp_path, truth + [clear_line(P[3])], [clear_line(P[3])], idmap_path=idmap)


def test_score_code_sets_rejects_unknown_input():
    with pytest.raises(scoring.ScoringInputError):
        scoring.score_code_sets({P[1]: ["collision_contact"]}, {})
    with pytest.raises(scoring.ScoringInputError):
        scoring.score_code_sets({P[1]: []}, {P[2]: []})
    # A missing key and None are both "no prediction": fall FN1 -> 0.
    assert scoring.score_code_sets({P[1]: ["fall_height"]}, {})["rule_score"] == 0.0
    assert scoring.score_code_sets({P[1]: ["fall_height"]}, {P[1]: None})["status_confusion"]["hazard"]["no_prediction"] == 1


# ----------------------------------------------------------------------------- regressions of verifier pass 2 (S2-1 .. S2-6)

def kit_count(tmp_path, ids, raw):
    """N of "유효 결과 N/M" printed by the organiser's script for one submission.jsonl."""
    inp, out = tmp_path / "kit_input", tmp_path / "kit_output"
    inp.mkdir(), out.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    (out / "submission.jsonl").write_bytes(raw)
    return kitcheck.run_kit_script(inp, out).valid


def test_s2_1_each_file_loses_its_own_bom_once(tmp_path):
    bom = b"\xef\xbb\xbf"
    truth_lines = [line(P[1], ["fall_height"]), line(P[2], ["slip_trip"]), line(P[3], ["other"]), clear_line(P[4])]
    truth = write(tmp_path / "truth.jsonl", truth_lines)
    # Two BOMs: the kit removes one and cannot read line 1 (P1). fall FN1 -> 0, slip 1, other 1 -> 2/3 -> 46.666...
    twice = tmp_path / "twice.jsonl"
    twice.write_bytes(bom * 2 + dump(truth_lines))
    assert kit_count(tmp_path, [P[1], P[2], P[3], P[4]], twice.read_bytes()) == 3
    report = scoring.score([twice], truth)
    assert report["n_valid"] == 3 and report["rule_score"] == pytest.approx(140 / 3, abs=1e-12)
    assert report["stray"] == [{"file": str(twice), "line": 1, "reason": "JSON 으로 읽을 수 없는 줄"}]
    # Second file of a pool: its first line (P3) is the one lost; the first file's single BOM costs nothing.
    first = tmp_path / "first.jsonl"
    first.write_bytes(bom + dump(truth_lines[:2]))
    second = tmp_path / "second.jsonl"
    second.write_bytes(bom * 2 + dump(truth_lines[2:]))
    pooled = scoring.score([first, second], truth)
    assert pooled["n_valid"] == 3 and list(pooled["invalid"]) == [P[3]] and not pooled["file_errors"]
    assert pooled["stray"] == [{"file": str(second), "line": 1, "reason": "JSON 으로 읽을 수 없는 줄"}]
    assert pooled["rule_score"] == pytest.approx(140 / 3, abs=1e-12)


def test_s2_2_each_file_is_judged_as_its_own_run(tmp_path):
    truth_lines = [line(P[k], ["fall_height"] if k % 2 else ["slip_trip"]) for k in range(1, 7)]
    truth = write(tmp_path / "truth.jsonl", truth_lines)
    parts = [truth_lines[0:2], truth_lines[2:4], truth_lines[4:6]]
    good = [write(tmp_path / f"good{k}.jsonl", part) for k, part in enumerate(parts)]
    # Without the third file P5 (fall) and P6 (slip) have no line: fall TP2 FN1 -> 4/5, slip the same -> 56.
    reference = scoring.score(good[:2], truth)
    assert reference["rule_score"] == pytest.approx(56.0) and reference["n_valid"] == 4

    not_utf8 = tmp_path / "not_utf8.jsonl"
    not_utf8.write_bytes(dump(parts[2]) + b"\xff")
    cut = tmp_path / "cut.jsonl"
    cut.write_bytes(b"".join(json.dumps(x, ensure_ascii=False).encode("utf-8")[:-2] + b"\n" for x in parts[2]))
    stops_kit = tmp_path / "stops_kit.jsonl"
    stops_kit.write_bytes(dump(parts[2]) + b'{"image_id": ["x"]}\n')
    for bad, reason_part in ((not_utf8, "UTF-8"), (cut, scoring.NO_VALID_ERROR), (stops_kit, "목록·객체")):
        report = scoring.score(good[:2] + [bad], truth)
        # The other files stay scorable: the same numbers as without the bad file.
        for key in ("rule_score", "major8_score", "n_valid", "per_code", "status_confusion"):
            assert report[key] == reference[key], (bad.name, key)
        assert list(report["file_errors"]) == [str(bad)] and reason_part in report["file_errors"][str(bad)], bad.name
        assert report["file_error"] == f"{bad}: {report['file_errors'][str(bad)]}", bad.name
        # Its photos are invalid (their line is there but unusable), each reason names the file.
        assert report["n_missing"] == 0 and list(report["invalid"]) == [P[5], P[6]], bad.name
        assert all(str(bad) in reason for reason in report["invalid"].values()), bad.name
        assert str(bad) in scoring.format_table(report).splitlines()[0], bad.name
        assert str(bad) in scoring.format_markdown(report), bad.name
    # A cross-file duplicate is still void in both files, and no single file is E06 because of it.
    again = scoring.score(good + [write(tmp_path / "again.jsonl", parts[2][:1])], truth)
    assert list(again["invalid"]) == [P[5]] and not again["file_errors"] and not again["file_error"]


def test_s2_3_photo_with_only_an_unreadable_line_is_invalid_not_missing(tmp_path):
    ids = [P[k] for k in range(1, 6)]
    truth = write(tmp_path / "truth.jsonl", [line(i, ["fall_height"]) for i in ids])
    texts = [json.dumps(line(i, ["fall_height"]), ensure_ascii=False) for i in ids]
    texts[0] = texts[0][:-5]                                                           # P1: cut off
    texts[1] = texts[1].replace('"schema_version": "1.0",', '"schema_version": "1.0", "schema_version": "1.0",', 1)  # P2
    texts.append(texts[4][:-3])                                                        # P5: valid line plus a cut copy
    del texts[2]                                                                       # P3: no line at all
    pred = tmp_path / "pred.jsonl"
    pred.write_bytes(("\n".join(texts) + "\n").encode("utf-8"))
    report = scoring.score([pred], truth)
    assert (report["n_valid"], report["n_invalid"], report["n_missing"], report["n_stray"]) == (2, 2, 1, 3)
    assert report["missing_ids"] == [P[3]] and list(report["invalid"]) == [P[1], P[2]]
    assert f"{pred} 1행" in report["invalid"][P[1]] and f"{pred} 2행" in report["invalid"][P[2]]
    # Validity stays the kit's: P4 and P5 only.
    assert kit_count(tmp_path, ids, pred.read_bytes()) == report["n_valid"] == 2


def test_s2_6_input_errors_exit_2_without_a_traceback(tmp_path, capsys):
    truth = write(tmp_path / "truth.jsonl", [line(P[1], ["fall_height"]), clear_line(P[2])])
    base = ["--pred", str(truth), "--truth", str(truth)]
    idmap = tmp_path / "idmap.csv"
    idmap.write_bytes(b"image_id,sample_id\n" + P[1].encode() + b",\xff\xfe\n")
    manifest_list, manifest_number = tmp_path / "m_list.jsonl", tmp_path / "m_number.jsonl"
    manifest_list.write_text('{"image_id": ["x"]}\n', encoding="utf-8")
    manifest_number.write_text('{"image_id": 5}\n{"image_id": "zz"}\n', encoding="utf-8")
    deep = tmp_path / "deep.jsonl"
    deep.write_bytes(truth.read_bytes() + b"[" * 100000 + b"]" * 100000 + b"\n")
    cases = {
        "idmap_not_utf8": base + ["--idmap", str(idmap)],
        "manifest_id_is_a_list": base + ["--manifest", str(manifest_list)],
        "manifest_id_is_a_number": base + ["--manifest", str(manifest_number)],
        "truth_line_nested_too_deep": ["--pred", str(truth), "--truth", str(deep)],
        "json_below_a_file": base + ["--json", str(truth / "out.json")],
        "md_below_a_file": base + ["--md", str(truth / "out.md")],
    }
    for name, argv in cases.items():
        assert scoring.main(argv) == 2, name
        assert capsys.readouterr().err.startswith("오류:"), name
    with pytest.raises(scoring.ScoringInputError, match="문자열이 아닙니다"):
        scoring.score([truth], truth, manifest_ids=[["x"]])


# ----------------------------------------------------------------------------- regressions of verifier pass 3 (ADV3-2, ADV3-3)

def test_adv3_2_line_that_stops_the_kit_after_the_count_is_only_invalid(tmp_path):
    truth_lines = [line(P[1], ["fall_height"]), line(P[2], ["slip_trip"]), clear_line(P[3])]
    truth = write(tmp_path / "truth.jsonl", truth_lines)
    texts = [json.dumps(x, ensure_ascii=False) for x in truth_lines]
    texts[1] = texts[1].replace('"status": "hazard"', '"status": "\\ud800"')
    pred = tmp_path / "pred.jsonl"
    pred.write_bytes(("\n".join(texts) + "\n").encode("utf-8"))
    # The organiser script prints "유효 결과 2/3", then dies quoting the surrogate: exit 1, not E06's 20,
    # and kit_local/run_local.sh maps only 20 to E06.
    inp, out = tmp_path / "kit_input", tmp_path / "kit_output"
    inp.mkdir(), out.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": P[k]}) + "\n" for k in (1, 2, 3)), encoding="utf-8")
    (out / "submission.jsonl").write_bytes(pred.read_bytes())
    kit = kitcheck.run_kit_script(inp, out)
    assert (kit.exit_code, kit.valid, kit.total) == (1, 2, 3) and "UnicodeEncodeError" in kit.stdout
    # So the file is a normal run with one invalid line: fall 1, slip FN1 -> 0 -> 35.
    report = scoring.score([pred], truth)
    assert (report["file_error"], report["file_errors"]) == ("", {})
    assert report["n_valid"] == kit.valid and list(report["invalid"]) == [P[2]] and report["n_missing"] == 0
    assert report["rule_score"] == pytest.approx(35.0, abs=1e-12)
    assert not scoring._e06_lines(report)
    # The docstring and the assumptions limit "a line that stops the kit script" to the case before the count.
    assert "before it prints" in scoring.__doc__ and "집계 전에" in " ".join(scoring.ASSUMPTIONS)


def test_adv3_3_repeated_pred_flag_scores_every_file(tmp_path, capsys):
    truth_lines = [line(P[k], ["fall_height"] if k % 2 else ["slip_trip"]) for k in range(1, 7)]
    truth = write(tmp_path / "truth.jsonl", truth_lines)
    a, b, c = (write(tmp_path / f"{name}.jsonl", truth_lines[2 * k:2 * k + 2]) for k, name in enumerate("abc"))
    out_json = tmp_path / "report.json"
    # "--pred A --pred B C" used to keep only "B C" (argparse store), and A's photos counted as missing.
    assert scoring.main(["--pred", str(a), "--pred", str(b), str(c), "--truth", str(truth), "--json", str(out_json)]) == 0
    capsys.readouterr()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["inputs"]["pred"] == [str(a), str(b), str(c)]
    assert (saved["rule_score"], saved["n_valid"], saved["n_missing"]) == (70.0, 6, 0)
    assert saved == scoring.score([a, b, c], truth)


# ----------------------------------------------------------------------------- command line

def test_cli_prints_table_and_writes_identical_files_on_rerun(tmp_path, capsys):
    truth = write(tmp_path / "truth.jsonl", [line(i, codes) for i, codes in G_TRUTH.items()])
    pred = write(tmp_path / "pred.jsonl", [line(i, codes, G_PRED_RISK.get(i)) for i, codes in G_PRED.items()])
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps({"image_id": i}) + "\n" for i in G_TRUTH), encoding="utf-8")
    outputs = []
    for attempt in ("first", "second"):
        out_json, out_md = tmp_path / attempt / "score.json", tmp_path / attempt / "score.md"
        code = scoring.main(["--pred", str(pred), "--truth", str(truth), "--manifest", str(manifest),
                             "--json", str(out_json), "--md", str(out_md)])
        assert code == 0
        outputs.append((capsys.readouterr().out, out_json.read_bytes(), out_md.read_bytes()))
    assert outputs[0] == outputs[1]                      # no clock, no ordering by hash
    table, json_bytes, md_bytes = outputs[0]
    assert "규정 점수" in table and "40.8333" in table and "주요 8코드 점수" in table and "가정:" in table
    saved = json.loads(json_bytes)
    assert saved == scoring.score([pred], truth, manifest_ids=list(G_TRUTH))
    assert saved["rule_score"] == pytest.approx(490 / 12, abs=1e-12) and saved["assumptions"]
    md = md_bytes.decode("utf-8")
    assert "| 규정 점수 (Macro F1 × 70, 11개 코드) | 40.8333 |" in md and "## 가정" in md
    assert "| slip_trip | 같은 높이에서 미끄러짐·걸림 | 3 | 3 | 2 | 1 | 1 | 0.6667 |" in md


def test_cli_one_line_command_and_exit_code_for_bad_truth(tmp_path):
    truth = write(tmp_path / "truth.jsonl", [line(P[1], ["fall_height"]), clear_line(P[2])])
    pred = write(tmp_path / "pred.jsonl", [line(P[1], ["fall_height"]), clear_line(P[2])])
    command = [sys.executable, "-m", "kw.scoring", "--pred", str(pred), "--truth"]
    good = subprocess.run(command + [str(truth)], cwd=REPO, capture_output=True, text=True, encoding="utf-8")
    assert good.returncode == 0 and "70.0000" in good.stdout, good.stderr
    bad_truth = write(tmp_path / "bad.jsonl", [wrong_band_line(P[1], ["fall_height"])])
    bad = subprocess.run(command + [str(bad_truth)], cwd=REPO, capture_output=True, text=True, encoding="utf-8")
    assert bad.returncode == 2 and bad.stderr.startswith("오류:") and not bad.stdout
