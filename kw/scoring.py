"""Local scorer for the 70-point quantitative part of the leaderboard (contract C5). Dev-only (not shipped).

    .venv/bin/python -m kw.scoring --pred P.jsonl [P2.jsonl ...] --truth T.jsonl \
        [--manifest M.jsonl] [--idmap data/val/idmap.csv] [--json out.json] [--md out.md]

Rule text (binding): "출력 1번 위험 유형의 Macro F1 x 70. 코드별로 전체 사진의 F1 = 2TP/(2TP+FP+FN)을
구하고, 정답 또는 예측에 한 번이라도 나온 코드만 평균합니다 (정답에 없는 코드를 예측하면 그 코드는 F1 0)".
A photo's predicted codes are the keys of its "hazards" object; a no_visible_hazard photo has none.

Definitions used here (the ones the rule text leaves open are repeated in report["assumptions"]):

* Photos scored: the manifest ids when given, otherwise every image_id of the truth file.
* Several prediction files are read as separate server runs, then their lines are pooled and scored
  ONCE. Each file is first judged alone by kw.kitcheck.validate_bytes, against every photo of the
  truth file (the manifest of that run is not known here); its E06 condition goes to
  report["file_errors"][file name]: not UTF-8, a line that stops the kit script before it prints
  "유효 결과 N/M" (an image_id that is a list or an object), or no valid line. A line that stops the
  script only after the count (it dies printing a reason that quotes a lone surrogate) is not one of
  them: the count is out, kit_local/run_local.sh calls only exit code 20 E06, and the rules void
  that line alone, so such a file is scored as usual with that line invalid.
  A file of the first two kinds cannot be read line by line and adds no line to the pool. Each
  other file loses its own BOM once, as its own run would, and validity of the pool is decided by
  kw.kitcheck.validate_bytes, so an image_id that occurs in two files is a duplicate and both lines
  are invalid, exactly as inside one file. report["file_error"] is non-empty when any file has an
  E06 condition or the pool has no valid line.
* No prediction: a line kw.kitcheck calls invalid, or a manifest id without a line, predicts no
  code. Every true code of that photo becomes a false negative.
* n_missing / missing_ids: manifest ids that no line names. kw.kitcheck (like the kit) also calls a
  photo "줄 없음" when its only line cannot be read (cut off, duplicate key) or sits in a file that
  was not read; such a photo is moved to n_invalid / invalid when its image_id is written in that
  line or file. The id is found with a regular expression for this split only; it never makes a
  line valid.
* Empty case: when no code occurs in truth or prediction there is nothing to average. Macro F1 is
  then defined as 0.0 (score 0.0) and `rule_codes` / `major8_codes` is the empty list.
* per_code[code]["f1"] is None for a code that occurs in neither truth nor prediction: it is not
  part of the average, and None keeps it from being averaged in by mistake.
* major8_score: the same formula after removing the three rare codes from truth and predictions.
  A local diagnostic, not a server score.
* exact_match: share of photos whose VALID line has exactly the true code set. A photo without a
  valid line never matches, also when its truth is no_visible_hazard.
* risk_agreement: over true-positive hazards (code in truth and in the valid prediction of the
  same photo), how often the likelihood / severity scores are equal or within 1.
"""

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

from kw import kitcheck
from kw.rt.codes import ALL_CODES, KOREAN_NAME, MAJOR_CODES, RARE_CODES

FULL_MARKS = 70
BOM = b"\xef\xbb\xbf"
NO_PREDICTION = "no_prediction"
STATUSES = ("hazard", "no_visible_hazard")
# Wording of kw.kitcheck; tests/test_scoring.py fails if kitcheck ever words them differently.
MISSING_REASON = "예측 없음(줄 없음)"      # a manifest id with no line kw.kitcheck can tie to it
NO_VALID_ERROR = "유효한 결과가 없습니다"   # E06 of a file whose lines are readable but none is valid
# Diagnostic only (the missing / invalid split): the image_id written in a line kw.kitcheck could not read.
IMAGE_ID_IN_TEXT = re.compile(r'"image_id"\s*:\s*"([0-9a-f]{32})"')
MD_LIST_LIMIT = 20   # ids listed per item in the Markdown report; the JSON report always has all of them

ASSUMPTIONS = (
    "kw.kitcheck 가 무효로 본 줄과 manifest 에 있는데 줄이 없는 사진은 '예측 없음'(코드 0개)으로 채점했다. "
    "그 사진의 정답 코드는 모두 FN 이 된다. 규정의 '그 줄만 무효'·'그 사진은 예측 없음(0점)'을 이렇게 읽은 것이고, "
    "서버가 실제로 이렇게 계산하는지는 확인하지 못했다.",
    "정답에도 예측에도 코드가 하나도 없으면 평균할 코드가 없다. 이때 Macro F1 은 0 으로 둔다 "
    "(규정에 정의가 없어 낮은 쪽으로 잡았다).",
    "예측 파일 하나를 서버 실행 한 번으로 본다. 파일이 UTF-8 이 아니거나, 운영진 스크립트를 '유효 결과' 집계 전에 "
    "멈추게 하는 줄(image_id 가 목록·객체)이 있거나, "
    "유효한 줄이 하나도 없으면 그 실행은 0점(E06)이다. 파일별 사유는 file_errors 에, 요약은 file_error 에 적는다. "
    "앞의 두 경우는 그 파일의 줄을 하나도 채점에 넣지 않으므로 그 파일의 사진은 모두 예측 없음이 된다. "
    "유효한 줄이 있는지는 정답 파일의 사진 전체를 기준으로 본다(그 실행의 manifest 는 여기서 알 수 없다).",
    "major8_score 는 희귀 코드 3개(" + ", ".join(RARE_CODES) + ")를 정답과 예측 양쪽에서 뺀 로컬 참고값이다. "
    "서버 점수가 아니다.",
    "LLM 평가 30점은 이 채점기에 없다. rule_score 의 만점은 70 이다.",
)


class ScoringInputError(ValueError):
    """The truth file, manifest or idmap cannot be used. Never raised for a bad prediction file."""


# --------------------------------------------------------------------------- the formula

def _code_set(codes, image_id):
    codes = frozenset(codes)
    unknown = sorted(codes - set(ALL_CODES))
    if unknown:
        raise ScoringInputError(f"{image_id}: 위험 유형 코드가 아닙니다 {unknown}")
    return codes


def macro_f1(per_code, codes):
    """Mean F1 over the codes in `codes` that occur in truth or prediction -> (macro, codes used).

    Returns (0.0, []) when none of them occurs (the empty case, see the module docstring).
    """
    used = [code for code in codes if per_code[code]["f1"] is not None]
    if not used:
        return 0.0, used
    return math.fsum(per_code[code]["f1"] for code in used) / len(used), used


def score_code_sets(truth_codes, pred_codes):
    """Score code sets directly (no files, no validity check).

    truth_codes: {image_id: iterable of codes}; an empty iterable is a no_visible_hazard photo.
                 Its keys are the photos scored.
    pred_codes:  {image_id: iterable of codes, or None}; None or a missing key is "no prediction".
    """
    ids = sorted(truth_codes)
    extra = sorted(set(pred_codes) - set(ids))
    if extra:
        raise ScoringInputError(f"정답에 없는 image_id 의 예측이 {len(extra)}건 있습니다 (예: {extra[0]})")
    truth = {i: _code_set(truth_codes[i], i) for i in ids}
    pred = {i: None if pred_codes.get(i) is None else _code_set(pred_codes[i], i) for i in ids}

    per_code, fp_ids, fn_ids = {}, {}, {}
    for code in ALL_CODES:
        tp = sum(1 for i in ids if code in truth[i] and pred[i] is not None and code in pred[i])
        fp_ids[code] = [i for i in ids if code not in truth[i] and pred[i] is not None and code in pred[i]]
        fn_ids[code] = [i for i in ids if code in truth[i] and (pred[i] is None or code not in pred[i])]
        fp, fn = len(fp_ids[code]), len(fn_ids[code])
        denominator = 2 * tp + fp + fn
        per_code[code] = {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / denominator if denominator else None,
                          "support": tp + fn, "predicted": tp + fp}

    rule_macro, rule_codes = macro_f1(per_code, ALL_CODES)
    major_macro, major_codes = macro_f1(per_code, MAJOR_CODES)

    confusion = {t: {p: 0 for p in STATUSES + (NO_PREDICTION,)} for t in STATUSES}
    n_exact = 0
    for i in ids:
        true_status = "hazard" if truth[i] else "no_visible_hazard"
        if pred[i] is None:
            confusion[true_status][NO_PREDICTION] += 1
            continue
        confusion[true_status]["hazard" if pred[i] else "no_visible_hazard"] += 1
        n_exact += pred[i] == truth[i]

    return {
        "rule_score": rule_macro * FULL_MARKS,
        "major8_score": major_macro * FULL_MARKS,
        "rule_macro_f1": rule_macro,
        "major8_macro_f1": major_macro,
        "rule_codes": rule_codes,
        "major8_codes": major_codes,
        "per_code": per_code,
        "fp_ids": fp_ids,
        "fn_ids": fn_ids,
        "n_images": len(ids),
        "status_confusion": confusion,
        "exact_match": n_exact / len(ids) if ids else None,
        "n_exact_match": n_exact,
    }


def risk_agreement(truth, valid, ids):
    """Agreement of likelihood / severity scores over true-positive hazards (2nd-stage diagnostic)."""
    gaps = []
    for i in ids:
        if i not in valid:
            continue
        for code in sorted(set(truth[i]["hazards"]) & set(valid[i]["hazards"])):
            true_risk, pred_risk = truth[i]["hazards"][code]["risk_level"], valid[i]["hazards"][code]["risk_level"]
            gaps.append((abs(true_risk["likelihood"]["score"] - pred_risk["likelihood"]["score"]),
                         abs(true_risk["severity"]["score"] - pred_risk["severity"]["score"])))

    def rate(axis, tolerance):
        return sum(1 for gap in gaps if gap[axis] <= tolerance) / len(gaps) if gaps else None

    return {"likelihood_exact": rate(0, 0), "likelihood_within1": rate(0, 1),
            "severity_exact": rate(1, 0), "severity_within1": rate(1, 1), "n": len(gaps)}


# --------------------------------------------------------------------------- reading files

def load_truth(path):
    """Read a truth file (C1 format, contract C3) -> {image_id: object} in file order.

    Every line must be valid under kw.kitcheck; anything else raises ScoringInputError.
    """
    raw = Path(path).read_bytes()
    body = raw[len(BOM):] if raw.startswith(BOM) else raw
    ids = []
    for n, line in enumerate(body.split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            image_id = json.loads(line.decode("utf-8"))["image_id"]
        except (ValueError, KeyError, TypeError, RecursionError) as exc:   # UnicodeDecodeError is a ValueError
            raise ScoringInputError(f"정답 파일 {path} {n}행에서 image_id 를 읽을 수 없습니다 ({type(exc).__name__})")
        if not isinstance(image_id, str):
            raise ScoringInputError(f"정답 파일 {path} {n}행의 image_id 가 문자열이 아닙니다")
        ids.append(image_id)
    if not ids:
        raise ScoringInputError(f"정답 파일 {path} 이 비어 있습니다")
    ids = list(dict.fromkeys(ids))   # a repeated id stays once here and is reported as a duplicate below
    check = kitcheck.validate_bytes(ids, raw)
    problems = [f"{image_id}: {reason}" for image_id, reason in check.invalid.items()]
    problems += [f"{n}행: {reason}" for n, reason in check.stray]
    if problems:
        shown = "; ".join(problems[:5])
        raise ScoringInputError(f"정답 파일 {path} 에 유효하지 않은 줄이 {len(problems)}건 있습니다 → {shown}")
    return {image_id: check.valid[image_id] for image_id in ids}


def read_manifest_ids(path):
    """image_ids of a manifest.jsonl (or of the manifest.jsonl inside an input directory)."""
    path = Path(path)
    if path.is_dir():
        path = path / "manifest.jsonl"
    try:
        ids = [json.loads(line)["image_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise ScoringInputError(f"manifest {path} 를 읽을 수 없습니다 ({type(exc).__name__})")
    _require_string_ids(ids, f"manifest {path}")
    return ids


def _require_string_ids(ids, where):
    bad = [n for n, image_id in enumerate(ids, 1) if not isinstance(image_id, str)]
    if bad:
        raise ScoringInputError(f"{where} 의 image_id 가 문자열이 아닙니다 ({len(bad)}건, 예: {bad[0]}번째)")


def read_idmap(path):
    """data/val/idmap.csv -> {image_id: sample_id}."""
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ScoringInputError(f"idmap {path} 를 읽을 수 없습니다 ({type(exc).__name__})")
    if not rows or "image_id" not in rows[0] or "sample_id" not in rows[0]:
        raise ScoringInputError(f"idmap {path} 에 image_id, sample_id 열이 없습니다")
    return {row["image_id"]: row["sample_id"] for row in rows}


def read_predictions(pred_paths, truth_ids):
    """Read prediction files as separate server runs and pool their lines.

    Returns (pooled bytes, [(file name, number of lines)] of the pooled files, file_errors, unread):
    file_errors maps a file name to the E06 reason its own run would get, judged by kw.kitcheck
    against `truth_ids`; unread maps the name of a file that adds no line (not UTF-8, or a line that
    stops the kit script before the count) to its bytes, kept for the diagnostics only.

    The pooled bytes start with an empty line and join the other files with one newline, so every
    line keeps its place (_locate maps it back). Each file's own BOM is removed here, once, as its own
    run would remove it; the empty first line keeps kw.kitcheck.validate_bytes from removing a second
    one, so a file that starts with two BOMs keeps an unreadable first line, as on the server.
    """
    bodies, files, file_errors, unread = [], [], {}, {}
    for path in pred_paths:
        name, raw = str(path), Path(path).read_bytes()
        alone = kitcheck.validate_bytes(truth_ids, raw)
        if alone.file_error:
            file_errors[name] = alone.file_error
            if alone.file_error != NO_VALID_ERROR:
                unread[name] = raw
                continue
        body = raw[len(BOM):] if raw.startswith(BOM) else raw
        bodies.append(body)
        files.append((name, body.count(b"\n") + 1))
    return b"\n" + b"\n".join(bodies), files, file_errors, unread


def _locate(line_number, files):
    """Line number in the pooled bytes -> (file name, line number inside that file)."""
    line_number -= 1   # line 1 of the pool is the empty line read_predictions puts first
    for name, count in files:
        if line_number <= count:
            return name, line_number
        line_number -= count
    raise AssertionError("line number beyond the pooled lines")


def _split_missing(check, raw, files, unread, file_errors):
    """kw.kitcheck's verdict -> (missing ids, {invalid id: reason}, stray lines with their file and line).

    Diagnostic only, validity stays kw.kitcheck's: a photo kw.kitcheck reports without a line is moved
    from missing to invalid when its image_id is written in a line kw.kitcheck could not tie to a photo,
    or in a file that added no line.
    """
    missing = {i for i, reason in check.invalid.items() if reason == MISSING_REASON}
    invalid = {i: reason for i, reason in check.invalid.items() if reason != MISSING_REASON}
    lines = raw.split(b"\n")
    stray = []
    for line_number, reason in check.stray:
        name, local = _locate(line_number, files)
        stray.append({"file": name, "line": local, "reason": reason})
        for image_id in IMAGE_ID_IN_TEXT.findall(lines[line_number - 1].decode("utf-8")):
            if image_id in missing:
                missing.discard(image_id)
                invalid[image_id] = f"이 사진의 줄을 읽을 수 없음 ({name} {local}행: {reason})"
    for name, data in unread.items():
        for image_id in IMAGE_ID_IN_TEXT.findall(data.decode("utf-8", errors="replace")):
            if image_id in missing:
                missing.discard(image_id)
                invalid[image_id] = f"이 사진의 줄이 든 파일을 읽지 않음 ({name}: {file_errors[name]})"
    return sorted(missing), {i: invalid[i] for i in sorted(invalid)}, stray


# --------------------------------------------------------------------------- the scorer

def score(pred_paths, truth_path, manifest_ids=None, idmap_path=None):
    """Score prediction files against a truth file -> report dict (keys: contract C5 and the module docstring)."""
    if isinstance(pred_paths, (str, os.PathLike)):
        pred_paths = [pred_paths]
    pred_paths = list(pred_paths)
    if not pred_paths:
        raise ScoringInputError("예측 파일이 하나도 없습니다")

    truth = load_truth(truth_path)
    if manifest_ids is None:
        ids = list(truth)
    else:
        ids = list(manifest_ids)
        if not ids:
            raise ScoringInputError("manifest 에 사진이 없습니다")
        _require_string_ids(ids, "manifest")
        if len(set(ids)) != len(ids):
            raise ScoringInputError("manifest 에 같은 image_id 가 두 번 이상 있습니다")
        unknown = sorted(set(ids) - set(truth))
        if unknown:
            raise ScoringInputError(f"manifest 의 image_id {len(unknown)}개가 정답 파일에 없습니다 (예: {unknown[0]})")

    raw, files, file_errors, unread = read_predictions(pred_paths, list(truth))
    check = kitcheck.validate_bytes(ids, raw)

    report = score_code_sets(
        {i: truth[i]["hazards"] for i in ids},
        {i: check.valid[i]["hazards"] for i in ids if i in check.valid},
    )
    missing, invalid, stray = _split_missing(check, raw, files, unread, file_errors)
    if not file_errors:
        file_error = check.file_error   # e.g. no valid line among the manifest ids, or only cross-file duplicates
    elif len(pred_paths) == 1:
        file_error = next(iter(file_errors.values()))
    else:
        file_error = "; ".join(f"{name}: {reason}" for name, reason in file_errors.items())

    if idmap_path is not None:
        sample_of = read_idmap(idmap_path)
        absent = sorted(set(ids) - set(sample_of))
        if absent:
            raise ScoringInputError(f"idmap 에 없는 image_id 가 {len(absent)}개 있습니다 (예: {absent[0]})")
        report["fp_sample_ids"] = {code: [sample_of[i] for i in report["fp_ids"][code]] for code in ALL_CODES}
        report["fn_sample_ids"] = {code: [sample_of[i] for i in report["fn_ids"][code]] for code in ALL_CODES}

    report.update({
        "n_valid": check.n_valid,
        "n_invalid": len(invalid),
        "n_missing": len(missing),
        "n_stray": len(stray),
        "invalid": invalid,
        "missing_ids": missing,
        "stray": stray,
        "file_error": file_error,
        "file_errors": file_errors,
        "risk_agreement": risk_agreement(truth, check.valid, sorted(ids)),
        "assumptions": list(ASSUMPTIONS),
        "inputs": {"pred": [str(p) for p in pred_paths], "truth": str(truth_path),
                   "n_truth": len(truth), "manifest_given": manifest_ids is not None},
    })
    return report


# --------------------------------------------------------------------------- output

def _rate(value):
    return "-" if value is None else f"{100 * value:.1f}%"


def _average_note(macro, codes):
    if not codes:
        return "평균할 코드 없음 → 0 으로 처리"
    return f"Macro F1 {macro:.6f}, 평균에 든 코드 {len(codes)}개"


def _code_note(code, row):
    notes = [KOREAN_NAME[code]]
    if code in RARE_CODES:
        notes.append("희귀: major8 에서 제외")
    if row["f1"] is None:
        notes.append("평균 제외")
    return " · ".join(notes)


def _e06_lines(report):
    """One warning per file that would be E06 as its own run, or one for the whole input."""
    if len(report["inputs"]["pred"]) > 1 and report["file_errors"]:
        lines = []
        for name, reason in report["file_errors"].items():
            skipped = "" if reason == NO_VALID_ERROR else " (이 파일의 줄은 하나도 채점하지 않았다)"
            lines.append(f"{name} 을 서버에서 따로 돌렸다면 그 실행은 0점(E06): {reason}{skipped}")
        return lines
    return [f"서버라면 실행 전체 0점(E06): {report['file_error']}"] if report["file_error"] else []


def format_table(report):
    """Compact terminal summary (Korean)."""
    r = report
    out = [f"!! {text}" for text in _e06_lines(r)]
    out.append(f"규정 점수 (Macro F1 x 70, 11개 코드)   {r['rule_score']:8.4f}   "
               + _average_note(r["rule_macro_f1"], r["rule_codes"]))
    out.append(f"주요 8코드 점수 (희귀 3개 제외, 참고) {r['major8_score']:8.4f}   "
               + _average_note(r["major8_macro_f1"], r["major8_codes"]))
    out.append(f"사진 {r['n_images']}장 · 유효 줄 {r['n_valid']} · 무효 줄 {r['n_invalid']} · 줄 없음 {r['n_missing']} · "
               f"manifest 밖·깨진 줄 {r['n_stray']} · 코드 집합 일치 {r['n_exact_match']}/{r['n_images']} "
               f"({_rate(r['exact_match'])})")
    for image_id, reason in list(r["invalid"].items())[:3]:
        out.append(f"   무효 {image_id}: {reason}")
    if r["n_invalid"] > 3:
        out.append(f"   … 무효 줄 {r['n_invalid'] - 3}건 더 있음 (--json 의 invalid)")
    out.append("")
    out.append(f"{'code':<20}{'support':>8}{'predicted':>10}{'TP':>6}{'FP':>6}{'FN':>6}{'F1':>8}")
    for code in ALL_CODES:
        row = r["per_code"][code]
        f1 = "-" if row["f1"] is None else f"{row['f1']:.4f}"
        out.append(f"{code:<20}{row['support']:>8}{row['predicted']:>10}{row['tp']:>6}{row['fp']:>6}{row['fn']:>6}"
                   f"{f1:>8}  {_code_note(code, row)}")
    out.append("")
    out.append("상태 혼동 (행: 정답, 열: 예측)")
    out.append(f"{'':<20}{'hazard':>8}{'no_visible':>12}{'no_prediction':>15}")
    for status in STATUSES:
        row = r["status_confusion"][status]
        out.append(f"{status:<20}{row['hazard']:>8}{row['no_visible_hazard']:>12}{row[NO_PREDICTION]:>15}")
    out.append("")
    risk = r["risk_agreement"]
    out.append(f"위험성 수준 일치 (맞힌 위험 항목 {risk['n']}건)  "
               f"가능성 정확 {_rate(risk['likelihood_exact'])} · ±1 {_rate(risk['likelihood_within1'])}   "
               f"중대성 정확 {_rate(risk['severity_exact'])} · ±1 {_rate(risk['severity_within1'])}")
    out.append("가정: 무효 줄과 줄 없는 사진은 '예측 없음'으로 채점했다 (서버 동작은 미확인). "
               "가정 전체는 --json / --md 출력의 assumptions.")
    return "\n".join(out)


def _id_list(image_ids, sample_ids, limit=MD_LIST_LIMIT):
    if not image_ids:
        return "없음"
    shown = [f"`{image_id}`" + (f" ({sample_ids[k]})" if sample_ids else "") for k, image_id in enumerate(image_ids[:limit])]
    more = f" 외 {len(image_ids) - limit}건" if len(image_ids) > limit else ""
    return ", ".join(shown) + more


def format_markdown(report):
    """The same report as a Markdown document (Korean). No timestamps: reruns are byte-identical."""
    r = report
    risk = r["risk_agreement"]
    out = ["# 채점 결과 (kw.scoring)", ""]
    warnings = _e06_lines(r)
    if warnings:
        out += [f"**{text}**" for text in warnings] + [""]
    out += [
        "| 항목 | 값 |",
        "|---|---|",
        f"| 규정 점수 (Macro F1 × 70, 11개 코드) | {r['rule_score']:.4f} |",
        f"| 주요 8코드 점수 (희귀 3개 제외, 로컬 참고값) | {r['major8_score']:.4f} |",
        f"| 규정 Macro F1 | {r['rule_macro_f1']:.6f} (평균에 든 코드 {len(r['rule_codes'])}개) |",
        f"| 주요 8코드 Macro F1 | {r['major8_macro_f1']:.6f} (평균에 든 코드 {len(r['major8_codes'])}개) |",
        f"| 사진 수 | {r['n_images']} |",
        f"| 유효 줄 | {r['n_valid']} |",
        f"| 무효 줄 | {r['n_invalid']} |",
        f"| 줄 없는 사진 | {r['n_missing']} |",
        f"| manifest 밖·깨진 줄 | {r['n_stray']} |",
        f"| 코드 집합 일치 | {r['n_exact_match']}/{r['n_images']} ({_rate(r['exact_match'])}) |",
        "",
        "입력: 예측 " + ", ".join(f"`{p}`" for p in r["inputs"]["pred"]) + f" · 정답 `{r['inputs']['truth']}`",
        "",
        "## 코드별",
        "",
        "| 코드 | 이름 | 정답 수 | 예측 수 | TP | FP | FN | F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for code in ALL_CODES:
        row = r["per_code"][code]
        f1 = "평균 제외" if row["f1"] is None else f"{row['f1']:.4f}"
        name = KOREAN_NAME[code] + (" (희귀)" if code in RARE_CODES else "")
        out.append(f"| {code} | {name} | {row['support']} | {row['predicted']} | {row['tp']} | {row['fp']} | {row['fn']} | {f1} |")
    out += ["", "## 상태 혼동 (행: 정답, 열: 예측)", "",
            "| 정답 \\ 예측 | hazard | no_visible_hazard | 예측 없음 |", "|---|---:|---:|---:|"]
    for status in STATUSES:
        row = r["status_confusion"][status]
        out.append(f"| {status} | {row['hazard']} | {row['no_visible_hazard']} | {row[NO_PREDICTION]} |")
    out += ["", f"## 위험성 수준 일치 (맞힌 위험 항목 {risk['n']}건)", "",
            "| 항목 | 정확히 일치 | ±1 이내 |", "|---|---:|---:|",
            f"| 가능성 | {_rate(risk['likelihood_exact'])} | {_rate(risk['likelihood_within1'])} |",
            f"| 중대성 | {_rate(risk['severity_exact'])} | {_rate(risk['severity_within1'])} |"]
    if r["invalid"] or r["missing_ids"] or r["stray"]:
        out += ["", "## 무효·누락", ""]
        out += [f"- 무효 `{image_id}`: {reason}" for image_id, reason in list(r["invalid"].items())[:MD_LIST_LIMIT]]
        if r["n_invalid"] > MD_LIST_LIMIT:
            out.append(f"- 무효 줄 {r['n_invalid'] - MD_LIST_LIMIT}건 더 있음 (JSON 출력의 invalid)")
        if r["missing_ids"]:
            out.append("- 줄 없는 사진: " + _id_list(r["missing_ids"], None))
        out += [f"- {item['file']} {item['line']}행: {item['reason']}" for item in r["stray"][:MD_LIST_LIMIT]]
        if r["n_stray"] > MD_LIST_LIMIT:
            out.append(f"- manifest 밖·깨진 줄 {r['n_stray'] - MD_LIST_LIMIT}건 더 있음 (JSON 출력의 stray)")
    out += ["", "## 오탐(FP)·미탐(FN) 사진", ""]
    for code in ALL_CODES:
        if not r["fp_ids"][code] and not r["fn_ids"][code]:
            continue
        fp_samples = r.get("fp_sample_ids", {}).get(code)
        fn_samples = r.get("fn_sample_ids", {}).get(code)
        out.append(f"- **{code}** FP {len(r['fp_ids'][code])}건: {_id_list(r['fp_ids'][code], fp_samples)}")
        out.append(f"  - FN {len(r['fn_ids'][code])}건: {_id_list(r['fn_ids'][code], fn_samples)}")
    out += ["", "## 가정", ""]
    out += [f"- {text}" for text in r["assumptions"]]
    return "\n".join(out) + "\n"


def _write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kw.scoring", description="규정 산식(Macro F1 x 70) 로컬 채점기")
    # action="extend": "--pred A --pred B" keeps both files; with the default "store" only B would be scored.
    parser.add_argument("--pred", nargs="+", action="extend", required=True,
                        help="submission.jsonl 형식 예측 파일 (여러 개면 이어 붙여 한 번에 채점, --pred 를 여러 번 써도 된다)")
    parser.add_argument("--truth", required=True, help="같은 형식의 정답 파일 (data/val/.../truth.jsonl)")
    parser.add_argument("--manifest", help="채점할 사진의 manifest.jsonl (없으면 정답 파일의 사진 전부)")
    parser.add_argument("--idmap", help="data/val/idmap.csv: 오탐·미탐 목록에 sample_id 를 함께 적는다")
    parser.add_argument("--json", help="결과를 JSON 으로 저장할 경로")
    parser.add_argument("--md", help="결과를 Markdown 으로 저장할 경로")
    args = parser.parse_args(argv)
    try:
        manifest_ids = read_manifest_ids(args.manifest) if args.manifest else None
        report = score(args.pred, args.truth, manifest_ids=manifest_ids, idmap_path=args.idmap)
    except (ScoringInputError, OSError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    print(format_table(report))
    try:
        if args.json:
            _write_text(args.json, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        if args.md:
            _write_text(args.md, format_markdown(report))
    except OSError as exc:
        print(f"오류: 결과 파일을 쓸 수 없습니다 ({exc})", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
