"""Independent reference for the adversarial tests of kw.scoring and kw.kitcheck (helper, not a test file).

    .venv/bin/python -m pytest tests/adversarial/test_adv_scoring.py -q

Written from the rule text (00_원자료/대회규정_원문.md) without looking at kw/scoring.py:

    정량 평가 (70점): 출력 1번 위험 유형의 Macro F1 x 70. 코드별로 전체 사진의 F1 = 2TP/(2TP+FP+FN)을 구하고,
    정답 또는 예측에 한 번이라도 나온 코드만 평균합니다 (정답에 없는 코드를 예측하면 그 코드는 F1 0).
    형식 오류 처리: 깨진 줄, manifest 에 없는 image_id -> 그 줄만 무효. 같은 image_id 가 두 줄 이상 -> 그 사진의
    줄 모두 무효. 코드 4개 이상, 위험성 수준 불일치 -> 그 사진만 0점. 줄이 없는 사진 -> 예측 없음.

Which line is valid follows the organiser script kit_local/kit/check_output.py statement by statement;
kit_valid() is that script with the printing taken out and the per-photo result kept. It imports nothing
from kw, so a mistake shared by kw.scoring and kw.kitcheck still shows up as a difference.
The generators below build seeded random submissions with every kind of broken line the rules name.
"""

import contextlib
import copy
import io
import json
import re
import runpy
import sys
from fractions import Fraction
from pathlib import Path

from jsonschema import Draft202012Validator

REPO = Path(__file__).resolve().parents[2]
KIT_SCRIPT = REPO / "kit_local" / "kit" / "check_output.py"
KIT_SCHEMA = REPO / "kit_local" / "kit" / "prediction.schema.json"

# Typed out from the rules (출력 형식 > 위험 유형 코드, 위험성 수준).
ALL = ["fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting", "electrical_energy",
       "drowning_inundation", "fire_explosion", "confined_space", "chemical_exposure", "thermal_weather", "other"]
RARE = {"drowning_inundation", "confined_space", "thermal_weather"}   # the three codes kw calls rare
MAJOR = [c for c in ALL if c not in RARE]
BANDS = [(3, "매우낮음"), (6, "낮음"), (8, "보통"), (12, "약간높음"), (15, "높음"), (20, "매우높음")]
LIKELIHOOD = ["최하", "하", "중", "상", "최상"]
SEVERITY = ["소", "중", "대", "최대"]
MIB = 1024 ** 2
BOM = b"\xef\xbb\xbf"

_validator = None


def schema_validator():
    global _validator
    if _validator is None:
        _validator = Draft202012Validator(json.loads(KIT_SCHEMA.read_text(encoding="utf-8")))
    return _validator


class KitCrash(Exception):
    """The organiser script dies with an uncaught exception on this input (it prints no count)."""


def _unique(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError("duplicate key")
        seen[key] = value
    return seen


def _risk_is_wrong(obj):
    for item in (obj.get("hazards") or {}).values():
        r = item["risk_level"]
        product = r["likelihood"]["score"] * r["severity"]["score"]
        if r["risk"]["score"] != product:
            return True
        if r["risk"]["grade"] != next(grade for top, grade in BANDS if product <= top):
            return True
    return False


def kit_valid(ids, raw):
    """{image_id: object} of the lines the organiser script counts as valid. Raises KitCrash where it crashes."""
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return {}
    if raw.startswith(BOM):
        raw = raw[3:]
    wanted = set(ids)
    by_id = {}
    for line in raw.split(b"\n"):
        line = line.rstrip(b"\r")
        if not line.strip():
            continue
        try:
            obj = json.loads(line.decode("utf-8"), object_pairs_hook=_unique)
            image_id = obj.get("image_id") if isinstance(obj, dict) else None
        except (ValueError, RecursionError):
            obj, image_id = None, None
        if obj is None:
            continue
        try:
            known = image_id in wanted
        except TypeError as exc:
            raise KitCrash(str(exc))
        if not known:
            continue
        by_id.setdefault(image_id, []).append(None if len(line) > MIB else obj)
    valid = {}
    for image_id in ids:
        got = by_id.get(image_id)
        if not got or len(got) > 1 or got[0] is None:
            continue
        if next(iter(schema_validator().iter_errors(got[0])), None) is not None or _risk_is_wrong(got[0]):
            continue
        valid[image_id] = got[0]
    return valid


def run_organiser_script(input_dir, output_dir):
    """Execute check_output.py unchanged inside this process -> ("count", valid, total) | ("e06",) | ("crash", name)."""
    captured = io.StringIO()
    argv = sys.argv
    sys.argv = [str(KIT_SCRIPT), str(input_dir), str(output_dir)]
    try:
        with contextlib.redirect_stdout(captured):
            runpy.run_path(str(KIT_SCRIPT), run_name="__main__")
    except SystemExit:
        pass
    except Exception as exc:  # the script has no handler of its own: this is a crash of the organiser check
        return ("crash", type(exc).__name__)
    finally:
        sys.argv = argv
    match = re.search(r"^유효 결과 (\d+)/(\d+)", captured.getvalue(), flags=re.M)
    return ("count", int(match.group(1)), int(match.group(2))) if match else ("e06",)


# --------------------------------------------------------------------------- the formula

def reference_score(truth, valid, ids):
    """truth: {id: truth object}; valid: {id: valid prediction object}; ids: the photos scored."""
    ids = list(ids)
    truth_codes = {i: set(truth[i].get("hazards") or {}) for i in ids}
    pred_codes = {i: set(valid[i].get("hazards") or {}) for i in ids if i in valid}
    table = {}
    for code in ALL:
        tp = sum(1 for i in ids if code in truth_codes[i] and code in pred_codes.get(i, ()))
        fp = sum(1 for i in ids if code not in truth_codes[i] and code in pred_codes.get(i, ()))
        fn = sum(1 for i in ids if code in truth_codes[i] and code not in pred_codes.get(i, ()))
        denominator = 2 * tp + fp + fn
        table[code] = (tp, fp, fn, Fraction(2 * tp, denominator) if denominator else None)

    def macro_times_70(codes):
        f1s = [table[c][3] for c in codes if table[c][3] is not None]
        return float(sum(f1s) / len(f1s) * 70) if f1s else None

    gaps = []
    for i in ids:
        if i in valid:
            for code in sorted(truth_codes[i] & pred_codes[i]):
                t, p = truth[i]["hazards"][code]["risk_level"], valid[i]["hazards"][code]["risk_level"]
                gaps.append((abs(t["likelihood"]["score"] - p["likelihood"]["score"]),
                             abs(t["severity"]["score"] - p["severity"]["score"])))
    confusion = {t: {"hazard": 0, "no_visible_hazard": 0, "no_prediction": 0} for t in ("hazard", "no_visible_hazard")}
    for i in ids:
        row = confusion["hazard" if truth_codes[i] else "no_visible_hazard"]
        if i not in pred_codes:
            row["no_prediction"] += 1
        else:
            row["hazard" if pred_codes[i] else "no_visible_hazard"] += 1
    return {
        "table": table,
        "rule_score": macro_times_70(ALL),        # None = nothing to average
        "major8_score": macro_times_70(MAJOR),
        "n_valid": len(pred_codes),
        "n_exact_match": sum(1 for i in ids if i in pred_codes and pred_codes[i] == truth_codes[i]),
        "confusion": confusion,
        "gaps": gaps,
    }


def differences(report, reference, n_images):
    """Every number of a kw.scoring report that disagrees with the reference, as a list of short tuples."""
    out = []

    def close(a, b):
        return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-9)

    for key in ("rule_score", "major8_score"):
        expected = 0.0 if reference[key] is None else reference[key]    # kw.scoring documents 0 for the empty case
        if not close(report[key], expected):
            out.append((key, report[key], expected))
    for code in ALL:
        tp, fp, fn, f1 = reference["table"][code]
        row = report["per_code"][code]
        if (row["tp"], row["fp"], row["fn"]) != (tp, fp, fn):
            out.append(("counts", code, (row["tp"], row["fp"], row["fn"]), (tp, fp, fn)))
        if not close(row["f1"], None if f1 is None else float(f1)):
            out.append(("f1", code, row["f1"], f1))
        if (row["support"], row["predicted"]) != (tp + fn, tp + fp):
            out.append(("support", code, row["support"], row["predicted"]))
        if (len(report["fp_ids"][code]), len(report["fn_ids"][code])) != (fp, fn):
            out.append(("id lists", code))
    if report["n_images"] != n_images:
        out.append(("n_images", report["n_images"], n_images))
    if report["n_valid"] != reference["n_valid"]:
        out.append(("n_valid", report["n_valid"], reference["n_valid"]))
    if report["n_valid"] + report["n_invalid"] + report["n_missing"] != n_images:
        out.append(("valid + invalid + missing != photos", report["n_valid"], report["n_invalid"], report["n_missing"]))
    if report["n_exact_match"] != reference["n_exact_match"]:
        out.append(("n_exact_match", report["n_exact_match"], reference["n_exact_match"]))
    if report["status_confusion"] != reference["confusion"]:
        out.append(("status_confusion", report["status_confusion"], reference["confusion"]))
    gaps, risk = reference["gaps"], report["risk_agreement"]
    if risk["n"] != len(gaps):
        out.append(("risk n", risk["n"], len(gaps)))
    else:
        for key, axis, tolerance in (("likelihood_exact", 0, 0), ("likelihood_within1", 0, 1),
                                     ("severity_exact", 1, 0), ("severity_within1", 1, 1)):
            expected = sum(1 for g in gaps if g[axis] <= tolerance) / len(gaps) if gaps else None
            if not close(risk[key], expected):
                out.append((key, risk[key], expected))
    return out


# --------------------------------------------------------------------------- random submissions

def band(product):
    return next(grade for top, grade in BANDS if product <= top)


def risk_level(likelihood, severity):
    return {"likelihood": {"grade": LIKELIHOOD[likelihood - 1], "score": likelihood},
            "severity": {"grade": SEVERITY[severity - 1], "score": severity},
            "risk": {"grade": band(likelihood * severity), "score": likelihood * severity}}


def hazard(rng):
    item = {"evidence": "바닥에 케이블이 늘어져 있다.", "risk_level": risk_level(rng.randint(1, 5), rng.randint(1, 4)),
            "prevention": "케이블을 정리한다."}
    if rng.random() < 0.6:
        item["references"] = [{"kind": "law", "id": "OSH-%d" % rng.randint(1, 600)} for _ in range(rng.randint(0, 3))]
    return item


def make_line(rng, image_id, codes):
    if codes:
        return {"schema_version": "1.0", "image_id": image_id, "status": "hazard",
                "hazards": {code: hazard(rng) for code in codes}}
    return {"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {},
            "scene_evidence": "통로에 적치물이 없다."}


def random_id(rng):
    return "%032x" % rng.getrandbits(128)


def draw_codes(rng, pool, p_none):
    if rng.random() < p_none or not pool:
        return []
    return rng.sample(pool, min(len(pool), rng.choice([1, 1, 1, 2, 2, 3])))


OBJECT_FAULTS = [
    "four_codes", "bad_band", "bad_product", "likelihood_grade", "float_scores", "bool_score", "status_flip",
    "extra_field", "no_scene", "scene_with_hazard", "long_evidence", "evidence_240", "blank_evidence",
    "newline_evidence", "four_refs", "bad_law", "unknown_code", "version_number", "upper_id", "nan_score",
    "hazards_list", "hazards_null", "hazard_without_codes", "score_string", "risk_score_float", "u2028_evidence",
]
RAW_FAULTS = [
    "truncate", "duplicate_key", "array", "string", "number", "null", "trailing_space", "leading_space", "crlf",
    "over_mib", "exact_mib", "bom_inside", "single_quotes", "trailing_comma", "pretty",
]


def break_object(rng, obj, fault):
    obj = copy.deepcopy(obj)
    hazards = obj.get("hazards") if isinstance(obj.get("hazards"), dict) else {}
    first = next(iter(hazards), None)
    if fault == "four_codes":
        for code in ALL:
            if len(hazards) >= 4:
                break
            hazards.setdefault(code, hazard(rng))
        obj.update(status="hazard", hazards=hazards)
        obj.pop("scene_evidence", None)
    elif fault == "bad_band" and first:
        risk = hazards[first]["risk_level"]["risk"]
        risk["grade"] = rng.choice([g for _, g in BANDS if g != risk["grade"]])
    elif fault == "bad_product" and first:
        risk = hazards[first]["risk_level"]["risk"]
        risk["score"] = risk["score"] + 1 if risk["score"] < 20 else 19
        risk["grade"] = band(risk["score"])
    elif fault == "likelihood_grade" and first:
        part = hazards[first]["risk_level"]["likelihood"]
        part["grade"] = rng.choice([g for g in LIKELIHOOD if g != part["grade"]])
    elif fault == "float_scores" and first:           # 2.0 equals the schema's const 2: the kit calls this valid
        for part in ("likelihood", "severity", "risk"):
            hazards[first]["risk_level"][part]["score"] = float(hazards[first]["risk_level"][part]["score"])
    elif fault == "bool_score" and first:
        level = hazards[first]["risk_level"]
        level["likelihood"] = {"grade": "최하", "score": True}
        level["risk"] = {"grade": band(level["severity"]["score"]), "score": level["severity"]["score"]}
    elif fault == "status_flip":
        obj["status"] = "no_visible_hazard" if obj["status"] == "hazard" else "hazard"
    elif fault == "extra_field":
        obj["note"] = "x"
    elif fault == "no_scene":
        obj.pop("scene_evidence", None)
    elif fault == "scene_with_hazard":
        obj["scene_evidence"] = "근거"
    elif fault == "long_evidence" and first:
        hazards[first]["evidence"] = "가" * 241
    elif fault == "evidence_240" and first:           # the limit itself is allowed
        hazards[first]["evidence"] = "가" * 240
    elif fault == "blank_evidence" and first:
        hazards[first]["evidence"] = "   "
    elif fault == "newline_evidence" and first:
        hazards[first]["evidence"] = "첫 줄\n둘째 줄"
    elif fault == "u2028_evidence" and first:
        hazards[first]["evidence"] = "첫 줄 둘째 줄"
    elif fault == "four_refs" and first:
        hazards[first]["references"] = [{"kind": "law", "id": "OSH-%d" % k} for k in range(1, 5)]
    elif fault == "bad_law" and first:
        hazards[first]["references"] = [{"kind": "law", "id": "OSH-3조"}]
    elif fault == "unknown_code" and first:
        hazards["collision_contact"] = hazards.pop(first)
    elif fault == "version_number":
        obj["schema_version"] = 1.0
    elif fault == "upper_id":
        obj["image_id"] = obj["image_id"].upper()
    elif fault == "nan_score" and first:
        hazards[first]["risk_level"]["risk"]["score"] = float("nan")
    elif fault == "hazards_list":
        obj["hazards"] = list(hazards)
    elif fault == "hazards_null":
        obj["hazards"] = None
    elif fault == "hazard_without_codes":
        obj.update(status="hazard", hazards={})
        obj.pop("scene_evidence", None)
    elif fault == "score_string" and first:
        part = hazards[first]["risk_level"]["likelihood"]
        part["score"] = str(part["score"])
    elif fault == "risk_score_float" and first:
        hazards[first]["risk_level"]["risk"]["score"] += 0.5
    return obj


def serialise(rng, obj):
    if rng.random() < 0.5:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(obj, ensure_ascii=rng.random() < 0.5)


def break_text(rng, text, fault):
    """One serialised line -> the bytes of a damaged line (no newline)."""
    raw = text.encode("utf-8")
    if fault == "truncate":
        return text[: rng.randint(1, max(1, len(text) - 1))].encode("utf-8")
    if fault == "duplicate_key":
        return b'{"status":"hazard",' + raw[1:]
    if fault == "array":
        return b"[" + raw + b"]"
    if fault == "string":
        return json.dumps(text).encode("utf-8")
    if fault == "number":
        return b"12345"
    if fault == "null":
        return b"null"
    if fault == "trailing_space":
        return raw + rng.choice([b" ", b"\t", b"  \t ", b"\r"])
    if fault == "leading_space":
        return rng.choice([b" ", b"\t", b"\r"]) + raw
    if fault == "crlf":
        return raw + b"\r"
    if fault == "over_mib":
        return b"{" + b" " * (MIB - len(raw) + 1) + raw[1:]
    if fault == "exact_mib":                          # exactly 1 MiB is still allowed
        return b"{" + b" " * (MIB - len(raw)) + raw[1:]
    if fault == "bom_inside":
        return BOM + raw
    if fault == "single_quotes":
        return text.replace('"', "'").encode("utf-8")
    if fault == "trailing_comma":
        return raw[:-1] + b",}"
    if fault == "pretty":                             # an object spread over several lines
        return json.dumps(json.loads(text), ensure_ascii=False, indent=1).encode("utf-8")
    return raw


# Only "\n" ends a line for the organiser script; the others must NOT split a line.
SEPARATORS = [b"\n"] * 30 + [b"\r\n"] * 6 + [b"\n\n", b"\n \n", b"\n\r\n", b"\r", b"\x0c", b"\x0b", b"\x1c", b"\x1d",
                                                 b"\x1e", b"\xc2\x85", b"\xe2\x80\xa8", b"\xe2\x80\xa9"]


def build_case(rng):
    """-> (ids, {id: truth object}, [prediction line bytes]) with wrong codes and broken lines mixed in."""
    ids = [random_id(rng) for _ in range(rng.choice([1, 2, 3, 5, 8, 13, 21, 34]))]
    truth_pool = rng.sample(ALL, rng.randint(0, 11)) if rng.random() < 0.5 else list(MAJOR)
    pred_pool = rng.sample(ALL, rng.randint(0, 11)) if rng.random() < 0.5 else list(MAJOR)
    p_clear = rng.choice([0.0, 0.3, 0.3, 0.9, 1.0])
    truth = {i: make_line(rng, i, draw_codes(rng, truth_pool, p_clear)) for i in ids}
    p_wrong = rng.choice([0.0, 0.1, 0.3, 0.6])
    p_broken = rng.choice([0.0, 0.0, 0.05, 0.2, 0.5])
    lines = []
    for i in ids:
        codes = list(truth[i]["hazards"])
        if rng.random() < p_wrong:
            codes = draw_codes(rng, pred_pool, 0.2)
        elif rng.random() < p_wrong and codes:
            codes = codes[:-1]
        obj = make_line(rng, i, codes)
        r = rng.random()
        if r < p_broken * 0.5:
            raw = serialise(rng, break_object(rng, obj, rng.choice(OBJECT_FAULTS))).encode("utf-8")
        elif r < p_broken:
            raw = break_text(rng, serialise(rng, obj), rng.choice(RAW_FAULTS))
        elif r < p_broken + 0.03:
            continue                                  # no line for this photo
        else:
            raw = serialise(rng, obj).encode("utf-8")
        lines.append(raw)
        if rng.random() < p_broken * 0.2:             # a second line for the same photo
            other = serialise(rng, make_line(rng, i, draw_codes(rng, pred_pool, 0.3))).encode("utf-8")
            lines.append(other if rng.random() < 0.7 else raw)
    for _ in range(rng.choice([0, 0, 0, 1, 3])):       # photos that are not in the manifest
        lines.append(serialise(rng, make_line(rng, random_id(rng), draw_codes(rng, pred_pool, 0.3))).encode("utf-8"))
    rng.shuffle(lines)
    return ids, truth, lines


def join_lines(rng, lines, odd_separators=False):
    out = b""
    for k, raw in enumerate(lines):
        out += raw
        if k < len(lines) - 1:
            out += rng.choice(SEPARATORS) if odd_separators else b"\n"
    end = rng.random()
    return out + (b"\n" if end < 0.7 else b"\r\n" if end < 0.8 else b"")


def dump_lines(objects):
    return "".join(json.dumps(obj, ensure_ascii=False) + "\n" for obj in objects).encode("utf-8")
