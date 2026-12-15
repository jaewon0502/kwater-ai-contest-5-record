"""kw.rt.postprocess: one valid line per manifest id whatever the model wrote, and a hazard whose
code is usable is never thrown away.

The corpus below is 200 seeded fake model outputs (37 kinds of damage, each used at least five
times). Every case states the hazard codes that must come out, so the tests check both that the
organiser's checker accepts all 200 lines and that salvageable items really were salvaged.
"""
import ast
import hashlib
import json
import os
import random
import subprocess
import sys
from collections import Counter
from types import MappingProxyType

import pytest

from kw import kitcheck
from kw.paths import KIT_SCHEMA, LAWS_JSONL, REPO, TRAIN_JSONL
from kw.rt import postprocess as pp
from kw.rt.codes import ALL_CODES, BASELINE_ALIASES, MAJOR_CODES, RARE_CODES, canonical
from kw.rt.config import EVIDENCE_MAX, PREVENTION_MAX, RuntimeConfig
from kw.rt.laws import LawIndex
from kw.rt.risk import build_risk_level

SEED = 20261127
N_CASES = 200
ID = "0123456789abcdef0123456789abcdef"
MIB = 1024 ** 2
BIG = 2_000_000

EVID = [
    "바닥에 케이블이 늘어져 있어 걸려 넘어질 수 있다.",
    "개구부에 덮개와 난간이 없다.",
    "인양물 아래에 작업자가 서 있다.",
    "회전하는 벨트 구동부에 덮개가 없다.",
    "분전반 문이 열려 충전부가 드러나 있다.",
    "용접 불티가 가연물 쪽으로 튀고 있다.",
    "굴착면 가장자리에 장비가 가까이 서 있다.",
    "절단 작업에서 분진이 작업자 쪽으로 퍼지고 있다.",
]
PREV = [
    "케이블을 통로 밖으로 정리하고 덮개를 설치한다.",
    "개구부에 고정 덮개와 안전난간을 설치한다.",
    "인양 반경의 출입을 통제하고 신호수를 배치한다.",
    "구동부에 방호덮개를 설치하고 정비할 때는 전원을 차단한다.",
    "분전반 문을 닫고 잠금 조치를 한 뒤 충전부를 방호한다.",
    "가연물을 치우고 불티 비산 방지포와 소화기를 둔다.",
]
NOTES = ["통로에 적치물이 없고 난간이 설치되어 있다.", "정리된 자재 창고 내부를 촬영했다.", "작업장 전경이다."]
BASELINE_NAMES = ["fall_height", "slip_trip", "struck_crushed", "caught_in_machine", "collision_contact",
                  "electrical_energy", "fire_thermal", "hazardous_exposure"]
BLANKS = ["", "   ", "\u00A0\u2003\u3000\u200A\u205F\u1680\u202F", "\t\n\r\x0b\x0c", "\uFEFF", "\u200B\u2060",
          "\u3164\u3164", "...", "\u0301\u0301", "\x00\x1f\x7f\x85", None]
BAD_REFS = ["OSH-99999", "OSH-71", "법령 없음", "", None, 3.5, True, [], {}, {"kind": "law"}, {"id": None},
            {"kind": "case", "id": "B1234567890123/abcdefghij0123456789"}, {"kind": "catalog", "id": "C0123456789abcd"},
            {"kind": "law", "id": "OSH-43; DROP"}, "산업안전보건법 제38조", "제0조", {"kind": "law", "id": "OSH-336"},
            "OSH-43", "제56조", {"kind": "law", "id": "OSH-3"}, 43, "제4조의2", {"article": "제241조"}]


# ----------------------------------------------------------------------------------------------
# Corpus

def text(obj, **kw):
    return json.dumps(obj, ensure_ascii=False, **kw)


def item(rng, code, **over):
    base = {"code": code, "evidence": rng.choice(EVID), "prevention": rng.choice(PREV),
            "likelihood_score": rng.randint(1, 5), "severity_score": rng.randint(1, 4)}
    base.update(over)
    return base


def answer(items, state=None, note="작업장 전경이다."):
    return {"scene_state": state or ("hazard" if items else "no_visible_hazard"), "hazards": items, "scene_note": note}


def majors(rng, k):
    return rng.sample(MAJOR_CODES, k)


def E(codes, fell=False, rare=None, rare_fell=None, salvage=False, must=None):
    """Expectation: codes with the default config, with include_rare_codes, and the fallback flags."""
    return {"codes": codes, "fell": fell, "rare": codes if rare is None else rare,
            "rare_fell": fell if rare_fell is None else rare_fell, "salvage": salvage, "must": must}


def m_clean(rng):
    codes = majors(rng, rng.randint(1, 3))
    return text(answer([item(rng, c) for c in codes])), E(codes)


def m_clear(rng):
    return text(answer([], note=rng.choice(NOTES))), E([])


def m_fenced(rng):
    codes = majors(rng, rng.randint(1, 3))
    body = text(answer([item(rng, c) for c in codes]), indent=rng.choice([None, 2]))
    return "```json\n" + body + "\n```" + rng.choice(["", "\n위 결과는 사진에 근거한 것입니다."]), E(codes, salvage=True)


def m_prose_around(rng):
    codes = majors(rng, rng.randint(1, 3))
    body = text(answer([item(rng, c) for c in codes]))
    return rng.choice(["다음은 분석 결과입니다.\n", "분석 {참고} 결과:\n"]) + body + "\n이상입니다. {끝}", E(codes, salvage=True)


def m_truncated(rng):
    codes = majors(rng, 3)
    full = text(answer([item(rng, c) for c in codes]))
    first_done = full.index('"' + codes[0] + '"') + len(codes[0]) + 2
    return full[:rng.randint(first_done, len(full) - 2)], E(None, must=codes, salvage=True)


def m_trailing_commas(rng):
    codes = majors(rng, 2)
    parts = [text(item(rng, c))[:-1] + ",}" for c in codes]
    return '{"scene_state":"hazard","hazards":[' + ",".join(parts) + ',],"scene_note":"전경이다.",}', E(codes, salvage=True)


def m_duplicate_keys(rng):
    a, b = majors(rng, 2)
    one, two = text([item(rng, a)]), text([item(rng, b)])
    variant = rng.randrange(4)
    if variant == 0:      # the second "hazards" is empty: the first must survive
        return '{"scene_state":"hazard","hazards":%s,"hazards":[],"scene_note":"전경이다."}' % one, E([a], salvage=True)
    if variant == 1:      # the first "hazards" is empty: the second must survive
        return '{"scene_state":"hazard","hazards":[],"hazards":%s,"scene_note":"전경이다."}' % one, E([a], salvage=True)
    if variant == 2:      # two lists: both keep their items
        return '{"scene_state":"hazard","hazards":%s,"hazards":%s}' % (one, two), E([a, b], salvage=True)
    body = '{"evidence":"첫째 근거이다.","prevention":"첫째 조치를 한다."}'
    return '{"status":"hazard","hazards":{"%s":%s,"%s":%s,"%s":%s}}' % (a, body, a, body, b, body), E([a, b], salvage=True)


def m_nan_scores(rng):
    codes = majors(rng, 2)
    raw = text(answer([item(rng, c, likelihood_score="@L", severity_score="@S") for c in codes]))
    raw = raw.replace('"@L"', rng.choice(["NaN", "Infinity", "-Infinity"])).replace('"@S"', rng.choice(["NaN", "Infinity"]))
    return raw, E(codes)


def m_wrong_types(rng):
    codes = majors(rng, 2)
    texts = [["첫 문장이다.", "둘째 문장이다."], 12345, None, {"text": "객체로 준 근거이다."}, True, 3.14, [], {}]
    scores = ["3", 2.6, None, True, {"score": 4}, {"grade": "상"}, "상", [3], "최대", {}, "중"]
    items = [item(rng, c, evidence=rng.choice(texts), prevention=rng.choice(texts),
                  likelihood_score=rng.choice(scores), severity_score=rng.choice(scores)) for c in codes]
    return text(answer(items)), E(codes)


def m_keyed_by_code(rng):
    codes = majors(rng, rng.randint(1, 3))
    hazards = {c: {"evidence": rng.choice(EVID), "prevention": rng.choice(PREV),
                   "risk_level": build_risk_level(rng.randint(1, 5), rng.randint(1, 4)),
                   "references": [{"kind": "law", "id": "OSH-3"}]} for c in codes}
    return text({"schema_version": "1.0", "image_id": "x", "status": "hazard", "hazards": hazards}), E(codes)


def m_aliases(rng):
    if rng.random() < 0.3:
        return text({"status": "no_visible_hazard", "hazards": [], "scene_evidence": rng.choice(NOTES)}), E([])
    codes = majors(rng, 2)
    items = [{"code": c, "evidence": rng.choice(EVID), "prevention": rng.choice(PREV),
              "likelihood": rng.randint(1, 5), "severity": rng.randint(1, 4)} for c in codes]
    return text({"status": "hazard", "hazards": items, "scene_evidence": "작업장 전경이다."}), E(codes)


def m_baseline_names(rng):
    names = rng.sample(BASELINE_NAMES, rng.randint(1, 3))
    return text(answer([item(rng, n) for n in names])), E([canonical(n) for n in names])


def m_unknown_plus_good(rng):
    good = majors(rng, 1)[0]
    bad = rng.choice(["electric_shock", "unknown", "위험", "", None, 7, "fall", "slip_trip_hazard", ["x"], {"a": 1}])
    items = [item(rng, bad), item(rng, good)]
    rng.shuffle(items)
    return text(answer(items)), E([good], salvage=True)


def m_unknown_only(rng):
    return text(answer([item(rng, rng.choice(["electric_shock", "기타", "none", "fall"]))])), E([], fell=True)


def m_rare_plus_major(rng):
    order = [rng.choice(RARE_CODES), majors(rng, 1)[0]]
    rng.shuffle(order)
    return text(answer([item(rng, c) for c in order])), E([c for c in order if c in MAJOR_CODES], rare=order, salvage=True)


def m_rare_only(rng):
    rare = rng.sample(RARE_CODES, rng.randint(1, 2))
    return text(answer([item(rng, c) for c in rare])), E([], fell=True, rare=rare, rare_fell=False)


def m_too_many(rng):
    order = majors(rng, 5)
    if rng.random() < 0.5:
        order.insert(1, rng.choice(RARE_CODES))
    return (text(answer([item(rng, c) for c in order])),
            E([c for c in order if c in MAJOR_CODES][:3], rare=order[:3], salvage=True))


def m_long_texts(rng):
    code = majors(rng, 1)[0]
    pieces = ["안전난간이 없는 개구부 주변에서 작업자가 이동하고 있다. " * rng.randint(8, 60),
              "가\u0301" * rng.randint(200, 900), "😀🏗\uFE0F" * rng.randint(100, 500), "e\u0301" * 700,
              "쉼표없는긴문장" * rng.randint(60, 200), "각" * 400]
    return text(answer([item(rng, code, evidence=rng.choice(pieces), prevention=rng.choice(pieces) + rng.choice(pieces))])), E([code])


def m_blank_texts(rng):
    codes = majors(rng, 2)
    return text(answer([item(rng, c, evidence=rng.choice(BLANKS), prevention=rng.choice(BLANKS)) for c in codes])), E(codes, salvage=True)


def m_control_chars(rng):
    code = majors(rng, 1)[0]
    evidence = "첫 줄이다.\n둘째 줄이다.\t끝\x00\x1f\x7f\x85\u2028\u2029 마지막이다."
    prevention = "\r\n".join(rng.sample(PREV, 3)) + "\x9f\u200B"
    return text(answer([item(rng, code, evidence=evidence, prevention=prevention)], note="줄\n바꿈\u2028있음")), E([code])


def m_odd_scores(rng):
    codes = majors(rng, 2)
    scores = [0, 9, -3, 100, 2.5, 3.99, "4", "3점", "high", "", None, 1e308, -1e308, "1e999", 10 ** 30, "4/5", "-2", False]
    return text(answer([item(rng, c, likelihood_score=rng.choice(scores), severity_score=rng.choice(scores)) for c in codes])), E(codes)


def m_bad_refs(rng):
    codes = majors(rng, 2)
    def refs():
        kind = rng.randrange(4)
        if kind == 0:
            return rng.sample(BAD_REFS, rng.randint(1, 8))
        if kind == 1:
            return rng.choice(["제3조, 제4조, 제22조, 제43조", "근거 없음", {"kind": "law", "id": "OSH-3"}, 5, True, "OSH-1 OSH-2 OSH-3 OSH-4"])
        if kind == 2:
            return [{"kind": "law", "id": "OSH-%d" % n} for n in rng.sample(range(1, 900), 6)]
        return [rng.choice(BAD_REFS)] * 5
    return text(answer([item(rng, c, references=refs()) for c in codes])), E(codes)


def m_wrong_containers(rng):
    a, b = majors(rng, 2)
    variant = rng.randrange(12)
    if variant == 0:
        return text({"scene_state": "hazard", "hazards": a}), E([a], salvage=True)
    if variant == 1:
        return text({"scene_state": "hazard", "hazards": 7}), E([], fell=True)
    if variant == 2:
        return text({"scene_state": "hazard", "hazards": None, "scene_note": "전경이다."}), E([], fell=True)
    if variant == 3:
        return text({"scene_state": "hazard", "hazards": item(rng, a)}), E([a], salvage=True)
    if variant == 4:
        return text({"scene_state": "hazard", "hazards": [a, None, 3, b]}), E([a, b], salvage=True)
    if variant == 5:
        return text({"scene_state": "hazard", "hazards": [[item(rng, a)], [item(rng, b)]]}), E([a, b], salvage=True)
    if variant == 6:
        return text([item(rng, a), item(rng, b)]), E([a, b], salvage=True)
    if variant == 7:
        return text({a: {"evidence": EVID[0], "prevention": PREV[0]}, b: EVID[1], "scene_note": "전경이다."}), E([a, b], salvage=True)
    if variant == 8:
        return text({"scene_state": "no_visible_hazard", "hazards": True, "scene_note": "전경이다."}), E([])
    if variant == 9:
        return text({"scene_state": "no_visible_hazard", "hazards": "none", "scene_note": "전경이다."}), E([])
    if variant == 10:
        return text(item(rng, a)), E([a], salvage=True)
    return text({"scene_state": "hazard", "hazards": text([item(rng, a), item(rng, b)])}), E([a, b], salvage=True)


def m_huge(rng):
    code = majors(rng, 1)[0]
    variant = rng.randrange(6)
    if variant == 0:      # 2 MB sentence inside the JSON text
        return text(answer([item(rng, code, evidence="가" * BIG)])), E([code], salvage=True)
    if variant == 1:      # already-parsed object with 2 MB of blanks and 2 MB of text
        return answer([item(rng, code, evidence=" \u3000" * (BIG // 2), prevention="예방 조치를 한다. " * (BIG // 11))]), E([code])
    if variant == 2:      # 2 MB of nothing useful
        return rng.choice(["x", "[", "{", '"', "\\", '{"a":', "가나다 "]) * (BIG // 3), E([])
    if variant == 3:      # a good answer followed by 2 MB of junk
        return text(answer([item(rng, code)])) + "\n" + "설명 " * (BIG // 3), E([code], salvage=True)
    if variant == 4:      # 2 MB of blanks before the answer
        return " \n" * (BIG // 2) + text(answer([item(rng, code)])), E([code])
    return text(answer([], note="넓은 작업장이다. " * (BIG // 10))), E([])


def m_missing(rng):
    return rng.choice([None, "", "   \n\t", "\uFEFF", b""]), E([])


def m_garbage(rng):
    return rng.choice(["죄송합니다. 이 사진은 분석할 수 없습니다.", "null", "[]", "{}", "?!?!", "42", "true", "{{{{",
                       "]]]]", '"그냥 문자열"', "{:,:,:}", "[,,,]", '{"foo": {"bar": [1, 2, {"baz": null}]}}', 12345, 3.5]), E([])


def m_inner_quotes(rng):
    codes = majors(rng, 2)
    raw = text(answer([item(rng, c, evidence="@Q") for c in codes]))
    return raw.replace("@Q", '작업자가 "안전모" 없이 "개구부" 옆에서 작업하고 있다.'), E(codes, salvage=True)


def m_python_repr(rng):
    codes = majors(rng, 2)
    obj = answer([item(rng, c) for c in codes])
    obj["checked"], obj["extra"] = True, None
    return str(obj), E(codes, salvage=True)


def m_yaml_like(rng):
    codes = majors(rng, 2)
    rows = ["scene_state: hazard", "hazards:"]
    for c in codes:
        rows += [f"  - code: {c}", f"    evidence: {rng.choice(EVID)}", f"    prevention: {rng.choice(PREV)}",
                 f"    likelihood_score: {rng.randint(1, 5)}", f"    severity_score: {rng.randint(1, 4)}"]
    return "\n".join(rows) + "\nscene_note: 작업장 전경이다.", E(codes, salvage=True)


def m_surrogates(rng):
    code = majors(rng, 1)[0]
    if rng.random() < 0.5:    # a lone surrogate written as an escape in the model text
        raw = text(answer([item(rng, code, evidence="근거@S이다.", prevention="@S@S")]))
        return raw.replace("@S", "\\ud83d"), E([code])
    return answer([item(rng, code, evidence="근거\udc00이다.", prevention="\ud800")], note="장면\udfff"), E([code])


def m_parsed_object(rng):
    codes = majors(rng, 2)
    items = [item(rng, c) for c in codes]
    return rng.choice([answer(items), items, tuple(items), {"hazards": tuple(items)}]), E(codes)


def m_double_encoded(rng):
    codes = majors(rng, 2)
    return json.dumps(text(answer([item(rng, c) for c in codes]))), E(codes, salvage=True)


def m_duplicate_codes(rng):
    a, b = majors(rng, 2)
    return text(answer([item(rng, a), item(rng, a), item(rng, b), item(rng, a)])), E([a, b])


def m_state_conflict(rng):
    codes = majors(rng, 2)
    return text(answer([item(rng, c) for c in codes], state="no_visible_hazard")), E(codes, salvage=True)


def m_bytes(rng):
    codes = majors(rng, 2)
    return rng.choice([b"", b"\xef\xbb\xbf"]) + text(answer([item(rng, c) for c in codes])).encode("utf-8"), E(codes)


def m_hazard_without_items(rng):
    return text(answer([], state="hazard")), E([], fell=True)


def m_wrapped(rng):
    codes = majors(rng, 2)
    obj = answer([item(rng, c) for c in codes])
    return text(rng.choice([{"sample_id": "S1", "prediction": obj}, {"output": text(obj)}, [obj], {"result": {"data": obj}}])), E(codes, salvage=True)


MAKERS = [m_clean, m_clear, m_fenced, m_prose_around, m_truncated, m_trailing_commas, m_duplicate_keys, m_nan_scores,
          m_wrong_types, m_keyed_by_code, m_aliases, m_baseline_names, m_unknown_plus_good, m_unknown_only,
          m_rare_plus_major, m_rare_only, m_too_many, m_long_texts, m_blank_texts, m_control_chars, m_odd_scores,
          m_bad_refs, m_wrong_containers, m_huge, m_missing, m_garbage, m_inner_quotes, m_python_repr, m_yaml_like,
          m_surrogates, m_parsed_object, m_double_encoded, m_duplicate_codes, m_state_conflict, m_bytes,
          m_hazard_without_items, m_wrapped]


def build_corpus(seed=SEED, n=N_CASES):
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        maker = MAKERS[i % len(MAKERS)]
        raw, expect = maker(rng)
        cases.append({"id": hashlib.md5(f"pp-{seed}-{i}".encode()).hexdigest(), "kind": maker.__name__, "raw": raw, **expect})
    return cases


# ----------------------------------------------------------------------------------------------
# Fixtures

@pytest.fixture(scope="module")
def laws():
    return LawIndex.load(LAWS_JSONL) if LAWS_JSONL.is_file() else LawIndex.packaged()


@pytest.fixture(scope="module")
def corpus():
    return build_corpus()


def run(cases, cfg, laws, root):
    inp, out = root / "input", root / "output"
    inp.mkdir(parents=True)
    ids = [c["id"] for c in cases]
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    lines, summary = pp.finalize(ids, {c["id"]: c["raw"] for c in cases}, cfg, laws)
    path = pp.write_submission(out, lines)
    return {"inp": inp, "out": out, "path": path, "lines": lines, "summary": summary,
            "by_id": {line["image_id"]: line for line in lines}}


@pytest.fixture(scope="module")
def default_run(corpus, laws, tmp_path_factory):
    return run(corpus, RuntimeConfig(), laws, tmp_path_factory.mktemp("default"))


@pytest.fixture(scope="module")
def rare_run(corpus, laws, tmp_path_factory):
    return run(corpus, RuntimeConfig(include_rare_codes=True), laws, tmp_path_factory.mktemp("rare"))


def kit_problem(line):
    """Reason the organiser's rules reject a line object, or None."""
    errors = list(kitcheck.validator().iter_errors(line))
    if errors:
        return errors[0].message[:120]
    return kitcheck.risk_problem(line)


def codes_of(line):
    return list(line["hazards"])


# ----------------------------------------------------------------------------------------------
# Acceptance: the organiser's checker, salvage, rare codes, baseline names, sizes, imports

def test_corpus_covers_every_kind_of_damage(corpus):
    kinds = Counter(c["kind"] for c in corpus)
    assert len(corpus) == N_CASES == 200 and len({c["id"] for c in corpus}) == 200
    assert len(kinds) == len(MAKERS) == 37 and min(kinds.values()) >= 5
    assert sum(1 for c in corpus if isinstance(c["raw"], str) and len(c["raw"]) >= BIG // 2) >= 2     # multi-megabyte strings
    assert build_corpus()[17]["raw"] == corpus[17]["raw"]                    # seeded: the corpus is reproducible


@pytest.mark.parametrize("which", ["default_run", "rare_run"])
def test_organiser_script_accepts_all_200_lines(which, corpus, request):
    result = request.getfixturevalue(which)
    kit = kitcheck.run_kit_script(result["inp"], result["out"])
    assert (kit.valid, kit.total) == (200, 200) and kit.all_valid, kit.stdout
    ported = kitcheck.validate_output_dir(result["inp"], result["out"])
    assert ported.ok and ported.n_valid == 200 and not ported.stray and not ported.invalid
    written = [json.loads(row) for row in result["path"].read_text(encoding="utf-8").splitlines()]
    assert [row["image_id"] for row in written] == [c["id"] for c in corpus]          # one line per id, manifest order
    assert Counter(row["image_id"] for row in written).most_common(1)[0][1] == 1
    assert written == result["lines"]
    summary = result["summary"]
    assert summary["n_total"] == 200 == summary["n_hazard"] + summary["n_no_visible"]
    assert summary["n_selfcheck_failed"] == 0 and summary["selfcheck_failed_ids"] == []
    assert summary["n_internal_errors"] == 0 and summary["n_bad_image_ids"] == 0
    assert summary["schema_check"] == "jsonschema"


def test_expected_codes_come_out_for_every_case(corpus, default_run, rare_run):
    for result, key in ((default_run, "codes"), (rare_run, "rare")):
        for case in corpus:
            got = codes_of(result["by_id"][case["id"]])
            if case["must"] is not None:      # truncated answers: the first item must be there, later ones may be cut
                assert got and got[0] == case["must"][0] and got == case["must"][:len(got)], (case["kind"], got)
            else:
                assert got == case[key], (case["kind"], key, got, case[key])
            assert result["by_id"][case["id"]]["status"] == ("hazard" if got else "no_visible_hazard")


def test_salvageable_items_are_kept_and_never_counted_as_fallback(corpus, default_run):
    summary = default_run["summary"]
    salvage = [c for c in corpus if c["salvage"]]
    assert len(salvage) >= 80
    for case in salvage:
        line = default_run["by_id"][case["id"]]
        expected_first = (case["must"] or case["codes"])[0]
        assert line["status"] == "hazard" and expected_first in line["hazards"], case["kind"]
        assert case["id"] not in summary["fell_back_ids"], case["kind"]
    # exactly the photos built to lose every item are counted, and no others
    assert summary["fell_back_ids"] == [c["id"] for c in corpus if c["fell"]]
    assert summary["n_fell_back_to_no_visible"] == len(summary["fell_back_ids"]) > 0
    assert all(default_run["by_id"][i]["status"] == "no_visible_hazard" for i in summary["fell_back_ids"])
    printed = pp.format_summary(summary)
    assert f"(n_fell_back_to_no_visible): {summary['n_fell_back_to_no_visible']}장" in printed
    assert f"전체 200장 = 위험 {summary['n_hazard']}장 + 위험없음 {summary['n_no_visible']}장" in printed
    assert summary["n_parse_failed"] > 0 and 0 < summary["n_salvaged"] <= summary["n_parse_failed"]
    assert summary["n_missing_output"] == sum(1 for c in corpus if c["kind"] == "m_missing")


def test_rare_codes_only_with_the_switch(corpus, default_run, rare_run):
    assert any(code in text(c["raw"]) if not isinstance(c["raw"], (str, bytes)) else code in str(c["raw"])
               for c in corpus for code in RARE_CODES)
    written_default = Counter(code for line in default_run["lines"] for code in line["hazards"])
    assert not set(written_default) & set(RARE_CODES)
    assert set(written_default) <= set(MAJOR_CODES)
    dropped = default_run["summary"]["rare_codes_dropped"]
    assert set(dropped) == set(RARE_CODES) and sum(dropped.values()) == default_run["summary"]["n_items_dropped"]["rare_code"]
    written_rare = Counter(code for line in rare_run["lines"] for code in line["hazards"])
    assert set(RARE_CODES) <= set(written_rare)
    assert rare_run["summary"]["rare_codes_dropped"] == {} and "rare_code" not in rare_run["summary"]["n_items_dropped"]
    assert rare_run["summary"]["fell_back_ids"] == [c["id"] for c in corpus if c["rare_fell"]]
    assert default_run["summary"]["codes"] == dict(sorted(written_default.items()))


def test_baseline_internal_code_names_map_to_official_codes(laws):
    expected = {"struck_crushed": "struck_by_lifting", "collision_contact": "other",
                "fire_thermal": "fire_explosion", "hazardous_exposure": "chemical_exposure"}
    assert BASELINE_ALIASES == expected
    for internal, official in expected.items():
        raw = text({"scene_state": "hazard", "scene_note": "작업장 전경이다.", "hazards": [
            {"code": internal, "evidence": "근거 문장이다.", "prevention": "예방 문장이다.", "likelihood_score": 4, "severity_score": 3}]})
        line, info = pp.to_line(ID, raw, RuntimeConfig(), laws)
        assert codes_of(line) == [official] and info["parse"] == "clean" and not info["dropped"]
        hazard = line["hazards"][official]
        assert hazard["evidence"] == "근거 문장이다." and hazard["prevention"] == "예방 문장이다."
        assert hazard["risk_level"] == build_risk_level(4, 3)
        assert kit_problem(line) is None
    # a whole baseline answer: three items, baseline names, plus the row wrapper the baseline writes
    raw = {"sample_id": ID, "prediction": {"scene_state": "hazard", "scene_note": "전경이다.", "hazards": [
        {"code": name, "evidence": "근거 문장이다.", "prevention": "예방 문장이다.", "likelihood_score": 3, "severity_score": 4,
         "risk_level": build_risk_level(3, 4), "related_laws": [{"id": "273603:article:14:p:1", "law_id": "007363", "article": "제14조"}]}
        for name in ("struck_crushed", "collision_contact", "fire_thermal")]}}
    line, _ = pp.to_line(ID, raw, RuntimeConfig(), laws)
    assert codes_of(line) == ["struck_by_lifting", "other", "fire_explosion"]
    assert all(h["references"] == [{"kind": "law", "id": "OSH-14"}] for h in line["hazards"].values())
    assert kit_problem(line) is None


def test_no_line_exceeds_one_mebibyte(corpus, default_run, rare_run):
    for result in (default_run, rare_run):
        sizes = [len(row) for row in result["path"].read_bytes().split(b"\n") if row]
        assert len(sizes) == 200 and max(sizes) <= MIB
        assert max(sizes) < 16 * 1024          # 3 items x (240 + 480 code points) stays far below the limit
        for line in result["lines"]:
            for hazard in line["hazards"].values():
                assert 1 <= len(hazard["evidence"]) <= EVIDENCE_MAX and 1 <= len(hazard["prevention"]) <= PREVENTION_MAX
            assert len(line.get("scene_evidence", "x")) <= EVIDENCE_MAX


@pytest.mark.parametrize("field,cap", [("evidence", 240), ("prevention", 480), ("scene", 240)])
def test_clipping_lands_exactly_on_the_caps(field, cap, laws):
    def out_text(value):
        if field == "scene":
            line, info = pp.to_line(ID, {"scene_state": "no_visible_hazard", "hazards": [], "scene_note": value}, RuntimeConfig(), laws)
            return line["scene_evidence"], info
        line, info = pp.to_line(ID, answer([{"code": "slip_trip", "evidence": "근거이다.", "prevention": "조치한다.", field: value}]),
                                RuntimeConfig(), laws)
        return line["hazards"]["slip_trip"][field], info

    for unit in ("가", "\U00020000", "é"):                           # BMP, astral (one code point each), precomposed
        for length, clipped in ((cap - 1, 0), (cap, 0), (cap + 1, 1), (cap * 3, 1), (cap * 50, 1)):
            got, info = out_text(unit * length)
            assert got == unit * min(length, cap), (unit, length)
            assert info["n_clipped"] == clipped
    got, _ = out_text("가😀" * cap)                                    # emoji between words count one code point each
    assert got == "가😀" * (cap // 2) and len(got) == cap
    got, _ = out_text("e\u0301" * (cap + 30))                         # combining pairs compose under NFC, then clip
    assert got == "é" * cap
    got, _ = out_text("각" * cap)                     # decomposed Hangul: cap syllables fit exactly
    assert got == "각" * cap
    got, _ = out_text("가\u0301" * cap)                               # marks that do not compose: cut between clusters
    assert got == "가\u0301" * (cap // 2) and len(got) == cap
    got, _ = out_text("x" + "가\u0301" * cap)                         # the cap falls inside a cluster: drop the whole cluster
    assert got == "x" + "가\u0301" * ((cap - 1) // 2) and len(got) == cap - 1
    sentence = "가" * (cap - 1) + "."
    got, _ = out_text(sentence + " 다음 문장은 잘린다.")                # a sentence ends exactly at the cap
    assert got == sentence and len(got) == cap
    got, _ = out_text("가" * (cap - 40) + ". " + "나" * 100)           # prefer the sentence end over a hard cut
    assert got == "가" * (cap - 40) + "."
    got, _ = out_text("가" * (cap - 40) + " " + "나" * 100)            # then a word boundary
    assert got == "가" * (cap - 40)
    got, _ = out_text("가. " + "나" * (cap * 2))                       # a boundary too early would waste the allowance
    assert got == ("가. " + "나" * cap)[:cap] and len(got) == cap
    got, _ = out_text("  \n" * 500 + "가" * (cap + 1) + "\t " * 500)   # blanks do not count towards the cap
    assert got == "가" * cap
    got, _ = out_text("가 " * cap)                                     # collapse first, then clip at a space
    assert got == ("가 " * cap)[:cap - 1] and not got.endswith(" ")


def test_importing_the_runtime_modules_pulls_in_nothing_outside_the_allowed_list():
    code = r'''
import json, sys
before = set(sys.modules)
import kw.rt.postprocess, kw.rt.laws
imported = sorted(set(sys.modules) - before)
from kw.rt.postprocess import finalize, write_submission
lines, summary = finalize(["0" * 32], {"0" * 32: '{"scene_state":"hazard","hazards":[{"code":"slip_trip"}]}'}, None)
used = sorted(set(sys.modules) - before)
print(json.dumps({"imported": imported, "used": used, "stdlib": sorted(sys.stdlib_module_names),
                  "status": lines[0]["status"], "check": summary["schema_check"]}))
'''
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True).stdout
    seen = json.loads(out)
    stdlib = set(seen["stdlib"])
    allowed = {"torch", "torchvision", "numpy", "PIL", "safetensors", "transformers", "peft", "accelerate", "tokenizers",
               "huggingface_hub", "timm", "einops", "regex", "yaml", "tqdm", "psutil", "jsonschema", "sentencepiece"}
    tops = lambda names: {name.split(".")[0] for name in names}
    # importing: standard library and our own runtime package only (jsonschema is loaded on first use)
    assert tops(seen["imported"]) - stdlib == {"kw"}
    assert sorted(m for m in seen["imported"] if m.split(".")[0] == "kw") == [
        "kw", "kw.rt", "kw.rt.codes", "kw.rt.config", "kw.rt.laws", "kw.rt.postprocess", "kw.rt.risk"]
    assert tops(seen["imported"]) - stdlib - {"kw"} <= allowed
    # using it: the self-check loads jsonschema (plus whatever jsonschema imports for itself), never our dev modules
    assert seen["status"] == "hazard" and seen["check"] == "jsonschema" and "jsonschema" in tops(seen["used"])
    assert sorted(m for m in seen["used"] if m.split(".")[0] == "kw") == sorted(m for m in seen["imported"] if m.split(".")[0] == "kw")
    # every import statement in the two modules, including the ones inside functions
    for name in ("postprocess.py", "laws.py"):
        tree = ast.parse((REPO / "kw" / "rt" / name).read_text(encoding="utf-8"))
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                found |= {node.module + "." + alias.name for alias in node.names} if node.module == "kw" else {node.module}
        third_party = {m for m in found if m.split(".")[0] not in stdlib and m.split(".")[0] != "kw"}
        assert third_party <= ({"jsonschema"} if name == "postprocess.py" else set()), (name, third_party)
        ours = {m for m in found if m.split(".")[0] == "kw"}
        # kw.paths is dev-only: it is imported inside the two builder commands and nowhere else
        assert ours <= {"kw.rt.codes", "kw.rt.config", "kw.rt.laws", "kw.rt.risk", "kw.paths"}, (name, ours)
        top_level = {n.module for n in tree.body if isinstance(n, ast.ImportFrom)} | {a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names}
        assert not any(m == "kw" or m.startswith("kw.paths") or m == "jsonschema" for m in top_level), (name, top_level)


# ----------------------------------------------------------------------------------------------
# Behaviour in detail

def test_every_cut_of_an_answer_gives_a_valid_line(laws):
    """An answer cut off at any character still parses; a hazard is kept from the moment its code is complete."""
    codes = ["fall_height", "fire_explosion", "other"]
    items = [{"code": c, "evidence": f"{n}번 근거 문장이다.", "prevention": f"{n}번 예방 조치를 한다.",
              "likelihood_score": 3, "severity_score": 2} for n, c in enumerate(codes, 1)]
    for full in (text(answer(items)), text(answer(items), indent=1), "```json\n" + text(answer(items)) + "\n```"):
        done = [full.index('"' + c + '"') + len(c) + 1 for c in codes]       # right after the last letter of the code
        for cut in range(len(full) + 1):
            line, info = pp.to_line(ID, full[:cut], RuntimeConfig(), laws)
            assert kit_problem(line) is None and not info["selfcheck"] and not info["internal_error"], cut
            expected = [c for c, end in zip(codes, done) if cut >= end]
            assert codes_of(line) == expected, (cut, full[:cut][-30:])
            if expected:
                assert info["status"] == "hazard" and not info["fell_back"]
                assert info["salvaged"] == (info["parse"] in ("repaired", "pattern"))
        whole, _ = pp.to_line(ID, full, RuntimeConfig(), laws)
        assert [h["evidence"] for h in whole["hazards"].values()] == [i["evidence"] for i in items]
        assert [h["prevention"] for h in whole["hazards"].values()] == [i["prevention"] for i in items]


def test_random_damage_never_breaks_a_line(laws):
    rng = random.Random(SEED + 1)
    alphabet = '{}[]",:\\\'` \n\t\x00\u2028가다.0123456789abcdefNaN-_'
    for _ in range(400):
        chars = list(text(answer([item(rng, c) for c in majors(rng, rng.randint(1, 3))])))
        for _ in range(rng.randint(1, 12)):
            where = rng.randrange(len(chars))
            action = rng.randrange(3)
            if action == 0:
                del chars[where]
            elif action == 1:
                chars.insert(where, rng.choice(alphabet))
            else:
                chars[where] = rng.choice(alphabet)
        line, info = pp.to_line(ID, "".join(chars), RuntimeConfig(), laws)
        assert kit_problem(line) is None, "".join(chars)
        assert not info["selfcheck"] and not info["internal_error"]
        assert set(line["hazards"]) <= set(MAJOR_CODES)


def test_odd_inputs_never_raise(laws):
    deep = []
    for _ in range(5000):
        deep = [deep]
    cyclic = {"scene_state": "hazard"}
    cyclic["hazards"] = cyclic
    raws = [object(), 3.5, float("nan"), set(), frozenset({"slip_trip"}), {"hazards": object()}, {"hazards": [object()]},
            {1: 2, None: 3}, {"hazards": {"slip_trip": object()}}, deep, {"hazards": deep}, cyclic, "[" * 100000,
            '{"hazards":' * 5000, {"hazards": [{"code": "slip_trip", "evidence": object(), "references": object()}]},
            {"scene_state": ["hazard"], "hazards": {"slip_trip": {"risk_level": "높음", "likelihood": [], "severity": {}}}},
            {"hazards": [{"code": ["slip_trip", "x"]}, {"code": {"a": 1}}, {"code": 1.5}]}, "\udc00\udfff", "\x00" * 1000]
    configs = [None, {}, {"max_hazards": "x", "max_refs": None}, object(), RuntimeConfig(max_hazards=0),
               RuntimeConfig(max_hazards=99, max_refs=99), RuntimeConfig(max_refs=-1), {"include_rare_codes": 1, "max_hazards": 2.9}]
    for raw in raws:
        for cfg in configs:
            for index in (laws, None, object()):
                line, info = pp.to_line(ID, raw, cfg, index)
                assert kit_problem(line) is None and not info["internal_error"] and not info["selfcheck"]
    assert codes_of(pp.to_line(ID, raws[-5], None, laws)[0]) == ["slip_trip"]       # the code survives odd fields
    assert codes_of(pp.to_line(ID, raws[-3], None, laws)[0]) == ["slip_trip"]       # code given as ["slip_trip", ...]
    lines, summary = pp.finalize(None, None, None, None)
    assert lines == [] and summary["n_total"] == 0
    lines, summary = pp.finalize([ID], "not a mapping", object(), object())
    assert kit_problem(lines[0]) is None and summary["n_missing_output"] == 1 and summary["laws_source"] == "custom"
    lines, summary = pp.finalize(iter([ID, ID]), MappingProxyType({ID: '{"hazards":["slip_trip"]}', "x": 1}), None, laws)
    assert codes_of(lines[0]) == ["slip_trip"] and len(lines) == 1 and summary["n_unused_raw"] == 1


def test_config_limits(laws):
    raw = answer([{"code": c, "evidence": "근거이다.", "prevention": "조치한다."} for c in MAJOR_CODES[:5]])
    assert codes_of(pp.to_line(ID, raw, RuntimeConfig(max_hazards=2), laws)[0]) == list(MAJOR_CODES[:2])
    assert codes_of(pp.to_line(ID, raw, RuntimeConfig(max_hazards=1), laws)[0]) == list(MAJOR_CODES[:1])
    for too_many in (4, 99):                 # the schema allows three at most, whatever the config says
        line, info = pp.to_line(ID, raw, RuntimeConfig(max_hazards=too_many), laws)
        assert codes_of(line) == list(MAJOR_CODES[:3]) and info["dropped"] == [["over_max", MAJOR_CODES[3]], ["over_max", MAJOR_CODES[4]]]
    assert codes_of(pp.to_line(ID, raw, {"max_hazards": 2}, laws)[0]) == list(MAJOR_CODES[:2])     # plain dict config


def test_item_filter_order_and_reasons(laws):
    raw = answer([
        {"code": "confined_space", "evidence": "밀폐공간이다."},        # rare: does not take a slot
        {"code": "Slip-Trip ", "evidence": "첫째이다."},                # spelling variants are accepted
        {"code": "slip_trip", "evidence": "둘째이다."},                 # duplicate: the first one stays
        {"code": "electric shock", "evidence": "모르는 코드이다."},
        {"evidence": "코드가 없다."},
        None,
        {"code": "`fall_height`", "evidence": "셋째이다."},
        {"code": "OTHER", "evidence": "넷째이다."},
        {"code": "fire_thermal", "evidence": "다섯째이다."},            # fourth usable item: over the limit
    ])
    line, info = pp.to_line(ID, raw, RuntimeConfig(), laws)
    assert codes_of(line) == ["slip_trip", "fall_height", "other"]
    assert line["hazards"]["slip_trip"]["evidence"] == "첫째이다."
    assert info["dropped"] == [["rare_code", "confined_space"], ["duplicate_code", "slip_trip"], ["unknown_code", "electric shock"],
                               ["missing_code", "NoneType"], ["not_an_item", "NoneType"], ["over_max", "fire_thermal"]]
    assert info["rare_dropped"] == ["confined_space"] and not info["fell_back"]
    line, info = pp.to_line(ID, raw, RuntimeConfig(include_rare_codes=True), laws)
    assert codes_of(line) == ["confined_space", "slip_trip", "fall_height"]


def test_text_is_cleaned_for_the_schema(laws):
    dirty = "\uFEFF 첫  줄이다.\n\n둘째\t줄이다.\x00\x1f\x7f\x85\u2028\u2029\u00A0\u3000끝\u200B이다.\ud800 "
    line, info = pp.to_line(ID, answer([{"code": "slip_trip", "evidence": dirty, "prevention": dirty}], note=dirty), None, laws)
    assert line["hazards"]["slip_trip"]["evidence"] == "첫 줄이다. 둘째 줄이다. 끝이다."
    assert line["hazards"]["slip_trip"]["prevention"] == "첫 줄이다. 둘째 줄이다. 끝이다."
    assert info["n_text_replaced"] == 0 and info["n_clipped"] == 0
    pp.dump_line(line).encode("utf-8")                      # no lone surrogate left
    line, _ = pp.to_line(ID, answer([], note=dirty), None, laws)
    assert line["scene_evidence"] == "첫 줄이다. 둘째 줄이다. 끝이다."
    assert pp.clean_text("가 나", 240) == ("가 나", False)      # NFC
    assert pp.clean_text(["첫 문장이다.", 3, "둘째 문장이다."], 240) == ("첫 문장이다. 둘째 문장이다.", False)


@pytest.mark.parametrize("blank", BLANKS + [12, 0.5, True, [], {}, [1, 2], "\U000e0041", "- · -", "⚠\uFE0F"])
def test_blank_sentences_get_the_generic_sentence_for_the_code(blank, laws):
    for code in ALL_CODES:
        raw = {"scene_state": "hazard", "hazards": [{"code": code, "evidence": blank, "prevention": blank}]}
        line, info = pp.to_line(ID, raw, RuntimeConfig(include_rare_codes=True), laws)
        assert codes_of(line) == [code]                                       # the code is kept
        assert line["hazards"][code]["evidence"] == pp.GENERIC_EVIDENCE[code]
        assert line["hazards"][code]["prevention"] == pp.GENERIC_PREVENTION[code]
        assert info["n_text_replaced"] == 2 and kit_problem(line) is None
    line, info = pp.to_line(ID, {"scene_state": "no_visible_hazard", "hazards": [], "scene_note": blank}, None, laws)
    assert line["scene_evidence"] == pp.FALLBACK_SCENE and info["scene_fallback"] and not info["fell_back"]


def test_generic_sentences_are_valid_and_distinct():
    assert set(pp.GENERIC_EVIDENCE) == set(pp.GENERIC_PREVENTION) == set(ALL_CODES)
    sentences = list(pp.GENERIC_EVIDENCE.values()) + list(pp.GENERIC_PREVENTION.values()) + [pp.FALLBACK_SCENE]
    assert len(set(sentences)) == len(sentences)
    for sentence in sentences:
        assert pp.clean_text(sentence, EVIDENCE_MAX) == (sentence, False) and sentence.endswith("다.")


def test_scores_use_what_the_model_gave_or_the_default_for_the_code(laws):
    defaults = pp.hazard_defaults()
    assert defaults["slip_trip"] == (3, 2) and defaults["fall_height"] == (3, 4) and defaults["chemical_exposure"] == (5, 2)
    assert set(defaults) == set(ALL_CODES)

    def level(**fields):
        line, _ = pp.to_line(ID, {"hazards": [{"code": "fall_height", "evidence": "근거이다.", **fields}]}, None, laws)
        got = line["hazards"]["fall_height"]["risk_level"]
        assert got == build_risk_level(got["likelihood"]["score"], got["severity"]["score"])
        return got["likelihood"]["score"], got["severity"]["score"]

    assert level() == (3, 4)                                                     # nothing given: defaults of the code
    assert level(likelihood_score=5, severity_score=1) == (5, 1)
    assert level(likelihood=2, severity=3) == (2, 3)                             # aliases
    assert level(risk_level=build_risk_level(4, 2)) == (4, 2)                    # final-format object
    assert level(likelihood={"grade": "최상", "score": 5}, severity={"grade": "소"}) == (5, 1)
    assert level(likelihood_score="상", severity_score="대") == (4, 3)           # grade names
    assert level(likelihood_score="중", severity_score="중") == (3, 2)           # the same word means 3 and 2
    assert level(likelihood_score="4", severity_score=" 2 ") == (4, 2)
    assert level(likelihood_score="4점", severity_score="3/4") == (4, 3)
    assert level(likelihood_score=0, severity_score=9) == (1, 4)                 # out of range: clamped
    assert level(likelihood_score=-7, severity_score=-7) == (1, 1)
    assert level(likelihood_score=3.6, severity_score=1.2) == (4, 1)
    assert level(likelihood_score=None, severity_score="높음") == (3, 4)          # unusable: defaults
    assert level(likelihood_score=float("nan"), severity_score=float("inf")) == (3, 4)
    assert level(likelihood_score=True, severity_score=[2]) == (3, 4)
    assert level(likelihood_score="1e999", severity_score="") == (3, 4)


def test_references_valid_ones_are_kept_else_defaults(laws):
    def refs(references=None, cfg=None, code="slip_trip", key="references"):
        hazard = {"code": code, "evidence": "근거이다.", "prevention": "조치한다."}
        if references is not None:
            hazard[key] = references
        line, info = pp.to_line(ID, {"hazards": [hazard]}, cfg or RuntimeConfig(include_rare_codes=True), laws)
        assert kit_problem(line) is None
        got = line["hazards"][code].get("references")
        assert got is None or (0 < len(got) <= 3 and all(r["kind"] == "law" and laws.exists(r["id"]) for r in got))
        return (None if got is None else [r["id"] for r in got]), info

    # the model gives none (the trained format): defaults for the code, as many as the config asks
    assert refs()[0] == ["OSH-3"]
    assert refs(cfg=RuntimeConfig(max_refs=3))[0] == ["OSH-3", "OSH-22", "OSH-4"]
    assert refs(cfg=RuntimeConfig(max_refs=2), code="fall_height")[0] == ["OSH-43", "OSH-56"]
    assert refs(cfg=RuntimeConfig(max_refs=0))[0] is None                         # field omitted
    assert refs(cfg=RuntimeConfig(max_refs=3, include_rare_codes=True), code="thermal_weather")[0] is None   # no default exists
    got, info = refs()
    assert info["n_refs_default"] == 1 and info["n_refs_dropped"] == 0
    # valid ones in the raw output are kept in order, max_refs at most (it caps every reference, not only the defaults)
    cited = ["OSH-43", "제56조", {"kind": "law", "id": "OSH-42"}, "OSH-24"]
    got, info = refs(cited, cfg=RuntimeConfig(max_refs=3))
    assert got == ["OSH-43", "OSH-56", "OSH-42"] and info["n_refs_dropped"] == 1 and info["n_refs_default"] == 0
    got, info = refs(cited, cfg=RuntimeConfig(max_refs=1))
    assert got == ["OSH-43"] and info["n_refs_dropped"] == 3 and info["n_refs_default"] == 0
    got, info = refs(cited, cfg=RuntimeConfig(max_refs=0))
    assert got is None and info["n_refs_default"] == 0                              # max_refs 0: no reference at all
    assert refs(["OSH-43", "OSH-43", "osh 43", 43])[0] == ["OSH-43"]
    assert refs("산업안전보건기준에 관한 규칙 제3조(전도의 방지), 제4조(작업장의 청결)", RuntimeConfig(max_refs=3))[0] == ["OSH-3", "OSH-4"]
    assert refs({"kind": "law", "id": "OSH-4-2"})[0] == ["OSH-4-2"]
    assert refs([{"id": "273603:article:14:p:1", "law_id": "007363", "article": "제14조"}], key="related_laws")[0] == ["OSH-14"]
    # articles that do not exist, deleted or moved ones, other statutes and unverifiable kinds are never written
    got, info = refs(["OSH-99999", "OSH-71", {"kind": "law", "id": "OSH-336"}, "법령 없음", "산업안전보건법 제38조",
                      {"kind": "case", "id": "B1234567890123/abcdefghij0123456789"}, None, 3.5])
    assert got == ["OSH-3"] and info["n_refs_dropped"] == 8 and info["n_refs_default"] == 1
    assert refs(["OSH-71", "OSH-22"])[0] == ["OSH-22"]
    many = ["OSH-%d" % n for n in range(1, 40)]
    three = RuntimeConfig(max_refs=3)
    assert refs(many, three)[0] == [law_id for law_id in many if laws.exists(law_id)][:3]      # the first three that exist
    assert refs(many)[0] == [law_id for law_id in many if laws.exists(law_id)][:1]
    if laws.source == "file":
        assert refs(many, three)[0] == ["OSH-1", "OSH-2", "OSH-3"]


def test_without_a_law_index_only_packaged_ids_are_cited():
    raw = {"hazards": [{"code": "fall_height", "evidence": "근거이다.", "prevention": "조치한다.", "references": ["OSH-1", "OSH-56"]}]}
    line, _ = pp.to_line(ID, raw, RuntimeConfig())            # laws=None
    assert line["hazards"]["fall_height"]["references"] == [{"kind": "law", "id": "OSH-56"}]    # OSH-1 cannot be verified
    line, _ = pp.to_line(ID, {"hazards": [{"code": "fall_height"}]}, RuntimeConfig(max_refs=3))
    assert [r["id"] for r in line["hazards"]["fall_height"]["references"]] == ["OSH-43", "OSH-56", "OSH-42"]
    lines, summary = pp.finalize([ID], {ID: raw}, RuntimeConfig())
    assert summary["laws_source"] == "packaged" and kit_problem(lines[0]) is None


def test_status_and_scene_evidence(laws):
    line, info = pp.to_line(ID, text(answer([], note="통로에 적치물이 없다.")), None, laws)
    assert line == {"schema_version": "1.0", "image_id": ID, "status": "no_visible_hazard", "hazards": {},
                    "scene_evidence": "통로에 적치물이 없다."}
    assert list(line) == ["schema_version", "image_id", "status", "hazards", "scene_evidence"]
    assert not info["fell_back"] and not info["signalled_hazard"] and not info["scene_fallback"]
    line, _ = pp.to_line(ID, {"status": "no_visible_hazard", "hazards": {}, "scene_evidence": "난간이 설치되어 있다."}, None, laws)
    assert line["scene_evidence"] == "난간이 설치되어 있다."
    line, info = pp.to_line(ID, text(answer([{"code": "slip_trip", "evidence": "근거이다.", "prevention": "조치한다."}])), None, laws)
    assert "scene_evidence" not in line and list(line) == ["schema_version", "image_id", "status", "hazards"]
    assert list(line["hazards"]["slip_trip"]) == ["evidence", "risk_level", "prevention", "references"]
    for raw in (None, "", "죄송합니다.", "{}"):
        line, info = pp.to_line(ID, raw, None, laws)
        assert line["scene_evidence"] == pp.FALLBACK_SCENE and info["scene_fallback"] and not info["fell_back"]
    # the model said hazard, nothing could be saved: its scene note is still used, and the photo is counted
    line, info = pp.to_line(ID, text(answer([{"code": "모름"}], note="비계 위 작업 장면이다.")), None, laws)
    assert line["status"] == "no_visible_hazard" and line["scene_evidence"] == "비계 위 작업 장면이다." and info["fell_back"]
    # the model said no_visible_hazard but listed a usable item: the item wins and the conflict is counted
    line, info = pp.to_line(ID, text(answer([{"code": "slip_trip"}], state="no_visible_hazard")), None, laws)
    assert line["status"] == "hazard" and info["state_conflict"] and not info["fell_back"]


def test_parse_levels_and_counters(laws):
    good = text(answer([{"code": "slip_trip", "evidence": "근거이다.", "prevention": "조치한다."}]))
    cases = {
        "a" * 32: (good, "clean"),
        "b" * 32: ("```json\n" + good + "\n```", "extracted"),
        "c" * 32: (good[:-25], "repaired"),
        "d" * 32: ("code: slip_trip\nevidence: 근거이다.", "pattern"),
        "e" * 32: ("모르겠습니다.", "failed"),
        "f" * 32: (None, "missing"),
        "0" * 32: (json.loads(good), "clean"),
        "1" * 32: ('{"scene_state":"hazard","hazards":[{"code":"slip_tr', "repaired"),      # cut inside the code
    }
    for image_id, (raw, level) in cases.items():
        assert pp.to_line(image_id, raw, None, laws)[1]["parse"] == level, level
    lines, summary = pp.finalize(list(cases), {k: v[0] for k, v in cases.items()}, RuntimeConfig(), laws)
    assert summary["parse"] == {"clean": 2, "extracted": 1, "failed": 1, "missing": 1, "pattern": 1, "repaired": 2}
    assert summary["n_parse_failed"] == 4 and summary["n_salvaged"] == 2 and summary["n_missing_output"] == 1
    assert summary["n_hazard"] == 5 and summary["n_no_visible"] == 3 and summary["n_items_kept"] == 5
    assert summary["fell_back_ids"] == ["1" * 32] and summary["n_fell_back_to_no_visible"] == 1
    assert summary["n_items_dropped"] == {"unknown_code": 1} and summary["codes"] == {"slip_trip": 5}
    assert summary["n_scene_fallback"] == 3 and summary["laws_source"] in ("file", "packaged")
    assert json.loads(json.dumps(summary)) == summary                       # plain data, ready for a log


def test_pattern_salvage_reads_fields_in_any_order(laws):
    raw = ('hazards = [ {evidence: "개구부에 덮개가 없다.", prevention: "덮개를 설치한다.", severity_score: 4, code: fall_height, '
           'likelihood: "상"} , {"code" => "fire_thermal", "evidence" => "불티가 튄다.", "likelihood_score" => 5 ')
    line, info = pp.to_line(ID, raw, None, laws)
    assert info["parse"] in ("pattern", "repaired") and codes_of(line) == ["fall_height", "fire_explosion"]
    first = line["hazards"]["fall_height"]
    assert first["evidence"] == "개구부에 덮개가 없다." and first["prevention"] == "덮개를 설치한다."
    assert first["risk_level"] == build_risk_level(4, 4)
    assert line["hazards"]["fire_explosion"]["evidence"] == "불티가 튄다."
    assert line["hazards"]["fire_explosion"]["risk_level"]["likelihood"]["score"] == 5
    # half-quoted and oddly cased keys are still the same keys
    raw = '{scene_state": "hazard", "Hazards": [{code": "slip_trip", Evidence": "바닥에 물이 고여 있다.", "prevention ": "물기를 제거한다."}]}'
    line, info = pp.to_line(ID, raw, None, laws)
    assert codes_of(line) == ["slip_trip"] and line["hazards"]["slip_trip"]["evidence"] == "바닥에 물이 고여 있다."
    assert line["hazards"]["slip_trip"]["prevention"] == "물기를 제거한다."
    # a clean no_visible answer is never searched for patterns, even if its note mentions a code
    line, info = pp.to_line(ID, text(answer([], note="code: slip_trip 표지가 붙어 있다.")), None, laws)
    assert line["status"] == "no_visible_hazard" and not info["fell_back"]


def test_the_object_that_lists_hazards_is_the_answer(laws):
    good = text(answer([{"code": "slip_trip", "evidence": "근거이다.", "prevention": "조치한다."}]))
    for before in ("참고 {note: 추정임} ", "{scene: 현장} {status: 확인 중} ", '{"scene_note": "먼저 쓴 메모"}\n', "{} {{}} [{}] "):
        for raw in (before + good, before + good[:-30]):               # complete, and cut off
            line, info = pp.to_line(ID, raw, None, laws)
            assert codes_of(line) == ["slip_trip"] and line["hazards"]["slip_trip"]["evidence"] == "근거이다.", raw
    line, _ = pp.to_line(ID, '{"scene_note": "난간이 설치되어 있다."} 이상입니다 {끝}', None, laws)
    assert line["status"] == "no_visible_hazard" and line["scene_evidence"] == "난간이 설치되어 있다."
    # code-like keys beside real code keys do not hide the hazards
    raw = {"hazards": [{"slip_trip": {"evidence": "근거이다."}, "type": "list"}, {"type": "unknown"}, {"label": "fall_height"}]}
    line, info = pp.to_line(ID, raw, None, laws)
    assert codes_of(line) == ["slip_trip", "fall_height"] and info["dropped"] == [["unknown_code", "unknown"]]
    line, info = pp.to_line(ID, {"hazards": {"other": {"evidence": "근거이다."}, "category": "site"}}, None, laws)
    assert codes_of(line) == ["other"] and info["dropped"] == [["unknown_code", "category"]]


def test_duplicate_keys_keep_the_first_value(laws):
    raw = ('{"status":"hazard","hazards":{"slip_trip":{"evidence":"첫째 근거이다.","evidence":"둘째 근거이다.","prevention":"첫째 조치를 한다."},'
           '"slip_trip":{"evidence":"셋째 근거이다.","prevention":"둘째 조치를 한다."}}}')
    line, _ = pp.to_line(ID, raw, None, laws)
    assert line["hazards"]["slip_trip"]["evidence"] == "첫째 근거이다."
    assert line["hazards"]["slip_trip"]["prevention"] == "첫째 조치를 한다."


def test_self_check_replaces_a_bad_line_and_counts_it(laws, monkeypatch):
    raw = answer([{"code": "slip_trip", "evidence": "근거이다.", "prevention": "조치한다."}, {"code": "other"}])
    good, _ = pp.to_line(ID, raw, None, laws)
    assert pp.line_problem(good) == ""
    for breaker in (
        lambda line: line["hazards"]["slip_trip"].update(evidence="줄\n바꿈"),
        lambda line: line["hazards"]["slip_trip"].update(evidence="가" * 241),
        lambda line: line["hazards"]["slip_trip"].update(prevention="   "),
        lambda line: line["hazards"]["slip_trip"]["risk_level"]["risk"].update(grade="보통"),
        lambda line: line["hazards"]["slip_trip"]["risk_level"]["risk"].update(score=7),
        lambda line: line["hazards"]["slip_trip"].update(references=[{"kind": "law", "id": "OSH-3"}] * 4),
        lambda line: line["hazards"]["slip_trip"].update(references=[{"kind": "law", "id": "제3조"}]),
        lambda line: line["hazards"]["slip_trip"].update(extra=1),
        lambda line: line["hazards"].update({c: line["hazards"]["other"] for c in MAJOR_CODES[:4]}),
        lambda line: line["hazards"].update(unknown_code=line["hazards"]["other"]),
        lambda line: line.update(scene_evidence="위험이 있는 줄에는 쓸 수 없다."),
        lambda line: line.update(status="unknown"),
        lambda line: line.update(hazards={}),
        lambda line: line.update(image_id="XYZ"),
        lambda line: line.update(schema_version="2.0"),
        lambda line: line["hazards"]["slip_trip"].update(evidence="근거\ud800"),
    ):
        broken = json.loads(json.dumps(good))
        breaker(broken)
        assert pp.line_problem(broken) != ""
        if "\ud800" not in json.dumps(broken, ensure_ascii=False):
            assert kit_problem(broken) is not None           # the self-check and the kit agree that it is bad
    # a builder that goes wrong: the code is kept in a minimal line, and the event is counted
    monkeypatch.setattr(pp, "_build_item", lambda code, *a: {"evidence": "", "risk_level": build_risk_level(1, 1), "prevention": "x"})
    line, info = pp.to_line(ID, raw, None, laws)
    assert info["selfcheck"] and codes_of(line) == ["slip_trip", "other"] and kit_problem(line) is None
    assert line["hazards"]["other"]["evidence"] == pp.GENERIC_EVIDENCE["other"] and "references" not in line["hazards"]["other"]
    lines, summary = pp.finalize([ID], {ID: raw}, None, laws)
    assert summary["n_selfcheck_failed"] == 1 and summary["selfcheck_failed_ids"] == [ID] and summary["n_hazard"] == 1
    # even the minimal line fails: the guaranteed line, and the photo is reported as a fallback
    monkeypatch.setattr(pp, "_minimal_item", lambda code: {"evidence": ""})
    line, info = pp.to_line(ID, raw, None, laws)
    assert info["selfcheck"] and info["fell_back"] and info["status"] == "no_visible_hazard"
    assert line == {"schema_version": "1.0", "image_id": ID, "status": "no_visible_hazard", "hazards": {},
                    "scene_evidence": pp.FALLBACK_SCENE} and kit_problem(line) is None
    # an exception while building an item: still the code, with generic sentences
    monkeypatch.undo()
    monkeypatch.setattr(pp, "_build_item", lambda *a: 1 / 0)
    line, info = pp.to_line(ID, raw, None, laws)
    assert codes_of(line) == ["slip_trip", "other"] and not info["selfcheck"] and kit_problem(line) is None


def test_internal_failure_still_gives_a_valid_line_and_keeps_codes(laws, monkeypatch):
    raw = text(answer([{"code": "slip_trip", "evidence": "근거이다."}, {"code": "confined_space"}, {"code": "fire_thermal"}]))
    monkeypatch.setattr(pp, "_parse_raw", lambda raw: 1 / 0)
    line, info = pp.to_line(ID, raw, RuntimeConfig(), laws)
    assert info["internal_error"] == "ZeroDivisionError" and not info["selfcheck"] and kit_problem(line) is None
    assert codes_of(line) == ["slip_trip", "fire_explosion"]                # found again by pattern, rare code still excluded
    assert line["hazards"]["slip_trip"]["evidence"] == pp.GENERIC_EVIDENCE["slip_trip"]
    line, info = pp.to_line(ID, {"hazards": [{"code": "slip_trip"}]}, RuntimeConfig(), laws)
    assert info["internal_error"] and line["status"] == "no_visible_hazard" and kit_problem(line) is None
    lines, summary = pp.finalize([ID], {ID: raw}, RuntimeConfig(), laws)
    assert summary["n_internal_errors"] == 1 and summary["n_hazard"] == 1 and "내부 오류 1건" in pp.format_summary(summary)


def test_missing_defaults_file_falls_back_to_built_in_scores(laws, monkeypatch, tmp_path):
    monkeypatch.setattr(pp, "HAZARD_DEFAULTS_PATH", tmp_path / "absent.json")
    monkeypatch.delitem(pp._cache, "scores", raising=False)
    line, info = pp.to_line(ID, {"hazards": [{"code": "fall_height"}]}, None, laws)
    assert line["hazards"]["fall_height"]["risk_level"] == build_risk_level(3, 2) and kit_problem(line) is None
    monkeypatch.delitem(pp._cache, "scores", raising=False)                 # the next caller reads the real file again


def test_self_check_works_without_jsonschema(laws, monkeypatch):
    monkeypatch.setitem(pp._cache, "validator", None)
    lines, summary = pp.finalize([ID], {ID: text(answer([{"code": "slip_trip", "evidence": "근거이다."}]))}, None, laws)
    assert summary["schema_check"] == "builtin" and summary["n_selfcheck_failed"] == 0 and kit_problem(lines[0]) is None
    bad = json.loads(json.dumps(lines[0]))
    bad["hazards"]["slip_trip"]["evidence"] = "탭\t문자"
    assert pp.line_problem(bad) != ""


def test_shipped_schema_copy_and_character_sets_match_the_kit():
    assert pp.SCHEMA_PATH.read_bytes() == KIT_SCHEMA.read_bytes()
    schema = json.loads(KIT_SCHEMA.read_text(encoding="utf-8"))
    assert schema["$defs"]["text"]["pattern"] == "[^" + pp.SCHEMA_BLANK + "]"
    assert schema["$defs"]["text"]["not"]["pattern"] == "[" + pp.SCHEMA_FORBIDDEN + "]"
    assert schema["$defs"]["evidence"]["maxLength"] == EVIDENCE_MAX and schema["$defs"]["prevention"]["maxLength"] == PREVENTION_MAX
    assert schema["properties"]["hazards"]["maxProperties"] == 3 and schema["$defs"]["hazard"]["properties"]["references"]["maxItems"] == 3
    assert tuple(schema["properties"]["hazards"]["propertyNames"]["enum"]) == ALL_CODES


def test_finalize_one_line_per_manifest_id(laws):
    a, b, c = "a" * 32, "b" * 32, "c" * 32
    good = text(answer([{"code": "slip_trip"}]))
    lines, summary = pp.finalize([a, {"image_id": b}, a, c, b], {a: good, "f" * 32: good, 7: good}, RuntimeConfig(), laws)
    assert [line["image_id"] for line in lines] == [a, b, c]                 # manifest order, each id once
    assert [line["status"] for line in lines] == ["hazard", "no_visible_hazard", "no_visible_hazard"]
    assert summary["n_total"] == 3 and summary["n_duplicate_manifest_ids"] == 2 and summary["n_unused_raw"] == 2
    assert summary["n_missing_output"] == 2 and summary["n_fell_back_to_no_visible"] == 0
    # an id the schema can never accept is still written as given (the server matches lines by id) and reported
    lines, summary = pp.finalize(["XYZ", a], {"XYZ": good}, RuntimeConfig(), laws)
    assert [line["image_id"] for line in lines] == ["XYZ", a] and lines[0]["status"] == "hazard"
    assert summary["n_bad_image_ids"] == 1 and summary["n_selfcheck_failed"] == 0


def test_finalize_is_deterministic(corpus, laws, default_run, tmp_path):
    again = run(corpus, RuntimeConfig(), laws, tmp_path)
    assert again["path"].read_bytes() == default_run["path"].read_bytes()
    assert again["summary"] == default_run["summary"]
    assert hashlib.sha256(again["path"].read_bytes()).hexdigest() == hashlib.sha256(default_run["path"].read_bytes()).hexdigest()


def test_write_submission_writes_only_the_one_file(tmp_path, laws):
    lines, _ = pp.finalize(["a" * 32, "b" * 32], {"a" * 32: text(answer([{"code": "slip_trip", "evidence": "케이블 \"고리\"가 있다."}]))}, None, laws)
    out = tmp_path / "deep" / "output"
    path = pp.write_submission(out, lines)
    assert path == out / "submission.jsonl" and os.listdir(out) == ["submission.jsonl"]
    data = path.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf") and data.endswith(b"\n") and data.count(b"\n") == 2 and b"\r" not in data
    rows = data.decode("utf-8").splitlines()
    assert rows == [json.dumps(line, ensure_ascii=False, separators=(",", ":")) for line in lines]     # compact
    assert "케이블" in rows[0] and "\\u" not in rows[0]                                                # not ASCII-escaped
    # writing again replaces the file; a symlink or a hard link (both void under the kit) becomes a regular file
    assert pp.write_submission(out, lines[:1]).read_bytes().count(b"\n") == 1
    elsewhere = tmp_path / "elsewhere.jsonl"
    elsewhere.write_text("old", encoding="utf-8")
    for make_link in (os.symlink, os.link):
        path.unlink()
        make_link(elsewhere, path)
        pp.write_submission(out, lines)
        stat = os.lstat(path)
        assert stat.st_mode & 0o170000 == 0o100000 and stat.st_nlink == 1
        assert elsewhere.read_text(encoding="utf-8") == "old" and os.listdir(out) == ["submission.jsonl"]
    assert pp.write_submission(out, []).read_bytes() == b""


@pytest.mark.skipif(not TRAIN_JSONL.is_file() or not LAWS_JSONL.is_file(), reason="제공 데이터가 없음")
def test_training_labels_pass_through_unchanged(laws):
    """A line that is already in the final format comes back as it went in (all 1,045 training targets)."""
    cfg = RuntimeConfig(include_rare_codes=True, max_refs=3)
    rows = [json.loads(row) for row in TRAIN_JSONL.read_text(encoding="utf-8").splitlines() if row.strip()]
    changed = 0
    for n, row in enumerate(rows):
        image_id = f"{n:032x}"
        target = json.loads(json.dumps(dict(row["target"], image_id=image_id)))
        line, info = pp.to_line(image_id, json.dumps(row["target"], ensure_ascii=False), cfg, laws)
        for code, hazard in target["hazards"].items():
            if not hazard["references"]:
                # 56 label items cite nothing: such an item gets the default statutes; nothing else may change
                del hazard["references"]
                line["hazards"].get(code, {}).pop("references", None)
        changed += line != target
        assert info["parse"] == "clean" and not info["dropped"] and not info["n_clipped"] and not info["n_text_replaced"]
        assert not info["n_refs_dropped"] and not info["selfcheck"]
    assert len(rows) == 1045 and changed == 0


@pytest.mark.skipif(not TRAIN_JSONL.is_file(), reason="제공 데이터가 없음")
def test_hazard_defaults_file_is_reproducible_and_is_the_mode():
    built = pp.render_hazard_defaults(TRAIN_JSONL)
    assert built == pp.render_hazard_defaults(TRAIN_JSONL)
    assert pp.HAZARD_DEFAULTS_PATH.read_text(encoding="utf-8") == built              # the committed file is current
    data = json.loads(built)
    assert list(data["codes"]) == list(ALL_CODES) and data["source"]["n_hazard_items"] == 942
    scores = {code: (Counter(), Counter()) for code in ALL_CODES}
    for row in TRAIN_JSONL.read_text(encoding="utf-8").splitlines():
        for code, hazard in json.loads(row)["target"]["hazards"].items():
            scores[code][0][hazard["risk_level"]["likelihood"]["score"]] += 1
            scores[code][1][hazard["risk_level"]["severity"]["score"]] += 1
    for code in ALL_CODES:
        likelihood, severity = scores[code]
        assert likelihood[data["codes"][code]["likelihood"]] == max(likelihood.values())
        assert severity[data["codes"][code]["severity"]] == max(severity.values())
        assert pp.hazard_defaults()[code] == (data["codes"][code]["likelihood"], data["codes"][code]["severity"])
        assert data["codes"][code]["n"] == sum(likelihood.values())
    assert pp.main(["--check-defaults"]) == 0


def test_command_line_turns_raw_outputs_into_a_submission(tmp_path, corpus):
    inp, out = tmp_path / "input", tmp_path / "output"
    inp.mkdir()
    cases = [c for c in corpus if isinstance(c["raw"], str) and len(c["raw"]) < 5000][:40]
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": c["id"]}) + "\n" for c in cases), encoding="utf-8")
    rows = [{"image_id": c["id"], "raw": c["raw"]} for c in cases[:20]] + [{"sample_id": c["id"], "prediction": c["raw"]} for c in cases[20:]]
    (tmp_path / "raw.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) + "not json\n", encoding="utf-8")
    command = [sys.executable, "-m", "kw.rt.postprocess", "--input-dir", str(inp), "--raw", str(tmp_path / "raw.jsonl"),
               "--output-dir", str(out)] + (["--laws", str(LAWS_JSONL)] if LAWS_JSONL.is_file() else [])
    done = subprocess.run(command, cwd=REPO, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    assert "후처리 요약: 전체 40장" in done.stdout and "(n_fell_back_to_no_visible):" in done.stdout
    assert os.listdir(out) == ["submission.jsonl"]
    kit = kitcheck.run_kit_script(inp, out)
    assert (kit.valid, kit.total) == (40, 40), kit.stdout
    written = {json.loads(row)["image_id"]: json.loads(row) for row in (out / "submission.jsonl").read_text(encoding="utf-8").splitlines()}
    for case in cases:
        if case["must"] is None:
            assert codes_of(written[case["id"]]) == case["codes"], case["kind"]
