"""Adversarial tests, second independent verifier (2026-11-28, commit 42e9739): kw.rt.postprocess,
kw.rt.header, kw.rt.laws and kw.formatcheck.

    .venv/bin/python -m pytest tests/adversarial/test_adv_pp_opus.py -q              # open defects show as xfailed
    .venv/bin/python -m pytest tests/adversarial/test_adv_pp_opus.py -q --runxfail   # open defects show as failures

Part 1 holds what could not be broken, with generators and seeds of its own (not those of
test_adv_postprocess.py): code points drawn from every Unicode general category, hand-serialised JSON
with duplicate keys, key and code spellings, numbers as strings, partial, contradictory and garbled Y/N
headers, header-only answers, cuts and single-character damage, answers inside JSON strings and
wrappers, bytes. Every file is judged by the organiser's script (kw.kitcheck.run_kit_script).

Part 2 reproduces defects this verifier found. Each test states the right behaviour and is marked
xfail(strict=True): green while the defect is open, red (XPASS) once it is fixed. The reason string
starts with the severity. Defects already pinned by test_adv_postprocess.py are not repeated here.
All Part 2 defects were fixed on 2026-11-28 (postprocess-formatcheck fixer); their markers are gone.
"""

import hashlib
import json
import os
import random
import re
import unicodedata
from pathlib import Path

import pytest

from kw import formatcheck, kitcheck
from kw.paths import BASELINE_DIR, DATA as DATA_DIR, LAWS_JSONL, REPO
from kw.rt import header
from kw.rt import postprocess as pp
from kw.rt.codes import ALL_CODES, BASELINE_ALIASES, MAJOR_CODES, RARE_CODES
from kw.rt.laws import LawIndex, normalise_ref

ITEM_A = {"code": "fall_height", "evidence": "작업자가 난간 없는 슬래브 단부에 서 있다.", "prevention": "단부에 안전난간을 설치하고 안전대를 건다.",
          "likelihood_score": 4, "severity_score": 3}
ITEM_B = {"code": "slip_trip", "evidence": "통로 바닥에 호스와 케이블이 엉켜 있다.", "prevention": "호스와 케이블을 정리해 통로를 확보한다.",
          "likelihood_score": 3, "severity_score": 2}
ITEM_C = {"code": "other", "evidence": "거푸집 자재가 벽에 기대어 기울어 있다.", "prevention": "자재를 눕혀 쌓고 고정한다.",
          "likelihood_score": 3, "severity_score": 2}


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def iid(name):
    return hashlib.sha256(("adv-opus:" + str(name)).encode("utf-8")).hexdigest()[:32]


@pytest.fixture(scope="module")
def laws():
    if not LAWS_JSONL.is_file():
        pytest.skip("법령 파일(kwater-baseline/assets/laws.jsonl)이 없습니다")
    return LawIndex.load(LAWS_JSONL)


def organiser(folder, ids, lines):
    inp, out = folder / "in", folder / "out"
    inp.mkdir(parents=True)
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    pp.write_submission(out, lines)
    return kitcheck.run_kit_script(inp, out), inp, out


# ==============================================================================================
# Part 1. Areas that held.

_POOLS = {}


def _category_pool(category):
    if not _POOLS:
        for cp in range(0x110000):
            _POOLS.setdefault(unicodedata.category(chr(cp)), []).append(cp)
    return _POOLS[category]


SPECIAL = [0x00, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x1C, 0x1F, 0x20, 0x7F, 0x85, 0xA0, 0xAD, 0x34F, 0x61C, 0x115F, 0x1160, 0x1680,
           0x17B4, 0x180E, 0x2000, 0x200A, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2028, 0x2029, 0x202A, 0x202E, 0x202F,
           0x205F, 0x2060, 0x2066, 0x2069, 0x206F, 0x2800, 0x3000, 0x3164, 0xFE00, 0xFE0F, 0xFEFF, 0xFFA0, 0xFFF9, 0xFFFB,
           0xFFFC, 0xFFFD, 0xFFFE, 0xFFFF, 0xD800, 0xDBFF, 0xDC00, 0xDFFF, 0x1D173, 0x1D17A, 0xE0001, 0xE0020, 0xE007F,
           0xE0100, 0xE01EF, 0xF0000, 0x10FFFD, 0x10FFFF, 0x1F3FB, 0x13430, 0x1BCA0]
CATEGORIES = ["Cc", "Cf", "Cs", "Co", "Cn", "Zs", "Zl", "Zp", "Mn", "Me", "Mc", "So", "Sk", "Lo", "Lm", "Nd", "No", "Pd", "Po", "Ps", "Pe"]
PHRASES = ["비계 상부 작업발판이 일부 빠져 있다", "용접 불티가 가연성 자재 쪽으로 튄다", "분전반 문이 열려 단자가 노출되어 있다",
           "인양 중인 철근 다발 아래로 작업자가 지나간다", "통로에 호스와 케이블이 엉켜 있다", "회전하는 벨트 덮개가 없다",
           "절단 분진이 작업자 얼굴 쪽으로 퍼진다", "굴착면에 흙막이가 없다", "안전난간을 설치한다", "출입을 통제한다"]
STITCH = ["\U0001F468‍\U0001F527", "\ud83d", "각", "́́", "\U0001F1F0\U0001F1F7", "‍"]


def _char(rng):
    if rng.random() < 0.25:
        return chr(rng.choice(SPECIAL))
    return chr(rng.choice(_category_pool(rng.choice(CATEGORIES))))


def _text(rng, cap):
    mode = rng.random()
    if mode < 0.07:
        return "".join(_char(rng) for _ in range(rng.randint(0, cap + 30)))
    if mode < 0.12:
        return ""
    target = rng.choice([cap - 3, cap - 1, cap, cap + 1, cap + 3, cap * 3, rng.randint(1, cap), rng.randint(cap, cap * 12)])
    out, n = [], 0
    while n < target:
        r = rng.random()
        if r < 0.45:
            phrase = rng.choice(PHRASES)
            if rng.random() < 0.25:
                phrase = unicodedata.normalize("NFD", phrase)
            out.append(phrase + rng.choice([" ", ". ", ", ", "다. ", "\n", "\t", "　", ""]))
        elif r < 0.75:
            out.append(_char(rng))
        elif r < 0.85:
            out.append(chr(rng.choice(_category_pool("So"))) + rng.choice(["‍", "️", "\U0001F3FB", "́", "⃣"]))
        else:
            out.append(rng.choice(".!?。…—·,;:\"'{}[]()\\/"))
        n += len(out[-1])
    text = "".join(out)
    if rng.random() < 0.5 and len(text) > 2:
        at = min(len(text), rng.choice([cap - 1, cap, cap + 1]))
        text = text[:at] + rng.choice(STITCH) + text[at:]
    return text


_ALIAS_OF = {code: alias for alias, code in BASELINE_ALIASES.items()}


def _code(rng, code):
    r = rng.random()
    if r < 0.55:
        return code
    if r < 0.65 and code in _ALIAS_OF:
        return _ALIAS_OF[code]
    if r < 0.75:
        return code.upper()
    if r < 0.82:
        return " " + code + " "
    if r < 0.88:
        return code.replace("_", " ").title()
    if r < 0.93:
        return code.replace("_", "-")
    return "`" + code + "`"


def _score(rng, high):
    return rng.choice([rng.randint(1, high), str(rng.randint(1, high)), rng.randint(-3, 9), rng.random() * 7, "상", "최대", "중", "",
                       None, "NaN", "1e999", "-0", "３", f"{rng.randint(1, high)}점", [rng.randint(1, high)], {"score": rng.randint(1, high)},
                       True, 10 ** 30, "0x3", "٣"])


KEYS = {
    "code": ["code", "Code", "CODE", "hazard_code", "hazard_type", "type", "category", "label", " code", "code "],
    "evidence": ["evidence", "Evidence", "reason", "rationale", "근거"],
    "prevention": ["prevention", "measure", "countermeasure", "action", "prevention_measure", "예방"],
    "likelihood": ["likelihood_score", "likelihood", "Likelihood_Score"],
    "severity": ["severity_score", "severity", "SEVERITY"],
    "state": ["scene_state", "status", "state", "State"],
    "hazards": ["hazards", "hazard", "risks", "Hazards"],
    "note": ["scene_note", "scene_evidence", "note", "scene"],
}
REFS = [["OSH-43"], [{"article": 22}], ["제38조", "제208조"], "OSH-0", [{"kind": "case", "id": "B0000000000000/AAAAAAAAAAAAAAAAAAAA"}],
        [{"law_name": "산업안전보건기준에 관한 규칙", "article": "제13조"}], ["OSH-336", "OSH-1"], [None, 3, True]]


def _pairs_json(rng, pairs):
    """Serialise (key, value) pairs by hand, so repeated keys survive."""
    parts = []
    for key, value in pairs:
        try:
            text = json.dumps(value, ensure_ascii=rng.random() < 0.4, allow_nan=True)
        except (TypeError, ValueError):
            text = json.dumps(str(value))
        parts.append(json.dumps(key, ensure_ascii=False) + ":" + text)
    return "{" + ",".join(parts) + "}"


def _header(rng, yes, codes):
    lines = [f"{code}: {'Y' if code in yes else 'N'}" for code in codes]
    r = rng.random()
    if r < 0.15:
        lines = lines[:rng.randint(0, len(lines) - 1)]                                  # partial
    elif r < 0.25:
        rng.shuffle(lines)
    elif r < 0.32:
        lines = [line.lower() for line in lines]
    elif r < 0.38:
        lines = [line.replace(": Y", ": yes").replace(": N", ": no") for line in lines]
    elif r < 0.44:
        lines = ["- " + line for line in lines]
    elif r < 0.50:
        lines = lines + [f"{code}: {'N' if code in yes else 'Y'}" for code in codes]  # contradictory repeat
    elif r < 0.55:
        lines = [line.replace(": ", ":") for line in lines]
    return "\n".join(lines) + rng.choice(["\n", "\r\n", "", "\n\n", " "])


def hostile_answer(rng, codes_on):
    """(raw, text): raw is what to_line receives, text the string it came from (for the no-invention check)."""
    chosen = [rng.choice(ALL_CODES) for _ in range(rng.choice([0, 0, 1, 1, 1, 2, 2, 3, 4, 5]))]
    items = []
    for code in chosen:
        pairs = [(rng.choice(KEYS["code"]), _code(rng, code)), (rng.choice(KEYS["evidence"]), _text(rng, 240)),
                 (rng.choice(KEYS["prevention"]), _text(rng, 480)), (rng.choice(KEYS["likelihood"]), _score(rng, 5)),
                 (rng.choice(KEYS["severity"]), _score(rng, 4))]
        if rng.random() < 0.3:
            pairs.append((rng.choice(["references", "related_laws", "laws", "refs"]), rng.choice(REFS)))
        if rng.random() < 0.1:
            pairs.append(pairs[0])                                    # repeated code key
        if rng.random() < 0.1:
            pairs.append((pairs[1][0], _text(rng, 240)))              # repeated evidence key
        rng.shuffle(pairs)
        items.append(pairs)
    state = rng.choice(["hazard", "no_visible_hazard", "hazard", "Hazard", "위험", "안위험", None, True, "unknown"])
    shape = rng.random()
    if shape < 0.6:
        body = "[" + ",".join(_pairs_json(rng, pairs) for pairs in items) + "]"
    elif shape < 0.8:
        body = "{" + ",".join(json.dumps(_code(rng, code), ensure_ascii=False) + ":"
                              + _pairs_json(rng, [kv for kv in pairs if kv[0] not in KEYS["code"]])
                              for code, pairs in zip(chosen, items)) + "}"
    elif shape < 0.9:
        body = json.dumps(", ".join(_code(rng, code) for code in chosen), ensure_ascii=False)
    else:
        body = json.dumps([_code(rng, code) for code in chosen], ensure_ascii=False)
    top = [(rng.choice(KEYS["state"]), state), (rng.choice(KEYS["note"]), _text(rng, 240))]
    rng.shuffle(top)
    text = "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + json.dumps(v, ensure_ascii=rng.random() < 0.5) for k, v in top)
    text += "," + json.dumps(rng.choice(KEYS["hazards"])) + ":" + body + "}"
    if rng.random() < 0.08:
        text = text.replace('"hazards"', '"hazards":[],"hazards"', 1)            # repeated hazards key, empty first
    wrap = rng.random()
    if wrap < 0.1:
        text = "```json\n" + text + "\n```"
    elif wrap < 0.15:
        text = "답변: " + text + " 이상입니다."
    elif wrap < 0.2:
        text = json.dumps(text)                                                    # the answer inside a JSON string
    elif wrap < 0.24:
        text = json.dumps({"prediction": text}, ensure_ascii=False)
    if rng.random() < 0.35:
        yes = [code for code in chosen if code in codes_on] or ([] if rng.random() < 0.5 else [rng.choice(codes_on)])
        text = _header(rng, set(yes), codes_on) + text
    damage = rng.random()
    if damage < 0.15:
        text = text[:rng.randint(0, len(text))]
    elif damage < 0.22:
        k = rng.randint(0, max(0, len(text) - 1))
        text = text[:k] + rng.choice(['"', "{", "}", ",", "\\", "]", "\n", "\x00", "\ud800"]) + text[k + 1:]
    elif damage < 0.25:
        text = text.split("{", 1)[0]                                               # header only, or nothing
    last = rng.random()
    if last < 0.05:
        return text.encode("utf-8", "surrogatepass"), text
    if last < 0.08:
        try:
            return json.loads(text), text
        except ValueError:
            return text, text
    return text, text


def _mentioned(code, text):
    flat = re.sub(r"[\s\-]+", "_", text.lower())
    return code in flat or any(alias in flat for alias, target in BASELINE_ALIASES.items() if target == code)


@pytest.mark.parametrize("name,cfg,gate", [("default", None, "major"), ("rare", {"include_rare_codes": True, "max_refs": 3}, "all"),
                                           ("two", {"max_hazards": 2, "max_refs": 2}, "major")])
def test_category_corpus_is_accepted_by_the_organiser_script(name, cfg, gate, laws, tmp_path):
    rng = random.Random(f"opus-corpus-{name}-1128")
    on = ALL_CODES if pp.include_rare_codes(cfg) else MAJOR_CODES
    ids, raws, texts = [], {}, {}
    for k in range(1200):
        image_id = iid(f"{name}:{k}")
        raws[image_id], texts[image_id] = hostile_answer(rng, on)
        ids.append(image_id)
    lines, summary = pp.finalize(ids, raws, cfg, laws)
    again, _ = pp.finalize(ids, raws, cfg, laws)
    assert [pp.dump_line(line) for line in lines] == [pp.dump_line(line) for line in again]        # deterministic
    run, inp, out = organiser(tmp_path, ids, lines)
    assert run.all_valid and run.total == len(ids), run.stdout
    assert sorted(os.listdir(out)) == ["submission.jsonl"]
    assert summary["n_selfcheck_failed"] == 0 and summary["n_internal_errors"] == 0 and summary["n_override_ignored"] == 0
    report = formatcheck.check(inp, out, codes=gate)
    assert report.ok, [str(issue) for issue in report.extra_errors][:5]
    status, _ = formatcheck.load_law_status()
    limit = (cfg or {}).get("max_hazards", 3)
    for line in lines:
        assert len(line["hazards"]) <= limit
        for code, item in line["hazards"].items():
            assert code in on, (code, texts[line["image_id"]][:200])
            assert _mentioned(code, texts[line["image_id"]]), (code, texts[line["image_id"]][:300])     # never invented
            assert all(status.get(ref["id"]) == "active" for ref in item.get("references", []))


@pytest.mark.parametrize("folder", ["c6_v1", "c6_v1c", "v1h_v1", "v1h_v1c", "v1"])
def test_training_targets_round_trip(folder, laws):
    path = DATA_DIR / "train_fmt" / folder / "train.jsonl"
    if not path.is_file():
        pytest.skip(f"{path} 이 없습니다 (python -m kw.convert build)")
    rows = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines() if row.strip()]
    assert len(rows) > 1000
    for row in rows:
        line, info = pp.to_line(iid(row["sample_id"]), row["target"], None, laws)
        assert list(line["hazards"]) == row["codes"], row["sample_id"]
        body = json.loads(row["target"][row["target"].index("{"):])
        for item in body["hazards"]:
            got = line["hazards"][item["code"]]
            assert (got["evidence"], got["prevention"]) == (item["evidence"], item["prevention"])
            assert (got["risk_level"]["likelihood"]["score"], got["risk_level"]["severity"]["score"]) == (item["likelihood_score"], item["severity_score"])


def test_gold_lines_fed_back_come_out_unchanged(laws):
    path = DATA_DIR / "val" / "all" / "truth.jsonl"
    if not path.is_file():
        pytest.skip(f"{path} 이 없습니다 (python -m kw.evalinput build)")
    cfg = {"include_rare_codes": True, "max_refs": 3}
    n_same = n_lines = 0
    for text in path.read_text(encoding="utf-8").splitlines():
        gold = json.loads(text)
        line, _ = pp.to_line(gold["image_id"], text, cfg, laws)
        n_lines += 1
        n_same += line == gold
        for code, item in gold["hazards"].items():
            if item.get("references") == []:        # an empty list gets the default statutes; nothing else may change
                item.pop("references")
                line["hazards"][code].pop("references", None)
        assert line == gold, gold["image_id"]
    assert n_lines == 1045 and n_same >= 980          # measured: 990 identical, 55 lines differ only by default statutes


DAMAGE = {
    "missing_comma_between_items": lambda t: t.replace("},{", "}{"),
    "single_quotes": lambda t: t.replace('"', "'"),
    "unquoted_keys": lambda t: re.sub(r'"([a-z_]+)":', r"\1:", t),
    "text_after": lambda t: t + "\n위 결과는 사진에서 보이는 범위의 판단입니다. {끝}",
    "fence": lambda t: "```json\n" + t + "\n```",
    "pretty_printed_crlf": lambda t: t.replace(",", ",\r\n  ").replace(":", ": "),
    "escaped_quotes": lambda t: t.replace('"', '\\"'),
    "json_string": lambda t: '"' + t.replace('"', '\\"') + '"',
    "python_repr": lambda t: repr(json.loads(t)),
    "brace_text_before": lambda t: "{분석} 사진을 보면 다음과 같다.\n" + t,
    "empty_draft_first": lambda t: compact({"scene_state": "no_visible_hazard", "hazards": [], "scene_note": "초안"}) + "\n" + t,
    "answer_in_list": lambda t: "[" + t + "]",
    "bom_nbsp": lambda t: "﻿" + t.replace(":", ": "),
    "think_block": lambda t: "<think>\n사진에 난간이 없다. {\"code\": \"x\"}\n</think>\n" + t,
    "hyphen_codes": lambda t: re.sub(r'"code":"([a-z_]+)"', lambda m: '"code":"' + m.group(1).replace("_", "-") + '"', t),
    "code_in_list": lambda t: re.sub(r'"code":"([a-z_]+)"', r'"code":["\1"]', t),
    "code_key_last": lambda t: re.sub(r'\{"code":("[a-z_]+"),(.*?)("severity_score":\d)\}', r'{\2\3,"code":\1}', t),
    "doubled_quotes_on_key": lambda t: t.replace('"code"', '""code""'),
    "renamed_container": lambda t: t.replace('"hazards"', '"hazard_list"'),
}


@pytest.mark.parametrize("damage", sorted(DAMAGE))
def test_common_json_damage_keeps_every_code(damage, laws):
    path = DATA_DIR / "train_fmt" / "c6_v1c" / "train.jsonl"
    if not path.is_file():
        pytest.skip(f"{path} 이 없습니다 (python -m kw.convert build)")
    rows = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines() if row.strip()]
    for row in (row for row in rows if row["codes"]):
        line, _ = pp.to_line(iid(row["sample_id"]), DAMAGE[damage](row["target"]), None, laws)
        assert list(line["hazards"]) == row["codes"], row["sample_id"]


def test_c9_token_facts_hold_with_the_base_tokenizer():
    tokenizer_file = BASELINE_DIR / "base_model" / "tokenizer.json"
    if not tokenizer_file.is_file():
        pytest.skip("토크나이저 파일(kwater-baseline/base_model/tokenizer.json)이 없습니다")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    rare = {"include_rare_codes": True}
    assert header.yn_token_ids(tokenizer) == (809, 451)
    assert header.decision_steps(tokenizer) == [3, 9, 15, 23, 29, 35, 41, 45] and header.header_token_count(tokenizer) == 47
    assert header.header_token_count(tokenizer, rare) == 66
    rng = random.Random("opus-steps")
    for codes, cfg in ((MAJOR_CODES, None), (ALL_CODES, rare)):
        steps, length = header.decision_steps(tokenizer, cfg), header.header_token_count(tokenizer, cfg)
        for _ in range(100):
            yes = [code for code in codes if rng.random() < 0.3]
            ids = tokenizer.encode(header.build_header(yes, cfg) + compact({"scene_state": "hazard"}), add_special_tokens=False).ids
            assert [ids[step] == 809 for step in steps] == [code in yes for code in codes]
            assert tokenizer.id_to_token(ids[length]) == '{"'
            decisions, rest = header.parse_header(tokenizer.decode(ids), cfg)
            assert decisions == {code: code in yes for code in codes} and rest.startswith("{")


A_ID, B_ID = "a" * 32, "b" * 32


def _gate_variants(laws):
    good = {"scene_state": "hazard", "hazards": [ITEM_A]}
    line_a, line_b = pp.to_line(A_ID, good, None, laws)[0], pp.to_line(B_ID, good, None, laws)[0]

    def changed(edit, ascii_only=False):
        obj = json.loads(json.dumps(line_a))
        edit(obj)
        return json.dumps(obj, ensure_ascii=ascii_only)

    def refs(value):
        return lambda obj: obj["hazards"]["fall_height"].__setitem__("references", value)

    def evidence(value):
        return lambda obj: obj["hazards"]["fall_height"].__setitem__("evidence", value)

    a, b = json.dumps(line_a, ensure_ascii=False), json.dumps(line_b, ensure_ascii=False)
    return {        # name: (lines, kit valid count, gate verdict)
        "baseline": ([a, b], 2, True),
        "case_reference": ([changed(refs([{"kind": "case", "id": "B0000000000000/AAAAAAAAAAAAAAAAAAAA"}])), b], 2, True),
        "catalog_reference": ([changed(refs([{"kind": "catalog", "id": "C0123456789abcd"}])), b], 2, True),
        "law_kind_with_case_id": ([changed(refs([{"kind": "law", "id": "B0000000000000/AAAAAAAAAAAAAAAAAAAA"}])), b], 1, False),
        "osh_0": ([changed(refs([{"kind": "law", "id": "OSH-0"}])), b], 2, False),
        "osh_leading_zero": ([changed(refs([{"kind": "law", "id": "OSH-043"}])), b], 2, False),
        "four_references": ([changed(refs([{"kind": "law", "id": f"OSH-{n}"} for n in (42, 43, 44, 45)])), b], 1, False),
        "upper_case_id": ([changed(lambda obj: obj.__setitem__("image_id", A_ID.upper())), b], 1, False),
        "extra_top_level_field": ([changed(lambda obj: obj.__setitem__("note", "x")), b], 1, False),
        "schema_version_1": ([changed(lambda obj: obj.__setitem__("schema_version", "1")), b], 1, False),
        "schema_version_number": ([changed(lambda obj: obj.__setitem__("schema_version", 1.0)), b], 1, False),
        "float_scores": ([a.replace('"score": 4', '"score": 4.0'), b], 2, True),
        "boolean_score": ([a.replace('"score": 4}', '"score": true}'), b], 1, False),
        "repeated_key": ([a[:-1] + ', "status": "hazard"}', b], 1, False),
        "repeated_line": ([a, a, b], 1, False),
        "bom_first_line": (["﻿" + a, b], 2, True),
        "bom_second_line": ([a, "﻿" + b], 1, False),
        "crlf": ([a + "\r", b + "\r"], 2, True),
        "lone_surrogate_escape": ([changed(evidence("근거 \udc00 이다"), ascii_only=True), b], 2, True),
        "nul_escape": ([changed(evidence("근거\u0000"), ascii_only=True), b], 1, False),
        "raw_u2028": ([changed(evidence("근거 이다")), b], 1, False),
        "raw_u0085": ([changed(evidence("근거\u0085이다")), b], 1, False),
        "evidence_241": ([changed(evidence("가" * 241)), b], 1, False),
        "evidence_240_astral_escaped": ([changed(evidence("\U0001F600" * 240), ascii_only=True), b], 2, True),
        "evidence_240_nfd": ([changed(evidence("가" * 120)), b], 2, True),
        "evidence_241_nfd": ([changed(evidence("가" * 120 + "a")), b], 1, False),
        "evidence_blank_only": ([changed(evidence("　﻿ ")), b], 1, False),
        "rare_code": ([changed(lambda obj: obj["hazards"].__setitem__("confined_space", obj["hazards"].pop("fall_height"))), b], 2, False),
        "hazard_with_scene_evidence": ([changed(lambda obj: obj.__setitem__("scene_evidence", "x")), b], 1, False),
        "stray_lines": ([a, "[]", "", "  ", '{"image_id":"' + "c" * 32 + '","x":' + "[" * 3000 + "]" * 3000 + "}", b], 2, True),
    }


def test_gate_verdict_follows_the_organiser_script(laws, tmp_path):
    """The gate passes only what the organiser script counts N/N, and fails a file the script counts N/N only
    for its own extra errors (unknown_law, code_not_allowed)."""
    for n, (name, (lines, kit_valid, gate_ok)) in enumerate(sorted(_gate_variants(laws).items())):
        inp, out = tmp_path / f"{n}" / "in", tmp_path / f"{n}" / "out"
        inp.mkdir(parents=True)
        out.mkdir()
        (inp / "manifest.jsonl").write_text(json.dumps({"image_id": A_ID}) + "\n" + json.dumps({"image_id": B_ID}) + "\n", encoding="utf-8")
        (out / "submission.jsonl").write_bytes(("\n".join(lines) + "\n").encode("utf-8", "surrogatepass"))
        kit = kitcheck.run_kit_script(inp, out)
        report = formatcheck.check(inp, out)
        assert (kit.valid, report.ok) == (kit_valid, gate_ok), name
        assert not report.ok or kit.all_valid, name
        if kit.all_valid and not report.ok:
            assert {issue.kind for issue in report.extra_errors} <= {"unknown_law", "code_not_allowed"}, name
        assert report.port_valid == kit.valid, name


def test_statute_index_holds_only_articles_in_force(laws):
    status, _ = formatcheck.load_law_status()
    assert set(laws.ids()) == {law_id for law_id, state in status.items() if state == "active"}
    defaults = json.loads((REPO / "kw" / "rt" / "law_defaults.json").read_text(encoding="utf-8"))["codes"]
    assert all(laws.exists(row["id"]) for rows in defaults.values() for row in rows)
    assert set(pp._packaged_laws().ids()) <= set(laws.ids())
    for law_id in sorted(law_id for law_id, state in status.items() if state != "active"):
        raw = {"scene_state": "hazard", "hazards": [dict(ITEM_A, references=[law_id, law_id.replace("OSH-", "제") + "조"])]}
        line, _ = pp.to_line(iid(law_id), raw, {"max_refs": 0}, laws)
        assert "references" not in line["hazards"]["fall_height"], law_id


def _spellings(code):
    spaced = code.replace("_", " ")
    return [code, code.upper(), code.title(), f" {code} ", spaced, spaced.title(), code.replace("_", "-"), f"`{code}`", f"'{code}'",
            f'"{code}"', f"\t{code}\n", code + "​", "﻿" + code, code.replace("_", "  "), code.replace("_", " - "),
            unicodedata.normalize("NFKC", code), "".join(chr(ord(ch) + 0xFEE0) if "a" <= ch <= "z" else ch for ch in code)]


def test_rare_codes_are_never_written_with_the_default_config(laws):
    """Every spelling of a rare code, in every place a code can come from (items, keyed objects, code lists,
    pattern salvage, Y/N header, codes_override in each accepted shape): none is written while the switch is off."""
    for cfg in (None, {}, {"include_rare_codes": False}, {"include_rare_codes": 0}, {"include_rare_codes": None}):
        for rare in RARE_CODES:
            for spelling in _spellings(rare):
                item = dict(ITEM_A, code=spelling)
                raws = [
                    {"scene_state": "hazard", "hazards": [item]},
                    compact({"scene_state": "hazard", "hazards": [item, ITEM_B]}),
                    compact({"scene_state": "hazard", "hazards": {spelling: {"evidence": ITEM_A["evidence"]}}}),
                    compact({"scene_state": "hazard", "hazards": [spelling, "slip_trip"]}),
                    compact({"scene_state": "hazard", "hazards": f"{spelling}, slip_trip"}),
                    compact({spelling: {"evidence": ITEM_A["evidence"]}}),
                    f'scene_state: hazard, code: {spelling}, evidence: "{ITEM_A["evidence"]}" {{',
                    header.build_header([], {"include_rare_codes": True}).replace(f"{rare}: N", f"{spelling}: Y") + compact(item),
                    "".join(f"{code}: Y\n" for code in ALL_CODES) + compact(item),
                ]
                overrides = [None, [spelling], {spelling}, (spelling, "slip_trip"), spelling, {spelling: True}, [(spelling, True)]]
                for raw in raws:
                    for override in overrides:
                        line, info = pp.to_line(iid("rare"), raw, cfg, laws, override)
                        assert not set(line["hazards"]) & set(RARE_CODES), (cfg, spelling, raw, override)
                        assert pp.line_problem(line) == "" and not info["internal_error"]


# ==============================================================================================
# Part 2. Open defects found by this verifier. Each test states what would be right.

def defect(severity, text):
    return pytest.mark.xfail(strict=True, reason=f"{severity}: {text}")


def _prompt_example(path):
    return next(line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith('{"scene_state"'))


PROMPTS = [REPO / "prompts" / name for name in ("system_prompt_v1.txt", "system_prompt_v1c.txt", "system_prompt_v1c_h.txt")]
PROMPTS.append(BASELINE_DIR / "system_prompt.txt")


@pytest.mark.parametrize("answer_format", ["c6", "v1h"])
@pytest.mark.parametrize("prompt", PROMPTS, ids=lambda path: path.name)
def test_echoed_prompt_example_does_not_replace_the_answer(prompt, answer_format, laws):
    if not prompt.is_file():
        pytest.skip(f"{prompt} 이 없습니다")
    raw = _prompt_example(prompt) + "\n" + compact({"scene_state": "hazard", "hazards": [ITEM_B], "scene_note": "통로"})
    if answer_format == "v1h":
        raw = header.build_header(["slip_trip"]) + raw
    line, info = pp.to_line(iid("echo"), raw, None, laws)
    assert list(line["hazards"]) == ["slip_trip"]
    assert line["hazards"]["slip_trip"]["evidence"] == ITEM_B["evidence"], info["dropped"]


def test_item_without_closing_brace_keeps_the_next_item(laws):
    text = compact({"scene_state": "hazard", "hazards": [ITEM_A, ITEM_B, ITEM_C]}).replace("},{", ",{", 1)
    line, info = pp.to_line(iid("brace"), text, None, laws)
    assert list(line["hazards"]) == ["fall_height", "slip_trip", "other"], (list(line["hazards"]), info["dropped"])


@pytest.mark.parametrize("storm", [",{" * 45, ",[" * 45, "," + "{" * 45, ',{"code":' * 45], ids=["comma_brace", "comma_bracket", "braces", "code_keys"])
def test_runaway_openers_after_the_items_keep_the_items(storm, laws):
    text = compact({"scene_state": "hazard", "hazards": [ITEM_A, ITEM_B, ITEM_C]})[:-2] + storm
    line, info = pp.to_line(iid("storm"), text, None, laws)
    assert list(line["hazards"]) == ["fall_height", "slip_trip", "other"], info["parse"]


@pytest.mark.parametrize("make", [lambda p: list(p.items()), lambda p: sorted(p.items(), key=lambda kv: -kv[1]),
                                  lambda p: [(code, value > 0.5) for code, value in p.items()]], ids=["items", "sorted_items", "bool_pairs"])
def test_override_of_pairs_is_not_all_yes(make, laws):
    probs = {"fall_height": 0.91, "slip_trip": 0.04, "other": 0.02, "electrical_energy": 0.01}
    line, info = pp.to_line(iid("pairs"), compact({"scene_state": "hazard", "hazards": [ITEM_A]}), None, laws, make(probs))
    assert list(line["hazards"]) == ["fall_height"], (list(line["hazards"]), info["code_source"], info["override_ignored"])


@pytest.mark.parametrize("cited", ["부칙 제2조", "부칙 제3조(경과조치)", "산업안전보건기준에 관한 규칙 부칙 제2조"])
def test_supplementary_provision_is_not_cited_as_the_rule_article(cited, laws):
    raw = {"scene_state": "hazard", "hazards": [dict(ITEM_A, references=[cited])]}
    line, _ = pp.to_line(iid("buchik"), raw, {"max_refs": 0}, laws)
    assert "references" not in line["hazards"]["fall_height"], (normalise_ref(cited), line["hazards"]["fall_height"].get("references"))


@pytest.mark.parametrize("where", ["code_key", "every_key"])
def test_full_width_colon_in_the_body(where, laws):
    text = compact({"scene_state": "hazard", "hazards": [ITEM_A], "scene_note": "현장"})
    text = text.replace('"code":', '"code"：') if where == "code_key" else text.replace('":', '"：')
    line, info = pp.to_line(iid("colon"), text, None, laws)
    if where == "code_key":
        assert list(line["hazards"]) == ["fall_height"]
    else:
        assert list(line["hazards"]) == ["fall_height"] or info["fell_back"], info["parse"]
