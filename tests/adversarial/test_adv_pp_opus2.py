"""Adversarial tests, third independent verifier (2026-11-28, working tree on top of 42e9739):
kw.rt.postprocess, kw.rt.header, kw.rt.laws and kw.formatcheck.

    .venv/bin/python -m pytest tests/adversarial/test_adv_pp_opus2.py -q              # open defects show as xfailed
    .venv/bin/python -m pytest tests/adversarial/test_adv_pp_opus2.py -q --runxfail   # open defects show as failures

Part 1 holds what could not be broken, with generators and seeds of its own (not those of
test_adv_postprocess.py or test_adv_pp_opus.py): a grammar fuzzer over v1h and C6 answers (every whitespace
class of the schema pattern, lone surrogates, zero-width and bidi marks, NUL, astral characters at the clip
boundary, NFD Hangul, type confusion, numbers as strings, duplicate codes, shuffled, missing and repeated
header lines, truncation, repetition, fences), every cut of a v1h answer, a property check of clean_text
against the kit's text rule, the gate against the organiser script on reference kinds and top-level fields,
and rare-code spellings. Every submission file is judged by the organiser's script (kitcheck.run_kit_script).

Part 2 reproduces defects found here, measured on the training targets themselves (data/train_fmt).
Each test states the right behaviour. They were marked xfail(strict=True) while the defects were open;
all eight (PP-1 to PP-5, LAW-1 to LAW-3) were fixed on 2026-11-28 and the tests now run as plain
regression tests. The comment above each test keeps the issue id, the severity and what went wrong.
Further regression tests for the same issues: tests/test_postprocess_regressions2.py.
"""

import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from kw import formatcheck, kitcheck
from kw.paths import DATA as DATA_DIR, KIT_SCHEMA, LAWS_JSONL
from kw.rt import postprocess as pp
from kw.rt.codes import ALL_CODES, BASELINE_ALIASES, MAJOR_CODES, RARE_CODES
from kw.rt.header import build_header
from kw.rt.laws import LawIndex, find_refs, normalise_ref
from kw.rt.risk import build_risk_level


def iid(name):
    return hashlib.md5(("adv-opus2:" + str(name)).encode("utf-8")).hexdigest()


@pytest.fixture(scope="module")
def laws():
    if not LAWS_JSONL.is_file():
        pytest.skip("법령 파일(kwater-baseline/assets/laws.jsonl)이 없습니다")
    return LawIndex.load(LAWS_JSONL)


@pytest.fixture(scope="module")
def law_status():
    if not LAWS_JSONL.is_file():
        pytest.skip("법령 파일이 없습니다")
    return formatcheck.load_law_status(LAWS_JSONL)[0]


def targets(folder):
    path = DATA_DIR / "train_fmt" / folder / "train.jsonl"
    if not path.is_file():
        pytest.skip(f"{path} 이 없습니다 (python -m kw.convert build --format ... --prompt v1c)")
    rows = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines() if row.strip()]
    return [row for row in rows if row["codes"]]


def judged(folder, ids, lines):
    """Write the lines as the runner does and judge them with the organiser script and the gate."""
    inp, out = folder / "in", folder / "out"
    inp.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    pp.write_submission(out, lines)
    return kitcheck.run_kit_script(inp, out), formatcheck.check(inp, out, codes="major", laws_path=LAWS_JSONL)


# ============================================================================== part 1: held up

WS = ["\u0009", "\u000a", "\u000b", "\u000c", "\u000d", " ", "\u0085", " ", " ", " ", " ",
      " ", " ", " ", " ", " ", "　", "﻿"]
ODD = ["\ud800", "\udfff", "​", "‍", "‎", "‮", "⁦", "⁩", "\x00", "\x1f", "\x7f", "\x9f",
       "ㅤ", "ﾠ", "ᅟ", "⠀", "￿", "\U000e0001", "͏", "́", "\U0001f600",
       "\U0001f468‍\U0001f469", "️", "\U0001f3fb", "؜", "᠎", "⁠", "￼", "�",
       "\U0010ffff", "क़"]
KO = "작업자가 안전모를 착용하지 않고 고소 작업대 위에서 난간 없이 작업하고 있다 바닥에는 자재와 케이블이 흩어져 있다"


class Grammar:
    """Random v1h / C6 answers. Different structure and seeds from the other adversarial files."""

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def sentence(self, cap):
        rng, kind = self.rng, self.rng.random()
        if kind < 0.15:
            return unicodedata.normalize("NFD", KO) * rng.randint(1, 6)
        if kind < 0.3:
            return "".join(rng.choice([c, rng.choice(WS + ODD)]) for c in KO * rng.randint(1, 4))
        if kind < 0.4:          # an astral or composed character right at the cap
            tail = rng.choice(["\U0001f600", "\U00010348", "\U0001f468‍\U0001f469", "é", "각"])
            return "가" * (cap - 1 + rng.randint(-2, 2)) + tail + "나" * 10
        if kind < 0.45:
            return "".join(rng.choice(WS + ODD[:12]) for _ in range(rng.randint(1, 50)))
        if kind < 0.5:
            return "!" * rng.randint(cap - 5, cap * 3) + " 작업자가 위험하다."
        if kind < 0.55:
            return "́" * rng.randint(cap - 3, cap + 3) + "가나다"
        if kind < 0.6:
            return "가." * cap
        return KO

    def code(self, code):
        rng, r = self.rng, self.rng.random()
        if r < 0.55:
            return code
        if r < 0.65:
            return code.upper()
        if r < 0.7:
            return " " + code.replace("_", "-") + " "
        if r < 0.75:
            return next((k for k, v in BASELINE_ALIASES.items() if v == code), code)
        if r < 0.8:
            return code.translate({ord(c): ord(c) + 0xFEE0 for c in "abcdefghijklmnopqrstuvwxyz_"})
        if r < 0.85:
            return code[:3] + "​" + code[3:]
        if r < 0.9:
            return [code]
        return f"{code} ({rng.randint(1, 9)})"

    def item(self, code):
        rng = self.rng
        item = {"code": self.code(code), "evidence": self.sentence(240), "prevention": self.sentence(480)}
        if rng.random() < 0.8:
            item["likelihood_score"] = rng.choice([1, 3, 5, "3", "4점", "상", 9, -3, 2.5, None, "high", [4], {"score": 2}])
            item["severity_score"] = rng.choice([1, 2, 4, "2", "대", 7, 0, None, True])
        if rng.random() < 0.2:
            item["references"] = rng.choice([["OSH-43"], "제43조", [{"kind": "law", "id": "OSH-999"}], ["OSH-0"],
                                              [43, "OSH-4-2"], ["산업안전보건법 제38조"], ["OSH-208"], ["OSH-43-100"], None, 7])
        for key in list(item):
            if key != "code" and rng.random() < 0.15:
                item[key] = rng.choice([None, True, 0, 3.7, float("nan"), [], {}, [item[key]], {"text": item[key]}, str(item[key])])
        return item

    def answer(self):
        rng = self.rng
        pool = list(MAJOR_CODES) + (list(RARE_CODES) if rng.random() < 0.3 else [])
        codes = rng.sample(pool, rng.choice([0, 1, 1, 2, 2, 3, 4]))
        if codes and rng.random() < 0.1:
            codes.append(codes[0])
        state = "hazard" if codes else "no_visible_hazard"
        if rng.random() < 0.1:
            state = rng.choice(["no_visible_hazard", "HAZARD", "위험", None, 1])
        obj = {"scene_state": state, "hazards": [self.item(c) for c in codes], "scene_note": self.sentence(240)}
        if rng.random() < 0.15:
            obj = {"status": state, "hazards": {str(c): self.item(c) for c in codes}, "scene_evidence": self.sentence(240)}
        text = json.dumps(obj, ensure_ascii=rng.random() < 0.3)
        if rng.random() < 0.5:
            yes = {c for c in codes if c in MAJOR_CODES} if rng.random() < 0.8 else set(rng.sample(MAJOR_CODES, rng.randint(0, 5)))
            lines = [f"{c}: {'Y' if c in yes else 'N'}" for c in (MAJOR_CODES if rng.random() < 0.9 else ALL_CODES)]
            if rng.random() < 0.15:
                rng.shuffle(lines)
            if rng.random() < 0.1:
                lines.pop(rng.randrange(len(lines)))
            if rng.random() < 0.1:
                lines.append(f"{rng.choice(MAJOR_CODES)}: {rng.choice('YN')}")
            sep = rng.choice(["\n", "\r\n", "\n\n"])
            text = sep.join(lines) + sep + text
        r = rng.random()
        if r < 0.25:
            text = text[:rng.randint(0, len(text))]
        elif r < 0.3:
            text = "```json\n" + text + "\n```"
        elif r < 0.35:
            text = text + text[:rng.randint(0, len(text))]
        elif r < 0.4:
            pos = rng.randint(0, len(text))
            text = text[:pos] + rng.choice(ODD + WS) + text[pos:]
        elif r < 0.45:
            text = text.replace('"', "'")
        elif r < 0.5:
            text = text.replace(",", ",,")
        return text


@pytest.mark.parametrize("seed", [4242, 9001])
def test_grammar_corpus_passes_the_organiser_script(seed, laws, law_status, tmp_path):
    grammar = Grammar(seed)
    raws = [grammar.answer() for _ in range(600)]
    ids = [iid(f"g{seed}:{n}") for n in range(len(raws))]
    lines, summary = pp.finalize(ids, dict(zip(ids, raws)), None, laws)
    kit, gate = judged(tmp_path, ids, lines)
    assert kit.all_valid and (kit.valid, kit.total) == (600, 600), kit.stdout
    assert gate.ok, [str(issue) for issue in gate.extra_errors][:5]
    assert summary["n_internal_errors"] == 0 and summary["n_selfcheck_failed"] == 0
    for line in lines:
        assert not set(line["hazards"]) & set(RARE_CODES)
        for item in line["hazards"].values():
            assert all(law_status.get(ref["id"]) == "active" for ref in item.get("references", []))


def test_every_cut_of_a_v1h_answer_keeps_the_answered_codes(laws):
    codes = ["slip_trip", "fall_height", "other"]
    items = [{"code": c, "evidence": f"{c} 근거가 \"보인다\".", "prevention": f"{c} 조치를 한다.",
              "likelihood_score": 3, "severity_score": 2} for c in codes]
    head = build_header(codes)
    full = head + json.dumps({"scene_state": "hazard", "hazards": items, "scene_note": "현장이다."},
                             ensure_ascii=False, separators=(",", ":"))
    for n in range(len(full) + 1):
        text = full[:n]
        line, info = pp.to_line(iid(n), text, None, laws)
        answered = [c for c in MAJOR_CODES if re.search(r"(?m)^" + c + r": Y", text)]
        want = codes if n >= len(head) - 1 else answered
        assert set(line["hazards"]) == set(want), (n, text[-30:], info["parse"])
        assert pp.line_problem(line) == ""


def test_clean_text_satisfies_the_kit_text_rule():
    schema = json.loads(KIT_SCHEMA.read_text(encoding="utf-8"))
    rule = schema["$defs"]["text"]
    validators = {cap: Draft202012Validator({**rule, "maxLength": cap}) for cap in (240, 480)}
    pool = [chr(c) for c in [*range(0, 0x300), *range(0x1100, 0x1200), *range(0x2000, 0x2070), *range(0x3130, 0x3190),
                             *range(0xAC00, 0xAC40), *range(0xD800, 0xD810), *range(0xDC00, 0xDC08), *range(0xFE00, 0xFE10),
                             *range(0xFFF0, 0x10000), *range(0x1F300, 0x1F320), *range(0x1F3FB, 0x1F400),
                             *range(0xE0000, 0xE0080), 0x0958, 0x2ADC, 0x1D15E, 0x1D160, 0x0344, 0x0F73, 0xF900, 0xFB1D]]
    rng = random.Random("opus2-clean")
    for _ in range(3000):
        text = "".join(rng.choice(pool) for _ in range(rng.choice([1, 5, 50, 239, 240, 241, 479, 480, 481, 1000])))
        if rng.random() < 0.3:
            text = unicodedata.normalize("NFD", "가각갂" * rng.randint(50, 200)) + text
        for cap, validator in validators.items():
            out, _ = pp.clean_text(text, cap)
            if not out:
                continue
            assert not list(validator.iter_errors(out)), repr(out[:60])
            assert out == out.strip() and "  " not in out and pp.clean_text(out, cap)[0] == out
            out.encode("utf-8")


def _gate_line(image_id, **change):
    line = {"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": {"slip_trip": {
        "evidence": "바닥에 물기가 있다.", "risk_level": build_risk_level(3, 2), "prevention": "물기를 닦는다.",
        "references": [{"kind": "law", "id": "OSH-3"}]}}}
    item = line["hazards"]["slip_trip"]
    for key, value in change.items():
        if key == "refs":
            item["references"] = value
        elif key == "rename_code":
            line["hazards"] = {value: item}
        elif key == "float_score":
            item["risk_level"]["likelihood"]["score"] = 3.0
        elif key == "upper_id":
            line["image_id"] = image_id.upper()
        else:
            line[key] = value
    return line


GATE = {   # change -> (kit valid lines of 3, gate ok, gate extra error kinds)
    "none": ({}, 3, True, []),
    "case_kind_with_law_id": ({"refs": [{"kind": "case", "id": "OSH-3"}]}, 2, False, []),
    "catalog_kind_valid_id": ({"refs": [{"kind": "catalog", "id": "C0123456789abcd"}]}, 3, True, []),
    "kind_upper_case": ({"refs": [{"kind": "LAW", "id": "OSH-3"}]}, 2, False, []),
    "osh_0": ({"refs": [{"kind": "law", "id": "OSH-0"}]}, 3, False, ["unknown_law"]),
    "osh_leading_zero": ({"refs": [{"kind": "law", "id": "OSH-043"}]}, 3, False, ["unknown_law"]),
    "osh_branch_0": ({"refs": [{"kind": "law", "id": "OSH-4-0"}]}, 3, False, ["unknown_law"]),
    "osh_deleted": ({"refs": [{"kind": "law", "id": "OSH-208"}]}, 3, False, ["inactive_law"]),
    "four_refs": ({"refs": [{"kind": "law", "id": "OSH-3"}] * 4}, 2, False, []),
    "upper_case_image_id": ({"upper_id": True}, 2, False, []),
    "extra_top_level_field": ({"note": "x"}, 2, False, []),
    "schema_version_1": ({"schema_version": "1"}, 2, False, []),
    "schema_version_number": ({"schema_version": 1.0}, 2, False, []),
    "float_score": ({"float_score": True}, 3, True, []),
    "rare_code": ({"rename_code": "confined_space"}, 3, False, ["code_not_allowed"]),
}


@pytest.mark.parametrize("name", sorted(GATE))
def test_gate_follows_the_organiser_script(name, laws, tmp_path):
    change, kit_valid, gate_ok, kinds = GATE[name]
    ids = [iid(f"gate:{n}") for n in range(3)]
    lines = [_gate_line(ids[0], **change)] + [_gate_line(i) for i in ids[1:]]
    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir()
    out.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    (out / "submission.jsonl").write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in lines), encoding="utf-8")
    kit = kitcheck.run_kit_script(inp, out)
    report = formatcheck.check(inp, out, laws_path=LAWS_JSONL)
    assert (kit.valid, kit.total) == (kit_valid, 3), kit.stdout
    assert report.ok is gate_ok and report.ok == (kit.all_valid and not report.extra_errors)
    assert sorted({issue.kind for issue in report.extra_errors}) == kinds


@pytest.mark.parametrize("override", [["Confined_Space"], {"thermal_weather": True}, " thermal-weather ",
                                      {"confined_space", "fall_height"}, ["struck_crushed", "drowning_inundation"]])
def test_rare_codes_stay_out_with_the_default_config(override, laws):
    raw = build_header(["confined_space", "slip_trip"], {"include_rare_codes": True}) + json.dumps(
        {"scene_state": "hazard", "hazards": [{"code": "confined_space", "evidence": "맨홀 안이다.", "prevention": "환기한다."}]},
        ensure_ascii=False)
    for cfg in (None, {"include_rare_codes": "false"}, {"include_rare_codes": [1]}, {"include_rare_codes": "0"}):
        for codes in (None, override):
            line, info = pp.to_line(iid("rare"), raw, cfg, laws, codes)
            assert not set(line["hazards"]) & set(RARE_CODES) and not info["override_ignored"]


# ============================================================================== part 2: defects found here (fixed)

def _drop_state_quote(target):
    return target.replace('"scene_state":"hazard",', '"scene_state":"hazard,', 1)


def _stray_brace_after_first_item(target):
    return re.sub(r"(\})(,\{\"code\")", r"\1}\2", target, count=1)


# PP-1 (high, fixed): one missing closing quote on the scene_state value ('"scene_state":"hazard,"hazards":[...]')
# lost every hazard of a body-only (C6, v0) answer: the string swallowed the hazards key, the list landed under
# the key 'None' (an empty bare key read as null), the signal was lost with it, and pattern salvage was not tried
# because an object was read and the signal was not 'hazard'. 729 of 729 hazard targets (c6_v1c) were zeroed.
def test_missing_quote_after_the_scene_state_keeps_the_hazards(laws):
    rows = targets("c6_v1c")
    lost = [row["sample_id"] for row in rows
            if list(pp.to_line(iid(row["sample_id"]), _drop_state_quote(row["target"]), None, laws)[0]["hazards"]) != row["codes"]]
    assert not lost, f"{len(lost)} of {len(rows)} photos lose their codes"


# PP-2 (medium, fixed): a photo that lost every hazard item to the scene_state slip was not counted in
# n_fell_back_to_no_visible (C7); signalled_hazard stayed False, so the summary showed 0 while every hazard photo
# was zeroed. Since the fix nothing is zeroed here; tests/test_postprocess_regressions2.py checks the counter on
# answers whose items really cannot be saved.
def test_photos_that_lose_all_items_are_counted_as_fallen_back(laws):
    rows = targets("c6_v1c")[:200]
    ids = [iid(row["sample_id"]) for row in rows]
    lines, summary = pp.finalize(ids, {i: _drop_state_quote(row["target"]) for i, row in zip(ids, rows)}, None, laws)
    zeroed = sum(1 for line in lines if not line["hazards"])
    assert summary["n_fell_back_to_no_visible"] == zeroed


# PP-3 (medium, fixed): with a complete Y/N header (v1h) the same slip kept the codes but replaced every model
# sentence by the generic one: 939 of 939 items of the v1h_v1c hazard targets got GENERIC_EVIDENCE.
def test_missing_quote_after_the_scene_state_keeps_the_model_sentences_under_v1h(laws):
    rows = targets("v1h_v1c")[:200]
    generic = 0
    for row in rows:
        line, _ = pp.to_line(iid(row["sample_id"]), _drop_state_quote(row["target"]), None, laws)
        assert set(line["hazards"]) == set(row["codes"])
        generic +=sum(item["evidence"] == pp.GENERIC_EVIDENCE[code] for code, item in line["hazards"].items())
    assert generic == 0


# PP-4 (medium, fixed): a stray '}' (or ']') after the first hazard item closed the whole answer; the later complete
# items were read as separate bare items and lost to the 'whole answer' rank in _parse_text: 184 of 184 multi-item
# c6_v1c targets lost their 2nd/3rd code, and under v1h 210 of 394 items got generic text.
@pytest.mark.parametrize("closer", ["}", "]"])
def test_stray_closer_after_the_first_item_keeps_the_later_items(closer, laws):
    rows = [row for row in targets("c6_v1c") if len(row["codes"]) > 1]
    lost = []
    for row in rows:
        damaged = re.sub(r"(\})(,\{\"code\")", lambda m: m.group(1) + closer + m.group(2), row["target"], count=1)
        line, _ = pp.to_line(iid(row["sample_id"]), damaged, None, laws)
        if list(line["hazards"]) != row["codes"]:
            lost.append(row["sample_id"])
    assert not lost, f"{len(lost)} of {len(rows)} photos lose a code"


# PP-5 (low, fixed): an item whose code stood under 'hazard', 'name' or 'id' (official code, clean JSON) was dropped
# as missing_code and the photo became no_visible_hazard; CODE_KEYS has none of the three.
@pytest.mark.parametrize("key", ["hazard", "name", "id"])
def test_code_under_a_common_key_name_is_kept(key, laws):
    raw = json.dumps({"scene_state": "hazard", "hazards": [{key: "slip_trip", "evidence": "물기가 있다.", "prevention": "닦는다."}]},
                     ensure_ascii=False)
    line, info = pp.to_line(iid(key), raw, None, laws)
    assert list(line["hazards"]) == ["slip_trip"], info["dropped"]


# LAW-1 (low, fixed): the article form had no digit look-behind, so '제10043조' and '제100043조' were read as OSH-43
# (an article in force) and cited instead of the code's default.
@pytest.mark.parametrize("cited", ["제10043조", "제100043조", "산업안전보건기준에 관한 규칙 제20043조", "제 10043 조"])
def test_long_article_number_is_not_cut_to_an_existing_article(cited, laws):
    assert normalise_ref(cited) in (None, "OSH-" + re.sub(r"\D", "", cited))
    raw = json.dumps({"scene_state": "hazard", "hazards": [{"code": "slip_trip", "evidence": "물기가 있다.", "prevention": "닦는다.",
                                                             "references": [cited]}]}, ensure_ascii=False)
    line, _ = pp.to_line(iid(cited), raw, None, laws)
    assert line["hazards"]["slip_trip"]["references"] == [{"kind": "law", "id": laws.default_refs("slip_trip", 1)[0]}]


# LAW-2 (low, fixed): '2인 1조' was excluded only with exactly one space and the word 인: '2인  1조', '2 인 1조' and
# '3명 1조' (a two- or three-person team) were read as OSH-1.
@pytest.mark.parametrize("text", ["2인  1조로 작업한다", "2 인 1조로 작업한다", "3명 1조로 작업한다"])
def test_team_phrases_are_not_articles(text):
    assert find_refs(text) == []


# LAW-3 (low, fixed): _OTHER_STATUTE treated every Hangul word ending in 법 as a statute name, so '작업 방법 제38조',
# '공법에 따른 제43조' or '착용법 제32조' lost a citation of the rule.
@pytest.mark.parametrize("text,want", [("작업 방법 제38조", "OSH-38"), ("공법에 따른 제43조", "OSH-43"), ("보호구 착용법 제32조", "OSH-32")])
def test_ordinary_words_ending_in_beop_are_not_statute_names(text, want):
    assert find_refs(text) == [want]
