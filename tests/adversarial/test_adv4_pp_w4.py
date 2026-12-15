"""Adversarial tests, fourth independent verifier (2026-11-28, working tree on top of 42e9739):
kw.rt.postprocess, kw.rt.header, kw.rt.laws and kw.formatcheck.

    .venv/bin/python -m pytest tests/adversarial/test_adv4_pp_w4.py -q              # open defects show as xfailed
    .venv/bin/python -m pytest tests/adversarial/test_adv4_pp_w4.py -q --runxfail   # open defects show as failures

Part 1 holds what could not be broken, with generators and seeds of its own (not those of the other
adversarial files): generation-like damage applied to the real training targets (cuts, repetition loops,
dropped and raw quotes, full-width colons, missing commas, special tokens, fences, single quotes, newlines),
a per-character Unicode corpus placed at the start, the middle and the clip boundary of every text field
(lone surrogates, zero-width and bidi marks, NUL, every blank of the schema pattern, noncharacters, astral
characters, compositions that NFC lengthens), structural confusion (deep nesting, duplicate keys, numbers as
strings, huge strings, already-parsed objects of odd types), partial, contradictory and header-only C9 answers,
a byte-level differential of kw.kitcheck against the organiser script, rare-code spellings against every
override shape, citations of deleted, moved and absent articles, and the gate on hand-made lines. Every
submission file is judged by the organiser's own check_output.py (kw.kitcheck.run_kit_script).

Part 2 reproduces defects found here. Each test states the right behaviour and is marked xfail(strict=True):
green while the defect is open, XPASS (red) once it is fixed, which is the signal to drop the marker.
"""

import hashlib
import json
import os
import random
import re
import unicodedata
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from kw import formatcheck, kitcheck
from kw.paths import BASELINE_DIR, DATA as DATA_DIR, KIT_SCHEMA, LAWS_JSONL
from kw.rt import header as hdr
from kw.rt import postprocess as pp
from kw.rt.codes import ALL_CODES, BASELINE_ALIASES, MAJOR_CODES, RARE_CODES
from kw.rt.laws import LawIndex
from kw.rt.risk import build_risk_level


def defect(severity, text):
    return pytest.mark.xfail(strict=True, reason=f"{severity}: {text}")


def iid(name):
    return hashlib.md5(("adv4-w4:" + str(name)).encode("utf-8")).hexdigest()


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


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
        pytest.skip(f"{path} 이 없습니다 (python -m kw.convert build --format ... --prompt ...)")
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines() if row.strip()]


def judge(folder, ids, lines, codes="major"):
    """Write the lines as the runner does; return (organiser script run, gate report)."""
    inp, out = folder / "in", folder / "out"
    inp.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    pp.write_submission(out, lines)
    return kitcheck.run_kit_script(inp, out), formatcheck.check(inp, out, codes=codes, laws_path=LAWS_JSONL)


def assert_all_valid(kit, gate, n):
    assert kit.all_valid and (kit.valid, kit.total) == (n, n), kit.stdout[-600:]
    assert gate.ok, [str(issue) for issue in gate.extra_errors][:5]


def assert_runtime_invariants(lines, summary, law_status, rare_allowed=False):
    assert summary["n_internal_errors"] == 0 and summary["n_selfcheck_failed"] == 0, summary
    for line in lines:
        if not rare_allowed:
            assert not set(line["hazards"]) & set(RARE_CODES), line["hazards"].keys()
        for item in line["hazards"].values():
            for ref in item.get("references", []):
                assert law_status.get(ref["id"]) == "active", ref


# ============================================================================== part 1: held up

# --- 1a. generation-like damage on the real training targets ---------------------------------------------

_POOL = ["\u0000", "\u001f", "\u007f", "\u0085", "\u009f", " ", " ", " ", " ", " ", " ",
         "　", "﻿", "​", "‍", "‎", "‮", "⁦", "؜", "᠎", "\ud800", "\udfff",
         "�", "￾", "\U0001f600", "\U0010ffff", "\U000e0041", "ㅤ", "ᅟ", "⠀", "́",
         "क़", "שּׁ", "\U0001d160", "\t", "\n", "\r", "\x0b", "\\", '"', "'", "“", "”", "{", "}", "[", "]",
         ":", "：", ",", "<|im_end|>", "<|endoftext|>", "</s>", "```", "\\n", "\\u", "\\ud83d", "\\x00"]


class Damage:
    """Generation-like damage at or after a position: the operators a decoding loop actually produces."""

    def __init__(self, seed):
        self.rng = random.Random("adv4-w4-damage:" + seed)

    def apply(self, text, lo):
        rng = self.rng
        k, pos = rng.randrange(12), rng.randint(lo, len(text))
        if k == 0:
            return text[:pos], "cut"
        if k == 1:
            a = rng.randint(lo, len(text))
            b = min(len(text), a + rng.randint(1, 60))
            return text[:b] + text[a:b] * rng.randint(2, 30), "repeat"
        if k == 2 and pos < len(text):
            return text[:pos] + text[pos + 1:], "delete"
        if k == 3:
            return text[:pos] + rng.choice(_POOL) + text[pos:], "insert"
        if k == 4:
            quotes = [m.start() for m in re.finditer(r'(?<!\\)"', text) if m.start() >= lo]
            if quotes:
                q = rng.choice(quotes)
                return text[:q] + text[q + 1:], "drop_quote"
        if k == 5:
            spots = [m.start() for m in re.finditer(r"(?<=[가-힣 ])", text) if m.start() >= lo]
            if spots:
                q = rng.choice(spots)
                return text[:q] + '"' + text[q:], "raw_quote"
        if k == 6:
            return text[:lo] + text[lo:].replace(":", "：", rng.randint(1, 3)), "fullwidth_colon"
        if k == 7:
            return text[:lo] + text[lo:].replace('","', '" "', 1), "missing_comma"
        if k == 8:
            return text + rng.choice(["<|im_end|>", "\n```", " 이상입니다.", "}", "]}", "\u0000"]), "tail"
        if k == 9:
            return text[:lo] + "```json\n" + text[lo:] + "\n```", "fence"
        if k == 10:
            return text[:lo] + text[lo:].replace('"', "'"), "single_quotes"
        return text[:pos] + "\n" + text[pos:], "newline"


def _last_code_end(target):
    found = list(re.finditer(r'"code":"[a-z_]+"', target))
    return found[-1].end() if found else target.find("{")


@pytest.mark.parametrize("seed", ["w4-alpha", "w4-beta"])
def test_damaged_training_targets_pass_the_organiser_script_and_keep_their_codes(seed, laws, law_status, tmp_path):
    rows = {folder: targets(folder) for folder in ("v1h_v1c", "c6_v1c", "c6_v1")}
    damage, rng = Damage(seed), random.Random("adv4-w4-pick:" + seed)
    cases = []
    for _ in range(800):
        folder = rng.choice(sorted(rows))
        row = rng.choice(rows[folder])
        zone = rng.choice(["after_codes", "body", "anywhere"])
        lo = {"after_codes": _last_code_end(row["target"]), "body": row["target"].find("{"), "anywhere": 0}[zone]
        text, ops = row["target"], []
        for _ in range(rng.choice([1, 1, 2, 3])):
            text, op = damage.apply(text, lo)
            ops.append(op)
        cases.append((row, zone, ops, text))
    ids = [iid(f"{seed}:{n}") for n in range(len(cases))]
    lines, summary = pp.finalize(ids, {i: case[3] for i, case in zip(ids, cases)}, None, laws)
    kit, gate = judge(tmp_path, ids, lines)
    assert_all_valid(kit, gate, len(ids))
    assert_runtime_invariants(lines, summary, law_status)
    # Damage that starts after the last code value of the answer never costs a code (cuts excepted).
    lost = [(row["sample_id"], ops) for (row, zone, ops, _), line in zip(cases, lines)
            if zone == "after_codes" and "cut" not in ops and set(line["hazards"]) != set(row["codes"][:3])]
    assert not lost, lost[:5]


# --- 1b. one hostile character at the start, the middle and the clip boundary of every text field ------------

_TEXT_RULE = json.loads(KIT_SCHEMA.read_text(encoding="utf-8"))["$defs"]["text"] if KIT_SCHEMA.is_file() else None
_BLANKS = [chr(c) for c in (*range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029,
                            0x202F, 0x205F, 0x3000, 0xFEFF)]
_HOSTILE = _BLANKS + ["\x00", "\x01", "\x1b", "\x7f", "\x80", "\x9f", "­", "͏", "؜", "ᅟ", "ᅠ",
                      "឴", "᠎", "​", "‌", "‍", "‎", "‏", "‪", "‮", "⁠",
                      "⁦", "⁩", "ㅤ", "﷐", "️", "﻿", "ﾠ", "￹", "￼", "�",
                      "￾", "￿", "\ud800", "\udbff", "\udc00", "\udfff", "\U0001f600", "\U0001f3fb",
                      "\U0001f468‍\U0001f469", "\U000e0001", "\U000e007f", "\U0010fffd", "\U0001fffe",
                      "́", "क़", "̈́", "שּׁ", "\U0001d160", "⠀", "각",
                      "\\", '"', "\\u0000", "\\ud800"]
_SENTENCE = "작업자가 안전난간이 없는 개구부 가장자리에서 자재를 옮기고 있어 추락할 수 있다."


def _texts(ch, cap):
    base = (_SENTENCE * 20)[:cap]
    return [ch, ch * 300, ch + base, base[:cap // 2] + ch + base[cap // 2:], base[:cap - 1] + ch + base,
            base[:cap - 1] + ch, base[:cap] + ch, ch * (cap - 1) + "가", unicodedata.normalize("NFD", base) + ch]


def test_hostile_characters_in_every_text_field_pass_the_organiser_script(laws, law_status, tmp_path):
    raws = []
    for ch in _HOSTILE:
        for ev, pv, scene in zip(_texts(ch, 240), _texts(ch, 480), _texts(ch, 240)):
            item = {"code": "slip_trip", "evidence": ev, "prevention": pv, "likelihood_score": 3, "severity_score": 2}
            raws.append(json.dumps({"scene_state": "hazard", "hazards": [item], "scene_note": scene}, ensure_ascii=False))
            raws.append(json.dumps({"scene_state": "no_visible_hazard", "hazards": [], "scene_note": scene}))
            raws.append(hdr.build_header(["fall_height"]) + json.dumps({"scene_state": "hazard", "hazards": [
                dict(item, code="fall_height")], "scene_note": scene}, ensure_ascii=False))
    ids = [iid(f"uni:{n}") for n in range(len(raws))]
    lines, summary = pp.finalize(ids, dict(zip(ids, raws)), None, laws)
    kit, gate = judge(tmp_path, ids, lines)
    assert_all_valid(kit, gate, len(ids))
    assert_runtime_invariants(lines, summary, law_status)
    for raw, line in zip(raws, lines):     # a hazard answer always keeps its code, whatever its text holds
        if '"hazard"' in raw:
            assert line["status"] == "hazard", raw[:80]
    rule = {cap: Draft202012Validator({**_TEXT_RULE, "maxLength": cap}) for cap in (240, 480)}
    for line in lines:
        texts = [(line.get("scene_evidence"), 240)] if "scene_evidence" in line else []
        for item in line["hazards"].values():
            texts += [(item["evidence"], 240), (item["prevention"], 480)]
        for text, cap in texts:
            assert not list(rule[cap].iter_errors(text)) and text == text.strip(), repr(text[:40])


# --- 1c. structure: type confusion, nesting, duplicate keys, numbers as strings, huge strings, C9 shapes ------

def _structure_corpus():
    item = {"code": "slip_trip", "evidence": "바닥에 물기가 있다.", "prevention": "물기를 닦는다.", "likelihood_score": 3, "severity_score": 2}
    text_item = compact(item)
    head = hdr.build_header(["slip_trip"])
    eleven = hdr.build_header(["slip_trip", "confined_space"], {"include_rare_codes": True})
    corpus = {
        # (raw, codes that must come out, or None when only validity is asserted)
        "deep_list_text": ("[" * 5000 + text_item + "]" * 5000, None),
        "deep_object_text": ('{"a":' * 3000 + text_item + "}" * 3000, None),
        "deep_python_list": (json.loads("[" * 900 + "1" + "]" * 900), None),
        "dup_keys_hazards": ('{"scene_state":"hazard","hazards":[],"hazards":[' + text_item + "]}", ["slip_trip"]),
        "dup_keys_code": ('{"scene_state":"hazard","hazards":[{"code":"slip_trip","code":"fall_height","evidence":"가."}]}', ["slip_trip"]),
        "dup_keys_state": ('{"scene_state":"no_visible_hazard","scene_state":"hazard","hazards":[' + text_item + "]}", ["slip_trip"]),
        "scores_as_strings": (compact(dict(item, likelihood_score="5", severity_score="4")), ["slip_trip"]),
        "scores_odd": (compact(dict(item, likelihood_score="1e400", severity_score="-0")), ["slip_trip"]),
        "score_bigint_text": (text_item.replace('"likelihood_score":3', '"likelihood_score":' + "9" * 5000), ["slip_trip"]),
        "nan_inf": (text_item.replace("3", "NaN").replace("2,", "Infinity,"), ["slip_trip"]),
        "huge_evidence": (compact(dict(item, evidence="가" * 300_000)), ["slip_trip"]),
        "huge_text_after": (compact({"scene_state": "hazard", "hazards": [item]}) + "x" * 400_000, ["slip_trip"]),
        "huge_text_before": ("x" * 300_000 + compact({"scene_state": "hazard", "hazards": [item]}), None),
        "bytes_raw": (compact({"scene_state": "hazard", "hazards": [item]}).encode("utf-8") + b"\xff\xfe", ["slip_trip"]),
        "python_odd_types": ({"scene_state": "hazard", "hazards": [{"code": ("slip_trip",), "evidence": b"\xff",
                              "prevention": bytearray(b"x"), "likelihood_score": complex(1, 2), "severity_score": 10 ** 400}]}, None),
        "python_tuple_keys": ({("a",): 1, 1: {"code": "slip_trip"}, "hazards": ({"code": "slip_trip"},)}, None),
        "header_only_y": (head, ["slip_trip"]),
        "header_only_all_n": (hdr.build_header([]), []),
        "header_all_n_body_items": (hdr.build_header([]) + compact({"scene_state": "hazard", "hazards": [item]}), []),
        "header_contradictory_first_wins": (head + "slip_trip: N\n" + compact({"scene_state": "hazard", "hazards": [item]}), ["slip_trip"]),
        "header_contradictory_n_first": ("slip_trip: N\n" + head + compact({"scene_state": "hazard", "hazards": [item]}), []),
        "header_shuffled_lower_yes_no": ("\n".join(sorted(line.lower().replace(": y", ": yes").replace(": n", ": no")
                                                         for line in head.splitlines())) + "\n" + text_item, ["slip_trip"]),
        "header_eleven_lines_default_cfg": (eleven + compact({"scene_state": "hazard", "hazards": [item, dict(item, code="confined_space")]}), ["slip_trip"]),
        "header_cut_after_y": (head[:head.index("slip_trip: Y") + len("slip_trip: Y")], ["slip_trip"]),
        "header_cut_before_y": (head[:head.index("slip_trip: Y") + len("slip_trip:")], None),
        "header_four_y": (hdr.build_header(["fall_height", "slip_trip", "other", "electrical_energy"])
                          + compact({"scene_state": "hazard", "hazards": [dict(item, code="other")]}), ["other", "fall_height", "slip_trip"]),
        "header_then_garbage": (head + "\u0000" * 50 + "{{{{[[[", ["slip_trip"]),
        "header_crlf_bom": ("﻿" + head.replace("\n", "\r\n") + text_item, ["slip_trip"]),
        "numbers_as_strings_everywhere": ('{"scene_state":"hazard","hazards":[{"code":"slip_trip","evidence":"3","prevention":"4","likelihood_score":"3","severity_score":"2"}]}', ["slip_trip"]),
        "code_as_number": ('{"scene_state":"hazard","hazards":[{"code":7,"evidence":"가."}]}', []),
        "hazards_null": ('{"scene_state":"hazard","hazards":null}', []),
        "hazards_number": ('{"scene_state":"hazard","hazards":3}', []),
    }
    return corpus


def test_structural_corpus_passes_the_organiser_script(laws, law_status, tmp_path):
    corpus = _structure_corpus()
    names = sorted(corpus)
    ids = [iid(f"struct:{name}") for name in names]
    lines, summary = pp.finalize(ids, {i: corpus[name][0] for i, name in zip(ids, names)}, None, laws)
    kit, gate = judge(tmp_path, ids, lines)
    assert_all_valid(kit, gate, len(ids))
    assert_runtime_invariants(lines, summary, law_status)
    for name, line in zip(names, lines):
        want = corpus[name][1]
        if want is not None:
            assert list(line["hazards"]) == want, (name, list(line["hazards"]))


def test_rare_codes_are_never_written_with_the_default_config(laws):
    spellings = []
    for code in RARE_CODES:
        spellings += [code, code.upper(), f" {code} ", code.replace("_", "-"), code.replace("_", " "), f"`{code}`",
                      code.translate({ord(c): ord(c) + 0xFEE0 for c in "abcdefghijklmnopqrstuvwxyz_"}),
                      code[:4] + "​" + code[4:], f"{code} (희귀)", f"1. {code}", "﻿" + code]
    item = {"evidence": "맨홀 안에 작업자가 있다.", "prevention": "환기하고 감시인을 둔다."}
    shapes = []
    for name in spellings:
        shapes += [compact({"scene_state": "hazard", "hazards": [dict(item, code=name)]}),
                   compact({"scene_state": "hazard", "hazards": {name: item}}),
                   compact({"scene_state": "hazard", "hazards": [name]}),
                   compact({"scene_state": "hazard", name: item}),
                   f"{name}: Y\n" + compact({"scene_state": "hazard", "hazards": [dict(item, code=name)]})]
    overrides = [None] + [[name] for name in spellings] + [{name: True} for name in spellings] + [set(spellings[:3]), spellings[0]]
    configs = [None, {}, {"include_rare_codes": "false"}, {"include_rare_codes": "no"}, {"include_rare_codes": 0},
               {"include_rare_codes": "0"}, {"include_rare_codes": None}, {"include_rare_codes": float("nan")}]
    rng = random.Random("adv4-w4-rare")
    for raw in shapes:
        for codes in rng.sample(overrides, 6) + [None]:
            for cfg in configs:
                line, info = pp.to_line(iid("rare"), raw, cfg, laws, codes)
                assert not set(line["hazards"]) & set(RARE_CODES), (raw[:60], codes, cfg)
                assert not info["internal_error"] and not info["selfcheck"]


@pytest.mark.parametrize("cited", ["제71조", "OSH-71", "OSH-336", "제336조", "OSH-610", "OSH-9999", "OSH-0", "제0조",
                                   "OSH-43-0", "제43조의0", "OSH-043-1", "OSH-670", "제10043조", "OSH-4.2", 71, 336, 0,
                                   {"kind": "law", "id": "OSH-208"}, {"kind": "case", "id": "OSH-43"}, "산업안전보건법 제43조",
                                   "시행령 제43조", "부칙 제2조"])
def test_absent_deleted_and_foreign_articles_are_never_cited(cited, laws, law_status):
    raw = compact({"scene_state": "hazard", "hazards": [{"code": "fall_height", "evidence": "단부다.", "prevention": "난간을 둔다.",
                                                       "references": [cited]}]})
    for index in (laws, None):
        line, _ = pp.to_line(iid("refs"), raw, {"max_refs": 3}, index)
        for ref in line["hazards"]["fall_height"].get("references", []):
            assert law_status.get(ref["id"]) == "active", (cited, ref)
            assert ref["id"] not in ("OSH-71", "OSH-336", "OSH-610", "OSH-208")


# --- 1d. kw.kitcheck against the organiser script, byte by byte ----------------------------------------------

def _good_line(image_id):
    return {"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": {"slip_trip": {
        "evidence": "바닥에 물기가 있다.", "risk_level": build_risk_level(3, 2), "prevention": "물기를 닦는다.",
        "references": [{"kind": "law", "id": "OSH-3"}]}}}


_VALUES = ["NaN", "Infinity", "-0", "1e999", "2.0", "6.0", "true", "null", "[]", "{}", '""', '"\\ud800"', '"\\udc80"',
           '"\\u0000"', '"\\u2028"', '"\\ud83d\\ude00"', "1" * 5000, "21", "2E0", '"6"', "[[[[1]]]]", "1.0"]
_BYTES = [b"\x00", b"\xff", b"\xc3", b"\xed\xa0\x80", b"\xef\xbb\xbf", b"\r", b"\x0b", b"\x0c", b"\x1c", b"\x85",
          b"\xc2\x85", b"\xe2\x80\xa8", b"\xc2\xa0", b"\t", b"\n", b"\\", b'"', b",", b"}", b"{"]


def _byte_mutation(rng, ids):
    lines = [compact(_good_line(i)).encode("utf-8") for i in ids]
    n = rng.randrange(len(lines))
    text = lines[n].decode("utf-8")
    sep, k = b"\n", rng.randrange(8)
    if k == 0:
        p = rng.randint(0, len(lines[n]))
        lines[n] = lines[n][:p] + rng.choice(_BYTES) + lines[n][p:]
    elif k == 1:
        spot = rng.choice(["3", "2", "6", '"hazard"', '"1.0"', '"law"', '"OSH-3"', '"보통"', '"중"'])
        lines[n] = text.replace(spot, rng.choice(_VALUES), 1).encode("utf-8")
    elif k == 2:
        lines.insert(n, lines[n])
    elif k == 3:
        key = rng.choice(['"status":"hazard"', '"kind":"law"', '"score":3'])
        lines[n] = text.replace(key, key + "," + key, 1).encode("utf-8")
    elif k == 4:
        lines.insert(n, rng.choice([b"", b"\x0b", b"\x1c", b"\xc2\xa0", b"\r", b"null", b"[]", b'"x"', b"{}",
                                    b'{"image_id":null}', b'{"image_id":1.5}', b'{"image_id":["a"]}']))
    elif k == 5:
        sep = rng.choice([b"\r\n", b"\r", b"\x85", b"\xe2\x80\xa8"])
    elif k == 6:
        pad = 1024 ** 2 - len(lines[n]) + rng.choice([-1, 0, 1])
        lines[n] = lines[n][:-1] + b" " * pad + b"}" + rng.choice([b"", b"\r"])
    else:
        i = ids[n]
        lines[n] = text.replace(i, rng.choice([i.upper(), " " + i, i[:-1]]), 1).encode("utf-8")
    return sep.join(lines) + sep


def test_port_counts_like_the_organiser_script_on_byte_mutations(tmp_path):
    ids = [iid(f"port:{n}") for n in range(4)]
    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir()
    out.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    rng = random.Random("adv4-w4-port")
    for _ in range(120):
        raw = _byte_mutation(rng, ids)
        (out / "submission.jsonl").write_bytes(raw)
        kit = kitcheck.run_kit_script(inp, out)
        port = kitcheck.validate_output_dir(inp, out)
        before_count = port.file_error and port.file_error != "유효한 결과가 없습니다"
        assert kit.valid == (-1 if before_count else port.n_valid), (raw[:200], kit.stdout)


# --- 1e. the gate on hand-made lines ------------------------------------------------------------------------

def _changed(image_id, change):
    line = _good_line(image_id)
    item = line["hazards"]["slip_trip"]
    kind, value = change
    if kind == "ref":
        item["references"] = [value]
    elif kind == "top":
        line.update(value)
    elif kind == "id":
        line["image_id"] = value(image_id)
    elif kind == "code":
        line["hazards"] = {value: item}
    return line


GATE = {   # change -> (organiser valid of 3, extra error kinds of the gate)
    "osh_0": (("ref", {"kind": "law", "id": "OSH-0"}), 3, ["unknown_law"]),
    "osh_moved": (("ref", {"kind": "law", "id": "OSH-336"}), 3, ["inactive_law"]),
    "osh_branch": (("ref", {"kind": "law", "id": "OSH-4-2"}), 3, []),
    "osh_huge": (("ref", {"kind": "law", "id": "OSH-" + "9" * 40}), 3, ["unknown_law"]),
    "catalog_kind_law_id": (("ref", {"kind": "catalog", "id": "OSH-3"}), 2, []),
    "law_kind_case_id": (("ref", {"kind": "law", "id": "B0000000000000/AAAAAAAAAAAAAAAAAAAA"}), 2, []),
    "case_kind_valid": (("ref", {"kind": "case", "id": "B0000000000000/AAAAAAAAAAAAAAAAAAAA"}), 3, []),
    "ref_extra_field": (("ref", {"kind": "law", "id": "OSH-3", "title": "x"}), 2, []),
    "upper_case_id": (("id", str.upper), 2, []),
    "id_with_space": (("id", lambda i: i + " "), 2, []),
    "extra_top_field": (("top", {"scene_evidence": "x"}), 2, []),
    "schema_version_1": (("top", {"schema_version": "1"}), 2, []),
    "schema_version_spaced": (("top", {"schema_version": " 1.0"}), 2, []),
    "status_upper": (("top", {"status": "HAZARD"}), 2, []),
    "rare_code": (("code", "thermal_weather"), 3, ["code_not_allowed"]),
    "alias_code": (("code", "struck_crushed"), 2, []),
}


@pytest.mark.parametrize("name", sorted(GATE))
def test_gate_verdict_follows_the_organiser_script(name, tmp_path):
    change, kit_valid, kinds = GATE[name]
    ids = [iid(f"gate4:{n}") for n in range(3)]
    lines = [_changed(ids[0], change)] + [_good_line(i) for i in ids[1:]]
    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir()
    out.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    (out / "submission.jsonl").write_text("".join(compact(line) + "\n" for line in lines), encoding="utf-8")
    kit = kitcheck.run_kit_script(inp, out)
    report = formatcheck.check(inp, out, laws_path=LAWS_JSONL)
    assert (kit.valid, kit.total) == (kit_valid, 3), kit.stdout
    assert report.ok == (kit.all_valid and not kinds)
    assert sorted({issue.kind for issue in report.extra_errors}) == kinds


# --- 1f. C9 token layout inside the chat template, and write_submission -------------------------------------

def test_decision_steps_hold_inside_the_chat_template_for_every_header():
    path = BASELINE_DIR / "base_model" / "tokenizer.json"
    if not path.is_file():
        pytest.skip("베이스라인 토크나이저 파일이 없습니다")
    from tokenizers import Tokenizer        # tokenizer file only; no model weights are read
    tok = Tokenizer.from_file(str(path))
    y_id, n_id = hdr.yn_token_ids(tok)
    steps = hdr.decision_steps(tok)
    prefix = "<|im_start|>assistant\n"
    skip = len(tok.encode(prefix, add_special_tokens=False).ids)
    rng = random.Random("adv4-w4-tok")
    for mask in range(256):
        yes = [code for n, code in enumerate(MAJOR_CODES) if mask >> n & 1]
        body = rng.choice(['{"scene_state":"hazard"', "{", "```json\n{", '[{"code":"other"}]'])
        ids = tok.encode(prefix + hdr.build_header(yes) + body, add_special_tokens=False).ids[skip:]
        assert [ids[step] for step in steps] == [y_id if code in yes else n_id for code in MAJOR_CODES], mask


@pytest.mark.parametrize("state", ["empty", "file", "readonly", "hardlink", "symlink_file", "symlink_dir", "fifo", "dir_tree"])
def test_write_submission_leaves_exactly_one_regular_file(state, laws, tmp_path):
    out, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    out.mkdir()
    elsewhere.mkdir()
    target = out / "submission.jsonl"
    if state == "file":
        target.write_text("old\n" * 1000)
    elif state == "readonly":
        target.write_text("old\n")
        target.chmod(0o444)
    elif state == "hardlink":
        (elsewhere / "keep.txt").write_text("keep")
        os.link(elsewhere / "keep.txt", target)
    elif state == "symlink_file":
        (elsewhere / "keep.txt").write_text("keep")
        target.symlink_to(elsewhere / "keep.txt")
    elif state == "symlink_dir":
        target.symlink_to(elsewhere, target_is_directory=True)
    elif state == "fifo":
        os.mkfifo(target)
    elif state == "dir_tree":
        (target / "a" / "b").mkdir(parents=True)
        (target / "a" / "b" / "c.txt").write_text("x")
    ids = [iid(f"write:{n}") for n in range(3)]
    lines, _ = pp.finalize(ids, {}, None, laws)
    pp.write_submission(out, lines)
    assert sorted(os.listdir(out)) == ["submission.jsonl"]
    st = os.lstat(target)
    assert st.st_nlink == 1 and (st.st_mode & 0o170000) == 0o100000
    assert target.read_bytes() == b"".join(compact(line).encode("utf-8") + b"\n" for line in lines)
    if state in ("hardlink", "symlink_file"):
        assert (elsewhere / "keep.txt").read_text() == "keep"
    inp = tmp_path / "in"
    inp.mkdir()
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    assert kitcheck.run_kit_script(inp, out).all_valid


# ============================================================================== part 2: defects found here

# W4-1 (low): an answer that says "no" for a code in a shape other than the exact words of _keyed_fields is written as
# a hazard of that code. In a hazards LIST of Y/N strings (the C9 header lines written into the JSON) every code is
# taken, the first three in list order, whatever its Y/N: '{"scene_state":"no_visible_hazard","hazards":["fall_height:
# N", ..., "other: N"]}' (every answer N) becomes fall_height + slip_trip + caught_in_machine, three false positives.
# Under a code key, "No.", "N.", "없음.", "아니오.", "X" (the Korean O/X convention), "N/A", "해당 없음", "", "-", "0.0" are
# written as hazards too, with the negative word itself as the evidence ("No.", "X", "0.0"). The same answers given as
# exactly "N", "no", "없음", "0" or false are read as "no" (CONTRACTS C6 accepts "hazards given as an object keyed by
# code"). Seen only on hand-made answers: a trained model writes these shapes rarely, but each one costs up to three
# false positives on that photo.
@defect("low", "explicit negatives other than the exact _NO_WORDS are written as hazards (Y/N strings in a hazards list; 'No.', 'X', 'N/A', '' under a code key)")
@pytest.mark.parametrize("raw", [
    compact({"scene_state": "no_visible_hazard", "hazards": [f"{c}: N" for c in MAJOR_CODES]}),
    compact({"scene_state": "no_visible_hazard", "hazards": "\n".join(f"{c}: N" for c in MAJOR_CODES)}),
    compact({"scene_state": "no_visible_hazard", "hazards": {"fall_height": "No.", "slip_trip": "X", "other": "N/A"}}),
    compact({"scene_state": "no_visible_hazard", "hazards": {"fall_height": "", "slip_trip": "해당 없음", "other": "없음."}}),
], ids=["yn_list", "yn_string", "no_x_na", "empty_none_words"])
def test_explicit_negatives_are_not_written_as_hazards(raw, laws):
    line, _ = pp.to_line(iid("neg"), raw, None, laws)
    assert line["status"] == "no_visible_hazard", list(line["hazards"])


# W4-2 (low): the Y answers of an incomplete header decide the code set only when the text holds no "{" at all. One
# malformed header line (here "struck_by_lifitng") plus a JSON object cut before its first item
# ('{"scene_state":"hazard","hazards":[') loses slip_trip, which the header answered Y: the photo is written as
# no_visible_hazard and counted in n_fell_back_to_no_visible. The same header with the text cut one character
# earlier (no "{") keeps slip_trip (parse level header_partial). docs/형식_v1h.md section 5 says an incomplete header is
# ignored altogether, while the code uses it in the second case: the documented rule and both behaviours disagree.
@defect("low", "Y lines of an incomplete header are dropped once any JSON fragment without items follows (kept when no '{' follows)")
def test_incomplete_header_y_lines_survive_a_cut_json_fragment(laws):
    head = hdr.build_header(["slip_trip"]).replace("struck_by_lifting: N", "struck_by_lifitng: N")
    without_brace, _ = pp.to_line(iid("partial0"), head, None, laws)
    assert list(without_brace["hazards"]) == ["slip_trip"]          # holds today (header_partial)
    for tail in ("{", '{"scene_state":"hazard"', '{"scene_state":"hazard","hazards":[', '{"scene_state":"hazard","hazards":[{"code":"sl'):
        line, info = pp.to_line(iid("partial1"), head + tail, None, laws)
        assert list(line["hazards"]) == ["slip_trip"], (tail, info["parse"], info["fell_back"])


# W4-3 (low): split_header's docstring and CONTRACTS C9 say a code mentioned inside a sentence ("... `fall_height: N`처럼
# 적는다", the wording of the v1h prompts) is not a header line. That holds only when other words stand before the code
# on its line. A sentence that starts with the code is read as a header answer, and because the first answer of a
# repeated code wins it overrides the real header line that follows: "`fall_height: N`처럼 적는다.\n" + a header with
# fall_height: Y + a body with the fall_height item gives no_visible_hazard (the item is dropped as header_n).
@defect("low", "a sentence that starts with '<code>: N' (an echoed prompt fragment) counts as a header answer and overrides the real header")
@pytest.mark.parametrize("echo", ["`fall_height: N`처럼 적는다.\n", "fall_height: N처럼 한 줄씩 적는다.\n"])
def test_echoed_prompt_sentence_does_not_override_the_header(echo, laws):
    item = {"code": "fall_height", "evidence": "개구부 가장자리에 난간이 없다.", "prevention": "안전난간을 설치한다."}
    raw = echo + hdr.build_header(["fall_height"]) + compact({"scene_state": "hazard", "hazards": [item]})
    line, info = pp.to_line(iid("echo"), raw, None, laws)
    assert list(line["hazards"]) == ["fall_height"], info["dropped"]
