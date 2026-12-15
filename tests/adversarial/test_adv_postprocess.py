"""Adversarial tests for kw.rt.postprocess, kw.rt.header, kw.rt.laws and kw.formatcheck (independent verifier, 2026-11-28).

    .venv/bin/python -m pytest tests/adversarial/test_adv_postprocess.py -q              # known defects show as xfailed
    .venv/bin/python -m pytest tests/adversarial/test_adv_postprocess.py -q --runxfail   # known defects show as failures

Part 1 holds what could not be broken: a hostile corpus built with generators and seeds of its own
(lone surrogates, zero-width and bidi marks, NUL, every blank of the schema pattern, astral characters and
combining marks at the clip boundary, NFD Hangul, type confusion, cuts at every character). Every line is
judged by the organiser's script (kw.kitcheck.run_kit_script), not only by its port. These tests pass.

Part 2 reproduces the defects found at commit 42e9739. Each test states the behaviour that would be right
and is marked xfail(strict=True): the suite stays green while the defect is open and turns red (XPASS)
when it is fixed, which is the signal to delete the marker. The reason string starts with the severity.
Fixed on 2026-11-28 (postprocess-formatcheck fixer): every Part 2 defect except the kw.rt.vlm.header_probs one,
which belongs to the VLM component; the markers of the fixed tests are gone, so they now guard the fixes.
"""

import hashlib
import json
import os
import random
import subprocess
import sys
import time
import unicodedata

import pytest

from kw import formatcheck, kitcheck
from kw.paths import BASELINE_DIR, LAWS_JSONL, REPO
from kw.rt import header
from kw.rt import postprocess as pp
from kw.rt.codes import ALL_CODES, MAJOR_CODES, RARE_CODES
from kw.rt.config import RuntimeConfig
from kw.rt.laws import LawIndex, normalise_ref

MIB = 1024 ** 2
E1, P1 = "작업자가 난간 없는 단부에서 작업하고 있다.", "안전난간을 설치하고 안전대를 착용한다."
E2, P2 = "바닥에 케이블이 흩어져 있어 걸려 넘어질 수 있다.", "케이블을 정리하고 통로를 확보한다."
ITEM1 = {"code": "fall_height", "evidence": E1, "prevention": P1, "likelihood_score": 4, "severity_score": 3}
ITEM2 = {"code": "slip_trip", "evidence": E2, "prevention": P2, "likelihood_score": 2, "severity_score": 2}
ANSWER = {"scene_state": "hazard", "hazards": [ITEM1, ITEM2], "scene_note": "작업장 전경이다."}


def defect(severity, text):
    return pytest.mark.xfail(strict=True, reason=f"{severity}: {text}")


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def iid(name):
    return hashlib.md5(("adv-postprocess:" + str(name)).encode("utf-8")).hexdigest()


def head(yes, codes=MAJOR_CODES):
    return "".join(f"{code}: {'Y' if code in yes else 'N'}\n" for code in codes)


def codes_of(raw, cfg=None, laws=None, override=None):
    return list(pp.to_line(iid("one"), raw, cfg, laws, override)[0]["hazards"])


@pytest.fixture(scope="module")
def laws():
    if not LAWS_JSONL.is_file():
        pytest.skip("법령 파일(kwater-baseline/assets/laws.jsonl)이 없습니다")
    return LawIndex.load(LAWS_JSONL)


def organiser(folder, ids, lines):
    """Write the lines with write_submission and run the organiser's script on the folder."""
    inp, out = folder / "in", folder / "out"
    inp.mkdir(parents=True)
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    path = pp.write_submission(out, lines)
    return kitcheck.run_kit_script(inp, out), inp, out, path


# ==============================================================================================
# Part 1. Areas that held.

BLANKS = [chr(c) for c in list(range(0x09, 0x0E)) + [0x20, 0x85, 0xA0, 0x1680] + list(range(0x2000, 0x200B))
          + [0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF]]
CONTROLS = [chr(c) for c in list(range(0x00, 0x20)) + list(range(0x7F, 0xA0))]
INVISIBLE = ["\u200b", "\u200c", "\u200d", "\u2060", "\u2061", "\u00ad", "\u034f", "\u180e", "\u200e", "\u200f", "\u202a",
             "\u202e", "\u2066", "\u2069", "\u061c", "\u3164", "\u115f", "\u1160", "\uffa0", "\u2800", "\ufffe", "\uffff",
             "\ufdd0", "\U000E0041", "\U000E0100", "\ufe0f", "\ufff9", "\U0001BCA0"]
SURROGATES = ["\ud800", "\udbff", "\udc00", "\udfff", "\ud83d", "\ude00"]
ASTRAL = ["\U0001F600", "\U0001F468\u200d\U0001F469\u200d\U0001F467", "\U0001F1F0\U0001F1F7", "\U0001F44D\U0001F3FD",
          "\U00020000", "\U0010FFFF", "\U0001D160", "\U0001F6A7\ufe0f"]
GROWS_IN_NFC = ["\u0958", "\ufb2c", "\ufb1d", "\u0f43", "\U0001D15E", "\u2126", "\u212a", "\u037e", "\uf900"]
MARKS = ["\u0301", "\u0308", "\u20dd", "\u3099", "\u094d", "\u1ab0"]
WORDS = "작업자가 안전난간이 없는 개구부 단부에서 자재를 운반하고 있어 추락할 위험이 확인된다".split()
PUNCT = list(".!?。！？…,;:·-–—(/[{\"'”’)]} ")


def hostile_text(rng, cap):
    mode = rng.random()
    if mode < 0.08:      # nothing but blank and invisible material
        pool = BLANKS + INVISIBLE + CONTROLS + SURROGATES
        return "".join(rng.choice(pool) for _ in range(rng.randint(1, cap + 50)))
    if mode < 0.16:      # punctuation and marks beyond the cap, perhaps one letter at the very end
        return "".join(rng.choice(PUNCT + MARKS) for _ in range(cap + rng.randint(1, 40))) + rng.choice(["", "가", "a", "7"])
    target = rng.choice([cap - 2, cap - 1, cap, cap + 1, cap + 2, cap * 2, cap * 9 + 70, rng.randint(1, cap + 30)])
    parts, n = [], 0
    while n < target:
        r = rng.random()
        if r < 0.30:
            word = rng.choice(WORDS)
            part = unicodedata.normalize("NFD", word) if rng.random() < 0.3 else word
        elif r < 0.40:
            part = rng.choice(BLANKS) * rng.randint(1, 3)
        elif r < 0.48:
            part = rng.choice(CONTROLS)
        elif r < 0.60:
            part = rng.choice(INVISIBLE)
        elif r < 0.66:
            part = rng.choice(SURROGATES)
        elif r < 0.75:
            part = rng.choice(ASTRAL)
        elif r < 0.82:
            part = rng.choice(GROWS_IN_NFC)
        elif r < 0.92:
            part = rng.choice(MARKS) * rng.randint(1, 4)
        else:
            part = rng.choice(PUNCT)
        parts.append(part)
        n += len(part)
    text = "".join(parts)
    if rng.random() < 0.5:   # something awkward exactly where the text will be cut
        at = rng.choice([cap - 1, cap, cap + 1])
        text = text[:at] + rng.choice(ASTRAL + SURROGATES + MARKS + ["\u200d", "\ufe0f", "\U0001F3FB", "\u1112\u116a\u11a8"]) + text[at:]
    return text


def hostile_case(rng):
    """(raw, codes the answer names, in order) with hostile sentences and scores, in one of seven shapes."""
    codes = rng.sample(list(ALL_CODES), rng.randint(1, 4))
    items = [{"code": code, "evidence": hostile_text(rng, 240), "prevention": hostile_text(rng, 480),
              "likelihood_score": rng.choice([1, 3, 5, 0, 9, "3", "상", None, 2.5, True, [], "4/5"]),
              "severity_score": rng.choice([1, 2, 4, 0, 7, "2", "최대", None, -1, 1e308, {}])} for code in codes]
    obj = {"scene_state": rng.choice(["hazard", "no_visible_hazard", "위험", None, 1]), "hazards": items,
           "scene_note": hostile_text(rng, 240)}
    shape = rng.choice(["dict", "json_ascii", "json_utf8", "cut", "v1h", "bytes", "keyed"])
    if shape == "dict":
        return obj, codes
    if shape == "keyed":
        refs = [rng.choice(["OSH-43", "OSH-208", "OSH-0", 43, "제38조", {"kind": "law", "id": "OSH-9999"}, "OSH-43-100"])]
        return {"status": "hazard", "hazards": {it["code"]: dict(it, references=refs) for it in items}}, codes
    try:
        text = json.dumps(obj, ensure_ascii=shape != "json_utf8", separators=(",", ":"))
    except UnicodeError:
        text = json.dumps(obj, ensure_ascii=True, separators=(",", ":"))
    if shape == "cut":
        return text[:rng.randint(1, len(text))], None
    if shape == "v1h":
        return head(rng.sample(list(MAJOR_CODES), rng.randint(0, 4))) + text, None
    if shape == "bytes":
        data = text.encode("utf-8", "surrogatepass")
        return data[:rng.randint(1, len(data))] + rng.choice([b"", b"\xff\xfe", b"\xc3", b"\xed\xa0\x80"]), None
    return text, codes


@pytest.mark.parametrize("name,cfg,gate", [("default", None, "major"), ("rare", {"include_rare_codes": True, "max_refs": 3}, "all"),
                                           ("one", {"max_hazards": 1, "max_refs": 0}, "major")])
def test_hostile_corpus_passes_the_organiser_script_and_the_gate(name, cfg, gate, laws, tmp_path):
    rng = random.Random(f"adv-corpus-{name}-20261128")
    ids, raws, named = [], {}, {}
    for k in range(350):
        image_id = iid(f"{name}:{k}")
        raws[image_id], named[image_id] = hostile_case(rng)
        ids.append(image_id)
    lines, summary = pp.finalize(ids, raws, cfg, laws)
    run, inp, out, path = organiser(tmp_path, ids, lines)
    assert run.all_valid and run.total == len(ids), run.stdout
    assert sorted(os.listdir(out)) == ["submission.jsonl"]
    assert max(len(row) for row in path.read_bytes().split(b"\n")) < MIB // 50        # nowhere near 1 MiB
    assert summary["n_selfcheck_failed"] == 0 and summary["n_internal_errors"] == 0
    report = formatcheck.check(inp, out, codes=gate)
    assert report.ok, [str(issue) for issue in report.extra_errors]
    assert not [w for w in report.warnings if w.kind == "inactive_law"]
    rare_on, limit = pp.include_rare_codes(cfg), (cfg or {}).get("max_hazards", 3)
    for line in lines:
        got = list(line["hazards"])
        assert rare_on or not set(got) & set(RARE_CODES)
        expected = named[line["image_id"]]
        if expected is not None:       # the answer was whole: every usable code is kept, in order
            want = [c for c in dict.fromkeys(expected) if rare_on or c not in RARE_CODES][:limit]
            assert got == want
        for item in line["hazards"].values():
            assert len(item["evidence"]) <= 240 and len(item["prevention"]) <= 480


NASTY = [
    '작업자가 "안전모", "안전대" 없이 2m 이상 단부에서 작업한다.', '표지판에 "출입금지": 라고 적혀 있으나 작업자가 통과한다.',
    '개구부(1.2m x 0.8m) {덮개 없음} [난간 미설치] 상태이다.', '경로 C:\\temp\\작업 과 같은 표기가 보인다.',
    '코드 "code":"slip_trip" 라는 글자가 적힌 상자가 놓여 있다.', 'scene_state: no_visible_hazard 라는 문구가 화면에 표시되어 있다.',
    '줄바꿈\n포함 근거이며 탭\t도 있다.', '따옴표로 끝나는 근거 "위험"', "작은따옴표 'A형 사다리', 'B형' 이 있다.", '중괄호로 끝난다 }',
    'type: A형 사다리 위에서 작업한다.', '역슬래시로 끝난다 \\', '이모지 \U0001F6A7 와 한자 \U00020000 가 있다.',
    '}, {"code": "other"', 'evidence": "가짜", "prevention": "가짜', 'fall_height: Y 라고 적힌 메모가 있다.',
]


def test_every_cut_keeps_finished_codes_and_their_sentences(laws):
    """Sentences that hold quotes, braces, keys and header-like text, correctly escaped, cut at every character."""
    rng = random.Random(4242)
    decoder = json.JSONDecoder()
    for _ in range(10):
        codes = rng.sample(list(MAJOR_CODES), rng.randint(1, 3))
        items = []
        for code in codes:
            item = {"code": code, "evidence": rng.choice(NASTY), "prevention": rng.choice(NASTY), "likelihood_score": 3, "severity_score": 2}
            keys = list(item)
            rng.shuffle(keys)
            items.append({key: item[key] for key in keys})
        answer = {"scene_state": "hazard", "hazards": items, "scene_note": rng.choice(NASTY)}
        text = json.dumps(answer, ensure_ascii=rng.random() < 0.3, **rng.choice([{"separators": (",", ":")}, {"indent": 1}, {}]))
        spans, pos = [], text.index("[")
        for item in items:
            start = text.index("{", pos)
            _, end = decoder.raw_decode(text, start)
            key = text.index('"code"', start, end)
            quote = text.index('"', text.index(":", key + 6))
            spans.append((text.index('"', quote + 1), end))        # code value complete, item complete
            pos = end
        for cut in range(len(text) + 1):
            line, info = pp.to_line(iid("cut"), text[:cut], None, laws)
            assert pp.line_problem(line) == "" and not info["internal_error"]
            assert list(line["hazards"]) == [c for c, (done, _) in zip(codes, spans) if cut >= done], (cut, text[:cut][-60:])
            for item, (_, end) in zip(items, spans):
                if cut >= end:
                    kept = line["hazards"][item["code"]]
                    assert kept["evidence"] == pp.clean_text(item["evidence"], 240)[0], cut
                    assert kept["prevention"] == pp.clean_text(item["prevention"], 480)[0], cut
        yes = rng.sample(list(MAJOR_CODES), rng.randint(0, 3))      # v1h: the header decides whatever is left of the body
        for cut in range(0, len(text) + 1, 5):
            line, info = pp.to_line(iid("cut"), head(yes) + text[:cut], None, laws)
            assert set(line["hazards"]) == set(yes) and info["code_source"] == "header", cut


class _Explodes:
    def __str__(self):
        raise RuntimeError("str")

    def __iter__(self):
        raise RuntimeError("iter")

    def __len__(self):
        raise RuntimeError("len")


def _confused(rng, depth=0):
    keys = list(pp.STATUS_KEYS + pp.HAZARD_KEYS + pp.SCENE_KEYS + pp.CODE_KEYS + pp.EVIDENCE_KEYS + pp.PREVENTION_KEYS
                + pp.REFERENCE_KEYS) + ["likelihood_score", "severity", "risk_level", "score", "grade", "text", "kind", "id",
                                        "", " code ", "CODE", 0, None, 1.5, ("code",), b"code"]
    names = list(ALL_CODES) + ["Confined Space", "DROWNING-INUNDATION", "thermal weather", "struck_crushed", " other ", "x", "", "none"]
    if depth > 4 or rng.random() < 0.25:
        return rng.choice(names + ["hazard", "no_visible_hazard", True, False, None, 0, 3, 99, -1, 2.5, float("nan"), float("inf"),
                                   10 ** 400, "3", "상", "", " ", "\ud800", "\x00", "가" * 1000, "OSH-43", "OSH-208", "제38조",
                                   '{"code":"confined_space"}', '["thermal_weather"]', "fall_height: Y", b"slip_trip",
                                   bytearray(b"other"), object(), _Explodes(), range(3), {1, 2}, frozenset({"other"}), 1j, Ellipsis])
    if rng.random() < 0.6:
        out = {}
        for _ in range(rng.randint(0, 6)):
            out[rng.choice(keys + names)] = _confused(rng, depth + 1)
        return out
    seq = [_confused(rng, depth + 1) for _ in range(rng.randint(0, 5))]
    return seq if rng.random() < 0.8 else tuple(seq)


def test_type_confusion_gives_valid_lines_and_no_rare_code(laws, tmp_path):
    rng = random.Random(1717)
    configs = [None, {}, RuntimeConfig(), {"max_hazards": "2"}, {"max_hazards": None, "max_refs": float("nan")}, object(), "x", 0,
               {"include_rare_codes": 0, "max_refs": 10 ** 30}, {"include_rare_codes": [], "max_hazards": -5}]
    overrides = [None, None, None, ["Confined Space", "slip_trip"], {"thermal_weather": True, "other": True}, {"other": 0.7},
                 set(RARE_CODES), "drowning_inundation", [_Explodes()], _Explodes(), 3, [["other"]], {"fall_height": False}]
    ids, lines = [], []
    for k in range(1500):
        image_id = iid(f"confused:{k}")
        line, info = pp.to_line(image_id, _confused(rng), rng.choice(configs), rng.choice([laws, None, object(), {}]), rng.choice(overrides))
        assert not set(line["hazards"]) & set(RARE_CODES)          # none of these configs switches the rare codes on
        ids.append(image_id)
        lines.append(line)
    run, _, out, _ = organiser(tmp_path, ids, lines)
    assert run.all_valid and run.total == 1500, run.stdout
    assert sorted(os.listdir(out)) == ["submission.jsonl"]


def test_only_articles_in_force_are_cited(laws):
    status, _ = formatcheck.load_law_status()
    inactive = sorted(law_id for law_id, state in status.items() if state != "active")
    assert len(status) == 690 and len(inactive) == 21 and len(laws) == 669          # the numbers in the formatcheck docstring
    assert set(laws.ids()) == {law_id for law_id, state in status.items() if state == "active"}
    assert all(status.get(law_id) == "active" for law_id in pp._packaged_laws().ids())
    rng = random.Random(606)
    bits = ["OSH", "osh", "-", "_", " ", "제", "조", "의", "항", "0", "4", "43", "208", "336", "9999", "00043", "４３", "³", "٤", "\n",
            "산업안전보건법 ", "산업안전보건기준에 관한 규칙 ", "시행규칙 ", ":article:", "273603", "e2", "+", "/", ","]
    probes = inactive + ["OSH-0", "OSH-9999", "OSH-00043", "제0조", {"kind": "law", "id": inactive[0]}, {"kind": "case", "id": "OSH-43"},
                         {"article": "제208조"}, {"id": "273603:article:208:p:1"}, 208, 336, -43, 0, 10 ** 9, True, 43.0, None]
    probes += ["".join(rng.choice(bits) for _ in range(rng.randint(1, 8))) for _ in range(3000)]
    for cfg in ({"max_refs": 0}, {"max_refs": 3}, {"include_rare_codes": True}):
        for n in range(0, len(probes), 3):
            raw = {"scene_state": "hazard", "hazards": [dict(ITEM1, references=probes[n:n + 3])]}
            line, _ = pp.to_line(iid("refs"), raw, cfg, laws)
            for ref in line["hazards"]["fall_height"].get("references", []):
                assert ref["kind"] == "law" and status.get(ref["id"]) == "active", (probes[n:n + 3], ref)


@pytest.mark.parametrize("state", ["symlink", "dangling_symlink", "symlink_to_folder", "hard_link", "fifo"])
def test_write_submission_leaves_one_regular_file(state, laws, tmp_path):
    out, elsewhere = tmp_path / "out", tmp_path / "elsewhere.jsonl"
    out.mkdir()
    elsewhere.write_text("old\n", encoding="utf-8")
    target = out / "submission.jsonl"
    if state == "symlink":
        target.symlink_to(elsewhere)
    elif state == "dangling_symlink":
        target.symlink_to(tmp_path / "missing")
    elif state == "symlink_to_folder":
        (tmp_path / "folder").mkdir()
        target.symlink_to(tmp_path / "folder")
    elif state == "hard_link":
        os.link(elsewhere, target)
    else:
        os.mkfifo(target)
    line, _ = pp.to_line(iid("w"), compact(ANSWER), None, laws)
    pp.write_submission(out, [line])
    info = os.lstat(target)
    assert sorted(os.listdir(out)) == ["submission.jsonl"] and info.st_mode & 0o170000 == 0o100000 and info.st_nlink == 1
    assert elsewhere.read_text(encoding="utf-8") == "old\n" and not (tmp_path / "missing").exists()
    assert json.loads(target.read_text(encoding="utf-8")) == line


def test_pathological_outputs_are_handled_quickly(laws):
    """Nested strings, storms of braces and quotes, 2 MB of text: no input may hold one photo for seconds."""
    nested = json.dumps(["fall_height"])
    for _ in range(12):
        nested = json.dumps([nested])
    raws = ['{hazards:"' * 60 + "fall_height", '{hazards:["' * 60 + "fall_height", nested, "{" * 200_000, '"' * 200_000,
            ('{"a":' + "'" * 3) * 30_000, "{" + ':"' * 100_000, '"code":"x",' * 18_000, "가나다 {" * 400_000,
            '{"hazards":"' + "\\" * 199_000, ('{"a":[' * 30 + "x ") * 500, "fall_height: Y " * 266 + "{"]
    started = time.perf_counter()
    for raw in raws:
        line, info = pp.to_line(iid("slow"), raw, None, laws)
        assert pp.line_problem(line) == ""
    assert time.perf_counter() - started < 10          # measured: about 0.7 s for all twelve on an M2 Pro


# ==============================================================================================
# Part 2. Open defects. Each test states what would be right.

@pytest.mark.parametrize("raw", [
    {code: code == "slip_trip" for code in MAJOR_CODES},
    compact({code: "Y" if code == "slip_trip" else "N" for code in MAJOR_CODES}),
    {"scene_state": "no_visible_hazard", "hazards": {code: False for code in MAJOR_CODES}, "scene_note": "정리된 통로이다."},
    {"scene_state": "hazard", "hazards": {"fall_height": None, "slip_trip": True, "other": 0}},
], ids=["bool_map", "yn_map_text", "all_false_under_no_visible", "null_and_zero"])
def test_explicit_negatives_are_not_hazards(raw, laws):
    line, _ = pp.to_line(iid("neg"), raw, None, laws)
    assert set(line["hazards"]) <= {"slip_trip"}          # today: the first three keys, whatever their value


@defect("medium", "kw.rt.vlm.header_probs trusts the forgiving parse_header: off-format headers get probabilities "
                  "read at steps where no Y/N token stands (C9 says the field is None unless the text starts with the header)")
@pytest.mark.parametrize("change", ["leading_newline", "preamble", "no_space", "lower_case", "reordered", "first_line_twice"])
def test_header_probs_are_none_when_the_decision_steps_do_not_line_up(change):
    tokenizer_file = BASELINE_DIR / "base_model" / "tokenizer.json"
    if not tokenizer_file.is_file():
        pytest.skip("토크나이저 파일(kwater-baseline/base_model/tokenizer.json)이 없습니다")
    from tokenizers import Tokenizer

    from kw.rt import vlm
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    plan = vlm.header_plan(tokenizer, None)
    good = header.build_header(["slip_trip"])
    text = {"leading_newline": "\n" + good, "preamble": "답:\n" + good, "no_space": good.replace(": ", ":"),
            "lower_case": good.lower(), "reordered": "".join(reversed(good.splitlines(keepends=True))),
            "first_line_twice": "fall_height: N\n" + good}[change] + compact(ANSWER)
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    assert not all(ids[step] in (plan.y_id, plan.n_id) for step in plan.steps)       # the steps really are off
    assert vlm.header_probs(plan, None, text, [(5.0, -5.0)] * len(plan.codes)) is None


@pytest.mark.parametrize("shape", ["bool_dict", "array"])
def test_numpy_decisions_are_used(shape, laws):
    np = pytest.importorskip("numpy")
    probs, threshold = np.array([0.1, 0.9]), 0.5
    override = dict(zip(["fall_height", "slip_trip"], probs > threshold)) if shape == "bool_dict" else np.array(["slip_trip"])
    line, info = pp.to_line(iid("np"), compact(ANSWER), None, laws, override)
    assert list(line["hazards"]) == ["slip_trip"] and info["code_source"] == "override" and not info["override_ignored"]


@pytest.mark.parametrize("override", [[0, 1], "fall_height,slip_trip", ["fall_height,slip_trip"]], ids=["indices", "csv", "csv_in_list"])
def test_unusable_override_is_flagged_not_obeyed(override, laws):
    line, info = pp.to_line(iid("ov"), compact(ANSWER), None, laws, override)
    assert info["override_ignored"] and list(line["hazards"]) == ["fall_height", "slip_trip"]


def test_codes_by_id_that_is_not_a_mapping_leaves_a_trace(laws):
    ids = [iid("by-id-0"), iid("by-id-1")]
    lines, summary = pp.finalize(ids, {image_id: compact(ANSWER) for image_id in ids}, None, laws, [["slip_trip"], ["slip_trip"]])
    assert summary["n_override_used"] == 2 or summary["n_override_ignored"] > 0


@pytest.mark.parametrize("lines_kept", [5, 7])
def test_cut_header_keeps_the_codes_it_already_answered_y(lines_kept, laws):
    raw = head(["slip_trip"], MAJOR_CODES[:lines_kept])           # e.g. generation stopped by max_time inside the header
    line, info = pp.to_line(iid("cut-header"), raw, None, laws)
    assert list(line["hazards"]) == ["slip_trip"] or info["fell_back"]


def test_echoed_prompt_example_does_not_overrule_the_real_header(laws):
    prompt_line = (REPO / "prompts" / "system_prompt_v1c_h.txt").read_text(encoding="utf-8").split("\n")[1]
    assert "`fall_height: N`" in prompt_line
    raw = prompt_line + "\n" + head(["fall_height"]) + compact({"scene_state": "hazard", "hazards": [ITEM1], "scene_note": "전경"})
    assert codes_of(raw, laws=laws) == ["fall_height"]


@pytest.mark.parametrize("code", ["fall_height.", "fall_height (높이차 추락)", "fall_height: 추락", "1. fall_height", "<fall_height>",
                                  "fall_height\u200b", "\ufefffall_height", "ｆａｌｌ＿ｈｅｉｇｈｔ"])
def test_decorated_code_value_is_still_the_code(code, laws):
    raw = compact({"scene_state": "hazard", "hazards": [dict(ITEM1, code=code)]})
    assert codes_of(raw, laws=laws) == ["fall_height"]


@pytest.mark.parametrize("raw", [
    compact({"scene_state": "hazard", "hazards": {"0": ITEM1, "1": ITEM2}}),
    compact({"scene_state": "hazard", "hazards": {"items": [ITEM1, ITEM2]}}),
    compact({"scene_state": "hazard", "hazards": [{"hazard": ITEM1}, {"hazard": ITEM2}]}),
    compact(ITEM1) + "\n" + compact(ITEM2),
], ids=["index_keys", "items_wrapper", "wrapped_items", "one_object_per_line"])
def test_items_with_their_own_code_are_found(raw, laws):
    assert codes_of(raw, laws=laws) == ["fall_height", "slip_trip"]


@pytest.mark.parametrize("before", ["분석 결과 {fall_height, slip_trip}\n", '<think>후보 {"code": "other"} 는 아니다.</think>\n'],
                         ids=["code_names_in_braces", "think_block"])
def test_text_before_the_answer_does_not_replace_it(before, laws):
    line, _ = pp.to_line(iid("pre"), before + compact(ANSWER), None, laws)
    assert list(line["hazards"]) == ["fall_height", "slip_trip"] and line["hazards"]["fall_height"]["evidence"] == E1


@pytest.mark.parametrize("value", ["false", "0", "no"])
def test_rare_switch_written_as_text_stays_off(value, laws, tmp_path, monkeypatch):
    monkeypatch.delenv("KW_INCLUDE_RARE_CODES", raising=False)
    (tmp_path / "kw_config.json").write_text(json.dumps({"include_rare_codes": value}), encoding="utf-8")
    cfg = RuntimeConfig.load(tmp_path / "kw_config.json")
    raw = compact({"scene_state": "hazard", "hazards": [dict(ITEM1, code="confined_space")]})
    assert codes_of(raw, cfg, laws) == [] and header.header_codes(cfg) == MAJOR_CODES


@pytest.mark.parametrize("cited", ["OSH-43-100", "OSH-1e2", "제43조의0", "근로기준법 제50조", "화재의 예방 및 안전관리에 관한 법률 제17조",
                                   "예산 43조원"])
def test_unreadable_or_foreign_citation_is_not_turned_into_an_article(cited, laws):
    raw = {"scene_state": "hazard", "hazards": [dict(ITEM1, references=[cited])]}
    line, _ = pp.to_line(iid("cite"), raw, {"max_refs": 0}, laws)
    assert "references" not in line["hazards"]["fall_height"], (normalise_ref(cited), line["hazards"]["fall_height"]["references"])


@pytest.mark.parametrize("limit", [0, 1])
def test_max_refs_limits_the_references_of_an_item(limit, laws):
    raw = {"scene_state": "hazard", "hazards": [dict(ITEM1, references=["OSH-43", "OSH-42", "OSH-44"])]}
    line, _ = pp.to_line(iid("max-refs"), raw, {"max_refs": limit}, laws)
    assert len(line["hazards"]["fall_height"].get("references", [])) <= limit


@pytest.mark.parametrize("evidence", ["!" * 250 + " 작업자가 단부에 서 있다.", "\u0301" * 300 + "가", "- " * 200 + "실제 근거 문장이다."])
def test_clipped_sentence_still_has_words(evidence):
    text, _ = pp.clean_text(evidence, 240)
    assert text == "" or any(unicodedata.category(ch)[0] in "LN" for ch in text)


def test_build_header_does_not_turn_false_into_y():
    try:
        text = header.build_header({"fall_height": False, "slip_trip": True})
    except (TypeError, ValueError):
        return                                   # refusing the shape would be fine as well
    assert text == header.build_header(["slip_trip"])


def test_finalize_never_raises():
    class Outputs:
        def get(self, key):
            return None

        def __iter__(self):
            raise RuntimeError("backing store gone")

    lines, summary = pp.finalize([iid("f")], Outputs())
    assert len(lines) == 1


@pytest.mark.parametrize("state", ["folder", "read_only"])
def test_write_submission_replaces_whatever_is_in_the_way(state, laws, tmp_path):
    out = tmp_path / "out"
    target = out / "submission.jsonl"
    if state == "folder":
        (target / "inner").mkdir(parents=True)
    else:
        out.mkdir()
        target.write_text("old\n", encoding="utf-8")
        target.chmod(0o444)
    line, _ = pp.to_line(iid("w2"), compact(ANSWER), None, laws)
    pp.write_submission(out, [line])
    assert sorted(os.listdir(out)) == ["submission.jsonl"] and json.loads(target.read_text(encoding="utf-8")) == line


def test_cli_uses_the_row_that_has_an_answer(tmp_path):
    image_id = iid("cli")
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "manifest.jsonl").write_text(json.dumps({"image_id": image_id}) + "\n", encoding="utf-8")
    rows = [{"image_id": image_id, "text": None}, {"image_id": image_id, "text": compact(ANSWER)}]
    (tmp_path / "raw.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert pp.main(["--input-dir", str(tmp_path / "in"), "--raw", str(tmp_path / "raw.jsonl"), "--output-dir", str(tmp_path / "out")]) == 0
    line = json.loads((tmp_path / "out" / "submission.jsonl").read_text(encoding="utf-8"))
    assert list(line["hazards"]) == ["fall_height", "slip_trip"]


# ---------------------------------------------------------------- kw.formatcheck

def _two_good_lines(laws):
    a, b = iid("fc-a"), iid("fc-b")
    return [a, b], [pp.to_line(a, compact(ANSWER), None, laws)[0], pp.to_line(b, compact(ANSWER), None, laws)[0]]


def _gate(inp, out, *extra):
    return subprocess.run([sys.executable, "-m", "kw.formatcheck", "--input-dir", str(inp), "--output-dir", str(out), *extra],
                          capture_output=True, text=True, cwd=REPO)


def test_gate_never_writes_into_the_output_folder(laws, tmp_path):
    ids, lines = _two_good_lines(laws)
    run, inp, out, _ = organiser(tmp_path, ids, lines)
    other_spelling = out.parent / "OUT"
    if not other_spelling.exists():
        pytest.skip("대소문자를 구분하는 볼륨입니다")
    proc = _gate(inp, out, "--json", str(other_spelling / "report.json"))
    assert sorted(os.listdir(out)) == ["submission.jsonl"], proc.returncode
    assert kitcheck.run_kit_script(inp, out).all_valid


def test_gate_agrees_with_the_organiser_script_on_a_repeated_manifest_id(laws, tmp_path):
    ids, lines = _two_good_lines(laws)
    run, inp, out, _ = organiser(tmp_path, ids + ids[:1], lines)
    assert run.all_valid and (run.valid, run.total) == (3, 3)
    assert formatcheck.check(inp, out).ok


@pytest.mark.parametrize("broken", ["manifest", "laws"])
def test_gate_exit_code_2_when_it_cannot_run(broken, laws, tmp_path):
    ids, lines = _two_good_lines(laws)
    run, inp, out, _ = organiser(tmp_path, ids, lines)
    extra = []
    if broken == "manifest":
        with open(inp / "manifest.jsonl", "a", encoding="utf-8") as handle:
            handle.write("[1]\n")
    else:
        bad = tmp_path / "laws.jsonl"
        bad.write_text('[1, 2]\n{"article": "제43조", "record_type": "article", "status": "active"}\n', encoding="utf-8")
        extra = ["--laws", str(bad)]
    proc = _gate(inp, out, *extra)
    assert proc.returncode == 2 and "Traceback" not in proc.stderr


@pytest.mark.parametrize("law_id", ["OSH-208", "OSH-336"])
def test_gate_fails_on_an_article_that_is_not_in_force(law_id, laws, tmp_path):
    ids, lines = _two_good_lines(laws)
    lines[0]["hazards"]["fall_height"]["references"] = [{"kind": "law", "id": law_id}]
    run, inp, out, _ = organiser(tmp_path, ids, lines)
    assert run.all_valid and not laws.exists(law_id)
    assert not formatcheck.check(inp, out).ok
