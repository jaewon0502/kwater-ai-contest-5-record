"""kw.rt.postprocess with answer format v1h (CONTRACTS C9): the Y/N header decides the code set.

The corpus is 200 seeded fake answers (15 kinds: missing lines, wrong order, lower-case y/n, extra
text, header only, header contradicting the body, truncated body, body only, ...). Every case says
whether its header is complete and which codes must come out, so the tests check both that the
organiser's checker accepts all 200 lines and that a complete header is followed exactly.

    .venv/bin/python -m pytest tests/test_postprocess_header.py -q
"""
import hashlib
import itertools
import json
import random
from collections import Counter

import pytest

from kw import kitcheck
from kw.paths import LAWS_JSONL
from kw.rt import header
from kw.rt import postprocess as pp
from kw.rt.codes import ALL_CODES, MAJOR_CODES, RARE_CODES
from kw.rt.config import RuntimeConfig
from kw.rt.laws import LawIndex
from kw.rt.risk import build_risk_level

SEED = 20261127
N_CASES = 200
ID = "0123456789abcdef0123456789abcdef"
RARE = RuntimeConfig(include_rare_codes=True)

EVID = ["바닥에 케이블이 늘어져 있어 걸려 넘어질 수 있다.", "개구부에 덮개와 난간이 없다.", "인양물 아래에 작업자가 서 있다.",
        "회전하는 벨트 구동부에 덮개가 없다.", "분전반 문이 열려 충전부가 드러나 있다.", "용접 불티가 가연물 쪽으로 튀고 있다."]
PREV = ["케이블을 통로 밖으로 정리하고 덮개를 설치한다.", "개구부에 고정 덮개와 안전난간을 설치한다.",
        "인양 반경의 출입을 통제하고 신호수를 배치한다.", "구동부에 방호덮개를 설치하고 정비할 때는 전원을 차단한다."]
NOTE = "작업장 전경이다."


# ----------------------------------------------------------------------------------------------
# Corpus

def item(rng, code):
    return {"code": code, "evidence": rng.choice(EVID), "prevention": rng.choice(PREV),
            "likelihood_score": rng.randint(1, 5), "severity_score": rng.randint(1, 4)}


def body(rng, codes, state=None, note=NOTE):
    obj = {"scene_state": state or ("hazard" if codes else "no_visible_hazard"),
           "hazards": [item(rng, code) for code in codes], "scene_note": note}
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def majors(rng, low=0, high=3):
    return rng.sample(MAJOR_CODES, rng.randint(low, high))


def case(raw, complete, header_yes=None, codes=None, rare_complete=False, rare_yes=None, rare_codes=None):
    """complete / header_yes: with the default config. rare_*: with include_rare_codes.
    codes: what must come out when the header is not complete (the body decides)."""
    return {"raw": raw, "complete": complete, "header_yes": header_yes, "codes": codes,
            "rare_complete": rare_complete, "rare_yes": rare_yes, "rare_codes": codes if rare_codes is None else rare_codes}


def m_perfect(rng):
    codes = majors(rng)
    return case(header.build_header(codes) + body(rng, codes), True, codes, codes)


def m_missing_lines(rng):
    codes = majors(rng, 1)
    lines = header.build_header(codes).splitlines(keepends=True)
    for index in sorted(rng.sample(range(8), rng.randint(1, 7)), reverse=True):
        del lines[index]
    return case("".join(lines) + body(rng, codes), False, codes=codes)


def m_wrong_order(rng):
    yes, codes = majors(rng), majors(rng)
    lines = header.build_header(yes).splitlines(keepends=True)
    rng.shuffle(lines)
    return case("".join(lines) + body(rng, codes), True, yes)


def m_lower_case(rng):
    yes = majors(rng)
    text = header.build_header(yes)
    style = rng.randrange(4)
    if style == 0:
        text = text.lower()
    elif style == 1:
        text = text.replace(": Y", ": y").replace(": N", ": n")
    elif style == 2:
        text = text.replace(": Y", ": yes").replace(": N", ": No")
    else:
        text = text.replace(": ", ":").lower()
    return case(text + body(rng, yes), True, yes)


def m_extra_text(rng):
    yes = majors(rng)
    lines = header.build_header(yes).splitlines()
    style = rng.randrange(5)
    if style == 0:
        text = "다음은 코드별 판정입니다.\n" + "\n".join(lines) + "\n\n결과 JSON:\n"
    elif style == 1:
        text = "```\n" + "\n".join(lines) + "\n```\n```json\n"
    elif style == 2:
        text = "".join(f"- {line} (확인)\n" for line in lines)
    elif style == 3:
        text = "".join(f"{n}. **{line.split(': ')[0]}**: {line.split(': ')[1]}\n" for n, line in enumerate(lines, 1))
    else:
        text = "\n\n".join(lines) + "\n위 판정에 따른 설명은 다음과 같다.\n"
    return case(text + body(rng, yes) + rng.choice(["", "\n```", "\n이상입니다."]), True, yes)


def m_header_only(rng):
    yes = majors(rng)
    return case(header.build_header(yes) + rng.choice(["", "\n", "  \n\n"]), True, yes)


def m_contradict(rng):
    style = rng.randrange(5)
    if style == 0:                                   # the header names more codes than the body describes
        yes = majors(rng, 2, 3)
        codes = yes[:1]
    elif style == 1:                                 # the body describes codes the header denies
        codes = majors(rng, 2, 3)
        yes = codes[:1]
    elif style == 2:                                 # nothing in common
        picked = rng.sample(MAJOR_CODES, 4)
        yes, codes = picked[:2], picked[2:]
    elif style == 3:                                 # header: nothing; body: hazards
        yes, codes = [], majors(rng, 1, 3)
    else:                                            # header: hazards; body: no_visible_hazard
        yes, codes = majors(rng, 1, 3), []
    return case(header.build_header(yes) + body(rng, codes), True, yes)


def m_truncated_body(rng):
    yes = majors(rng, 2, 3)
    full = body(rng, yes)
    return case(header.build_header(yes) + full[:rng.randint(1, len(full) - 2)], True, yes)


def m_body_only(rng):
    codes = majors(rng)
    return case(body(rng, codes), False, codes=codes)


def m_rare_lines(rng):
    """An eleven-line header: complete under both configs; rare codes come out only with the switch."""
    yes_major = majors(rng, 0, 2)
    yes_rare = rng.sample(RARE_CODES, rng.randint(0, 1))
    yes_all = [code for code in ALL_CODES if code in yes_major + yes_rare]
    in_body = yes_all if rng.random() < 0.5 else yes_all + [rng.choice(RARE_CODES)]
    in_body = list(dict.fromkeys(in_body))[:3]
    text = header.build_header(yes_all, RARE) + body(rng, in_body)
    return case(text, True, yes_major, rare_complete=True, rare_yes=yes_all)


def m_many_yes(rng):
    yes = majors(rng, 4, 8)
    described = rng.sample(yes, 3)
    return case(header.build_header(yes) + body(rng, described), True, yes, codes=described)


def m_broken_header(rng):
    codes = majors(rng, 1)
    victim = rng.choice(MAJOR_CODES)
    wrong = rng.choice(["maybe", "?", "None", "unknown", "", "-"])
    text = "".join(f"{victim}: {wrong}\n" if line.startswith(victim + ":") else line
                   for line in header.build_header(codes).splitlines(keepends=True))
    return case(text + body(rng, codes), False, codes=codes)


def m_header_twice(rng):
    first, second = majors(rng), majors(rng)
    return case(header.build_header(first) + header.build_header(second) + body(rng, first), True, first)


def m_text_after_header(rng):
    yes = majors(rng)
    tail = rng.choice(["죄송합니다. 설명을 생성하지 못했습니다.", "null", "[]", "?!?!", "scene_state: hazard", "{{{{", "]]]]"])
    return case(header.build_header(yes) + tail, True, yes)


def m_bytes(rng):
    yes = majors(rng)
    text = rng.choice(["", "\uFEFF", "\n \n", "\uFEFF  "]) + header.build_header(yes) + body(rng, yes)
    return case(text.encode("utf-8") if rng.random() < 0.6 else text.replace("\n", "\r\n"), True, yes)


MAKERS = [m_perfect, m_missing_lines, m_wrong_order, m_lower_case, m_extra_text, m_header_only, m_contradict,
          m_truncated_body, m_body_only, m_rare_lines, m_many_yes, m_broken_header, m_header_twice,
          m_text_after_header, m_bytes]


def build_corpus(seed=SEED, n=N_CASES):
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        maker = MAKERS[i % len(MAKERS)]
        cases.append({"id": hashlib.md5(f"pph-{seed}-{i}".encode()).hexdigest(), "kind": maker.__name__, **maker(rng)})
    return cases


# ----------------------------------------------------------------------------------------------
# Fixtures

@pytest.fixture(scope="module")
def laws():
    return LawIndex.load(LAWS_JSONL) if LAWS_JSONL.is_file() else LawIndex.packaged()


@pytest.fixture(scope="module")
def corpus():
    return build_corpus()


def run(cases, cfg, laws, root, codes_by_id=None):
    inp, out = root / "input", root / "output"
    inp.mkdir(parents=True)
    ids = [c["id"] for c in cases]
    (inp / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    lines, summary = pp.finalize(ids, {c["id"]: c["raw"] for c in cases}, cfg, laws, codes_by_id)
    path = pp.write_submission(out, lines)
    return {"inp": inp, "out": out, "path": path, "lines": lines, "summary": summary,
            "by_id": {line["image_id"]: line for line in lines}}


@pytest.fixture(scope="module")
def default_run(corpus, laws, tmp_path_factory):
    return run(corpus, RuntimeConfig(), laws, tmp_path_factory.mktemp("header_default"))


@pytest.fixture(scope="module")
def rare_run(corpus, laws, tmp_path_factory):
    return run(corpus, RARE, laws, tmp_path_factory.mktemp("header_rare"))


def kit_problem(line):
    errors = list(kitcheck.validator().iter_errors(line))
    return errors[0].message[:120] if errors else kitcheck.risk_problem(line)


def codes_of(line):
    return list(line["hazards"])


def answer(codes, state=None):
    return json.dumps({"scene_state": state or ("hazard" if codes else "no_visible_hazard"),
                       "hazards": [{"code": c, "evidence": f"{c} 근거 문장이다.", "prevention": f"{c} 예방 조치를 한다.",
                                    "likelihood_score": 4, "severity_score": 3} for c in codes],
                       "scene_note": NOTE}, ensure_ascii=False, separators=(",", ":"))


# ----------------------------------------------------------------------------------------------
# Acceptance: the organiser's checker, exact header codes, rare codes

def test_corpus_covers_every_kind(corpus):
    kinds = Counter(c["kind"] for c in corpus)
    assert len(corpus) == N_CASES == 200 and len({c["id"] for c in corpus}) == 200
    assert len(kinds) == len(MAKERS) == 15 and min(kinds.values()) >= 13
    assert sum(c["complete"] for c in corpus) >= 150 and sum(not c["complete"] for c in corpus) >= 39
    assert build_corpus()[23]["raw"] == corpus[23]["raw"]                    # seeded: the corpus is reproducible
    # the header reader agrees with what each maker says about its own header
    for c in corpus:
        text = c["raw"].decode("utf-8") if isinstance(c["raw"], bytes) else c["raw"]
        decisions, _ = header.parse_header(text.strip().lstrip("\uFEFF").strip())
        assert (decisions is not None) == c["complete"], c["kind"]
        if c["complete"]:
            assert {code for code, yes in decisions.items() if yes} == set(c["header_yes"]), c["kind"]
        assert (header.parse_header(text.strip().lstrip("\uFEFF").strip(), RARE)[0] is not None) == c["rare_complete"], c["kind"]


@pytest.mark.parametrize("which", ["default_run", "rare_run"])
def test_organiser_script_accepts_all_200_lines(which, corpus, request):
    result = request.getfixturevalue(which)
    kit = kitcheck.run_kit_script(result["inp"], result["out"])
    assert (kit.valid, kit.total) == (200, 200) and kit.all_valid, kit.stdout
    assert "유효 결과 200/200" in kit.stdout
    ported = kitcheck.validate_output_dir(result["inp"], result["out"])
    assert ported.ok and ported.n_valid == 200 and not ported.stray and not ported.invalid
    written = [json.loads(row) for row in result["path"].read_text(encoding="utf-8").splitlines()]
    assert [row["image_id"] for row in written] == [c["id"] for c in corpus] and written == result["lines"]
    summary = result["summary"]
    assert summary["n_total"] == 200 == summary["n_hazard"] + summary["n_no_visible"]
    assert summary["n_selfcheck_failed"] == 0 and summary["n_internal_errors"] == 0 and summary["n_bad_image_ids"] == 0
    assert summary["n_override_used"] == 0 and summary["n_override_ignored"] == 0
    assert json.loads(json.dumps(summary)) == summary


def test_a_complete_header_decides_exactly_the_codes(corpus, default_run):
    n_exact = 0
    for c in corpus:
        line = default_run["by_id"][c["id"]]
        got = codes_of(line)
        assert line["status"] == ("hazard" if got else "no_visible_hazard")
        if not c["complete"]:
            assert got == c["codes"], (c["kind"], got)                       # the body decides, in its own order
            continue
        yes = set(c["header_yes"])
        if len(yes) <= 3:
            assert set(got) == yes and len(got) == len(yes), (c["kind"], got, sorted(yes))
            n_exact += 1
        else:                                                                # more Y than a line may hold
            assert got == c["codes"] and set(got) < yes and len(got) == 3, (c["kind"], got)
    assert n_exact >= 140
    summary = default_run["summary"]
    assert summary["n_header_used"] == sum(c["complete"] for c in corpus)
    assert summary["n_fell_back_to_no_visible"] == 0 and summary["fell_back_ids"] == []


def test_rare_codes_never_appear_by_default(corpus, default_run, rare_run):
    assert any(code in str(c["raw"]) for c in corpus for code in RARE_CODES)
    assert any(f"{code}: Y" in str(c["raw"]) for c in corpus for code in RARE_CODES)        # also as header Y
    written = Counter(code for line in default_run["lines"] for code in line["hazards"])
    assert written and set(written) <= set(MAJOR_CODES)
    assert default_run["summary"]["rare_codes_dropped"] and set(default_run["summary"]["rare_codes_dropped"]) <= set(RARE_CODES)
    # with the switch on, an eleven-line header is followed exactly, rare codes included
    seen_rare = set()
    for c in corpus:
        got = codes_of(rare_run["by_id"][c["id"]])
        if c["rare_complete"]:
            assert set(got) == set(c["rare_yes"]) and len(got) == len(c["rare_yes"]), (c["kind"], got)
            seen_rare |= set(got) & set(RARE_CODES)
        elif not c["complete"]:
            assert got == c["rare_codes"], c["kind"]
    assert seen_rare
    assert rare_run["summary"]["rare_codes_dropped"] == {}
    assert rare_run["summary"]["n_header_used"] == sum(c["rare_complete"] for c in corpus)


def test_sentences_come_from_the_body_or_are_the_generic_ones(corpus, default_run):
    generic_e, generic_p = set(pp.GENERIC_EVIDENCE.values()), set(pp.GENERIC_PREVENTION.values())
    n_from_body = n_generic = 0
    for c in corpus:
        line = default_run["by_id"][c["id"]]
        for code, hazard in line["hazards"].items():
            assert kit_problem(line) is None
            if hazard["evidence"] in generic_e:
                assert hazard["evidence"] == pp.GENERIC_EVIDENCE[code]
                n_generic += 1
            else:
                cut_off = c["kind"] == "m_truncated_body"                       # a sentence may end where the answer ended
                assert hazard["evidence"] in EVID or (cut_off and any(e.startswith(hazard["evidence"]) for e in EVID))
                n_from_body += 1
            assert hazard["prevention"] in generic_p or hazard["prevention"] in PREV or c["kind"] == "m_truncated_body"
    assert n_from_body > 100 and n_generic > 40
    assert default_run["summary"]["n_filled_from_header"] > 40


# ----------------------------------------------------------------------------------------------
# Header behaviour in detail

def test_header_fills_missing_items_and_drops_denied_ones(laws):
    cfg = RuntimeConfig()
    perfect, info = pp.to_line(ID, header.build_header(["slip_trip", "other"]) + answer(["slip_trip", "other"]), cfg, laws)
    assert codes_of(perfect) == ["slip_trip", "other"]
    assert info["code_source"] == "header" and info["header_found"] and info["parse"] == "clean"
    assert info["n_filled"] == 0 and not info["header_conflict"] and not info["dropped"] and not info["n_text_replaced"]
    # the header-less answer gives the very same line
    assert pp.to_line(ID, answer(["slip_trip", "other"]), cfg, laws)[0] == perfect

    # Y without a body item: the code is kept with the generic sentences, default scores and default references
    line, info = pp.to_line(ID, header.build_header(["slip_trip", "fall_height"]) + answer(["slip_trip"]), cfg, laws)
    assert codes_of(line) == ["slip_trip", "fall_height"] and kit_problem(line) is None
    assert line["hazards"]["slip_trip"] == perfect["hazards"]["slip_trip"]
    filled = line["hazards"]["fall_height"]
    assert filled["evidence"] == pp.GENERIC_EVIDENCE["fall_height"] and filled["prevention"] == pp.GENERIC_PREVENTION["fall_height"]
    assert filled["risk_level"] == build_risk_level(*pp.hazard_defaults()["fall_height"])
    assert filled["references"] == [{"kind": "law", "id": "OSH-43"}]
    assert info["n_filled"] == 1 and info["header_conflict"] and info["n_text_replaced"] == 2 and not info["fell_back"]

    # N with a body item: the item is dropped and counted
    line, info = pp.to_line(ID, header.build_header(["slip_trip"]) + answer(["slip_trip", "other"]), cfg, laws)
    assert codes_of(line) == ["slip_trip"] and info["dropped"] == [["header_n", "other"]]
    assert info["header_conflict"] and info["n_filled"] == 0

    # every line N, body lists hazards: no_visible_hazard with the body's scene note; not a fallback
    line, info = pp.to_line(ID, header.build_header([]) + answer(["slip_trip", "other"]), cfg, laws)
    assert line == {"schema_version": "1.0", "image_id": ID, "status": "no_visible_hazard", "hazards": {}, "scene_evidence": NOTE}
    assert info["dropped"] == [["header_n", "slip_trip"], ["header_n", "other"]] and info["header_conflict"]
    assert info["signalled_hazard"] and not info["fell_back"] and not info["scene_fallback"]

    # Y, body says no_visible_hazard: the header wins; the body was consistent in itself, so no state conflict
    line, info = pp.to_line(ID, header.build_header(["other"]) + answer([]), cfg, laws)
    assert codes_of(line) == ["other"] and "scene_evidence" not in line
    assert info["n_filled"] == 1 and info["header_conflict"] and not info["state_conflict"]

    # header only
    line, info = pp.to_line(ID, header.build_header(["fire_explosion"]), cfg, laws)
    assert codes_of(line) == ["fire_explosion"] and info["parse"] == "header_only" and info["n_filled"] == 1
    assert not info["header_conflict"] and not info["salvaged"]
    line, info = pp.to_line(ID, header.build_header([]), cfg, laws)
    assert line["status"] == "no_visible_hazard" and line["scene_evidence"] == pp.FALLBACK_SCENE
    assert info["parse"] == "header_only" and info["scene_fallback"] and not info["fell_back"]


def test_a_cut_off_body_is_filled_without_counting_a_conflict(laws):
    full = header.build_header(["slip_trip", "other"]) + answer(["slip_trip", "other"])
    head = len(header.build_header([]))
    filled_before = 2
    for cut in range(len(full) + 1):
        line, info = pp.to_line(ID, full[:cut], RuntimeConfig(), laws)
        assert kit_problem(line) is None and not info["selfcheck"] and not info["internal_error"], cut
        if cut < head - 1:                                           # the last answer letter is not there yet
            # cut inside the header: the Y lines already written decide (slip_trip is the second line)
            partial = ["slip_trip"] if "slip_trip: Y" in full[:cut] else []
            assert not info["header_found"] and codes_of(line) == partial, cut
            assert info["code_source"] == ("header" if partial else "body") and info["header_partial"] == bool(partial), cut
            continue
        assert info["header_found"] and info["code_source"] == "header", cut
        assert set(codes_of(line)) == {"slip_trip", "other"}, cut    # exactly the header's codes at every cut
        if info["parse"] not in ("clean", "extracted"):
            assert not info["header_conflict"], cut                  # cut off, not contradicting
        assert info["n_filled"] <= filled_before, cut                # an item is used from the moment its code is complete
        filled_before = info["n_filled"]
    assert pp.to_line(ID, full[:head], RuntimeConfig(), laws)[1]["n_filled"] == 2
    whole, info = pp.to_line(ID, full, RuntimeConfig(), laws)
    assert info["n_filled"] == 0 and whole["hazards"]["other"]["evidence"] == "other 근거 문장이다."


def test_more_header_codes_than_slots_keeps_the_described_ones_first(laws):
    yes = ["fall_height", "slip_trip", "electrical_energy", "fire_explosion", "other"]
    line, info = pp.to_line(ID, header.build_header(yes) + answer(["other", "fire_explosion"]), RuntimeConfig(), laws)
    assert codes_of(line) == ["other", "fire_explosion", "fall_height"]          # body items, then header order
    assert info["dropped"] == [["over_max", "slip_trip"], ["over_max", "electrical_energy"]] and info["n_filled"] == 1
    line, info = pp.to_line(ID, header.build_header(yes), RuntimeConfig(max_hazards=2), laws)
    assert codes_of(line) == ["fall_height", "slip_trip"] and kit_problem(line) is None
    line, _ = pp.to_line(ID, header.build_header(MAJOR_CODES) + answer(list(MAJOR_CODES[4:])), RuntimeConfig(), laws)
    assert codes_of(line) == list(MAJOR_CODES[4:7]) and kit_problem(line) is None


def test_without_a_complete_header_the_body_alone_decides(laws):
    text = answer(["slip_trip", "other"])
    plain, plain_info = pp.to_line(ID, text, RuntimeConfig(), laws)
    lines = header.build_header(["fall_height"]).splitlines(keepends=True)
    for missing in range(8):
        partial = "".join(lines[:missing] + lines[missing + 1:])
        line, info = pp.to_line(ID, partial + text, RuntimeConfig(), laws)
        assert line == plain and info["code_source"] == "body" and not info["header_found"]
        assert info["parse"] == "extracted" and info["n_filled"] == 0 and not info["header_conflict"]
        # an incomplete header with no JSON after it (generation stopped inside it): its Y lines decide
        alone, info = pp.to_line(ID, partial, RuntimeConfig(), laws)
        if missing == 0:                                             # the only Y line is the one left out
            assert alone["status"] == "no_visible_hazard" and info["parse"] == "failed" and not info["fell_back"]
        else:
            assert codes_of(alone) == ["fall_height"] and info["parse"] == "header_partial" and info["header_partial"]
            assert info["code_source"] == "header" and not info["header_found"] and info["n_filled"] == 1
    # eight lines are not a complete header when the rare codes are switched on
    line, info = pp.to_line(ID, "".join(lines) + text, RARE, laws)
    assert codes_of(line) == ["slip_trip", "other"] and info["code_source"] == "body"
    # an already-parsed object has no header
    line, info = pp.to_line(ID, json.loads(text), RuntimeConfig(), laws)
    assert line == plain and info["code_source"] == "body"
    assert plain_info["code_source"] == "body" and not plain_info["header_found"]


def test_rare_codes_in_header_and_body(laws):
    eleven = header.build_header(["slip_trip", "confined_space"], RARE)
    text = eleven + answer(["slip_trip", "confined_space"])
    line, info = pp.to_line(ID, text, RuntimeConfig(), laws)
    assert codes_of(line) == ["slip_trip"] and info["rare_dropped"] == ["confined_space"]
    assert info["dropped"] == [["rare_code", "confined_space"]] and not info["header_conflict"]
    line, info = pp.to_line(ID, text, RARE, laws)
    assert codes_of(line) == ["slip_trip", "confined_space"] and not info["dropped"]
    line, info = pp.to_line(ID, eleven, RARE, laws)                              # header only, rare code filled
    assert codes_of(line) == ["slip_trip", "confined_space"] and kit_problem(line) is None
    assert line["hazards"]["confined_space"]["evidence"] == pp.GENERIC_EVIDENCE["confined_space"]


def test_internal_failure_keeps_the_header_codes(laws, monkeypatch):
    text = header.build_header(["slip_trip", "other"]) + answer(["fall_height"])
    monkeypatch.setattr(pp, "_parse_raw", lambda raw: 1 / 0)
    line, info = pp.to_line(ID, text, RuntimeConfig(), laws)
    assert info["internal_error"] == "ZeroDivisionError" and kit_problem(line) is None
    assert codes_of(line) == ["slip_trip", "other"]
    line, info = pp.to_line(ID, text, RuntimeConfig(), laws, codes_override=["fire_explosion"])
    assert info["internal_error"] and codes_of(line) == ["fire_explosion"] and kit_problem(line) is None
    line, info = pp.to_line(ID, text, RuntimeConfig(), laws, codes_override=[])
    assert line["status"] == "no_visible_hazard" and kit_problem(line) is None


def test_long_and_odd_inputs_with_a_header(laws):
    head = header.build_header(["slip_trip"])
    for raw in (head + "가" * 2_000_000, head + '{"hazards":' * 5000, head + "[" * 100000, head + "\x00" * 1000,
                (head + answer(["slip_trip"])).encode("utf-8"), bytearray((head + answer(["slip_trip"])).encode("utf-8")),
                "\uFEFF" + head + answer(["slip_trip"]), head + "\udc00\udfff", head * 50):
        line, info = pp.to_line(ID, raw, RuntimeConfig(), laws)
        assert codes_of(line) == ["slip_trip"] and kit_problem(line) is None
        assert info["code_source"] == "header" and not info["internal_error"] and not info["selfcheck"]
    # a header further in than the scan window is not looked for
    line, info = pp.to_line(ID, "가" * 5000 + head + answer(["other"]), RuntimeConfig(), laws)
    assert codes_of(line) == ["other"] and info["code_source"] == "body"


# ----------------------------------------------------------------------------------------------
# codes_override / codes_by_id

def subsets(codes, largest=3):
    for size in range(largest + 1):
        yield from (list(combo) for combo in itertools.combinations(codes, size))


def test_codes_override_gives_exactly_the_given_codes(laws):
    raws = {
        "perfect": header.build_header(["slip_trip", "other"]) + answer(["slip_trip", "other"]),
        "body only": answer(["fall_height", "slip_trip", "fire_explosion"]),
        "header only": header.build_header(["chemical_exposure"]),
        "clear": header.build_header([]) + answer([]),
        "cut": (header.build_header(["slip_trip", "other"]) + answer(["slip_trip", "other"]))[:160],
        "garbage": "죄송합니다. 분석할 수 없습니다.",
        "none": None,
        "object": json.loads(answer(["electrical_energy"])),
        "contradiction": header.build_header(["other"]) + answer(["slip_trip"]),
    }
    wanted = list(subsets(MAJOR_CODES))
    assert len(wanted) == 1 + 8 + 28 + 56
    n = 0
    for name, raw in raws.items():
        for codes in wanted:
            line, info = pp.to_line(ID, raw, RuntimeConfig(), laws, codes_override=codes)
            assert set(codes_of(line)) == set(codes) and len(codes_of(line)) == len(codes), (name, codes, codes_of(line))
            assert line["status"] == ("hazard" if codes else "no_visible_hazard")
            assert kit_problem(line) is None and not info["selfcheck"] and not info["internal_error"], (name, codes)
            assert info["code_source"] == "override" and not info["fell_back"] and not info["override_ignored"]
            n += 1
    assert n == 9 * 93
    # sentences: the body item of the code when there is one, otherwise the generic ones
    line, info = pp.to_line(ID, raws["perfect"], RuntimeConfig(), laws, codes_override=["other", "fall_height"])
    assert line["hazards"]["other"]["evidence"] == "other 근거 문장이다."
    assert line["hazards"]["other"]["risk_level"] == build_risk_level(4, 3)
    assert line["hazards"]["fall_height"]["evidence"] == pp.GENERIC_EVIDENCE["fall_height"]
    assert info["dropped"] == [["not_in_override", "slip_trip"]] and info["n_filled"] == 1 and info["header_found"]
    assert not info["header_conflict"]                                         # that flag is about the header deciding
    # an empty set is a decision too: no hazards, the body's scene note is kept
    line, info = pp.to_line(ID, raws["perfect"], RuntimeConfig(), laws, codes_override=[])
    assert line["status"] == "no_visible_hazard" and line["scene_evidence"] == NOTE and not info["fell_back"]
    # None means "not given": the header decides
    line, info = pp.to_line(ID, raws["contradiction"], RuntimeConfig(), laws, codes_override=None)
    assert codes_of(line) == ["other"] and info["code_source"] == "header"
    # with the rare codes switched on, every code of the eleven can be asked for
    for codes in subsets(ALL_CODES, 2):
        line, info = pp.to_line(ID, raws["perfect"], RARE, laws, codes_override=codes)
        assert set(codes_of(line)) == set(codes) and kit_problem(line) is None


def test_codes_override_accepted_shapes_and_limits(laws):
    raw = header.build_header(["slip_trip"]) + answer(["slip_trip"])

    def got(value, cfg=None):
        line, info = pp.to_line(ID, raw, cfg or RuntimeConfig(), laws, codes_override=value)
        assert kit_problem(line) is None
        return codes_of(line), info

    assert got(("other", "fall_height"))[0] == ["other", "fall_height"]
    assert got({"other", "fall_height"})[0] == ["fall_height", "other"]              # a set: official code order
    assert got(frozenset({"slip_trip"}))[0] == ["slip_trip"]
    assert got("other")[0] == ["other"]                                              # one code as a string
    assert got({"slip_trip": True, "other": False, "fall_height": True})[0] == ["slip_trip", "fall_height"]
    assert got({code: False for code in MAJOR_CODES})[0] == []
    assert got(["Slip-Trip ", "fire_thermal", "struck_crushed"])[0] == ["slip_trip", "fire_explosion", "struck_by_lifting"]
    assert got(["other", "other", "OTHER"])[0] == ["other"]
    # more than three: the first three in the given order stay
    codes, info = got(["other", "fire_explosion", "fall_height", "slip_trip", "electrical_energy"])
    assert codes == ["other", "fire_explosion", "fall_height"]
    assert info["dropped"] == [["over_max", "slip_trip"], ["over_max", "electrical_energy"], ["not_in_override", "slip_trip"]]
    assert got(["other", "fall_height", "slip_trip"], RuntimeConfig(max_hazards=1))[0] == ["other"]
    # unknown names are left out; rare codes only with the switch
    codes, info = got(["other", "모름", None, 3, "confined_space"])
    assert codes == ["other"] and info["rare_dropped"] == ["confined_space"]
    assert [reason for reason, _ in info["dropped"]] == ["unknown_code", "unknown_code", "unknown_code", "rare_code", "not_in_override"]
    assert got(["other", "confined_space"], RARE)[0] == ["other", "confined_space"]
    # shapes that are not a code set are ignored and flagged; the answer decides as if nothing was given
    for bad in ({"slip_trip": 0.91, "other": 0.2}, {"other": 1}, {"other": "Y"}, 3, 0.5, True, b"other", object(), iter(["other"])):
        codes, info = got(bad)
        assert codes == ["slip_trip"] and info["override_ignored"] and info["code_source"] == "header", bad


def test_finalize_with_codes_by_id(laws):
    a, b, c, d, e = ("a" * 32, "b" * 32, "c" * 32, "d" * 32, "e" * 32)
    raw = {
        a: header.build_header(["slip_trip"]) + answer(["slip_trip"]),       # override adds a code
        b: header.build_header(["slip_trip", "other"]) + answer(["slip_trip"]),   # header decides: fills one, conflict
        c: answer(["fall_height"]),                                          # body decides
        d: header.build_header(["other"]) + answer(["other"]),               # override empties it
        e: header.build_header(["fire_explosion"]) + answer(["fire_explosion"])[:30],   # header decides, body cut off
    }
    decided = {a: ["slip_trip", "fall_height"], d: [], c: None, "f" * 32: ["other"]}
    lines, summary = pp.finalize([a, b, c, d, e], raw, RuntimeConfig(), laws, decided)
    assert [codes_of(line) for line in lines] == [["slip_trip", "fall_height"], ["slip_trip", "other"], ["fall_height"], [],
                                                  ["fire_explosion"]]
    assert all(kit_problem(line) is None for line in lines)
    assert summary["n_override_used"] == 2 and summary["n_filled_from_override"] == 1
    assert summary["n_header_used"] == 2 and summary["n_filled_from_header"] == 2 and summary["n_header_body_conflict"] == 1
    assert summary["n_override_ignored"] == 0 and summary["n_items_dropped"] == {"not_in_override": 1}
    assert summary["parse"] == {"clean": 4, "repaired": 1} and summary["n_fell_back_to_no_visible"] == 0
    assert json.loads(json.dumps(summary)) == summary
    printed = pp.format_summary(summary)
    assert "Y/N 머리줄 2장 · 외부 지정 2장" in printed and "머리줄 2개, 외부 지정 1개" in printed
    assert "머리줄과 본문의 코드가 어긋난 사진 1장" in printed
    # no codes_by_id, and shapes that are not a mapping: every photo is decided by its own answer;
    # a shape that is not a mapping is a wiring mistake and counts every photo in n_override_ignored
    plain, plain_summary = pp.finalize([a, b, c, d, e], raw, RuntimeConfig(), laws)
    again, again_summary = pp.finalize([a, b, c, d, e], raw, RuntimeConfig(), laws, None)
    assert again == plain and again_summary == plain_summary
    for odd in ("not a mapping", 3, [a], [["slip_trip"]] * 5):
        again, again_summary = pp.finalize([a, b, c, d, e], raw, RuntimeConfig(), laws, odd)
        assert again == plain and again_summary == dict(plain_summary, n_override_ignored=5)
    assert [codes_of(line) for line in plain] == [["slip_trip"], ["slip_trip", "other"], ["fall_height"], ["other"], ["fire_explosion"]]
    assert plain_summary["n_override_used"] == 0 and plain_summary["n_header_used"] == 4
    # a wrongly wired mapping (probabilities instead of decisions) is counted, never applied
    lines, summary = pp.finalize([a, d], raw, RuntimeConfig(), laws, {a: {"slip_trip": 0.9}, d: {"other": 0.1}})
    assert [codes_of(line) for line in lines] == [["slip_trip"], ["other"]] and summary["n_override_ignored"] == 2


def test_override_over_the_whole_corpus_passes_the_organiser_script(corpus, laws, tmp_path):
    rng = random.Random(SEED + 7)
    decided = {c["id"]: rng.sample(MAJOR_CODES, rng.randint(0, 3)) for c in corpus}
    result = run(corpus, RuntimeConfig(), laws, tmp_path, decided)
    kit = kitcheck.run_kit_script(result["inp"], result["out"])
    assert (kit.valid, kit.total) == (200, 200) and kit.all_valid, kit.stdout
    for c in corpus:
        assert set(codes_of(result["by_id"][c["id"]])) == set(decided[c["id"]]), c["kind"]
    assert result["summary"]["n_override_used"] == 200 and result["summary"]["n_header_used"] == 0
    assert result["summary"]["n_selfcheck_failed"] == 0 and result["summary"]["n_internal_errors"] == 0


def test_runs_are_deterministic(corpus, laws, default_run, tmp_path):
    again = run(corpus, RuntimeConfig(), laws, tmp_path)
    assert again["path"].read_bytes() == default_run["path"].read_bytes() and again["summary"] == default_run["summary"]
