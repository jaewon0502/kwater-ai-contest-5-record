"""kw.rt.header: the Y/N header of answer format v1h (CONTRACTS C9).

The token facts are checked against the real tokenizer of the base model (tokenizer files only,
local_files_only): " Y" and " N" are single tokens, every header line has the same token count for
Y and for N, and decision_steps points at the Y/N token for every Y/N pattern.

    .venv/bin/python -m pytest tests/test_header.py -q
"""
import ast
import itertools
import json
import random
import subprocess
import sys

import pytest

from kw import paths
from kw.rt import header
from kw.rt.codes import ALL_CODES, MAJOR_CODES, RARE_CODES
from kw.rt.config import RuntimeConfig

TOKENIZER_DIR = paths.BASELINE_DIR / "base_model"
RARE = RuntimeConfig(include_rare_codes=True)
BODY = '{"scene_state":"hazard","hazards":[{"code":"slip_trip","evidence":"바닥에 케이블이 있다.","prevention":"정리한다."}],"scene_note":"전경이다."}'
SEED = 20261127


@pytest.fixture(scope="module")
def tokenizer():
    if not (TOKENIZER_DIR / "tokenizer.json").is_file():
        pytest.skip("토크나이저 폴더(kwater-baseline/base_model)가 없습니다")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), local_files_only=True)


def ids(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def patterns(codes):
    """Every subset of codes, as tuples in code order (256 for the 8 major codes)."""
    for flags in itertools.product((False, True), repeat=len(codes)):
        yield tuple(code for code, flag in zip(codes, flags) if flag)


# --------------------------------------------------------------------------- text

def test_header_codes_follow_the_config():
    assert header.header_codes() == header.header_codes(None) == header.header_codes(RuntimeConfig()) == MAJOR_CODES
    assert header.header_codes(RARE) == header.header_codes({"include_rare_codes": True}) == ALL_CODES
    assert len(MAJOR_CODES) == 8 and len(ALL_CODES) == 11


def test_build_header_is_the_contract_text():
    assert header.build_header(["slip_trip"]) == (
        "fall_height: N\nslip_trip: Y\ncaught_in_machine: N\nstruck_by_lifting: N\n"
        "electrical_energy: N\nfire_explosion: N\nchemical_exposure: N\nother: N\n")
    assert header.build_header([]) == "".join(f"{code}: N\n" for code in MAJOR_CODES)
    assert header.build_header(MAJOR_CODES) == "".join(f"{code}: Y\n" for code in MAJOR_CODES)
    assert header.build_header({"other", "fall_height"}) == header.build_header(("fall_height", "other"))   # order is fixed
    eleven = header.build_header(["confined_space", "other"], RARE)
    assert eleven.splitlines() == [f"{code}: {'Y' if code in ('confined_space', 'other') else 'N'}" for code in ALL_CODES]
    for text in (header.build_header(["other"]), eleven):
        assert text.endswith("\n") and "\n\n" not in text and "{" not in text and "\r" not in text
        assert all(line.split(": ")[1] in ("Y", "N") for line in text.splitlines())      # exactly one space


@pytest.mark.parametrize("bad", [["confined_space"], ["slip_trip", "thermal_weather"], ["collision_contact"], ["Slip_Trip"],
                                 "slip_trip", b"slip_trip", [None]])
def test_build_header_refuses_codes_without_a_line(bad):
    with pytest.raises(ValueError):
        header.build_header(bad)


def test_parse_reads_back_every_pattern():
    for cfg, codes in ((None, MAJOR_CODES), (RARE, ALL_CODES)):
        everything = list(patterns(codes))
        assert len(everything) == 2 ** len(codes)
        for positive in everything:
            text = header.build_header(positive, cfg)
            decisions, rest = header.parse_header(text + BODY, cfg)
            assert list(decisions) == list(codes)                              # header order
            assert tuple(code for code, yes in decisions.items() if yes) == positive
            assert all(type(value) is bool for value in decisions.values())
            assert rest == BODY
            assert header.parse_header(text, cfg) == (decisions, "")           # header only


def test_parse_gives_none_when_a_line_is_missing():
    full = header.build_header(["slip_trip", "other"])
    lines = full.splitlines(keepends=True)
    for missing in range(len(lines)):
        text = "".join(lines[:missing] + lines[missing + 1:]) + BODY
        assert header.parse_header(text) == (None, text)                       # incomplete: the text comes back unchanged
    for text in (BODY, "", "   ", "분석 결과입니다.", "slip_trip", "slip_trip: maybe\n" * 8):
        assert header.parse_header(text) == (None, text)
    # eleven lines are needed when the rare codes are switched on; eight are not enough
    assert header.parse_header(full + BODY, RARE) == (None, full + BODY)
    # an eleven-line header under the default config: the three rare lines are skipped
    decisions, rest = header.parse_header(header.build_header(["confined_space", "other"], RARE) + BODY)
    assert list(decisions) == list(MAJOR_CODES) and [c for c, yes in decisions.items() if yes] == ["other"] and rest == BODY
    for odd in (None, 3, b"other: N", ["other: N"], {"other": "N"}):
        assert header.parse_header(odd) == (None, odd)


def test_parse_is_forgiving_about_how_the_lines_are_written():
    want = {code: code in ("slip_trip", "other") for code in MAJOR_CODES}
    clean = header.build_header(["slip_trip", "other"])
    lines = clean.splitlines()
    variants = {
        "wrong order": "\n".join(reversed(lines)) + "\n",
        "lower case": clean.lower(),
        "upper case": clean.upper(),
        "no space": clean.replace(": ", ":"),
        "equals": clean.replace(": ", " = "),
        "yes/no": clean.replace(": Y", ": Yes").replace(": N", ": no"),
        "bullets and quotes": "".join(f'- "{line.split(": ")[0]}": "{line.split(": ")[1]}",\n' for line in lines),
        "bold": "".join(f"**{line.split(': ')[0]}**: {line.split(': ')[1]}\n" for line in lines),
        "blank lines": clean.replace("\n", "\n\n"),
        "windows newlines": clean.replace("\n", "\r\n"),
        "one line": clean.replace("\n", " "),
        "prose around": "판정 결과는 다음과 같습니다.\n" + clean + "이상입니다.\n",
        "prose between": "".join(line + "\n(확인함)\n" for line in lines),
        "fenced": "```\n" + clean + "```\n",
        "repeated": clean + header.build_header([]),                           # the first answer of a code stays
        "rare lines too": header.build_header(["slip_trip", "other", "thermal_weather"], RARE),
        "full-width colon": clean.replace(": ", "： "),
    }
    for name, text in variants.items():
        decisions, rest = header.parse_header(text + BODY)
        assert decisions == want, name
        assert rest.endswith(BODY) and rest.count("{") == BODY.count("{"), name
    # the body directly after the last answer, with no newline in between
    assert header.parse_header(clean.rstrip("\n") + BODY) == (want, BODY)
    # words that merely contain a code name, or answers that are not Y/N, are not header lines
    for broken in (clean.replace("other: Y", "another: Y"), clean.replace("other: Y", "other: None"),
                   clean.replace("other: Y", "other_code: Y"), clean.replace("other: Y", "other: 1")):
        assert header.parse_header(broken + BODY)[0] is None, broken


def test_only_text_before_the_first_brace_is_header():
    clean = header.build_header(["other"])
    assert header.parse_header(BODY + "\n" + clean) == (None, BODY + "\n" + clean)          # header after the body
    text = "참고 {메모}\n" + clean + BODY
    assert header.parse_header(text) == (None, text)
    keyed = json.dumps({code: "N" for code in MAJOR_CODES})                                   # a JSON object is not a header
    assert header.parse_header(keyed) == (None, keyed)


# --------------------------------------------------------------------------- tokens

def test_y_and_n_are_single_tokens(tokenizer):
    y_id, n_id = header.yn_token_ids(tokenizer)
    assert ids(tokenizer, " Y") == [y_id] and ids(tokenizer, " N") == [n_id]
    assert (y_id, n_id) == (809, 451)                              # research 12, confirmed here with tokenizers 0.22.1
    assert tokenizer.convert_ids_to_tokens([y_id, n_id]) == ["ĠY", "ĠN"]
    assert tokenizer.decode([y_id]) == " Y" and tokenizer.decode([n_id]) == " N"
    # why the space is mandatory: without it N merges with the colon and Y does not
    assert len(ids(tokenizer, "fall_height:N")) + 1 == len(ids(tokenizer, "fall_height:Y"))
    assert ids(tokenizer, ":N") == [37694] and ids(tokenizer, ":Y") == [25, 56]


@pytest.mark.parametrize("cfg,codes,total", [(None, MAJOR_CODES, 47), (RARE, ALL_CODES, 66)])
def test_every_line_has_the_same_token_count_for_y_and_n(tokenizer, cfg, codes, total):
    y_id, n_id = header.yn_token_ids(tokenizer)
    newline = ids(tokenizer, "\n")
    assert len(newline) == 1
    lengths = []
    for code in codes:
        yes, no = ids(tokenizer, f"{code}: Y\n"), ids(tokenizer, f"{code}: N\n")
        assert len(yes) == len(no)
        assert yes[:-2] == no[:-2] and yes[-2:] == [y_id] + newline and no[-2:] == [n_id] + newline
        lengths.append(len(no))
    assert sum(lengths) == total == header.header_token_count(tokenizer, cfg)
    steps = header.decision_steps(tokenizer, cfg)
    assert steps == [sum(lengths[:k + 1]) - 2 for k in range(len(codes))]
    if cfg is None:
        assert steps == [3, 9, 15, 23, 29, 35, 41, 45]


def test_decision_steps_hold_for_all_256_patterns(tokenizer):
    y_id, n_id = header.yn_token_ids(tokenizer)
    steps = header.decision_steps(tokenizer)
    frame = ids(tokenizer, header.build_header([]))
    seen = 0
    for positive in patterns(MAJOR_CODES):
        tokens = ids(tokenizer, header.build_header(positive))
        assert len(tokens) == len(frame) == 47
        for code, step in zip(MAJOR_CODES, steps):
            assert tokens[step] == (y_id if code in positive else n_id)
        assert [t for k, t in enumerate(tokens) if k not in steps] == [t for k, t in enumerate(frame) if k not in steps]
        # the JSON object that follows does not change the header tokens
        assert ids(tokenizer, header.build_header(positive) + BODY)[:47] == tokens
        seen += 1
    assert seen == 256


def test_decision_steps_hold_for_eleven_codes(tokenizer):
    y_id, n_id = header.yn_token_ids(tokenizer)
    steps = header.decision_steps(tokenizer, RARE)
    assert len(steps) == 11 and steps == sorted(set(steps))
    rng = random.Random(SEED)
    sample = [(), ALL_CODES] + [tuple(c for c in ALL_CODES if rng.random() < 0.4) for _ in range(300)]
    for positive in sample:
        tokens = ids(tokenizer, header.build_header(positive, RARE) + BODY)
        assert [tokens[step] == y_id for step in steps] == [code in positive for code in ALL_CODES]
        assert all(tokens[step] in (y_id, n_id) for step in steps)
    assert len({tuple(p) for p in sample}) > 250


def test_steps_count_from_the_first_generated_token(tokenizer):
    """Inside the chat template the answer starts right after the generation prompt, and its tokens
    are the tokens of the answer alone, so a step is an index into the generated tokens."""
    messages = [{"role": "system", "content": "시스템 프롬프트이다."}, {"role": "user", "content": "이 현장사진을 평가한다."}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert prompt.endswith("<|im_start|>assistant\n")
    prompt_ids = ids(tokenizer, prompt)
    y_id, n_id = header.yn_token_ids(tokenizer)
    steps = header.decision_steps(tokenizer)
    for positive in ((), ("slip_trip",), ("fall_height", "other"), MAJOR_CODES):
        answer = header.build_header(positive) + BODY
        full = ids(tokenizer, prompt + answer + "<|im_end|>")
        assert full[:len(prompt_ids)] == prompt_ids
        generated = full[len(prompt_ids):]
        assert generated[:-1] == ids(tokenizer, answer) and generated[-1] == tokenizer.convert_tokens_to_ids("<|im_end|>")
        assert [generated[step] == y_id for step in steps] == [code in positive for code in MAJOR_CODES]


class FakeTokenizer:
    """Whitespace tokenizer with a switchable flaw."""

    def __init__(self, flaw=""):
        self.flaw = flaw

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        out = []
        for line in text.splitlines(keepends=True):
            code, _, answer = line.partition(":")
            out.append(hash(code) % 1000 + 100)
            out.append(1)                                          # ":"
            answer = answer.strip()
            if self.flaw == "split_yes" and answer == "Y":
                out += [7, 8]
            elif self.flaw == "same" or answer == "N":
                out.append(3)
            elif answer == "Y":
                out.append(2)
            if line.endswith("\n"):
                out.append(9)
        if not text.strip(":\n ").replace("Y", "").replace("N", ""):   # " Y" / " N" alone
            return [8, 7] if self.flaw == "split_yes" and "Y" in text else [3] if (self.flaw == "same" or "N" in text) else [2]
        return out


def test_layout_checks_refuse_a_tokenizer_that_does_not_fit():
    good = FakeTokenizer()
    assert header.yn_token_ids(good) == (2, 3)
    assert header.decision_steps(good) == [2 + 4 * k for k in range(8)] and header.header_token_count(good) == 32
    with pytest.raises(ValueError):
        header.yn_token_ids(FakeTokenizer("split_yes"))            # " Y" is two tokens
    with pytest.raises(ValueError):
        header.yn_token_ids(FakeTokenizer("same"))                 # Y and N cannot be told apart
    with pytest.raises(ValueError):
        header.decision_steps(FakeTokenizer("split_yes"))

    class Uneven(FakeTokenizer):                                   # a line whose Y form is one token longer
        def encode(self, text, add_special_tokens=False):
            out = super().encode(text, add_special_tokens)
            return out + [5] * text.count("slip_trip: Y") if "slip_trip" in text else out

    with pytest.raises(ValueError):
        header.decision_steps(Uneven())

    class Encoding:                                                # the tokenizers library returns an object with .ids
        def __init__(self, values):
            self.ids = values

    class Raw(FakeTokenizer):
        def encode(self, text, add_special_tokens=False):
            return Encoding(super().encode(text, add_special_tokens))

    assert header.yn_token_ids(Raw()) == (2, 3) and header.decision_steps(Raw()) == header.decision_steps(good)


# --------------------------------------------------------------------------- runtime rules

def test_importing_the_header_module_pulls_in_only_the_runtime_package():
    code = r'''
import json, sys
before = set(sys.modules)
import kw.rt.header
print(json.dumps({"imported": sorted(set(sys.modules) - before), "stdlib": sorted(sys.stdlib_module_names)}))
'''
    out = subprocess.run([sys.executable, "-c", code], cwd=paths.REPO, capture_output=True, text=True, check=True).stdout
    seen = json.loads(out)
    tops = {name.split(".")[0] for name in seen["imported"]}
    assert tops - set(seen["stdlib"]) == {"kw"}                    # no third-party package, not even a tokenizer library
    assert sorted(name for name in seen["imported"] if name.split(".")[0] == "kw") == [
        "kw", "kw.rt", "kw.rt.codes", "kw.rt.config", "kw.rt.header", "kw.rt.laws", "kw.rt.postprocess", "kw.rt.risk"]
    tree = ast.parse((paths.REPO / "kw" / "rt" / "header.py").read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            found |= {f"{node.module}.{alias.name}" for alias in node.names}
    assert found == {"math", "kw.rt.postprocess", "kw.rt.codes.active_codes"}   # math: stdlib log-odds for rank="margin"
    source = (paths.REPO / "kw" / "rt" / "header.py").read_text(encoding="utf-8")
    for word in ("open(", "urllib", "requests", "socket", "os.environ", "subprocess"):
        assert word not in source


def test_rare_codes_are_exactly_the_three_extra_lines():
    eight, eleven = header.build_header([]), header.build_header([], RARE)
    extra = [line.split(":")[0] for line in eleven.splitlines() if line + "\n" not in eight]
    assert sorted(extra) == sorted(RARE_CODES)
