"""kw.convert with --format / --prompt: answer format v1h, the compressed prompt, fold columns, token statistics.

    .venv/bin/python -m pytest tests/test_convert_v1h.py -q
"""
import hashlib
import json
import re
import subprocess
import sys

import pytest

from kw import convert, kitcheck, paths
from kw.rt import codes as kwcodes
from kw.rt import header
from kw.rt import postprocess
from kw.rt.config import RuntimeConfig

needs_data = pytest.mark.skipif(not paths.TRAIN_JSONL.is_file(), reason="학습 데이터(kwater-train)가 없습니다")

FIRST_WAVE_KEYS = ["sample_id", "image", "user_text", "target", "codes", "fold", "prompt_version"]
RECORD_KEYS = FIRST_WAVE_KEYS + ["format", "fold_k3", "fold_k5"]
VARIANTS = [("c6", "v1"), ("c6", "v1c"), ("v1h", "v1"), ("v1h", "v1c")]
PROMPT_OF = {("c6", "v1"): "v1", ("c6", "v1c"): "v1c", ("v1h", "v1"): "v1_h", ("v1h", "v1c"): "v1c_h"}
DOC = paths.REPO / "docs" / "형식_v1h.md"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def image_id_of(sample_id):
    return hashlib.md5(("kwater-val-v1:" + sample_id).encode("utf-8")).hexdigest()       # contract C3


@pytest.fixture(scope="module")
def rows():
    return convert.load_rows()


@pytest.fixture(scope="module")
def tokenizer():
    if not (convert.TOKENIZER_DIR / "tokenizer.json").is_file():
        return None
    return convert.load_tokenizer()


@pytest.fixture(scope="module")
def built(tmp_path_factory, tokenizer):
    """Every format/prompt variant plus the first-wave layout, built once into temporary folders."""
    out = {}
    for variant in VARIANTS + [None]:
        folder = tmp_path_factory.mktemp("train_fmt_" + ("first_wave" if variant is None else "_".join(variant)))
        kwargs = {} if variant is None else {"fmt": variant[0], "prompt": variant[1]}
        stats = convert.build(folder, tokenizer=tokenizer, **kwargs)
        out[variant] = {"dir": folder, "stats": stats, "records": read_jsonl(folder / "train.jsonl")}
    return out


def token_counts(tokenizer, texts):
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]


# --------------------------------------------------------------------------- names and folders

def test_variant_names_and_folders():
    assert convert.variant_of() is None
    assert convert.variant_of("v1h") == ("v1h", "v1") and convert.variant_of(prompt="v1c") == ("c6", "v1c")
    for bad in (("v2", None), (None, "v9"), ("V1H", "v1c")):
        with pytest.raises(ValueError):
            convert.variant_of(*bad)
    assert convert.prompt_version() == "v1" and convert.prompt_version(True) == "v1_all11"         # first wave, unchanged
    for (fmt, prompt), name in PROMPT_OF.items():
        assert convert.prompt_version(False, fmt, prompt) == name
        assert convert.prompt_path(name).is_file()
    base = paths.DATA / "train_fmt"
    assert convert.default_out() == base / "v1" and convert.default_out(True) == base / "v1" / "all11"
    folders = {convert.default_out(False, fmt, prompt) for fmt, prompt in VARIANTS}
    assert folders == {base / "c6_v1", base / "c6_v1c", base / "v1h_v1", base / "v1h_v1c"}
    assert base / "v1" not in folders                                # the first-wave output is never overwritten


# --------------------------------------------------------------------------- records

@needs_data
@pytest.mark.parametrize("variant", VARIANTS)
def test_records_carry_format_and_both_fold_columns(built, variant):
    records = built[variant]["records"]
    first = built[None]["records"]
    k3 = json.loads(convert.FOLD_COLUMNS["fold_k3"].read_text(encoding="utf-8"))
    k5 = json.loads(convert.FOLD_COLUMNS["fold_k5"].read_text(encoding="utf-8"))
    assert (k3["n_folds"], k5["n_folds"]) == (3, 5)
    assert [r["sample_id"] for r in records] == [r["sample_id"] for r in first] and len(records) == 1044
    for record, old in zip(records, first):
        assert list(record) == RECORD_KEYS and list(old) == FIRST_WAVE_KEYS
        assert record["format"] == variant[0] and record["prompt_version"] == PROMPT_OF[variant]
        assert record["fold_k3"] == k3["fold_of"][record["sample_id"]] and record["fold_k3"] in (0, 1, 2)
        assert record["fold_k5"] == k5["fold_of"][record["sample_id"]] and record["fold_k5"] in (0, 1, 2, 3, 4)
        assert record["fold"] == old["fold"] == record["fold_k5"]    # the existing field keeps its meaning
        for key in ("sample_id", "image", "user_text", "codes"):
            assert record[key] == old[key]
        assert record["user_text"] == convert.USER_TEXT
    stats = built[variant]["stats"]
    assert stats["format"] == variant[0] and stats["prompt"] == variant[1] and stats["prompt_version"] == PROMPT_OF[variant]
    assert sum(stats["fold_columns"]["fold_k3"]["counts"].values()) == 1044 == sum(stats["fold_columns"]["fold_k5"]["counts"].values())
    assert sorted(stats["fold_columns"]["fold_k3"]["counts"]) == ["0", "1", "2"]
    assert stats["counts"] == built[None]["stats"]["counts"]
    for name in ("dropped.jsonl", "modified.jsonl"):                 # the same rows are left out and trimmed
        assert (built[variant]["dir"] / name).read_bytes() == (built[None]["dir"] / name).read_bytes()
    assert "format" not in built[None]["stats"] and "max_new_tokens" not in built[None]["stats"]


@needs_data
def test_targets_c6_is_the_first_wave_string_and_v1h_is_header_plus_c6(built):
    first = {r["sample_id"]: r for r in built[None]["records"]}
    for variant in VARIANTS:
        for record in built[variant]["records"]:
            plain = first[record["sample_id"]]["target"]
            if variant[0] == "c6":
                assert record["target"] == plain
                continue
            head = header.build_header(record["codes"])
            assert record["target"] == head + plain
            assert record["target"].count("\n") == 8 and head.count("\n") == 8
            assert [line.split(": ")[0] for line in head.splitlines()] == list(kwcodes.MAJOR_CODES)
            assert [line.split(": ")[0] for line in head.splitlines() if line.endswith(": Y")] == \
                [c for c in kwcodes.MAJOR_CODES if c in record["codes"]]
            decisions, rest = header.parse_header(record["target"])
            assert rest == plain and {c for c, yes in decisions.items() if yes} == set(record["codes"])
            assert json.loads(rest)["hazards"] == json.loads(plain)["hazards"]
    v1, v1c = built[("v1h", "v1")]["records"], built[("v1h", "v1c")]["records"]
    assert [r["target"] for r in v1] == [r["target"] for r in v1c]   # the prompt does not change the answer


@needs_data
def test_round_trip_of_every_v1h_row_through_postprocess(rows, built):
    """Acceptance: build target, to_line reproduces status, codes, texts and risk levels of the label."""
    by_id = {r["sample_id"]: r for r in rows}
    first = {r["sample_id"]: r for r in built[None]["records"]}
    cfg = RuntimeConfig()
    lines = []
    for record in built[("v1h", "v1c")]["records"]:
        label = by_id[record["sample_id"]]["target"]
        image_id = image_id_of(record["sample_id"])
        line, info = postprocess.to_line(image_id, record["target"], cfg)
        assert line["image_id"] == image_id and line["status"] == label["status"]
        assert list(line["hazards"]) == [c for c in label["hazards"] if c in kwcodes.MAJOR_CODES] == record["codes"]
        for code, item in line["hazards"].items():
            gold = label["hazards"][code]
            assert item["evidence"] == gold["evidence"] and item["prevention"] == gold["prevention"]
            assert item["risk_level"] == gold["risk_level"]
        if label["status"] == "no_visible_hazard":
            assert line["hazards"] == {} and line["scene_evidence"] == label["scene_evidence"]
        else:
            assert "scene_evidence" not in line
        assert info["code_source"] == "header" and info["header_found"] and info["parse"] == "clean"
        assert info["n_filled"] == 0 and not info["header_conflict"] and not info["dropped"]
        assert not info["n_text_replaced"] and not info["n_clipped"] and not info["selfcheck"] and not info["internal_error"]
        # the header changes nothing for a consistent answer: same line as from the JSON alone
        assert line == postprocess.to_line(image_id, first[record["sample_id"]]["target"], cfg)[0]
        lines.append(line)
    assert len(lines) == 1044
    ids = [line["image_id"] for line in lines]
    raw = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode("utf-8")
    checked = kitcheck.validate_bytes(ids, raw)
    assert checked.ok and checked.n_valid == 1044, list(checked.invalid.items())[:3]
    _, summary = postprocess.finalize(ids, {image_id_of(r["sample_id"]): r["target"] for r in built[("v1h", "v1c")]["records"]}, cfg)
    assert summary["n_header_used"] == 1044 and summary["n_filled_from_header"] == 0 and summary["n_header_body_conflict"] == 0
    assert summary["n_hazard"] == 729 and summary["n_no_visible"] == 315 and summary["n_parse_failed"] == 0


@needs_data
def test_eleven_line_header_round_trip_with_rare_codes(rows):
    """No 11-code prompt exists for v1h, but the targets themselves are well defined (D7 may need them)."""
    result = convert.convert(rows, include_rare_codes=True, fmt="v1h", prompt="v1")
    assert len(result["records"]) == 1045 and result["dropped"] == [] and result["modified"] == []
    cfg = RuntimeConfig(include_rare_codes=True)
    by_id = {r["sample_id"]: r for r in rows}
    seen = set()
    for record in result["records"]:
        assert record["prompt_version"] == "v1_h_all11" and record["target"].count("\n") == 11
        label = by_id[record["sample_id"]]["target"]
        line, info = postprocess.to_line(image_id_of(record["sample_id"]), record["target"], cfg)
        assert list(line["hazards"]) == list(label["hazards"]) and info["code_source"] == "header" and info["n_filled"] == 0
        for code, item in line["hazards"].items():
            assert item["evidence"] == label["hazards"][code]["evidence"] and item["risk_level"] == label["hazards"][code]["risk_level"]
        seen |= set(line["hazards"])
    assert seen == set(kwcodes.ALL_CODES)


@needs_data
def test_include_rare_with_a_new_format_is_refused_until_a_prompt_exists(tmp_path):
    assert not convert.prompt_path("v1c_h_all11").exists()
    with pytest.raises(ValueError, match="프롬프트 파일이 없습니다"):
        convert.build(tmp_path / "out", include_rare_codes=True, tokenizer=None, fmt="v1h", prompt="v1c")
    assert not (tmp_path / "out").exists()                           # nothing is written before the check
    proc = subprocess.run([sys.executable, "-X", "utf8", "-m", "kw.convert", "build", "--format", "v1h", "--prompt", "v1c",
                           "--include-rare", "--out", str(tmp_path / "cli")],
                          cwd=paths.REPO, capture_output=True, text=True, encoding="utf-8")
    assert proc.returncode == 2 and "프롬프트 파일이 없습니다" in proc.stderr and not (tmp_path / "cli").exists()


# --------------------------------------------------------------------------- folds

@needs_data
def test_fold_columns_missing_file_gives_null_and_incomplete_file_is_an_error(rows, tmp_path):
    good = tmp_path / "k2.json"
    good.write_text(json.dumps({"fold_of": {r["sample_id"]: i % 2 for i, r in enumerate(rows)}}), encoding="utf-8")
    stats = convert.build(tmp_path / "out", tokenizer=None, fmt="v1h", prompt="v1c",
                          fold_files={"fold_k2": good, "fold_later": tmp_path / "absent.json"})
    records = read_jsonl(tmp_path / "out" / "train.jsonl")
    assert list(records[0]) == FIRST_WAVE_KEYS + ["format", "fold_k2", "fold_later"]
    assert all(r["fold_later"] is None and r["fold_k2"] in (0, 1) for r in records)
    assert stats["fold_columns"]["fold_later"] == {"file": None, "sha256": None, "counts": None}
    assert sum(stats["fold_columns"]["fold_k2"]["counts"].values()) == len(records)
    assert stats["header"] is None and stats["max_new_tokens"] is None and stats["target_tokens"] is None   # no tokenizer
    bad = tmp_path / "short.json"
    bad.write_text(json.dumps({"fold_of": {rows[0]["sample_id"]: 0}}), encoding="utf-8")
    with pytest.raises(ValueError, match="fold_x"):
        convert.build(tmp_path / "out2", tokenizer=None, fmt="c6", prompt="v1c", fold_files={"fold_x": bad})


# --------------------------------------------------------------------------- token statistics

@needs_data
@pytest.mark.parametrize("variant", VARIANTS)
def test_token_statistics_and_recommended_max_new_tokens(built, tokenizer, variant):
    if tokenizer is None:
        pytest.skip("토크나이저 폴더(kwater-baseline/base_model)가 없습니다")
    b = built[variant]
    lengths = token_counts(tokenizer, [r["target"] for r in b["records"]])
    ordered = sorted(lengths)
    stats = b["stats"]["target_tokens"]["all"]
    assert stats["n"] == 1044 and stats["max"] == ordered[-1]
    assert stats["p50"] == ordered[522 - 1] and stats["p95"] == ordered[992 - 1]      # nearest rank: ceil(p * n)
    limit = b["stats"]["max_new_tokens"]
    assert limit == {"target_tokens_max": ordered[-1], "end_of_turn_tokens": 1, "margin": convert.MAX_NEW_TOKENS_MARGIN,
                     "recommended": ordered[-1] + 1 + convert.MAX_NEW_TOKENS_MARGIN}
    assert b["stats"]["tokenizer"]["system_prompt_tokens"] == token_counts(
        tokenizer, [convert.prompt_path(PROMPT_OF[variant]).read_text(encoding="utf-8")])[0]
    plain = token_counts(tokenizer, [r["target"] for r in built[None]["records"]])
    if variant[0] == "c6":
        assert lengths == plain and b["stats"]["header"] is None
        assert b["stats"]["target_tokens"] == built[None]["stats"]["target_tokens"]
    else:
        facts = b["stats"]["header"]
        assert [a - c for a, c in zip(lengths, plain)] == [facts["tokens"]] * 1044     # the header costs the same on every row
        assert facts == convert.header_facts(tokenizer)
        assert facts["lines"] == 8 and facts["tokens"] == 47 == sum(facts["tokens_per_line"].values())
        assert (facts["yes_token_id"], facts["no_token_id"]) == header.yn_token_ids(tokenizer) == (809, 451)
        assert facts["decision_steps"] == header.decision_steps(tokenizer)
        # every training target: the tokens at the decision steps spell the row's codes
        y_id = facts["yes_token_id"]
        for record, ids in zip(b["records"], tokenizer([r["target"] for r in b["records"]], add_special_tokens=False)["input_ids"]):
            assert [ids[step] == y_id for step in facts["decision_steps"]] == [c in record["codes"] for c in kwcodes.MAJOR_CODES]


@needs_data
def test_margin_is_a_parameter(tokenizer, tmp_path, built):
    if tokenizer is None:
        pytest.skip("토크나이저 폴더(kwater-baseline/base_model)가 없습니다")
    stats = convert.build(tmp_path, tokenizer=tokenizer, fmt="v1h", prompt="v1c", margin=10)
    longest = built[("v1h", "v1c")]["stats"]["max_new_tokens"]["target_tokens_max"]
    assert stats["max_new_tokens"] == {"target_tokens_max": longest, "end_of_turn_tokens": 1, "margin": 10, "recommended": longest + 11}
    assert (tmp_path / "train.jsonl").read_bytes() == (built[("v1h", "v1c")]["dir"] / "train.jsonl").read_bytes()


# --------------------------------------------------------------------------- determinism

@needs_data
@pytest.mark.parametrize("variant", VARIANTS)
def test_rebuild_is_byte_identical(built, tokenizer, tmp_path, variant):
    convert.build(tmp_path, tokenizer=tokenizer, fmt=variant[0], prompt=variant[1])
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(convert.OUTPUT_FILES)
    for name in convert.OUTPUT_FILES:
        assert (tmp_path / name).read_bytes() == (built[variant]["dir"] / name).read_bytes(), name


@needs_data
def test_cli_gives_the_same_bytes_in_a_fresh_process(built, tokenizer, tmp_path):
    proc = subprocess.run([sys.executable, "-X", "utf8", "-m", "kw.convert", "build", "--format", "v1h", "--prompt", "v1c",
                           "--out", str(tmp_path)], cwd=paths.REPO, capture_output=True, text=True, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    assert "정답 형식 v1h, 프롬프트 v1c_h" in proc.stdout and "fold_k3" in proc.stdout
    for name in convert.OUTPUT_FILES:
        if name == "stats.json" and tokenizer is None:
            continue
        assert (tmp_path / name).read_bytes() == (built[("v1h", "v1c")]["dir"] / name).read_bytes(), name
    if tokenizer is not None:
        limit = built[("v1h", "v1c")]["stats"]["max_new_tokens"]
        assert f"max_new_tokens 권장값: {limit['recommended']}" in proc.stdout and "머리줄 8줄 = 47토큰" in proc.stdout


# --------------------------------------------------------------------------- prompts

@pytest.mark.parametrize("version", ["v1c", "v1c_h", "v1_h"])
def test_new_prompts_list_the_official_codes_only(version):
    text = convert.prompt_path(version).read_text(encoding="utf-8")
    assert convert.prompt_codes(text) == list(kwcodes.MAJOR_CODES)
    assert "code는 다음 8종 중 하나다." in text
    for internal in kwcodes.BASELINE_ALIASES:
        assert internal not in text
    for rare in kwcodes.RARE_CODES:
        assert rare not in text
    assert text.endswith("다.\n") and not text.endswith("\n\n") and "\r" not in text and "\n\n" not in text
    assert all(line == line.strip() and line for line in text.splitlines())


def test_compressed_prompt_keeps_role_format_rubric_and_style():
    full = convert.prompt_path("v1").read_text(encoding="utf-8").splitlines()
    short = convert.prompt_path("v1c").read_text(encoding="utf-8").splitlines()
    assert len(short) < len(full) and sum(map(len, short)) < 0.5 * sum(map(len, full))
    assert "안전 점검" in short[0] and "단정하지 않는다" in short[0]                      # role
    assert short[1] == convert.JSON_ONLY                                               # output format
    skeleton = lambda lines: next(json.loads(line) for line in lines if line.startswith('{"scene_state"'))
    ours, theirs = skeleton(short), skeleton(full)
    assert list(ours) == list(theirs) == ["scene_state", "hazards", "scene_note"]
    assert list(ours["hazards"][0]) == list(theirs["hazards"][0]) == ["code", "evidence", "prevention", "likelihood_score", "severity_score"]
    assert ours["scene_state"] == theirs["scene_state"] == "hazard|no_visible_hazard"
    text = "\n".join(short)
    assert "1~3개" in text and "빈 배열" in text
    likelihood = next(line for line in short if line.startswith("likelihood_score:"))    # condensed rubric
    severity = next(line for line in short if line.startswith("severity_score:"))
    assert re.findall(r"(?<![0-9])([1-5]) ", likelihood) == list("12345") and re.findall(r"(?<![0-9])([1-4]) ", severity) == list("1234")
    assert "'~다.'" in short[-1] and "한국어" in short[-1]                                # style
    # the three codes the labels separate by "what moves" keep that rule (docs/other_정의_근거.md)
    rule = next(line for line in short if line.startswith("사람이 떨어지면"))
    assert all(code in rule for code in ("fall_height", "struck_by_lifting", "other"))
    other = next(line for line in short if line.startswith("- other:"))
    for word in ("비계", "굴착면", "장비", "불티", "철근"):                               # the label sub-types of `other`
        assert word in other


def test_header_prompts_are_their_base_prompt_with_the_header_rule():
    for name, base in convert.HEADER_PROMPTS.items():
        base_text = convert.prompt_path(base).read_text(encoding="utf-8")
        text = convert.prompt_path(name).read_text(encoding="utf-8")
        assert text == convert.header_prompt(base_text), f"{name}: python -m kw.convert prompts --write 로 다시 만드세요"
        base_lines, lines = base_text.splitlines(), text.splitlines()
        at = next(i for i, line in enumerate(base_lines) if line.startswith(convert.JSON_ONLY))
        assert len(lines) == len(base_lines) + 1
        assert lines[:at] == base_lines[:at] and lines[at + 2:] == base_lines[at + 1:]   # every other line is untouched
        assert lines[at] == "먼저 아래 code 8종을 순서대로 한 줄씩 `fall_height: N`처럼 적는다. 위험이 보이면 Y, 아니면 N이다."
        assert lines[at + 1].startswith(convert.JSON_AFTER_HEADER) and "Y인 code만" in lines[at + 1]
        assert convert.JSON_ONLY not in text and "하나만 출력" not in text
        assert lines[at + 2].startswith('{"scene_state"')                            # the rule sits right above the JSON shape
    eleven = convert.header_prompt(convert.prompt_path("v1_all11").read_text(encoding="utf-8"))
    assert "code 11종을 순서대로" in eleven
    with pytest.raises(ValueError):
        convert.header_prompt("형식 문장이 없는 프롬프트다.\n- fall_height: 정의다.\n")
    with pytest.raises(ValueError):
        convert.header_prompt(convert.JSON_ONLY + "\ncode 목록이 없다.\n")


def test_prompt_token_counts(tokenizer):
    if tokenizer is None:
        pytest.skip("토크나이저 폴더(kwater-baseline/base_model)가 없습니다")
    counts = convert.prompt_token_counts(tokenizer)
    assert set(counts) >= {"v1", "v1_all11", "v1_h", "v1c", "v1c_h"}
    for name, row in counts.items():
        text = convert.prompt_path(name).read_text(encoding="utf-8")
        assert row == {"tokens": token_counts(tokenizer, [text])[0], "chars": len(text), "lines": len(text.splitlines())}
    assert counts["v1c"]["tokens"] <= 650                              # the target of the compression
    assert counts["v1c_h"]["tokens"] <= 700                            # research 10: at most 700 keeps 1,024-token photos affordable
    assert counts["v1c"]["tokens"] < 0.5 * counts["v1"]["tokens"]
    assert 0 < counts["v1c_h"]["tokens"] - counts["v1c"]["tokens"] == counts["v1_h"]["tokens"] - counts["v1"]["tokens"]


# --------------------------------------------------------------------------- the write-up

@needs_data
def test_document_states_the_measured_numbers(built, tokenizer):
    if tokenizer is None:
        pytest.skip("토크나이저 폴더(kwater-baseline/base_model)가 없습니다")
    doc = DOC.read_text(encoding="utf-8")
    counts = convert.prompt_token_counts(tokenizer)
    for name in ("v1", "v1_all11", "v1_h", "v1c", "v1c_h"):
        assert f"| `system_prompt_{name}.txt` | {counts[name]['tokens']:,} |" in doc, name
    for include_rare in (False, True):
        facts = convert.header_facts(tokenizer, include_rare)
        assert f"| {facts['lines']}줄 | {facts['tokens']} | {', '.join(map(str, facts['decision_steps']))} |" in doc
    assert "809" in doc and "451" in doc and "37694" in doc
    for fmt in ("c6", "v1h"):
        stats = built[(fmt, "v1c")]["stats"]
        tokens, limit = stats["target_tokens"]["all"], stats["max_new_tokens"]
        assert f"| {fmt} | {tokens['p50']} | {tokens['p95']} | {tokens['max']} | {limit['recommended']} |" in doc, fmt
        for key, group in stats["target_tokens"]["by_n_hazards"].items():
            assert f"{group['p50']} / {group['p95']} / {group['max']}" in doc, (fmt, key)
    assert f"여유 {convert.MAX_NEW_TOKENS_MARGIN}" in doc
