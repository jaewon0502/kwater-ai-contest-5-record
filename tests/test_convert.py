"""kw.convert: every training row is converted or listed as dropped, and every target reads back as its label.

    .venv/bin/python -m pytest tests/test_convert.py -q
"""
import copy
import hashlib
import json
import re
import subprocess
import sys

import pytest

from kw import convert, kitcheck, paths
from kw.rt import codes as kwcodes
from kw.rt.config import RuntimeConfig
from kw.rt.risk import build_risk_level

needs_data = pytest.mark.skipif(not paths.TRAIN_JSONL.is_file(), reason="학습 데이터(kwater-train)가 없습니다")
needs_baseline = pytest.mark.skipif(not (paths.BASELINE_DIR / "system_prompt.txt").is_file(),
                                    reason="베이스라인 폴더(kwater-baseline)가 없습니다")

TOP_KEYS = ["scene_state", "hazards", "scene_note"]                       # baseline risk_schema.FIELDS
HAZARD_KEYS = ["code", "evidence", "prevention", "likelihood_score", "severity_score"]
RECORD_KEYS = ["sample_id", "image", "user_text", "target", "codes", "fold", "prompt_version"]
VARIANTS = {"major8": False, "all11": True}                               # name -> include_rare_codes


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def image_id_of(sample_id):
    return hashlib.md5(("kwater-val-v1:" + sample_id).encode("utf-8")).hexdigest()   # contract C3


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
    """Both variants built once into temporary folders (the real data/ folder is not touched)."""
    out = {}
    for name, include_rare in VARIANTS.items():
        folder = tmp_path_factory.mktemp(f"train_fmt_{name}")
        stats = convert.build(folder, include_rare_codes=include_rare, tokenizer=tokenizer)
        out[name] = {
            "dir": folder, "stats": stats, "include_rare": include_rare,
            "records": read_jsonl(folder / "train.jsonl"),
            "dropped": read_jsonl(folder / "dropped.jsonl"),
            "modified": read_jsonl(folder / "modified.jsonl"),
        }
    return out


# --------------------------------------------------------------------------- counts

@needs_data
def test_default_run_accounts_for_every_row(rows, built):
    """Expected numbers are derived here from the labels, independently of kw.convert."""
    rare = set(kwcodes.RARE_CODES)
    all_ids = [r["sample_id"] for r in rows]
    assert len(all_ids) == len(set(all_ids)) == 1045            # size of the distributed training set
    expect_dropped = [r["sample_id"] for r in rows
                      if r["target"]["status"] == "hazard" and set(r["target"]["hazards"]) <= rare]
    expect_modified = [r["sample_id"] for r in rows
                       if set(r["target"]["hazards"]) & rare and set(r["target"]["hazards"]) - rare]
    expect_items = sum(len(set(r["target"]["hazards"]) - rare) for r in rows)

    b = built["major8"]
    converted = [r["sample_id"] for r in b["records"]]
    dropped = [d["sample_id"] for d in b["dropped"]]
    assert dropped == expect_dropped and len(dropped) >= 1
    assert [m["sample_id"] for m in b["modified"]] == expect_modified
    assert not set(converted) & set(dropped)
    assert sorted(converted + dropped) == sorted(all_ids)       # every row is in exactly one of the two lists
    assert converted == [i for i in all_ids if i not in set(dropped)]   # source order is kept
    for d in b["dropped"]:
        assert d["reason"] == convert.DROP_ALL_RARE
        assert d["removed_codes"] and set(d["removed_codes"]) <= rare
    for m in b["modified"]:
        assert m["removed_codes"] and set(m["removed_codes"]) <= rare
        assert m["kept_codes"] and not set(m["kept_codes"]) & rare
    counts = b["stats"]["counts"]
    assert counts == {
        "source_rows": len(rows), "converted": len(rows) - len(expect_dropped), "dropped": len(expect_dropped),
        "modified": len(expect_modified), "hazard_items": expect_items,
        "converted_hazard": sum(r["target"]["status"] == "hazard" for r in rows) - len(expect_dropped),
        "converted_no_visible_hazard": sum(r["target"]["status"] == "no_visible_hazard" for r in rows),
        "rare_items_removed": sum(len(set(r["target"]["hazards"]) & rare) for r in rows),
    }
    assert b["stats"]["drop_reasons"] == {convert.DROP_ALL_RARE: len(expect_dropped)}


@needs_data
def test_no_dropped_row_became_no_visible_hazard(rows, built):
    by_id = {r["sample_id"]: r for r in rows}
    b = built["major8"]
    for record in b["records"]:
        assert json.loads(record["target"])["scene_state"] == by_id[record["sample_id"]]["target"]["status"]
    n_clear = sum(json.loads(r["target"])["scene_state"] == "no_visible_hazard" for r in b["records"])
    assert n_clear == sum(r["target"]["status"] == "no_visible_hazard" for r in rows)
    for d in b["dropped"]:
        assert by_id[d["sample_id"]]["target"]["status"] == "hazard"


@needs_data
def test_include_rare_converts_all_rows(rows, built):
    b = built["all11"]
    assert [r["sample_id"] for r in b["records"]] == [r["sample_id"] for r in rows]
    assert b["dropped"] == [] and b["modified"] == []
    assert b["stats"]["counts"]["converted"] == len(rows) == 1045
    seen = {code for r in b["records"] for code in r["codes"]}
    assert seen == set(kwcodes.ALL_CODES)
    assert {r["prompt_version"] for r in b["records"]} == {"v1_all11"}


# --------------------------------------------------------------------------- format

@needs_data
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_record_and_target_format(built, variant):
    b = built[variant]
    active = set(kwcodes.active_codes(b["include_rare"]))
    internal = set(kwcodes.BASELINE_ALIASES)
    for record in b["records"]:
        assert list(record) == RECORD_KEYS
        assert record["user_text"] == convert.USER_TEXT
        assert record["prompt_version"] == convert.prompt_version(b["include_rare"])
        assert (paths.TRAIN_DIR / record["image"]).is_file()
        target = record["target"]
        obj = json.loads(target)
        assert list(obj) == TOP_KEYS
        assert target == json.dumps(obj, ensure_ascii=False, separators=(",", ":"))   # compact, one line
        assert "\n" not in target
        assert [h["code"] for h in obj["hazards"]] == record["codes"]
        assert len(record["codes"]) == len(set(record["codes"])) <= 3
        assert (obj["scene_state"] == "hazard") == bool(obj["hazards"])
        for hazard in obj["hazards"]:
            assert list(hazard) == HAZARD_KEYS
            assert hazard["code"] in active                      # official name, in the active set
            assert hazard["code"] not in internal                # never a baseline-internal name
            assert type(hazard["likelihood_score"]) is int and type(hazard["severity_score"]) is int
    text = (b["dir"] / "train.jsonl").read_text(encoding="utf-8")
    for name in internal:
        assert name not in text


@needs_data
@needs_baseline
def test_target_equals_the_baseline_training_string_with_official_names(rows, built):
    """Run the organiser's own prepare_dataset.convert + risk_schema.target_only (in a separate,
    isolated process that writes no bytecode) and compare its answer strings with ours."""
    script = (
        "import json, sys\n"
        "root = sys.argv[1]\n"
        "sys.path[:0] = [root, root + '/scripts']\n"
        "import prepare_dataset, risk_schema\n"
        "for line in open(sys.argv[2], encoding='utf-8'):\n"
        "    if not line.strip():\n"
        "        continue\n"
        "    item = prepare_dataset.convert(json.loads(line))\n"
        "    if item is not None:\n"
        "        answer = json.dumps(risk_schema.target_only(item['target']), ensure_ascii=False, separators=(',', ':'))\n"
        "        print(json.dumps({'sample_id': item['sample_id'], 'answer': answer}, ensure_ascii=False))\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", script,
                           str(paths.BASELINE_DIR), str(paths.TRAIN_JSONL)],
                          capture_output=True, text=True, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    baseline = {}
    for line in proc.stdout.splitlines():
        item = json.loads(line)
        # internal names -> official names, only where they are the value of "code"
        baseline[item["sample_id"]] = re.sub(
            r'"code":"([a-z_]+)"', lambda m: f'"code":"{kwcodes.canonical(m[1])}"', item["answer"])
    ours = {r["sample_id"]: r["target"] for r in built["major8"]["records"]}
    assert set(baseline) == set(ours)                            # the baseline skips the same row(s)
    by_id = {r["sample_id"]: r for r in rows}
    n_scene_differs = 0
    for sample_id, target in ours.items():
        label = by_id[sample_id]["target"]
        if target == baseline[sample_id]:
            continue
        # The one deliberate difference: a no_visible_hazard target carries the label's
        # scene_evidence, the baseline carries notes.scene_note.
        assert label["status"] == "no_visible_hazard"
        mine, theirs = json.loads(target), json.loads(baseline[sample_id])
        assert mine["scene_note"] == label["scene_evidence"] != theirs["scene_note"]
        assert {**mine, "scene_note": ""} == {**theirs, "scene_note": ""}
        n_scene_differs += 1
    assert n_scene_differs == built["major8"]["stats"]["scene_note_differs_from_notes"]
    assert n_scene_differs == sum(r["target"].get("scene_evidence") not in (None, r["notes"]["scene_note"]) for r in rows)


# --------------------------------------------------------------------------- round trips

@needs_data
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_round_trip_to_label(rows, built, variant):
    b = built[variant]
    active = kwcodes.active_codes(b["include_rare"])
    by_id = {r["sample_id"]: r for r in rows}
    for record in b["records"]:
        row = by_id[record["sample_id"]]
        label = row["target"]
        obj = json.loads(record["target"])
        assert obj["scene_state"] == label["status"]
        assert [h["code"] for h in obj["hazards"]] == [c for c in label["hazards"] if c in active]
        for hazard in obj["hazards"]:
            gold = label["hazards"][hazard["code"]]
            assert hazard["evidence"] == gold["evidence"]
            assert hazard["prevention"] == gold["prevention"]
            assert hazard["likelihood_score"] == gold["risk_level"]["likelihood"]["score"]
            assert hazard["severity_score"] == gold["risk_level"]["severity"]["score"]
            assert build_risk_level(hazard["likelihood_score"], hazard["severity_score"]) == gold["risk_level"]
        if label["status"] == "no_visible_hazard":
            assert obj["scene_note"] == label["scene_evidence"]
        else:
            assert obj["scene_note"] == row["notes"]["scene_note"]
    if b["include_rare"]:                                         # nothing at all is lost with all 11 codes
        for record in b["records"]:
            assert record["codes"] == list(by_id[record["sample_id"]]["target"]["hazards"])


@needs_data
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_round_trip_through_postprocess(rows, built, variant, tmp_path):
    """Contract C7: to_line(image_id, target, cfg) must give back the label's codes, texts and risk levels."""
    postprocess = pytest.importorskip("kw.rt.postprocess", reason="kw.rt.postprocess 가 아직 없습니다 (통합 때 실행)")
    b = built[variant]
    cfg = RuntimeConfig(include_rare_codes=b["include_rare"])
    active = kwcodes.active_codes(b["include_rare"])
    by_id = {r["sample_id"]: r for r in rows}
    lines = []
    for record in b["records"]:
        label = by_id[record["sample_id"]]["target"]
        image_id = image_id_of(record["sample_id"])
        line, _info = postprocess.to_line(image_id, record["target"], cfg)
        assert line["image_id"] == image_id
        assert line["status"] == label["status"]
        assert set(line["hazards"]) == {c for c in label["hazards"] if c in active}
        for code, item in line["hazards"].items():
            gold = label["hazards"][code]
            assert item["evidence"] == gold["evidence"]
            assert item["prevention"] == gold["prevention"]
            assert item["risk_level"] == gold["risk_level"]
        if label["status"] == "no_visible_hazard":
            assert line["hazards"] == {} and line["scene_evidence"] == label["scene_evidence"]
        else:
            assert "scene_evidence" not in line
        parsed_line, _ = postprocess.to_line(image_id, json.loads(record["target"]), cfg)   # dict input, same result
        assert parsed_line == line
        lines.append(line)
    ids = [line["image_id"] for line in lines]
    raw = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode("utf-8")
    checked = kitcheck.validate_bytes(ids, raw)
    assert checked.ok, list(checked.invalid.items())[:3]


# --------------------------------------------------------------------------- determinism

@needs_data
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_rebuild_is_byte_identical(built, tokenizer, tmp_path, variant):
    b = built[variant]
    convert.build(tmp_path, include_rare_codes=b["include_rare"], tokenizer=tokenizer)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(convert.OUTPUT_FILES)
    for name in convert.OUTPUT_FILES:
        assert (tmp_path / name).read_bytes() == (b["dir"] / name).read_bytes(), name


@needs_data
def test_cli_gives_the_same_bytes_in_a_fresh_process(built, tokenizer, tmp_path):
    proc = subprocess.run([sys.executable, "-X", "utf8", "-m", "kw.convert", "build", "--out", str(tmp_path)],
                          cwd=paths.REPO, capture_output=True, text=True, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    assert "변환" in proc.stdout
    for name in convert.OUTPUT_FILES:
        if name == "stats.json" and tokenizer is None:
            continue
        assert (tmp_path / name).read_bytes() == (built["major8"]["dir"] / name).read_bytes(), name


# --------------------------------------------------------------------------- folds

@needs_data
def test_fold_comes_from_the_split_file(rows, built, tmp_path):
    real = convert.load_folds()
    for b in built.values():
        if real is None:
            assert all(r["fold"] is None for r in b["records"]) and b["stats"]["fold_counts"] is None
        else:
            assert all(r["fold"] == real[r["sample_id"]] for r in b["records"])
    fold_of = {r["sample_id"]: i % 5 for i, r in enumerate(rows)}
    folds_file = tmp_path / "folds.json"
    folds_file.write_text(json.dumps({"version": "v1", "seed": 42, "n_folds": 5, "fold_of": fold_of}), encoding="utf-8")
    stats = convert.build(tmp_path / "out", tokenizer=None, folds_path=folds_file)
    records = read_jsonl(tmp_path / "out" / "train.jsonl")
    assert all(r["fold"] == fold_of[r["sample_id"]] for r in records)
    assert sum(stats["fold_counts"].values()) == len(records)
    assert stats["target_tokens"] is None                        # tokenizer=None skips token counts
    incomplete = dict(list(fold_of.items())[:-1])                # a split that misses one photo is an error
    folds_file.write_text(json.dumps({"fold_of": incomplete}), encoding="utf-8")
    with pytest.raises(ValueError):
        convert.build(tmp_path / "out2", tokenizer=None, folds_path=folds_file)


# --------------------------------------------------------------------------- length statistics

@needs_data
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_token_statistics(built, tokenizer, variant):
    if tokenizer is None:
        pytest.skip("토크나이저 폴더(kwater-baseline/base_model)가 없습니다")
    b = built[variant]
    stats = b["stats"]["target_tokens"]
    lengths = [len(tokenizer(r["target"], add_special_tokens=False)["input_ids"]) for r in b["records"]]
    assert stats["all"]["n"] == len(lengths) and stats["all"]["max"] == max(lengths)
    assert set(stats["by_n_hazards"]) == {str(len(r["codes"])) for r in b["records"]} == {"0", "1", "2", "3"}
    assert sum(s["n"] for s in stats["by_n_hazards"].values()) == len(lengths)
    for key, s in stats["by_n_hazards"].items():
        group = sorted(n for n, r in zip(lengths, b["records"]) if str(len(r["codes"])) == key)
        assert s["max"] == group[-1] and s["p50"] <= s["p95"] <= s["max"]
        assert sum(n <= s["p95"] for n in group) >= 0.95 * len(group)
        assert sum(n <= s["p50"] for n in group) >= 0.50 * len(group)
    assert stats["by_n_hazards"]["0"]["max"] < stats["by_n_hazards"]["3"]["p50"]
    assert b["stats"]["tokenizer"]["system_prompt_tokens"] > 0


def test_summarise_uses_nearest_rank():
    assert convert.summarise([]) == {"n": 0, "p50": None, "p95": None, "max": None, "mean": None}
    assert convert.summarise(list(range(1, 101))) == {"n": 100, "p50": 50, "p95": 95, "max": 100, "mean": 50.5}
    assert convert.summarise([7]) == {"n": 1, "p50": 7, "p95": 7, "max": 7, "mean": 7.0}


# --------------------------------------------------------------------------- prompts

@pytest.mark.parametrize("version,codes", [("v1", kwcodes.MAJOR_CODES), ("v1_all11", kwcodes.ALL_CODES)])
def test_prompt_lists_official_codes_only(version, codes):
    text = convert.prompt_path(version).read_text(encoding="utf-8")
    for internal in kwcodes.BASELINE_ALIASES:
        assert internal not in text
    assert re.findall(r"^- ([a-z_]+):", text, flags=re.M) == list(codes)
    assert f"code는 다음 {len(codes)}종 중 하나다." in text
    for code in kwcodes.ALL_CODES:
        assert (code in text) == (code in codes)                 # v1 never mentions a rare code
    assert text.endswith("다.\n") and not text.endswith("\n\n") and "\r" not in text


@needs_baseline
@pytest.mark.parametrize("version", ["v1", "v1_all11"])
def test_prompt_keeps_the_baseline_frame(version):
    """Role, output format, score rubric and style rules are the baseline's lines, unchanged and in order."""
    baseline = (paths.BASELINE_DIR / "system_prompt.txt").read_text(encoding="utf-8").splitlines()
    frame = [line for line in baseline if not line.startswith("- ") and not re.fullmatch(r"code는 다음 \d+종 중 하나다\.", line)]
    assert len(frame) == len(baseline) - 9                        # 8 code lines + the line that announces them
    ours = convert.prompt_path(version).read_text(encoding="utf-8").splitlines()
    positions = [ours.index(line) for line in frame]
    assert positions == sorted(positions)
    assert positions[:9] == list(range(9)) and positions[-3:] == list(range(len(ours) - 3, len(ours)))


# --------------------------------------------------------------------------- single rows (no data needed)

def label_row(hazards=None, status="hazard", scene_evidence=None, note="통로에 자재가 놓여 있다."):
    target = {"schema_version": "1.0", "image_id": "X1", "status": status, "hazards": {}}
    for code, (likelihood, severity) in (hazards or {}).items():
        target["hazards"][code] = {"evidence": f"{code} 근거 문장이다.", "prevention": f"{code} 예방 조치를 한다.",
                                   "references": [{"kind": "law", "id": "OSH-3"}],
                                   "risk_level": build_risk_level(likelihood, severity)}
    if scene_evidence is not None:
        target["scene_evidence"] = scene_evidence
    return {"sample_id": "X1", "image": "images/x1.png", "target": target, "notes": {"scene_note": note, "uncertainty": ""}}


def test_row_with_only_rare_hazards_is_dropped_not_relabelled():
    row = label_row({"confined_space": (4, 3)})
    assert convert.build_target(row) == (None, ["confined_space"], None)
    result = convert.convert([row])
    assert result["records"] == [] and result["modified"] == []
    assert result["dropped"] == [{"sample_id": "X1", "image": "images/x1.png", "reason": convert.DROP_ALL_RARE,
                                  "removed_codes": ["confined_space"]}]
    kept = convert.convert([row], include_rare_codes=True)["records"]
    assert kept[0]["codes"] == ["confined_space"] and kept[0]["prompt_version"] == "v1_all11"


def test_row_that_loses_one_rare_item_is_listed_as_modified():
    row = label_row({"slip_trip": (3, 2), "drowning_inundation": (2, 4)})
    result = convert.convert([row])
    assert result["dropped"] == []
    assert result["modified"] == [{"sample_id": "X1", "image": "images/x1.png",
                                   "removed_codes": ["drowning_inundation"], "kept_codes": ["slip_trip"]}]
    assert result["records"][0]["target"] == (
        '{"scene_state":"hazard","hazards":[{"code":"slip_trip","evidence":"slip_trip 근거 문장이다.",'
        '"prevention":"slip_trip 예방 조치를 한다.","likelihood_score":3,"severity_score":2}],'
        '"scene_note":"통로에 자재가 놓여 있다."}')


def test_no_visible_row_uses_scene_evidence():
    row = label_row(status="no_visible_hazard", scene_evidence="덮개가 닫혀 있다.", note="포장면에 덮개가 보인다.")
    obj, removed, source = convert.build_target(row)
    assert obj == {"scene_state": "no_visible_hazard", "hazards": [], "scene_note": "덮개가 닫혀 있다."}
    assert removed == [] and source == "scene_evidence"


@pytest.mark.parametrize("damage", ["unknown_code", "risk_table", "newline", "line_separator", "blank", "too_long",
                                    "status", "hazard_without_items", "clear_with_items", "four_hazards"])
def test_rows_that_break_the_label_format_raise(damage):
    row = label_row({"slip_trip": (3, 2)})
    target = row["target"]
    if damage == "unknown_code":
        target["hazards"]["collision_contact"] = target["hazards"].pop("slip_trip")
    elif damage == "risk_table":
        target["hazards"]["slip_trip"]["risk_level"]["risk"]["grade"] = "높음"
    elif damage == "newline":
        target["hazards"]["slip_trip"]["evidence"] = "첫 줄\n둘째 줄"
    elif damage == "line_separator":                              # U+2028: the kit calls it a line break
        target["hazards"]["slip_trip"]["prevention"] = "첫 문장이다." + chr(0x2028) + "둘째 문장이다."
    elif damage == "blank":
        target["hazards"]["slip_trip"]["prevention"] = "  "
    elif damage == "too_long":
        target["hazards"]["slip_trip"]["evidence"] = "가" * 241
    elif damage == "status":
        target["status"] = "undetermined"
    elif damage == "hazard_without_items":
        target["hazards"] = {}
    elif damage == "clear_with_items":
        target["status"], target["scene_evidence"] = "no_visible_hazard", "위험이 보이지 않는다."
    elif damage == "four_hazards":
        extra = copy.deepcopy(target["hazards"]["slip_trip"])
        target["hazards"].update(fall_height=extra, other=copy.deepcopy(extra), fire_explosion=copy.deepcopy(extra))
    with pytest.raises(ValueError):
        convert.build_target(row)


def test_duplicate_ids_and_unsafe_image_paths_raise(tmp_path):
    row = label_row({"slip_trip": (3, 2)})
    with pytest.raises(ValueError):
        convert.convert([row, copy.deepcopy(row)])
    for bad in ("/etc/x.png", "../x.png", "", None):
        with pytest.raises(ValueError):
            convert.convert([dict(row, image=bad)])
    with pytest.raises(ValueError):                              # train_dir given -> the file must exist
        convert.convert([row], train_dir=tmp_path)


# --------------------------------------------------------------------------- label analysis and its write-up

@needs_data
def test_analysis_subtypes_cover_every_label_and_match_the_document(rows):
    report = convert.analyze(rows, titles={})
    for code, table in report["subtypes"].items():
        assert sum(s["n"] for s in table["rows"]) == report["per_code"][code]["n"]
    n_other = sum("other" in r["target"]["hazards"] for r in rows)
    assert report["per_code"]["other"]["n"] == n_other
    document = (paths.REPO / "docs" / "other_정의_근거.md").read_text(encoding="utf-8")
    assert f"other {n_other}건" in document
    for s in report["subtypes"]["other"]["rows"]:                # the table in the document quotes these counts
        assert f"| {s['name']} | {s['n']} |" in document, s["name"]
