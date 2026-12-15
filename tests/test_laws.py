"""kw.rt.laws: only articles that are in force can be cited, in the id form the schema accepts."""
import json
import re
import subprocess
import sys

import pytest

from kw.paths import KIT_SCHEMA, LAWS_JSONL, REPO, TRAIN_JSONL
from kw.rt import laws as laws_module
from kw.rt.codes import ALL_CODES
from kw.rt.laws import LawIndex, find_refs, normalise_ref

needs_laws = pytest.mark.skipif(not LAWS_JSONL.is_file(), reason="제공 법령 파일이 없음")
needs_train = pytest.mark.skipif(not (LAWS_JSONL.is_file() and TRAIN_JSONL.is_file()), reason="제공 데이터가 없음")
LAW_PATTERN = re.compile(json.loads(KIT_SCHEMA.read_text(encoding="utf-8"))
                         ["$defs"]["reference"]["allOf"][2]["then"]["properties"]["id"]["pattern"])


@pytest.fixture(scope="module")
def index():
    return LawIndex.load(LAWS_JSONL)


@pytest.mark.parametrize("value,expected", [
    ("OSH-43", "OSH-43"),
    ("osh-43", "OSH-43"),
    ("OSH 43", "OSH-43"),
    ("OSH43", "OSH-43"),
    ("OSH-043", "OSH-43"),
    ("OSH-4-2", "OSH-4-2"),
    ("ＯＳＨ－４３", "OSH-43"),                                   # full-width letters and digits
    ("제43조", "OSH-43"),
    ("제 43 조", "OSH-43"),
    ("43조", "OSH-43"),
    ("제4조의2", "OSH-4-2"),
    ("제4조의 2", "OSH-4-2"),
    ("제43조제1항", "OSH-43"),
    ("제4조의2제1항제3호", "OSH-4-2"),
    ("제43조의 방호 조치", "OSH-43"),                             # "의" that is not a branch number
    ("산업안전보건기준에 관한 규칙 제43조(개구부 등의 방호 조치)", "OSH-43"),
    ("273603:article:43", "OSH-43"),                             # laws.jsonl record ids
    ("273603:article:4-2:p:1:i:3", "OSH-4-2"),
    ("43", "OSH-43"),
    ("4-2", "OSH-4-2"),
    (43, "OSH-43"),
    ({"kind": "law", "id": "OSH-43"}, "OSH-43"),
    ({"kind": "LAW", "id": "제4조의2"}, "OSH-4-2"),
    ({"id": "OSH-3"}, "OSH-3"),
    ({"id": "273603:article:43:p:1", "law_id": "007363", "article": "제43조"}, "OSH-43"),   # baseline related_laws entry
    ({"law_id": "007363", "article": "제241조의2"}, "OSH-241-2"),
])
def test_normalise_accepts(value, expected):
    assert normalise_ref(value) == expected
    assert LAW_PATTERN.fullmatch(expected)


@pytest.mark.parametrize("value", [
    None, "", "   ", "법령 없음", "OSH-", "OSH-0", "OSH-99999", "OSH-12345678901234567890", 0, -3, 10000, 4.2, True,
    [], ["OSH-43"], {}, {"kind": "law"}, {"kind": "law", "id": None}, {"kind": "law", "id": {"x": 1}},
    {"kind": "case", "id": "B1234567890123/abcdefghij0123456789"},     # cannot be verified: not cited
    {"kind": "catalog", "id": "C0123456789abcd"},
    {"law_id": "007363"},                                             # the statute's own id is not an article
    "산업안전보건법 제38조",                                            # an article of another statute
    "산업안전보건법 시행규칙 제3조",
    "중대재해 처벌 등에 관한 법률 제4조",
])
def test_normalise_rejects(value):
    assert normalise_ref(value) is None


def test_find_refs_reads_several_citations_in_order():
    assert find_refs("산업안전보건기준에 관한 규칙 제3조(전도의 방지), 제4조의2, 제3조") == ["OSH-3", "OSH-4-2"]
    assert find_refs("OSH-43 및 제56조") == ["OSH-43", "OSH-56"]
    assert find_refs("산업안전보건법 제38조, OSH-43") == ["OSH-43"]        # an explicit OSH id still counts
    assert find_refs("산업안전보건법 제38조, 제39조 및 산업안전보건기준에 관한 규칙 제43조, 제44조") == ["OSH-43", "OSH-44"]
    assert find_refs("산업안전보건기준에 관한 규칙 제43조, 산업안전보건법 제38조") == ["OSH-43"]
    assert find_refs("근거 없음") == [] and find_refs(None) == [] and find_refs(43) == []


@needs_laws
def test_index_knows_articles_in_force(index):
    assert index.source == "file" and index.error == ""
    assert len(index) == 669                               # 690 article records minus 18 deleted and 3 moved
    assert index.meta["law_version_id"] == "273603" and index.meta["effective_date"] == "2026-03-02"
    for law_id in ("OSH-3", "OSH-43", "OSH-4-2", "OSH-241-2", "OSH-674"):
        assert index.exists(law_id), law_id
    for law_id in ("OSH-71", "OSH-336", "OSH-610",          # deleted, moved, moved
                   "OSH-0", "OSH-675", "OSH-99999", "OSH-43-9", "osh-43", "제43조", "", None, 43, ["OSH-43"]):
        assert not index.exists(law_id), law_id
    assert index.title("OSH-43") == "개구부 등의 방호 조치"
    assert index.ids()[:3] == ["OSH-1", "OSH-2", "OSH-3"]
    assert index.ids().index("OSH-4-2") == index.ids().index("OSH-4") + 1
    assert all(LAW_PATTERN.fullmatch(law_id) for law_id in index.ids())


@needs_laws
def test_default_refs_are_the_most_cited_existing_articles(index):
    expected_top = {"slip_trip": "OSH-3", "fall_height": "OSH-43", "other": "OSH-52", "struck_by_lifting": "OSH-14",
                    "caught_in_machine": "OSH-87", "electrical_energy": "OSH-301", "fire_explosion": "OSH-241",
                    "chemical_exposure": "OSH-4-2", "drowning_inundation": "OSH-43"}
    for code in ALL_CODES:
        refs = index.default_refs(code, 3)
        assert len(refs) <= 3 and len(set(refs)) == len(refs)
        assert all(index.exists(r) and LAW_PATTERN.fullmatch(r) for r in refs)
        assert index.default_refs(code, 1) == refs[:1]
        assert index.default_refs(code, 2) == refs[:2]
        assert index.default_refs(code, 99) == refs               # never more than 3
        if code in expected_top:
            assert refs[0] == expected_top[code]
        else:
            assert refs == []                                     # confined_space, thermal_weather: no citation in the labels
    assert index.default_refs("slip_trip", 3) == ["OSH-3", "OSH-22", "OSH-4"]
    assert index.default_refs("chemical_exposure", 3) == ["OSH-4-2", "OSH-607"]
    for k in (0, -1, None, "x", True, 0.4):
        assert index.default_refs("slip_trip", k) == []
    assert index.default_refs("slip_trip", "2") == ["OSH-3", "OSH-22"]
    for code in ("no_such_code", "", None, 3, ["slip_trip"]):
        assert index.default_refs(code, 3) == []


@needs_train
def test_defaults_file_is_reproducible_and_complete():
    first = laws_module.render_defaults(TRAIN_JSONL, LAWS_JSONL)
    assert first == laws_module.render_defaults(TRAIN_JSONL, LAWS_JSONL)
    assert laws_module.DEFAULTS_PATH.read_text(encoding="utf-8") == first      # the committed file is current
    data = json.loads(first)
    assert list(data["codes"]) == list(ALL_CODES)
    assert data["cited_but_not_in_statute_file"] == {}
    assert data["source"]["n_photos"] == 1045 and data["source"]["n_hazard_items"] == 942
    index = LawIndex.load(LAWS_JSONL)
    cited = set()
    for code, rows in data["codes"].items():
        counts = [row["count"] for row in rows]
        assert counts == sorted(counts, reverse=True), code
        for row in rows:
            assert index.exists(row["id"]) and row["title"] == index.title(row["id"])
            cited.add(row["id"])
    assert len(cited) == 70                                    # 02_검증: the labels cite 70 articles, all in force


@needs_train
def test_builder_counts_match_a_direct_count():
    data = json.loads(laws_module.render_defaults(TRAIN_JSONL, LAWS_JSONL))
    direct = {}
    for line in TRAIN_JSONL.read_text(encoding="utf-8").splitlines():
        for code, item in json.loads(line)["target"]["hazards"].items():
            for law_id in {ref["id"] for ref in item.get("references", [])}:
                direct[(code, law_id)] = direct.get((code, law_id), 0) + 1
    built = {(code, row["id"]): row["count"] for code, rows in data["codes"].items() for row in rows}
    assert built == direct


@needs_train
def test_build_command_writes_identical_bytes(tmp_path):
    out = tmp_path / "law_defaults.json"
    for _ in range(2):
        assert laws_module.main(["--build", "--out", str(out)]) == 0
        assert out.read_bytes() == laws_module.DEFAULTS_PATH.read_bytes()
    assert laws_module.main(["--check"]) == 0
    out.write_text("{}", encoding="utf-8")
    assert laws_module.main(["--check", "--out", str(out)]) == 1


def test_missing_or_broken_statute_file_falls_back_to_packaged_ids(tmp_path):
    packaged = json.loads(laws_module.DEFAULTS_PATH.read_text(encoding="utf-8"))["codes"]
    packaged_ids = {row["id"] for rows in packaged.values() for row in rows}
    broken = tmp_path / "broken.jsonl"
    broken.write_bytes(b"\xff\xfe not json\n{\"record_type\": \"article\"}\n[1, 2]\n")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    for path in (None, tmp_path / "absent.jsonl", tmp_path, broken, empty, 12345):
        index = LawIndex.load(path)                              # never raises
        assert index.source == "packaged" and index.error
        assert set(index.ids()) == packaged_ids
        assert index.default_refs("slip_trip", 2) == ["OSH-3", "OSH-22"]
        assert index.exists("OSH-3") and not index.exists("OSH-1")      # OSH-1 is real but not packaged: unverifiable
    assert set(LawIndex.packaged().ids()) == packaged_ids


def test_broken_defaults_file_never_raises(tmp_path):
    bad = tmp_path / "law_defaults.json"
    bad.write_text("{not json", encoding="utf-8")
    index = LawIndex.load(None, defaults_path=bad)
    assert len(index) == 0 and index.default_refs("slip_trip", 3) == [] and not index.exists("OSH-3")
    index = LawIndex.load(None, defaults_path=tmp_path / "absent.json")
    assert index.default_refs("slip_trip", 3) == []


def test_defaults_are_filtered_by_the_statute_file_in_use(tmp_path):
    """A default that the statute file does not list as in force is never returned."""
    def record(article, status="active", record_type="article"):
        return json.dumps({"id": f"1:article:{article}", "record_type": record_type, "article": article,
                           "status": status, "title": "제목"}, ensure_ascii=False)
    path = tmp_path / "laws.jsonl"
    path.write_text("\n".join([
        record("제22조"),
        record("제3조", status="deleted"),
        record("제4조", record_type="paragraph"),       # only article records count
        record("제4조의2"),
        "이 줄은 JSON 이 아님",
    ]) + "\n", encoding="utf-8")
    index = LawIndex.load(path)
    assert index.source == "file" and index.ids() == ["OSH-4-2", "OSH-22"]
    assert index.default_refs("slip_trip", 3) == ["OSH-22"]      # OSH-3 deleted here, OSH-4 absent
    assert index.default_refs("chemical_exposure", 3) == ["OSH-4-2"]
    assert index.default_refs("fall_height", 3) == []


def test_importing_laws_pulls_in_only_the_standard_library():
    code = ("import json, sys\nbefore = set(sys.modules)\nimport kw.rt.laws\n"
            "print(json.dumps([sorted(set(sys.modules) - before), sorted(sys.stdlib_module_names)]))")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True).stdout
    new, stdlib = json.loads(out)
    outside = sorted(m for m in new if m.split(".")[0] not in stdlib and m.split(".")[0] != "kw")
    assert outside == []
    assert sorted(m for m in new if m.split(".")[0] == "kw") == ["kw", "kw.rt", "kw.rt.codes", "kw.rt.config", "kw.rt.laws"]
