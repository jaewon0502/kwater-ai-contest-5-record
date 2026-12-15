"""kw/rt/text_inputs.py: the article and requirement of the text pass (rule agreed with session C, 11/30 night)."""
import importlib.util
import json
from pathlib import Path

import pytest

from kw.rt import text_inputs as ti
from kw.rt.codes import MAJOR_CODES
from kw.rt.laws import LawIndex
from kw.rt.postprocess import GENERIC_EVIDENCE

REPO = Path(__file__).resolve().parents[1]
CASEBOOK = REPO.parent / "03_계획" / "사례집_v2.json"
SHIPPED_CASEBOOK_SHA = "43e3db95c3115bf8"           # dist/v2pre/caselib2/caselib.json (= 사례집_v2.json)
LAWS = REPO.parent / "00_원자료" / "data" / "kwater-baseline" / "assets" / "laws.jsonl"
NAME = "산업안전보건기준에 관한 규칙"
GENERIC = tuple(GENERIC_EVIDENCE.values())


def law(article, text, status="active", record_type="article"):
    return {"id": f"1:article:{article}", "record_type": record_type, "status": status, "law_name": NAME,
            "article": f"제{article}조", "title": "제목", "text": text}


def case(cid, code, words, articles=None, measures=(), keep=False):
    out = {"id": cid, "code": code, "match": {"any": list(words)}}
    if keep:
        out["action"] = "keep"
    else:
        out.update(article=articles[0], articles=list(articles), prevention=f"{cid} 예방 문장",
                   clauses=[{"article": articles[0], "cite": "제1항", "measure": m} for m in measures])
    return out


@pytest.fixture
def sources(tmp_path):
    laws = tmp_path / "laws.jsonl"
    rows = [law(86, "제86조(탑승의 제한) ① 본문 전체"), law(42, "제42조(추락의 방지) ① 본문"),
            law(43, "제43조(개구부 등의 방호 조치) 본문"), law(3, "제3조(삭제)", status="deleted"),
            {"record_type": "paragraph", "article": "제86조", "text": "항 하나", "law_name": NAME}]
    laws.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    book = {"version": 2, "cases": [
        case("FH-KEEP", "fall_height", ["사다리"], keep=True),
        case("FH-RIDE", "fall_height", ["지게차", "포크"], ["OSH-86"], ["승차석 외 탑승 금지", "추락 방지 조치"]),
        case("FH-GONE", "fall_height", ["삭제된"], ["OSH-3"], ["없는 조문"]),
        case("FH-OPEN", "fall_height", ["개구부"], ["OSH-43", "OSH-42"], ["덮개 설치"]),
    ]}
    path = tmp_path / "caselib.json"
    path.write_text(json.dumps(book, ensure_ascii=False), encoding="utf-8")
    defaults = tmp_path / "law_defaults.json"
    defaults.write_text(json.dumps({"codes": {"fall_height": [{"id": "OSH-42"}, {"id": "OSH-43"}],
                                              "slip_trip": [{"id": "OSH-3"}]}}), encoding="utf-8")
    return path, laws, defaults


def load(paths):
    path, laws, defaults = paths
    data = json.loads(path.read_text(encoding="utf-8"))
    from kw.rt import textmode
    return ti.TextSources(textmode.load_casebook2(data), ti.case_requirements(data), ti.read_articles(laws),
                          LawIndex.load(laws, defaults))


def test_a_text_case_gives_its_first_article_and_all_its_measures(sources):
    s = load(sources)
    got = ti.select_text_inputs("fall_height", "작업자가 지게차 포크 위에 서 있다", s, generic=GENERIC)
    assert got == {"case_id": "FH-RIDE", "article_id": "OSH-86", "citation": NAME,
                   "law_text": "제86조(탑승의 제한) ① 본문 전체", "requirement": "승차석 외 탑승 금지 추락 방지 조치",
                   "source": "case"}
    assert ti.select_text_inputs("fall_height", "개구부 덮개가 없다", s, generic=GENERIC)["article_id"] == "OSH-43"   # first, not all


def test_keep_case_no_case_and_generic_get_the_default_article_without_a_requirement(sources):
    s = load(sources)
    keep = ti.select_text_inputs("fall_height", "사다리 위 지게차", s, generic=GENERIC)     # keep case comes first in file order
    assert (keep["source"], keep["case_id"], keep["article_id"], keep["requirement"]) == ("keep", "FH-KEEP", "OSH-42", "")
    none = ti.select_text_inputs("fall_height", "아무 단어도 맞지 않음", s, generic=GENERIC)
    assert (none["source"], none["case_id"], none["article_id"], none["requirement"]) == ("no_case", None, "OSH-42", "")
    generic = GENERIC_EVIDENCE["fall_height"]
    g = ti.select_text_inputs("fall_height", generic, s, generic=GENERIC)
    assert (g["source"], g["case_id"], g["article_id"]) == ("generic", None, "OSH-42")
    assert ti.select_text_inputs("fall_height", None, s, generic=GENERIC)["source"] == "no_case"


def test_a_case_whose_article_is_not_in_force_falls_back(sources):
    got = ti.select_text_inputs("fall_height", "삭제된 조문 사례", load(sources), generic=GENERIC)
    assert (got["source"], got["case_id"], got["article_id"], got["requirement"]) == \
        ("case_article_missing", "FH-GONE", "OSH-42", "")


def test_no_article_at_all_gives_none(sources):
    s = load(sources)
    assert ti.select_text_inputs("slip_trip", "바닥 케이블", s, generic=GENERIC) is None    # its only default is deleted
    assert ti.select_text_inputs("caught_in_machine", "회전체", s, generic=GENERIC) is None  # no default


def test_read_articles_keeps_active_article_records_only(sources):
    arts = ti.read_articles(sources[1])
    assert sorted(arts) == ["OSH-42", "OSH-43", "OSH-86"] and arts["OSH-86"]["text"].endswith("본문 전체")


def test_read_articles_reads_a_damaged_file_as_law_index_does(tmp_path):
    path = tmp_path / "laws.jsonl"
    path.write_bytes(b"not json\n" + json.dumps(law(5, "\uc81c5\uc870 \ubcf8\ubb38"), ensure_ascii=False).encode()
                     + b"\n\xff\xfe broken\n" + json.dumps(law(5, "two")).encode() + b"\n")
    arts = ti.read_articles(path)
    assert list(arts) == ["OSH-5"] and arts["OSH-5"]["text"].startswith("제5조")         # first record of the id wins
    assert sorted(LawIndex.load(path).ids()) == ["OSH-5"]


def test_generic_is_required_and_rare_codes_get_no_text_pass(sources):
    s = load(sources)
    with pytest.raises(TypeError):
        ti.select_text_inputs("fall_height", "지게차", s)
    assert ti.select_text_inputs("drowning_inundation", "물", s, generic=GENERIC) is None


def test_clauses_without_a_measure_are_refused():
    with pytest.raises(ValueError):
        ti.case_requirements({"cases": [{"id": "X", "clauses": [{"article": "OSH-1"}]}]})
    assert ti.case_requirements({"cases": [{"id": "K", "action": "keep", "clauses": "ignored"}]}) == {}


def test_cli_writes_refs_for_text_build_and_prints_counts_only(sources, tmp_path, capsys):
    path, laws, defaults = sources
    oof = tmp_path / "oof_evidence.jsonl"
    rows = [{"sample_id": "s1", "image_id": "a", "code": "fall_height", "evidence": "지게차 포크 위"},
            {"sample_id": "s2", "image_id": "b", "code": "slip_trip", "evidence": "케이블"}]
    oof.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "refs.jsonl"
    with pytest.raises(SystemExit):
        ti.main(["--oof", str(oof), "--casebook", str(path), "--laws", str(laws), "--out", str(out),
                 "--law-defaults", str(tmp_path / "missing.json")])
    capsys.readouterr()
    assert ti.main(["--oof", str(oof), "--casebook", str(path), "--laws", str(laws), "--out", str(out),
                    "--law-defaults", str(defaults)]) == 0
    counts = json.loads(capsys.readouterr().out)
    assert counts["rows"] == 2 and counts["case"] == 1 and counts["no_inputs"] == 1
    refs = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(refs) == 1 and {"sample_id", "code", "citation", "law_text", "requirement"} <= set(refs[0])


@pytest.mark.skipif(not (CASEBOOK.exists() and LAWS.exists()), reason="casebook v2 or laws.jsonl not on disk")
def test_shipped_casebook_and_laws_give_inputs_for_every_case_and_code():
    import hashlib
    assert hashlib.sha256(CASEBOOK.read_bytes()).hexdigest().startswith(SHIPPED_CASEBOOK_SHA)
    s = ti.TextSources.load(CASEBOOK, LAWS)
    data = json.loads(CASEBOOK.read_text(encoding="utf-8"))
    for c in data["cases"]:
        if c.get("action") == "keep":
            continue
        assert c["articles"][0] in s.articles, c["id"]
        assert s.requirements[c["id"]].strip(), c["id"]
    for code in MAJOR_CODES:
        got = ti.select_text_inputs(code, "", s, generic=GENERIC)
        assert got is not None and got["law_text"].startswith("제") and got["citation"] == NAME, code
    fmt_file = REPO / "kw" / "cls_v2_format.py"
    spec = importlib.util.spec_from_file_location("cls_v2_format", fmt_file)
    fmt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fmt)
    got = ti.select_text_inputs("fall_height", "지게차 포크 위에 작업자가 올라타 있다", s, generic=GENERIC)
    text = fmt.text_pass_user_text("fall_height", got["citation"], got["law_text"], got["requirement"])
    assert text.splitlines()[1].startswith(f"관련 조문: {NAME} 제")
    assert (got["requirement"] != "") == text.splitlines()[2].startswith("조치 요건: ")
