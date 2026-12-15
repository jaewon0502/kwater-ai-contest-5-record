"""big-outcome: the 27B caselib2_outcome build ships the clean-lineage casebook and says so accurately."""
import hashlib
import json
from pathlib import Path

import pytest

from big import assemble27 as a

REPO = Path(__file__).resolve().parents[1]
CLEAN = REPO / "submission_v1t" / "caselib_v2_outcome_clean.json"
EXCLUDED = REPO / "submission_v1t" / "caselib_v2_outcome.json"
V2 = REPO / "submission_v1t" / "caselib_v2.json"


def test_the_default_outcome_casebook_is_v2_plus_outcomes_only():
    assert a.CASELIB_OUTCOME == CLEAN
    new, old = json.loads(CLEAN.read_text(encoding="utf-8")), json.loads(V2.read_text(encoding="utf-8"))
    assert [c["id"] for c in new["cases"]] == [c["id"] for c in old["cases"]]
    assert all({k: v for k, v in n.items() if k != "outcome"} == o for n, o in zip(new["cases"], old["cases"]))
    excluded = {c.get("outcome") for c in json.loads(EXCLUDED.read_text(encoding="utf-8"))["cases"]} - {None}
    assert not excluded & {c.get("outcome") for c in new["cases"]}
    assert sum(1 for c in new["cases"] if c.get("outcome")) == 45


def test_the_excluded_casebook_is_refused(tmp_path):
    assert hashlib.sha256(EXCLUDED.read_bytes()).hexdigest() in a.EXCLUDED_CASEBOOKS
    with pytest.raises(a.asm.AssembleError, match="may not ship"):
        a.build(tmp_path / "out", model_dir=tmp_path, adapter_dir=None, wheel_dir=tmp_path, triton_cache_tar=tmp_path / "x",
                thresholds={}, caselib=EXCLUDED, text_mode="caselib2_outcome")


def test_outcome_assets_and_readme_state_the_shipped_file(tmp_path):
    text = a.outcome_assets(a.ASSETS, CLEAN)
    path = tmp_path / "assets.json"
    path.write_text(text, encoding="utf-8")
    a.check_casebook_declared(path, CLEAN)
    assert "바이트 그대로 둠" not in text and hashlib.sha256(CLEAN.read_bytes()).hexdigest() in text
    readme = a.outcome_readme()
    assert "바이트까지 같게 두려고" not in readme and "<<채울 것" not in readme
    assert "caselib2_outcome" in readme and "cleanroom" in readme
    with pytest.raises(a.asm.AssembleError):
        a.check_casebook_declared(path, EXCLUDED)


# ----------------------------------------------------------------------------------------------
# casebook v2.3 (11/30 night): the statement is tied to the file's sha256 and its numbers are counted from the file

import subprocess
import importlib.util

V23 = REPO / "submission_v1t" / "caselib_v2_3.json"
LAWS = REPO.parent / "00_원자료" / "data" / "kwater-baseline" / "assets" / "laws.jsonl"


SOURCE = REPO / "submission_v1t" / "caselib_v2_3.source.json"
RECORD = REPO / "submission_v1t" / "caselib_v2_3.written_fix.json"


def test_the_shipped_v23_differs_from_session_bs_file_only_in_written():
    from big import fix_v23_written27 as fx
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == a.V23_SOURCE_SHA256 == fx.SOURCE_SHA256
    fixed, record = fx.fix(SOURCE.read_bytes())
    assert fixed == V23.read_bytes() and hashlib.sha256(fixed).hexdigest() == a.V23_SHA256
    assert json.loads(RECORD.read_text(encoding="utf-8")) == record
    src, new = json.loads(SOURCE.read_text(encoding="utf-8")), json.loads(V23.read_text(encoding="utf-8"))
    assert {k: v for k, v in src.items() if k != "written"} == {k: v for k, v in new.items() if k != "written"}
    assert [k for k, v in record["fields"].items() if v == "changed"] == ["written"] and record["lines"]["differing"] == 1
    assert "좁은 사례 3건(FH-SCAFEDGE, FH-RAIL, ST-CABLE)" in new["written"] and "새 사례 9건" in new["written"]
    assert "결과 문장 10건 고침(그중 EL-OVER는 바탕에서 비어 있던 칸을 새로 채움)" in new["written"]
    assert new["written"].endswith(a.V23_WRITTEN_FIXED + ")") and "셋째 판" not in new["written"]
    with pytest.raises(ValueError, match="not session B's"):
        fx.fix(V23.read_bytes())


def test_session_bs_unfixed_file_has_no_statement():
    with pytest.raises(a.asm.AssembleError, match="no README/assets statement"):
        a.outcome_statement(SOURCE, a.ASSETS)


def test_v23_facts_are_the_memo_counts():
    f = a.casebook_v23_facts(V23, laws=LAWS if LAWS.is_file() else None)
    assert (f["cases"], f["keep"], f["base_cases"], f["added"], f["narrow"], f["at_end"]) == (59, 1, 47, 12, 3, 9)
    assert (f["outcomes"], f["base_outcomes"], f["outcome_rewritten"], f["outcome_kept"]) == (58, 45, 10, 36)
    assert (f["outcome_replaced"], f["outcome_filled"], f["filled_ids"]) == (9, 1, "EL-OVER")
    assert f["outcome_kept"] + f["outcome_replaced"] == f["base_outcomes"]
    assert (f["prevention"], f["prevention_rewritten"]) == (58, 1)
    assert hashlib.sha256(V23.read_bytes()).hexdigest() == a.V23_SHA256


def test_v23_readme_and_assets_say_what_the_file_is(tmp_path):
    readme, assets = a.outcome_statement(V23, a.ASSETS)
    for stale in ("45문장을 더한 것입니다", "v2 그대로)", "사례집 v2와 바이트까지 같게", "바이트 그대로 둠", "(EL-OVER)은 넣지 않았습니다",
                  "만든 그대로이고", "<<채울 것", "big-exl3 가지를 말합니다", "판단 근거, 위험 유형, 상태는 바꾸지 않습니다",
                  "4,748", "판단 근거(모델 문장)에만", "36문장을 그대로 두고 10문장"):
        assert stale not in readme + assets, stale
    for fact in ("사례집 v2.3(사례 59건, 결과 구절 58문장)", "사례 59건(그중 1건은 모델 문장을 두는 규칙)", "예방수칙 58문장",
                 "좁은 사례 3건", "사례 9건",
                 "결과 구절은 바탕의 45문장 가운데 36문장을 그대로 두고 9문장을 고쳐 썼으며, 바탕에서 비어 있던 EL-OVER에 1문장, "
                 "새 사례에 12문장", "Anthropic Claude Opus 5.5", "cleanroom", "EL-OVER", "caselib2_outcome",
                 "공백을 넣어 세면 1문장(FH-BOARD 예방수칙, 가장 긴 겹침 22자)", "작성 지시문(학습 라벨의 예방수칙",
                 "big-outcome 가지(big-exl3에서 갈라진 가지)", "결과 구절 한 문장을 뒤에 붙입니다", "174개 중 165개",
                 "123개에 결과 구절", "`kw/rt/textmode.py`의 설명 주석"):
        assert fact in readme, fact
    path = tmp_path / "assets.json"
    path.write_text(assets, encoding="utf-8")
    a.check_casebook_declared(path, V23)
    item = next(i for i in json.loads(assets)["assets"] if "caselib.json" in i["name"])
    assert "v2.3" in item["name"] and a.V23_SHA256 in item["revision"] and a.CLEAN_SHA256 in item["revision"]
    assert "서로 다른 조문 51개(사례별 인용 80건)" in item["revision"] and a.V23_SOURCE_SHA256 in item["revision"]
    assert f"sha256 {a.V23_SOURCE_SHA256[:12]}…" in readme and "`written` 칸 하나만" in readme
    assert item["source"].count("사례집 v2.3은") == 1 and "고정 사례 59건(문장 58건, 모델 문장을 두는 규칙 1건)" in item["source"]


def _module_at(commit, tmp_path):
    try:
        source = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:big/assemble27.py"], check=True,
                                capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"commit {commit} not reachable")
    path = tmp_path / f"assemble27_{commit}.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location(f"assemble27_{commit}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_clean_casebook_statement_is_the_one_11dc7bb_shipped(tmp_path):
    old = _module_at("11dc7bb", tmp_path)
    readme, assets = a.outcome_statement(CLEAN, a.ASSETS)
    assert readme == old.outcome_readme(a.README) and assets == old.outcome_assets(a.ASSETS, CLEAN)


@pytest.mark.parametrize("path", [EXCLUDED, V2, REPO / "submission_v1t" / "caselib_v2_outcome_clean.json"])
def test_a_casebook_without_a_statement_is_refused_unless_known(path, tmp_path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest == a.CLEAN_SHA256:
        a.outcome_statement(path, a.ASSETS)
        return
    with pytest.raises(a.asm.AssembleError, match="no README/assets statement"):
        a.outcome_statement(path, a.ASSETS)


def _tampered(tmp_path, change):
    data = json.loads(V23.read_text(encoding="utf-8"))
    change(data["cases"])
    path = tmp_path / "caselib_tampered.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _by_id(cases, cid):
    return next(c for c in cases if c["id"] == cid)


@pytest.mark.parametrize("name, change, message", [
    ("written", None, "written field"),
    ("match", lambda cs: _by_id(cs, "FH-EDGE")["match"].setdefault("any", []).append("x"), "match, action or code"),
    ("outcome", lambda cs: _by_id(cs, "FH-EDGE").update(outcome="바뀐 결과 문장이다."), "rewritten outcomes"),
    ("prevention", lambda cs: _by_id(cs, "FH-EDGE").update(prevention="바뀐 예방수칙이다."), "rewritten prevention"),
    ("narrow_after_broad", lambda cs: cs.append(cs.pop(cs.index(_by_id(cs, "ST-CABLE")))), "right before"),
    ("dropped", lambda cs: cs.remove(_by_id(cs, "OT-WALL")), "added cases"),
    ("base_order", lambda cs: cs.insert(0, cs.pop(cs.index(_by_id(cs, "OT-STRUCT")))), "in their order"),
])
def test_the_v23_facts_guard_stops_a_file_that_is_not_v23(tmp_path, name, change, message):
    path = SOURCE if change is None else _tampered(tmp_path, change)        # SOURCE: session B's written field
    with pytest.raises(a.asm.AssembleError, match=message):
        a.casebook_v23_facts(path)


def test_the_v23_facts_guard_checks_every_article_against_the_law_file(tmp_path):
    if not LAWS.is_file():
        pytest.skip("laws.jsonl not on disk")
    rows = [json.loads(x) for x in LAWS.read_text(encoding="utf-8").splitlines() if x.strip()]
    cited = {x for c in json.loads(V23.read_text(encoding="utf-8"))["cases"] for x in (c.get("articles") or [])}
    from kw.rt.laws import normalise_ref
    drop = sorted(cited)[0]
    kept = [r for r in rows if normalise_ref(r.get("article")) != drop]
    short = tmp_path / "laws.jsonl"
    short.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    with pytest.raises(a.asm.AssembleError, match="articles not in"):
        a.casebook_v23_facts(V23, laws=short)
    a.casebook_v23_facts(V23, laws=LAWS)


# ----------------------------------------------------------------------------------------------
# casebook v2.4 (12/01): shipped byte for byte; statement counted from the file against v2.3

V24 = REPO / "submission_v1t" / "caselib_v2_4.json"
V24_SOURCE = REPO / "submission_v1t" / "caselib_v2_4.source.json"
V24_RECORD = REPO / "submission_v1t" / "caselib_v2_4.author_note_fix.json"


def test_the_shipped_v24_differs_from_session_bs_file_only_in_one_author_note_sentence():
    from big import fix_v24_author_note27 as fx
    assert hashlib.sha256(V24_SOURCE.read_bytes()).hexdigest() == a.V24_SOURCE_SHA256 == fx.SOURCE_SHA256
    fixed, record = fx.fix(V24_SOURCE.read_bytes())
    assert fixed == V24.read_bytes() and hashlib.sha256(fixed).hexdigest() == a.V24_SHA256
    assert json.loads(V24_RECORD.read_text(encoding="utf-8")) == record
    src, new = json.loads(V24_SOURCE.read_text(encoding="utf-8")), json.loads(V24.read_text(encoding="utf-8"))
    assert {k: v for k, v in src.items() if k != "author_note"} == {k: v for k, v in new.items() if k != "author_note"}
    assert new["author_note"].replace(fx.NEW, fx.OLD) == src["author_note"] and record["lines"]["differing"] == 1
    assert a.V24_NOTE_OLD not in new["author_note"] and a.V24_NOTE_FIXED in new["author_note"]
    with pytest.raises(ValueError, match="not session B's"):
        fx.fix(V24.read_bytes())


def test_session_bs_unfixed_v24_has_no_statement_and_fails_the_guard():
    with pytest.raises(a.asm.AssembleError, match="no README/assets statement"):
        a.outcome_statement(V24_SOURCE, a.ASSETS)
    with pytest.raises(a.asm.AssembleError, match="author_note"):
        a.casebook_v24_facts(V24_SOURCE)


def test_v24_facts():
    f = a.casebook_v24_facts(V24, laws=LAWS if LAWS.is_file() else None)
    assert hashlib.sha256(V24.read_bytes()).hexdigest() == a.V24_SHA256
    assert (f["cases"], f["keep"], f["base_cases"], f["added"]) == (66, 1, 59, 7)
    assert (f["prevention"], f["outcomes"], f["prevention_changed"], f["articles_changed"], f["order_only"]) == (65, 65, 7, 10, 3)
    assert (f["prev_v2"], f["prev_v23"], f["prev_v24"]) == (39, 12, 14) and sum((39, 12, 14)) == f["prevention"]
    assert (f["out_clean"], f["out_v23"], f["out_v24"]) == (36, 22, 7) and sum((36, 22, 7)) == f["outcomes"]
    assert f["out_proposal"] == 11
    assert (f["articles_distinct"], f["article_citations"]) == (50, 94)


def test_v24_readme_and_assets_say_what_the_file_is(tmp_path):
    readme, assets = a.outcome_statement(V24, a.ASSETS)
    for stale in ("45문장을 더한 것입니다", "v2 그대로)", "사례집 v2와 바이트까지 같게", "바이트 그대로 둠", "만든 그대로이고",
                  "<<채울 것", "big-exl3 가지를 말합니다", "판단 근거, 위험 유형, 상태는 바꾸지 않습니다", "판단 근거(모델 문장)에만",
                  "사례집 v2.3은", "(v2.3)으로 `kwater", "일반적인 안전 상식뿐", "바이트까지 그대로 둔 것", "6,728",
                  "지금의 v2(47건)", "숫자 집계만 봤습니다", "보고 쓴 판)"):
        assert stale not in readme + assets, stale
    for fact in ("사례집 v2.4(사례 66건, 결과 구절 65문장)", "사례 66건(그중 1건은 모델 문장을 두는 규칙)",
                 "예방수칙 65문장 가운데 39문장은 사례집 v2(2026-11-29), 12문장은 v2.3, 14문장은 v2.4",
                 "결과 구절 65문장 가운데 36문장은 사례집 v2의 결과 구절 제안(outcome_proposal", "제안 그대로가 11문장",
                 "22문장은 v2.3, 7문장은 v2.4", "조문 대조 검토자의 지적과 계획 담당의 결정 하나",
                 "라벨 예방수칙의 길이·문장 수 분포와 라벨 판단 근거·위험없음 문장의 길이 분포", "라벨 문장은 들어 있지 않습니다",
                 "좁은 사례 7건을 더하고 기존 사례 10건의 인용 조문을 고쳤으며(그중 3건은 조문 순서만 바꿈, 7건은 예방수칙도 고침)",
                 "라벨 조문 집계를 보고 골랐고", "예방수칙·결과 구절 21개(문장으로 나누면 39문장) 가운데 공백을 넣어 세면 4문장, 빼고 세면 1문장",
                 "파일 전체 130개(196문장) 가운데 각각 9문장과 3문장",
                 "big-outcome 가지(big-exl3에서 갈라진 가지)", "174개 중 165개", "123개에 결과 구절",
                 f"sha256 {a.V24_SOURCE_SHA256[:12]}…", "`author_note`의 근거를 설명한 한 문장만 조립 단계에서",
                 "근거를 설명한 문장은 조립 단계에서 사실에 맞게 고쳤고"):
        assert fact in readme, fact
    path = tmp_path / "assets.json"
    path.write_text(assets, encoding="utf-8")
    a.check_casebook_declared(path, V24)
    item = next(i for i in json.loads(assets)["assets"] if "caselib.json" in i["name"])
    assert "v2.4" in item["name"] and all(h in item["revision"] for h in (a.V24_SHA256, a.V24_SOURCE_SHA256, a.V23_SHA256,
                                                                          a.CLEAN_SHA256, a.V2_SHA256))
    assert "서로 다른 조문 50개(사례별 인용 94건)" in item["revision"] and item["source"].count("사례집 v2.4는") == 1


def _v24_tampered(tmp_path, change, meta=None):
    data = json.loads(V24.read_text(encoding="utf-8"))
    if change is not None:
        change(data["cases"])
    if meta:
        data.update(meta)
    path = tmp_path / "caselib_v24_tampered.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.mark.parametrize("name, change, meta, message", [
    ("outcome", lambda cs: _by_id(cs, "FH-EDGE").update(outcome="바뀐 결과 문장이다."), None, "outcome changed"),
    ("match", lambda cs: _by_id(cs, "ST-FLOOR")["match"].setdefault("any", []).append("x"), None, "match"),
    ("prevention", lambda cs: _by_id(cs, "FH-EDGE").update(prevention="바뀐 예방수칙이다."), None, "changed prevention"),
    ("articles", lambda cs: _by_id(cs, "FH-EDGE").update(articles=["OSH-43", "OSH-13"]), None, "changed articles"),
    ("narrow_after_broad", lambda cs: cs.append(cs.pop(cs.index(_by_id(cs, "EL-PANEL")))), None, "right before"),
    ("dropped", lambda cs: cs.remove(_by_id(cs, "SL-LOOSE")), None, "added cases"),
    ("written", None, {"written": "2026-12-01 (v2.4)"}, "written field"),
])
def test_the_v24_facts_guard_stops_a_file_that_is_not_v24(tmp_path, name, change, meta, message):
    with pytest.raises(a.asm.AssembleError, match=message):
        a.casebook_v24_facts(_v24_tampered(tmp_path, change, meta))


def test_the_v24_facts_guard_checks_the_base():
    with pytest.raises(a.asm.AssembleError, match="not casebook v2.3"):
        a.casebook_v24_facts(V24, base=SOURCE)


def test_the_v23_statement_is_still_the_one_12c76d0_produced(tmp_path):
    """Adding v2.4 changed nothing the v2.3 ZIP (8b6806bf...) says: its README/assets from 12c76d0's code, run in a
    process of its own on an archive of that commit, equal today's."""
    import sys
    import tarfile
    try:
        archive = subprocess.run(["git", "-C", str(REPO), "archive", "12c76d0", "big", "kw", "tools", "submission_v1t",
                                  "submission_template"], check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("commit 12c76d0 not reachable")
    old = tmp_path / "old"
    old.mkdir()
    (tmp_path / "old.tar").write_bytes(archive)
    with tarfile.open(tmp_path / "old.tar") as tar:
        tar.extractall(old, filter="data")
    # the base README27.md may change (settings bundle wording, 6a916ce); the v2.3 edits on top of it may not
    (old / "big" / "README27.md").write_bytes((REPO / "big" / "README27.md").read_bytes())
    script = ("import sys, json; sys.path.insert(0, sys.argv[1]); sys.dont_write_bytecode = True\n"
              "from big import assemble27 as a\n"
              "r, s = a.outcome_statement(a.CASELIB_V23, a.ASSETS)\n"
              "sys.stdout.write(json.dumps([r, s]))\n")
    done = subprocess.run([sys.executable, "-c", script, str(old)], capture_output=True, text=True, cwd=str(old),
                          env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
    assert done.returncode == 0, done.stderr[-2000:]
    then = json.loads(done.stdout)
    assert list(a.outcome_statement(V23, a.ASSETS)) == then
