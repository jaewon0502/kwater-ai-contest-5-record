"""big/assemble27 --docs j: the J documents (README27_j.md, assets27_j.template.json) for the two J ZIPs, text modes
caselib2_refs (casebook v2.4, references only) and min_text (no casebook). CPU only, no model files.

    .venv/bin/python -m pytest -p no:cacheprovider tests/test_assemble27_docs_j.py
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from big import assemble27 as a  # noqa: E402
from tools.assemble_submission import AssembleError  # noqa: E402

# the Mac folder the two ZIPs are built from (its small files are checked against the hash lines when it is there)
J_MAC = ROOT.parent / "06_코드_big" / "dist" / "p10_b200" / "j_mac" / "submission"


def _statement(mode):
    caselib = a.CASELIB_V24 if mode == "caselib2_refs" else None
    return a.j_statement(mode, caselib, a.ASSETS_J)


@pytest.mark.parametrize("mode", ["caselib2_refs", "min_text"])
def test_render_leaves_no_marker_or_token(mode):
    readme, assets, _ = _statement(mode)
    for left in ("<!--", "-->", "@@"):
        assert left not in readme
    json.loads(assets)
    assert readme.split("\n")[0] == a.README_J.read_text(encoding="utf-8").split("\n")[0]
    # the only fill mark either may keep is the rehearsal line, and --zip refuses it (unfilled_placeholders)
    marks = [p for p in a.PLACEHOLDERS if p in readme or p in assets]
    assert marks in ([], ["<<채울 것"])


def test_each_mode_keeps_only_its_own_blocks():
    refs, _, _ = _statement("caselib2_refs")
    mint, _, _ = _statement("min_text")
    assert "이 판의 문장 모드는 `min_text`" in mint.split("\n")[2]
    assert "이 판의 문장 모드는" not in refs
    assert "| `text_mode`, `caselib_file` | `caselib2_refs`, `caselib.json` |" in refs
    assert "| `text_mode` | `min_text` |" in mint and "caselib_file" not in mint
    assert "| `caselib.json` |" in refs and "| `caselib.json` |" not in mint
    assert "사례 66건" in refs and "v2.4" not in mint
    # everything outside the blocks is shared: the two texts agree on the sections both carry
    for heading in ("## 구성", "## 동작 방식", "## 결정성", "## 설정", "## 학습", "## 알려진 한계", "## 출처와 라이선스",
                    "## 생성형 AI 사용"):
        assert refs.count(heading) == 1 and mint.count(heading) == 1


def test_refs_readme_states_the_v24_provenance():
    refs, _, _ = _statement("caselib2_refs")
    facts = a.casebook_v24_facts(a.CASELIB_V24)
    assert a.v24_provenance(facts) in refs
    assert f"인용 조문 {facts['articles_distinct']}개·{facts['article_citations']}건" in refs
    assert a.V24_SOURCE_SHA256[:12] in refs


def test_refs_assets_declare_the_shipped_v24_casebook():
    _, assets, caselib = _statement("caselib2_refs")
    digest = hashlib.sha256(Path(caselib).read_bytes()).hexdigest()
    assert digest == a.V24_SHA256
    data = json.loads(assets)
    book = [i for i in data["assets"] if "caselib.json" in i["name"]]
    assert len(book) == 1 and book[0]["name"] == a.J_CASEBOOK_NAME
    assert f"제출물 caselib.json sha256:{digest}" in book[0]["revision"]
    assert "caselib2_refs" in book[0]["use"] and "예방수칙과 결과 구절은 쓰지 않" in book[0]["use"]


def test_min_text_assets_drop_the_casebook_and_nothing_else():
    _, refs, _ = _statement("caselib2_refs")
    _, mint, caselib = _statement("min_text")
    assert caselib is None
    assert "caselib.json" not in mint
    keep = lambda text: [i for i in json.loads(text)["assets"] if "caselib.json" not in i["name"]]   # noqa: E731
    assert keep(mint) == keep(refs) == json.loads(mint)["assets"]
    names = [n for n, _ in a.SHIPPED_HASH.findall(mint)]
    assert "caselib.json" not in names and len(names) == len(a.SHIPPED_HASH.findall(refs)) - 1


def test_assets_name_every_shipped_model():
    _, assets, _ = _statement("caselib2_refs")
    names = [n for n, _ in a.SHIPPED_HASH.findall(assets)]
    for rel in ("adapter/adapter_model.safetensors", "members/noext/adapter_model.safetensors", "knn/corpus.npz",
                "knn/siglip2/model.safetensors", "knn/siglip2/config.json", "model/model-00002-of-00002.safetensors",
                "model/model.safetensors.index.json", "system_prompt.txt", "laws.jsonl", "caselib.json"):
        assert rel in names, rel
    assert "siglip2-so400m-patch16-512" in assets                  # vision_declarations looks for this name


@pytest.mark.skipif(not J_MAC.is_dir(), reason="the Mac J folder is not on this machine")
@pytest.mark.parametrize("mode", ["caselib2_refs", "min_text"])
def test_hash_lines_match_the_mac_folder(mode):
    _, assets, _ = _statement(mode)
    for rel, want in sorted(set(a.SHIPPED_HASH.findall(assets))):
        path = J_MAC / rel
        assert path.is_file(), rel
        if path.stat().st_size > 1_000_000_000:                   # the model shards: checked by --zip
            continue
        assert hashlib.sha256(path.read_bytes()).hexdigest() == want, rel


def test_refs_needs_casebook_v24():
    with pytest.raises(AssembleError, match="v2.4"):
        a.j_statement("caselib2_refs", a.CASELIB, a.ASSETS_J)


@pytest.mark.parametrize("mode", ["caselib2", "caselib2_outcome", "normal"])
def test_other_modes_are_refused(mode, tmp_path):
    with pytest.raises(AssembleError, match="--docs j"):
        a.render_j_readme(mode)
    with pytest.raises(AssembleError, match="--docs j"):
        a.build(tmp_path / "out", tmp_path, None, tmp_path, tmp_path / "t.tar", {}, text_mode=mode, docs="j")


def test_build_refuses_unknown_docs(tmp_path):
    with pytest.raises(AssembleError, match="docs"):
        a.build(tmp_path / "out", tmp_path, None, tmp_path, tmp_path / "t.tar", {}, docs="v3")


def test_render_refuses_bad_templates(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# t\n<!--refs-->\nA @@X@@\n<!--/refs-->\nB<!--min_text--> c<!--/min_text-->\n", encoding="utf-8")
    assert a.render_j_readme("caselib2_refs", {"X": 1}, readme) == "# t\nA 1\nB\n"
    assert a.render_j_readme("min_text", {}, readme) == "# t\nB c\n"
    with pytest.raises(AssembleError, match="no value"):
        a.render_j_readme("caselib2_refs", {}, readme)
    with pytest.raises(AssembleError, match="nobody asked"):
        a.render_j_readme("min_text", {"X": 1}, readme)
    readme.write_text("# t\n<!--other-->\nA\n<!--/other-->\n", encoding="utf-8")
    with pytest.raises(AssembleError, match="unknown blocks"):
        a.render_j_readme("min_text", {}, readme)
    readme.write_text("# t\n<!--refs-->\nA\n", encoding="utf-8")
    with pytest.raises(AssembleError, match="marker"):
        a.render_j_readme("min_text", {}, readme)
