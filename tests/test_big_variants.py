"""big/assemble27 --text-mode: the min_text / normal variants of the 27B ZIP (Phase 0-2) ship no casebook, say so at
the top of the README, and keep no assets.json hash line for a file they do not carry."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from big import assemble27  # noqa: E402
from tools.assemble_submission import AssembleError  # noqa: E402


@pytest.mark.parametrize("mode", ["min_text", "normal"])
def test_variant_readme_puts_the_note_after_the_title(mode):
    text = assemble27.variant_readme(mode)
    lines = text.split("\n")
    assert lines[0] == assemble27.README.read_text(encoding="utf-8").split("\n")[0]
    assert f"`{mode}`" in lines[2] and "caselib.json`은 싣지 않으며" in lines[2]
    assert text.endswith(assemble27.README.read_text(encoding="utf-8").split("\n", 1)[1])


def test_variant_assets_drop_the_shipped_casebook_hash_only():
    template = assemble27.ASSETS.read_text(encoding="utf-8")
    shipped = assemble27.SHIPPED_HASH.findall(template)
    assert ("caselib.json", shipped[[n for n, _ in shipped].index("caselib.json")][1]) in shipped
    for mode in ("min_text", "normal"):
        variant = assemble27.variant_assets(mode, assemble27.ASSETS)
        names = [n for n, _ in assemble27.SHIPPED_HASH.findall(variant)]
        assert "caselib.json" not in names and len(names) == len(shipped) - 1
        data = json.loads(variant)
        assert re.search(r"kwater_27b_v2_det\) 제출물의 caselib\.json, 이 판에는 싣지 않음, sha256:[0-9a-f]{64}", variant)
        book = [a for a in data["assets"] if "caselib.json" in a["name"]]
        assert len(book) == 1 and book[0]["use"].startswith(f"이 판(문장 모드 {mode})에서는 싣지도 쓰지도 않음")
        others = [a for a in data["assets"] if "caselib.json" not in a["name"]]
        assert others == [a for a in json.loads(template)["assets"] if "caselib.json" not in a["name"]]
    assert assemble27.variant_assets("caselib2", assemble27.ASSETS) == template


def test_build_refuses_an_unknown_text_mode(tmp_path):
    with pytest.raises(AssembleError, match="text_mode"):
        assemble27.build(tmp_path / "out", tmp_path, None, tmp_path, tmp_path / "t.tar", {}, text_mode="caselib")
