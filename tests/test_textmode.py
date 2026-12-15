"""Text modes keep classification identical and every line valid under the organiser's checker."""
import json

import pytest

from kw import kitcheck
from kw.paths import VAL_DIR
from kw.rt import header, textmode
from kw.rt.config import RuntimeConfig

BENCH = VAL_DIR / "bench200"


def load_truth():
    path = BENCH / "truth.jsonl"
    if not path.exists():
        pytest.skip("data/val/bench200 not built")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def classification(line):
    return (line["image_id"], line["status"], tuple(line["hazards"]),
            json.dumps({c: h["risk_level"] for c, h in line["hazards"].items()}, sort_keys=True))


def options(mode, lines):
    """min_lowconf needs header thresholds and recorded P(Y); the truth lines get made-up ones.
    caselib needs a casebook: the shipped one (submission_v1t/caselib_v1.json)."""
    if mode == getattr(textmode, "CASELIB", None):
        from kw.paths import REPO
        return {"casebook": textmode.load_casebook(REPO / "submission_v1t" / "caselib_v1.json")}
    if mode == getattr(textmode, "CASELIB2", None):
        from kw.paths import REPO
        from kw.rt import postprocess
        return {"casebook": textmode.load_casebook2(REPO / "submission_v1t" / "caselib_v2.json"),
                "generic": tuple(postprocess.GENERIC_EVIDENCE.values())}
    probs = {l["image_id"]: {code: (k % 9 + 1) / 10 for code in l["hazards"]} for k, l in enumerate(lines)}
    if mode == getattr(textmode, "CASELIB2_OUTCOME", None):
        from kw.paths import REPO
        from kw.rt import postprocess
        book = REPO / "submission_v1t" / "caselib_v2_outcome.json"            # the shipped one, gated as the 27B ZIP
        return {"casebook": textmode.load_casebook_for(mode, book), "generic": tuple(postprocess.GENERIC_EVIDENCE.values()),
                "probs": probs, "outcome_min_prob": 0.5}
    if mode != textmode.MIN_LOWCONF:
        return {}
    return {"probs": probs, "thresholds": header.effective_thresholds(RuntimeConfig(header_thresholds={"fall_height": 0.3}))}


@pytest.mark.parametrize("mode", textmode.MODES)
def test_mode_keeps_classification_and_validity(tmp_path, mode):
    lines = load_truth()
    new, summary = textmode.apply(lines, mode, **options(mode, lines))
    assert [classification(a) for a in lines] == [classification(b) for b in new]
    out = tmp_path / "output"
    out.mkdir()
    (out / "submission.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in new),
                                          encoding="utf-8")
    kit = kitcheck.run_kit_script(BENCH, out)
    assert kit.all_valid and kit.valid == len(lines) == 200, kit.stdout
    assert lines == load_truth()          # input untouched
    assert summary["mode"] == mode


def test_min_text_removes_all_content():
    new, summary = textmode.apply(load_truth(), "min_text")
    for line in new:
        for item in line["hazards"].values():
            assert item["evidence"] == item["prevention"] == textmode.MIN_TEXT
            assert "references" not in item
        if line["status"] == "no_visible_hazard":
            assert line["scene_evidence"] == textmode.MIN_TEXT
    assert summary["texts_replaced"] > 0 and summary["references_removed"] > 0


def test_no_refs_keeps_texts():
    lines = load_truth()
    new, _ = textmode.apply(lines, "no_refs")
    for a, b in zip(lines, new):
        for code, item in b["hazards"].items():
            assert "references" not in item
            assert item["evidence"] == a["hazards"][code]["evidence"]
            assert item["prevention"] == a["hazards"][code]["prevention"]
        assert b.get("scene_evidence") == a.get("scene_evidence")


def test_min_scene_touches_only_no_visible_text():
    lines = load_truth()
    new, summary = textmode.apply(lines, "min_scene")
    n_clear = sum(1 for l in lines if l["status"] == "no_visible_hazard")
    assert summary["texts_replaced"] == n_clear > 0
    for a, b in zip(lines, new):
        if a["status"] == "hazard":
            assert a == b
        else:
            assert b["scene_evidence"] == textmode.MIN_TEXT


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        textmode.apply([], "shout")
