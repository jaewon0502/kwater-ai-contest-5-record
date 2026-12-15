"""text_mode through the real entry point: classification unchanged, every line valid, texts rewritten."""
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

from kw import kitcheck
from kw.paths import KIT_SAMPLE_INPUT, REPO
from kw.rt import fakes, header, textmode
from kw.rt.config import RuntimeConfig

pytestmark = pytest.mark.skipif(not (KIT_SAMPLE_INPUT / "images").is_dir(), reason="kit sample photos not present")


def assemble(tmp_path, mode, **config):
    out = tmp_path / f"sub_{mode}"
    cmd = [sys.executable, "-B", str(REPO / "tools" / "assemble_submission.py"), "--out", str(out),
           "--fake-model", "echo-v1h", "--no-wheelhouse", "--config-json", json.dumps({"text_mode": mode, **config})]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out


def run_main(sub, tmp_path, name):
    out = tmp_path / f"out_{name}"
    out.mkdir()
    env = {**os.environ, "HOME": str(tmp_path), "TMPDIR": str(tmp_path), "KWATER_SEED": "42", "PYTHONHASHSEED": "42"}
    proc = subprocess.run([sys.executable, "main.py", "--input-dir", str(KIT_SAMPLE_INPUT), "--output-dir", str(out)],
                          cwd=sub, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert sorted(os.listdir(out)) == ["submission.jsonl"]
    kit = kitcheck.run_kit_script(KIT_SAMPLE_INPUT, out)
    assert kit.all_valid and kit.valid == 10, kit.stdout
    lines = [json.loads(l) for l in (out / "submission.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return {l["image_id"]: l for l in lines}, proc.stdout


def classification(line):
    return line["status"], sorted(line["hazards"]), {c: h["risk_level"] for c, h in line["hazards"].items()}


@pytest.mark.parametrize("mode", ["min_text", "no_refs", "min_scene", textmode.AUGMENT, textmode.MIN_EVIDENCE])
def test_text_mode_end_to_end(tmp_path, mode):
    normal, _ = run_main(assemble(tmp_path, "normal"), tmp_path, "normal")
    moded, stdout = run_main(assemble(tmp_path, mode), tmp_path, mode)
    assert normal.keys() == moded.keys()
    assert any(l["status"] == "hazard" for l in normal.values()), "fake model produced no hazard; test is vacuous"
    for image_id, line in moded.items():
        assert classification(line) == classification(normal[image_id])
        for code, item in line["hazards"].items():
            if mode == "min_text":
                assert item["evidence"] == item["prevention"] == textmode.MIN_TEXT
            if mode in ("min_text", "no_refs"):
                assert "references" not in item
            if mode == textmode.MIN_EVIDENCE:
                before = normal[image_id]["hazards"][code]
                assert item == dict(before, evidence=textmode.MIN_TEXT)
            if mode == textmode.AUGMENT:
                before = normal[image_id]["hazards"][code]
                assert item["evidence"].startswith(before["evidence"])
                assert item["prevention"].startswith(before["prevention"])
                assert item.get("references") == before.get("references")
        if line["status"] == "no_visible_hazard" and mode in ("min_text", "min_scene"):
            assert line["scene_evidence"] == textmode.MIN_TEXT
        if mode in (textmode.AUGMENT, textmode.MIN_EVIDENCE) and line["status"] == "no_visible_hazard":
            assert line == normal[image_id]
    if mode == textmode.AUGMENT:      # the fake's prevention lacks the measure nouns of some cited articles
        assert moded != normal
    assert f"문장 모드 {mode}" in stdout


def test_normal_mode_prints_nothing_about_text_mode(tmp_path):
    _, stdout = run_main(assemble(tmp_path, "normal"), tmp_path, "normal")
    assert "문장 모드" not in stdout


def test_min_lowconf_end_to_end(tmp_path):
    """Through main.py (generation in the forked child, records sent through the pipe): echo-v1h records
    P(Y) 0.9 for every code it writes, so r = 0.9 / threshold of the code, and the items below the median of
    the ten photos' items lose evidence and prevention. Codes, risk levels and references stay."""
    thresholds = json.loads((REPO / "colab" / "v1" / "v1b.json").read_text(encoding="utf-8"))["config"]["normal"]["header_thresholds"]
    normal, _ = run_main(assemble(tmp_path, "normal", header_thresholds=thresholds), tmp_path, "normal")
    moded, stdout = run_main(assemble(tmp_path, textmode.MIN_LOWCONF, header_thresholds=thresholds), tmp_path, "lowconf")
    effective = header.effective_thresholds(RuntimeConfig(header_thresholds=thresholds))
    ratios = {(image_id, code): 0.9 / effective[code] for image_id in normal
              for code in fakes.expected_codes(image_id, RuntimeConfig())}
    assert sorted(ratios) == sorted((i, c) for i, l in normal.items() for c in l["hazards"])
    median = statistics.median(ratios.values())
    low = {key for key, value in ratios.items() if value < median}
    assert 0 < len(low) < len(ratios), "test is vacuous"
    for image_id, line in moded.items():
        assert classification(line) == classification(normal[image_id])
        for code, item in line["hazards"].items():
            before = normal[image_id]["hazards"][code]
            if (image_id, code) in low:
                assert item == dict(before, evidence=textmode.MIN_TEXT, prevention=textmode.MIN_TEXT)
            else:
                assert item == before
        if line["status"] == "no_visible_hazard":
            assert line == normal[image_id]
    assert f"문장 모드 {textmode.MIN_LOWCONF}: 위험 항목 {len(ratios)}개 중" in stdout
    assert f"낮은 {len(low)}개의" in stdout
