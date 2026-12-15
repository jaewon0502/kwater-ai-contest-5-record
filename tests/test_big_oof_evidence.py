"""big/oof_evidence27.py: OOF evidence rows through the runtime's own post-processing (no photo, no label)."""
import json

import pytest

from big import oof_evidence27 as ev
from kw.rt import header as kh
from kw.rt.config import RuntimeConfig
from kw.rt.postprocess import GENERIC_EVIDENCE

BODY = ('{"scene_state":"hazard","hazards":[{"code":"slip_trip","evidence":"바닥에 케이블이 널려 있다.",'
        '"prevention":"케이블을 정리한다."}],"scene_note":"작업 구역."}')


def raw(image_id, codes, body=BODY):
    return {"image_id": image_id, "text": kh.build_header(codes) + body, "header_probs": {"slip_trip": 0.9},
            "error": ""}


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "kw_config.json"
    path.write_text(json.dumps({"max_new_tokens": 600}), encoding="utf-8")
    return RuntimeConfig.load(path)


def test_rows_follow_the_runtime_line_and_flag_generic_evidence(cfg):
    raws = {0: [raw("a" * 32, ["slip_trip", "fall_height"])], 1: [raw("b" * 32, [])]}
    idmap, fold_of = {"a" * 32: "S1", "b" * 32: "S2"}, {"S1": 0, "S2": 1}
    rows, codes, counts = ev.build(raws, idmap, fold_of, cfg)
    by_code = {r["code"]: r for r in rows}
    assert by_code["slip_trip"]["evidence"] == "바닥에 케이블이 널려 있다." and not by_code["slip_trip"]["generic"]
    assert by_code["fall_height"]["generic"] and by_code["fall_height"]["evidence"] == GENERIC_EVIDENCE["fall_height"]
    assert set(codes["S1"]) == {"slip_trip", "fall_height"} and codes["S2"] == []
    assert counts["photos"] == 2 and counts["items"] == 2 and counts["generic"] == 1


@pytest.mark.parametrize("idmap, fold_of, raws", [
    ({}, {}, {0: [raw("a" * 32, [])]}),                                          # not in the id map
    ({"a" * 32: "S1"}, {"S1": 1}, {0: [raw("a" * 32, [])]}),                     # not out of fold
    ({"a" * 32: "S1"}, {"S1": 0}, {0: [raw("a" * 32, []), raw("a" * 32, [])]}),  # repeated
])
def test_inconsistent_inputs_stop_the_build(cfg, idmap, fold_of, raws):
    with pytest.raises(ev.EvidenceError):
        ev.build(raws, idmap, fold_of, cfg)


def test_header_probs_are_compared_with_the_header_only_run(cfg):
    a, b = raw("a" * 32, ["slip_trip"]), raw("b" * 32, [])
    hdr = [dict(a), dict(b, header_probs={"slip_trip": 0.1})]
    _, _, counts = ev.build({0: [a, b]}, {"a" * 32: "S1", "b" * 32: "S2"}, {"S1": 0, "S2": 0}, cfg, {0: hdr})
    assert counts["header_vs_header_only"] == {"identical": 1, "different": 1, "missing": 0}


def test_cli_writes_three_files_and_prints_counts_only(tmp_path, capsys):
    (tmp_path / "r0.jsonl").write_text(json.dumps(raw("a" * 32, ["slip_trip"]), ensure_ascii=False) + "\n", encoding="utf-8")
    (tmp_path / "idmap.csv").write_text("image_id,sample_id,fold\n" + "a" * 32 + ",S1,0\n", encoding="utf-8")
    (tmp_path / "folds.json").write_text(json.dumps({"fold_of": {"S1": 0}}), encoding="utf-8")
    (tmp_path / "kw_config.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "out"
    assert ev.main(["--raw", f"0={tmp_path / 'r0.jsonl'}", "--idmap", str(tmp_path / "idmap.csv"), "--folds",
                    str(tmp_path / "folds.json"), "--config", str(tmp_path / "kw_config.json"), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "케이블" not in printed and json.loads(printed)["items"] == 1
    assert {p.name for p in out.iterdir()} == {"oof_evidence.jsonl", "oof_codes.json", "oof_evidence.json"}
