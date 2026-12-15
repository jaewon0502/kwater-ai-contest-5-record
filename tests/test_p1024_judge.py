"""tools/p1024_judge.py (02_검증/머리줄1024_3fold_20261201/prereg_p1024_3fold.md) on the 52.19 OOF raws: the OOF itself as
the candidate changes nothing and fails; missing photos or a drifted control make the judgement invalid.

    KW_DATA_DIR=<abs data> .venv/bin/python -m pytest tests/test_p1024_judge.py -q
"""
import json

import pytest

from kw.rt.codes import MAJOR_CODES
from tools import e1_tiles_judge as e
from tools import p1024_judge as pj

HAVE = all((e.OOF / f"f{k}" / "hdr" / "raw.jsonl").is_file() for k in range(3))
pytestmark = pytest.mark.skipif(not HAVE, reason="27B OOF 기록이 없습니다")
RAWS = {str(k): str(e.OOF / f"f{k}" / "hdr" / "raw.jsonl") for k in range(3)}


def test_oof_as_candidate_is_zero_and_fails():
    rep = pj.judge(RAWS, [e.OOF / "f0" / "hdr" / "raw.jsonl"])
    assert rep["verdict"] == "fail" and rep["strict"]["diff"] == 0 and rep["lenient"]["diff"] == 0
    assert rep["controls"][0]["ok"] and rep["controls"][0]["mean_abs_dp"] == 0
    d6 = rep["reading_d6"]["fire_explosion"]
    assert d6["all"]["base"] == d6["all"]["cand"] and d6["downscaled_gt2x"]["base"]["positives"] > 0
    assert rep["exploratory_selective_1024"]["strict_diff"] == 0


def test_missing_or_drift_is_invalid(tmp_path):
    recs = [json.loads(l) for l in (e.OOF / "f1" / "hdr" / "raw.jsonl").read_text().splitlines() if l.strip()]
    short = tmp_path / "f1.jsonl"
    short.write_text("".join(json.dumps(r) + "\n" for r in recs[1:]))
    rep = pj.judge(dict(RAWS, **{"1": str(short)}))
    assert rep["verdict"] == "invalid" and rep["n_missing"] == 1
    flat = tmp_path / "flat.jsonl"
    flat.write_text("".join(json.dumps(dict(r, header_probs={c: 0.5 for c in MAJOR_CODES})) + "\n" for r in recs[:60]))
    assert pj.judge(RAWS, [flat])["verdict"] == "invalid"
