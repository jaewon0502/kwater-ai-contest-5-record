"""Fall distillation (02_검증/증류_추락_20261201/prereg_distill_fall.md): tools/distill_targets.py and
tools/distill_gate.py on the provided rows and the 52.19 fold-0 OOF raw (skipped when the data is not on this Mac).

    KW_DATA_DIR=../06_코드/data .venv/bin/python -m pytest tests/test_distill.py -q
"""
import csv
import json

import pytest

from kw import paths
from kw import soft_targets as soft
from kw.rt import header
from kw.rt.codes import MAJOR_CODES
from tools import distill_gate as dg
from tools import distill_targets as dt

TRAIN = paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl"
HAVE = TRAIN.is_file() and (paths.VAL_DIR / "idmap.csv").is_file() and dg.OOF_F0.is_file()
pytestmark = pytest.mark.skipif(not HAVE, reason="제공 학습 행·idmap·27B OOF 가 없습니다")


def _rows():
    from kw.train_lora import decision_answers, load_rows
    rows = load_rows(TRAIN)
    fall = list(header.header_codes()).index("fall_height")
    return rows, {r["sample_id"]: a[fall] for r, a in zip(rows, decision_answers(rows))}


def _image_ids():
    with open(paths.VAL_DIR / "idmap.csv", encoding="utf-8") as f:
        return {r["sample_id"]: r["image_id"] for r in csv.DictReader(f)}


def test_targets_mix_label_and_claude_and_keep_fewshot_hard(tmp_path):
    rows, fall = _rows()
    img = _image_ids()
    pos = [s for s in fall if fall[s]][:3]
    neg = [s for s in fall if not fall[s]][:3]
    claude = tmp_path / "p.jsonl"
    claude.write_text("".join(json.dumps({"image_id": img[s], "p_fall": p}) + "\n"
                              for s, p in zip(pos + neg, (0.5, 0.0, 1.0, 0.9, 0.0, 0.2))))
    hard = tmp_path / "hard.txt"
    hard.write_text(f"# few-shot\n{img[pos[2]]}\n{neg[2]}\n")
    lines, summary = dt.build(claude, TRAIN, hard)
    got = {x["sample_id"]: x["targets"]["fall_height"] for x in lines}
    assert got == {pos[0]: pytest.approx(0.85), pos[1]: pytest.approx(0.7), neg[0]: pytest.approx(0.27), neg[1]: 0.0}
    assert summary["hard_ids"] == 2 and summary["hard_with_p"] == 2 and summary["lines"] == 4
    out = tmp_path / "soft.jsonl"
    out.write_text("".join(json.dumps(x) + "\n" for x in lines))
    from kw.train_lora import decision_answers
    with pytest.raises(ValueError):
        soft.load_soft_targets(out, rows, decision_answers(rows), header.header_codes())
    t, _ = soft.load_soft_targets(out, rows, decision_answers(rows), header.header_codes(), allow_positive_below_one=True)
    assert len(t) == 4


@pytest.mark.parametrize("line", [{"image_id": "nope", "p_fall": 0.5}, {"sample_id": "S16C002", "p_fall": 1.5},
                                  {"sample_id": "S16C002", "p_fall": True}])
def test_targets_refuse_bad_lines(tmp_path, line):
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps(line) + "\n")
    with pytest.raises(SystemExit):
        dt.build(p, TRAIN)


def _raw(path, recs):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return path


def _oof():
    return [json.loads(l) for l in dg.OOF_F0.read_text().splitlines() if l.strip()]


def test_gate_same_adapters_fail_and_oracle_fall_passes(tmp_path):
    recs = _oof()
    same = dg.judge(dg.OOF_F0, dg.OOF_F0, dg.OOF_F0)
    assert same["verdict"] == "fail" and same["fall_ap_points_diff"] == 0 and same["strict_diff"] == 0
    truth = {}
    for line in (paths.VAL_DIR / "all" / "truth.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            truth[r["image_id"]] = set(r.get("hazards") or {})
    oracle = [dict(r, header_probs=dict(r["header_probs"], fall_height=0.99 if "fall_height" in truth[r["image_id"]] else 0.01))
              for r in recs]
    rep = dg.judge(dg.OOF_F0, dg.OOF_F0, _raw(tmp_path / "o.jsonl", oracle))
    assert rep["verdict"] == "pass" and rep["fall_ap_points_diff"] > 0.25 and rep["fall_f1_diff"] > 0
    assert min(rep["other_code_points"].values()) >= -0.5     # other codes move only through the at-most-3-codes rule


def test_gate_invalid_on_drift_or_missing(tmp_path):
    recs = _oof()
    flat = _raw(tmp_path / "flat.jsonl", [dict(r, header_probs={c: 0.5 for c in MAJOR_CODES}) for r in recs])
    assert dg.judge(flat, dg.OOF_F0, dg.OOF_F0)["verdict"] == "invalid"
    short = _raw(tmp_path / "short.jsonl", recs[1:])
    assert dg.judge(dg.OOF_F0, dg.OOF_F0, short)["verdict"] == "invalid"
