"""big/oof_agree27.py: the stop rule of the full-answer OOF against the header-only OOF (numbers only)."""
import json

from big import oof_agree27 as ag

TH = {"a": 0.3, "b": 0.5}


def rows(probs):
    return {f"{i:032x}": p for i, p in enumerate(probs)}


def test_small_noise_agrees_and_counts_flips():
    ref = rows([{"a": 0.2, "b": 0.6}] * 10)
    run = rows([{"a": 0.21, "b": 0.6}] * 9 + [{"a": 0.31, "b": 0.6}])
    res = ag.agreement(run, ref, TH)
    assert res["verdict"] == "agree" and res["flips"] == 1 and res["cells"] == 20
    assert res["mean_abs_dp"] == round((9 * 0.01 + 0.11) / 20, 6)


def test_large_mean_difference_stops():
    res = ag.agreement(rows([{"a": 0.9, "b": 0.0}] * 5), rows([{"a": 0.1, "b": 0.0}] * 5), TH)
    assert res["verdict"] == "stop" and res["mean_abs_dp"] > ag.MAX_MEAN_DP


def test_many_flips_stop_even_with_a_small_mean():
    ref = rows([{"a": 0.299, "b": 0.499}] * 10)
    run = rows([{"a": 0.301, "b": 0.501}] * 10)
    res = ag.agreement(run, ref, TH)
    assert res["mean_abs_dp"] < ag.MAX_MEAN_DP and res["flips"] == 20 and res["verdict"] == "stop"


def test_missing_photos_stop():
    ref = rows([{"a": 0.2, "b": 0.6}] * 10)
    run = dict(list(rows([{"a": 0.2, "b": 0.6}] * 10).items())[:8])
    assert ag.agreement(run, ref, TH)["verdict"] == "stop"


def test_cli_exit_codes(tmp_path):
    def write(path, probs):
        path.write_text("".join(json.dumps({"image_id": i, "header_probs": p}) + "\n" for i, p in rows(probs).items()))
    write(tmp_path / "ref.jsonl", [{"a": 0.2, "b": 0.6}] * 4)
    write(tmp_path / "ok.jsonl", [{"a": 0.2, "b": 0.6}] * 4)
    write(tmp_path / "bad.jsonl", [{"a": 0.9, "b": 0.1}] * 4)
    (tmp_path / "th.json").write_text(json.dumps(TH))
    args = ["--ref", str(tmp_path / "ref.jsonl"), "--thresholds", str(tmp_path / "th.json"), "--out", str(tmp_path / "o.json")]
    assert ag.main(["--run", str(tmp_path / "ok.jsonl")] + args) == 0
    assert ag.main(["--run", str(tmp_path / "bad.jsonl")] + args) == 3
