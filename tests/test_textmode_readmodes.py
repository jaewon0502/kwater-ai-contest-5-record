"""Reading text modes of Q19 (Q8 ③ ④): min_evidence and min_lowconf blank texts and change nothing else.

Unit tests build lines by hand. The end-to-end tests read the v1b rehearsal output (bench200) with its recorded
header probabilities and B's out-of-fold outputs (1,045 photos) under KW_DATA_DIR, and skip when those are absent.
"""
import copy
import json
import math
import sys
from types import SimpleNamespace

import pytest

from kw import formatcheck, paths
from kw.rt import header, runner, textmode
from kw.rt.config import RuntimeConfig
from kw.rt.postprocess import dump_line, line_problem
from kw.rt.risk import build_risk_level

MEV, MLC, MIN = textmode.MIN_EVIDENCE, textmode.MIN_LOWCONF, textmode.MIN_TEXT
V1B = json.loads((paths.REPO / "colab" / "v1" / "v1b.json").read_text(encoding="utf-8"))
V1B_THR = header.effective_thresholds(RuntimeConfig(header_thresholds=V1B["config"]["normal"]["header_thresholds"]))
B_RUNS = [paths.DATA / "expb" / "runs" / f"expB_v1h_v1c_f{k}" / "val_e3" for k in range(3)]
REHEARSAL = paths.DATA / "expb" / "rehearsal" / "v1b"
BENCH_OUT = REHEARSAL / "out_bench_normal_a" / "submission.jsonl"
BENCH_RAW = REHEARSAL / "dbg_bench_normal_a" / "raw.jsonl"
BENCH_IN = paths.VAL_DIR / "bench200"


def item(evidence="바닥 판재 아래로 큰 공간이 열려 있다.", prevention="안전난간을 설치한다.", laws=("OSH-43",), score=(3, 4)):
    out = {"evidence": evidence, "risk_level": build_risk_level(*score), "prevention": prevention}
    if laws is not None:
        out["references"] = [{"kind": "law", "id": law} for law in laws]
    return out


def hazard_line(hazards, n=0):
    return {"schema_version": "1.0", "image_id": f"{n:032x}", "status": "hazard", "hazards": hazards}


def clear_line(n=0):
    return {"schema_version": "1.0", "image_id": f"{n:032x}", "status": "no_visible_hazard", "hazards": {},
            "scene_evidence": "정리된 작업장 바닥이 보인다."}


def frame(line):
    """The line with every evidence / prevention text blanked: what must stay byte-identical."""
    line = copy.deepcopy(line)
    for it in line["hazards"].values():
        it["evidence"] = it["prevention"] = ""
    return dump_line(line)


def mixed_lines():
    return [
        clear_line(1),
        hazard_line({"fall_height": item(), "slip_trip": item(prevention="통로를 정리한다.", laws=("OSH-3",), score=(4, 2))}, 2),
        hazard_line({"other": item(evidence="굴착기 붐 아래에 작업자가 있다.", laws=("OSH-52", "OSH-14"))}, 3),
        hazard_line({"electrical_energy": item(evidence="분전함 문이 열려 있다.", laws=None)}, 4),
    ]


THR = {"fall_height": 0.2, "slip_trip": 0.4, "other": 0.1, "electrical_energy": 0.25}


def lowconf(lines, probs, thresholds=THR, check=None):
    return textmode.apply(lines, MLC, check=check, probs=probs, thresholds=thresholds)


def blanked(line):
    return {code for code, it in line["hazards"].items() if it["evidence"] == it["prevention"] == MIN}


# ------------------------------------------------------------------------------------- min_evidence

def test_min_evidence_blanks_only_the_evidence():
    lines = mixed_lines()
    before = copy.deepcopy(lines)
    new, summary = textmode.apply(lines, MEV, check=line_problem)
    assert lines == before                                        # input untouched
    for old, now in zip(lines, new):
        assert list(now) == list(old) and frame(now) == frame(old)
        if old["status"] == "no_visible_hazard":
            assert now == old
            continue
        for code, it in old["hazards"].items():
            assert now["hazards"][code]["evidence"] == MIN
            assert now["hazards"][code]["prevention"] == it["prevention"]
            assert now["hazards"][code].get("references") == it.get("references")
        assert line_problem(now) == ""
    assert (summary["items"], summary["items_changed"], summary["texts_replaced"], summary["lines_changed"]) == (4, 4, 4, 3)
    assert summary["references_removed"] == summary["lines_kept_on_error"] == 0
    assert textmode.describe(summary) == f"문장 모드 {MEV}: 위험 항목 4개 중 4개의 판단 근거를 비움 (그대로 둔 줄 0개)"


def test_min_evidence_keeps_a_broken_or_rejected_line():
    broken = hazard_line({"fall_height": item(evidence=None)}, 7)
    missing = hazard_line({"slip_trip": {k: v for k, v in item().items() if k != "evidence"}}, 8)
    lines = [broken, missing] + mixed_lines()
    new, summary = textmode.apply(lines, MEV)
    assert new[0] == broken and new[1] == missing and summary["lines_kept_on_error"] == 2
    new, summary = textmode.apply(mixed_lines(), MEV, check=lambda line: "가짜 사유" if line["image_id"].endswith("3") else "")
    assert new[2] == mixed_lines()[2] and new[1] != mixed_lines()[1] and summary["lines_kept_on_error"] == 1


# ------------------------------------------------------------------------------------- min_lowconf

def test_ratio_is_the_header_ranking_number():
    assert textmode.RATIO_FLOOR == header.RATIO_FLOOR
    assert textmode.ratio(0.5, 0.25) == 2.0
    assert textmode.ratio(0.3, 0.0) == 0.3 / header.RATIO_FLOOR           # threshold 0: the floor, as threshold_codes
    for bad in (None, True, "0.5", float("nan"), float("inf"), 10 ** 400):
        assert textmode.ratio(bad, 0.3) is None and textmode.ratio(0.3, bad) is None
    probs = {"fall_height": 0.9, "slip_trip": 0.5, "other": 0.4, "electrical_energy": 0.3}
    kept = header.threshold_codes(probs, THR, 4)
    assert kept == sorted(kept, key=lambda code: -textmode.ratio(probs[code], THR[code]))


def test_items_strictly_below_the_run_median_are_blanked():
    lines = mixed_lines()
    # r: fall_height 0.9/0.2 = 4.5, slip_trip 0.5/0.4 = 1.25, other 0.4/0.1 = 4.0, electrical 0.3/0.25 = 1.2
    probs = {lines[1]["image_id"]: {"fall_height": 0.9, "slip_trip": 0.5},
             lines[2]["image_id"]: {"other": 0.4}, lines[3]["image_id"]: {"electrical_energy": 0.3}}
    before = copy.deepcopy(lines)
    new, summary = lowconf(lines, probs, check=line_problem)
    assert lines == before
    assert [blanked(l) for l in new] == [set(), {"slip_trip"}, set(), {"electrical_energy"}]  # median (1.25 + 4) / 2
    for old, now in zip(lines, new):
        assert frame(now) == frame(old) and line_problem(now) == ""
        for code, it in now["hazards"].items():
            if code not in blanked(now):
                assert it == old["hazards"][code]
            assert it.get("references") == old["hazards"][code].get("references")
    assert summary["median_ratio"] == pytest.approx(2.625)
    assert (summary["items"], summary["items_ranked"], summary["items_unranked"], summary["items_below_median"],
            summary["items_changed"], summary["texts_replaced"], summary["lines_changed"]) == (4, 4, 0, 2, 2, 4, 2)
    assert textmode.describe(summary).startswith(f"문장 모드 {MLC}: 위험 항목 4개 중 P(Y)÷임계값이 가운데값 2.625보다 낮은 2개")


def run_ratios(values):
    """One photo per value, each with one fall_height item whose r is that value (threshold 0.1)."""
    lines = [hazard_line({"fall_height": item()}, n) for n in range(len(values))]
    probs = {line["image_id"]: {"fall_height": value * 0.1} for line, value in zip(lines, values)}
    new, summary = lowconf(lines, probs, thresholds={"fall_height": 0.1})
    return [bool(blanked(l)) for l in new], summary


@pytest.mark.parametrize("values, expected", [
    ([1, 2, 3], [True, False, False]),                  # odd count: the middle item is the median and stays
    ([4, 1, 3, 2], [False, True, False, True]),         # even count: mean of the middle two, exactly half blanked
    ([1, 2, 2, 3], [True, False, False, False]),        # ties with the median stay
    ([2, 2, 2], [False, False, False]),                 # all equal: nothing is below the median
    ([5], [False]),
])
def test_median_edges(values, expected):
    flags, summary = run_ratios(values)
    assert flags == expected
    assert summary["items_below_median"] == sum(expected)


def test_the_median_is_taken_over_the_whole_run():
    """Photo A's only item is below the run median although it is the best item of its own photo."""
    lines = [hazard_line({"fall_height": item()}, 1), hazard_line({"fall_height": item(), "other": item()}, 2)]
    probs = {lines[0]["image_id"]: {"fall_height": 0.3}, lines[1]["image_id"]: {"fall_height": 0.9, "other": 0.9}}
    new, summary = lowconf(lines, probs)
    assert blanked(new[0]) == {"fall_height"} and blanked(new[1]) == set()      # r 1.5 vs 4.5 and 9: median 4.5


def test_items_without_a_recorded_probability_are_kept_and_not_ranked():
    lines = [hazard_line({"fall_height": item()}, n) for n in range(1, 4)]
    lines += [hazard_line({"fall_height": item(), "slip_trip": item()}, 4), hazard_line({"chemical_exposure": item()}, 5),
              hazard_line({"other": item()}, 6), hazard_line({"electrical_energy": item()}, 7)]
    probs = {lines[0]["image_id"]: {"fall_height": 0.2},            # r 1
             lines[1]["image_id"]: {"fall_height": 0.6},            # r 3
             lines[2]["image_id"]: {"fall_height": 0.4},            # r 2: the median of 1, 2, 3
             lines[3]["image_id"]: {"fall_height": float("nan"), "slip_trip": 0.01},   # NaN: not ranked; r 0.025
             lines[4]["image_id"]: {"chemical_exposure": 0.01},     # no threshold for the code: not ranked
             lines[5]["image_id"]: {"other": True}}                 # not a number: not ranked; photo 7 not recorded
    new, summary = lowconf(lines, probs)
    assert [blanked(l) for l in new] == [{"fall_height"}, set(), set(), {"slip_trip"}, set(), set(), set()]
    assert (summary["items_ranked"], summary["items_unranked"], summary["median_ratio"]) == (4, 4, pytest.approx(1.5))
    for old, now in zip(lines[4:], new[4:]):
        assert now == old


@pytest.mark.parametrize("probs", [None, {}, {"x": {"fall_height": 0.9}}])
def test_no_ranked_item_changes_nothing(probs):
    lines = mixed_lines()
    new, summary = lowconf(lines, probs)
    assert new == lines and summary["median_ratio"] is None
    assert (summary["items_ranked"], summary["items_unranked"], summary["items_changed"]) == (0, 4, 0)
    assert "가운데값 없음" in textmode.describe(summary)
    new, summary = lowconf([clear_line(1)], probs)                 # zero hazard items
    assert new == [clear_line(1)] and summary["items"] == 0 and summary["median_ratio"] is None


@pytest.mark.parametrize("thresholds", [None, {}, [0.3]])
def test_min_lowconf_without_thresholds_is_refused(thresholds):
    with pytest.raises(ValueError, match="threshold"):
        lowconf(mixed_lines(), {}, thresholds=thresholds)


def test_min_lowconf_keeps_a_broken_or_rejected_line():
    lines = [hazard_line({"fall_height": item(prevention=None)}, 1), hazard_line({"fall_height": item()}, 2),
             hazard_line({"fall_height": item()}, 3)]
    probs = {line["image_id"]: {"fall_height": p} for line, p in zip(lines, (0.1, 0.2, 0.9))}
    new, summary = lowconf(lines, probs, thresholds={"fall_height": 0.1})
    assert new[0] == lines[0] and summary["lines_kept_on_error"] == 1 and summary["items_below_median"] == 1
    new, summary = lowconf(lines[1:], probs, thresholds={"fall_height": 0.1}, check=lambda line: "가짜 사유")
    assert new == lines[1:] and summary["lines_kept_on_error"] == 1


# ------------------------------------------------------------------------------------- runner, packing

def fake_run(records, fusion_applied=False, mode=MLC):
    return SimpleNamespace(cfg=RuntimeConfig(text_mode=mode), records=records, fusion_applied=fusion_applied)


def test_runner_hands_the_ranked_probabilities_to_the_text_mode():
    records = {"a": {"header_probs": {"fall_height": 0.4}, "fused_probs": {"fall_height": 0.8}},
               "b": {"header_probs": {"fall_height": 0.5}}, "c": {"header_probs": None}, "d": {}}
    raw = dict.fromkeys(records, "text")
    assert runner._text_mode_probs(fake_run(records), raw) == {"a": {"fall_height": 0.4}, "b": {"fall_height": 0.5}}
    # with fusion applied, the numbers the header was forced with (as _threshold_codes ranks)
    assert runner._text_mode_probs(fake_run(records, True), raw) == {"a": {"fall_height": 0.8}, "b": {"fall_height": 0.5}}
    for mode in ("normal", "", MEV, "min_text", textmode.AUGMENT):
        assert runner._text_mode_probs(fake_run(records, mode=mode), raw) is None
    assert runner._text_mode_probs(SimpleNamespace(cfg=RuntimeConfig(text_mode=MLC), records=None, fusion_applied=False),
                                   raw) is None                                      # never raises


def test_runner_applies_min_lowconf_with_the_config_thresholds(capsys):
    lines = mixed_lines()
    probs = {lines[1]["image_id"]: {"fall_height": 0.9, "slip_trip": 0.5},
             lines[2]["image_id"]: {"other": 0.4}, lines[3]["image_id"]: {"electrical_energy": 0.3}}
    cfg = RuntimeConfig(text_mode=MLC, header_thresholds=THR)
    new = runner._apply_text_mode(cfg, lines, check=line_problem, probs=probs)
    assert [blanked(l) for l in new] == [set(), {"slip_trip"}, set(), {"electrical_energy"}]
    assert f"문장 모드 {MLC}" in capsys.readouterr().out
    cfg = RuntimeConfig(text_mode=MLC)                                              # no thresholds: normal lines
    assert runner._apply_text_mode(cfg, lines, probs=probs) == lines
    assert f"문장 모드 {MLC} 적용 실패" in capsys.readouterr().out


def test_modes_and_config_check():
    assert MEV in textmode.MODES and MLC in textmode.MODES
    sys.path.insert(0, str(paths.REPO / "tools"))
    try:
        import assemble_submission
    finally:
        sys.path.remove(str(paths.REPO / "tools"))
    assert assemble_submission.check_config({"text_mode": MEV}).text_mode == MEV
    with pytest.raises(assemble_submission.AssembleError, match="header_thresholds"):
        assemble_submission.check_config({"text_mode": MLC})
    with pytest.raises(assemble_submission.AssembleError, match="header_thresholds"):
        assemble_submission.check_config({"text_mode": MLC, "header_thresholds": {}})
    cfg = assemble_submission.check_config({"text_mode": MLC, "header_thresholds": {"fall_height": 0.3}})
    assert cfg.text_mode == MLC


def test_v1b_text_variants_differ_from_v1b_only_in_the_normal_text_mode():
    """colab/v1/v1b_{mev,mlc,aug}.json: what the ZIPs and a rehearsal of those variants read. Besides the tag and
    the text_mode only the README differs (submission_v1t/README.md: submission_v1/README.md with every mode
    in its text_mode row, so the README matches the ZIP)."""
    sys.path.insert(0, str(paths.REPO / "tools"))
    try:
        import make_v1_config
    finally:
        sys.path.remove(str(paths.REPO / "tools"))
    for tag, mode in (("v1b_mev", MEV), ("v1b_mlc", MLC), ("v1b_aug", textmode.AUGMENT)):
        written = json.loads((paths.REPO / "colab" / "v1" / f"{tag}.json").read_text(encoding="utf-8"))
        expected = copy.deepcopy(V1B)
        expected["tag"] = tag
        expected["readme"] = make_v1_config.TEXT_VARIANT_README
        expected["config"]["normal"]["text_mode"] = mode
        assert written == expected == make_v1_config.derive(V1B, tag, mode)
        assert list(written["config"]["normal"]) == ["header_thresholds", "text_mode"]
    without = copy.deepcopy(V1B)
    without["config"]["normal"] = {}
    with pytest.raises(SystemExit, match="header_thresholds"):
        make_v1_config.derive(without, "x", MLC)


# ------------------------------------------------------------------------------------- real outputs

def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def check_real(tmp_path, lines, mode, input_dir=None, **options):
    """Apply mode; frame and no-hazard lines byte-identical, every line valid. Returns (share changed, summary)."""
    new, summary = textmode.apply(lines, mode, check=line_problem, **options)
    assert len(new) == len(lines)
    items = changed = 0
    for old, now in zip(lines, new):
        assert frame(now) == frame(old)                  # status, codes, order, risk levels, references, scene text
        if old["status"] != "hazard":
            assert now == old
        for code, it in old["hazards"].items():
            items += 1
            changed += now["hazards"][code] != it
        assert line_problem(now) == ""
    if input_dir is None:
        input_dir = tmp_path / "input"
        input_dir.mkdir(exist_ok=True)
        (input_dir / "manifest.jsonl").write_text("".join(json.dumps({"image_id": l["image_id"]}) + "\n" for l in lines),
                                                  encoding="utf-8")
    out = tmp_path / f"output_{mode}"
    out.mkdir()
    (out / "submission.jsonl").write_text("".join(dump_line(l) + "\n" for l in new), encoding="utf-8")
    report = formatcheck.check(input_dir, out, laws_path=paths.LAWS_JSONL if paths.LAWS_JSONL.is_file() else None)
    assert report.ok and report.kit.valid == len(lines), formatcheck.render(report)
    assert summary["items_changed"] == changed and summary["lines_kept_on_error"] == 0
    return changed / items, summary


def recorded_probs(raw_files):
    return {r["image_id"]: r["header_probs"] for f in raw_files for r in read_jsonl(f) if r.get("header_probs")}


def test_v1b_rehearsal_bench200(tmp_path):
    """The shipped v1b on L4: 211 items; codes are threshold_codes of the recorded (forced) P(Y)."""
    if not (BENCH_OUT.is_file() and BENCH_RAW.is_file() and (BENCH_IN / "manifest.jsonl").is_file()):
        pytest.skip("v1b rehearsal output, its raw.jsonl or data/val/bench200 not present")
    lines, probs = read_jsonl(BENCH_OUT), recorded_probs([BENCH_RAW])
    assert len(probs) == len(lines) == 200
    for line in lines:
        assert sorted(line["hazards"]) == sorted(header.threshold_codes(probs[line["image_id"]], V1B_THR, 3))
    share, summary = check_real(tmp_path, lines, MEV, BENCH_IN)
    assert share == 1.0 and summary["items"] == 211
    share, summary = check_real(tmp_path, lines, MLC, BENCH_IN, probs=probs, thresholds=V1B_THR)
    assert (summary["items_ranked"], summary["items_unranked"], summary["items_below_median"]) == (211, 0, 102)
    assert math.isclose(summary["median_ratio"], 2.1378210472757746) and share == 102 / 211     # 48.3%


def test_b_out_of_fold_outputs_1045(tmp_path):
    """B's unforced out-of-fold outputs with the P(Y) recorded in the same runs, ranked with v1b's thresholds."""
    files = [run / "output" / "submission.jsonl" for run in B_RUNS] + [run / "raw.jsonl" for run in B_RUNS]
    if not all(f.is_file() for f in files):
        pytest.skip("B out-of-fold outputs (data/expb/runs/expB_v1h_v1c_f*/val_e3) not present")
    lines = [l for run in B_RUNS for l in read_jsonl(run / "output" / "submission.jsonl")]
    probs = recorded_probs([run / "raw.jsonl" for run in B_RUNS])
    assert len(lines) == len(probs) == 1045
    share, summary = check_real(tmp_path, lines, MEV)
    assert share == 1.0 and summary["items"] == 562
    share, summary = check_real(tmp_path, lines, MLC, probs=probs, thresholds=V1B_THR)
    assert (summary["items_ranked"], summary["items_unranked"], summary["items_below_median"]) == (562, 0, 277)
    assert share == 277 / 562                                                               # 49.3%
