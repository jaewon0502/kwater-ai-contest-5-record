"""D1 measurement harness: kw.bench_baseline, kw.bench_capture, the Colab scripts and the notebook.

Everything here runs without a GPU. The organiser baseline is replaced by the test double in
tests/fixtures/fake_baseline (same CLI, same module and function names, a lookup instead of the
model); every test works on a copy of it, so the fixture itself is never written to.
Two tests look at the real baseline when it is present: one reads main.py (names and output
lines the harness depends on), one runs its real code path with a stub in place of the model.
Experiment-log lines go to a temporary file, never to experiments/log.jsonl.
"""
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from kw import bench_baseline, bench_capture, explog, paths, scoring
from kw.rt import postprocess
from kw.rt.codes import BASELINE_ALIASES, MAJOR_CODES
from kw.rt.config import RuntimeConfig
from kw.rt.laws import LawIndex

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "fake_baseline"
SENTINEL = bench_baseline.SENTINEL
INTERNAL = {official: internal for internal, official in BASELINE_ALIASES.items()}   # official code -> model code


def tree_hash(root):
    """{relative path: sha256 or "dir"} of everything under root: the strictest "nothing was written"."""
    out = {}
    for path in sorted(Path(root).rglob("*")):
        key = str(path.relative_to(root))
        out[key] = "dir" if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def raw_text(line):
    """A gold line as the JSON text the baseline model emits (its own code names, scores as integers)."""
    hazards = [{"code": INTERNAL.get(code, code), "evidence": item["evidence"], "prevention": item["prevention"],
                "likelihood_score": item["risk_level"]["likelihood"]["score"],
                "severity_score": item["risk_level"]["severity"]["score"]}
               for code, item in line["hazards"].items()]
    obj = {"scene_state": "hazard" if hazards else "no_visible_hazard", "hazards": hazards,
           "scene_note": "작업 구역이 보인다." if hazards else line["scene_evidence"]}
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def read_jsonl(path):
    return [json.loads(row) for row in Path(path).read_text(encoding="utf-8").split("\n") if row.strip()]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A copy of the fake baseline, a 24-photo input with gold lines, and exact "model" texts."""
    baseline = tmp_path / "baseline"
    shutil.copytree(FIXTURE, baseline, ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "tmp").mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))       # the baseline's mkdtemp stays inside the test folder
    monkeypatch.setenv("FAKE_BASELINE_SLEEP", "0.01")
    monkeypatch.setenv("FAKE_BASELINE_LOAD_SLEEP", "0.05")
    for key in ("KW_BATCH", "KW_GPU_GUARD", "FAKE_BASELINE_RAW", "FAKE_BASELINE_FAIL_AFTER"):
        monkeypatch.delenv(key, raising=False)
    input_dir = tmp_path / "input"
    ids = bench_baseline.make_demo_input(input_dir, 24)
    truth = {row["image_id"]: row for row in read_jsonl(input_dir / "truth.jsonl")}
    hazard_ids = [i for i in ids if truth[i]["hazards"]]
    clear_ids = [i for i in ids if not truth[i]["hazards"]]
    texts = {i: raw_text(truth[i]) for i in ids}
    broken = {
        "cut": hazard_ids[0],        # ran into the token limit: JSON cut in the middle
        "fenced": hazard_ids[1],     # fenced answer followed by prose
        "string": hazard_ids[2],     # a score written as a string
        "clear_cut": clear_ids[0],   # a broken answer for a photo without hazards
    }
    texts[broken["cut"]] = texts[broken["cut"]][:-25]
    texts[broken["fenced"]] = "```json\n" + texts[broken["fenced"]] + "\n```\n위와 같이 평가했다."
    texts[broken["string"]] = re.sub(r'"likelihood_score":(\d)', r'"likelihood_score":"\1"', texts[broken["string"]], count=1)
    texts[broken["clear_cut"]] = texts[broken["clear_cut"]][:20]
    raw_file = tmp_path / "given_raw.jsonl"
    raw_file.write_text("".join(json.dumps({"image_id": i, "raw": texts[i]}, ensure_ascii=False) + "\n" for i in ids),
                        encoding="utf-8")
    monkeypatch.setenv("FAKE_BASELINE_RAW", str(raw_file))
    log = tmp_path / "explog.jsonl"

    def harness(out, *extra, expect=0):
        argv = ["--baseline-dir", str(baseline), "--input-dir", str(input_dir), "--truth", str(input_dir / "truth.jsonl"),
                "--out-dir", str(out), "--label", "test", "--log-file", str(log), "--skip-env-probe", "--quiet", *extra]
        assert bench_baseline.main(argv) == expect
        report = out / "report.json"
        return json.loads(report.read_text(encoding="utf-8")) if report.is_file() else None

    return SimpleNamespace(tmp=tmp_path, baseline=baseline, input=input_dir, ids=ids, truth=truth, texts=texts,
                           broken=broken, hazard_ids=hazard_ids, clear_ids=clear_ids, log=log, harness=harness,
                           raw_file=raw_file)


def expected_baseline_score(world):
    """What all-or-nothing parsing must score: the four broken photos predict nothing."""
    lost = set(world.broken.values())
    truth_codes = {i: set(world.truth[i]["hazards"]) for i in world.ids}
    pred_codes = {i: (set() if i in lost else truth_codes[i]) for i in world.ids}
    return scoring.score_code_sets(truth_codes, pred_codes)


# ----------------------------------------------------------------------------- the whole harness

def test_fake_baseline_drives_the_whole_harness(world):
    before = tree_hash(world.baseline)
    real_log_size = paths.EXPERIMENT_LOG.stat().st_size if paths.EXPERIMENT_LOG.is_file() else 0
    out = world.tmp / "run"
    report = world.harness(out, "--units-before", "90", "--units-after", "89.5", "--units-elapsed-min", "20")

    # timing: wall time, per-photo time, the 15-minute ratio
    timing = report["plain"]["timing"]
    assert timing["wall_sec"] > 0 and timing["n_photos"] == 24
    assert timing["per_photo_sec"] == pytest.approx(timing["wall_sec"] / 24, abs=1e-3)
    assert timing["complete"] and timing["n_progress_lines"] == 2 and timing["photos_done"] == 24
    assert [b["n_photos"] for b in timing["batches"]] == [16, 8]
    assert timing["load_sec"] + timing["generate_sec"] + timing["tail_sec"] == pytest.approx(timing["wall_sec"], abs=0.15)
    reference = report["reference"]
    assert reference["organiser_reference_sec"] == 900 and reference["plan_limit_sec"] == 1200
    assert reference["public200_is_measured"] is False                     # 24 photos: the 200-photo time is scaled
    assert reference["ratio_to_reference"] == pytest.approx(reference["public200_wall_sec"] / 900, abs=1e-3)
    assert reference["over_plan_limit"] is False and reference["install_time_included"] is False

    # parse failures, counted both ways
    failures = report["plain"]["parse_failures"]
    assert failures["from_stdout"] == {"valid": 20, "total": 24, "failed": 4}
    assert failures["from_sentinel"]["count"] == 4 and failures["methods_agree"] is True
    assert sorted(failures["from_sentinel"]["ids"]) == sorted(world.broken.values())
    assert failures["rate"] == pytest.approx(4 / 24, abs=1e-4)
    assert failures["sentinel_photos_with_true_hazard"] == 3
    lost = {}
    for key in ("cut", "fenced", "string"):
        for code in world.truth[world.broken[key]]["hazards"]:
            lost[code] = lost.get(code, 0) + 1
    assert failures["true_codes_lost"] == dict(sorted(lost.items()))

    # format verdict N/N and the score
    assert report["plain"]["format"]["verdict"] == "24/24" and report["plain"]["format"]["ok"] is True
    expected = expected_baseline_score(world)
    assert report["plain"]["score"]["rule_score"] == pytest.approx(expected["rule_score"], abs=1e-4)
    assert report["plain"]["score"]["major8_score"] == pytest.approx(expected["major8_score"], abs=1e-4)
    assert report["plain"]["score"]["inflated"] is True
    assert expected["rule_score"] < 70

    # compute units and the experiment log (temporary log only)
    assert report["compute_units"] == {"before": 90.0, "after": 89.5, "spent": 0.5, "per_hour": 1.5,
                                       "elapsed_min": 20.0, "elapsed_basis": "argument"}
    lines = explog.read(world.log)
    assert len(lines) == 1
    assert lines[0]["experiment"] == "d1_baseline_test" and lines[0]["compute_units"] == 0.5
    assert lines[0]["scores"]["parse_failed_sentinel"] == 4 and lines[0]["scores"]["format_verdict"] == "24/24"
    assert lines[0]["scores"]["rule_score"] == report["plain"]["score"]["rule_score"]
    assert lines[0]["run_dir"] == str(out.resolve())
    if paths.EXPERIMENT_LOG.is_file():      # other work may append meanwhile, but never this run
        tail = paths.EXPERIMENT_LOG.read_bytes()[real_log_size:].decode("utf-8", errors="replace")
        assert str(out.resolve()) not in tail

    # files
    assert sorted(p.name for p in (out / "plain" / "output").iterdir()) == ["submission.jsonl"]
    markdown = (out / "report.md").read_text(encoding="utf-8")
    for needle in ("전체 시간", "15분 대비", "파싱 실패", "유효 결과 24/24", "부풀려진", "20분 이내"):
        assert needle in markdown
    assert report["capture"] is None and "캡처 실행을 하지 않았습니다" in markdown

    # the baseline folder is exactly as it was: no edit, no __pycache__
    assert tree_hash(world.baseline) == before
    assert report["baseline_dir_unchanged"] is True and report["baseline_dir_changes"] == []


def test_capture_pass_scores_both_variants(world):
    before = tree_hash(world.baseline)
    out = world.tmp / "run"
    report = world.harness(out, "--capture")
    capture = report["capture"]

    # raw texts: one line per photo, manifest order, exactly what the "model" produced
    records = read_jsonl(out / "raw" / "raw.jsonl")
    assert [r["image_id"] for r in records] == world.ids
    assert [r["raw"] for r in records] == [world.texts[i] for i in world.ids]
    assert [r["seq"] for r in records] == list(range(24))
    by_id = {r["image_id"]: r for r in records}
    assert by_id[world.broken["cut"]]["baseline_parse_error"] and by_id[world.broken["cut"]]["baseline_ok"] is False
    assert by_id[world.broken["fenced"]]["baseline_parse_error"]
    assert by_id[world.broken["string"]]["baseline_parse_error"] is None and by_id[world.broken["string"]]["baseline_schema_errors"]
    assert capture["raw"]["n_lines"] == 24 and capture["raw"]["order_matches_manifest"] is True
    assert capture["raw"]["n_baseline_ok"] == 20 and capture["raw"]["n_json_errors"] == 3 and capture["raw"]["n_schema_errors"] == 1
    assert capture["raw"]["agrees_with_stdout"] is True and capture["raw"]["complete"] is True
    assert capture["raw"]["n_capture_errors"] == 0

    # the capture pass leaves the baseline's result untouched
    assert (out / "capture" / "output" / "submission.jsonl").read_bytes() == (out / "plain" / "output" / "submission.jsonl").read_bytes()
    assert capture["submission_identical_to_plain"] is True and capture["n_lines_differ_from_plain"] == 0
    assert sorted(p.name for p in (out / "capture" / "output").iterdir()) == ["submission.jsonl"]

    # both variants scored; the second is kw.rt.postprocess on the same texts
    lines, _ = postprocess.finalize(world.ids, world.texts, RuntimeConfig(), LawIndex.load(world.baseline / "assets" / "laws.jsonl"))
    truth_codes = {i: set(world.truth[i]["hazards"]) for i in world.ids}
    independent = scoring.score_code_sets(truth_codes, {line["image_id"]: set(line["hazards"]) for line in lines})
    baseline_score = expected_baseline_score(world)
    assert capture["baseline"]["score"]["rule_score"] == pytest.approx(baseline_score["rule_score"], abs=1e-4)
    assert capture["postprocess"]["score"]["rule_score"] == pytest.approx(independent["rule_score"], abs=1e-4)
    assert capture["postprocess"]["format"]["verdict"] == "24/24" and capture["postprocess"]["format"]["ok"] is True
    gain = capture["gain"]
    assert gain["rule_score_delta"] == pytest.approx(independent["rule_score"] - baseline_score["rule_score"], abs=1e-3)
    assert gain["rule_score_delta"] > 0                       # the fenced and the string-score photo come back at least
    assert gain["n_baseline_failed"] == 4 and gain["recovered_as_hazard"] >= 2
    assert gain["n_code_sets_changed_among_baseline_ok"] == 0
    post_by_id = {row["image_id"]: row for row in read_jsonl(out / "post" / "output" / "submission.jsonl")}
    for key in ("fenced", "string"):
        assert set(post_by_id[world.broken[key]]["hazards"]) == set(world.truth[world.broken[key]]["hazards"])
    assert sorted(p.name for p in (out / "post" / "output").iterdir()) == ["submission.jsonl"]

    lines = explog.read(world.log)
    assert len(lines) == 1 and lines[0]["scores"]["capture"]["identical_to_plain"] is True
    assert lines[0]["scores"]["capture"]["post_rule_score"] == capture["postprocess"]["score"]["rule_score"]
    markdown = (out / "report.md").read_text(encoding="utf-8")
    assert "전부 버리는 파싱의 비용" in markdown and "같음" in markdown
    assert tree_hash(world.baseline) == before


def test_command_line_with_environment_probe(world):
    out = world.tmp / "run"
    relative_python = os.path.relpath(sys.executable, REPO)             # the baseline runs in another folder: must still be found
    done = subprocess.run(
        [sys.executable, "-m", "kw.bench_baseline", "--baseline-dir", str(world.baseline), "--input-dir", str(world.input),
         "--out-dir", str(out), "--label", "cli", "--capture", "--log-file", str(world.log), "--python", relative_python],
        cwd=REPO, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "[plain] infer 24/24" in done.stdout and "[capture] valid model outputs 20/24" in done.stdout
    assert "형식 점검: 통과 (유효 결과 24/24)" in done.stdout
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["truth"] == str((world.input / "truth.jsonl").resolve())          # found next to the manifest
    env = report["environment"]
    assert env["packages"]["transformers"] and env["python"].startswith("3.")
    assert env["scoring_torch"] == "2.11.0+cu128" and isinstance(env["torch_matches_scoring_image"], bool)
    assert report["plain"]["command"] == [os.path.abspath(sys.executable), "main.py", "--input-dir", str(world.input.resolve()),
                                          "--output-dir", str((out / "plain" / "output").resolve())]


def test_two_runs_give_the_same_results(world):
    first = world.harness(world.tmp / "run_a", "--capture")
    second = world.harness(world.tmp / "run_b", "--capture")
    for name in ("plain/output/submission.jsonl", "capture/output/submission.jsonl", "post/output/submission.jsonl",
                 "plain/score.md", "post/score.json", "post/postprocess.json"):
        a, b = (world.tmp / "run_a" / name).read_bytes(), (world.tmp / "run_b" / name).read_bytes()
        assert a.replace(b"run_a", b"run_X") == b.replace(b"run_b", b"run_X"), name
    for key in ("parse_failures", "format", "score"):
        assert first["plain"][key] == second["plain"][key]
    assert first["capture"]["gain"] == second["capture"]["gain"]
    assert first["input_identity"] == second["input_identity"] and first["baseline_identity"] == second["baseline_identity"]


# ----------------------------------------------------------------------------- failure paths and modes

def test_failed_baseline_is_reported_and_stops_before_capture(world, monkeypatch):
    monkeypatch.setenv("FAKE_BASELINE_FAIL_AFTER", "1")
    out = world.tmp / "run"
    report = world.harness(out, "--capture", expect=1)
    assert report["plain"]["returncode"] != 0 and report["plain"]["timed_out"] is False
    assert report["plain"]["timing"]["n_progress_lines"] == 1 and report["plain"]["timing"]["complete"] is False
    assert report["plain"]["parse_failures"] is None and report["plain"]["format"] is None
    assert report["capture"] is None and not (out / "capture").exists()
    assert "CUDA out of memory (fake)" in (out / "plain" / "stderr.log").read_text(encoding="utf-8")
    assert "끝까지 돌지 못했습니다" in (out / "report.md").read_text(encoding="utf-8")
    assert report["reference"]["public200_is_measured"] is False


def test_timeout_stops_a_run_that_hangs(world, monkeypatch):
    monkeypatch.setenv("FAKE_BASELINE_SLEEP", "30")
    report = world.harness(world.tmp / "run", "--timeout-sec", "0.6", expect=1)
    assert report["plain"]["timed_out"] is True and report["plain"]["returncode"] != 0
    assert report["plain"]["timing"]["wall_sec"] < 10
    assert "시간 상한으로 중단" in (world.tmp / "run" / "report.md").read_text(encoding="utf-8")


def test_report_only_adds_units_without_running(world):
    out = world.tmp / "run"
    first = world.harness(out, "--capture", "--units-before", "90")
    assert first["compute_units"]["spent"] is None and first["compute_units"]["before"] == 90.0
    stamps = {name: (out / name / "run.json").stat().st_mtime_ns for name in ("plain", "capture")}

    second = world.harness(out, "--report-only", "--units-after", "89.25", "--units-elapsed-min", "30")
    assert second["passes_run_now"] == []
    assert {name: (out / name / "run.json").stat().st_mtime_ns for name in ("plain", "capture")} == stamps
    assert second["compute_units"]["spent"] == 0.75 and second["compute_units"]["per_hour"] == 1.5
    assert second["measured_at_utc"] == first["measured_at_utc"]
    assert second["plain"]["timing"] == first["plain"]["timing"] and second["capture"]["gain"] == first["capture"]["gain"]
    assert second["baseline_dir_unchanged"] is True
    lines = explog.read(world.log)
    assert len(lines) == 2
    assert lines[0]["compute_units"] is None and lines[1]["compute_units"] == 0.75
    assert lines[1]["supersedes"] == lines[0]["time_utc"] and "supersedes" not in lines[0]
    assert "소모 0.75단위" in (out / "report.md").read_text(encoding="utf-8")

    # without the argument the rate rests on the harness's own run time, and says so
    third = world.harness(out, "--report-only", "--no-log")
    assert third["compute_units"]["elapsed_basis"] == "harness" and third["compute_units"]["spent"] == 0.75
    assert len(explog.read(world.log)) == 2


def test_existing_results_need_an_explicit_choice(world, capsys):
    out = world.tmp / "run"
    world.harness(out)
    stamp = (out / "plain" / "run.json").stat().st_mtime_ns
    assert bench_baseline.main(["--baseline-dir", str(world.baseline), "--input-dir", str(world.input),
                                "--out-dir", str(out), "--no-log", "--skip-env-probe"]) == 2
    assert "--resume" in capsys.readouterr().err

    resumed = world.harness(out, "--resume", "--capture")            # plain is kept, only the capture pass runs
    assert resumed["passes_run_now"] == ["capture"]
    assert (out / "plain" / "run.json").stat().st_mtime_ns == stamp
    assert resumed["capture"]["raw"]["n_lines"] == 24

    again = world.harness(out, "--resume", "--capture")              # everything is there: nothing runs
    assert again["passes_run_now"] == []

    fresh = world.harness(out, "--overwrite")
    assert fresh["passes_run_now"] == ["plain"] and fresh["capture"] is None
    assert (out / "plain" / "run.json").stat().st_mtime_ns != stamp and not (out / "raw").exists()


def test_only_explicit_baseline_environment_is_passed(world, monkeypatch):
    monkeypatch.setenv("KW_BATCH", "4")                              # left over in the shell: must not change the run
    report = world.harness(world.tmp / "run_default")
    assert report["plain"]["timing"]["n_progress_lines"] == 2        # 24 photos in batches of 16
    assert report["ignored_baseline_env"] == ["KW_BATCH"] and report["baseline_env"] == {}
    assert any("KW_BATCH" in note for note in report["notes"])

    report = world.harness(world.tmp / "run_b8", "--env", "KW_BATCH=8")
    assert report["plain"]["timing"]["n_progress_lines"] == 3
    assert report["baseline_env"] == {"KW_BATCH": "8"}
    assert any("기본 설정과 다른 실행" in note for note in report["notes"])
    with pytest.raises(bench_baseline.HarnessError):
        bench_baseline.parse_env(["KW_BATCH"])


def test_usage_errors_exit_2_and_measure_nothing(world, capsys):
    base = ["--input-dir", str(world.input), "--no-log", "--skip-env-probe"]
    assert bench_baseline.main(["--baseline-dir", str(world.baseline), "--out-dir", str(world.baseline / "run"), *base]) == 2
    assert bench_baseline.main(["--baseline-dir", str(world.baseline), "--out-dir", str(world.input / "run"), *base]) == 2
    assert bench_baseline.main(["--baseline-dir", str(world.tmp / "nowhere"), "--out-dir", str(world.tmp / "r"), *base]) == 2
    short = world.tmp / "short_truth.jsonl"
    short.write_text("".join(json.dumps(world.truth[i], ensure_ascii=False) + "\n" for i in world.ids[:-1]), encoding="utf-8")
    assert bench_baseline.main(["--baseline-dir", str(world.baseline), "--out-dir", str(world.tmp / "r"),
                                "--truth", str(short), *base]) == 2
    assert bench_baseline.main(["--baseline-dir", str(world.baseline), "--out-dir", str(world.tmp / "r"),
                                "--report-only", *base]) == 2
    assert "오류" in capsys.readouterr().err
    assert not (world.baseline / "run").exists() and not (world.tmp / "r" / "plain").exists()


def test_sentinel_written_by_the_model_makes_the_two_counts_disagree(world):
    victim = world.clear_ids[1]
    rows = read_jsonl(world.raw_file)
    for row in rows:
        if row["image_id"] == victim:
            row["raw"] = json.dumps({"scene_state": "no_visible_hazard", "hazards": [], "scene_note": SENTINEL}, ensure_ascii=False)
    world.raw_file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    report = world.harness(world.tmp / "run")
    failures = report["plain"]["parse_failures"]
    assert failures["from_stdout"]["failed"] == 4 and failures["from_sentinel"]["count"] == 5
    assert failures["methods_agree"] is False
    assert any("두 방법에서 다르다" in note for note in report["notes"])


# ----------------------------------------------------------------------------- GPU memory sampling

def fake_nvidia_smi(folder, body):
    folder.mkdir(parents=True, exist_ok=True)
    tool = folder / "nvidia-smi"
    tool.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    tool.chmod(0o755)
    return tool


def test_gpu_memory_is_sampled_with_nvidia_smi(world, monkeypatch):
    counter = world.tmp / "calls.txt"
    fake_nvidia_smi(world.tmp / "bin", f'n=$(cat "{counter}" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "{counter}"\n'
                                       'echo "$((1000 + n * 100)), 23034, 87"\n')
    monkeypatch.setenv("PATH", f"{world.tmp / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_BASELINE_SLEEP", "0.3")
    out = world.tmp / "run"
    report = world.harness(out, "--gpu-interval", "0.2")
    gpu = report["plain"]["gpu"]
    assert gpu["available"] is True and gpu["total_mib"] == 23034 and gpu["before_mib"] == 1100
    assert gpu["n_samples"] >= 2 and gpu["peak_mib"] == 1100 + 100 * gpu["n_samples"]      # the highest of the readings
    assert gpu["peak_gib"] == pytest.approx(gpu["peak_mib"] / 1024, abs=0.01) and gpu["mean_utilisation_pct"] == 87.0
    assert report["reference"]["gpu_peak_mib"] == gpu["peak_mib"] and report["reference"]["gpu_total_mib"] == 23034
    rows = (out / "plain" / "gpu_samples.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "seconds,used_mib,utilisation_pct" and len(rows) == gpu["n_samples"] + 1
    assert "GiB" in (out / "report.md").read_text(encoding="utf-8")
    assert explog.read(world.log)[0]["scores"]["gpu_peak_mib"] == gpu["peak_mib"]


def test_gpu_sampler_without_or_with_a_broken_tool(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    sampler = bench_baseline.GpuSampler(0.1)
    assert sampler.tool is None
    sampler.start()
    summary = sampler.stop()
    assert summary == {"available": False, "reason": "nvidia-smi 가 없습니다", "peak_mib": None}

    broken = bench_baseline.GpuSampler(0.1, tool=str(fake_nvidia_smi(tmp_path / "bin", 'echo "No devices were found"\n')))
    assert broken.read() is None and broken.n_errors == 1
    broken.start()
    summary = broken.stop()
    assert summary["available"] is False and summary["peak_mib"] is None and summary["n_errors"] >= 2

    partial = bench_baseline.GpuSampler(0.1, tool=str(fake_nvidia_smi(tmp_path / "bin2", 'echo "512, 23034, [N/A]"\n')))
    assert partial.read() == (512, 23034, None)


# ----------------------------------------------------------------------------- pure functions

def make_run(wall, progress, valid=None):
    return {"wall_sec": wall, "progress": progress, "valid_outputs": valid, "returncode": 0, "timed_out": False, "gpu": None}


def test_timing_is_split_into_load_generate_and_tail():
    progress = [{"wall_sec": 70.0 + t, "done": done, "total": 200, "elapsed_sec": float(t)}
                for done, t in ((16, 80), (32, 150), (200, 900))]
    timing = bench_baseline.analyse_timing(make_run(1000.0, progress), 200)
    assert timing["load_sec"] == 70.0 and timing["generate_sec"] == 900.0 and timing["tail_sec"] == 30.0
    assert timing["per_photo_sec"] == 5.0 and timing["generate_per_photo_sec"] == 4.5 and timing["complete"] is True
    assert [b["sec"] for b in timing["batches"]] == [80.0, 70.0, 750.0]
    assert timing["batch_sec"] == {"n": 3, "first": 80.0, "min": 70.0, "median": 80.0, "max": 750.0, "mean": 300.0}
    assert timing["steady_per_photo_sec"] == pytest.approx((900 - 80) / (200 - 16), abs=1e-4)

    reference = bench_baseline.reference_numbers(timing, {"peak_mib": 15000, "total_mib": 23034})
    assert reference["public200_wall_sec"] == 1000.0 and reference["public200_is_measured"] is True
    assert reference["ratio_to_reference"] == pytest.approx(1000 / 900, abs=1e-4)
    assert reference["over_plan_limit"] is False and reference["share_of_public_limit"] == pytest.approx(1000 / 1800, abs=1e-4)
    # 300 photos: the load is paid once, generation and the tail grow with the photo count
    assert reference["private300_projected_sec"] == pytest.approx(70 + (900 + 30) * 300 / 200, abs=1e-3)
    assert reference["gpu_peak_mib"] == 15000


def test_slow_and_unfinished_runs_are_judged_from_what_was_measured():
    slow = [{"wall_sec": 100.0 + t, "done": done, "total": 200, "elapsed_sec": float(t)} for done, t in ((100, 600), (200, 1200))]
    reference = bench_baseline.reference_numbers(bench_baseline.analyse_timing(make_run(1310.0, slow), 200), None)
    assert reference["over_plan_limit"] is True and reference["ratio_to_reference"] == pytest.approx(1310 / 900, abs=1e-4)

    half = [{"wall_sec": 100.0 + t, "done": done, "total": 200, "elapsed_sec": float(t)} for done, t in ((50, 200), (100, 400))]
    timing = bench_baseline.analyse_timing(make_run(520.0, half), 200)
    assert timing["complete"] is False and timing["photos_done"] == 100
    reference = bench_baseline.reference_numbers(timing, None)
    assert reference["public200_is_measured"] is False
    assert reference["public200_wall_sec"] == pytest.approx(100 + 4.0 * 200, abs=1e-3)      # the tail of a dead run is not counted

    silent = bench_baseline.analyse_timing(make_run(50.0, []), 10)       # a baseline that prints no progress line
    assert silent["load_sec"] is None and silent["batches"] == []
    assert silent["complete"] is True                                    # it ended normally: the wall time still counts
    assert bench_baseline.project_wall(silent, 200) == 1000.0 and bench_baseline.project_wall(silent, 10) == 50.0
    dead = dict(make_run(50.0, []), returncode=1)
    assert bench_baseline.analyse_timing(dead, 10)["complete"] is False


def test_report_says_what_the_plan_does_when_the_run_is_too_slow(world):
    report = world.harness(world.tmp / "run")
    assert "20분 이내" in bench_baseline.render_markdown(report)
    report["reference"].update({"public200_wall_sec": 1310.0, "over_plan_limit": True, "ratio_to_reference": 1.4556})
    slow = bench_baseline.render_markdown(report)
    assert "20분을 넘었습니다" in slow and "21.8분" in slow and "1.46배" in slow
    for step in ("같은 격자끼리 묶은 배치", "생성 길이 상한 축소", "어댑터 병합", "해상도 상향 폭을 줄입니다"):
        assert step in slow
    report["reference"].update({"public200_wall_sec": None, "over_plan_limit": None, "ratio_to_reference": None})
    assert "판정할 수 없습니다" in bench_baseline.render_markdown(report)


def test_progress_and_verdict_lines_are_the_baselines_format():
    assert bench_baseline.PROGRESS_RE.match("infer 16/200 12.3s").groups() == ("16", "200", "12.3")
    assert bench_baseline.PROGRESS_RE.match("infer 200/200 880.0s")
    assert not bench_baseline.PROGRESS_RE.match("infer 5/200 elapsed=3.1s")         # scripts/infer.py, not main.py
    assert bench_baseline.VALID_RE.match("valid model outputs 193/200").groups() == ("193", "200")
    assert bench_baseline.is_sentinel({"status": "no_visible_hazard", "scene_evidence": SENTINEL})
    assert not bench_baseline.is_sentinel({"status": "no_visible_hazard", "scene_evidence": SENTINEL + " "})
    assert not bench_baseline.is_sentinel({"status": "hazard", "scene_evidence": SENTINEL})


def test_compute_units_need_both_readings():
    assert bench_baseline.compute_units(90.0, None, None, 600)["spent"] is None
    units = bench_baseline.compute_units(90.0, 88.8, None, 1800)
    assert units["spent"] == 1.2 and units["per_hour"] == 2.4 and units["elapsed_basis"] == "harness"
    units = bench_baseline.compute_units(90.0, 88.8, 36, 1800)
    assert units["per_hour"] == 2.0 and units["elapsed_basis"] == "argument"


def test_tree_signature_sees_added_changed_and_removed_files(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.py").write_text("1", encoding="utf-8")
    (tmp_path / "y.txt").write_text("22", encoding="utf-8")
    before = bench_baseline.tree_signature(tmp_path)
    assert bench_baseline.signature_diff(before, bench_baseline.tree_signature(tmp_path)) == []
    (tmp_path / "a" / "__pycache__").mkdir()
    (tmp_path / "a" / "__pycache__" / "x.pyc").write_bytes(b"0")
    (tmp_path / "y.txt").write_text("333", encoding="utf-8")
    (tmp_path / "a" / "x.py").unlink()
    after = bench_baseline.tree_signature(tmp_path)
    assert bench_baseline.signature_diff(before, after) == ["a/__pycache__", "a/__pycache__/x.pyc", "a/x.py", "y.txt"]


def test_demo_input_is_valid_and_deterministic(tmp_path):
    ids = bench_baseline.make_demo_input(tmp_path / "a", 12)
    assert bench_baseline.make_demo_input(tmp_path / "b", 12) == ids
    assert tree_hash(tmp_path / "a") == tree_hash(tmp_path / "b")
    assert len(ids) == 12 and all(len(i) == 32 for i in ids) and ids == sorted(ids)
    truth = scoring.load_truth(tmp_path / "a" / "truth.jsonl")           # raises unless every line is kit-valid
    assert list(truth) == ids and sum(1 for line in truth.values() if not line["hazards"]) == 4
    assert sorted(p.stem for p in (tmp_path / "a" / "images").iterdir()) == ids
    with pytest.raises(bench_baseline.HarnessError):
        bench_baseline.make_demo_input(tmp_path / "a", 12)
    assert bench_baseline.main(["--make-demo-input", str(tmp_path / "c"), "--demo-n", "6"]) == 0
    assert len(read_jsonl(tmp_path / "c" / "manifest.jsonl")) == 6


# ----------------------------------------------------------------------------- the capture launcher

def capture_command(world, raw_out, output, by_path):
    head = [sys.executable, str(REPO / "kw" / "bench_capture.py")] if by_path else [sys.executable, "-m", "kw.bench_capture"]
    return head + ["--baseline-dir", str(world.baseline), "--raw-out", str(raw_out),
                   "--input-dir", str(world.input), "--output-dir", str(output)]


@pytest.mark.parametrize("by_path", [True, False], ids=["file path in DIR", "module from the repo"])
def test_capture_launcher_never_writes_into_the_baseline_folder(world, by_path):
    before = tree_hash(world.baseline)
    plain = world.tmp / "plain_out"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, "main.py", "--input-dir", str(world.input), "--output-dir", str(plain)],
                          cwd=world.baseline, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert tree_hash(world.baseline) == before

    raw_out, output = world.tmp / "cap" / "raw" / "raw.jsonl", world.tmp / "cap" / "output"
    # No PYTHONDONTWRITEBYTECODE here: the launcher itself must keep the folder clean.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
    done = subprocess.run(capture_command(world, raw_out, output, by_path), cwd=world.baseline if by_path else REPO,
                          env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "valid model outputs 20/24" in done.stdout and "capture raw outputs 24/24 errors 0" in done.stdout
    assert tree_hash(world.baseline) == before                       # no edit, no __pycache__, no stray file
    assert not list(world.baseline.rglob("__pycache__"))
    assert (output / "submission.jsonl").read_bytes() == (plain / "submission.jsonl").read_bytes()
    assert sorted(p.name for p in output.iterdir()) == ["submission.jsonl"]
    records = read_jsonl(raw_out)
    assert [(r["image_id"], r["raw"]) for r in records] == [(i, world.texts[i]) for i in world.ids]
    meta = json.loads(bench_capture.meta_path(raw_out).read_text(encoding="utf-8"))
    assert meta["complete"] is True and meta["n_captured"] == 24 and meta["n_baseline_ok"] == 20
    assert meta["n_capture_errors"] == 0 and meta["run_error"] == "" and meta["torch_peak_gib"] is None


def test_capture_launcher_refuses_unsafe_paths_and_unknown_baselines(world):
    before = tree_hash(world.baseline)
    output = world.tmp / "out"
    for raw_out in (world.baseline / "raw.jsonl", world.baseline / "sub" / "raw.jsonl", output / "raw.jsonl"):
        done = subprocess.run(capture_command(world, raw_out, output, True), cwd=world.baseline, capture_output=True, text=True)
        assert done.returncode == bench_capture.EXIT_USAGE and "오류" in done.stderr
    assert not output.exists() and tree_hash(world.baseline) == before

    # A baseline whose main.py lost a name the launcher wraps: stop before anything runs.
    other = world.tmp / "other_baseline"
    shutil.copytree(world.baseline, other)
    source = (other / "main.py").read_text(encoding="utf-8")
    (other / "main.py").write_text(source.replace("def infer_batched(", "def infer_all("), encoding="utf-8")
    command = [sys.executable, str(REPO / "kw" / "bench_capture.py"), "--baseline-dir", str(other),
               "--raw-out", str(world.tmp / "raw2" / "raw.jsonl"), "--input-dir", str(world.input), "--output-dir", str(output)]
    done = subprocess.run(command, cwd=other, capture_output=True, text=True)
    assert done.returncode == bench_capture.EXIT_INCOMPATIBLE and "infer_batched" in done.stderr
    assert not output.exists() and not (world.tmp / "raw2").exists()

    done = subprocess.run([sys.executable, str(REPO / "kw" / "bench_capture.py"), "--baseline-dir", str(world.tmp / "nowhere"),
                           "--raw-out", str(world.tmp / "raw3.jsonl"), "--input-dir", str(world.input), "--output-dir", str(output)],
                          capture_output=True, text=True)
    assert done.returncode == bench_capture.EXIT_USAGE


CAPTURE_FAILS = """
import sys
from kw import bench_capture
module = bench_capture.load_baseline(sys.argv[1])
capture = bench_capture.install(module, sys.argv[2])
def broken(*args, **kwargs):
    raise OSError("disk full")
capture.record = broken
bench_capture.run(module, sys.argv[3], sys.argv[4], capture)
print("CAPTURE_ERRORS", capture.n_errors)
"""


def test_a_failing_capture_does_not_change_the_baseline_result(world):
    plain = world.tmp / "plain_out"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([sys.executable, "main.py", "--input-dir", str(world.input), "--output-dir", str(plain)],
                   cwd=world.baseline, env=env, check=True, capture_output=True)
    raw_out, output = world.tmp / "raw" / "raw.jsonl", world.tmp / "cap_out"
    done = subprocess.run([sys.executable, "-c", CAPTURE_FAILS, str(world.baseline), str(raw_out), str(world.input), str(output)],
                          cwd=REPO, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "CAPTURE_ERRORS 24" in done.stdout and "valid model outputs 20/24" in done.stdout
    assert (output / "submission.jsonl").read_bytes() == (plain / "submission.jsonl").read_bytes()
    meta = json.loads(bench_capture.meta_path(raw_out).read_text(encoding="utf-8"))
    assert meta["complete"] is False and meta["n_capture_errors"] == 24 and meta["n_captured"] == 0


def test_capture_meta_records_a_run_that_dies(world, monkeypatch):
    monkeypatch.setenv("FAKE_BASELINE_FAIL_AFTER", "1")
    raw_out, output = world.tmp / "raw" / "raw.jsonl", world.tmp / "cap_out"
    done = subprocess.run(capture_command(world, raw_out, output, True), cwd=world.baseline, capture_output=True, text=True)
    assert done.returncode != 0 and "CUDA out of memory (fake)" in done.stderr      # the baseline's own error passes through
    meta = json.loads(bench_capture.meta_path(raw_out).read_text(encoding="utf-8"))
    assert meta["run_error"] == "RuntimeError" and meta["complete"] is False and meta["n_captured"] == 16
    assert len(read_jsonl(raw_out)) == 16                                           # what was generated before the crash is kept


# ----------------------------------------------------------------------------- the real baseline (when present)

REAL = paths.BASELINE_DIR
needs_real = pytest.mark.skipif(not (REAL / "main.py").is_file(), reason="제공 베이스라인(kwater-baseline)이 없습니다")


@needs_real
def test_real_baseline_still_has_what_the_harness_depends_on():
    source = (REAL / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert {"infer_batched", "main", "convert"} <= set(functions)
    imported = {alias.name for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == "scripts.common"
                for alias in node.names}
    assert {"parse_prediction", "schema_errors", "load_model"} <= imported
    # infer_batched(rows, image_root): parse_prediction(text) is called once per row, inside the loop over a batch
    assert [arg.arg for arg in functions["infer_batched"].args.args] == ["rows", "image_root"]
    calls = [node for node in ast.walk(functions["infer_batched"])
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "parse_prediction"]
    assert len(calls) == 1 and len(calls[0].args) == 1
    assert '"sample_id": r["sample_id"]' in source and '{"sample_id": i, "image": ' in source
    # the two lines the harness parses, and the sentence it counts
    assert 'print(f"infer {s + len(chunk)}/{len(rows)} {time.perf_counter() - t0:.1f}s", flush=True)' in source
    assert 'print(f"valid model outputs {len(valid)}/{len(rows)}", flush=True)' in source
    assert f'or "{SENTINEL}"' in source
    assert 'os.environ.get("KW_BATCH", "16")' in source
    # the fake baseline maps codes exactly as the real one does
    real_map = next(ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CODE_MAP")
    fake_tree = ast.parse((FIXTURE / "main.py").read_text(encoding="utf-8"))
    fake_map = next(ast.literal_eval(node.value) for node in fake_tree.body
                    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CODE_MAP")
    assert real_map == fake_map


@needs_real
def test_real_baseline_without_a_gpu_fails_cleanly_and_stays_untouched(tmp_path, monkeypatch):
    """`python main.py` of the provided baseline, launched exactly as on Colab; here it must stop at its CUDA check."""
    import torch
    if torch.cuda.is_available():
        pytest.skip("CUDA 가 있는 기계에서는 실제 실측이 됩니다")
    (tmp_path / "tmp").mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    bench_baseline.make_demo_input(tmp_path / "input", 4)
    before = bench_baseline.tree_signature(REAL)
    out = tmp_path / "run"
    code = bench_baseline.main(["--baseline-dir", str(REAL), "--input-dir", str(tmp_path / "input"), "--out-dir", str(out),
                                "--capture", "--no-log", "--skip-env-probe", "--quiet"])
    assert code == 1
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["plain"]["returncode"] != 0 and report["plain"]["timing"]["n_progress_lines"] == 0
    assert "single bf16 CUDA GPU required" in (out / "plain" / "stderr.log").read_text(encoding="utf-8")
    assert report["capture"] is None and report["baseline_dir_unchanged"] is True
    assert report["laws"] == str((REAL / "assets" / "laws.jsonl").resolve())
    assert set(report["baseline_identity"]) >= {"main.py", "adapter/adapter_model.safetensors", "requirements.lock"}
    assert bench_baseline.signature_diff(before, bench_baseline.tree_signature(REAL)) == []


STUB_MODEL = '''
"""Run the real baseline code path through kw.bench_capture with a stub in place of the VLM (no GPU)."""
import json, sys
from pathlib import Path
from kw import bench_capture

baseline, input_dir, output_dir, raw_out, texts_path = sys.argv[1:6]
texts = {row["image_id"]: row["raw"] for row in map(json.loads, Path(texts_path).read_text(encoding="utf-8").splitlines())}
ids = [json.loads(line)["image_id"] for line in (Path(input_dir) / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
module = bench_capture.load_baseline(baseline)
import torch


class Batch(dict):
    def to(self, device):
        return self


class Tokenizer:
    padding_side = "right"


class Processor:
    tokenizer = Tokenizer()
    cursor = 0
    size = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "PREFIX"

    def __call__(self, text, images, padding=True, return_tensors="pt"):
        assert len(images) == len(text) and all(image.mode == "RGB" for image in images)
        self.size = len(text)
        return Batch(input_ids=torch.zeros((len(text), 4), dtype=torch.long))

    def batch_decode(self, generated, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        chunk = ids[self.cursor:self.cursor + self.size]
        self.cursor += self.size
        return [texts[image_id] for image_id in chunk]


class Model:
    def eval(self):
        return self

    def generate(self, input_ids, do_sample=False, max_new_tokens=900, use_cache=True):
        return torch.zeros((input_ids.shape[0], 8), dtype=torch.long)


module.load_model = lambda *args, **kwargs: (Model(), Processor())
capture = bench_capture.install(module, raw_out)
bench_capture.run(module, input_dir, output_dir, capture)
print("STUB_DONE", capture.n_written, capture.n_errors)
'''


@needs_real
@pytest.mark.skipif(not (paths.VAL_DIR / "bench200" / "manifest.jsonl").is_file(), reason="data/val/bench200 이 없습니다")
def test_capture_launcher_on_the_real_baseline_code_with_a_stub_model(tmp_path, monkeypatch):
    """Real main.py loop, parse_prediction, validate_prediction, law retrieval and convert; only the VLM is a stub."""
    bench = paths.VAL_DIR / "bench200"
    truth = {row["image_id"]: row for row in read_jsonl(bench / "truth.jsonl")}
    ids = [row["image_id"] for row in read_jsonl(bench / "manifest.jsonl")][:40]     # 3 batches: 16, 16, 8
    input_dir = tmp_path / "input"
    (input_dir / "images").mkdir(parents=True)
    for image_id in ids:
        (input_dir / "images" / f"{image_id}.jpg").symlink_to(bench / "images" / f"{image_id}.jpg")
    (input_dir / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    # The model cannot name the three rare codes; everything else is the gold answer in its raw format.
    texts = {}
    for image_id in ids:
        line = dict(truth[image_id])
        line["hazards"] = {code: item for code, item in line["hazards"].items() if code in MAJOR_CODES}
        if not line["hazards"]:
            line["scene_evidence"] = line.get("scene_evidence") or "작업 구역이 보인다."
        texts[image_id] = raw_text(line)
    texts[ids[1]] = texts[ids[1]][: len(texts[ids[1]]) // 2]                      # not JSON
    texts[ids[5]] = texts[ids[5]][:-1] + ',"confidence":0.9}'                       # JSON, wrong schema
    texts_path = tmp_path / "texts.jsonl"
    texts_path.write_text("".join(json.dumps({"image_id": i, "raw": texts[i]}, ensure_ascii=False) + "\n" for i in ids), encoding="utf-8")
    (tmp_path / "tmp").mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    for key in ("KW_BATCH", "KW_GPU_GUARD"):
        monkeypatch.delenv(key, raising=False)

    before = bench_baseline.tree_signature(REAL)
    raw_out, output = tmp_path / "raw" / "raw.jsonl", tmp_path / "output"
    done = subprocess.run([sys.executable, "-c", STUB_MODEL, str(REAL), str(input_dir), str(output), str(raw_out), str(texts_path)],
                          cwd=REPO, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    assert bench_baseline.signature_diff(before, bench_baseline.tree_signature(REAL)) == []     # provided data untouched

    lines = done.stdout.splitlines()
    assert [line for line in lines if bench_baseline.PROGRESS_RE.match(line)][-1].startswith("infer 40/40 ")
    assert len([line for line in lines if bench_baseline.PROGRESS_RE.match(line)]) == 3
    assert "valid model outputs 38/40" in lines and "STUB_DONE 40 0" in lines
    records = read_jsonl(raw_out)
    assert [(r["image_id"], r["raw"]) for r in records] == [(i, texts[i]) for i in ids]
    assert sum(r["baseline_ok"] for r in records) == 38
    assert records[1]["baseline_parse_error"] and records[5]["baseline_schema_errors"]

    submission = bench_baseline.read_submission(output / "submission.jsonl")
    assert list(submission) == ids
    assert [i for i in ids if bench_baseline.is_sentinel(submission[i])] == [ids[1], ids[5]]
    for image_id in ids:
        if image_id in (ids[1], ids[5]):
            continue
        said = {BASELINE_ALIASES.get(h["code"], h["code"]) for h in json.loads(texts[image_id])["hazards"]}
        assert set(submission[image_id]["hazards"]) == said
    report = bench_baseline.evaluate(input_dir, output, None, ids, REAL / "assets" / "laws.jsonl", "major", tmp_path / "eval")
    assert report["format"]["verdict"] == "40/40" and report["format"]["ok"] is True


# ----------------------------------------------------------------------------- shell scripts and the notebook

SCRIPTS = ("colab/setup_env.sh", "colab/run_d1_baseline.sh", "tools/make_code_bundle.sh")


@pytest.mark.parametrize("script", SCRIPTS)
def test_shell_scripts_parse(script):
    for shell in ("bash", "/bin/bash"):                    # /bin/bash on macOS is 3.2: no bash-4 syntax allowed
        if shutil.which(shell):
            done = subprocess.run([shell, "-n", str(REPO / script)], capture_output=True, text=True)
            assert done.returncode == 0, done.stderr


def make_lock(folder, lines):
    (folder / "wheelhouse").mkdir(parents=True)
    (folder / "requirements.lock").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return folder


def setup_env(*args, **env):
    full = {**os.environ, "PY": sys.executable, **{key: str(value) for key, value in env.items()}}
    return subprocess.run(["bash", str(REPO / "colab" / "setup_env.sh"), *args], capture_output=True, text=True, env=full)


def test_setup_env_check_prints_the_gap_and_fails_on_a_lock_mismatch(tmp_path):
    import importlib.metadata as md
    have = md.version("jsonschema")
    good = make_lock(tmp_path / "good", [f"jsonschema=={have} --hash=sha256:00"])
    done = setup_env("--check", KW_BASELINE_DIR=good, KW_CONTENT_ROOT=tmp_path / "content")
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"| jsonschema | {have} (lock) | {have} | 같음 |" in done.stdout
    assert "| torch | 2.11.0+cu128 (이미지) |" in done.stdout and "torch 차이:" in done.stdout
    assert "채점 환경과 다른 것:" in done.stdout

    bad = make_lock(tmp_path / "bad", ["jsonschema==0.0.1 --hash=sha256:00", "kw-not-installed==1.0 --hash=sha256:00"])
    done = setup_env("--check", KW_BASELINE_DIR=bad, KW_CONTENT_ROOT=tmp_path / "content")
    assert done.returncode == 1
    assert "lock 패키지 불일치" in done.stdout and "kw-not-installed 없음 (필요 1.0)" in done.stdout
    assert not (tmp_path / "content").exists()                                   # --check writes nothing


def test_setup_env_print_shows_the_install_command_and_changes_nothing(tmp_path):
    base = make_lock(tmp_path / "base", ["jsonschema==0.0.1 --hash=sha256:00"])
    root = tmp_path / "content"
    done = setup_env("--print", KW_BASELINE_DIR=base, KW_CONTENT_ROOT=root)
    assert done.returncode == 0, done.stderr
    for part in ("-m pip install", "--no-deps", "--no-index", "--no-cache-dir", "--require-hashes", "--upgrade",
                 f"--target {root}/kw_site", f"--find-links {base}/wheelhouse", f"-r {base}/requirements.lock"):
        assert part in done.stdout, part
    assert not root.exists()
    done = setup_env("--print", KW_BASELINE_DIR=base, KW_CONTENT_ROOT=root, KW_ENV_MODE="system")
    assert "--target" not in done.stdout and "--no-deps" in done.stdout
    assert setup_env("--bogus").returncode == 2
    assert setup_env("--print", KW_BASELINE_DIR=base, KW_CONTENT_ROOT=root, KW_ENV_MODE="conda").returncode == 2


def test_setup_env_installs_only_under_the_content_root(tmp_path):
    """The pip call is replaced by a recorder: this checks the script's own control flow, not pip."""
    base = make_lock(tmp_path / "base", ["jsonschema==0.0.1 --hash=sha256:00"])
    root = tmp_path / "content"
    root.mkdir()
    calls = tmp_path / "pip_calls.txt"
    wrapper = tmp_path / "py"
    wrapper.write_text(f'#!/bin/sh\nif [ "$1" = "-m" ] && [ "$2" = "pip" ]; then echo "$@" >> "{calls}"; exit 0; fi\n'
                       f'exec "{sys.executable}" "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)

    done = setup_env(KW_BASELINE_DIR=base, KW_CONTENT_ROOT=root, PY=wrapper)
    recorded = calls.read_text(encoding="utf-8").splitlines()
    assert len(recorded) == 1 and "--no-deps" in recorded[0] and f"--target {root}/kw_site" in recorded[0]
    assert (root / "kw_site").is_dir()
    env_file = (root / "kw_env.sh").read_text(encoding="utf-8")
    assert f'export PYTHONPATH="{root}/kw_site${{PYTHONPATH:+:$PYTHONPATH}}"' in env_file
    assert done.returncode == 1 and "lock 패키지 불일치" in done.stdout      # the recorder installed nothing, and the script says so
    assert sorted(p.name for p in root.iterdir()) == ["kw_env.sh", "kw_site"]

    # sourcing the file twice puts the folder on the path once
    shown = subprocess.run(["bash", "-c", f'. "{root}/kw_env.sh"; . "{root}/kw_env.sh"; echo "$PYTHONPATH"'],
                           capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert shown.stdout.strip() == f"{root}/kw_site"

    outside = setup_env(KW_BASELINE_DIR=base, KW_CONTENT_ROOT=root, KW_SITE=tmp_path / "elsewhere", PY=wrapper)
    assert outside.returncode == 2 and "밖입니다" in outside.stdout and not (tmp_path / "elsewhere").exists()
    assert len(calls.read_text(encoding="utf-8").splitlines()) == 1
    missing = setup_env(KW_BASELINE_DIR=tmp_path / "no_baseline", KW_CONTENT_ROOT=root, PY=wrapper)
    assert missing.returncode == 2 and "wheelhouse 가 없습니다" in missing.stdout


def d1(tmp_path, *args, **env):
    full = {**os.environ, "KW_D1_DRY_RUN": "1", "KW_D1_DRY_DIR": str(tmp_path / "dry"), "PY": sys.executable,
            "TMPDIR": str(tmp_path), "FAKE_BASELINE_SLEEP": "0.01", **{key: str(value) for key, value in env.items()}}
    for key in ("KW_BATCH", "KW_TAG", "KW_LABEL", "KW_D1_ARGS", "KW_D1_CAPTURE", "KW_D1_FRESH", "KW_UNITS_BEFORE", "KW_DETACH"):
        if key not in env:
            full.pop(key, None)
    return subprocess.run(["bash", str(REPO / "colab" / "run_d1_baseline.sh"), *args], capture_output=True, text=True, env=full)


def test_run_d1_baseline_dry_run_goes_through_every_step(tmp_path):
    fixture_before = tree_hash(FIXTURE)
    done = d1(tmp_path, KW_UNITS_BEFORE="100")
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    for step in ("== 1/4 환경", "== 2/4 검증 입력", "== 3/4 실측", "== 4/4 보관", "D1_BASELINE_EXIT 0"):
        assert step in done.stdout
    run = tmp_path / "dry" / "runs" / "d1_baseline_dryrun"
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    assert report["label"] == "dryrun" and report["n_photos"] == 40
    assert report["capture"]["raw"]["n_lines"] == 40 and report["capture"]["submission_identical_to_plain"] is True
    assert report["plain"]["format"]["verdict"] == "40/40" and report["baseline_dir_unchanged"] is True
    assert report["compute_units"]["before"] == 100.0 and report["compute_units"]["spent"] is None
    keep = tmp_path / "dry" / "persist"
    assert (keep / "runs" / "d1_baseline_dryrun" / "report.md").is_file()
    assert len(read_jsonl(keep / "experiments_log.jsonl")) == 1
    assert tree_hash(FIXTURE) == fixture_before                                # the fixture in the repository is only read

    status = d1(tmp_path, "status")
    assert "실측 프로세스 없음" in status.stdout and "# D1 베이스라인 실측: dryrun" in status.stdout
    assert "D1_BASELINE_EXIT 0" in status.stdout

    units = d1(tmp_path, "units", "100", "99.3", "30")
    assert units.returncode == 0, units.stdout + units.stderr
    assert "소모 0.70단위 · 시간당 1.40단위 (30분 기준)" in units.stdout
    report = json.loads((keep / "runs" / "d1_baseline_dryrun" / "report.json").read_text(encoding="utf-8"))
    assert report["compute_units"]["spent"] == 0.7 and report["passes_run_now"] == []
    log = read_jsonl(keep / "experiments_log.jsonl")
    assert len(log) == 2 and log[1]["supersedes"] == log[0]["time_utc"] and log[1]["compute_units"] == 0.7

    again = d1(tmp_path)                                                       # same command again: finished passes are kept
    assert again.returncode == 0 and again.stdout.count("끝난 실행이 있어 다시 돌리지 않습니다") == 2
    assert d1(tmp_path, "bogus").returncode == 2


def test_run_d1_baseline_variants_get_their_own_folder(tmp_path):
    done = d1(tmp_path, KW_TAG="b8", KW_D1_ARGS="--env KW_BATCH=8", KW_D1_CAPTURE="0")
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    report = json.loads((tmp_path / "dry" / "runs" / "d1_baseline_dryrun_b8" / "report.json").read_text(encoding="utf-8"))
    assert report["baseline_env"] == {"KW_BATCH": "8"} and report["plain"]["timing"]["n_progress_lines"] == 5
    assert report["capture"] is None


def git(repo, *args):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_AUTHOR_DATE": "2026-11-28T00:00:00Z", "GIT_COMMITTER_DATE": "2026-11-28T00:00:00Z"}
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env, check=True).stdout.strip()


def bundle(repo, *args):
    return subprocess.run(["bash", str(REPO / "tools" / "make_code_bundle.sh"), *args], capture_output=True, text=True,
                          env={**os.environ, "KW_REPO": str(repo)})


def test_make_code_bundle_packs_tracked_files_only(tmp_path):
    import tarfile
    repo = tmp_path / "repo"
    (repo / "kw").mkdir(parents=True)
    (repo / "kw" / "a.py").write_text("print(1)\n", encoding="utf-8")
    (repo / "docs").mkdir()
    (repo / "docs" / "실측.md").write_text("# 문서\n", encoding="utf-8")
    (repo / ".gitignore").write_text("data/\ndist/\n", encoding="utf-8")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "first")
    commit = git(repo, "rev-parse", "--short=12", "HEAD")
    (repo / "data").mkdir()
    (repo / "data" / "photo.jpg").write_bytes(b"\xff\xd8 not a photo")          # ignored: must never travel

    done = bundle(repo)
    assert done.returncode == 0, done.stdout + done.stderr
    archive = repo / "dist" / f"kwater_code_{commit}.tar.gz"
    assert archive.is_file() and "MyDrive/kwater/code/" in done.stdout
    with tarfile.open(archive) as tar:
        names = sorted(member.name for member in tar.getmembers() if member.isfile())
        assert names == [".gitignore", "BUNDLE_COMMIT", "docs/실측.md", "kw/a.py"]
        assert tar.extractfile("BUNDLE_COMMIT").read().decode() == commit
    first = archive.read_bytes()
    assert bundle(repo).returncode == 0 and archive.read_bytes() == first       # rebuilding gives the same bytes

    zipped = bundle(repo, "--zip")
    assert zipped.returncode == 0 and (repo / "dist" / "kw_code.zip").is_file()

    (repo / "kw" / "b.py").write_text("print(2)\n", encoding="utf-8")           # untracked work
    dirty = bundle(repo)
    assert dirty.returncode == 1 and "kw/b.py" in dirty.stdout and "멈춥니다" in dirty.stdout
    allowed = bundle(repo, "--allow-dirty")
    assert allowed.returncode == 0 and archive.read_bytes() == first            # still only what is committed

    (repo / "kw" / "weights.safetensors").write_bytes(b"0" * 16)                # a weight file committed by mistake
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "oops")
    refused = bundle(repo)
    assert refused.returncode == 1 and "weights.safetensors" in refused.stdout
    assert bundle(repo, "--bogus").returncode == 2


NOTEBOOK = REPO / "notebooks" / "01_baseline_measure.ipynb"


def test_notebook_is_valid_and_thin():
    import nbformat
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    assert nb.nbformat == 4 and nb.cells[0].cell_type == "markdown" and nb.cells[-1].cell_type == "markdown"
    code = [cell for cell in nb.cells if cell.cell_type == "code"]
    assert len(code) == 9 and all(not cell.outputs and cell.execution_count is None for cell in code)
    source = "\n".join(cell.source for cell in code)
    for needle in ("KW_DRY_RUN", "colab/setup_env.sh", "colab/run_d1_baseline.sh", "kwater_code_*.tar.gz", "units"):
        assert needle in source
    assert max(len(cell.source.splitlines()) for cell in code) <= 40             # the work is in the scripts
    assert all(re.search("[가-힣]", cell.source) for cell in nb.cells if cell.cell_type == "markdown")


def test_notebook_dry_run_executes_end_to_end(tmp_path, monkeypatch):
    import nbformat
    from nbclient import NotebookClient
    monkeypatch.setenv("KW_DRY_RUN", "1")
    monkeypatch.setenv("KW_D1_DRY_DIR", str(tmp_path / "dry"))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("FAKE_BASELINE_SLEEP", "0.01")
    for key in ("KW_BATCH", "KW_TAG", "KW_LABEL", "KW_D1_ARGS", "KW_D1_CAPTURE", "KW_D1_FRESH", "KW_DETACH", "KW_REPO"):
        monkeypatch.delenv(key, raising=False)
    nb = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOK.parent)}})
    client.execute()                                                          # raises CellExecutionError on any failing cell
    outputs = []
    for cell in nb.cells:
        if cell.cell_type == "code":
            assert not [o for o in cell.outputs if o.output_type == "error"]
            outputs.append("".join(o.get("text", "") for o in cell.outputs if o.output_type == "stream"))
    assert "DRY_RUN True" in outputs[0]
    assert "| 패키지 | 채점 환경 | 지금 | 판정 |" in outputs[3] and "torch 차이:" in outputs[3]
    assert "D1_BASELINE_EXIT 0" in outputs[5] and "== 3/4 실측 ==" in outputs[5]
    assert outputs[6].rstrip().endswith("D1_BASELINE_EXIT 0")
    assert "# D1 베이스라인 실측: dryrun" in outputs[7]
    assert "소모 0.60단위" in outputs[8]
    report = json.loads((tmp_path / "dry" / "runs" / "d1_baseline_dryrun" / "report.json").read_text(encoding="utf-8"))
    assert report["compute_units"]["spent"] == 0.6 and report["capture"]["raw"]["n_lines"] == 40
    assert len(read_jsonl(tmp_path / "dry" / "persist" / "experiments_log.jsonl")) == 2
