"""server/vast_cls_v2.sh and server/vast_drive.sh (C-4): syntax and dry runs (no network, no GPU).

    .venv/bin/python -m pytest tests/test_vast_scripts.py -q
"""
import json
import os
import subprocess
import sys

from kw import paths

RUN = paths.REPO / "server" / "vast_cls_v2.sh"
DRIVE = paths.REPO / "server" / "vast_drive.sh"


def test_scripts_parse():
    for script in (RUN, DRIVE):
        assert subprocess.run(["bash", "-n", str(script)]).returncode == 0


def _dry(tmp_path, plan, files=None):
    work, shm = tmp_path / "work", tmp_path / "shm"
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "kw").exists():
        (work / "kw").symlink_to(paths.REPO)
    (shm / "built").mkdir(parents=True, exist_ok=True)
    (shm / "out").mkdir(parents=True, exist_ok=True)
    for name, text in (files or {}).items():
        (shm / name).write_text(text)
    env = dict(os.environ, KW_SHM=str(shm), KW_WORK=str(work), KW_DRYRUN="1", KW_PLAN=plan, KW_BUDGET_HOURS="10",
               KW_PYTHON=sys.executable)
    done = subprocess.run(["bash", str(RUN)], env=env, capture_output=True, text=True)
    log = (shm / "out" / "commands.log").read_text() if (shm / "out" / "commands.log").exists() else ""
    return done, log.splitlines(), shm


BUILT = {"built/soft_targets.jsonl": "{}\n", "built/analysis_train.jsonl": "{}\n", "built/pairs_train.jsonl": "{}\n"}


def test_dry_run_of_the_whole_plan(tmp_path):
    done, cmds, shm = _dry(tmp_path, "env shm inputs model build c0_f0 cand_f0 val_f0 gate0 cand_f1 val_f1 cand_f2 val_f2 gate full adapters", BUILT)
    assert done.returncode == 0, done.stderr[-2000:]
    trains = [c for c in cmds if "kw.train_lora" in c]
    assert [next(a.split("/")[-1] for a in c.split() if "/runs/" in a) for c in trains] == ["c0_f0", "cand_f0", "cand_f1", "cand_f2", "cand_all"]
    assert all("--private-root" in c and "--max-projected-hours 2.5" in c for c in trains)
    c0, cand = trains[0], trains[1]
    assert "--analysis" not in c0 and "--soft-targets" not in c0 and "--pairs" not in c0
    for flag in ("--analysis", "--pairs", "--soft-targets", "--epochs 3", "--soft-last-epoch 2"):
        assert flag in cand
    vals = [c for c in cmds if "kw.infer_cls_v2" in c]
    assert sum("--no-prefix" in c for c in vals) == 4 and len(vals) == 7      # b0 x3 + c0 no prefix; cand x3 with
    assert any("cls_v2_gate.py fold0 --c5" in c for c in cmds) and any("cls_v2_gate.py final" in c for c in cmds)
    assert (shm / "out" / "DONE").read_text().startswith("OK")


def test_fold0_failure_moves_to_the_next_recipe(tmp_path):
    files = dict(BUILT, **{"out/gate0_cand.json": json.dumps({"verdict": "fail"})})
    done, cmds, shm = _dry(tmp_path, "gate0 cand_f1", files)
    assert done.returncode == 0, done.stderr[-2000:]
    d1 = [c for c in cmds if "kw.train_lora" in c]
    assert len(d1) == 2 and "/runs/d1_f0" in d1[0] and "/runs/d1_f1" in d1[1]
    assert "--analysis" not in d1[0] and "--pairs" in d1[0]
    assert (shm / "out" / "recipe").read_text().strip() == "d1"


def test_an_empty_last_recipe_stops(tmp_path):
    files = {"built/analysis_train.jsonl": "{}\n", "out/recipe": "d1", "out/gate0_d1.json": json.dumps({"verdict": "fail"})}
    done, cmds, shm = _dry(tmp_path, "gate0", files)                 # no soft targets, no pairs: d2 would be B0
    assert done.returncode == 0 and (shm / "out" / "DONE").read_text().startswith("STOPPED gate0 nothing_left")


def test_driver_dry_commands(tmp_path):
    env = dict(os.environ, KW_DRYRUN="1", VAST_HOST="example.invalid", VAST_PORT="22", KW_LOCAL=str(tmp_path),
               KW_BUDGET_HOURS="6")
    for action, expect in (("start", "vast_cls_v2.sh"), ("wipe", "rm -rf"), ("loop", "rsync")):
        done = subprocess.run(["bash", str(DRIVE), action], env=env, capture_output=True, text=True)
        assert done.returncode == 0 and expect in done.stdout, (action, done.stdout, done.stderr)
    assert "Destroy" in (tmp_path / "ledger.jsonl").read_text()


def test_text_steps_run_only_with_text_inputs(tmp_path):
    done, cmds, _shm = _dry(tmp_path / "a", "text_sft text_dpo_pre text_dpo")
    assert done.returncode == 0 and not any("kw.train_text" in c for c in cmds)
    files = {"text/sft.jsonl": "{}\n", "text/dpo.jsonl": "{}\n"}
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "shm" / "text").mkdir(parents=True)
    done, cmds, _shm = _dry(tmp_path / "b", "text_sft text_dpo_pre text_dpo", files)
    texts = [c for c in cmds if "kw.train_text" in c]
    assert done.returncode == 0 and len(texts) == 3, done.stderr[-1500:]
    assert "--mode sft" in texts[0] and "--preflight --preflight-steps 20" in texts[1] and "--preflight" not in texts[2]
    assert all("--holdout-fold 0" in c for c in texts) and "--ref-adapter" in texts[2]


HFD = paths.REPO / "server" / "hf_cls_v2.sh"


def test_hf_driver_dry_runs_each_job(tmp_path):
    assert subprocess.run(["bash", "-n", str(HFD)]).returncode == 0
    assert subprocess.run(["bash", "-n", str(paths.REPO / "server" / "hf_cls_v2_inner.sh")]).returncode == 0
    plans = {"f0": "cand_f0 val_f0 envcheck gate0", "f1": "cand_f1 val_f1", "all": "build full", "text": "text_sft text_dpo_pre"}
    for job, expect in plans.items():
        env = dict(os.environ, KW_DRYRUN="1", KW_JOB=job, KW_LOCAL=str(tmp_path / job), KW_BUDGET_HOURS="3",
                   KW_BUNDLE=str(tmp_path), KW_TEXT_TRAIN=str(tmp_path))
        done = subprocess.run(["bash", str(HFD), "up"], env=env, capture_output=True, text=True)
        out = done.stdout
        assert done.returncode == 0, (job, out, done.stderr)
        assert "a100-large" in out and f"KW_PLAN={expect}" not in out
        spawn = next(line for line in out.splitlines() if "sandbox spawn" in line)
        assert all(step in spawn for step in expect.split()) and "hf_cls_v2_inner.sh" in spawn



def test_drop_runs_off_stops_after_a_failed_fold0(tmp_path):
    files = dict(BUILT, **{"out/gate0_cand.json": json.dumps({"verdict": "fail"})})
    work, shm = tmp_path / "work", tmp_path / "shm"
    os.environ["KW_DROP_RUNS"] = "0"
    try:
        done, cmds, shm = _dry(tmp_path, "gate0 cand_f1", files)
    finally:
        os.environ.pop("KW_DROP_RUNS")
    assert done.returncode == 0 and not any("kw.train_lora" in c for c in cmds)
    assert (shm / "out" / "DONE").read_text().startswith("STOPPED gate0 cand fail")



def test_analysis_only_recipe_has_no_stage_boundary_and_one_run(tmp_path):
    """Both teachers failed and no pairs: cand = --analysis only (no --soft-last-epoch, which kw.train_lora would refuse);
    a failed fold 0 then stops, since d1 would be the B0 recipe again."""
    files = {"built/analysis_train.jsonl": "{}\n", "built/pairs_train.jsonl": ""}
    done, cmds, shm = _dry(tmp_path, "cand_f0", files)
    cand = next(c for c in cmds if "kw.train_lora" in c)
    assert done.returncode == 0 and "--analysis" in cand and "--soft-last-epoch" not in cand and "--pairs" not in cand
    files2 = dict(files, **{"out/gate0_cand.json": json.dumps({"verdict": "fail"})})
    (tmp_path / "b").mkdir()
    done, cmds, shm = _dry(tmp_path / "b", "gate0", files2)
    assert done.returncode == 0 and (shm / "out" / "DONE").read_text().startswith("STOPPED gate0 nothing_left")
