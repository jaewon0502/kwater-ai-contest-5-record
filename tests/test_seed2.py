"""Seed-2 output average (02_검증/분류_v2_20261130/prereg_seed2.md): run-script recipe, HF / L4 drivers (dry runs, no
network, no GPU) and tools/seed2_gate.py (synthetic, and the real 27B OOF when it is on this Mac).

    KW_DATA_DIR=../06_코드/data .venv/bin/python -m pytest tests/test_seed2.py -q
"""
import json
import os
import subprocess

import pytest

from kw import paths
from kw.rt.codes import MAJOR_CODES
from tests.test_vast_scripts import _dry
from tools import seed2_gate as sg

SERVER = paths.REPO / "server"
BIG = paths.REPO.parent / "06_코드_big" / "dist"
OOF = BIG / "oof27" / "oof_raw"
HAVE = all((OOF / f"f{k}" / "hdr" / "raw.jsonl").is_file() for k in range(3)) and (paths.VAL_DIR / "all" / "truth.jsonl").is_file()


def _with_env(extra, fn):
    old = {k: os.environ.get(k) for k in extra}
    os.environ.update(extra)
    try:
        return fn()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _args_of(cmd):
    """kw.train_lora arguments without --out/--notes/--holdout/--ckpt-mirror values (the run's own name and fold)."""
    words, out, skip = cmd.split(), [], False
    for w in words[words.index("kw.train_lora") + 1:]:
        if skip:
            skip = False
            continue
        if w in ("--out", "--notes", "--holdout", "--ckpt-mirror"):
            skip = True
            continue
        if w.startswith("code=") or w.startswith("cls_v2") or w in ("c0_f0", "s2_f0"):
            continue
        out.append(w)
    return out


def test_s2_recipe_is_the_b0_command_with_the_seed_only(tmp_path):
    done, cmds, shm = _with_env({"KW_RECIPE": "s2"}, lambda: _dry(tmp_path, "cand_f0 cand_f1 cand_f2 full adapters"))
    assert done.returncode == 0, done.stderr[-2000:]
    trains = [c for c in cmds if "kw.train_lora" in c]
    assert [next(a.split("/")[-1] for a in c.split() if "/runs/" in a) for c in trains] == ["s2_f0", "s2_f1", "s2_f2", "s2_all"]
    for c in trains:
        assert "--seed 1042" in c
        for flag in ("--analysis", "--pairs", "--soft-targets", "--soft-last-epoch", "--epochs", "--ext-"):
            assert flag not in c
    (tmp_path / "c").mkdir()
    done, cmds0, _ = _dry(tmp_path / "c", "c0_f0")
    c0 = next(c for c in cmds0 if "kw.train_lora" in c).replace(str(tmp_path / "c"), str(tmp_path))
    s2 = _args_of(trains[0])
    assert s2[-2:] == ["--seed", "1042"] and s2[:-2] == _args_of(c0), (s2, _args_of(c0))


def test_harm0_stops_or_continues(tmp_path):
    files = {"out/harm0.json": json.dumps({"verdict": "stop_harm"})}
    done, cmds, shm = _with_env({"KW_RECIPE": "s2"}, lambda: _dry(tmp_path, "harm0 adapters", files))
    assert done.returncode == 0 and any("seed2_gate.py fold0" in c and "s2_f0/raw.jsonl" in c for c in cmds)
    assert (shm / "out" / "DONE").read_text().startswith("STOPPED harm0 stop_harm")
    (tmp_path / "b").mkdir()
    files = {"out/harm0.json": json.dumps({"verdict": "continue"})}
    done, cmds, shm = _with_env({"KW_RECIPE": "s2"}, lambda: _dry(tmp_path / "b", "harm0", files))
    assert done.returncode == 0 and (shm / "out" / "DONE").read_text().startswith("OK")


def test_hf_driver_dry_runs_seed2_jobs(tmp_path):
    plans = {"s2f0": "cand_f0 adapters val_f0 envcheck harm0", "s2f1": "cand_f1 adapters", "s2f2": "cand_f2 adapters",
             "s2all": "full adapters"}
    for job, expect in plans.items():
        env = dict(os.environ, KW_DRYRUN="1", KW_JOB=job, KW_LOCAL=str(tmp_path / job), KW_BUDGET_HOURS="2")
        env.pop("KW_BUNDLE", None)
        done = subprocess.run(["bash", str(SERVER / "hf_cls_v2.sh"), "up"], env=env, capture_output=True, text=True)
        assert done.returncode == 0, (job, done.stdout, done.stderr)
        spawn = next(line for line in done.stdout.splitlines() if "sandbox spawn" in line)
        assert f"KW_PLAN=env inputs model {expect}" in spawn and "KW_RECIPE=s2" in spawn and "build" not in spawn


def test_l4_scripts_dry(tmp_path):
    for s in ("hf_s2_l4.sh", "s2_l4_inner.sh"):
        assert subprocess.run(["bash", "-n", str(SERVER / s)]).returncode == 0
    env = dict(os.environ, KW_DRYRUN="1", KW_LOCAL=str(tmp_path / "local"), KW_S2_ADAPTERS=str(tmp_path / "a"),
               KW_S2L4_STAGE=str(tmp_path / "stage"), KW_MAX_HOURS="1.3")
    out = ""
    for action in ("stage", "up", "loop", "kill", "gate"):
        done = subprocess.run(["bash", str(SERVER / "hf_s2_l4.sh"), action], env=env, capture_output=True, text=True)
        assert done.returncode == 0, (action, done.stdout, done.stderr)
        out += done.stdout
    assert out.count("cast_adapter_bf16.py") == 3 and "make_l4_subset.py --folds 0 1 2" in out and "git archive 4b3e658" in out
    assert "l4x1" in out and "s2_l4_inner.sh" in out and "sandbox kill" in out
    assert "seed2_gate.py final" in out and "--b0-check" in out and "val_s2_f2/raw.jsonl" in out
    ienv = dict(os.environ, KW_S2L4_DRY="1", KW_S2L4_OUT=str(tmp_path / "iout"), KW_S2L4_K=str(paths.REPO))
    done = subprocess.run(["bash", str(SERVER / "s2_l4_inner.sh")], env=ienv, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    vals = [c for c in (tmp_path / "iout" / "commands.log").read_text().splitlines() if "big.exl3_val" in c]
    folds = [c.split("--fold ")[1].split()[0] for c in vals]
    assert folds == ["0", "0", "1", "2"] and all("--max-new-tokens header --batch-size 50" in c for c in vals)
    assert all("--concurrency 16" in c and "triton_cache.tar" in c for c in vals)
    assert "b0_f0" in vals[0] and "s2_f2" in vals[3]


def _raw(path, rows):
    path.write_text("".join(json.dumps({"image_id": i, "header_probs": p}) + "\n" for i, p in rows))
    return path


def test_average_means_and_refuses_mismatch(tmp_path):
    a = _raw(tmp_path / "a.jsonl", [("x", {c: 0.2 for c in MAJOR_CODES}), ("y", {c: 1.0 for c in MAJOR_CODES})])
    b = _raw(tmp_path / "b.jsonl", [("x", {c: 0.6 for c in MAJOR_CODES}), ("y", {c: 0.0 for c in MAJOR_CODES})])
    assert sg.average(a, b, tmp_path / "m.jsonl") == 2
    m = {json.loads(l)["image_id"]: json.loads(l)["header_probs"] for l in (tmp_path / "m.jsonl").read_text().splitlines()}
    assert m["x"]["other"] == pytest.approx(0.4) and m["y"]["fall_height"] == pytest.approx(0.5)
    c = _raw(tmp_path / "c.jsonl", [("x", {c: 0.6 for c in MAJOR_CODES})])
    with pytest.raises(SystemExit):
        sg.average(a, c, tmp_path / "n.jsonl")
    d = _raw(tmp_path / "d.jsonl", [("x", {c: 0.6 for c in MAJOR_CODES[:-1]}), ("y", {c: 0.0 for c in MAJOR_CODES})])
    with pytest.raises(SystemExit):
        sg.average(a, d, tmp_path / "n.jsonl")


@pytest.mark.skipif(not HAVE, reason="27B OOF 기록이나 정답 파일이 없습니다")
def test_final_with_b0_as_seed2_reproduces_the_shipped_judgement(tmp_path):
    """s2 = B0 itself: the mean is B0, so 52.19 / 55.05, difference 0, verdict keep, and the shipping thresholds are
    select.json's (the refit is the shipped rule)."""
    raws = [f"{k}={OOF / f'f{k}' / 'hdr' / 'raw.jsonl'}" for k in range(3)]
    import argparse
    rep = sg.cmd_final(argparse.Namespace(s2=raws, b0=None, b0_check=OOF / "f0" / "hdr" / "raw.jsonl", work=tmp_path,
                                          json=None, select=tmp_path / "sel.json"))
    assert rep["verdict"] == "keep" and rep["drift_b0_f0"]["diff"] == 0
    assert rep["strict"]["b0"] == pytest.approx(52.1924, abs=1e-3) and rep["strict"]["diff"] == 0
    assert rep["lenient"]["base"] == pytest.approx(55.047, abs=1e-3) and rep["lenient"]["diff"] == 0
    ship = json.loads((BIG / "oof27" / "select.json").read_text())["header_thresholds"]
    assert all(abs(rep["shipping_thresholds_avg"][c] - ship[c]) < 1e-5 for c in MAJOR_CODES)
    assert not (tmp_path / "sel.json").exists()          # written only on adopt


@pytest.mark.skipif(not HAVE, reason="27B OOF 기록이나 정답 파일이 없습니다")
def test_final_stops_on_drift(tmp_path):
    raws = [f"{k}={OOF / f'f{k}' / 'hdr' / 'raw.jsonl'}" for k in range(3)]
    e2 = BIG / "big27" / "out" / "val_e1_hdr" / "raw.jsonl"     # another adapter: far from the OOF raw
    if not e2.is_file():
        pytest.skip("bf16 e1 기록이 없습니다")
    import argparse
    rep = sg.cmd_final(argparse.Namespace(s2=raws, b0=None, b0_check=e2, work=tmp_path, json=None, select=None))
    assert rep["verdict"] == "stop_drift" and abs(rep["drift_b0_f0"]["diff"]) > 0.3


def test_hf_layout_keeps_every_training_path_under_the_private_root(tmp_path):
    """The HF sandbox layout of server/hf_cls_v2_inner.sh (KW_SHM, KW_CKPT_MIRROR) moved under a temporary /work:
    every path kw.train_lora checks with --private-root (train file, out, mirror, log) lies under it. The s2f0 run of
    11/30 stopped at once because the mirror was /work/mirror."""
    inner = (SERVER / "hf_cls_v2_inner.sh").read_text()
    line = next(l for l in inner.splitlines() if l.startswith("export KW_SHM="))
    env_hf = dict(kv.split("=", 1) for kv in line.split()[1:])
    work = tmp_path / "work"
    remap = lambda v: v.replace("/work", str(work))   # noqa: E731
    shm = remap(env_hf["KW_SHM"])
    (work / "kw").parent.mkdir(parents=True, exist_ok=True)
    (work / "kw").symlink_to(paths.REPO)
    for d in ("out", "built"):
        (tmp_path / "work" / "private" / d).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, KW_SHM=shm, KW_WORK=str(work), KW_CKPT_MIRROR=remap(env_hf["KW_CKPT_MIRROR"]),
               KW_DRYRUN="1", KW_PLAN="cand_f0 full", KW_RECIPE="s2", KW_BUDGET_HOURS="2", KW_PYTHON=os.sys.executable)
    done = subprocess.run(["bash", str(SERVER / "vast_cls_v2.sh")], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    trains = [c for c in (work / "private" / "out" / "commands.log").read_text().splitlines() if "kw.train_lora" in c]
    assert len(trains) == 2
    for c in trains:
        w = c.split()
        root = w[w.index("--private-root") + 1]
        for flag in ("--train-file", "--out", "--ckpt-mirror", "--log-file"):
            assert w[w.index(flag) + 1].startswith(root + "/"), (flag, w[w.index(flag) + 1], root)


def _fold0_raw(path, ids, value):
    path.write_text("".join(json.dumps({"image_id": i, "header_probs": {c: value(i, c) for c in MAJOR_CODES}}) + "\n" for i in ids))
    return path


@pytest.mark.skipif(not HAVE, reason="27B OOF 기록이나 정답 파일이 없습니다")
def test_fold0_gate_uses_the_shared_photos(tmp_path):
    """tools/fold0_gate.py: a 347-photo record against the 348-photo OOF raw compares on the 347 shared photos (the
    s2f0 envcheck stopped on this); the same probabilities give 0 and pass / continue; --average of b0 with itself is b0."""
    from tools import fold0_gate as fg
    raw = OOF / "f0" / "hdr" / "raw.jsonl"
    recs = [json.loads(l) for l in raw.read_text().splitlines() if l.strip()]
    short = tmp_path / "short.jsonl"
    short.write_text("".join(json.dumps(r) + "\n" for r in recs[1:]))
    import argparse
    env = fg.cmd_envcheck(argparse.Namespace(here=short, record=raw))
    assert env["photos"] == len(recs) - 1 and env["diff"] == 0 and env["verdict"] == "pass"
    harm = fg.cmd_harm(argparse.Namespace(b0=raw, cand=short, average=True, min=0.0))
    assert harm["diff"] == 0 and harm["verdict"] == "continue"
    worse = _fold0_raw(tmp_path / "w.jsonl", [r["image_id"] for r in recs], lambda i, c: 0.5)
    harm = fg.cmd_harm(argparse.Namespace(b0=raw, cand=worse, average=False, min=-1.0))
    assert harm["verdict"] == "stop_harm" and harm["diff"] < -1.0
    with pytest.raises(SystemExit):
        fg.cmd_envcheck(argparse.Namespace(here=_fold0_raw(tmp_path / "few.jsonl", [r["image_id"] for r in recs[:100]],
                                                           lambda i, c: 0.5), record=raw))


def test_distill_recipe_and_hf_jobs(tmp_path):
    """prereg_distill_fall.md: the distill recipe is the B0 command plus the soft targets with positives allowed (every
    epoch); d0..dall jobs ship the per-fold soft_targets.jsonl and no bundle."""
    done, cmds, shm = _with_env({"KW_RECIPE": "distill"}, lambda: _dry(tmp_path, "cand_f0"))
    assert done.returncode == 0, done.stderr[-2000:]
    c = next(x for x in cmds if "kw.train_lora" in x)
    assert "--soft-targets" in c and c.split("--soft-targets ")[1].split()[0].endswith("/distill/soft_targets.jsonl")
    assert "--soft-allow-positive" in c and "--soft-last-epoch" not in c and "--seed" not in c and "/runs/distill_f0" in c
    soft = tmp_path / "soft.jsonl"
    soft.write_text("{}\n")
    for job, expect in {"d0": "cand_f0 adapters", "d1": "cand_f1 adapters", "dall": "full adapters"}.items():
        env = dict(os.environ, KW_DRYRUN="1", KW_JOB=job, KW_LOCAL=str(tmp_path / job), KW_BUDGET_HOURS="2", KW_DISTILL=str(soft))
        env.pop("KW_BUNDLE", None)
        out = subprocess.run(["bash", str(SERVER / "hf_cls_v2.sh"), "up"], env=env, capture_output=True, text=True)
        assert out.returncode == 0, (job, out.stdout, out.stderr)
        spawn = next(line for line in out.stdout.splitlines() if "sandbox spawn" in line)
        assert f"KW_PLAN=env inputs model {expect}" in spawn and "KW_RECIPE=distill" in spawn


def test_l4_inner_takes_a_spec_list(tmp_path):
    ienv = dict(os.environ, KW_S2L4_DRY="1", KW_S2L4_OUT=str(tmp_path / "o"), KW_S2L4_K=str(paths.REPO),
                KW_L4_SPECS="b0_f0:0 s2_f0:0 distill_f0:0")
    done = subprocess.run(["bash", str(SERVER / "s2_l4_inner.sh")], env=ienv, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    log = (tmp_path / "o" / "commands.log").read_text()
    vals = [c for c in log.splitlines() if "big.exl3_val" in c]
    assert len(vals) == 3 and all("--fold 0" in c for c in vals) and "distill_f0" in vals[2]
    assert "distill_f0_e3_bf16.tar" in log


def test_l4_driver_distill0_dry(tmp_path):
    env = dict(os.environ, KW_DRYRUN="1", KW_L4_JOB="distill0", KW_LOCAL=str(tmp_path / "l"), KW_DISTILL_ADAPTER=str(tmp_path / "d.tar"),
               KW_S2L4_STAGE=str(tmp_path / "stage"), KW_MAX_HOURS="1.2")
    out = ""
    for action in ("stage", "up", "gate"):
        done = subprocess.run(["bash", str(SERVER / "hf_s2_l4.sh"), action], env=env, capture_output=True, text=True)
        assert done.returncode == 0, (action, done.stdout, done.stderr)
        out += done.stdout
    assert out.count("cast_adapter_bf16.py") == 2 and "s2f0/out/adapters/s2_f0_e3.tar" in out and str(tmp_path / "d.tar") in out
    assert "make_l4_subset.py --folds 0 --out" in out and 'KW_L4_SPECS=b0_f0:0 s2_f0:0 distill_f0:0' in out
    assert "distill_gate.py" in out and "val_distill_f0/raw.jsonl" in out and "seed2_gate" not in out
