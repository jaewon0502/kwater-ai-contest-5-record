"""B200 실행 꾸러미 (server/b200/run_all.sh, tools/build_b200_bundle.sh, tools/b200_{kernel,bench}_check.py,
tools/b200_oof_summary.py, tools/collect_results.py, the oof / XL / max-steps parts of server/vast_cls_v2.sh): dry runs
and synthetic records only (no GPU, no network).

    KW_DATA_DIR=<abs data> .venv/bin/python -m pytest tests/test_b200_bundle.py -q
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

import pytest

from kw import paths
from tests.test_vast_scripts import _dry
from tools import b200_bench_check as bc
from tools import b200_oof_summary as oofs
from tools import collect_results as cr

B200 = paths.REPO / "server" / "b200"
REF = B200 / "ref_v2f0_a100_steps.json"


def _bundle(tmp_path, jobs="jobs_draft.txt"):
    b = tmp_path / "bundle"
    b.mkdir()
    shutil.copy(B200 / "run_all.sh", b / "run_all.sh")
    shutil.copy(B200 / jobs, b / "jobs.txt")
    (b / "BUNDLE_MANIFEST.sha256").write_text("")
    work = tmp_path / "w"
    (work / "work").mkdir(parents=True)
    (work / "work" / "kw").symlink_to(paths.REPO)
    return b, work


def _run(b, work, *args, **env):
    e = dict(os.environ, KW_DRYRUN="1", KW_B200_WORK=str(work), KW_PYTHON=sys.executable, KW_DRY_GPUS="1", **env)
    done = subprocess.run(["bash", str(b / "run_all.sh"), *args], env=e, capture_output=True, text=True, timeout=180)
    f = work / "b200_logs" / "run_all.log"
    return done, f.read_text() if f.is_file() else ""


def _jobs(log):
    return {re.search(r"/jobs/([^/]+)/private", l).group(1): l for l in log.splitlines() if "vast_cls_v2.sh" in l and "KW_SHM=" in l}


@pytest.mark.parametrize("script", ["server/b200/run_all.sh", "server/b200/rehearsal_inner.sh", "server/hf_b200_rehearsal.sh",
                                    "tools/build_b200_bundle.sh", "tools/build_b200_weights.sh", "tools/build_b200_image.sh",
                                    "server/vast_cls_v2.sh"])
def test_bash_syntax(script):
    assert subprocess.run(["bash", "-n", str(paths.REPO / script)]).returncode == 0


def test_dry_run_all_phases(tmp_path):
    b, work = _bundle(tmp_path)
    done, log = _run(b, work)
    assert done.returncode == 0, done.stderr[-2000:]
    for phase in ("preflight", "env", "smoke", "model", "data", "bench", "probe", "jobs", "package"):
        assert f"] {phase}" in log, phase
    assert "requirements_base.txt" in log and "--require-hashes" in log and "b200_kernel_check.py" in log
    assert "DATA_FILES.sha256" in log and "kw.qwen35 download" in log
    # review 096ab49: no GPU check without a time limit (a hang would idle every GPU for the whole window)
    assert re.search(r"\+ timeout --kill-after=60 1800 .+/tools/b200_kernel_check\.py --json", log)
    assert re.search(r"^\+ timeout --kill-after=60 600 .*python\S* -$", log, re.M)               # the versions check
    assert re.search(r"\+ timeout --kill-after=60 10800 .+ -m kw\.qwen35 download", log)
    dec = next(l for l in log.splitlines() if "kw.infer_cls_v2" in l)                         # decode check after the bench
    assert dec.startswith("+ timeout --kill-after=60 900 env CUDA_VISIBLE_DEVICES=0 ") and "--limit 8 --no-prefix" in dec
    assert "/jobs/bench_A/private/decode/epoch-3 " in dec and "/b200_logs/decode_A" in dec
    assert "+ tar --remove-files -cf " in log                                                  # adapters not stored twice
    # planning 12/03: resume checkpoints ride in the models tar, the classifier fold models in an optional third file
    assert "model/*.safetensors and resume checkpoints)" in log and "_foldmodels.tar (classifier fold models" in log
    assert "--exclude='*/resume_ckpt/*.tar*'" in (B200 / "run_all.sh").read_text()
    assert "-path '*/resume_ckpt/*/step-*.tar'" in (B200 / "run_all.sh").read_text()
    status = (work / "b200_logs" / "STATUS").read_text().split()
    assert status[0] == "DONE" and [x.rsplit("_", 1)[1] for x in status[1:]] == ["scores.tar", "models.tar", "foldmodels.tar"]
    runs = _jobs(log)
    probes = {k: v for k, v in runs.items() if k.startswith("probe_")}
    assert set(probes) == {"probe_clf_dinov2_e2o", "probe_clf_dinov2_org", "probe_clf_siglip2_e2o", "probe_clf_siglip2_org",
                           "probe_clsvis", "probe_cls", "probe_curr", "probe_j", "probe_lowlr", "probe_noext", "probe_currxl",
                           "probe_clf_convnext_org", "probe_clf_eva02_org", "probe_clf_convnext_e2o", "probe_clf_eva02_e2o"}
    assert "KW_TRAIN_MAX_STEPS=3" in probes["probe_clsvis"] and "KW_V2_LORA_VISION=1" in probes["probe_clsvis"]
    assert "KW_V2_EPOCHS=2 KW_V2_EXT_ONLY_EPOCHS=1 KW_V2_MIX_FROM=2 KW_V2_EXT_LIMIT=16" in probes["probe_curr"]
    assert "KW_PLAN=env inputs clf_siglip2_e2o_f0 " in probes["probe_clf_siglip2_e2o"] and "KW_CLF_MAX_STEPS=3" in probes["probe_clf_siglip2_e2o"]
    assert all(("KW_CLF_SAVE_FOLD=0" in v) == k.startswith("probe_clf_") for k, v in probes.items())   # probes save no fold model
    runs = {k: v for k, v in runs.items() if not k.startswith("probe_")}
    assert len(runs) == 46 and all("timeout --kill-after=120" in l for l in runs.values())
    assert all(re.search(r" KW_KILL_AT=\d+ ", l) for l in runs.values())                   # the outer timeout's end
    assert "KW_PLAN=env inputs gen_f1 " in runs["gen_noext_f1"] and "KW_GEN_FROM=noext_f1" in runs["gen_noext_f1"]
    assert "KW_PLAN=env inputs cand_f1 oof_f1 gen_f1 " in runs["j_f1"] and "KW_GEN_FROM=self" in runs["j_f1"]
    assert not any(k.startswith("gen_j") for k in runs) and "KW_BUDGET_HOURS=8.2 " in runs["j_f1"]   # 2 x 4.1
    assert "KW_TRAIN_MAX_STEPS=4" in runs["bench_A"] and "KW_PLAN=env inputs cand_f0 " in runs["bench_A"]
    starts = [l for l in log.splitlines() if ": start " in l]
    assert len(starts) == 45 and "start v2_f0 (tier 1" in starts[0] and "start gen_noext_f2 (tier 7" in starts[-1]
    assert "KW_PLAN=env inputs oof_f0 " in runs["v2_f0"] and "KW_PRE_RUN=v2_f0" in runs["v2_f0"]   # B200 bf16 OOF of v2 f0
    assert re.search(r"\+ tar -xf \S+/upload/pre/v2_f0_e\*\.tar -C \S+/jobs/v2_f0/private/runs/v2_f0", log)
    assert "KW_PLAN=env inputs clf_siglip2_org_all clf_siglip2_org_f0 clf_siglip2_org_f1 clf_siglip2_org_f2 " in runs["clf_siglip2_org"]
    assert "KW_PLAN=env inputs cand_f1 oof_f1 " in runs["v2_f1"] and "KW_V2_SEED" not in runs["v2_f1"]
    assert "KW_V2_MIX=0.8 KW_V2_MIX_FROM=1 KW_V2_EPOCHS=4" in runs["cls_f0"] and "KW_V2_NOEXT=1" in runs["noext_f1"]
    assert "KW_V2_LR=4e-5 KW_V2_LORA_R=32 KW_V2_LORA_DROPOUT=0.1 KW_V2_EPOCHS=4 KW_V2_EXT_SET=clean" in runs["lowlr_all"]
    assert "KW_V2_TEXT=1" in runs["j_all"] and "KW_BUDGET_HOURS=7.8" in runs["v2_all"]   # 2 x 3.9 at speed 1
    assert " 28080 env " in runs["v2_all"]                                               # killed after 7.8 h
    assert "--only v2_all" in log and "b200_results_" in log


def test_dry_run_keeps_the_end_margin(tmp_path):
    b, work = _bundle(tmp_path)
    done, log = _run(b, work, "jobs", KW_HOURS="6", KW_MARGIN_HOURS="2.45")  # ends must be <= 3.55 h (off the 3.5 / 3.6 lines)
    assert done.returncode == 0, done.stderr[-2000:]
    starts = {l.split(": start ")[1].split()[0] for l in log.splitlines() if ": start " in l}
    assert starts == {"v2_f0", "clf_siglip2_org", "clf_dinov2_org", "clf_siglip2_e2o", "clf_dinov2_e2o",
                      "noext_f0", "noext_f1", "noext_f2", "noext_all", "v2_f1", "v2_f2",
                      "curr_f0", "curr_f1", "curr_f2", "curr_all", "currxl_f0", "currxl_f1", "currxl_f2", "currxl_all",
                      "clf_convnext_org", "clf_eva02_org", "clf_convnext_e2o", "clf_eva02_e2o",
                      "gen_v2_f1", "gen_v2_f2", "gen_noext_f0", "gen_noext_f1", "gen_noext_f2"}
    assert "skip v2_all (tier 5, estimate 3.90 h would end later than 2.45 h before the limit)" in log
    (work / "b200_logs" / "speeds.txt").write_text("a 0.5\nb 0.5\nc 2.0\n")              # median 0.5: 2x the A100 time
    done, log = _run(b, work, "jobs", KW_HOURS="12", KW_MARGIN_HOURS="0.75")
    assert "start noext_f0 (tier 2, v2: cand_f0,oof_f0; estimate 5.00 h" in log


def test_dry_run_status_wipe_and_weights_folder(tmp_path):
    b, work = _bundle(tmp_path)
    done, _ = _run(b, work, "status")
    assert done.returncode == 0 and "rung A" in done.stdout
    done, log = _run(b, work, "wipe")
    assert done.returncode == 0 and "+ rm -rf" in log and str(work / "upload") in log
    (b / "weights").mkdir()
    (b / "weights" / "kw_assets.json").write_text("{}")
    done, log = _run(b, work, "model")
    assert done.returncode == 0 and "weights from" in log and "+ cp -a" in log


def test_build_script_guards(tmp_path):
    env = dict(os.environ, KW_DRYRUN="1")
    xl = tmp_path / "jobs_xl.txt"
    xl.write_text((B200 / "jobs_draft.txt").read_text() + "6 xl_f0 v2 cand_f0,oof_f0 3.8 KW_V2_EXT_SET=xl\n")
    draft = subprocess.run(["bash", "tools/build_b200_bundle.sh", str(tmp_path / "b")], cwd=paths.REPO, capture_output=True,
                           text=True, env=dict(env, KW_JOBS=str(xl)))
    assert draft.returncode == 2 and "KW_V2_XL_DIR" in draft.stdout                  # an XL job needs its folder
    noxl = subprocess.run(["bash", "tools/build_b200_bundle.sh", str(tmp_path / "b")], cwd=paths.REPO, capture_output=True,
                          text=True, env=dict(env, KW_JOBS=str(xl), KW_DROP_XL="1"))
    assert noxl.returncode == 0 and "would build" in noxl.stdout
    rh = subprocess.run(["bash", "tools/build_b200_bundle.sh", str(tmp_path / "b")], cwd=paths.REPO, capture_output=True,
                        text=True, env=dict(env, KW_JOBS="server/b200/jobs_rehearsal.txt"))
    assert rh.returncode == 0 and "would build" in rh.stdout


def test_job_lists_parse():
    for name in ("jobs_draft.txt", "jobs_rehearsal.txt"):
        rows = [l.split() for l in (B200 / name).read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
        assert rows and all(len(r) >= 5 and r[0] in "12345678" and r[2] == "v2" and float(r[4]) > 0 for r in rows)
        assert len({r[1] for r in rows}) == len(rows)                     # tier is a label; the file order is the priority
        assert all(all("=" in e and e.startswith("KW_") for e in r[5:]) for r in rows)


def test_requirements_are_hash_pinned():
    for name in ("requirements_base.txt", "requirements_pinned.txt", "requirements_triton_fallback.txt"):
        lines = [l for l in (B200 / name).read_text().splitlines() if l.strip() and not l.startswith("#")]
        assert lines and all("==" in l and "--hash=sha256:" in l for l in lines), name
    assert (B200 / "requirements_pinned.txt").read_text() == (paths.REPO / "colab" / "q35_requirements.lock").read_text()


def _recipe(tmp_path, plan, files, **env):
    old = {k: os.environ.get(k) for k in list(env) + ["KW_RECIPE"]}
    os.environ.update(env, KW_RECIPE="v2")
    try:
        return _dry(tmp_path, plan, files)
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_recipe_max_steps_oof_and_xl(tmp_path):
    files = {"v2/ext/head_labels.jsonl": "{}\n", "v2_xl/ext/head_labels.jsonl": "{}\n"}
    for d in ("v2/ext", "v2_xl/ext"):
        (tmp_path / "a" / "shm" / d).mkdir(parents=True)
        (tmp_path / "b" / "shm" / d).mkdir(parents=True)
    done, cmds, _ = _recipe(tmp_path / "a", "cand_f1 oof_f1", files, KW_TRAIN_MAX_STEPS="4")
    train = next(x for x in cmds if "kw.train_lora" in x)
    vals = [x for x in cmds if "kw.infer_cls_v2" in x]
    assert done.returncode == 0 and "--max-steps 4" in train and "/v2/ext/head_labels.jsonl" in train
    assert [v.split("--out ")[1].split()[0].split("/")[-1] for v in vals] == ["v2_f1", "v2_f1_e2"]
    assert "/runs/v2_f1/epoch-2" in vals[1] and any("b200_oof_summary.py" in x and "oof_f1.json" in x for x in cmds)
    done, cmds, _ = _recipe(tmp_path / "b", "cand_f0", files, KW_V2_EXT_SET="xl")
    assert "/v2_xl/ext/head_labels.jsonl" in next(x for x in cmds if "kw.train_lora" in x)
    for d in ("v2/ext", "v2_xl/ext"):
        (tmp_path / "c" / "shm" / d).mkdir(parents=True)
    done, cmds, _ = _recipe(tmp_path / "c", "cand_f0", files, KW_V2_SOFT_FILE="v2_c1/soft_f0.jsonl")
    train = next(x for x in cmds if "kw.train_lora" in x)
    assert done.returncode == 0 and "/v2_c1/soft_f0.jsonl --soft-allow-positive" in train


def _log(tmp_path, rows):
    p = tmp_path / "train_v2_f0.log"
    p.write_text("\n".join(["noise"] + [f"train {json.dumps(r)}" for r in rows]) + "\n")
    return p


def _ref_rows(n=4, change=None):
    ref = json.loads(REF.read_text())["steps"][:n]
    return [dict(r, **(change or {}).get(r["step"], {}), seconds=30.0 if r["step"] > 1 else 200.0) for r in ref]


def test_bench_check(tmp_path):
    ok = bc.judge(_log(tmp_path, _ref_rows()), REF, 4)
    assert ok["verdict"] == "pass" and ok["speed_vs_a100"] > 2
    for change in ({3: {"loss": float("nan")}}, {2: {"loss": 1.2}}, {1: {"grad_norm": 3.0}}):
        assert bc.judge(_log(tmp_path, _ref_rows(change=change)), REF, 4)["verdict"] == "fail", change
    short = bc.judge(_log(tmp_path, _ref_rows(3)), REF, 4)
    assert short["verdict"] == "fail" and short["steps"][3]["why"] == "missing"
    assert bc.judge(tmp_path / "absent.log", REF, 4)["verdict"] == "fail"


def test_kernel_check_without_gpu_fails_cleanly(tmp_path):
    out = tmp_path / "k.json"
    done = subprocess.run([sys.executable, str(paths.REPO / "tools" / "b200_kernel_check.py"), "--json", str(out)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 1 and json.loads(out.read_text())["verdict"] == "fail" and "KERNEL fail" in done.stdout


def test_oof_summary(tmp_path):
    truth = [json.loads(l) for l in (paths.VAL_DIR / "all" / "truth.jsonl").read_text().splitlines() if l.strip()][:60]
    from kw.rt.codes import MAJOR_CODES
    (tmp_path / "v2_f1").mkdir()
    rows = [{"image_id": r["image_id"], "header_probs": {c: (0.9 if c in (r.get("hazards") or {}) else 0.1) for c in MAJOR_CODES}}
            for r in truth]
    (tmp_path / "v2_f1" / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    rep = oofs.summarize(tmp_path)
    assert rep["v2_f1"]["photos"] == 60 and rep["v2_f1"]["macro_ap70"] == 70.0


def test_collect_results(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file
    jobs = tmp_path / "jobs"
    o, run = jobs / "v2_f1" / "private" / "out", jobs / "v2_f1" / "private" / "runs" / "v2_f1"
    (o / "val" / "v2_f1").mkdir(parents=True)
    (run / "epoch-3").mkdir(parents=True)
    (o / "DONE").write_text("OK 2026-12-05\n")
    (o / "val" / "v2_f1" / "raw.jsonl").write_text("{}\n")
    (o / "oof_f1.json").write_text("{}\n")
    (o / "train_v2_f1.log").write_text("\n".join(str(i) for i in range(1000)))
    (o / "big.tar").write_bytes(b"x" * 10)
    save_file({"w": torch.ones(2, 2, dtype=torch.float32)}, str(run / "epoch-3" / "adapter_model.safetensors"))
    (run / "epoch-3" / "adapter_config.json").write_text("{}")
    (run / "ckpt").mkdir()
    (run / "ckpt" / "state.pt").write_bytes(b"0" * 100)
    (jobs / "bench_A" / "private" / "out").mkdir(parents=True)
    one = cr.collect(jobs, tmp_path / "one", only="v2_f1")
    assert one["v2_f1"]["val"] == ["v2_f1"] and (tmp_path / "one" / "v2_f1" / "job.json").is_file()
    assert not (tmp_path / "one" / "summary.json").exists() and not (tmp_path / "one" / "bench_A").exists()
    res = tmp_path / "res"
    summary = cr.collect(jobs, res)
    assert summary["v2_f1"]["done"].startswith("OK") and summary["bench_A"]["done"] == "no DONE"
    assert (res / "v2_f1" / "val" / "v2_f1" / "raw.jsonl").is_file() and (res / "v2_f1" / "oof_f1.json").is_file()
    assert len((res / "v2_f1" / "train_v2_f1.log").read_text().splitlines()) == 400
    assert not list(res.rglob("state.pt")) and not (res / "v2_f1" / "big.tar").exists()
    with tarfile.open(res / "v2_f1" / "v2_f1" / "v2_f1_e3_bf16.tar") as t:
        t.extractall(tmp_path / "x", filter="data")
    w = load_file(str(tmp_path / "x" / "epoch-3-bf16" / "adapter_model.safetensors"))["w"]
    assert w.dtype == torch.bfloat16 and (tmp_path / "x" / "epoch-3-bf16" / "adapter_config.json").is_file()
    assert "v2_f1/v2_f1/v2_f1_e3_bf16.tar" in (res / "SHA256SUMS").read_text()


def test_sdp_switch(monkeypatch):
    torch = pytest.importorskip("torch")
    from kw.train_lora import sdp_from_env
    before = torch.backends.cuda.cudnn_sdp_enabled()
    try:
        monkeypatch.delenv("KW_SDP_NO_CUDNN", raising=False)
        torch.backends.cuda.enable_cudnn_sdp(True)
        sdp_from_env()
        assert torch.backends.cuda.cudnn_sdp_enabled()
        monkeypatch.setenv("KW_SDP_NO_CUDNN", "1")
        sdp_from_env()
        assert not torch.backends.cuda.cudnn_sdp_enabled()
    finally:
        torch.backends.cuda.enable_cudnn_sdp(before)


def test_consensus_soft_targets(tmp_path):
    import numpy as np
    from tools import build_consensus_soft as bcs
    emb = np.array([[1, 0], [0.99, 0.1], [0, 1], [0.1, 0.99]], dtype=float)
    y = np.array([[1.0], [1.0], [0.0], [0.0]])
    q = bcs.knn_q(emb, y, k=1, temp=0.05)
    assert q[:, 0].tolist() == [1.0, 1.0, 0.0, 0.0]                     # nearest other photo, never itself
    summary = bcs.build(tmp_path)
    assert set(summary["runs"]) == {"f0", "f1", "f2", "all"} and summary["runs"]["all"]["rows"] == 1044
    first = json.loads((tmp_path / "soft_f1.jsonl").read_text().splitlines()[0])
    assert set(first["targets"]) == set(bcs.CODES) and all(0 <= v <= 1 for v in first["targets"].values())


def test_strip_negation():
    from tools.text_targets_v2 import strip_negation
    assert strip_negation("작업자가 안전모를 썼다. 위험 요소는 없다.") == "작업자가 안전모를 썼다."
    assert strip_negation("위험이 보이지 않는다.") == ""
    assert strip_negation("자재가 정리되어 있다.") == "자재가 정리되어 있다."


def test_recipe_classifier_steps(tmp_path):
    for d in ("v2/ext", "v2_clean/ext"):
        (tmp_path / "shm" / d).mkdir(parents=True)
    done, cmds, _ = _recipe(tmp_path, "clf_siglip2_org_f1 clf_dinov2_e2o_all clf_eva02_org_f0 clf_convnext_e2o_f2",
                            {"v2/ext/head_labels.jsonl": "{}\n", "v2_clean/ext/head_labels.jsonl": "{}\n"})
    clf = [x for x in cmds if "train_img_clf.py" in x]
    assert done.returncode == 0 and len(clf) == 4
    assert "--model eva02 --fold 0 --stage org " in clf[2] and "--model convnext --fold 2 --stage ext_then_org " in clf[3]
    assert "--model siglip2 --fold 1 --stage org " in clf[0] and "/runs/clf_siglip2_org_f1 " in clf[0] and "--ext-heads" not in clf[0]
    assert "--model dinov2 --fold all --stage ext_then_org " in clf[1] and "/v2_clean/ext/head_labels.jsonl" in clf[1]
    assert "--allow-download" in clf[1] and "--max-minutes 60" in clf[1]


def test_collect_results_keeps_classifier_outputs(tmp_path):
    run = tmp_path / "jobs" / "clf_siglip2" / "private" / "runs" / "clf_siglip2_all"
    (run / "model").mkdir(parents=True)
    (tmp_path / "jobs" / "clf_siglip2" / "private" / "out").mkdir(parents=True)
    for name, data in {"summary.json": "{}", "train_log.jsonl": "{}\n", "model/backbone.safetensors": "x" * 100,
                       "model/head.safetensors": "h", "model/config.json": "{}", "model/reference_probs.jsonl": "{}\n"}.items():
        (run / name).write_text(data)
    (run.parent / "clf_siglip2_f0").mkdir()
    (run.parent / "clf_siglip2_f0" / "oof_f0.jsonl").write_text("{}\n")
    (run.parent / "clf_siglip2_f0" / "oof_f0_emb.npy").write_bytes(b"\x93NUMPY" + b"0" * 64)   # OOF embeddings
    (run.parent / "clf_siglip2_f0" / "oof_f0_emb_ids.json").write_text("[]")
    summary = cr.collect(tmp_path / "jobs", tmp_path / "res", only="clf_siglip2")
    got = tmp_path / "res" / "clf_siglip2"
    assert summary["clf_siglip2"]["runs"]["clf_siglip2_all"]["classifier"] is True
    assert (got / "clf_siglip2_all" / "model" / "backbone.safetensors").stat().st_size == 100
    assert (got / "clf_siglip2_all" / "model" / "reference_probs.jsonl").is_file() and (got / "clf_siglip2_f0" / "oof_f0.jsonl").is_file()
    assert (got / "clf_siglip2_f0" / "oof_f0_emb.npy").stat().st_size == 70 and (got / "clf_siglip2_f0" / "oof_f0_emb_ids.json").is_file()


def test_recipe_new_member_switches(tmp_path):
    (tmp_path / "shm" / "v2" / "ext").mkdir(parents=True)
    done, cmds, _ = _recipe(tmp_path, "cand_f1 oof_f1", {"v2/ext/head_labels.jsonl": "{}\n"}, KW_V2_MIX="0.8",
                            KW_V2_MIX_FROM="1", KW_V2_EPOCHS="4", KW_V2_LR="4e-5", KW_V2_LORA_R="32", KW_V2_LORA_DROPOUT="0.1")
    train = next(x for x in cmds if "kw.train_lora" in x)
    assert done.returncode == 0 and "--decision-mix 0.8 --decision-mix-from-epoch 1 --none-decision-weight 2.0" in train
    assert "--epochs 4" in train and "--lr 4e-5" in train and "--lora-r 32" in train and "--lora-dropout 0.1" in train
    vals = [x.split("--out ")[1].split()[0].split("/")[-1] for x in cmds if "kw.infer_cls_v2" in x]
    assert vals == ["v2_f1", "v2_f1_e2", "v2_f1_e4"]


def test_lora_overrides():
    import argparse
    from kw.train_lora import LORA, lora_overrides
    none = argparse.Namespace(lora_r=None, lora_alpha=None, lora_dropout=None)
    assert lora_overrides(LORA, none) == LORA
    o = lora_overrides(LORA, argparse.Namespace(lora_r=32, lora_alpha=None, lora_dropout=0.1))
    assert (o["r"], o["lora_alpha"], o["lora_dropout"]) == (32, 64, 0.1) and o["target_modules"] == LORA["target_modules"]


def test_ext_dedupe_select():
    import numpy as np
    from tools import ext_dedupe as ed
    assert ed.video_key("AH71407_H-220805_A26_N-01_001_0005") == ("AH71407_H-220805_A26_N-01_001", 5)
    v = lambda *x: np.array(x, dtype=float) / np.linalg.norm(x)  # noqa: E731
    ids = ["A_v1_0003", "A_v1_0001", "A_v1_0002", "A_v2_0001", "A_v3_0001"]
    emb = np.stack([v(1, 0.01, 0), v(1, 0, 0), v(0, 1, 0), v(1, 0.02, 0), v(0, 0, 1)])
    org = np.stack([v(0, 0.01, 1)])
    kept, dropped = ed.select(ids, emb, org, 0.93)
    assert dropped == {"A_v1_0003": "consecutive_duplicate", "A_v3_0001": "near_organizer"}
    assert kept == ["A_v1_0001", "A_v1_0002", "A_v2_0001"]          # another video may repeat a scene
    kept, dropped = ed.select(ids, emb, org, 0.93, positive={"A_v1_0003"})
    assert dropped["A_v1_0001"] == "consecutive_duplicate" and "A_v1_0003" in kept   # duplicates disagree: the positive stays


def test_recipe_curriculum_and_vision(tmp_path):
    for d in ("v2/ext", "v2_clean/ext"):
        (tmp_path / "a" / "shm" / d).mkdir(parents=True)
        (tmp_path / "b" / "shm" / d).mkdir(parents=True)
    files = {"v2/ext/head_labels.jsonl": "{}\n", "v2_clean/ext/head_labels.jsonl": "{}\n"}
    done, cmds, _ = _recipe(tmp_path / "a", "cand_f0 oof_f0", files, KW_V2_EPOCHS="4", KW_V2_EXT_ONLY_EPOCHS="2",
                            KW_V2_MIX_FROM="3", KW_V2_LR="4e-5", KW_V2_EXT_SET="clean")
    train = next(x for x in cmds if "kw.train_lora" in x)
    assert done.returncode == 0 and "--ext-only-epochs 2" in train and "--decision-mix-from-epoch 3" in train
    assert "/v2_clean/ext/head_labels.jsonl" in train
    vals = [x.split("--out ")[1].split()[0].split("/")[-1] for x in cmds if "kw.infer_cls_v2" in x]
    assert vals == ["v2_f0", "v2_f0_e4"]                       # e1-e2 are external-only: never scored
    done, cmds, _ = _recipe(tmp_path / "b", "cand_f0", files, KW_V2_LORA_VISION="1")
    assert "--lora-vision" in next(x for x in cmds if "kw.train_lora" in x)


def test_collect_skips_external_only_epochs(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    run = tmp_path / "jobs" / "curr_f0" / "private" / "runs" / "v2_f0"
    (tmp_path / "jobs" / "curr_f0" / "private" / "out").mkdir(parents=True)
    for n, stage in ((2, "external"), (3, "provided"), (4, "provided")):
        (run / f"epoch-{n}").mkdir(parents=True)
        save_file({"w": torch.ones(1)}, str(run / f"epoch-{n}" / "adapter_model.safetensors"))
        (run / f"epoch-{n}" / "kw_train_meta.json").write_text(json.dumps({"stage": stage}))
    rec = cr.collect(tmp_path / "jobs", tmp_path / "res", only="curr_f0")["curr_f0"]["runs"]["v2_f0"]
    assert rec["epochs"] == [3, 4] and rec["external_only_epochs_skipped"] == [2]
    assert not (tmp_path / "res" / "curr_f0" / "v2_f0" / "v2_f0_e2_bf16.tar").exists()


def test_xl_negative_cap():
    from tools import xl_negative_cap as xn
    assert xn.site_of("AH71407_H-220805_A26_N-01_001_0005") == "A26"
    top, cap = xn.negative_cap({"A1": 10, "A2": 10, "A3": 10}, 0.35)
    assert cap is None and abs(top - 1 / 3) < 1e-9                        # balanced: rule does not apply
    top, cap = xn.negative_cap({"A1": 100, "A2": 20, "A3": 20, "A4": 10}, 0.35)
    assert top > 0.35 and cap is not None
    from tools.label71407_style import water_fill
    take = water_fill({"A1": 100, "A2": 20, "A3": 20, "A4": 10}, cap)
    assert max(take.values()) / cap <= 0.35
    take1 = water_fill({"A1": 100, "A2": 20, "A3": 20, "A4": 10}, cap + 1)
    assert max(take1.values()) / (cap + 1) > 0.35                          # the largest such cap


def test_failed_probe_drops_only_that_recipe(tmp_path):
    b, work = _bundle(tmp_path)
    (work / "b200_logs").mkdir()
    (work / "b200_logs" / "probe_failed.txt").write_text("clsvis\nclf_dinov2_e2o\n")
    (work / "b200_logs" / "probe_env.txt").write_text("clf_siglip2_org KW_CLF_BATCH=8\n")
    done, log = _run(b, work, "jobs")
    starts = [l.split(": start ")[1].split()[0] for l in log.splitlines() if ": start " in l]
    assert done.returncode == 0 and len(starts) == 45 - 5
    assert not any(s.startswith("clsvis") or s == "clf_dinov2_e2o" for s in starts) and "cls_f0" in starts
    assert "KW_CLF_BATCH=8" in next(l for l in log.splitlines() if "/jobs/clf_siglip2_org/private" in l and "vast_cls_v2.sh" in l)


def test_probe_isolates_a_failing_classifier(tmp_path):
    """A classifier whose import fails writes no OOF/summary: its probe says fail and only its group is dropped."""
    script = f'''
set -u
export KW_B200_WORK="{tmp_path}/w" KW_SOURCE_ONLY=1 KW_PYTHON="{sys.executable}"
source "{B200}/run_all.sh"
LOG="{tmp_path}/w/b200_logs"; JOBS_DIR="{tmp_path}/w/jobs"; RES="{tmp_path}/w/res"; mkdir -p "$LOG" "$JOBS_DIR"
run_job() {{   # stub: clf_eva02_* "fails at import" (writes nothing); others write what a good run writes
  local name="$2" step="$4" d="$JOBS_DIR/$2/private"; mkdir -p "$d/runs/$step" "$d/out"; echo started > "$JOBS_DIR/$2/run.log"
  [[ "$name" == probe_clf_eva02_* ]] && {{ echo "train_img_clf: timm missing" >> "$JOBS_DIR/$2/run.log"; return 2; }}
  echo '{{"x":1}}' > "$d/runs/$step/oof_f0.jsonl"; echo '{{}}' > "$d/runs/$step/summary.json"
}}
probe_gpu 0 "clf_eva02_org|1 clf_eva02_org v2 clf_eva02_org_all,clf_eva02_org_f0 3.0" \\
            "clf_convnext_org|1 clf_convnext_org v2 clf_convnext_org_all,clf_convnext_org_f0 3.0"
cat "$LOG/probe.txt"; echo ---; cat "$LOG/probe_failed.txt"
'''
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=120)
    out = done.stdout
    assert "clf_eva02_org fail:no OOF or summary" in out and "clf_convnext_org ok" in out, out + done.stderr
    assert out.split("---")[1].split() == ["clf_eva02_org"]


def test_recipe_gen_step(tmp_path):
    done, cmds, shm = _recipe(tmp_path, "gen_f2", {}, KW_GEN_FROM="noext_f2")
    gen = [x for x in cmds if "kw.infer_val" in x]
    assert done.returncode == 0 and len(gen) == 1
    assert "--fold 2 " in gen[0] and "/noext_f2/private/runs/v2_f2/epoch-3 " in gen[0] and "/out/gen/v2_f2_e3" in gen[0]
    src = tmp_path.parent / "noext_f2" / "private"                      # the other-job path: the 12/02 command, unchanged
    assert cmds == [f"+ {sys.executable} -m kw.infer_val --folds-file splits/folds_v1_k3_seed42.json --fold 2 --model "
                    f"{tmp_path / 'work'}/models/Qwen3.8-27B --adapter {src}/runs/v2_f2/epoch-3 --out {shm}/out/gen/v2_f2_e3"]


def test_recipe_gen_self(tmp_path):
    """planning 12/03 (C4): KW_GEN_FROM=self generates from this job's own fold adapter, under a time cap, no wait."""
    done, cmds, shm = _recipe(tmp_path, "gen_f0", {}, KW_GEN_FROM="self")
    gen = [x for x in cmds if "kw.infer_val" in x]
    assert done.returncode == 0 and len(cmds) == 1 and len(gen) == 1, done.stdout + done.stderr
    assert gen[0].startswith("+ timeout --kill-after=60 3600 ") and "--fold 0 " in gen[0] and "sleep" not in gen[0]
    assert f"--adapter {shm}/runs/v2_f0/epoch-3 " in gen[0] and gen[0].endswith(f"--out {shm}/out/gen/v2_f0_e3")


def _gen_self(tmp_path, budget, make_adapter, py=sys.executable, **extra):
    """vast_cls_v2.sh gen_f0 with KW_GEN_FROM=self, not DRY; py stands in for the generator."""
    shm = tmp_path / "jobs" / "j_f0" / "private"
    (shm / "out").mkdir(parents=True)
    (shm / "out" / "recipe").write_text("v2\n")
    if make_adapter:
        (shm / "runs" / "v2_f0" / "epoch-3").mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    (work / "kw").symlink_to(paths.REPO)
    env = {k: v for k, v in os.environ.items() if k not in ("KW_DRYRUN", "KW_KILL_AT")}
    env.update(KW_SHM=str(shm), KW_WORK=str(work), KW_PLAN="gen_f0", KW_BUDGET_HOURS=str(budget), KW_GEN_FROM="self",
               KW_PYTHON=str(py), **extra)
    done = subprocess.run(["bash", str(paths.REPO / "server" / "vast_cls_v2.sh")], env=env, capture_output=True,
                          text=True, timeout=120)
    return done, shm


@pytest.mark.skipif(not shutil.which("timeout"), reason="no timeout command on this machine")
def test_gen_self_never_fails_the_job(tmp_path):
    done, shm = _gen_self(tmp_path / "a", 5, False)                          # (a) no adapter: skipped, job OK
    assert done.returncode == 0 and "gen_f0 (self): no adapter" in done.stdout, done.stdout + done.stderr
    assert (shm / "out" / "DONE").read_text().startswith("OK") and not (shm / "out" / "commands.log").exists()
    done, shm = _gen_self(tmp_path / "b", 0.3, True)                          # (b) 0.3 h budget: 480 s < 20 min
    assert done.returncode == 0 and "skipped (budget)" in done.stdout and (shm / "out" / "DONE").read_text().startswith("OK")
    import time
    done, shm = _gen_self(tmp_path / "c", 5, True, KW_KILL_AT=str(int(time.time()) + 900))   # (c) the outer timeout is near
    assert done.returncode == 0 and "skipped (budget)" in done.stdout and (shm / "out" / "DONE").read_text().startswith("OK")
    stub = tmp_path / "py"                                                    # (d) the generator fails: logged, job OK
    stub.write_text("#!/bin/sh\necho \"$@\" > \"$(dirname \"$0\")/args.txt\"\nexit 3\n")
    stub.chmod(0o755)
    done, shm = _gen_self(tmp_path / "d", 5, True, py=stub)
    assert done.returncode == 0 and "gen_f0 (self) stopped (rc 3" in done.stdout, done.stdout + done.stderr
    assert (shm / "out" / "DONE").read_text().startswith("OK")
    assert '"step": "gen_f0", "rc": 3' in (shm / "out" / "steps.jsonl").read_text()
    args = (tmp_path / "args.txt").read_text()
    assert "-m kw.infer_val --folds-file splits/folds_v1_k3_seed42.json --fold 0 " in args and "/out/gen/v2_f0_e3" in args
    cmd = (shm / "out" / "commands.log").read_text()
    assert re.search(r"\+ timeout --kill-after=60 3600 ", cmd)                # min(60 min, 5 h - 10 min)


# ---- review 096ab49 fixes (disk, timeouts, v2 fold-0 scoring, README options, restart) ----

def _src(tmp_path, body, jobs=None):
    """Source run_all.sh (KW_SOURCE_ONLY=1, not DRY) with $W under tmp_path and $B/jobs.txt = `jobs`, then run `body`
    (bash; stubs replace the GPU parts). Returns the CompletedProcess."""
    b = tmp_path / "b"
    b.mkdir(exist_ok=True)
    if jobs is not None:
        (b / "jobs.txt").write_text(jobs)
    script = f'''
set -u
source "{B200}/run_all.sh"
B="{b}"
{body}
'''
    env = {k: v for k, v in os.environ.items() if k not in ("KW_DRYRUN", "KW_HOURS", "KW_MIN_FREE_GIB")}
    env.update(KW_B200_WORK=str(tmp_path / "w"), KW_SOURCE_ONLY="1", KW_PYTHON=sys.executable)
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=120, env=env)


TWO_JOBS = "1 ok_f0  v2 cand_f0,oof_f0 0.1\n1 bad_f0 v2 cand_f0,oof_f0 0.1\n"
STUB_JOB = '''
mkdir -p "$CLAIMS"
run_job() {   # stub: ok_* ends OK, others FAILED; both leave a resume checkpoint and an epoch adapter
  local d="$JOBS_DIR/$2/private"; mkdir -p "$d/out" "$d/runs/v2_f0/ckpt/step-000020" "$d/runs/v2_f0/epoch-3"
  echo "$2" >> "$LOG/ran.txt"
  case "$2" in ok_*) echo "OK now" > "$d/out/DONE" ;; *) echo "FAILED train_v2_f0" > "$d/out/DONE" ;; esac
}
collect_one() { echo "$1" >> "$LOG/collected.txt"; }
'''


def test_worker_drops_checkpoints_of_finished_jobs_only(tmp_path):
    done = _src(tmp_path, STUB_JOB + 'free_gib() { echo 500; }\nworker 0\ncd "$JOBS_DIR" && find . -path "*/runs/*" -maxdepth 5 | sort',
                TWO_JOBS)
    left = done.stdout.split()
    assert done.returncode == 0, done.stderr
    assert "./ok_f0/private/runs/v2_f0/epoch-3" in left and "./ok_f0/private/runs/v2_f0/ckpt" not in left    # OK: ckpt gone
    assert "./bad_f0/private/runs/v2_f0/ckpt" in left and "./bad_f0/private/runs/v2_f0/epoch-3" in left     # resumable
    assert (tmp_path / "w" / "b200_logs" / "collected.txt").read_text().split() == ["ok_f0", "bad_f0"]


def test_worker_starts_nothing_on_a_nearly_full_disk(tmp_path):
    done = _src(tmp_path, STUB_JOB + 'free_gib() { echo 12; }\nworker 0\nworker 1', TWO_JOBS)
    log = (tmp_path / "w" / "b200_logs" / "run_all.log").read_text()
    progress = (tmp_path / "w" / "b200_results" / "PROGRESS.txt").read_text().splitlines()
    assert done.returncode == 0 and not (tmp_path / "w" / "b200_logs" / "ran.txt").exists()
    assert "GPU 0: skip ok_f0 (tier 1, 12 GiB free" in log and "under 30 GiB" in log
    assert len(progress) == 2 and all("not started (disk: under 30 GiB free)" in l for l in progress)   # once per job
    assert not (tmp_path / "w" / ".claims" / "ok_f0").exists()                    # unclaimed: may start once space is back


def test_probe_phase_drops_the_setup_checkpoints(tmp_path):
    body = '''
nvidia-smi() { echo "GPU 0: B200"; }
probe_gpu() { :; }
for j in probe_cls bench_A bench_B v2_f1; do
  mkdir -p "$JOBS_DIR/$j/private/runs/v2_f0/ckpt/step-000004" "$JOBS_DIR/$j/private/runs/v2_f0/epoch-1"; done
probe
cd "$JOBS_DIR" && find . -path "*/runs/v2_f0/*" -maxdepth 5 | sort
'''
    done = _src(tmp_path, body, "3 cls_f0 v2 cand_f0,oof_f0 4.7 KW_V2_MIX=0.8\n")
    left = done.stdout.split()
    assert done.returncode == 0, done.stderr
    assert not any(x.endswith("/ckpt") for x in left if x.startswith(("./probe_", "./bench_")))
    assert "./bench_A/private/runs/v2_f0/epoch-1" in left and "./v2_f1/private/runs/v2_f0/ckpt" in left   # real jobs keep theirs
    assert (tmp_path / "w" / "b200_logs" / "probe_done").is_file()


def test_gpu_checks_and_download_have_time_limits():
    text = (B200 / "run_all.sh").read_text()
    assert "timeout --kill-after=60 600 \"$PY\" -c 'import torch, sys; torch.zeros(1, device=\"cuda\")" in text   # CUDA init
    assert "x timeout --kill-after=60 600 \"$PY\" - > \"$LOG/versions.txt\"" in text
    assert "x timeout --kill-after=60 1800 \"$PY\" \"$WORK/kw/tools/b200_kernel_check.py\"" in text
    assert "for a in 1 2 3; do" in text and "x timeout --kill-after=60 10800 \"$PY\" -m kw.qwen35 download" in text


def test_v2_fold0_scoring_job_comes_first():
    rows = [l.split() for l in (B200 / "jobs_draft.txt").read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    assert rows[0] == ["1", "v2_f0", "v2", "oof_f0", "0.8", "KW_PRE_RUN=v2_f0"]


def test_group_of_keeps_v2_f0_in_the_v2_group(tmp_path):
    done = _src(tmp_path, "group_of v2_f0; group_of clf_siglip2_org; group_of noext_all")
    assert done.stdout.split() == ["v2", "clf_siglip2_org", "noext"]          # v2 is never probed


def test_prepare_unpacks_every_pre_adapter(tmp_path):
    up = tmp_path / "w" / "upload"
    (up / "pre").mkdir(parents=True)
    (up / "kw_data").mkdir()
    (up / "kw_data" / "a.txt").write_text("x")
    for n in (2, 3):
        src = tmp_path / "src" / f"epoch-{n}"
        src.mkdir(parents=True)
        (src / "adapter_config.json").write_text(json.dumps({"epoch": n}))
        with tarfile.open(up / "pre" / f"v2_f0_e{n}.tar", "w") as t:
            t.add(src, arcname=f"epoch-{n}")
    done = _src(tmp_path, 'prepare v2_f0 v2_f0\ncat "$JOBS_DIR/v2_f0/private/inputs.sha256"')
    runs = tmp_path / "w" / "jobs" / "v2_f0" / "private" / "runs" / "v2_f0"
    assert done.returncode == 0, done.stderr
    assert json.loads((runs / "epoch-2" / "adapter_config.json").read_text()) == {"epoch": 2}
    assert json.loads((runs / "epoch-3" / "adapter_config.json").read_text()) == {"epoch": 3}
    assert "runs/v2_f0/epoch-2/adapter_config.json" in done.stdout and "runs/v2_f0/epoch-3/adapter_config.json" in done.stdout
    assert "pre-run v2_f0: 2 adapters unpacked" in (tmp_path / "w" / "b200_logs" / "run_all.log").read_text()


def test_recipe_oof_f0_scores_the_shipped_epochs(tmp_path):
    done, cmds, _ = _recipe(tmp_path, "oof_f0", {})
    vals = [x for x in cmds if "kw.infer_cls_v2" in x]
    assert done.returncode == 0 and not any("kw.train_lora" in x for x in cmds)
    assert [v.split("--out ")[1].split()[0].split("/")[-1] for v in vals] == ["v2_f0", "v2_f0_e2"]
    assert "/runs/v2_f0/epoch-3 " in vals[0] and "/runs/v2_f0/epoch-2 " in vals[1]
    assert all("--fold 0 " in v and "--no-prefix" in v for v in vals)


def test_build_ships_both_fold0_adapters(tmp_path):
    env = dict(os.environ, KW_DRYRUN="1", KW_DROP_XL="1", KW_JOBS=str(B200 / "jobs_draft.txt"))
    ok = subprocess.run(["bash", "tools/build_b200_bundle.sh", str(tmp_path / "b")], cwd=paths.REPO, capture_output=True,
                        text=True, env=env)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "pre/v2_f0_e3.tar <- " in ok.stdout and "pre/v2_f0_e2.tar <- " in ok.stdout
    bad = tmp_path / "bad.tar"
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "adapter_config.json").write_text("{}")
    with tarfile.open(bad, "w") as t:
        t.add(tmp_path / "x" / "adapter_config.json", arcname="v2_f0/epoch-2/adapter_config.json")
    refused = subprocess.run(["bash", "tools/build_b200_bundle.sh", str(tmp_path / "b")], cwd=paths.REPO,
                             capture_output=True, text=True, env=dict(env, KW_V2F0_E2_TAR=str(bad)))
    assert refused.returncode == 2 and "members outside epoch-2/" in refused.stdout
    script = (paths.REPO / "tools" / "build_b200_bundle.sh").read_text()
    assert 'tar --uid 0 --gid 0 --numeric-owner -C "$STAGE/p" -chf' in script                # no owner names in data.tar


def test_options_after_the_image_and_bad_hours_stop_with_a_status(tmp_path):
    b, work = _bundle(tmp_path)
    done, log = _run(b, work, "-e", "KW_HOURS=8")              # README: options typed after the image name
    status = (work / "b200_logs" / "STATUS").read_text()
    assert done.returncode == 2 and status.startswith("STOPPED unknown phase '-e'") and "before the image name" in status
    assert "] preflight" not in log
    done, log = _run(b, work, KW_HOURS="8.5")
    assert done.returncode == 2 and (work / "b200_logs" / "STATUS").read_text().startswith("STOPPED KW_HOURS must be a whole number")
    done, log = _run(b, work, "env", "package", KW_HOURS="08")   # several words are phases; 08 is eight hours
    assert done.returncode == 0 and "] env" in log and "] package" in log and "KW_HOURS=8" in log


def test_a_new_run_clears_the_old_status(tmp_path):
    b, work = _bundle(tmp_path)
    (work / "b200_logs").mkdir()
    (work / "b200_logs" / "STATUS").write_text("STOPPED old reason\n")
    done, _ = _run(b, work, "status")
    assert done.returncode == 0 and "STOPPED old reason" in done.stdout                    # status only reads
    done, _ = _run(b, work, "preflight")
    assert done.returncode == 0 and not (work / "b200_logs" / "STATUS").exists()


def test_readme_puts_docker_options_before_the_image():
    text = (B200 / "README_교수님.md").read_text()
    runs = [blk for blk in re.findall(r"```bash\n(.*?)```", text, re.S) if "docker run" in blk and "run_all.sh" in blk]
    full = [blk for blk in runs if "-e KW_HOURS=" in blk]
    assert len(full) == 1
    image = full[0].index("pytorch/pytorch:")
    assert full[0].index("-e KW_HOURS=8") < image and full[0].index("-e KW_WEIGHTS_DIR=") < image
    for blk in runs:                                   # after the script only a quoted phase list, never an option
        assert blk.split("run_all.sh", 1)[1].strip() in ("", '"env package"'), blk
    assert "덧붙" not in text and "300 GB" in text and "sha256sum -c kw_b200_bundle_{BUNDLE_COMMIT7}.tar.sha256" in text
    stopped = next(l for l in text.splitlines() if l.startswith("`STATUS`가 STOPPED이면"))
    assert "b200_results" in stopped
    # review c643f83: the models tar of a full queue, the three files one by one, KW_HOURS after a restart
    assert "15~17" not in text and text.count("약 25 GB(작업이 다 끝난 경우; 건너뛴 작업이 있으면 더 작음)") == 2
    assert "폴더째 말고 파일 세 개" in text and ".sha256 파일 속 숫자와 직접 비교해 주세요" in text and "<커밋>" not in text
    restart = next(l for l in text.splitlines() if l.startswith("서버 재부팅 등으로"))
    assert "이미지 이름 앞에 `-e KW_HOURS=<남은 시간에서 1을 뺀 정수>`를 넣어 주세요" in restart


@pytest.mark.skipif(sys.platform != "darwin", reason="tools/build_b200_bundle.sh runs on the Mac (BSD stat)")
def test_build_puts_the_commit_in_the_readme_copy_before_the_manifest(tmp_path):
    """finish_bundle (sourced, tiny scratch bundle): the README copy names kw_b200_bundle_<first 7 of the code commit>,
    no token is left, and BUNDLE_MANIFEST.sha256 hashes the substituted copy (the server's sha256sum -c passes)."""
    import hashlib
    out = tmp_path / "bundle"
    out.mkdir()
    shutil.copy(B200 / "README_교수님.md", out / "README_교수님.md")
    (out / "run_all.sh").write_text("echo hi\n")
    (out / "DATA_FILES.sha256").write_text("00  kw_data/a.txt\n")
    code = "0123abcd4567"
    sh = f'set -euo pipefail; KW_SOURCE_ONLY=1 source tools/build_b200_bundle.sh; finish_bundle "{out}" "$1"'
    done = subprocess.run(["bash", "-c", sh, "x", code], cwd=paths.REPO, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    readme = (out / "README_교수님.md").read_text()
    first = (out / "FILES.txt").read_text().splitlines()[0]
    c = re.search(r" code ([0-9a-f]+),", first).group(1)
    assert c == code and "{BUNDLE_COMMIT7}" not in readme
    names = re.findall(r"kw_b200_bundle_([^.\s`]+)\.tar", readme)
    assert len(names) >= 3 and set(names) == {c[:7]}
    assert "{BUNDLE_COMMIT7}" in (B200 / "README_교수님.md").read_text()          # the source keeps the token
    manifest = dict(reversed(l.split("  ", 1)) for l in (out / "BUNDLE_MANIFEST.sha256").read_text().splitlines())
    assert set(manifest) == {"DATA_FILES.sha256", "FILES.txt", "README_교수님.md", "run_all.sh"}
    for name, digest in manifest.items():                                         # what sha256sum -c checks
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest, name
    check = subprocess.run(["shasum", "-a", "256", "-c", "BUNDLE_MANIFEST.sha256"], cwd=out, capture_output=True, text=True)
    assert check.returncode == 0, check.stdout + check.stderr
    bad = subprocess.run(["bash", "-c", sh, "x", "HEAD"], cwd=paths.REPO, capture_output=True, text=True, timeout=60)
    assert bad.returncode == 2 and "bad commit" in bad.stdout


def test_restart_resets_the_job_budget_clock(tmp_path):
    if not shutil.which("timeout"):
        pytest.skip("no timeout command on this machine")
    body = '''
WORK="$W/fakework"; mkdir -p "$WORK/kw/server"
echo '[ -f "$KW_SHM/out/started_epoch" ] && echo "started_epoch kept" || echo "started_epoch removed"' > "$WORK/kw/server/vast_cls_v2.sh"
mkdir -p "$JOBS_DIR/r_f1/private/out"; : > "$JOBS_DIR/r_f1/private/inputs.sha256"
echo 1 > "$JOBS_DIR/r_f1/private/out/started_epoch"
run_job 0 r_f1 v2 cand_f1 1 60
cat "$JOBS_DIR/r_f1/run.log"
'''
    done = _src(tmp_path, body)
    assert done.returncode == 0 and "started_epoch removed" in done.stdout, done.stdout + done.stderr


def test_classifier_cap_never_below_the_a100_figure(tmp_path):
    b, work = _bundle(tmp_path)
    (work / "b200_logs").mkdir()
    (work / "b200_logs" / "speeds.txt").write_text("a 3.0\n")             # fast VLM bench: 2 x 3.0 / 3 = 2.0 h < 3.0
    done, log = _run(b, work, "jobs")
    runs = _jobs(log)
    assert done.returncode == 0 and "KW_BUDGET_HOURS=3.0 " in runs["clf_siglip2_org"] and " 10800 env " in runs["clf_siglip2_org"]
    assert "KW_BUDGET_HOURS=3.5 " in runs["clf_dinov2_e2o"] and "KW_BUDGET_HOURS=2.3 " in runs["v2_f1"]   # VLM jobs: 2 x est


def test_gen_step_waits_at_most_the_cap(tmp_path):
    jobs = tmp_path / "jobs"
    shm = jobs / "gen_j_f1" / "private"
    (jobs / "j_f1" / "private" / "out").mkdir(parents=True)                # the fold job: started, no DONE
    work = tmp_path / "work"
    work.mkdir()
    (work / "kw").symlink_to(paths.REPO)
    env = {k: v for k, v in os.environ.items() if k != "KW_DRYRUN"}
    env.update(KW_SHM=str(shm), KW_WORK=str(work), KW_PLAN="gen_f1", KW_BUDGET_HOURS="1", KW_GEN_FROM="j_f1",
               KW_GEN_WAIT_MIN="0", KW_RECIPE="v2", KW_PYTHON=sys.executable)
    done = subprocess.run(["bash", str(paths.REPO / "server" / "vast_cls_v2.sh")], env=env, capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 0 and "gen_f1: j_f1 not finished after 0 min; skipped" in done.stdout, done.stdout + done.stderr
    assert (shm / "out" / "DONE").read_text().startswith("OK") and not (shm / "out" / "commands.log").exists()


def test_jobs_phase_stops_waiting_after_the_deadline(tmp_path):
    body = '''
nvidia-smi() { echo "GPU 0: B200"; }
worker() { sleep 60; }
END=$(( $(date +%s) - 1000 ))      # the job limit (END - RESERVE) is long past
t0=$(date +%s); jobs; echo "waited $(( $(date +%s) - t0 ))"
'''
    done = _src(tmp_path, body, "")
    log = (tmp_path / "w" / "b200_logs" / "run_all.log").read_text()
    assert done.returncode == 0 and "workers still running 10 min past the job limit" in log
    assert int(done.stdout.split("waited ")[1].split()[0]) < 10


DECODE_STUB = '''
mkdir -p "$WORK/kw" "$UP/pre" "$W/x/epoch-3" && echo '{}' > "$W/x/epoch-3/adapter_config.json" && tar -cf "$UP/pre/v2_f0_e3.tar" -C "$W/x" epoch-3
timeout() {   # stub for the 27B generation: writes what kw.infer_cls_v2 writes, or fails like MODE says
  local o="${@: -1}"; mkdir -p "$o"
  case "$MODE" in
    hang) return 124 ;;
    setup) echo "FileNotFoundError: [Errno 2] No such file: splits/x.json"; return 1 ;;
    kernel) echo "RuntimeError: CUDA error: misaligned address"; return 1 ;;
  esac
  "$PY" - "$o" "$MODE" <<'PY'
import json, sys
o, mode = sys.argv[1], sys.argv[2]
v = float("nan") if mode == "nan" else 0.25
rows = [{"header_probs": {"a": v}, "header_logits": {"a": -1.1}} for _ in range(8)]
open(f"{o}/raw.jsonl", "w").write("".join(json.dumps(r) + "\\n" for r in rows))
open(f"{o}/summary.json", "w").write(json.dumps({"n": 8}))
PY
}
for MODE in ok nan hang setup kernel; do decode_check bench_A; echo "$MODE $?"; done
'''


def test_decode_check_verdicts(tmp_path):
    done = _src(tmp_path, DECODE_STUB)
    got = dict(l.split() for l in done.stdout.splitlines() if l.split()[0] in ("ok", "nan", "hang", "setup", "kernel"))
    assert got == {"ok": "0", "nan": "1", "hang": "1", "setup": "2", "kernel": "1"}, done.stdout + done.stderr
    assert not (tmp_path / "w" / "jobs" / "bench_A" / "private" / "decode").exists()     # the adapter copy is removed
    log = (tmp_path / "w" / "b200_logs" / "run_all.log").read_text()                # review c643f83: the failing lines
    assert "decode check rc 1, last lines of " in log and "  | RuntimeError: CUDA error: misaligned address" in log
    assert "  | FileNotFoundError: [Errno 2] No such file: splits/x.json" in log and "decode check rc 124" in log


@pytest.mark.parametrize("verdict,rung", [(1, "B"), (2, "A")])
def test_bench_moves_a_rung_only_on_a_kernel_like_decode_failure(tmp_path, verdict, rung):
    body = f'''
apply_rung() {{ :; }}; smoke() {{ :; }}
run_job() {{ mkdir -p "$JOBS_DIR/$2/private/out"; echo OK > "$JOBS_DIR/$2/private/out/DONE"; }}
mkdir -p "$W/work/kw/tools"
printf 'import json, sys\\njson.dump({{"speed_vs_a100": 2.0}}, open(sys.argv[sys.argv.index("--json") + 1], "w"))\\n' \\
  > "$W/work/kw/tools/b200_bench_check.py"
decode_check() {{ [ "$(rung)" = A ] && return {verdict}; return 0; }}
bench; echo "rung $(rung) ok $(cat "$LOG/bench_ok")"
'''
    done = _src(tmp_path, body)
    assert done.returncode == 0 and f"rung {rung} ok {rung}" in done.stdout, done.stdout + done.stderr


# ---- review c643f83 options (fast-failure guard, group time decisions, VLM off after the bench, decode log lines) ----

FAST_JOBS = ("1 clf_x v2 clf_x_all,clf_x_f0 3.0 KW_CLF_MAX_MIN=30\n2 a_f0 v2 cand_f0,oof_f0 0.5\n2 b_f0 v2 cand_f0,oof_f0 0.5\n"
             "2 c_f0 v2 cand_f0,oof_f0 0.5\n")
FAST_STUB = '''
mkdir -p "$CLAIMS"; free_gib() { echo 500; }; collect_one() { :; }
gpu_healthy() { [ -z "${SICK:-}" ] || ! [[ " $SICK " == *" $1 "* ]]; }   # GPUs listed in SICK fail the GPU check
run_job() {   # stub, at once: GPU 0 fails every job (its classifier "OK" has no all-data model); other GPUs succeed
  local d="$JOBS_DIR/$2/private"; mkdir -p "$d/out" "$d/runs/${2}_f0"; echo "$1 $2" >> "$LOG/ran.txt"
  if [ "$1" = 0 ]; then case "$2" in clf_*) echo "OK now" ;; *) echo "FAILED train_v2_f0" ;; esac > "$d/out/DONE"
  else mkdir -p "$d/runs/${2}_all"; echo '{}' > "$d/runs/${2}_all/summary.json"; echo "OK now" > "$d/out/DONE"; fi
  [ "$2" = a_f0 ] && [ -n "${RELEASE:-}" ] && mkdir "$CLAIMS/clf_x.retry" && rmdir "$CLAIMS/clf_x"   # (another GPU, meanwhile)
  return 0
}
'''


def test_worker_stops_after_two_fast_failures_and_another_gpu_takes_the_jobs(tmp_path):
    """GPU 0 fails every job and fails the GPU check: it stops after two VLM failures (its classifier one never counts)."""
    body = FAST_STUB + '''
SICK=0 worker 0; echo "gpu0 rc $?"; echo "claims: $(ls "$CLAIMS" | tr '\\n' ' ')"
worker 1; echo "gpu1 rc $?"
'''
    done = _src(tmp_path, body, FAST_JOBS)
    logs = tmp_path / "w" / "b200_logs"
    log = (logs / "run_all.log").read_text()
    progress = (tmp_path / "w" / "b200_results" / "PROGRESS.txt").read_text()
    assert done.returncode == 0 and "gpu0 rc 0" in done.stdout, done.stdout + done.stderr
    ran = (logs / "ran.txt").read_text().split("\n")[:-1]
    assert ran[:3] == ["0 clf_x", "0 a_f0", "0 b_f0"] and "0 c_f0" not in ran          # clf_x did not count
    assert {"1 clf_x", "1 a_f0", "1 b_f0", "1 c_f0"} <= set(ran)
    assert set(done.stdout.split("claims:")[1].splitlines()[0].split()) == {"a_f0.retry", "b_f0.retry", "breaker.1", "clf_x.retry"}
    assert "GPU 0: clf_x failed within 15 min: released once for another GPU" in log      # "OK" without the all-data model
    assert "GPU 0: two jobs in a row failed within 15 min and the GPU check failed" in log and "GPU 0 takes no more jobs" in log
    assert "GPU 0 takes no more jobs: two fast failures and a failed GPU check" in progress


def test_fast_failures_on_a_healthy_gpu_keep_it_working(tmp_path):
    """Job-side failures (the GPU check passes): no GPU stops (review dce7037, sim.sh vlmfail)."""
    done = _src(tmp_path, FAST_STUB + 'worker 0; echo "gpu0 rc $?"', FAST_JOBS)
    log = (tmp_path / "w" / "b200_logs" / "run_all.log").read_text()
    ran = (tmp_path / "w" / "b200_logs" / "ran.txt").read_text().split("\n")[:-1]
    assert done.returncode == 0 and "0 c_f0" in ran, done.stdout + done.stderr               # kept taking jobs
    assert "GPU 0: two fast failures, GPU healthy: keeps taking jobs" in log and "takes no more jobs" not in log


def test_at_most_two_gpus_stop(tmp_path):
    """Three GPUs fail fast and fail the GPU check: two stop, the third keeps taking jobs."""
    body = FAST_STUB.replace('if [ "$1" = 0 ]', 'if [ "$1" -le 2 ]') + '''
for g in 0 1 2; do rm -rf "$CLAIMS"/*_f0* "$CLAIMS"/clf_x*; SICK="0 1 2" worker $g; done
'''
    done = _src(tmp_path, body, FAST_JOBS)
    log = (tmp_path / "w" / "b200_logs" / "run_all.log").read_text()
    assert done.returncode == 0, done.stdout + done.stderr
    assert log.count("takes no more jobs") == 2 and "but two GPUs already stopped: keeps taking jobs" in log


def test_a_released_job_is_taken_in_the_second_pass(tmp_path):
    """GPU 1 passes clf_x while GPU 0 holds it; GPU 0 releases it meanwhile: GPU 1 takes it after the end of the list."""
    body = FAST_STUB + 'mkdir "$CLAIMS/clf_x"; RELEASE=1 worker 1; echo "gpu1 rc $?"'
    done = _src(tmp_path, body, FAST_JOBS)
    ran = (tmp_path / "w" / "b200_logs" / "ran.txt").read_text().split("\n")[:-1]
    assert done.returncode == 0 and ran == ["1 a_f0", "1 b_f0", "1 c_f0", "1 clf_x"], done.stdout + done.stderr


def test_dry_run_closes_a_vlm_group_as_a_whole(tmp_path):
    b, work = _bundle(tmp_path)
    done, log = _run(b, work, "jobs", KW_HOURS="6", KW_MARGIN_HOURS="1.05")    # starts must end within 4.95 h
    assert done.returncode == 0, done.stderr[-2000:]
    starts = {l.split(": start ")[1].split()[0] for l in log.splitlines() if ": start " in l}
    for g in ("cls", "lowlr", "clsvis"):          # per line, cls_f0-f2 (4.7 h) would start and cls_all (5.2 h) not
        assert not any(s.startswith(g + "_") for s in starts), g
        assert f"group {g} closed for time: its remaining lines are skipped" in log
    assert "skip cls_f0 (tier 3, estimate 4.70 h, group cls 5.70 h would end later than 1.05 h before the limit)" in log
    assert all(f"skip cls_{k} (tier 3, group cls closed for time)" in log for k in ("f1", "f2", "all"))
    assert {"j_f0", "j_f1", "j_f2", "j_all", "curr_all", "currxl_f2", "noext_all", "v2_all", "clf_eva02_e2o"} <= starts
    assert len(starts) == 45 - 12                 # j (f lines 4.1 + 0.5 = 4.6 h) runs whole; v2, clf_* and gen_* per line


def test_a_closed_group_writes_progress_and_spares_other_groups(tmp_path):
    jobs = "1 v2_f1 v2 cand_f1,oof_f1 1.0\n3 g_f0 v2 cand_f0,oof_f0 2.0\n3 g_f1 v2 cand_f1,oof_f1 2.0\n3 g_all v2 full 2.4\n"
    body = '''
mkdir -p "$CLAIMS"; free_gib() { echo 500; }; collect_one() { :; }
run_job() { mkdir -p "$JOBS_DIR/$2/private/out"; echo OK > "$JOBS_DIR/$2/private/out/DONE"; echo "$2" >> "$LOG/ran.txt"; }
END=$(( $(date +%s) + 3 * 3600 )); MARGIN_H=0.5      # 2.5 h: g_f0 needs 2.4 + 0.5
worker 0
'''
    done = _src(tmp_path, body, jobs)
    progress = (tmp_path / "w" / "b200_results" / "PROGRESS.txt").read_text()
    assert done.returncode == 0 and (tmp_path / "w" / "b200_logs" / "ran.txt").read_text().split() == ["v2_f1"]
    assert "g_f0 skipped (no time)" in progress and "group g closed for time (g_f0 skipped): its remaining lines are skipped" in progress
    assert "g_f1 skipped (group g closed for time)" in progress and "g_all skipped (group g closed for time)" in progress


def test_bench_failing_on_every_rung_keeps_the_classifiers(tmp_path):
    body = '''
apply_rung() { :; }; smoke() { :; }
run_job() { echo "$2" >> "$LOG/benched.txt"; mkdir -p "$JOBS_DIR/$2/private/out"; echo "FAILED train_v2_f0" > "$JOBS_DIR/$2/private/out/DONE"; }
mkdir -p "$W/work/kw/tools"
printf 'print("bench fail: step 2 loss off by 0.2")\\nraise SystemExit(1)\\n' > "$W/work/kw/tools/b200_bench_check.py"
bench; echo "rc $? rung $(rung)"
bench; echo "again rc $?"
[ -f "$LOG/STATUS" ] && echo "STATUS written"; true
'''
    done = _src(tmp_path, body)
    logs = tmp_path / "w" / "b200_logs"
    assert done.returncode == 0 and "rc 0 rung C" in done.stdout and "again rc 0" in done.stdout, done.stdout + done.stderr
    assert "STATUS written" not in done.stdout and (logs / "benched.txt").read_text().split() == ["bench_A", "bench_B", "bench_C"]
    assert (logs / "vlm_off").read_text().strip() == "bench failed on rung C: bench fail: step 2 loss off by 0.2"
    assert "VLM jobs off: the bench failed on every rung" in (tmp_path / "w" / "b200_results" / "PROGRESS.txt").read_text()
    assert "bench failed on every rung before (bench failed on rung C" in (logs / "run_all.log").read_text()


def test_dry_run_with_vlm_off_runs_the_classifiers_only(tmp_path):
    b, work = _bundle(tmp_path)
    (work / "b200_logs").mkdir()
    (work / "b200_logs" / "vlm_off").write_text("bench failed on rung C: x\n")
    done, log = _run(b, work, "bench", "probe", "jobs")
    assert done.returncode == 0, done.stderr[-2000:]
    runs = _jobs(log)
    clf = {"clf_siglip2_org", "clf_dinov2_org", "clf_siglip2_e2o", "clf_dinov2_e2o",
           "clf_convnext_org", "clf_eva02_org", "clf_convnext_e2o", "clf_eva02_e2o"}
    assert set(runs) == clf | {"probe_" + c for c in clf}                              # no bench, VLM probe or VLM job
    assert "classifier jobs only" in log
    done, _ = _run(b, work, "status")
    assert "VLM jobs off" in done.stdout


# ---- planning 12/03 return material: fold models (third file) and resume checkpoints --------------------------------

PACKAGE_STUBS = '''
mkdir -p "$W/work" && ln -s "{repo}" "$WORK/kw"
tar() { echo "TAR $*" >> "$LOG/tar_calls.txt"; local p="" a; for a in "$@"; do [ "$p" = -cf ] && echo tar > "$a"; p="$a"; done; }
sha256sum() { :; }
'''


def _package(tmp_path, tree):
    body = PACKAGE_STUBS.replace("{repo}", str(paths.REPO)) + tree + '''
mkdir -p "$LOG"; package > /dev/null
echo "LIST"; cat "$LOG/foldmodels_list.txt" 2>/dev/null; echo "STATUS $(cat "$LOG/STATUS")"; cat "$LOG/tar_calls.txt"
'''
    return _src(tmp_path, body, "")


def test_package_packs_only_real_fold_models_into_the_third_file(tmp_path):
    tree = '''
for d in clf_x/private/runs/clf_x_f0/fold_model clf_x/private/runs/clf_x_f0/.fold_model.tmp-1 clf_x/private/runs/clf_x_all/model \\
         probe_clf_x/private/runs/clf_x_f0/fold_model clf_x/private/out; do mkdir -p "$JOBS_DIR/$d"; done
for f in clf_x/private/runs/clf_x_f0/fold_model/backbone.safetensors clf_x/private/runs/clf_x_f0/fold_model/config.json \\
         clf_x/private/runs/clf_x_f0/.fold_model.tmp-1/backbone.safetensors clf_x/private/runs/clf_x_all/model/backbone.safetensors \\
         probe_clf_x/private/runs/clf_x_f0/fold_model/backbone.safetensors; do echo x > "$JOBS_DIR/$f"; done
echo OK > "$JOBS_DIR/clf_x/private/out/DONE"
'''
    done = _package(tmp_path, tree)
    out = done.stdout
    listed = sorted(out.split("LIST\n")[1].split("STATUS")[0].split())
    assert done.returncode == 0 and listed == ["jobs/clf_x/private/runs/clf_x_f0/fold_model/backbone.safetensors",
                                               "jobs/clf_x/private/runs/clf_x_f0/fold_model/config.json"], out + done.stderr
    status = out.split("STATUS ")[1].splitlines()[0].split()
    assert status[0] == "DONE" and len(status) == 4 and status[3].endswith("_foldmodels.tar")
    tars = [l for l in out.splitlines() if l.startswith("TAR ")]
    assert len(tars) == 3 and "--remove-files -cf" in tars[2] and tars[2].endswith("foldmodels_list.txt")
    assert "--exclude=*/resume_ckpt/*.tar*" in tars[0]
    # the fold model's config.json reaches the scores through the collector; its weights never do
    res = tmp_path / "w" / "b200_results" / "clf_x" / "clf_x_f0"
    assert (res / "fold_model" / "config.json").is_file() and not (res / "fold_model" / "backbone.safetensors").exists()


def test_package_without_fold_models_still_ends_done_with_two_files(tmp_path):
    done = _package(tmp_path, 'mkdir -p "$JOBS_DIR/v2_f1/private/out"; echo OK > "$JOBS_DIR/v2_f1/private/out/DONE"\n')
    status = done.stdout.split("STATUS ")[1].splitlines()[0].split()
    assert done.returncode == 0 and len(status) == 3 and status[2].endswith("_models.tar"), done.stdout + done.stderr
    log = (tmp_path / "w" / "b200_logs" / "run_all.log").read_text()
    assert "no classifier fold models to pack (optional; scores and models are complete)" in log
    assert not list((tmp_path / "w").glob("*_foldmodels.tar"))
    earlier = tmp_path / "w" / "b200_results_20261205_2200_foldmodels.tar"     # a second package keeps the first's file
    earlier.write_bytes(b"x")
    done = _package(tmp_path, "")
    status = done.stdout.split("STATUS ")[1].splitlines()[0].split()
    assert earlier.read_bytes() == b"x" and len(status) == 4 and status[3] == str(earlier)   # STATUS names it (review)
    assert f"an earlier package wrote {earlier}" in (tmp_path / "w" / "b200_logs" / "run_all.log").read_text()


FOLD_TREE = '''
mkdir -p "$JOBS_DIR/clf_x/private/runs/clf_x_f1/fold_model" "$JOBS_DIR/clf_x/private/out"
echo x > "$JOBS_DIR/clf_x/private/runs/clf_x_f1/fold_model/backbone.safetensors"; echo OK > "$JOBS_DIR/clf_x/private/out/DONE"
'''


def test_package_keeps_a_partial_fold_tar_and_lists_every_fold_file_oldest_first(tmp_path):
    # review 12/03: --remove-files may have deleted packed sources before tar failed, so the file is kept (renamed)
    fail = FOLD_TREE + '''
tar() { echo "TAR $*" >> "$LOG/tar_calls.txt"; local p="" a; for a in "$@"; do [ "$p" = -cf ] && echo part > "$a"; p="$a"; done
        case "$*" in *foldmodels_list.txt) return 2;; esac; }
'''
    done = _package(tmp_path, fail)
    w = tmp_path / "w"
    status = done.stdout.split("STATUS ")[1].splitlines()[0].split()
    partial = list(w.glob("*_foldmodels_partial.tar"))
    assert done.returncode == 0 and len(partial) == 1 and status[0] == "DONE" and status[3:] == [str(partial[0])], \
        done.stdout + done.stderr
    assert not list(w.glob("*_foldmodels.tar")) and status[2].endswith("_models.tar")
    assert f"fold models only partly packed: {partial[0]}" in (w / "b200_logs" / "run_all.log").read_text()
    old = time.time() - 3600
    os.utime(partial[0], (old, old))
    # a second package (same minute or not) packs new fold models under a new name; STATUS lists both, oldest first
    done = _package(tmp_path, FOLD_TREE)
    status = done.stdout.split("STATUS ")[1].splitlines()[0].split()
    assert done.returncode == 0 and len(status) == 5 and status[3] == str(partial[0]), done.stdout + done.stderr
    assert status[4].endswith("_foldmodels.tar") and status[4] != status[3] and partial[0].read_text() == "part\n"


def _ckpt(run, step, complete=True, size=64):
    d = run / "ckpt" / f"step-{step:06d}"
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_bytes(b"w" * size)
    (d / "state.json").write_text(json.dumps({"epoch": 3, "pos": step, "global_step": step}))
    if complete:
        (d / "COMPLETE").write_text(f"{step}\n")
    return d


def _resume_world(tmp_path, done="STOPPED timeout"):
    jobs = tmp_path / "jobs"
    run = jobs / "x" / "private" / "runs" / "x_all"
    (jobs / "x" / "private" / "out").mkdir(parents=True)
    (jobs / "x" / "private" / "out" / "DONE").write_text(done + "\n")
    for step, complete in ((20, True), (40, True), (60, False)):
        _ckpt(run, step, complete)
    (run / "ckpt" / ".tmp-step-000080-1").mkdir()
    for other in ("bench_A", "probe_cls", "clf_y"):                   # never shipped: bench, probe, classifier runs
        r = jobs / other / "private" / "runs" / ("clf_y_all" if other == "clf_y" else "v2_f0")
        (jobs / other / "private" / "out").mkdir(parents=True)
        _ckpt(r, 10)
    return jobs, run


def test_collect_ships_the_newest_complete_checkpoint_of_an_unfinished_run(tmp_path):
    jobs, _run = _resume_world(tmp_path)
    one = tmp_path / "one"
    cr.collect(jobs, one, only="x")                                            # --only: never
    assert not (one / "x" / "resume_ckpt").exists()
    res = tmp_path / "res"
    summary = cr.collect(jobs, res)
    d = res / "x" / "resume_ckpt" / "x_all"
    assert sorted(p.name for p in d.iterdir()) == ["step-000040.state.json", "step-000040.tar"]
    with tarfile.open(d / "step-000040.tar") as t:
        names = t.getnames()
    assert sorted(names) == ["step-000040/COMPLETE", "step-000040/adapter_model.safetensors", "step-000040/state.json"]
    info = json.loads((res / "x" / "job.json").read_text())["runs"]["x_all"]
    assert info["resume_ckpt"]["step"] == 40 and info["resume_ckpt"]["tar"] == "x/resume_ckpt/x_all/step-000040.tar"
    assert summary["x"]["runs"]["x_all"]["resume_ckpt"]["epoch"] == 3
    assert "x/resume_ckpt/x_all/step-000040.tar" in (res / "SHA256SUMS").read_text()
    assert not list(res.rglob("*.part"))
    for other in ("bench_A", "probe_cls", "clf_y"):
        assert not (res / other / "resume_ckpt").exists(), other
    mtime = (d / "step-000040.tar").stat().st_mtime_ns                          # a second package keeps the tar
    cr.collect(jobs, res)
    assert (d / "step-000040.tar").stat().st_mtime_ns == mtime
    from kw import train_lora as tl                                             # round trip: the trainer's mirror reader
    assert [s for s, _ in tl.mirror_checkpoints(d)] == [40]
    folder = tl._untar_folder(d / "step-000040.tar", tmp_path / "back")
    assert json.loads((folder / "state.json").read_text())["global_step"] == 40 and (folder / "COMPLETE").is_file()


def test_collect_replaces_a_stale_resume_tar_and_drops_it_once_finished(tmp_path):
    jobs, run = _resume_world(tmp_path)
    res = tmp_path / "res"
    d = res / "x" / "resume_ckpt" / "x_all"
    d.mkdir(parents=True)
    (d / "step-000020.tar").write_bytes(b"old")
    (d / "step-000020.state.json").write_text("{}")
    cr.collect(jobs, res)
    assert sorted(p.name for p in d.iterdir()) == ["step-000040.state.json", "step-000040.tar"]
    (run / "training_summary.json").write_text("{}")                          # the run finished since: nothing shipped
    cr.collect(jobs, res)
    assert list(d.iterdir()) == [] and "resume_ckpt" not in json.loads((res / "x" / "job.json").read_text())["runs"]["x_all"]
    jobs2, _ = _resume_world(tmp_path / "ok", done="OK 2026-12-05")           # an OK job: nothing, stale tar removed
    res2 = tmp_path / "ok" / "res"
    (res2 / "x" / "resume_ckpt" / "x_all").mkdir(parents=True)
    (res2 / "x" / "resume_ckpt" / "x_all" / "step-000040.tar").write_bytes(b"old")
    cr.collect(jobs2, res2)
    assert not list((res2 / "x" / "resume_ckpt" / "x_all").iterdir())


def test_collect_resume_cap_disk_guard_and_failures_never_raise(tmp_path, monkeypatch):
    jobs, _ = _resume_world(tmp_path)
    monkeypatch.setenv("KW_RESUME_MAX_GB", "0")
    s = cr.collect(jobs, tmp_path / "a")
    assert "GiB cap" in s["x"]["runs"]["x_all"]["resume_skipped"] and not (tmp_path / "a" / "x" / "resume_ckpt").exists()
    monkeypatch.delenv("KW_RESUME_MAX_GB")
    real = cr.shutil.disk_usage
    monkeypatch.setattr(cr.shutil, "disk_usage", lambda p: real(p)._replace(free=5 * 2 ** 30))
    s = cr.collect(jobs, tmp_path / "b")
    assert s["x"]["runs"]["x_all"]["resume_skipped"].startswith("disk")
    monkeypatch.setattr(cr.shutil, "disk_usage", real)

    def boom(folder, tar):
        type(tar)(str(tar) + ".part").write_bytes(b"half")
        raise OSError("no space left")
    monkeypatch.setattr(cr, "_tar_ckpt", boom)
    (jobs / "v2_f1" / "private" / "out").mkdir(parents=True)                  # another job still collected
    (jobs / "v2_f1" / "private" / "out" / "DONE").write_text("OK\n")
    s = cr.collect(jobs, tmp_path / "c")
    assert "no space left" in s["x"]["runs"]["x_all"]["ckpt_error"] and s["v2_f1"]["done"] == "OK"
    assert "ckpt_error" in json.loads((tmp_path / "c" / "x" / "job.json").read_text())["runs"]["x_all"]
    assert (tmp_path / "c" / "SHA256SUMS").is_file() and ".part" not in (tmp_path / "c" / "SHA256SUMS").read_text()
