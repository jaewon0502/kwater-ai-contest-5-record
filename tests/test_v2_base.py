"""Base v2 preparation (02_검증/기반v2_20261201/prereg_base_v2_f0.md): text-target builder, fold-0 harm gate, the v2
recipe in the run script, the HF jobs and the L4 v2f0 mode (dry runs; no GPU, no network).

    KW_DATA_DIR=<abs data> .venv/bin/python -m pytest tests/test_v2_base.py -q
"""
import json
import os
import subprocess

import pytest

from kw import paths
from kw.rt import header
from kw.rt.codes import MAJOR_CODES
from tests.test_vast_scripts import _dry
from tools import distill_gate as dg
from tools import text_targets_v2 as tt
from tools import v2_gate as vg

SERVER = paths.REPO / "server"
TRAIN = paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl"
HAVE = TRAIN.is_file() and (paths.VAL_DIR / "idmap.csv").is_file() and dg.OOF_F0.is_file()


def _two_rows():
    from kw.train_lora import load_rows
    rows = load_rows(TRAIN)
    hz = next(r for r in rows if any(header.parse_header(r["target"])[0].values()))
    none = next(r for r in rows if not any(header.parse_header(r["target"])[0].values()))
    return rows, hz, none


def _claude(row, **over):
    """A Claude line in the 02_검증/주최스타일_20261201/claude_text_v1.jsonl format for this row."""
    dec, _ = header.parse_header(row["target"])
    yes = [c for c, v in dec.items() if v]
    image_id = {v: k for k, v in tt._idmap().items()}[row["sample_id"]]
    rec = {"image_id": image_id, "status": "hazard" if yes else "no_visible_hazard",
           "hazards": [{"code": c, "evidence": "근거", "prevention": "조치", "references": ["OSH-1"]} for c in reversed(yes)],
           "scene_evidence": "" if yes else "장면"}
    rec.update(over)
    return rec


@pytest.mark.skipif(not HAVE, reason="제공 학습 행이 없습니다")
def test_text_targets_keep_header_scores_and_order(tmp_path):
    rows, hz, none = _two_rows()
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps(_claude(hz)) + "\n" + json.dumps(_claude(none)) + "\n")
    out, summary = tt.build(p, TRAIN)
    assert summary["replaced"] == 2 and summary["kept_original"] == len(rows) - 2
    by = {r["sample_id"]: r for r in out}
    for r in (hz, none):
        _dec, old_rest = header.parse_header(r["target"])
        new = by[r["sample_id"]]["target"]
        assert new[: len(r["target"]) - len(old_rest)] == r["target"][: len(r["target"]) - len(old_rest)]   # header bytes
        _dec2, rest = header.parse_header(new)
        js, old = json.loads(rest), json.loads(old_rest)
        if old["hazards"]:
            assert list(js) == ["scene_state", "hazards"]                       # no scene_note on hazard photos
        else:
            assert list(js) == ["scene_state", "hazards", "scene_note"] and js["scene_note"] == "장면"
        assert [h["code"] for h in js["hazards"]] == [h["code"] for h in old["hazards"]]          # original order
        for h, o in zip(js["hazards"], old["hazards"]):
            assert list(h) == ["code", "evidence", "prevention", "likelihood_score", "severity_score"]
            assert (h["evidence"], h["prevention"]) == ("근거", "조치")
            assert (h["likelihood_score"], h["severity_score"]) == (o["likelihood_score"], o["severity_score"])
        assert ", " not in rest
    other = next(r for r in rows if r["sample_id"] not in (hz["sample_id"], none["sample_id"]))
    assert by[other["sample_id"]] == other


@pytest.mark.skipif(not HAVE, reason="제공 학습 행이 없습니다")
@pytest.mark.parametrize("change", [
    {"status": "no_visible_hazard"},                          # header has a Y code
    {"hazards": []},                                          # codes differ from the header
    {"extra": 1},                                             # unknown key
    {"scene_evidence": "가"},                                 # a scene sentence on a hazard photo
])
def test_text_targets_refuse_bad_lines(tmp_path, change):
    _rows, hz, _none = _two_rows()
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps(_claude(hz, **change)) + "\n")
    with pytest.raises(SystemExit):
        tt.build(p, TRAIN)


@pytest.mark.skipif(not HAVE, reason="27B OOF 가 없습니다")
def test_v2_gate_harm_rules(tmp_path):
    same = vg.judge(dg.OOF_F0, dg.OOF_F0, dg.OOF_F0)
    assert same["verdict"] == "pass" and same["strict_diff"] == 0 and same["worst_code_points"] == 0
    nv = same["reading_no_hazard"]
    assert nv["cand"] == nv["base_mean_b0_s2"] and nv["shipped_fold0_oof27"]["label_none"] == nv["cand"]["label_none"] > 0
    assert 0 < nv["shipped_fold0_oof27"]["none_precision"] <= 1 and nv["shipped_fold0_oof27"]["label_none_given_hazard"] > 0
    recs = [json.loads(l) for l in dg.OOF_F0.read_text().splitlines() if l.strip()]
    flat = tmp_path / "flat.jsonl"
    flat.write_text("".join(json.dumps(dict(r, header_probs={c: 0.5 for c in MAJOR_CODES})) + "\n" for r in recs))
    assert vg.judge(dg.OOF_F0, dg.OOF_F0, flat)["verdict"] == "fail"
    assert vg.judge(flat, dg.OOF_F0, dg.OOF_F0)["verdict"] == "invalid"


def _env(extra):
    old = {k: os.environ.get(k) for k in extra}
    os.environ.update(extra)
    return old


def test_v2_recipe_args(tmp_path):
    os.environ["KW_RECIPE"] = "v2"
    try:
        done, cmds, shm = _dry(tmp_path / "a", "cand_f0")
        bare = next(c for c in cmds if "kw.train_lora" in c)
        files = {"v2/train.jsonl": "{}\n", "v2/soft_targets.jsonl": "{}\n", "v2/ext/head_labels.jsonl": "{}\n"}
        (tmp_path / "b" / "shm" / "v2" / "ext").mkdir(parents=True)
        done2, cmds2, shm2 = _dry(tmp_path / "b", "cand_f0", files)
        full = next(c for c in cmds2 if "kw.train_lora" in c)
    finally:
        os.environ.pop("KW_RECIPE")
    assert done.returncode == 0 and done2.returncode == 0, done2.stderr[-2000:]
    for c in (bare, full):
        assert "--max-pixels 1048576 --decision-mix 0.3 --decision-mix-from-epoch 2 --none-decision-weight 2.0" in c
        assert "/runs/v2_f0" in c
    assert "--soft-targets" not in bare and "--ext-heads" not in bare and bare.count("--train-file") == 1
    assert full.count("--train-file") == 2 and full.rindex("--train-file") > full.index("v1h_v1c/train.jsonl")
    assert "--soft-allow-positive" in full and "--ext-image-mode crop" in full and "/v2/ext/crops" in full


def test_v2_hf_jobs_and_l4_mode(tmp_path):
    v2 = tmp_path / "v2"
    v2.mkdir()
    (v2 / "soft_targets.jsonl").write_text("{}\n")
    for job, expect in {"v2f0": "cand_f0 adapters", "v2all": "full adapters"}.items():
        env = dict(os.environ, KW_DRYRUN="1", KW_JOB=job, KW_LOCAL=str(tmp_path / job), KW_BUDGET_HOURS="3", KW_V2_DIR=str(v2))
        out = subprocess.run(["bash", str(SERVER / "hf_cls_v2.sh"), "up"], env=env, capture_output=True, text=True)
        assert out.returncode == 0, (job, out.stdout, out.stderr)
        spawn = next(line for line in out.stdout.splitlines() if "sandbox spawn" in line)
        assert f"KW_PLAN=env inputs model {expect}" in spawn and "KW_RECIPE=v2" in spawn
    env = dict(os.environ, KW_DRYRUN="1", KW_L4_JOB="v2f0", KW_LOCAL=str(tmp_path / "l4"), KW_V2_ADAPTER=str(tmp_path / "v.tar"),
               KW_S2L4_STAGE=str(tmp_path / "st"), KW_MAX_HOURS="1.2")
    text = ""
    for action in ("stage", "up", "gate"):
        out = subprocess.run(["bash", str(SERVER / "hf_s2_l4.sh"), action], env=env, capture_output=True, text=True)
        assert out.returncode == 0, (action, out.stdout, out.stderr)
        text += out.stdout
    assert "KW_L4_SPECS=b0_f0:0 s2_f0:0 v2_f0:0:1048576" in text and "v2_gate.py" in text and "--folds 0 --out" in text
    ienv = dict(os.environ, KW_S2L4_DRY="1", KW_S2L4_OUT=str(tmp_path / "io"), KW_S2L4_K=str(paths.REPO),
                KW_L4_SPECS="b0_f0:0 s2_f0:0 v2_f0:0:1048576")
    done = subprocess.run(["bash", str(SERVER / "s2_l4_inner.sh")], env=ienv, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    vals = [c for c in (tmp_path / "io" / "commands.log").read_text().splitlines() if "big.exl3_val" in c]
    assert len(vals) == 3 and "--max-pixels" not in vals[0] and "--max-pixels" not in vals[1]
    assert "--max-pixels 1048576 --allow-prompt-mismatch" in vals[2]



def test_v2_recipe_seed_and_nomix_arms(tmp_path):
    for env, want, unwanted in (({"KW_V2_SEED": "2042"}, "--seed 2042", None),
                                ({"KW_V2_NOMIX": "1"}, "--max-pixels 1048576", "--decision-mix")):
        old = {k: os.environ.get(k) for k in list(env) + ["KW_RECIPE"]}
        os.environ.update(env, KW_RECIPE="v2")
        try:
            done, cmds, _ = _dry(tmp_path / next(iter(env)), "cand_f0")
        finally:
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        c = next(x for x in cmds if "kw.train_lora" in x)
        assert done.returncode == 0 and want in c and (unwanted is None or unwanted not in c)


def test_multi_gpu_launcher_dry(tmp_path):
    script = SERVER / "multi_gpu_jobs.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    env = dict(os.environ, KW_DRYRUN="1", KW_ROOT=str(tmp_path), KW_BUDGET_HOURS="3",
               KW_JOBS="0:v2f1:v2:cand_f1;1:v2all:v2:full;3:v2f0_s3:v2:cand_f0", KW_JOB_ENV_v2f0_s3="KW_V2_SEED=2042")
    out = subprocess.run(["bash", str(script), "launch"], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    lines = [l for l in out.stdout.splitlines() if "vast_cls_v2.sh" in l]
    assert len(lines) == 3 and "CUDA_VISIBLE_DEVICES=0" in lines[0] and "KW_PLAN='env inputs cand_f1 adapters'" in lines[0]
    assert "jobs/v2all/private" in lines[1] and "KW_PLAN='env inputs full adapters'" in lines[1]
    assert "KW_V2_SEED=2042" in lines[2] and "KW_V2_SEED" not in lines[0]
    for action in ("model", "status", "stop", "wipe"):
        assert subprocess.run(["bash", str(script), action], env=env, capture_output=True, text=True).returncode == 0



def test_v2_recipe_text_noext_and_384_arms(tmp_path):
    files = {"v2/ext/head_labels.jsonl": "{}\n", "v2_text/train.jsonl": "{}\n"}
    cases = [({"KW_V2_TEXT": "1"}, ["/v2_text/train.jsonl", "--ext-heads"], []),
             ({"KW_V2_NOEXT": "1"}, ["--max-pixels 1048576"], ["--ext-heads"]),
             ({"KW_V2_PIXELS": "default"}, ["--decision-mix 0.3", "--ext-heads"], ["--max-pixels"])]
    for i, (env, want, unwanted) in enumerate(cases):
        (tmp_path / str(i) / "shm" / "v2" / "ext").mkdir(parents=True)
        (tmp_path / str(i) / "shm" / "v2_text").mkdir(parents=True)
        old = {k: os.environ.get(k) for k in list(env) + ["KW_RECIPE"]}
        os.environ.update(env, KW_RECIPE="v2")
        try:
            done, cmds, _ = _dry(tmp_path / str(i), "cand_f0", files)
        finally:
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        c = next(x for x in cmds if "kw.train_lora" in x)
        assert done.returncode == 0 and all(w in c for w in want) and not any(u in c for u in unwanted), (env, c)
