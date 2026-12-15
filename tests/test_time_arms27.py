"""big/time_arms27.py (the time arms of the 27B runtime, one process per run) and the bundle-1 spec, on the Mac: the
arms' settings are names the runtime reads, the scoring command, a run's records, setup's Triton cache, the comparison,
and every arm through the real runner and big/exl3gen.py on the CPU stub of exllamav3 (arms a-d write the same lines).

    PYTHONDONTWRITEBYTECODE=1 ../06_코드/.venv/bin/python -m pytest -p no:cacheprovider tests/test_time_arms27.py
"""
import dataclasses
import json
import os
import tarfile
from pathlib import Path

import exl3_harness as H
from test_exl3gen_levers import LONG_PROMPT, LONG_USER, hazard_z
from test_exl3gen_stub import kit_ok, stub  # noqa: F401 (fixture)

from big import gpu_batch27 as g
from big import time_arms27 as t

REPO = Path(t.__file__).resolve().parents[1]
R1 = REPO / "big" / "specs" / "gpu_batch27_r1.json"


def test_every_arm_setting_is_a_name_the_runtime_reads():
    with H.kept_exl3gen():
        exl3 = H.load_exl3gen()
    from kw.rt.config import RuntimeConfig
    fields = {f.name.upper() for f in dataclasses.fields(RuntimeConfig)}
    for arm, env in t.ARMS.items():
        for key in env:
            if key.startswith("KW_EXL3_"):
                assert key[len("KW_EXL3_"):].lower() in exl3.DEFAULTS, (arm, key)
            else:
                assert key.startswith("KW_") and key[3:] in fields, (arm, key)
    assert t.ARMS["a"] == {} and set(t.ARMS["b"]) < set(t.ARMS["c"]) < set(t.ARMS["d"])
    assert t.ARMS["c"]["KW_EXL3_PREFILL_COOLDOWN"] == "0" and t.ARMS["b"]["KW_EXL3_PREFILL_COOLDOWN"] == "1"
    assert set(t.ARMS["d"]) - set(t.ARMS["c"]) == {"KW_EXL3_PREFIX_PRIME"} and t.ARMS["e"]["KW_MAX_PIXELS"] == "1048576"
    assert t.HAZARD_STOP_ARMS == {"b", "c", "d"}


def test_arm_a_folder_is_assembled_without_the_settings_bundle(tmp_path):
    cmd = t.assemble_command(t.Paths(tmp_path))
    assert cmd[cmd.index("--settings-bundle") + 1] == "off"


def test_scoring_command_is_the_rehearsal_condition(tmp_path):
    p = t.Paths(tmp_path)
    env = t.run_env(t.ARMS["d"], tmp_path / "s")
    cmd = t.scoring_command(p, env, "/in", "/out", 1800)
    assert cmd[:6] == ["setpriv", "--reuid=10001", "--regid=10001", "--clear-groups", "env", "-i"]
    assert "KW_EXL3_PREFIX_PRIME=1" in cmd and "KWATER_SEED=42" in cmd and f"HOME={tmp_path / 's'}" in cmd
    tail = cmd[cmd.index("timeout"):]
    assert tail[:4] == ["timeout", "-s", "KILL", "1800"] and "--mode" in tail and tail[tail.index("--mode") + 1] == "seccomp"
    assert tail[-6:] == ["/venv/bin/python", "main.py", "--input-dir", "/in", "--output-dir", "/out"]


def fake_folder(p):
    p.folder.mkdir(parents=True)
    (p.folder / "main.py").write_text("# stub\n")
    with tarfile.open(p.folder / "triton_cache.tar", "w") as tar:
        f = p.work / "k1.bin"
        f.write_bytes(b"k1")
        tar.add(f, arcname="k1/k1.bin")


def writing_launcher(stats=None, builds=()):
    def launch(p, env, input_dir, output_dir, log, timeout_sec):
        scratch = Path(env["TMPDIR"])
        s = {"calls": [{"loop_sec": 500.0, "vision_sec": 10.0, "iterations": 2600, "new_tokens": 29000,
                        "stop_reasons": {"json": 150, "hazards": 50}, "cached_pages_sum": 400, "cached_tokens_sum": 102400,
                        "jobs_with_cached_pages": 200}],
             "tune_cache": {"new_records": 0}, "triton_launcher_builds": list(builds), "model_load_sec": 42.0}
        s.update(stats or {})
        (scratch / "exl3_stats.json").write_text(json.dumps(s))
        (scratch / "debug").mkdir()
        (scratch / "debug" / "raw.jsonl").write_text('{"image_id": "x", "text": "t", "header_probs": {"a": 0.5}}\n')
        (Path(output_dir) / "submission.jsonl").write_text('{"image_id": "x", "hazards": {}}\n')
        tri = scratch / "kw_cache" / "triton"
        if tri.is_dir():
            (tri / "k2").mkdir(exist_ok=True)
            (tri / "k2" / "k2.bin").write_bytes(b"k2")
        Path(log).write_text("ok\n")
        return 0
    return launch


def test_a_run_records_what_the_planner_asked_for(tmp_path):
    p = t.Paths(tmp_path)
    fake_folder(p)
    r = t.run_arm(p, "d", 1, tmp_path / "out", launcher=writing_launcher(), evictor=lambda p, out: True)
    assert r["rc"] == 0 and r["arm"] == "d" and r["first_read"] is True and r["env"] == t.ARMS["d"]
    assert (r["loop_sec"], r["iterations"], r["cached_pages"], r["jobs_with_cached_pages"]) == (500.0, 2600, 400, 200)
    assert r["stop_reasons"] == {"json": 150, "hazards": 50} and r["launcher_builds"] == 0 and r["tune_new_records"] == 0
    for name in ("run.json", "stats.json", "raw.jsonl", "submission.jsonl", "check.txt"):
        assert (tmp_path / "out" / name).is_file(), name


def test_setup_warms_every_lever_arm_into_the_folders_triton_cache(tmp_path):
    p = t.Paths(tmp_path)
    fake_folder(p)
    p.bench.mkdir(parents=True)
    rec = t.setup(p, tmp_path / "setup", launcher=writing_launcher(), assembler=lambda: 0)
    assert rec["ok"] and sorted(rec["warm"]) == ["b", "c", "d", "e"] and rec["tcache_files_shipped"] == 1
    assert rec["tcache_files_after_warm"] == 2 and len(list((p.warm / "images").glob("*.jpg"))) == 34
    with tarfile.open(p.folder / "triton_cache.tar") as tar:
        assert sorted(tar.getnames()) == ["k1/k1.bin", "k2/k2.bin"]
    assert rec["triton_cache_tar_sha256"] == t.sha256(p.folder / "triton_cache.tar")
    assert t.setup(p, tmp_path / "s2", launcher=writing_launcher(), assembler=lambda: 3)["assemble"]["rc"] == 3


def _run_dir(root, name, arm, rep, sub, raw):
    d = root / f"time_{name}"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"arm": arm, "rep": rep, "rc": 0, "run_sec": 600.0 - 10 * rep}))
    (d / "submission.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sub))
    (d / "raw.jsonl").write_text("".join(json.dumps(x) + "\n" for x in raw))


def test_compare_reads_bytes_codes_probabilities_and_text_up_to_the_hazards_close(tmp_path):
    hz = '{"scene_state":"hazard","hazards":[{"code":"slip_trip"}],"scene_note":"n"}'
    sub = [{"image_id": "1", "hazards": {"slip_trip": {}}}, {"image_id": "2", "hazards": {}}]
    raw = [{"image_id": "1", "text": "H\n" + hz, "header_probs": {"slip_trip": 0.9}},
           {"image_id": "2", "text": '{"scene_state":"no_visible_hazard","hazards":[],"scene_note":"x"}',
            "header_probs": {"slip_trip": 0.1}}]
    _run_dir(tmp_path, "a1", "a", 1, sub, raw)
    _run_dir(tmp_path, "a2", "a", 2, sub, raw)
    stopped = [dict(raw[0], text="H\n" + hz[:hz.index(',"scene_note"')] + "}"), raw[1]]
    _run_dir(tmp_path, "b1", "b", 1, sub, stopped)
    shifted = [dict(raw[0], header_probs={"slip_trip": 0.91}), dict(raw[1], text="other")]
    _run_dir(tmp_path, "c1", "c", 1, [sub[0], {"image_id": "2", "hazards": {"other": {}}}], shifted)
    res = t.compare(tmp_path, "a1")
    v = res["vs_reference"]
    assert v["a2"]["submission_bytes_identical"] and v["a2"]["text_lines_differ"] == 0
    assert v["b1"]["text_compared_up_to_hazards_close"] and v["b1"]["text_lines_differ"] == 0
    assert v["c1"]["codes_differ"] == 1 and v["c1"]["header_probs_lines_differ"] == 1 and v["c1"]["text_lines_differ"] == 2
    assert v["c1"]["header_max_abs_dlogit"] > 0.1 and res["within_arm"]["a1~a2"]["lines_differ"] == 0
    assert [row["arm"] for row in res["table"]] == ["a", "b", "c"] and res["table"][0]["run_sec_mean"] == 585.0
    assert json.loads((tmp_path / "compare.json").read_text())["reference"] == "a1"


def stub_launcher(engine, monkeypatch):
    """main.py under the arm's environment, in process: the real runner and exl3gen on the stub engine."""
    from test_exl3gen_stub import run_runner

    def launch(p, env, input_dir, output_dir, log, timeout_sec):
        saved = dict(os.environ)
        try:
            for k in [k for k in os.environ if k.startswith("KW_")]:
                del os.environ[k]
            os.environ.update({k: v for k, v in env.items() if k.startswith("KW") or k in ("HOME", "TMPDIR")})
            engine.new_process(1)
            run_runner(None, p.folder, input_dir, output_dir, monkeypatch)
            return 0
        finally:
            os.environ.clear()
            os.environ.update(saved)
    return launch


def test_every_arm_through_the_runner_on_the_stub(stub, tmp_path, monkeypatch):
    """a b c d e as the job runs them (folder, env, records, comparison): a-d write the same lines; the levers show in
    the records (cooldown, shared chunk, hazards stops, the primer's cache hits, one call of 60 for b-d)."""
    p = t.Paths(tmp_path / "work")
    stub.WORLD.scripts = {i: stub.Script(hazard_z(i), H.EMPTY_BODY if i % 3 == 0 else H.BODY) for i in range(60)}
    H.write_root(p.folder, kw={"user_text": LONG_USER}, extra_texts=[LONG_PROMPT, LONG_USER])
    (p.folder / "system_prompt.txt").write_text(LONG_PROMPT, encoding="utf-8")
    (p.folder / "main.py").write_text("# the runner runs in process here\n", encoding="utf-8")
    H.write_input(p.bench, 60)
    monkeypatch.setitem(t.ARMS, "b", dict(t.ARMS["b"], KW_BATCH_SIZE="60"))
    monkeypatch.setitem(t.ARMS, "c", dict(t.ARMS["c"], KW_BATCH_SIZE="60"))
    monkeypatch.setitem(t.ARMS, "d", dict(t.ARMS["d"], KW_BATCH_SIZE="60"))
    out = tmp_path / "out"
    runs = {}
    for arm in "abcde":
        runs[arm] = t.run_arm(p, arm, 1, out / f"time_{arm}1", launcher=stub_launcher(stub, monkeypatch),
                              evictor=lambda p, o: None)
        assert runs[arm]["rc"] == 0 and kit_ok(p.bench, p.work / f"o_{arm}1")[0], arm
    a, b, c, d = (runs[k] for k in "abcd")
    assert a["calls"] == 2 and b["calls"] == c["calls"] == d["calls"] == 1
    assert a["scheduler"]["prefill_cooldown"] == 4 and b["scheduler"]["prefill_cooldown"] == 1
    assert c["scheduler"]["prefill_cooldown"] == 0 and c["scheduler"]["shared_chunk_size"] == 2048
    assert a["stop_reasons"].get("hazards") is None and b["stop_reasons"]["hazards"] == 40
    assert a["jobs_with_cached_pages"] == 0 and d["jobs_with_cached_pages"] == 60 and d["prefix_prime"]["on"]
    res = t.compare(out, "a1")
    for name in ("b1", "c1", "d1"):
        v = res["vs_reference"][name]
        assert v["submission_bytes_identical"] and v["codes_differ"] == 0 and v["text_lines_differ"] == 0, (name, v)
    assert res["vs_reference"]["e1"]["lines"] == 60


def test_bundle_spec_runs_e1_then_1024_then_the_counterbalanced_time_arms():
    spec = g.load_spec(R1)
    names = [s["name"] for s in spec["steps"]]
    assert names[:5] == ["e1_f0", "e1_f1", "e1_f2", "p1024_f1", "p1024_f2"] and names[5] == "time_setup"
    assert names[6:15] == [f"time_{x}" for x in ("a1", "b1", "c1", "d1", "d2", "c2", "b2", "a2", "e1")]
    assert names[-1] == "time_compare" and set(spec["adapters"]) == {"f0", "f1", "f2", "all"}
    assert spec["photos"] == {"from_targets": ["targets_e1.json"], "k3_folds": [1, 2], "val_folders": ["bench200"]}
    for k in (1, 2):
        step = next(s for s in spec["steps"] if s["name"] == f"p1024_f{k}")
        command, env = g.step_command(step, work=Path("/work"))
        argv = command[3:]
        assert "--lora-count" not in argv and argv[argv.index("--triton-cache-tar") + 1] == "/work/inputs/triton_cache.tar"
        assert argv.index("--triton-cache-tar") < argv.index("--") < argv.index("--fold")
        assert argv[argv.index("--fold") + 1] == str(k) and argv[argv.index("--exl3-adapter") + 1] == f"/work/adapters/f{k}"
        assert argv[-3:] == ["--max-pixels", "1048576", "--allow-prompt-mismatch"]
        assert env["KW_EXL3_PROMPT_TOKENS_ESTIMATE"] == "1700" and env["KW_EXL3_HGEMM_F16ACC"] == "0"
        assert env["KW_EXL3_TUNE_CACHE_SHA256"] == spec["inputs"]["coop_autotune_v1.bin"]["sha256"]
    assert spec["inputs"]["coop_autotune_v1.bin"]["sha256"].startswith("79d8b851")
    assert spec["inputs"]["triton_cache.tar"]["sha256"].startswith("e406bcc7")
    assert spec["deadline_sec"] >= 14400


def test_pack_adds_whole_k3_folds_with_the_truth_file(tmp_path):
    root, data, raw = tmp_path / "repo", tmp_path / "data", tmp_path / "raw"
    (root / "splits").mkdir(parents=True)
    (root / "splits" / "folds_v1_k3_seed42.json").write_text(json.dumps({"fold_of": {"S1": 0, "S2": 1, "S3": 2}}))
    rows = [("a" * 32, "S1", "fold0"), ("b" * 32, "S2", "fold3"), ("c" * 32, "S3", "fold1")]
    (data / "val" / "all").mkdir(parents=True)
    (data / "val" / "all" / "truth.jsonl").write_text("{}\n")
    (data / "val" / "idmap.csv").write_text("image_id,sample_id,fold\n" + "".join(f"{i},{s},{f[-1]}\n" for i, s, f in rows))
    for i, _, f in rows:
        for folder in (f, "bench200"):      # bench200 holds copies of fold photos: the fold path must be the one packed
            (data / "val" / folder / "images").mkdir(parents=True, exist_ok=True)
            (data / "val" / folder / "images" / f"{i}.jpg").write_bytes(b"jpg")
    (raw / "kwater-baseline" / "assets").mkdir(parents=True)
    (raw / "kwater-baseline" / "assets" / "laws.jsonl").write_text("{}\n")
    spec = {"photos": {"k3_folds": [1, 2]}}
    assert g.photo_ids(spec, root, data) == {"b" * 32, "c" * 32}
    result = g.pack(spec, data, raw, tmp_path / "d.tar", root=root)
    with tarfile.open(tmp_path / "d.tar") as tar:
        names = sorted(tar.getnames())
    assert result["photos"] == 2 and "val/all/truth.jsonl" in names
    assert f"val/fold3/images/{'b' * 32}.jpg" in names and f"val/fold1/images/{'c' * 32}.jpg" in names
    assert not any(n.startswith("val/bench200") for n in names)


def test_second_job_specs_keep_the_registered_control_rule_and_warm_only_arm_e(tmp_path, monkeypatch):
    for name, steps in (("gpu_batch27_r2_e1.json", ["e1_f0", "e1_f1", "e1_f2"]),
                        ("gpu_batch27_r2_e1_time.json", ["e1_f0", "e1_f1", "e1_f2", "time_setup", "time_e1"])):
        spec = g.load_spec(REPO / "big" / "specs" / name)
        assert [s["name"] for s in spec["steps"]] == steps
        for k, step in enumerate(spec["steps"][:3]):
            assert step["args"][:3] == ["run", "--fold", str(k)] and step["args"][-2:] == ["--control-rule", "mean_dp"]
        assert sum(s.get("timeout_sec", 0) for s in spec["steps"]) <= spec["deadline_sec"] + 9000
    seen = {}
    monkeypatch.setattr(t, "setup", lambda p, out, warm_arms=t.WARM_ARMS: seen.update(arms=warm_arms) or {"ok": True})
    assert t.main(["setup", "--out", str(tmp_path / "s"), "--warm-arms", "e"]) == 0 and seen["arms"] == ("e",)
