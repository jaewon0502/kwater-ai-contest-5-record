"""big/gpu_batch27.py (the step runner of one GPU job) and its two shell scripts, on the Mac: spec checks, the steps'
time limits and the job's deadline, per-step seconds and USD, restart, the data tar, and the launcher's safety
(stale output folder, kill retried, label check, trap after create, the sandbox-side deadline and DONE trap).

    PYTHONDONTWRITEBYTECODE=1 ../06_코드/.venv/bin/python -m pytest -p no:cacheprovider tests/test_gpu_batch27.py
"""
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from big import gpu_batch27 as g

REPO = Path(g.__file__).resolve().parents[1]
E1 = REPO / "big" / "specs" / "gpu_batch27_e1.json"


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _spec(steps, deadline=1000):
    return {"name": "t", "usd_per_hour": 0.80, "deadline_sec": deadline, "steps": steps}


def test_load_spec_refuses_bad_steps(tmp_path):
    for bad in ([], [{"name": "a", "module": "m"}, {"name": "a", "module": "m"}], [{"name": "a"}],
                [{"name": "a", "module": "m", "exl3_val": {}}]):
        path = tmp_path / "s.json"
        path.write_text(json.dumps({"steps": bad}))
        with pytest.raises(ValueError):
            g.load_spec(path)
    assert [s["name"] for s in g.load_spec(E1)["steps"]] == ["e1_f0", "e1_f1", "e1_f2"]


def test_steps_record_seconds_and_usd_and_continue_after_a_failure(tmp_path, monkeypatch):
    clock = Clock()
    seen = []

    def runner(command, env, timeout, log):
        seen.append((command[2], timeout))
        clock.now += {"m.ok": 1800, "m.fail": 60, "m.slow": 30}[command[2]]
        return {"m.ok": 0, "m.fail": 3, "m.slow": "timeout"}[command[2]]

    monkeypatch.setattr(g, "tune_file", lambda step=None: tmp_path / "none.bin")
    spec = _spec([{"name": "a", "module": "m.ok", "timeout_sec": 2000}, {"name": "b", "module": "m.fail"},
                  {"name": "c", "module": "m.slow", "timeout_sec": 30}], deadline=4000)
    records = g.run(spec, tmp_path / "out", runner=runner, clock=clock, work=tmp_path)
    assert [r["rc"] for r in records] == [0, 3, "timeout"]
    assert [r["seconds"] for r in records] == [1800, 60, 30] and records[0]["usd"] == 0.4
    assert seen == [("m.ok", 2000), ("m.fail", 2200), ("m.slow", 30)]           # the deadline bounds each step's limit
    assert (tmp_path / "out" / "a" / "STEP_OK").is_file() and not (tmp_path / "out" / "b" / "STEP_OK").exists()
    lines = [json.loads(x) for x in (tmp_path / "out" / "steps_batch.jsonl").read_text().splitlines()]
    assert [x["step"] for x in lines] == ["a", "b", "c"]
    batch = json.loads((tmp_path / "out" / "batch.json").read_text())
    assert batch["seconds"] == 1890 and batch["usd"] == round(1890 / 3600 * 0.8, 4)
    again = g.run(spec, tmp_path / "out", runner=runner, clock=clock, work=tmp_path)
    assert again[0]["rc"] == "done" and [s[0] for s in seen[3:]] == ["m.fail", "m.slow"]   # a restart skips a done step


def test_steps_past_the_deadline_are_skipped(tmp_path, monkeypatch):
    clock = Clock()

    def runner(command, env, timeout, log):
        clock.now += 700
        return 0

    monkeypatch.setattr(g, "tune_file", lambda step=None: tmp_path / "none.bin")
    spec = _spec([{"name": n, "module": "m"} for n in "abc"], deadline=1000)
    records = g.run(spec, tmp_path / "out", runner=runner, clock=clock, work=tmp_path)
    assert [r["rc"] for r in records] == [0, 0, "skipped: deadline"]


def test_the_pick_file_is_kept_after_each_step(tmp_path, monkeypatch):
    picks = tmp_path / "coop_autotune_v1.bin"
    picks.write_bytes(b"EX3ATUNE" + b"\0" * 8)
    monkeypatch.setattr(g, "tune_file", lambda step=None: picks)
    g.run(_spec([{"name": "a", "module": "m"}]), tmp_path / "out", runner=lambda *a: 0, clock=Clock(), work=tmp_path)
    assert (tmp_path / "out" / "a" / "coop_autotune_v1.bin").read_bytes() == picks.read_bytes()


def test_an_exl3_val_step_has_the_oof27_shape(tmp_path):
    step = {"name": "promptB_f0", "exl3_val": {"adapter": "f0", "fold": 0, "prompt_file": "prompts/x.txt",
                                               "config": {"batch_size": 50}, "env": {"KW_X": 1}}}
    command, env = g.step_command(step, work=tmp_path)
    argv = command[3:]
    assert command[1:3] == ["-m", "big.exl3_val"] and env == {"KW_X": 1}
    assert argv[:8] == ["--exl3-model", str(tmp_path / "sub" / "model"), "--exl3-adapter", str(tmp_path / "adapters" / "f0"),
                        "--concurrency", "16", "--lora-count", "--"]
    rest = argv[8:]
    assert rest[:4] == ["--folds-file", "splits/folds_v1_k3_seed42.json", "--fold", "0"]
    assert "--max-new-tokens" in rest and rest[rest.index("--max-new-tokens") + 1] == "header"
    assert rest[rest.index("--prompt-file") + 1] == "prompts/x.txt" and "--allow-prompt-mismatch" in rest
    assert json.loads(Path(rest[rest.index("--config") + 1]).read_text()) == {"batch_size": 50}
    assert rest[-2:] == ["--out", str(tmp_path / "out" / "promptB_f0")]


def test_verify_checks_every_sha256(tmp_path):
    good = tmp_path / "x.bin"
    good.write_bytes(b"x")
    spec = {"inputs": {"x": {"local": str(good), "sha256": g.sha256(good)}},
            "adapters": {"f0": {"local": str(tmp_path / "missing.tar"), "sha256": "0"}}}
    assert g.verify(spec, root=tmp_path) == [f"adapters f0: {tmp_path / 'missing.tar'} is missing"]
    spec["inputs"]["x"]["sha256"] = "0" * 64
    assert any("sha256 differs" in p for p in g.verify(spec, root=tmp_path))


def test_pack_holds_only_the_photos_the_steps_need(tmp_path):
    data, raw = tmp_path / "data", tmp_path / "raw"
    for fold, ids in (("fold0", ["a" * 32, "b" * 32]), ("fold1", ["c" * 32])):
        (data / "val" / fold / "images").mkdir(parents=True)
        for i in ids:
            (data / "val" / fold / "images" / f"{i}.jpg").write_bytes(b"jpg")
    (data / "val" / "idmap.csv").write_text("image_id,sample_id,fold\n" + f"{'a' * 32},S1,0\n{'b' * 32},S2,0\n{'c' * 32},S3,1\n")
    (data / "val" / "bench200" / "images").mkdir(parents=True)       # a bench200 copy is never the packed path
    (data / "val" / "bench200" / "images" / f"{'c' * 32}.jpg").write_bytes(b"jpg")
    (raw / "kwater-baseline" / "assets").mkdir(parents=True)
    (raw / "kwater-baseline" / "assets" / "laws.jsonl").write_text("{}\n")
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps({"folds": {"0": {"targets": [{"image_id": "a" * 32}], "control_image_ids": ["c" * 32]}}}))
    spec = {"inputs": {"t.json": {"local": str(targets)}}, "photos": {"from_targets": ["t.json"]}}
    result = g.pack(spec, data, raw, tmp_path / "d.tar", root=tmp_path)
    assert result["photos"] == 2 and result["missing"] == 0
    with tarfile.open(tmp_path / "d.tar") as tar:
        names = sorted(tar.getnames())
    assert names == sorted(["val/idmap.csv", f"val/fold0/images/{'a' * 32}.jpg", f"val/fold1/images/{'c' * 32}.jpg",
                            "kwater-baseline/assets/laws.jsonl"])


def test_the_e1_spec_names_the_oof27_adapters_and_the_planned_targets():
    spec = g.load_spec(E1)
    assert spec["adapters"]["f0"]["local"].endswith("l4_inputs/f0_e3_bf16.tar")
    assert spec["adapters"]["f0"]["sha256"].startswith("81848e1822b217a4")
    assert spec["adapters"]["f1"]["sha256"].startswith("13b8a90a304f6db0")
    assert spec["adapters"]["f2"]["sha256"].startswith("a6bf0c71a2179e2c")
    for k, step in enumerate(spec["steps"]):
        args = step["args"]
        assert step["module"] == "big.tiles27" and args[:3] == ["run", "--fold", str(k)]
        assert args[args.index("--adapter") + 1] == f"/work/adapters/f{k}" and step["timeout_sec"] <= spec["deadline_sec"]


def test_scripts_parse_and_carry_the_safety_fixes():
    for name in ("sandbox_batch27.sh", "hf_sandbox_batch27.sh"):
        assert subprocess.run(["bash", "-n", str(REPO / "big" / name)]).returncode == 0
    launcher = (REPO / "big" / "hf_sandbox_batch27.sh").read_text(encoding="utf-8")
    assert 'is not empty: use a new TAG' in launcher                         # a stale out/DONE cannot end a new job
    assert "for i in 1 2 3" in launcher and 'rm -f "$ID_FILE"' in launcher   # kill retried, id kept until the check
    assert 'jobs list --label "$LABEL" --format json' in launcher
    assert "trap 'note \"up failed after create: killing\"" in launcher and "start_timeout=1200" in launcher
    assert launcher.index('if check; then rm -f "$ID_FILE"') > 0
    assert 'hfx() { timeout -k 10 "$T_CALL" "$HF" "$@"; }' in launcher and 'timeout -k 10 "$T_COPY" "$HF" sandbox cp' in launcher
    pull = launcher[launcher.index("pull() {"):launcher.index("check() {")]
    assert all("timeout" in line for line in pull.splitlines() if '"$HF" sandbox' in line)   # pull/put calls have limits
    assert "split -b 64m" in launcher and "for i in 1 2 3 4" in launcher and "sha256 differs after the join" in launcher
    assert launcher.count("put ") >= 5 and '"$HF" sandbox cp "$LOCAL/data.tar"' not in launcher   # every upload in parts
    inner = (REPO / "big" / "sandbox_batch27.sh").read_text(encoding="utf-8")
    assert "trap on_exit EXIT" in inner and "timeout $(( DEADLINE + 600 ))" in inner
    assert "python -m big.gpu_batch27 run" in inner
