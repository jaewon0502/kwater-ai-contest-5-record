"""One GPU job, a list of measurement steps, in the organiser's scoring image (HF sandbox l4x1; branch big-tiles).

The planner bundles the GPU work of several lines into one or two HF jobs (12/01). A spec (JSON, e.g.
big/specs/gpu_batch27_e1.json) lists what the job needs and the steps it runs; big/hf_sandbox_batch27.sh uploads it
and big/sandbox_batch27.sh runs `python -m big.gpu_batch27 run` inside the sandbox after the common setup (the
oof27 one: wheelhouse, pinned 4.00bpw model, offline install, gcc, adapters cast to bf16). Adding a measurement arm
(another prompt on the same photos, a settings bundle's timing) is adding a step to the spec.

    {"name": "e1_tiles", "usd_per_hour": 0.80, "deadline_sec": 8400,
     "inputs":   {"targets_e1.json": {"local": "dist/tiles27/targets.json", "sha256": "..."}},
     "adapters": {"f0": {"local": "../06_코드_big/dist/l4_inputs/f0_e3_bf16.tar", "sha256": "..."}},
     "photos":   {"from_targets": ["targets_e1.json"], "k3_folds": [1, 2], "val_folders": ["bench200"]},
     "steps": [
        {"name": "e1_f0", "timeout_sec": 3000, "module": "big.tiles27", "args": ["run", "--fold", "0", ...]},
        {"name": "promptB_f0", "timeout_sec": 1500,
         "exl3_val": {"adapter": "f0", "fold": 0, "max_new_tokens": "header", "batch_size": 50,
                      "prompt_file": "prompts/....txt", "lora_count": false,
                      "wrapper_args": ["--triton-cache-tar", "/work/inputs/triton_cache.tar"],
                      "args": ["--max-pixels", "1048576", "--allow-prompt-mismatch"], "env": {"KW_...": "..."}}}]}

Inside the sandbox: /work/inputs/<name> (inputs and spec.json), /work/adapters/<tag>/ (bf16), /work/sub/model,
/work/kw_data/val (the photos the spec asked for), /work/out/<step>/ (each step's output). Every step: its own time
limit, the job's deadline (steps not started by then are skipped), a line in /work/out/steps_batch.jsonl with
rc, seconds and USD at the spec's rate, STEP_OK when it succeeded (a restart skips it), and a copy of the GEMM pick
file as it stood after the step (the oof27 runs' picks were not recorded). A failed step does not stop the next.

Subcommands:
    verify  (Mac)      every input and adapter is there with its sha256
    pack    (Mac)      the data tar: val/idmap.csv, the photos the targets files name (and their controls), every
                       photo of the 3-fold folds listed (k3_folds, with val/all/truth.jsonl, which big.exl3_val --fold
                       reads), any val folders listed, kwater-baseline/assets/laws.jsonl
    run     (sandbox)  the steps
"""
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path("/work")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_spec(path):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    names = [s.get("name") for s in spec.get("steps", [])]
    if not names or len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise ValueError("spec: steps need distinct non-empty names")
    for step in spec["steps"]:
        if ("module" in step) == ("exl3_val" in step):
            raise ValueError(f"spec step {step['name']}: give exactly one of module / exl3_val")
    return spec


def verify(spec, root=REPO):
    """Problems (empty when every input and adapter file exists with the sha256 the spec records)."""
    problems = []
    for kind in ("inputs", "adapters"):
        for name, entry in spec.get(kind, {}).items():
            path = (Path(root) / entry["local"]).resolve()
            if not path.is_file():
                problems.append(f"{kind} {name}: {entry['local']} is missing")
            elif sha256(path) != entry.get("sha256"):
                problems.append(f"{kind} {name}: sha256 differs from the spec")
    return problems


FOLDS_FILE = "splits/folds_v1_k3_seed42.json"


def read_idmap(data_dir):
    import csv
    with open(Path(data_dir) / "val" / "idmap.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def k3_fold_ids(folds, data_dir, root=REPO):
    """Image ids of the photos in the given folds of the 3-fold split (by sample id, through val/idmap.csv)."""
    fold_of = json.loads((Path(root) / FOLDS_FILE).read_text(encoding="utf-8"))["fold_of"]
    wanted = {int(k) for k in folds}
    return {r["image_id"] for r in read_idmap(data_dir) if fold_of.get(r["sample_id"]) in wanted}


def photo_ids(spec, root=REPO, data_dir=None):
    """Image ids the steps need: every target and control of the targets files the spec names, and (with data_dir)
    every photo of the k3_folds listed."""
    ids = set()
    photos = spec.get("photos", {})
    for name in photos.get("from_targets", []):
        data = json.loads((Path(root) / spec["inputs"][name]["local"]).read_text(encoding="utf-8"))
        for fold in data["folds"].values():
            ids.update(t["image_id"] for t in fold["targets"])
            ids.update(fold.get("control_image_ids", []))
    if photos.get("k3_folds"):
        if data_dir is None:
            raise ValueError("k3_folds needs the data folder (val/idmap.csv)")
        ids |= k3_fold_ids(photos["k3_folds"], data_dir, root)
    return ids


def pack(spec, data_dir, raw_dir, out_tar, root=REPO):
    """The data tar (paths as /work/kw_data expects). Returns {"photos", "bytes", "missing"}. Every photo goes in at
    val/fold<idmap fold>/images/<id>.jpg, the one path kw.infer_val.fold_input reads (a bench200 copy of the same
    photo is not that path); listed val folders go in whole as well."""
    data_dir, raw_dir = Path(data_dir), Path(raw_dir)
    ids = photo_ids(spec, root, data_dir)
    fold_of = {r["image_id"]: r["fold"] for r in read_idmap(data_dir)}
    found = {}
    for image_id in ids:
        path = data_dir / "val" / f"fold{fold_of.get(image_id)}" / "images" / f"{image_id}.jpg"
        if path.is_file():
            found[image_id] = path
    missing = sorted(ids - set(found))
    with tarfile.open(out_tar, "w") as tar:
        tar.add(data_dir / "val" / "idmap.csv", arcname="val/idmap.csv")
        if spec.get("photos", {}).get("k3_folds"):
            tar.add(data_dir / "val" / "all" / "truth.jsonl", arcname="val/all/truth.jsonl")
        for image_id in sorted(found):
            path = found[image_id]
            tar.add(path, arcname=str(path.relative_to(data_dir)))
        for folder in spec.get("photos", {}).get("val_folders", []):
            tar.add(data_dir / "val" / folder, arcname=f"val/{folder}")
        tar.add(raw_dir / "kwater-baseline" / "assets" / "laws.jsonl", arcname="kwater-baseline/assets/laws.jsonl")
    return {"photos": len(found), "bytes": Path(out_tar).stat().st_size, "missing": len(missing)}


def exl3_val_argv(step, work=WORK):
    """big.exl3_val arguments of an "exl3_val" step: the oof27 shape (concurrency 16, LoRA counts, batch 50) on a fold of
    the uploaded photos or an input folder. "lora_count": false leaves the counting out (probe21's shape),
    "wrapper_args" go to big.exl3_val before "--" (e.g. --triton-cache-tar), "args" to kw.infer_val after the rest."""
    e = step["exl3_val"]
    adapter, model = work / "adapters" / e["adapter"], work / "sub" / "model"
    out = work / "out" / step["name"]
    argv = ["--exl3-model", str(model), "--exl3-adapter", str(adapter), "--concurrency", str(e.get("concurrency", 16))]
    argv += ["--lora-count"] if e.get("lora_count", True) else []
    argv += [str(a) for a in e.get("wrapper_args", [])] + ["--"]
    if "fold" in e:
        argv += ["--folds-file", FOLDS_FILE, "--fold", str(e["fold"])]
    else:
        argv += ["--input-dir", e["input_dir"], "--no-score"]
    argv += ["--max-new-tokens", str(e.get("max_new_tokens", "header")), "--batch-size", str(e.get("batch_size", 50))]
    if e.get("prompt_file"):
        argv += ["--prompt-file", e["prompt_file"], "--allow-prompt-mismatch"]
    if e.get("config"):
        config = work / "out" / f"{step['name']}.config.json"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps(e["config"]), encoding="utf-8")
        argv += ["--config", str(config)]
    return argv + ["--adapter", str(adapter), "--model", str(model), "--out", str(out)] + [str(a) for a in e.get("args", [])]


def step_command(step, work=WORK):
    if "module" in step:
        return [sys.executable, "-m", step["module"], *step.get("args", [])], dict(step.get("env", {}))
    return [sys.executable, "-m", "big.exl3_val", *exl3_val_argv(step, work)], dict(step["exl3_val"].get("env", {}))


def kill_session(sid):
    """Kill every process of session `sid` (a step started with start_new_session: its children keep the session even
    when they make their own process group, as coreutils timeout does), then the group. Never raises."""
    proc = Path("/proc")
    if proc.is_dir():
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                if int(fields[3]) == sid:            # stat field 6: session id
                    os.kill(int(entry.name), signal.SIGKILL)
            except (OSError, ValueError, IndexError):
                pass
    try:
        os.killpg(sid, signal.SIGKILL)
    except OSError:
        pass


def subprocess_runner(command, env, timeout, log_path):
    """Run one step in its own session; returns its exit code or "timeout" (then the whole session is killed, so a
    main.py a step started cannot keep the GPU into the next step)."""
    full = dict(os.environ)
    full.update({k: str(v) for k, v in env.items()})
    with open(log_path, "w", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=str(REPO), env=full, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            return child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_session(child.pid)
            child.wait()
            return "timeout"


def tune_file(step=None):
    """The GEMM pick file a step used, or None when the step keeps its own record (time_arms27 runs main.py with its
    own HOME and copies its file into its folder). A step that sets KW_EXL3_TUNE_CACHE works on exl3gen's copy under
    TMPDIR (prepare_tune_cache); every other step on exllamav3's default under this process's HOME."""
    env = dict(step.get("env", {}) if step and "module" in step else (step or {}).get("exl3_val", {}).get("env", {}))
    if step and step.get("module") == "big.time_arms27":
        return None
    if env.get("KW_EXL3_TUNE_CACHE"):
        tmp = env.get("TMPDIR") or os.environ.get("TMPDIR") or "/tmp"
        return Path(tmp) / "kw_cache" / "exl3_tune" / "coop_autotune_v1.bin"
    override = os.environ.get("EXLLAMAV3_TUNE_CACHE")
    if override:
        return Path(override) / "coop_autotune_v1.bin" if Path(override).is_dir() else Path(override)
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "exllamav3" / "autotune" / "coop_autotune_v1.bin"


def run(spec, out_dir, runner=subprocess_runner, clock=time.time, work=WORK):
    """Run the steps in order. Returns the per-step records (also appended to <out>/steps_batch.jsonl)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = clock()
    rate = float(spec.get("usd_per_hour", 0.80))
    deadline = float(spec.get("deadline_sec", 8400))
    records = []
    for step in spec["steps"]:
        name = step["name"]
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        record = {"step": name, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if (folder / "STEP_OK").is_file():
            record.update(rc="done", seconds=0, usd=0.0)
        elif clock() - started > deadline:
            record.update(rc="skipped: deadline", seconds=0, usd=0.0)
        else:
            left = deadline - (clock() - started)
            timeout = min(float(step.get("timeout_sec", deadline)), max(1.0, left))
            command, env = step_command(step, work)
            t0 = clock()
            rc = runner(command, env, timeout, folder / "step.log")
            seconds = round(clock() - t0, 1)
            record.update(rc=rc, seconds=seconds, usd=round(seconds / 3600 * rate, 4), timeout_sec=round(timeout))
            if rc == 0:
                (folder / "STEP_OK").write_text("ok\n", encoding="utf-8")
            picks = tune_file(step)
            if picks is not None and picks.is_file():
                shutil.copyfile(picks, folder / "coop_autotune_v1.bin")
        records.append(record)
        with open(out / "steps_batch.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    total = round(sum(r["seconds"] for r in records), 1)
    (out / "batch.json").write_text(json.dumps({"name": spec.get("name"), "steps": records, "seconds": total,
                                                "usd": round(total / 3600 * rate, 4), "usd_per_hour": rate},
                                               indent=1) + "\n", encoding="utf-8")
    return records


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--spec", type=Path, required=True)
    k = sub.add_parser("pack")
    k.add_argument("--spec", type=Path, required=True)
    k.add_argument("--data-dir", type=Path, required=True)
    k.add_argument("--raw-dir", type=Path, required=True)
    k.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--spec", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    spec = load_spec(args.spec)
    if args.cmd == "verify":
        problems = verify(spec)
        print(json.dumps({"problems": problems}, ensure_ascii=False))
        return 1 if problems else 0
    if args.cmd == "pack":
        result = pack(spec, args.data_dir, args.raw_dir, args.out)
        print(json.dumps(result))
        return 1 if result["missing"] else 0
    records = run(spec, args.out)
    print(json.dumps({"steps": len(records), "failed": [r["step"] for r in records if r["rc"] not in (0, "done")]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
