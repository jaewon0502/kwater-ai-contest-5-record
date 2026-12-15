"""D1 measurement harness: run the organiser baseline unchanged and turn the run into numbers.

    .venv/bin/python -m kw.bench_baseline --baseline-dir DIR --input-dir data/val/bench200 \
        --truth data/val/bench200/truth.jsonl --out-dir RUN [--label L4] [--capture] \
        [--units-before X --units-after Y]

What it does, in order:
  1. plain pass    `python main.py --input-dir IN --output-dir RUN/plain/output` as a subprocess with
                   DIR as the working directory. Nothing in DIR is edited or written (bytecode caching
                   is off for the child, and a size/mtime listing of DIR is compared before and after).
                   Measured: wall time from process start to exit (so model load is included), the
                   baseline's own "infer n/N t s" lines with the harness clock next to each, peak GPU
                   memory from nvidia-smi sampled in a thread (null when there is no nvidia-smi).
  2. capture pass  (--capture) the same run through kw.bench_capture, which also writes every raw
                   model text to RUN/raw/raw.jsonl. Those texts then go through kw.rt.postprocess
                   (RUN/post/output), so the cost of the baseline's all-or-nothing parsing is a number.
  3. evaluation    kw.formatcheck and kw.scoring on every submission produced.
  4. report        RUN/report.json, RUN/report.md (Korean), one line in the experiment log.

Parse failures are counted twice, independently: from the baseline's own line
"valid model outputs a/b" (failed = b - a) and from the output file (lines that are
no_visible_hazard with scene_evidence exactly SENTINEL, the text main.py writes when it has no
parsed output for a photo). The second count can only exceed the first if the model itself wrote
that sentence as its scene note.

Reference numbers (report["reference"]): the organiser states about 15 minutes for the Public 200
photos; the plan (03_계획/실행계획_9일.md section 4) acts when the L4 run takes more than 20 minutes;
the server limits are 30 minutes (Public, 200 photos) and 60 minutes (Private, 300 photos) including
package installation, which is NOT part of this measurement.

Reading the score: the public adapter was trained on these photos (and on 26 more that are not in
the released data), so the local score here is inflated and is not an estimate of the leaderboard.

After the run: the compute-unit balance can only be read once the run is over, so
    ... --report-only --units-before X --units-after Y [--units-elapsed-min M]
rewrites the report from the files in RUN without running anything and appends a second log line
that names the first one in `supersedes`.

--resume keeps a pass that already finished in RUN (a dropped Colab session costs one pass, not two).

Dry runs without a GPU use the test double in tests/fixtures/fake_baseline as DIR and, when no
validation input is at hand, a synthetic one (no real photo, no label text):
    .venv/bin/python -m kw.bench_baseline --make-demo-input DIR [--demo-n 24]
Exit code: 0 the baseline ran and the report was written (also when the format check fails: that is
a finding and is printed), 1 the baseline failed or timed out (the report holds what was measured),
2 usage or input error.
Dev-only (not shipped).
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

from kw import explog, formatcheck, kitcheck, paths, scoring
from kw.rt import postprocess
from kw.rt.codes import MAJOR_CODES
from kw.rt.config import RuntimeConfig
from kw.rt.laws import LawIndex
from kw.rt.risk import build_risk_level

SCHEMA = "kw.bench_baseline/1"
SENTINEL = "사진에서 확인되는 위험이 없습니다."     # main.py convert(): scene_evidence of a photo without parsed output
REFERENCE_SEC = 900        # organiser: about 15 minutes for the Public 200 photos
REFERENCE_N = 200
PLAN_LIMIT_SEC = 1200      # plan section 4, D1: more than 20 minutes on an L4 triggers the speed-ups
PUBLIC_LIMIT_SEC = 1800    # rules: install + run, Public
PRIVATE_LIMIT_SEC = 3600   # rules: install + run, Private
PRIVATE_N = 300
SCORING_TORCH = "2.11.0+cu128"
SCORING_PYTHON = "3.12"
# Environment variables the baseline reads. They are passed on only when given with --env, so a
# variable left over in the shell cannot silently change what "the baseline unchanged" means.
BASELINE_ENV_KEYS = ("KW_BATCH", "KW_GPU_GUARD")
IDENTITY_FILES = ("main.py", "submission.py", "risk_schema.py", "label_schema.py", "scripts/common.py",
                  "scripts/rag.py", "system_prompt.txt", "requirements.lock", "adapter/adapter_config.json",
                  "adapter/adapter_model.safetensors", "base_model/config.json")
PASSES = ("plain", "capture")
OWNED = ("plain", "capture", "raw", "post", "report.json", "report.md")   # what --overwrite may delete in RUN

PROGRESS_RE = re.compile(r"^infer (\d+)/(\d+) (\d+(?:\.\d+)?)s\s*$")
VALID_RE = re.compile(r"^valid model outputs (\d+)/(\d+)\s*$")

PROBE = r"""
import importlib.metadata as md, json, platform, sys
out = {"python": sys.version.split()[0], "platform": platform.platform(), "packages": {}}
for name in ("torch", "torchvision", "transformers", "peft", "accelerate", "tokenizers", "huggingface-hub",
             "numpy", "pillow", "safetensors", "jsonschema"):
    try:
        out["packages"][name] = md.version(name)
    except md.PackageNotFoundError:
        out["packages"][name] = None
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda_available"] = bool(torch.cuda.is_available())
    out["cuda"] = torch.version.cuda
    if out["cuda_available"]:
        out["gpu"] = torch.cuda.get_device_name(0)
        out["gpu_total_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2)
        out["gpu_count"] = torch.cuda.device_count()
        out["bf16"] = bool(torch.cuda.is_bf16_supported())
except Exception as exc:
    out["torch_error"] = type(exc).__name__
print(json.dumps(out))
"""


class HarnessError(Exception):
    """A usage or input problem: nothing was measured."""


# ----------------------------------------------------------------------------- small helpers

def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _round(value, digits=3):
    return None if value is None else round(float(value), digits)


def tree_signature(root):
    """{relative path: [size, mtime_ns]} for every entry under root (directories: [-1, 0]).

    A listing, not a content hash: the base model is 8 GB. It is enough to show that the run added,
    removed or rewrote nothing.
    """
    root = Path(root)
    entries = {}
    for folder, dirs, files in os.walk(root):
        dirs.sort()
        for name in dirs:
            entries[str((Path(folder) / name).relative_to(root))] = [-1, 0]
        for name in sorted(files):
            path = Path(folder) / name
            st = os.lstat(path)
            entries[str(path.relative_to(root))] = [st.st_size, st.st_mtime_ns]
    return entries


def signature_diff(before, after):
    """Sorted relative paths that were added, removed or changed between two tree_signature() results."""
    return sorted(key for key in set(before) | set(after) if before.get(key) != after.get(key))


def baseline_identity(baseline_dir):
    """sha256 of the files that decide what was measured (the 8 GB base weights are left out)."""
    out = {}
    for name in IDENTITY_FILES:
        path = Path(baseline_dir) / name
        if path.is_file():
            out[name] = _sha256(path)
    return out


def input_identity(input_dir, truth_path):
    out = {"manifest_sha256": _sha256(Path(input_dir) / "manifest.jsonl")}
    if truth_path is not None:
        out["truth_sha256"] = _sha256(truth_path)
    info = Path(input_dir).parent / "build_info.json"       # written by kw.evalinput next to the folds
    if info.is_file():
        try:
            built = _read_json(info)
            out["evalinput_digest"] = built.get("digest")
            out["evalinput_encoder"] = built.get("encoder")
        except ValueError:
            pass
    return out


def probe_environment(python):
    """Versions and GPU as the interpreter that runs the baseline sees them."""
    try:
        done = subprocess.run([python, "-c", PROBE], capture_output=True, text=True, timeout=300)
        env = json.loads(done.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        return {"error": type(exc).__name__}
    torch_version = env.get("torch")
    env["scoring_torch"] = SCORING_TORCH
    env["torch_matches_scoring_image"] = torch_version == SCORING_TORCH
    env["python_matches_scoring_image"] = str(env.get("python", "")).startswith(SCORING_PYTHON + ".")
    return env


def bundle_commit():
    """Commit of the code bundle on Colab (the bundle has no .git; tools/make_code_bundle.sh writes this file)."""
    path = paths.REPO / "BUNDLE_COMMIT"
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


# ----------------------------------------------------------------------------- GPU memory

class GpuSampler:
    """Polls nvidia-smi for the device's used memory while the baseline runs.

    Device-level memory.used: the CUDA context plus everything torch has reserved, which is the
    quantity the 24 GB limit applies to. On Colab the runtime has the GPU to itself; whatever was in
    use before the run started is reported as before_mib.
    """

    QUERY = ("--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits")

    def __init__(self, interval=1.0, tool=None):
        self.tool = tool or shutil.which("nvidia-smi")
        self.interval = max(0.1, float(interval))
        self.samples = []            # (seconds since start, used MiB, utilisation %)
        self.total_mib = None
        self.before_mib = None
        self.n_errors = 0
        self._stop = threading.Event()
        self._thread = None
        self._started = None

    def read(self):
        """(used MiB, total MiB, utilisation %) of the first GPU, or None."""
        if not self.tool:
            return None
        try:
            done = subprocess.run([self.tool, *self.QUERY], capture_output=True, text=True, timeout=10)
            first = done.stdout.strip().splitlines()[0]
            used, total, util = (part.strip() for part in first.split(",")[:3])
            return int(float(used)), int(float(total)), (int(float(util)) if util.replace(".", "", 1).isdigit() else None)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            self.n_errors += 1
            return None

    def _loop(self):
        while True:
            reading = self.read()
            if reading is not None:
                self.samples.append((round(time.perf_counter() - self._started, 2), reading[0], reading[2]))
                self.total_mib = reading[1]
            if self._stop.wait(self.interval):
                return

    def start(self):
        if not self.tool:
            return
        reading = self.read()
        if reading is not None:
            self.before_mib, self.total_mib = reading[0], reading[1]
        self._started = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, name="gpu-sampler", daemon=True)
        self._thread.start()

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=30)
        if not self.tool:
            return {"available": False, "reason": "nvidia-smi 가 없습니다", "peak_mib": None}
        used = [sample[1] for sample in self.samples]
        utils = [sample[2] for sample in self.samples if sample[2] is not None]
        peak = max(used) if used else None
        return {
            "available": bool(used),
            "reason": "" if used else "nvidia-smi 에서 값을 읽지 못했습니다",
            "peak_mib": peak,
            "peak_gib": _round(peak / 1024, 2) if peak is not None else None,
            "before_mib": self.before_mib,
            "total_mib": self.total_mib,
            "peak_share_of_total": _round(peak / self.total_mib, 4) if peak is not None and self.total_mib else None,
            "mean_utilisation_pct": _round(statistics.fmean(utils), 1) if utils else None,
            "n_samples": len(used),
            "n_errors": self.n_errors,
            "interval_sec": self.interval,
        }

    def write_csv(self, path):
        if not self.samples:
            return
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["seconds", "used_mib", "utilisation_pct"])
            writer.writerows(self.samples)


# ----------------------------------------------------------------------------- running a pass

def child_environment(extra):
    """(environment for the baseline process, baseline variables that were dropped from the shell's)."""
    env = dict(os.environ)
    dropped = {key: env.pop(key) for key in BASELINE_ENV_KEYS if key in env}
    env["PYTHONDONTWRITEBYTECODE"] = "1"     # no __pycache__ inside the baseline folder
    env["PYTHONUNBUFFERED"] = "1"            # progress lines arrive when they are printed
    env.update(extra)
    return env, dropped


def run_pass(name, command, cwd, env, pass_dir, timeout_sec, gpu_interval, echo=True):
    """Run one baseline process to the end and return the raw measurements (also saved as run.json)."""
    pass_dir = Path(pass_dir)
    if pass_dir.exists():
        shutil.rmtree(pass_dir)
    pass_dir.mkdir(parents=True)
    progress, valid_outputs = [], None
    sampler = GpuSampler(gpu_interval)
    timed_out = threading.Event()
    stdout_log = open(pass_dir / "stdout.log", "w", encoding="utf-8")
    stderr_log = open(pass_dir / "stderr.log", "w", encoding="utf-8")
    sampler.start()
    started = time.perf_counter()
    proc = subprocess.Popen(command, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=stderr_log,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)

    def kill():
        timed_out.set()
        proc.kill()

    timer = threading.Timer(timeout_sec, kill) if timeout_sec and timeout_sec > 0 else None
    if timer is not None:
        timer.daemon = True
        timer.start()
    try:
        for line in proc.stdout:
            now = time.perf_counter() - started
            stdout_log.write(line)
            stdout_log.flush()
            text = line.rstrip("\r\n")
            match = PROGRESS_RE.match(text)
            if match:
                progress.append({"wall_sec": round(now, 3), "done": int(match.group(1)),
                                 "total": int(match.group(2)), "elapsed_sec": float(match.group(3))})
            match = VALID_RE.match(text)
            if match:
                valid_outputs = {"valid": int(match.group(1)), "total": int(match.group(2))}
            if echo:
                print(f"[{name}] {text}", flush=True)
        returncode = proc.wait()
    finally:
        if proc.poll() is None:            # interrupted from the keyboard: do not leave the model running
            proc.kill()
            proc.wait()
        wall = time.perf_counter() - started
        if timer is not None:
            timer.cancel()
        gpu = sampler.stop()
        sampler.write_csv(pass_dir / "gpu_samples.csv")
        stdout_log.close()
        stderr_log.close()
    run = {
        "name": name,
        "command": [str(part) for part in command],
        "cwd": str(cwd),
        "returncode": returncode,
        "timed_out": timed_out.is_set(),
        "timeout_sec": timeout_sec,
        "wall_sec": round(wall, 3),
        "progress": progress,
        "valid_outputs": valid_outputs,
        "gpu": gpu,
        "has_submission": (pass_dir / "output" / "submission.jsonl").is_file(),
    }
    _write_json(pass_dir / "run.json", run)
    return run


def pass_finished(pass_dir):
    """The saved run of a pass that ended normally and left a submission, else None."""
    path = Path(pass_dir) / "run.json"
    if not path.is_file():
        return None
    try:
        run = _read_json(path)
    except ValueError:
        return None
    if run.get("returncode") == 0 and (Path(pass_dir) / "output" / "submission.jsonl").is_file():
        return run
    return None


# ----------------------------------------------------------------------------- analysis

def analyse_timing(run, n_photos):
    """Wall time split into load / generate / tail, per-batch times and per-photo times."""
    wall = run["wall_sec"]
    progress = run.get("progress") or []
    ended_normally = run.get("returncode") == 0 and not run.get("timed_out")
    out = {
        "wall_sec": _round(wall),
        "wall_min": _round(wall / 60, 2),
        "n_photos": n_photos,
        "per_photo_sec": _round(wall / n_photos, 4) if n_photos else None,
        "n_progress_lines": len(progress),
        # Every photo went through: the process ended normally and its last progress line, if it
        # printed any (a changed baseline might not), says N/N.
        "complete": ended_normally and (not progress or progress[-1]["done"] == progress[-1]["total"] == n_photos),
        "load_sec": None, "generate_sec": None, "tail_sec": None,
        "generate_per_photo_sec": None, "steady_per_photo_sec": None,
        "photos_done": progress[-1]["done"] if progress else None,
        "batches": [], "batch_sec": None,
    }
    if not progress:
        return out
    # The baseline starts its own clock after the model is loaded, so (harness clock - its clock) at a
    # progress line is the time from process start to the first batch: interpreter, imports, model load.
    load = max(0.0, statistics.median(p["wall_sec"] - p["elapsed_sec"] for p in progress))
    generate = progress[-1]["elapsed_sec"]
    tail = max(0.0, wall - progress[-1]["wall_sec"])       # law retrieval, writing the file, exit
    done = progress[-1]["done"]
    batches, previous_done, previous_elapsed = [], 0, 0.0
    for index, p in enumerate(progress):
        batches.append({"index": index, "n_photos": p["done"] - previous_done, "done": p["done"],
                        "sec": _round(p["elapsed_sec"] - previous_elapsed, 2), "elapsed_sec": p["elapsed_sec"]})
        previous_done, previous_elapsed = p["done"], p["elapsed_sec"]
    seconds = [b["sec"] for b in batches]
    out.update({
        "load_sec": _round(load),
        "generate_sec": _round(generate),
        "tail_sec": _round(tail),
        "generate_per_photo_sec": _round(generate / done, 4) if done else None,
        "batches": batches,
        "batch_sec": {"n": len(seconds), "first": seconds[0], "min": min(seconds), "median": _round(statistics.median(seconds), 2),
                      "max": max(seconds), "mean": _round(statistics.fmean(seconds), 2)},
    })
    if len(batches) > 1 and done > batches[0]["n_photos"]:
        # Without the first batch, which carries CUDA warm-up.
        out["steady_per_photo_sec"] = _round((generate - seconds[0]) / (done - batches[0]["n_photos"]), 4)
    return out


def project_wall(timing, n_target):
    """Wall time for n_target photos: load once, everything else in proportion. None if nothing was processed."""
    n_photos, wall = timing["n_photos"], timing["wall_sec"]
    if timing["complete"] and n_target == n_photos:
        return wall
    if timing["generate_sec"] is None or not timing["photos_done"]:
        return _round(wall * n_target / n_photos) if n_photos and timing["n_progress_lines"] == 0 else None
    per_photo = (timing["generate_sec"] + (timing["tail_sec"] if timing["complete"] else 0.0)) / timing["photos_done"]
    return _round(timing["load_sec"] + per_photo * n_target)


def reference_numbers(timing, gpu):
    """The measured time against the organiser's reference, the plan's threshold and the server limits."""
    wall_200 = project_wall(timing, REFERENCE_N)
    wall_300 = project_wall(timing, PRIVATE_N)
    measured = timing["complete"] and timing["n_photos"] == REFERENCE_N
    return {
        "public200_wall_sec": wall_200,
        "public200_is_measured": measured,        # False: scaled from a different photo count or an unfinished run
        "organiser_reference_sec": REFERENCE_SEC,
        "ratio_to_reference": _round(wall_200 / REFERENCE_SEC, 4) if wall_200 is not None else None,
        "plan_limit_sec": PLAN_LIMIT_SEC,
        "over_plan_limit": None if wall_200 is None else wall_200 > PLAN_LIMIT_SEC,
        "public_limit_sec": PUBLIC_LIMIT_SEC,
        "share_of_public_limit": _round(wall_200 / PUBLIC_LIMIT_SEC, 4) if wall_200 is not None else None,
        "private300_projected_sec": wall_300,
        "private_limit_sec": PRIVATE_LIMIT_SEC,
        "share_of_private_limit": _round(wall_300 / PRIVATE_LIMIT_SEC, 4) if wall_300 is not None else None,
        "install_time_included": False,
        "gpu_peak_mib": gpu.get("peak_mib") if gpu else None,
        "gpu_total_mib": gpu.get("total_mib") if gpu else None,
    }


def read_submission(path):
    """{image_id: object} of the lines that are JSON objects with an image_id (first line per id wins)."""
    lines = {}
    try:
        text = Path(path).read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return lines
    for row in text.split("\n"):
        try:
            obj = json.loads(row)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("image_id"), str):
            lines.setdefault(obj["image_id"], obj)
    return lines


def is_sentinel(line):
    return (isinstance(line, dict) and line.get("status") == "no_visible_hazard"
            and line.get("scene_evidence") == SENTINEL)


def parse_failures(run, lines, ids, truth):
    """Parse failures by both methods, and what the failed photos were worth according to the truth."""
    stdout = run.get("valid_outputs")
    from_stdout = None
    if stdout is not None:
        from_stdout = {"valid": stdout["valid"], "total": stdout["total"], "failed": stdout["total"] - stdout["valid"]}
    sentinel_ids = [image_id for image_id in ids if is_sentinel(lines.get(image_id))]
    out = {
        "from_stdout": from_stdout,
        "from_sentinel": {"count": len(sentinel_ids), "total": len(ids), "ids": sentinel_ids},
        "methods_agree": None if from_stdout is None else from_stdout["failed"] == len(sentinel_ids),
        "rate": _round((from_stdout["failed"] / from_stdout["total"]) if from_stdout and from_stdout["total"]
                       else (len(sentinel_ids) / len(ids) if ids else None), 4),
    }
    if truth is not None:
        lost = Counter(code for image_id in sentinel_ids for code in truth[image_id]["hazards"])
        out["sentinel_photos_with_true_hazard"] = sum(1 for image_id in sentinel_ids if truth[image_id]["hazards"])
        out["true_codes_lost"] = dict(sorted(lost.items()))
    return out


def evaluate(input_dir, output_dir, truth_path, ids, laws_path, codes, dest):
    """Format check and score of one output folder. Writes formatcheck.json, score.json and score.md to dest."""
    dest = Path(dest)
    result = {"format": None, "score": None}
    try:
        report = formatcheck.check(input_dir, output_dir, codes=codes, laws_path=laws_path)
        _write_json(dest / "formatcheck.json", report.to_dict())
        result["format"] = {
            "ok": report.ok,
            "verdict": f"{max(report.kit.valid, 0)}/{report.kit.total}",
            "kit_valid": report.kit.valid,
            "kit_total": report.kit.total,
            "all_valid": report.kit.all_valid,
            "file_error": report.file_error,
            "n_extra_errors": len(report.extra_errors),
            "n_warnings": len(report.warnings),
            "extra_error_kinds": dict(sorted(Counter(issue.kind for issue in report.extra_errors).items())),
            "warning_kinds": dict(sorted(Counter(issue.kind for issue in report.warnings).items())),
            "codes_allowed": codes,
        }
    except (OSError, ValueError, KeyError) as exc:
        result["format"] = {"ok": False, "verdict": "점검 실패", "error": f"{type(exc).__name__}: {exc}"}
    if truth_path is None:
        return result
    try:
        report = scoring.score([Path(output_dir) / "submission.jsonl"], truth_path, manifest_ids=ids)
        _write_json(dest / "score.json", report)
        (dest / "score.md").write_text(scoring.format_markdown(report), encoding="utf-8")
        result["score"] = {
            "rule_score": _round(report["rule_score"], 4),
            "major8_score": _round(report["major8_score"], 4),
            "rule_macro_f1": _round(report["rule_macro_f1"], 6),
            "n_rule_codes": len(report["rule_codes"]),
            "n_images": report["n_images"],
            "n_valid": report["n_valid"],
            "n_invalid": report["n_invalid"],
            "n_missing": report["n_missing"],
            "n_exact_match": report["n_exact_match"],
            "exact_match": _round(report["exact_match"], 4),
            "status_confusion": report["status_confusion"],
            "per_code": {code: {"f1": _round(row["f1"], 4), "tp": row["tp"], "fp": row["fp"], "fn": row["fn"],
                                "support": row["support"], "predicted": row["predicted"]}
                         for code, row in report["per_code"].items()},
            "risk_agreement": report["risk_agreement"],
            "inflated": True,
        }
    except (scoring.ScoringInputError, OSError) as exc:
        result["score"] = {"error": str(exc)}
    return result


def read_raw(path):
    """Captured lines of RUN/raw/raw.jsonl -> (records in file order, {image_id: raw text})."""
    records, raw_by_id = [], {}
    for row in Path(path).read_text(encoding="utf-8").split("\n"):     # not splitlines(): model text may hold U+2028
        try:
            record = json.loads(row)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        records.append(record)
        if isinstance(record.get("image_id"), str):
            raw_by_id.setdefault(record["image_id"], record.get("raw"))
    return records, raw_by_id


def _score_delta(after, before, key):
    try:
        return _round(after[key] - before[key], 4)
    except (KeyError, TypeError):
        return None


def capture_report(run_dir, input_dir, truth_path, ids, truth, laws_path, codes, plain_lines):
    """Everything derived from the capture pass: raw texts, the post-processed variant and the gain."""
    run_dir = Path(run_dir)
    run = _read_json(run_dir / "capture" / "run.json")
    raw_path = run_dir / "raw" / "raw.jsonl"
    out = {"returncode": run["returncode"], "timed_out": run["timed_out"], "timing": analyse_timing(run, len(ids)),
           "gpu": run["gpu"], "raw": None, "baseline": None, "postprocess": None, "gain": None,
           "submission_identical_to_plain": None, "n_lines_differ_from_plain": None}
    capture_out = run_dir / "capture" / "output"
    lines = read_submission(capture_out / "submission.jsonl")
    if lines:
        out["baseline"] = evaluate(input_dir, capture_out, truth_path, ids, laws_path, codes, run_dir / "capture")
        out["baseline"]["parse_failures"] = parse_failures(run, lines, ids, truth)
        if plain_lines:
            differ = [i for i in ids if plain_lines.get(i) != lines.get(i)]
            out["n_lines_differ_from_plain"] = len(differ)
            out["submission_identical_to_plain"] = not differ
            out["ids_differ_from_plain"] = differ[:50]
    if not raw_path.is_file():
        return out
    records, raw_by_id = read_raw(raw_path)
    meta = {}
    try:
        meta = _read_json(raw_path.with_suffix(".meta.json"))
    except (OSError, ValueError):
        pass
    n_ok = sum(1 for record in records if record.get("baseline_ok") is True)
    out["raw"] = {
        "path": str(raw_path),
        "n_lines": len(records),
        "n_ids": len(raw_by_id),
        "n_manifest_ids_without_raw": sum(1 for image_id in ids if image_id not in raw_by_id),
        "order_matches_manifest": [record.get("image_id") for record in records] == list(ids),
        "n_baseline_ok": n_ok,
        "n_baseline_failed": len(records) - n_ok,
        "n_json_errors": sum(1 for record in records if record.get("baseline_parse_error") is not None),
        "n_schema_errors": sum(1 for record in records if record.get("baseline_schema_errors")),
        "agrees_with_stdout": (run.get("valid_outputs") or {}).get("valid") == n_ok if run.get("valid_outputs") else None,
        "complete": meta.get("complete"),
        "n_capture_errors": meta.get("n_capture_errors"),
        "torch_peak_gib": meta.get("torch_peak_gib"),
    }
    # The same texts through our post-processing: every usable hazard item is kept.
    laws = LawIndex.load(laws_path)
    post_lines, summary = postprocess.finalize(ids, raw_by_id, RuntimeConfig(), laws)
    post_out = run_dir / "post" / "output"
    if post_out.parent.exists():
        shutil.rmtree(post_out.parent)
    postprocess.write_submission(post_out, post_lines)
    _write_json(run_dir / "post" / "postprocess.json", summary)
    post = evaluate(input_dir, post_out, truth_path, ids, laws_path, codes, run_dir / "post")
    post["summary"] = {key: summary[key] for key in (
        "n_total", "n_hazard", "n_no_visible", "n_missing_output", "n_parse_failed", "n_salvaged",
        "n_fell_back_to_no_visible", "n_state_conflict", "n_items_kept", "n_items_dropped", "rare_codes_dropped",
        "n_clipped", "n_text_replaced", "n_selfcheck_failed", "n_internal_errors", "parse", "laws_source")}
    out["postprocess"] = post
    post_by_id = {line["image_id"]: line for line in post_lines}
    failed_ids = [record["image_id"] for record in records
                  if record.get("baseline_ok") is not True and isinstance(record.get("image_id"), str)]
    ok_ids = [record["image_id"] for record in records
              if record.get("baseline_ok") is True and isinstance(record.get("image_id"), str)]
    gain = {
        "n_baseline_failed": len(failed_ids),
        "recovered_as_hazard": sum(1 for i in failed_ids if post_by_id.get(i, {}).get("status") == "hazard"),
        # Photos the baseline parsed: the code set must not change, or the comparison measures something else.
        "n_code_sets_changed_among_baseline_ok": sum(
            1 for i in ok_ids if i in lines and i in post_by_id and set(lines[i]["hazards"]) != set(post_by_id[i]["hazards"])),
    }
    base_score, post_score = (out["baseline"] or {}).get("score"), post.get("score")
    if base_score and post_score and "error" not in base_score and "error" not in post_score:
        gain["rule_score_delta"] = _score_delta(post_score, base_score, "rule_score")
        gain["major8_score_delta"] = _score_delta(post_score, base_score, "major8_score")
        gain["tp_delta"] = {code: post_score["per_code"][code]["tp"] - base_score["per_code"][code]["tp"]
                            for code in post_score["per_code"]
                            if post_score["per_code"][code]["tp"] != base_score["per_code"][code]["tp"]}
        gain["fp_delta"] = {code: post_score["per_code"][code]["fp"] - base_score["per_code"][code]["fp"]
                            for code in post_score["per_code"]
                            if post_score["per_code"][code]["fp"] != base_score["per_code"][code]["fp"]}
        gain["recovered_with_a_true_code"] = sum(
            1 for i in failed_ids if set(post_by_id.get(i, {}).get("hazards", {})) & set(truth[i]["hazards"]))
    out["gain"] = gain
    return out


def compute_units(before, after, elapsed_min, harness_sec):
    """Units spent between two readings of the Colab balance, and the hourly rate they imply."""
    out = {"before": before, "after": after, "spent": None, "per_hour": None, "elapsed_min": None, "elapsed_basis": None}
    if before is None or after is None:
        return out
    out["spent"] = round(before - after, 3)
    minutes, basis = (elapsed_min, "argument") if elapsed_min else (harness_sec / 60 if harness_sec else None, "harness")
    if minutes and minutes > 0:
        out["elapsed_min"] = round(minutes, 2)
        out["elapsed_basis"] = basis        # "harness": only the harness's own run time, the readings span more
        out["per_hour"] = round(out["spent"] / (minutes / 60), 3)
    return out


# ----------------------------------------------------------------------------- report

def _fmt(value, pattern="{:.1f}", missing="측정 안 됨"):
    return missing if value is None else pattern.format(value)


def _minutes(seconds):
    return "측정 안 됨" if seconds is None else f"{seconds / 60:.1f}분 ({seconds:.0f}초)"


def _score_rows(score):
    rows = ["| 코드 | 정답 수 | 예측 수 | TP | FP | FN(놓침) | F1 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for code, row in score["per_code"].items():
        if row["f1"] is None:
            continue
        rows.append(f"| {code} | {row['support']} | {row['predicted']} | {row['tp']} | {row['fp']} | {row['fn']} | {row['f1']:.4f} |")
    return rows


def render_markdown(report):
    """The short Korean report. Every number comes from report.json."""
    plain, ref, env = report["plain"], report["reference"], report["environment"]
    timing, gpu, pf = plain["timing"], plain["gpu"] or {}, plain.get("parse_failures")
    out = [f"# D1 베이스라인 실측: {report['label']}", ""]
    gpu_name = env.get("gpu") or "GPU 없음"
    out += [f"측정 {report['measured_at_utc']} · {gpu_name} · torch {env.get('torch')} · 사진 {report['n_photos']}장 · "
            f"베이스라인 폴더 변경 {'없음' if report['baseline_dir_unchanged'] else '있음(아래 확인)'}", ""]
    if plain["returncode"] != 0 or plain["timed_out"]:
        why = "시간 상한으로 중단" if plain["timed_out"] else f"종료 코드 {plain['returncode']}"
        out += [f"**베이스라인이 끝까지 돌지 못했습니다 ({why}). 아래 숫자는 중단 전까지의 값입니다. "
                f"plain/stderr.log 를 보세요.**", ""]
    out += ["## 1. 시간과 메모리", "", "| 항목 | 값 |", "|---|---|"]
    out.append(f"| 전체 시간 (프로세스 시작~종료, 모델 로드 포함) | {_minutes(timing['wall_sec'])} |")
    out.append(f"| 모델 로드까지 / 생성 / 마무리 | {_fmt(timing['load_sec'])}초 / {_fmt(timing['generate_sec'])}초 / {_fmt(timing['tail_sec'])}초 |")
    out.append(f"| 사진당 시간 (전체 ÷ 장수) | {_fmt(timing['per_photo_sec'], '{:.2f}')}초 |")
    out.append(f"| 사진당 생성 시간 (전체 / 첫 배치 제외) | {_fmt(timing['generate_per_photo_sec'], '{:.2f}')}초 / "
               f"{_fmt(timing['steady_per_photo_sec'], '{:.2f}')}초 |")
    if timing["batch_sec"]:
        b = timing["batch_sec"]
        out.append(f"| 배치별 시간 ({b['n']}개) | 첫 배치 {b['first']:.1f}초 · 중앙값 {b['median']:.1f}초 · 최소 {b['min']:.1f}초 · 최대 {b['max']:.1f}초 |")
    scaled = "" if ref["public200_is_measured"] else " (200장으로 환산한 값)"
    out.append(f"| 주최 측 기준 15분 대비 | {_fmt(ref['ratio_to_reference'], '{:.2f}')}배{scaled} |")
    out.append(f"| Public 30분 상한 대비 (설치 시간 제외) | {_fmt(ref['share_of_public_limit'], '{:.0%}')} |")
    out.append(f"| Private 300장 환산 / 60분 상한 대비 | {_minutes(ref['private300_projected_sec'])} / {_fmt(ref['share_of_private_limit'], '{:.0%}')} |")
    if gpu.get("peak_mib") is not None:
        out.append(f"| GPU 메모리 최대 (nvidia-smi, {gpu['interval_sec']:g}초 간격 {gpu['n_samples']}회) | "
                   f"{gpu['peak_mib']} MiB = {gpu['peak_gib']:.2f} GiB (전체 {_fmt(gpu['total_mib'], '{}')} MiB 의 "
                   f"{_fmt(gpu['peak_share_of_total'], '{:.0%}')}, 실행 전 {_fmt(gpu['before_mib'], '{}')} MiB) |")
    else:
        out.append(f"| GPU 메모리 최대 | 측정 안 됨 ({gpu.get('reason') or 'nvidia-smi 없음'}) |")
    out.append("")
    if ref["over_plan_limit"] is None:
        out.append("판정: 시간을 재지 못해 계획 4절 기준(200장 20분)을 판정할 수 없습니다.")
    elif ref["over_plan_limit"]:
        out.append(f"판정: 200장에 {ref['public200_wall_sec'] / 60:.1f}분으로 **20분을 넘었습니다.** 계획 4절: 해상도를 건드리기 전에 "
                   f"같은 격자끼리 묶은 배치, 생성 길이 상한 축소, 어댑터 병합을 먼저 적용해 다시 재고, 그래도 넘으면 해상도 상향 폭을 줄입니다.")
    else:
        out.append(f"판정: 200장에 {ref['public200_wall_sec'] / 60:.1f}분으로 20분 이내입니다. 계획 4절의 D1 조건에 걸리지 않습니다.")
    out.append("")

    out += ["## 2. 파싱 실패", ""]
    if pf is None:
        out += ["출력 파일이 없어 셀 수 없습니다.", ""]
    else:
        a = pf["from_stdout"]
        first = f"{a['failed']}장 (valid model outputs {a['valid']}/{a['total']})" if a else "그 줄이 출력에 없음"
        out += ["| 세는 방법 | 값 |", "|---|---|",
                f"| 베이스라인 출력 줄 | {first} |",
                f"| 출력 파일의 기본 문장 | {pf['from_sentinel']['count']}장 / {pf['from_sentinel']['total']}장 |",
                f"| 두 방법 일치 | {'예' if pf['methods_agree'] else '판정 불가' if pf['methods_agree'] is None else '아니오'} |",
                f"| 실패율 | {_fmt(pf['rate'], '{:.1%}')} |"]
        if "sentinel_photos_with_true_hazard" in pf:
            lost = ", ".join(f"{code} {n}" for code, n in pf["true_codes_lost"].items()) or "없음"
            out.append(f"| 그중 정답에 위험이 있던 사진 | {pf['sentinel_photos_with_true_hazard']}장 (놓친 정답 코드: {lost}) |")
        out.append("")

    out += ["## 3. 형식과 점수", ""]
    fmt, score = plain.get("format"), plain.get("score")
    if fmt:
        out.append(f"- 형식 점검: {'통과' if fmt['ok'] else '불합격'} (유효 결과 {fmt['verdict']}, 추가 오류 {fmt.get('n_extra_errors', '-')}건, 경고 {fmt.get('n_warnings', '-')}건)")
    if score and "error" not in score:
        out.append(f"- 로컬 점수: 규정 {score['rule_score']:.2f} / 70 · 주요 8종 {score['major8_score']:.2f} · 코드 집합 일치 {score['n_exact_match']}/{score['n_images']}")
        out.append("- 이 점수는 부풀려진 값입니다. 공개 어댑터가 이 사진들(과 배포 데이터에 없는 26장)로 학습됐습니다. 리더보드 추정에 쓰지 않습니다.")
        out += [""] + _score_rows(score)
    elif score:
        out.append(f"- 채점 실패: {score['error']}")
    else:
        out.append("- 정답 파일을 주지 않아 채점하지 않았습니다.")
    out.append("")

    capture = report.get("capture")
    out += ["## 4. 원출력 캡처와 후처리 비교", ""]
    if not capture:
        out += ["캡처 실행을 하지 않았습니다 (`--capture`).", ""]
    else:
        raw, gain, post = capture.get("raw"), capture.get("gain"), capture.get("postprocess")
        same = capture["submission_identical_to_plain"]
        same_text = "판정 불가" if same is None else "같음" if same else f"다름 ({capture['n_lines_differ_from_plain']}줄)"
        out += ["| 항목 | 값 |", "|---|---|",
                f"| 캡처 실행 시간 | {_minutes(capture['timing']['wall_sec'])} |",
                f"| 1차 실행과 출력이 같은가 | {same_text} |"]
        if raw:
            out.append(f"| 받아 적은 원출력 | {raw['n_lines']}줄 (JSON 오류 {raw['n_json_errors']} · 스키마 오류 {raw['n_schema_errors']} · 정상 {raw['n_baseline_ok']}) |")
            if raw.get("torch_peak_gib"):
                out.append(f"| torch 기준 GPU 메모리 최대 | 할당 {raw['torch_peak_gib']['allocated']:.2f} GiB · 예약 {raw['torch_peak_gib']['reserved']:.2f} GiB |")
        base_score = (capture.get("baseline") or {}).get("score") or {}
        post_score = (post or {}).get("score") or {}
        if "rule_score" in base_score and "rule_score" in post_score:
            out.append(f"| 베이스라인 파싱 그대로 | 규정 {base_score['rule_score']:.2f} · 주요 8종 {base_score['major8_score']:.2f} |")
            out.append(f"| 같은 원출력을 kw.rt.postprocess 로 | 규정 {post_score['rule_score']:.2f} · 주요 8종 {post_score['major8_score']:.2f} |")
        if post and post.get("format"):
            out.append(f"| 후처리 출력 형식 점검 | {'통과' if post['format']['ok'] else '불합격'} (유효 결과 {post['format']['verdict']}) |")
        if gain:
            if "rule_score_delta" in gain:
                out.append(f"| 전부 버리는 파싱의 비용 | 규정 점수 {gain['rule_score_delta']:+.2f}점 (주요 8종 {gain['major8_score_delta']:+.2f}점) |")
            out.append(f"| 실패 {gain['n_baseline_failed']}장 중 위험 항목을 살린 사진 | {gain['recovered_as_hazard']}장"
                       + (f" (정답 코드를 하나 이상 맞힌 사진 {gain['recovered_with_a_true_code']}장)" if "recovered_with_a_true_code" in gain else "") + " |")
            out.append(f"| 정상 파싱된 사진 중 코드가 달라진 사진 | {gain['n_code_sets_changed_among_baseline_ok']}장 (0이어야 비교가 깨끗함) |")
        out.append("")

    units = report["compute_units"]
    out += ["## 5. 컴퓨팅 단위", ""]
    if units["spent"] is None:
        have = f"시작 잔액 {units['before']} 만 받았습니다. " if units["before"] is not None else "잔액(전·후)을 받지 않았습니다. "
        out += [have + "런타임을 끄기 전에 잔액을 읽어 `--report-only --units-before X --units-after Y` 로 마무리하세요.", ""]
    else:
        rate = (f" · 시간당 {units['per_hour']:.2f}단위 ({units['elapsed_min']:.0f}분 기준"
                + (", 하네스 실행 시간만 잰 값이라 실제보다 높게 나옴" if units["elapsed_basis"] == "harness" else "") + ")") if units["per_hour"] is not None else ""
        out += [f"잔액 {units['before']} → {units['after']} · 소모 {units['spent']:.2f}단위{rate}", ""]

    out += ["## 6. 읽을 때 주의", ""]
    out += [f"- {note}" for note in report["notes"]]
    return "\n".join(out) + "\n"


def headline(report):
    plain = report["plain"]
    parts = [f"{report['n_photos']}장 {plain['timing']['wall_sec'] / 60:.1f}분"]
    if (plain.get("gpu") or {}).get("peak_gib") is not None:
        parts.append(f"GPU {plain['gpu']['peak_gib']:.1f}GiB")
    pf = plain.get("parse_failures")
    if pf:
        parts.append(f"파싱 실패 {pf['from_sentinel']['count']}")
    score = plain.get("score")
    if score and "rule_score" in score:
        parts.append(f"규정 {score['rule_score']:.2f}(부풀려짐)")
    gain = (report.get("capture") or {}).get("gain") or {}
    if gain.get("rule_score_delta") is not None:
        parts.append(f"후처리 {gain['rule_score_delta']:+.2f}")
    return " · ".join(parts)


def log_scores(report):
    """The numbers worth keeping in the experiment log (one flat-ish dict)."""
    plain, ref = report["plain"], report["reference"]
    timing, pf, score, fmt = plain["timing"], plain.get("parse_failures"), plain.get("score"), plain.get("format")
    scores = {
        "headline": headline(report),
        "n_photos": report["n_photos"],
        "wall_sec": timing["wall_sec"],
        "per_photo_sec": timing["per_photo_sec"],
        "load_sec": timing["load_sec"],
        "generate_sec": timing["generate_sec"],
        "batch_sec": timing["batch_sec"],
        "ratio_to_15min": ref["ratio_to_reference"],
        "over_20min": ref["over_plan_limit"],
        "private300_projected_sec": ref["private300_projected_sec"],
        "gpu_peak_mib": (plain.get("gpu") or {}).get("peak_mib"),
        "parse_failed_stdout": pf["from_stdout"]["failed"] if pf and pf["from_stdout"] else None,
        "parse_failed_sentinel": pf["from_sentinel"]["count"] if pf else None,
        "format_verdict": fmt["verdict"] if fmt else None,
        "format_ok": fmt["ok"] if fmt else None,
        "baseline_dir_unchanged": report["baseline_dir_unchanged"],
        "score_inflated": True,
    }
    if score and "rule_score" in score:
        scores.update({"rule_score": score["rule_score"], "major8_score": score["major8_score"],
                       "per_code_f1": {code: row["f1"] for code, row in score["per_code"].items() if row["f1"] is not None},
                       "per_code_fn": {code: row["fn"] for code, row in score["per_code"].items() if row["support"]}})
    capture = report.get("capture")
    if capture:
        post_score = ((capture.get("postprocess") or {}).get("score")) or {}
        scores["capture"] = {
            "wall_sec": capture["timing"]["wall_sec"],
            "identical_to_plain": capture["submission_identical_to_plain"],
            "post_rule_score": post_score.get("rule_score"),
            "post_major8_score": post_score.get("major8_score"),
            "gain": capture.get("gain"),
            "torch_peak_gib": (capture.get("raw") or {}).get("torch_peak_gib"),
        }
    return scores


def notes_for(report):
    env, plain, ref = report["environment"], report["plain"], report["reference"]
    notes = [
        "점수는 부풀려진 값이다. 공개 어댑터는 이 검증 사진들과, 배포 데이터에 없는 26장으로 학습됐다.",
        "시간에는 패키지 설치가 들어 있지 않다. 서버의 30분·60분 상한은 설치부터 잰다.",
        "30분 상한을 실제로 판단하는 측정은 D2~D3에 우리 모델을 검증 fold 사진으로 돌린 값이다 (계획 4절).",
    ]
    if env.get("skipped") or env.get("error"):
        notes.append("버전과 GPU 를 조회하지 않았거나 조회에 실패했다. 어떤 환경에서 잰 값인지 이 보고서로는 알 수 없다.")
    else:
        if not env.get("torch_matches_scoring_image"):
            notes.append(f"torch {env.get('torch')} 는 채점 이미지({SCORING_TORCH})와 다르다. 시간은 근사치다.")
        if not env.get("cuda_available"):
            notes.append("CUDA GPU 없이 돌린 결과다. 시간과 메모리는 실측값이 아니다(가짜 베이스라인 시험).")
        elif "L4" not in str(env.get("gpu")):
            notes.append(f"GPU 가 {env.get('gpu')} 다. 채점 서버는 L4 24GB 다.")
    if not ref["public200_is_measured"]:
        notes.append(f"사진이 {report['n_photos']}장이거나 실행이 끝나지 않아 200장 시간은 환산값이다.")
    if report["ignored_baseline_env"]:
        notes.append("셸에 있던 베이스라인 환경 변수를 넘기지 않았다: " + ", ".join(sorted(report["ignored_baseline_env"])) + " (--env 로 준 것만 적용).")
    if report["baseline_env"]:
        notes.append("베이스라인에 준 환경 변수: " + ", ".join(f"{k}={v}" for k, v in sorted(report["baseline_env"].items())) + ". 기본 설정과 다른 실행이다.")
    if not report["baseline_dir_unchanged"]:
        notes.append("베이스라인 폴더의 파일 목록이 실행 전후로 달라졌다: " + ", ".join(report["baseline_dir_changes"][:10]))
    pf = plain.get("parse_failures")
    if pf and pf["methods_agree"] is False:
        notes.append("파싱 실패 수가 두 방법에서 다르다. 모델이 기본 문장과 같은 문장을 직접 썼거나 출력 줄 형식이 바뀐 것이다.")
    capture = report.get("capture")
    if capture and capture.get("submission_identical_to_plain") is False:
        notes.append(f"1차 실행과 캡처 실행의 출력이 {capture['n_lines_differ_from_plain']}줄 다르다. 같은 입력·같은 시드에서도 생성이 완전히 같지 않다는 뜻이다.")
    return notes


# ----------------------------------------------------------------------------- demo input

def make_demo_input(out_dir, n=24):
    """Write a small evaluation-shaped input (manifest, images, truth) for dry runs and tests.

    Nothing here comes from the provided data: the pictures are flat colour tiles and the sentences
    are the generic ones of kw.rt.postprocess. Two of three photos carry one or two major codes.
    Deterministic for a given Pillow build. Returns the image_ids in manifest order.
    """
    from PIL import Image          # only this helper needs Pillow

    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise HarnessError(f"비어 있지 않은 폴더입니다: {out_dir}")
    images = out_dir / "images"
    images.mkdir(parents=True)
    ids = sorted(hashlib.md5(f"kwater-demo-v1:{k}".encode("utf-8")).hexdigest() for k in range(n))
    truth = []
    for k, image_id in enumerate(ids):
        Image.new("RGB", (48, 32), (60 + k * 7 % 160, 110, 140)).save(images / f"{image_id}.jpg", "JPEG", quality=85)
        if k % 3 == 2:
            truth.append({"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {},
                          "scene_evidence": postprocess.FALLBACK_SCENE})
            continue
        codes = [MAJOR_CODES[k % len(MAJOR_CODES)]]
        if k % 4 == 0:
            codes.append(MAJOR_CODES[(k + 3) % len(MAJOR_CODES)])
        hazards = {code: {"evidence": postprocess.GENERIC_EVIDENCE[code],
                          "risk_level": build_risk_level(1 + k % 5, 1 + k % 4),
                          "prevention": postprocess.GENERIC_PREVENTION[code]} for code in codes}
        truth.append({"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": hazards})
    (out_dir / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    (out_dir / "truth.jsonl").write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in truth), encoding="utf-8")
    return ids


# ----------------------------------------------------------------------------- command line

def parse_env(pairs):
    env = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise HarnessError(f"--env 는 KEY=VALUE 꼴이어야 합니다: {pair!r}")
        env[key] = value
    return env


def build_parser():
    p = argparse.ArgumentParser(prog="python -m kw.bench_baseline", description="주최 측 베이스라인을 고치지 않고 돌려 시간·메모리·파싱 실패·점수를 잰다")
    p.add_argument("--baseline-dir", type=Path, required=True, help="kwater-baseline 폴더 (읽기만 한다)")
    p.add_argument("--input-dir", type=Path, required=True, help="평가 형식 입력 (data/val/bench200)")
    p.add_argument("--truth", type=Path, help="정답 파일 (기본: 입력 폴더의 truth.jsonl, 없으면 채점 생략)")
    p.add_argument("--out-dir", type=Path, required=True, help="실행 폴더 RUN (베이스라인 폴더와 입력 폴더 밖)")
    p.add_argument("--label", default="run", help="보고서와 실험 기록에 붙일 이름 (예: L4)")
    p.add_argument("--capture", action="store_true", help="2차 실행으로 모델 원출력을 받아 적고 kw.rt.postprocess 와 비교한다")
    p.add_argument("--resume", action="store_true", help="RUN 에 끝난 실행이 있으면 다시 돌리지 않는다")
    p.add_argument("--overwrite", action="store_true", help="RUN 의 이전 결과를 지우고 새로 잰다")
    p.add_argument("--report-only", action="store_true", help="아무것도 실행하지 않고 RUN 의 파일로 보고서만 다시 쓴다")
    p.add_argument("--python", default=sys.executable, help="베이스라인을 돌릴 파이썬 (기본: 지금 이 파이썬)")
    p.add_argument("--env", action="append", metavar="KEY=VALUE", help="베이스라인 프로세스에 줄 환경 변수 (예: KW_BATCH=8). 주면 기본 설정 측정이 아니다")
    p.add_argument("--laws", type=Path, help="법령 파일 (기본: 베이스라인의 assets/laws.jsonl)")
    p.add_argument("--codes", choices=sorted(formatcheck.CODE_SETS), default="major", help="형식 점검에서 허용할 코드 (베이스라인은 8종만 낸다)")
    p.add_argument("--timeout-sec", type=float, default=3600, help="한 번의 실행을 이 시간 뒤에 끊는다 (0 = 끄기)")
    p.add_argument("--gpu-interval", type=float, default=1.0, help="nvidia-smi 를 읽는 간격(초)")
    p.add_argument("--units-before", type=float, help="시작 전 컴퓨팅 단위 잔액")
    p.add_argument("--units-after", type=float, help="끝난 뒤 컴퓨팅 단위 잔액")
    p.add_argument("--units-elapsed-min", type=float, help="두 잔액을 읽은 시각 사이의 분 (없으면 하네스 실행 시간)")
    p.add_argument("--log-file", type=Path, help="실험 기록 파일 (기본: experiments/log.jsonl)")
    p.add_argument("--no-log", action="store_true", help="실험 기록을 남기지 않는다")
    p.add_argument("--skip-env-probe", action="store_true", help="버전·GPU 조회를 건너뛴다 (테스트용)")
    p.add_argument("--quiet", action="store_true", help="베이스라인의 출력 줄을 화면에 다시 찍지 않는다")
    p.add_argument("--notes", default="")
    return p


def _check_paths(args):
    baseline, input_dir, out_dir = args.baseline_dir.resolve(), args.input_dir.resolve(), args.out_dir.resolve()
    if not (baseline / "main.py").is_file():
        raise HarnessError(f"베이스라인 폴더에 main.py 가 없습니다: {baseline}")
    if not (input_dir / "manifest.jsonl").is_file() or not (input_dir / "images").is_dir():
        raise HarnessError(f"입력 폴더에 manifest.jsonl 과 images/ 가 있어야 합니다: {input_dir}")
    for name, folder in (("베이스라인", baseline), ("입력", input_dir)):
        if out_dir == folder or folder in out_dir.parents:
            raise HarnessError(f"--out-dir 가 {name} 폴더 안입니다: {out_dir}")
    truth = args.truth
    if truth is None and (input_dir / "truth.jsonl").is_file():
        truth = input_dir / "truth.jsonl"
    if truth is not None and not Path(truth).is_file():
        raise HarnessError(f"정답 파일이 없습니다: {truth}")
    laws = args.laws
    if laws is None:
        laws = baseline / "assets" / "laws.jsonl"
        if not laws.is_file():
            laws = paths.LAWS_JSONL
    if not Path(laws).is_file():
        raise HarnessError(f"법령 파일이 없습니다: {laws}")
    return baseline, input_dir, out_dir, (Path(truth).resolve() if truth is not None else None), Path(laws).resolve()


def run(args):
    harness_started = time.perf_counter()
    baseline, input_dir, out_dir, truth_path, laws_path = _check_paths(args)
    if os.sep in args.python:
        # The baseline runs with DIR as its working directory. abspath, not resolve(): a virtualenv's
        # python is a symlink and following it would leave the virtualenv.
        args.python = os.path.abspath(args.python)
    extra_env = parse_env(args.env)
    ids = kitcheck.read_manifest(input_dir)
    if not ids:
        raise HarnessError("manifest 에 사진이 없습니다")
    truth = None
    if truth_path is not None:
        try:
            truth = scoring.load_truth(truth_path)
        except scoring.ScoringInputError as exc:
            raise HarnessError(str(exc))
        absent = [i for i in ids if i not in truth]
        if absent:
            raise HarnessError(f"manifest 의 사진 {len(absent)}장이 정답 파일에 없습니다 (예: {absent[0]})")

    previous = out_dir / "report.json"
    existing = [name for name in OWNED if (out_dir / name).exists()]
    if args.report_only:
        if not (out_dir / "plain" / "run.json").is_file():
            raise HarnessError(f"--report-only: {out_dir / 'plain' / 'run.json'} 이 없습니다. 먼저 측정을 실행하세요")
    elif existing and args.overwrite:
        for name in existing:
            target = out_dir / name
            shutil.rmtree(target) if target.is_dir() else target.unlink()
    elif existing and not args.resume:
        raise HarnessError(f"{out_dir} 에 이전 결과가 있습니다 ({', '.join(existing)}). --resume, --overwrite, --report-only 중 하나를 주세요")
    out_dir.mkdir(parents=True, exist_ok=True)
    old_report = {}
    if previous.is_file():
        try:
            old_report = _read_json(previous)
        except ValueError:
            old_report = {}

    if args.resume and old_report and pass_finished(out_dir / "plain") is not None \
            and (old_report.get("baseline_env") or {}) != extra_env:
        raise HarnessError("--resume 인데 --env 가 이전 실행과 다릅니다. 같은 값으로 주거나 --overwrite 로 새로 재세요")
    env, dropped = child_environment(extra_env)
    before = tree_signature(baseline)
    ran = []
    runs = {}
    wanted = ("plain", "capture") if args.capture else ("plain",)
    for name in PASSES:
        pass_dir = out_dir / name
        if args.report_only or name not in wanted:
            if (pass_dir / "run.json").is_file():
                runs[name] = _read_json(pass_dir / "run.json")
            continue
        finished = pass_finished(pass_dir) if args.resume else None
        if finished is not None:
            print(f"[{name}] 끝난 실행이 있어 다시 돌리지 않습니다 ({finished['wall_sec']:.0f}초)", flush=True)
            runs[name] = finished
            continue
        output = pass_dir / "output"
        if name == "plain":
            command = [args.python, "main.py", "--input-dir", str(input_dir), "--output-dir", str(output)]
        else:
            raw_dir = out_dir / "raw"
            if raw_dir.exists():
                shutil.rmtree(raw_dir)
            command = [args.python, str(Path(__file__).resolve().with_name("bench_capture.py")),
                       "--baseline-dir", str(baseline), "--raw-out", str(raw_dir / "raw.jsonl"),
                       "--input-dir", str(input_dir), "--output-dir", str(output)]
        print(f"[{name}] 시작: {' '.join(command)}", flush=True)
        runs[name] = run_pass(name, command, baseline, env, pass_dir, args.timeout_sec, args.gpu_interval, echo=not args.quiet)
        ran.append(name)
        print(f"[{name}] 종료 코드 {runs[name]['returncode']} · {runs[name]['wall_sec']:.1f}초", flush=True)
        if runs[name]["returncode"] != 0:
            break          # a failed plain pass makes the capture pass pointless (and costs units)
    # A resumed run adds its own check to what the earlier passes already found.
    changes = sorted(set(old_report.get("baseline_dir_changes") or []) | set(signature_diff(before, tree_signature(baseline))))

    plain_run = runs["plain"]
    plain_out = out_dir / "plain" / "output"
    plain_lines = read_submission(plain_out / "submission.jsonl")
    timing = analyse_timing(plain_run, len(ids))
    plain = {"returncode": plain_run["returncode"], "timed_out": plain_run["timed_out"], "command": plain_run["command"],
             "timing": timing, "gpu": plain_run["gpu"], "parse_failures": None, "format": None, "score": None}
    if plain_lines:
        plain["parse_failures"] = parse_failures(plain_run, plain_lines, ids, truth)
        plain.update(evaluate(input_dir, plain_out, truth_path, ids, laws_path, args.codes, out_dir / "plain"))

    capture = None
    if "capture" in runs:
        capture = capture_report(out_dir, input_dir, truth_path, ids, truth, laws_path, args.codes, plain_lines)

    if args.skip_env_probe:
        environment = old_report.get("environment") or {"skipped": True}
    elif args.report_only and old_report.get("environment"):
        environment = old_report["environment"]          # the versions of the run, not of whoever rewrites the report
    else:
        environment = probe_environment(args.python)

    harness_sec = time.perf_counter() - harness_started
    if not ran and old_report.get("harness_elapsed_sec"):
        harness_sec = old_report["harness_elapsed_sec"]  # nothing ran now: keep the time of the run itself
    units_before = args.units_before if args.units_before is not None else (old_report.get("compute_units") or {}).get("before")
    units_after = args.units_after if args.units_after is not None else (old_report.get("compute_units") or {}).get("after")
    report = {
        "schema": SCHEMA,
        "label": args.label,
        "measured_at_utc": old_report.get("measured_at_utc") if not ran and old_report.get("measured_at_utc")
        else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "baseline_dir": str(baseline),
        "input_dir": str(input_dir),
        "truth": str(truth_path) if truth_path is not None else None,
        "laws": str(laws_path),
        "out_dir": str(out_dir),
        "n_photos": len(ids),
        "passes_run_now": ran,
        "code_commit": bundle_commit() or explog.git_state()["commit"],
        "input_identity": input_identity(input_dir, truth_path),
        "baseline_identity": old_report.get("baseline_identity") if args.report_only and old_report.get("baseline_identity")
        else baseline_identity(baseline),
        "baseline_dir_unchanged": not changes,
        "baseline_dir_changes": changes,
        "baseline_env": extra_env if ran or not old_report else old_report.get("baseline_env", extra_env),
        "ignored_baseline_env": sorted(dropped) if ran or not old_report else old_report.get("ignored_baseline_env", sorted(dropped)),
        "environment": environment,
        "plain": plain,
        "reference": reference_numbers(timing, plain_run["gpu"]),
        "capture": capture,
        "harness_elapsed_sec": _round(harness_sec, 1),
        "compute_units": compute_units(units_before, units_after, args.units_elapsed_min, harness_sec),
        "explog": old_report.get("explog"),
    }
    report["notes"] = notes_for(report)

    if not args.no_log:
        supersedes = (old_report.get("explog") or {}).get("time_utc") if not ran else None
        record = explog.append(
            experiment=f"d1_baseline_{args.label}",
            config={"baseline_dir": str(baseline), "input_dir": str(input_dir), "n_photos": len(ids),
                    "capture": capture is not None, "baseline_env": report["baseline_env"],
                    "input_identity": report["input_identity"], "baseline_identity": report["baseline_identity"],
                    "environment": environment},
            seed=42,                                   # the baseline's own fixed seed (main.py infer_batched)
            split=input_dir.name,
            scores=log_scores(report),
            duration_sec=timing["wall_sec"],
            compute_units=report["compute_units"]["spent"],
            notes=args.notes or ("report-only: 단위 잔액 반영" if not ran else ""),
            path=args.log_file,
            run_dir=str(out_dir),
            code_commit=report["code_commit"],
            units_before=units_before, units_after=units_after,
            **({"supersedes": supersedes} if supersedes else {}),
        )
        report["explog"] = {"path": str(args.log_file or paths.EXPERIMENT_LOG), "time_utc": record["time_utc"],
                            "experiment": record["experiment"]}
    _write_json(out_dir / "report.json", report)
    (out_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--make-demo-input" in argv:
        demo = argparse.ArgumentParser(prog="python -m kw.bench_baseline")
        demo.add_argument("--make-demo-input", type=Path, required=True, metavar="DIR", help="시험용 입력을 만들 빈 폴더")
        demo.add_argument("--demo-n", type=int, default=24, help="사진 수")
        chosen = demo.parse_args(argv)
        try:
            ids = make_demo_input(chosen.make_demo_input, chosen.demo_n)
        except HarnessError as exc:
            print(f"오류: {exc}", file=sys.stderr)
            return 2
        print(f"시험용 입력 {len(ids)}장: {chosen.make_demo_input}")
        return 0
    args = build_parser().parse_args(argv)
    try:
        report = run(args)
    except HarnessError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    plain = report["plain"]
    print()
    print(f"보고서: {Path(report['out_dir']) / 'report.md'}")
    print(headline(report))
    fmt = plain.get("format")
    if fmt:
        print(f"형식 점검: {'통과' if fmt['ok'] else '불합격'} (유효 결과 {fmt['verdict']})")
    if not report["baseline_dir_unchanged"]:
        print("주의: 베이스라인 폴더의 파일 목록이 달라졌습니다: " + ", ".join(report["baseline_dir_changes"][:5]))
    if plain["returncode"] != 0 or plain["timed_out"] or not plain["timing"]["complete"]:
        print("베이스라인이 끝까지 돌지 못했습니다. plain/stderr.log 를 보세요.")
        return 1
    capture = report.get("capture")
    if capture and capture["returncode"] != 0:
        print("캡처 실행이 실패했습니다. capture/stderr.log 를 보세요.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
