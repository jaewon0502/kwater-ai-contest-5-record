"""Time arms of the 27B runtime on bench200, one process per run, inside the organiser's scoring image (HF l4x1; steps of
a big/gpu_batch27.py spec, branch big-tiles, 12/01).

Question (planner 12/01; 02_검증/다음개선_조사_20261201/time_measure.md, time_verify.md, hq_review.md D2/D3/D8): how
much do the config-only levers save on the real machine, and what do they change in the output?

    a  the shipped settings (the v2det rehearsal's: batch 50, prefill cooldown 4, shared chunk 1024)
    b  the settings bundle: hazards-close stop + prefill cooldown 1 + all 200 photos in one call
    c  b + shared_chunk_size 2048 + cooldown 0 (no admission throttle, generator.py:798-813)
    d  c + system-prompt prefix reuse (the primer job: its split stash at the head's page boundary is unconditional,
       so no checkpoint-interval change rides along; hq_review D3)
    e  1024 visual tokens (max_pixels 1,048,576, prompt estimate 1700) + shared chunk 2048, timed only (the shipped
       adapter learnt 384; its answers are not the question)

Each run is its own process (engine state carries across calls, time_verify B7), after the submission folder, the
image's libraries, CUDA and the photos were evicted from the page cache (big/page_cache27.py), so every run includes
the first read from disk as the v2det strict1 run did. The runs are the scoring condition of big/sandbox_final27.sh's
run(): uid 10001, the kit's seccomp sandbox, a fresh HOME = TMPDIR, the folder read-only, KW_EXL3_* / KW_* overrides
as the arm's settings. The spec orders the runs a b c d d c b a e (counterbalanced; the second run of each arm also
shows whether it repeats itself).

    setup    the folder (big.assemble27 from this commit: the all-data adapter, the shipped thresholds, GEMM pick file
             and Triton cache), then one short warm-up per lever arm on drawn pictures (gcc present) so every kernel
             launcher those settings need is in the folder's Triton cache before any timed run
    run      one timed run of an arm
    compare  every run against a reference run (a1): bytes, lines, decided codes, header P(Y), text (for arms with the
             hazards stop, the text up to the hazards close), and each arm's two runs against each other

Records (out/<step>/): run.json (seconds, peak MiB, launcher builds, new GEMM records, cache hits, calls), stats.json
(exl3gen's), raw.jsonl (KW_DEBUG_DIR), submission.jsonl, check.txt (kit), score.json (bench200 truth; the all-data
adapter learnt these photos, so it is an equality check, not accuracy), smi.csv, cache_*.json; compare.json.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path("/work")
UID = 10001

ARM_A = {}
ARM_B = {"KW_EXL3_HAZARDS_CLOSE_STOP": "1", "KW_EXL3_PREFILL_COOLDOWN": "1", "KW_BATCH_SIZE": "200"}
ARM_C = dict(ARM_B, KW_EXL3_SHARED_CHUNK_SIZE="2048", KW_EXL3_PREFILL_COOLDOWN="0")
ARM_D = dict(ARM_C, KW_EXL3_PREFIX_PRIME="1")
ARM_E = {"KW_MAX_PIXELS": "1048576", "KW_EXL3_PROMPT_TOKENS_ESTIMATE": "1700", "KW_EXL3_SHARED_CHUNK_SIZE": "2048"}
ARMS = {"a": ARM_A, "b": ARM_B, "c": ARM_C, "d": ARM_D, "e": ARM_E}
WARM_ARMS = ("b", "c", "d", "e")
HAZARD_STOP_ARMS = {k for k, v in ARMS.items() if v.get("KW_EXL3_HAZARDS_CLOSE_STOP") == "1"}


class Paths:
    def __init__(self, work=WORK):
        w = Path(work)
        self.work = w
        self.folder = w / "tsub"                      # the submission folder (a name no other step uses)
        self.model = w / "sub" / "model"
        self.wheels = w / "sub"                       # wheelhouse/ + requirements.lock (big/build_wheelhouse.py)
        self.adapter = w / "adapters" / "all"
        self.inputs = w / "inputs"
        self.bench = w / "kw_data" / "val" / "bench200"
        self.idmap = w / "kw_data" / "val" / "idmap.csv"
        self.laws = w / "kw_data" / "kwater-baseline" / "assets" / "laws.jsonl"
        self.warm = w / "twarm"
        self.tcache = w / "tcache_arms"
        self.kit = REPO / "kit_local" / "kit"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sh(command, log=None, cwd=None, timeout=None, env=None):
    """Exit code of a command (stdout and stderr to `log`), in its own session; "timeout" when it ran out of time
    (then the whole session is killed: gpu_batch27.kill_session)."""
    from big.gpu_batch27 import kill_session
    handle = open(log, "w", encoding="utf-8") if log is not None else None
    try:
        out = handle if handle is not None else subprocess.DEVNULL
        child = subprocess.Popen(command, cwd=cwd, env=env, stdout=out,
                                 stderr=subprocess.STDOUT if handle is not None else subprocess.DEVNULL,
                                 start_new_session=True)
        try:
            return child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_session(child.pid)
            child.wait()
            return "timeout"
    except OSError as exc:          # the command itself is missing (e.g. no setpriv): recorded, never raised
        if handle is not None:
            handle.write(f"{type(exc).__name__}: {exc}\n")
        return f"error: {type(exc).__name__}"
    finally:
        if handle is not None:
            handle.close()


# ----------------------------------------------------------------------------------------------
# One run of main.py under the scoring condition


class SmiPeak:
    """nvidia-smi sampled every second into a file; peak() is the largest value (MiB), None without nvidia-smi."""

    def __init__(self, path):
        self.path, self.proc = Path(path), None

    def __enter__(self):
        try:
            self.handle = open(self.path, "w", encoding="utf-8")
            self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                          "-lms", "1000"], stdout=self.handle, stderr=subprocess.DEVNULL)
        except OSError:
            self.proc = None
        return self

    def __exit__(self, *exc):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.handle.close()

    def peak(self):
        values = []
        for line in self.path.read_text(encoding="utf-8").splitlines() if self.path.is_file() else []:
            try:
                values.append(int(line.strip()))
            except ValueError:
                pass
        return max(values) if values else None


def run_env(arm_env, scratch):
    """The environment main.py sees: big/sandbox_final27.sh run()'s, plus the arm's overrides."""
    env = {"PATH": "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
           "LD_LIBRARY_PATH": "/usr/local/cuda/lib64", "HOME": str(scratch), "TMPDIR": str(scratch), "LANG": "C.UTF-8",
           "KWATER_SEED": "42", "PYTHONHASHSEED": "42", "KW_DEBUG_DIR": str(Path(scratch) / "debug")}
    env.update({k: str(v) for k, v in arm_env.items()})
    return env


def scoring_command(p, env, input_dir, output_dir, timeout_sec):
    """uid 10001, a clean environment, the kit's seccomp sandbox, the folder's main.py (cwd = the folder)."""
    return (["setpriv", f"--reuid={UID}", f"--regid={UID}", "--clear-groups", "env", "-i"]
            + [f"{k}={v}" for k, v in env.items()]
            + ["timeout", "-s", "KILL", str(int(timeout_sec)), "python", "-I", str(p.kit / "sandbox_exec.py"),
               "--mode", "seccomp", "--cpus", "0-5", "--", "/venv/bin/python", "main.py",
               "--input-dir", str(input_dir), "--output-dir", str(output_dir)])


def launch_scoring(p, env, input_dir, output_dir, log, timeout_sec):
    return sh(scoring_command(p, env, input_dir, output_dir, timeout_sec), log=log, cwd=str(p.folder))


def _chown(path):
    for root, dirs, files in os.walk(path):
        for name in [root] + [os.path.join(root, n) for n in dirs + files]:
            try:
                os.chown(name, UID, UID)
            except OSError:
                pass


def _chmod_folder(folder, writable):
    """chmod -R a+rX (and a-w, or u+w back) on the submission folder."""
    for root, dirs, files in os.walk(folder):
        for name in [root] + [os.path.join(root, n) for n in dirs + files]:
            try:
                mode = os.stat(name, follow_symlinks=False).st_mode
                if os.path.islink(name):
                    continue
                mode |= 0o444 | (0o111 if os.path.isdir(name) or mode & 0o100 else 0)
                mode = mode | 0o200 if writable else mode & ~0o222
                os.chmod(name, mode)
            except OSError:
                pass


def run_main(p, name, input_dir, arm_env, strict, out_dir, launcher=launch_scoring, timeout_sec=1800, clock=time.time):
    """One main.py run. strict=False seeds the run's Triton cache from p.tcache and copies it back (warm-up)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scratch, output = p.work / f"s_{name}", p.work / f"o_{name}"
    for d in (scratch, output):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    if not strict:
        shutil.copytree(p.tcache, scratch / "kw_cache" / "triton", dirs_exist_ok=True)
    _chown(scratch)
    _chown(output)
    _chmod_folder(p.folder, writable=False)
    env = run_env(arm_env, scratch)
    with SmiPeak(out / "smi.csv") as smi:
        t0 = clock()
        rc = launcher(p, env, input_dir, output, out / "run.log", timeout_sec)
        seconds = round(clock() - t0, 2)
    _chmod_folder(p.folder, writable=True)
    for src, dst in ((scratch / "exl3_stats.json", "stats.json"), (scratch / "debug" / "raw.jsonl", "raw.jsonl"),
                     (output / "submission.jsonl", "submission.jsonl"),
                     (scratch / "kw_cache" / "exl3_tune" / "coop_autotune_v1.bin", "coop_autotune_v1.bin")):
        if Path(src).is_file():
            shutil.copyfile(src, out / dst)
    sh(["python", "-I", str(p.kit / "check_output.py"), str(input_dir), str(output)], log=out / "check.txt")
    if (Path(input_dir) / "truth.jsonl").is_file() and (output / "submission.jsonl").is_file():
        sh([sys.executable, "-m", "kw.scoring", "--pred", str(output / "submission.jsonl"), "--truth",
            str(Path(input_dir) / "truth.jsonl"), "--idmap", str(p.idmap), "--json", str(out / "score.json")],
           cwd=str(REPO))
    if not strict and (scratch / "kw_cache" / "triton").is_dir():
        shutil.copytree(scratch / "kw_cache" / "triton", p.tcache, dirs_exist_ok=True)
    record = summarize(out, rc, seconds, smi.peak())
    record.update(name=name, strict=strict, env=dict(arm_env))
    (out / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return record


def _load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def summarize(out, rc, seconds, peak):
    """run.json: what the planner asked for (seconds, peak memory, cache hits, new GEMM records) and the call totals."""
    out = Path(out)
    stats = _load(out / "stats.json") or {}
    calls = stats.get("calls") or []
    total = lambda key: round(sum(float(c.get(key) or 0) for c in calls), 2)
    reasons = {}
    for c in calls:
        for k, v in (c.get("stop_reasons") or {}).items():
            reasons[k] = reasons.get(k, 0) + v
    check = (out / "check.txt").read_text(encoding="utf-8", errors="replace") if (out / "check.txt").is_file() else ""
    score = _load(out / "score.json") or {}
    return {"rc": rc, "run_sec": seconds, "smi_peak_mib": peak,
            "torch_max_reserved_gib": stats.get("torch_max_memory_reserved_gib"),
            "model_load_sec": stats.get("model_load_sec"), "ready_sec": stats.get("ready_sec"),
            "calls": len(calls), "loop_sec": total("loop_sec"), "vision_sec": total("vision_sec"),
            "iterations": int(total("iterations")), "new_tokens": int(total("new_tokens")), "stop_reasons": reasons,
            # cached_pages: K/V pages a job took from the prompt cache (with the stashed recurrent state); a page is
            # 256 tokens. cached_tokens counts partial-page matches only, which this recurrent model never makes.
            "cached_pages": int(total("cached_pages_sum")), "reused_tokens": int(total("cached_pages_sum")) * 256,
            "jobs_with_cached_pages": int(total("jobs_with_cached_pages")), "page_metrics": stats.get("page_metrics"),
            "prefix_prime": stats.get("prefix_prime"), "hazards_close_stop": stats.get("hazards_close_stop"),
            "scheduler": stats.get("scheduler"),
            "tune_new_records": (stats.get("tune_cache") or {}).get("new_records"),
            "launcher_builds": len(stats.get("triton_launcher_builds") or []),
            "kit_valid": next((line.strip() for line in check.splitlines() if "유효 결과" in line), None),
            "score": score.get("rule_score"), "notes": stats.get("notes")}


# ----------------------------------------------------------------------------------------------
# setup


def drawn_pictures(folder, n=34):
    """Pictures of rectangles at the sizes big/sandbox_final27.sh draws (never a provided photo). 34 = 16 + 16 + 2."""
    import random
    from PIL import Image, ImageDraw
    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    sizes = [(640, 480), (480, 640), (1280, 960), (800, 600), (1024, 1024), (1600, 900), (720, 1280), (512, 384),
             (4032, 3024), (3024, 4032), (1920, 1080), (300, 200)]
    ids = []
    for i in range(n):
        rng = random.Random(2000 + i)
        w, h = sizes[i % len(sizes)]
        image = Image.new("RGB", (w, h), tuple(rng.randrange(256) for _ in range(3)))
        draw = ImageDraw.Draw(image)
        for _ in range(40):
            x, y = rng.randrange(w), rng.randrange(h)
            draw.rectangle([x, y, x + rng.randrange(20, w // 3 + 21), y + rng.randrange(20, h // 3 + 21)],
                           fill=tuple(rng.randrange(256) for _ in range(3)))
        image_id = f"{0xd0000 + i:032x}"
        image.save(folder / "images" / f"{image_id}.jpg", quality=90)
        ids.append(image_id)
    (folder / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    return ids


def assemble_command(p):
    return [sys.executable, "-m", "big.assemble27", "--out", str(p.folder), "--model-dir", str(p.model),
            "--adapter-dir", str(p.adapter), "--wheel-dir", str(p.wheels),
            "--triton-cache-tar", str(p.inputs / "triton_cache.tar"), "--thresholds", str(p.inputs / "thresholds_all.json"),
            "--hgemm-f16acc", "0", "--tune-cache", str(p.inputs / "coop_autotune_v1.bin"), "--laws", str(p.laws),
            "--settings-bundle", "off", "--link", "hard", "--force"]        # arm a is the v2_det configuration


def setup(p, out_dir, launcher=launch_scoring, assembler=None, warm_arms=WARM_ARMS):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    record: dict = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.time()
    rc = (assembler or (lambda: sh(assemble_command(p), log=out / "assemble.log", cwd=str(REPO))))()
    record["assemble"] = {"rc": rc, "seconds": round(time.time() - t0, 1)}
    if rc != 0:
        (out / "setup.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        return record
    drawn_pictures(p.warm)
    shutil.rmtree(p.tcache, ignore_errors=True)
    p.tcache.mkdir(parents=True)
    with tarfile.open(p.folder / "triton_cache.tar") as tar:
        tar.extractall(p.tcache, filter="data")
    record["tcache_files_shipped"] = sum(1 for f in p.tcache.rglob("*") if f.is_file())
    for d in (p.warm, p.bench, REPO):
        _chmod_folder(d, writable=True)
    record["warm"] = {}
    for arm in warm_arms:
        r = run_main(p, f"warm_{arm}", p.warm, ARMS[arm], False, out / f"warm_{arm}", launcher=launcher, timeout_sec=600)
        record["warm"][arm] = {k: r.get(k) for k in ("rc", "run_sec", "launcher_builds", "tune_new_records", "kit_valid")}
    files = sorted(f for f in p.tcache.rglob("*") if f.is_file())
    record["tcache_files_after_warm"] = len(files)
    tmp = p.folder / "triton_cache.tar.new"
    with tarfile.open(tmp, "w") as tar:
        for f in files:
            tar.add(f, arcname=str(f.relative_to(p.tcache)))
    os.replace(tmp, p.folder / "triton_cache.tar")
    record["triton_cache_tar_sha256"] = sha256(p.folder / "triton_cache.tar")
    record["seconds"] = round(time.time() - t0, 1)
    record["ok"] = all(v["rc"] == 0 for v in record["warm"].values())
    (out / "setup.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return record


def evict(p, out):
    """The page cache before a timed run: the image's libraries, CUDA and the photos, then the folder
    (big/sandbox_final27.sh step 4). cache_evicted.json says whether the folder's eviction worked."""
    libs = subprocess.run(["python", "-c", "import os, site; print(' '.join(sorted({os.path.realpath(p) for p in "
                           "site.getsitepackages() if os.path.isdir(p)})))"], capture_output=True, text=True).stdout.split()
    cuda = os.path.realpath("/usr/local/cuda")
    tool = str(REPO / "big" / "page_cache27.py")
    sh(["python", tool, "evict", "--json", str(out / "cache_evicted_image.json"), *libs, cuda, str(p.bench)],
       log=out / "cache_evict_image.txt")
    sh(["python", tool, "evict", "--json", str(out / "cache_evicted.json"), str(p.folder)], log=out / "cache_evict.txt")
    return (_load(out / "cache_evicted.json") or {}).get("evicted")


def run_arm(p, arm, rep, out_dir, launcher=launch_scoring, evictor=evict):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not (p.folder / "main.py").is_file():
        raise SystemExit("no submission folder: the time_setup step has not run")
    evicted = evictor(p, out)
    record = run_main(p, f"{arm}{rep}", p.bench, ARMS[arm], True, out, launcher=launcher)
    record.update(arm=arm, rep=rep, first_read=evicted)
    (out / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return record


# ----------------------------------------------------------------------------------------------
# compare


def _rows(path):
    rows = {}
    if Path(path).is_file():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("image_id"):
                    rows[r["image_id"]] = r
    return rows


def _logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p) - math.log1p(-p)


def until_hazards_close(text):
    """The text up to the hazards array's close, closed with "}" (what the hazards stop writes); the text itself
    when there is no such array."""
    from big.exl3gen import HazardsCloseTracker
    if not isinstance(text, str):
        return text
    cut = HazardsCloseTracker().feed(text)
    return text if cut is None else text[:cut] + "}"


def compare_pair(ref_dir, run_dir, hazards_stop=False):
    """What differs between two runs' outputs. hazards_stop (the run stopped hazard photos, the reference did not):
    on a photo the run's line has codes for, the reference text is compared up to its hazards close."""
    ref_dir, run_dir = Path(ref_dir), Path(run_dir)
    a_sub, b_sub = _rows(ref_dir / "submission.jsonl"), _rows(run_dir / "submission.jsonl")
    a_raw, b_raw = _rows(ref_dir / "raw.jsonl"), _rows(run_dir / "raw.jsonl")
    both = sorted(set(a_sub) & set(b_sub))
    codes = lambda r: sorted((r.get("hazards") or {}).keys()) if isinstance(r.get("hazards"), dict) else r.get("hazards")
    probs_differ, max_gap, texts_differ = 0, 0.0, 0
    for i in sorted(set(a_raw) & set(b_raw)):
        pa, pb = a_raw[i].get("header_probs") or {}, b_raw[i].get("header_probs") or {}
        if pa != pb:
            probs_differ += 1
            for code in set(pa) & set(pb):
                max_gap = max(max_gap, abs(_logit(pa[code]) - _logit(pb[code])))
        ta, tb = a_raw[i].get("text"), b_raw[i].get("text")
        if hazards_stop and codes(b_sub.get(i) or {}):
            ta = until_hazards_close(ta)
        texts_differ += ta != tb
    return {"submission_bytes_identical": (ref_dir / "submission.jsonl").is_file()
            and (ref_dir / "submission.jsonl").read_bytes() == (run_dir / "submission.jsonl").read_bytes(),
            "lines": len(b_sub), "only_in_one": len(set(a_sub) ^ set(b_sub)),
            "lines_differ": sum(a_sub[i] != b_sub[i] for i in both),
            "codes_differ": sum(codes(a_sub[i]) != codes(b_sub[i]) for i in both),
            "header_probs_lines_differ": probs_differ, "header_max_abs_dlogit": round(max_gap, 6),
            "text_lines_differ": texts_differ, "text_compared_up_to_hazards_close": bool(hazards_stop)}


def compare(out_root, ref="a1", runs=None):
    """compare.json: every timed run against the reference run, each arm's runs against each other, and the table."""
    out_root = Path(out_root)
    found = {}
    for d in sorted(out_root.glob("time_*")):
        r = _load(d / "run.json")
        if r and r.get("arm") and (d / "submission.jsonl").is_file():
            found[f"{r['arm']}{r['rep']}"] = (d, r)
    if runs:
        found = {k: v for k, v in found.items() if k in runs}
    if ref not in found:              # e.g. a1 failed: the other run of the same arm stands in
        stand_in = sorted(k for k in found if k[:1] == ref[:1])
        ref = stand_in[0] if stand_in else ref
    result = {"reference": ref, "vs_reference": {}, "within_arm": {}, "table": []}
    if ref in found:
        for name, (d, r) in found.items():
            if name != ref:
                result["vs_reference"][name] = compare_pair(found[ref][0], d, hazards_stop=r["arm"] in HAZARD_STOP_ARMS
                                                            and found[ref][1]["arm"] not in HAZARD_STOP_ARMS)
    by_arm = {}
    for name, (d, r) in found.items():
        by_arm.setdefault(r["arm"], []).append(name)
    for arm, names in sorted(by_arm.items()):
        names.sort()
        for other in names[1:]:
            result["within_arm"][f"{names[0]}~{other}"] = compare_pair(found[names[0]][0], found[other][0])
    for arm, names in sorted(by_arm.items()):
        rs = [found[n][1] for n in sorted(names)]
        secs = [r["run_sec"] for r in rs if r.get("rc") == 0]
        result["table"].append({"arm": arm, "runs": len(rs), "run_sec": secs,
                                "run_sec_mean": round(sum(secs) / len(secs), 1) if secs else None,
                                "loop_sec": [r.get("loop_sec") for r in rs], "peak_mib": max((r.get("smi_peak_mib") or 0)
                                                                                           for r in rs) or None,
                                "launcher_builds": [r.get("launcher_builds") for r in rs],
                                "tune_new_records": [r.get("tune_new_records") for r in rs],
                                "jobs_with_cached_pages": [r.get("jobs_with_cached_pages") for r in rs],
                                "first_read": [r.get("first_read") for r in rs], "score": [r.get("score") for r in rs]})
    (out_root / "compare.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--work", type=Path, default=WORK)
    s.add_argument("--warm-arms", default=",".join(WARM_ARMS), help="comma-separated arms to warm up (default b,c,d,e)")
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=sorted(ARMS), required=True)
    r.add_argument("--rep", type=int, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--work", type=Path, default=WORK)
    c = sub.add_parser("compare")
    c.add_argument("--out", type=Path, required=True, help="the job's out folder (holds time_* step folders)")
    c.add_argument("--ref", default="a1")
    args = ap.parse_args(argv)
    if args.cmd == "setup":
        arms = tuple(a for a in args.warm_arms.split(",") if a)
        if not set(arms) <= set(ARMS):
            raise SystemExit(f"--warm-arms: unknown arm in {arms}")
        record = setup(Paths(args.work), args.out, warm_arms=arms)
        print(json.dumps({k: record.get(k) for k in ("assemble", "warm", "ok", "seconds")}))
        return 0 if record.get("ok") else 1
    if args.cmd == "run":
        record = run_arm(Paths(args.work), args.arm, args.rep, args.out)
        print(json.dumps({k: record.get(k) for k in ("rc", "run_sec", "smi_peak_mib", "launcher_builds",
                                                     "tune_new_records", "jobs_with_cached_pages", "first_read")}))
        return 0 if record.get("rc") == 0 else 1
    result = compare(args.out, args.ref)
    print(json.dumps(result["table"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
