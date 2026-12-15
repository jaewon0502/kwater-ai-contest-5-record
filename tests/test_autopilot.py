"""Mac harness for colab/autopilot.py, the Colab job runner that deletes the paid runtime when nothing runs.

The autopilot is exec'd the way the Colab scratch cell does it (exec(open(...).read()) with __name__ ==
"__main__") in a subprocess, against a fake repo in tmp_path. The fake colab/run_expB.sh and
colab/run_infer_val.sh keep the real scripts' arguments, run names, log and pid paths, stop mode,
nohup + setsid detaching and completion files, but launch a small worker whose behaviour per job and per
attempt comes from a JSON plan (ok, fail-fast, fail-after-output, hang, nonzero start rc, garbage start
output). macOS has no setsid binary, so a shim on PATH does what util-linux setsid does for a background job
(setsid() in place, then exec). A fake google.colab package records drive.flush_and_unmount and
runtime.unassign together with the job processes that were still alive at that moment; unassign then kills
them and ends the kernel process, as deleting the VM would (FAKE_COLAB_UNASSIGN_RETURNS=1 makes it
return instead).

The real-script tests copy the real colab/run_expB.sh and colab/run_infer_val.sh into the fake repo and
point PY at the same worker, to check the autopilot against the real interface.

What the autopilot must never do: delete the runtime while a job process lives or before results are on
Drive, keep the runtime alive with nothing to do, loop forever, or crash the cell.

Fast tests run by default. Tests that wait on the autopilot's 5 s pause before unassign, or on hang and kill
timers, are marked slow:  pytest -m "slow or not slow" tests/test_autopilot.py
"""

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[1]
# AUTOPILOT_UNDER_TEST points the harness at another copy (e.g. a snapshot taken before a fix).
AUTOPILOT = Path(os.environ.get("AUTOPILOT_UNDER_TEST", CODE / "colab" / "autopilot.py"))
REAL_EXPB = CODE / "colab" / "run_expB.sh"
REAL_INFER = CODE / "colab" / "run_infer_val.sh"
PY = sys.executable
FMT = "v1h_v1c"
DEFAULT_ORDER = ["train:none", "bench:3",
                 "train:0", "infer:0:3", "infer:0:2",
                 "train:1", "infer:1:3", "infer:1:2",
                 "train:2", "infer:2:3", "infer:2:2"]
END_EVENTS = ("worker_done", "worker_exit", "worker_term")

# ------------------------------------------------------------------------------------------------
# Files written into tmp_path
# ------------------------------------------------------------------------------------------------

FAKECTL = r'''
"""Fake job control for tests/test_autopilot.py: attempt counter, planned behaviour, worker, event log."""
import json, os, signal, sys, time
from pathlib import Path

HOME = Path(__file__).resolve().parent
PLAN, EVENTS, COUNTS = HOME / "plan.json", HOME / "events.jsonl", HOME / "counts.json"


def event(kind, job, **fields):
    rec = {"t": time.time(), "event": kind, "job": job, "pid": os.getpid(), **fields}
    with open(EVENTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def spec(job, attempt):
    try:
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        plan = {}
    seq = plan.get(job, [])
    s = seq[attempt - 1] if 0 < attempt <= len(seq) else plan.get("_default", "ok")
    return {"b": s} if isinstance(s, str) else dict(s)


def next_attempt(job):
    counts = json.loads(COUNTS.read_text()) if COUNTS.exists() else {}
    counts[job] = counts.get(job, 0) + 1
    COUNTS.write_text(json.dumps(counts))
    return counts[job]


def begin(job):
    attempt = next_attempt(job)
    s = spec(job, attempt)
    event("start", job, attempt=attempt, spec=s)
    print(f"B={s.get('b', 'ok')}; ATTEMPT={attempt}; DELAY={s.get('start_delay', 0)}; "
          f"GARBAGE={1 if s.get('garbage') else 0}")


def work(job, attempt, done_path):
    attempt = int(attempt)
    s = spec(job, attempt)
    b = s.get("b", "ok")

    def on_term(signum, frame):
        event("worker_term", job, attempt=attempt, signal=signum)
        os._exit(128 + signum)

    signal.signal(signal.SIGTERM, on_term)
    event("worker_start", job, attempt=attempt, pgid=os.getpgid(0), sid=os.getsid(0),
          pythonpath=os.environ.get("PYTHONPATH", ""), alloc=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
    secs = float(s.get("secs", 0.5 if b in ("ok", "fail_after_output") else 120))
    if b == "fail_fast":
        print("오류: 가짜 작업이 바로 실패했습니다", flush=True)
        event("worker_exit", job, attempt=attempt, rc=1)
        sys.exit(1)
    if b == "hang":
        print("모델 로드 중 (이후 출력 없음)", flush=True)
        time.sleep(secs)
        event("worker_exit", job, attempt=attempt, rc=1, note="hang ended by itself")
        sys.exit(1)
    end, step = time.time() + secs, 0
    while time.time() < end:
        print("train " + json.dumps({"step": step, "job": job, "attempt": attempt}), flush=True)
        step += 1
        time.sleep(0.1)
    if b == "fail_after_output":
        print("Traceback (most recent call last):\nRuntimeError: 가짜 CUDA out of memory", flush=True)
        event("worker_exit", job, attempt=attempt, rc=1)
        sys.exit(1)
    done = Path(done_path)
    done.parent.mkdir(parents=True, exist_ok=True)
    summary = {"job": job, "attempt": attempt}
    if job.startswith("train"):
        # like kw.train_lora: each epoch adapter is tarred into the Drive mirror before the summary is written,
        # unless the plan says the mirror copy fails ("mirror_fail")
        mirror = Path(os.environ["KW_PERSIST"]) / "ckpt" / done.parent.name
        for epoch in (1, 2, 3):
            (done.parent / f"epoch-{epoch}").mkdir(exist_ok=True)
            (done.parent / f"epoch-{epoch}" / "adapter_model.safetensors").write_bytes(b"fake")
            if b != "mirror_fail":
                mirror.mkdir(parents=True, exist_ok=True)
                (mirror / f"epoch-{epoch}.tar").write_bytes(b"fake tar")
            else:
                print("주의: 보관 폴더에 쓰지 못했습니다 (가짜)", flush=True)
        summary["adapters"] = ["epoch-1", "epoch-2", "epoch-3"]
    done.write_text(json.dumps(summary) + "\n", encoding="utf-8")
    print("TRAIN_COMPLETE {}" if job.startswith("train") else "INFER_DONE", flush=True)
    event("worker_done", job, attempt=attempt)


def pywork(argv):
    """PY for the real scripts: python3 -m kw.train_lora ... | python3 -m kw.infer_val ..."""
    module = argv[argv.index("-m") + 1]

    def opt(name):
        return argv[argv.index(name) + 1] if name in argv else None

    if module == "kw.train_lora":
        job = f"train:{opt('--holdout')}"
        done = Path(opt("--out")) / "training_summary.json"
    elif module == "kw.infer_val":
        epoch = Path(opt("--adapter")).name.split("-", 1)[1]
        job = f"bench:{epoch}" if "--no-score" in argv else f"infer:{opt('--fold')}:{epoch}"
        done = Path(opt("--out")) / "summary.json"
    else:
        print(f"가짜 python: 모르는 호출 {argv}", flush=True)
        sys.exit(2)
    attempt = next_attempt(job)
    s = spec(job, attempt)
    event("start", job, attempt=attempt, spec=s, via="real_script")
    if s.get("b", "ok").startswith("rc"):
        print("가짜 python: 시작 거부", flush=True)
        sys.exit(int(s["b"][2:]))
    work(job, attempt, str(done))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "begin":
        begin(sys.argv[2])
    elif cmd == "work":
        work(*sys.argv[2:5])
    elif cmd == "event":
        event(sys.argv[3], sys.argv[2])
    elif cmd == "pywork":
        pywork(sys.argv[2:])
    else:
        sys.exit(f"unknown command {cmd}")
'''

FAKE_EXPB = r'''#!/usr/bin/env bash
# Fake colab/run_expB.sh for tests/test_autopilot.py: the real script's arguments, run name, log and pid
# file, stop mode and nohup + setsid detaching, with a planned worker in place of kw.train_lora.
set -euo pipefail
FOLD="${1:?fold}"
MODE="${2:-start}"
KW_RUNS="${KW_RUNS:-/content/runs}"
KW_FMT="${KW_FMT:-v1h_v1c}"
if [ "$FOLD" = "none" ]; then NAME="expB_${KW_FMT}_all"; else NAME="expB_${KW_FMT}_f${FOLD}"; fi
NAME="${NAME}${KW_TAG:+_$KW_TAG}"
RUN="$KW_RUNS/$NAME"
LOG="$RUN/train.log"
PID_FILE="$RUN/train.pid"
JOB="train:$FOLD${KW_TAG:+@$KW_TAG}"
alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }
case "$MODE" in
  stop)
    @CTL@ event "$JOB" stop_cmd
    if alive; then kill "$(cat "$PID_FILE")"; echo "종료 신호를 보냈습니다 (pid $(cat "$PID_FILE"))"; else echo "돌고 있는 학습이 없습니다"; fi
    exit 0 ;;
  start) ;;
  *) echo "모르는 동작: $MODE (start, stop)"; exit 2 ;;
esac
mkdir -p "$RUN"
if alive; then echo "이미 학습 중입니다 (pid $(cat "$PID_FILE"))"; exit 0; fi
eval "$(@CTL@ begin "$JOB")"
[ "$DELAY" = "0" ] || sleep "$DELAY"
case "$B" in rc*) echo "없습니다: 가짜 준비물 (시작 거부)"; exit "${B#rc}" ;; esac
if command -v setsid >/dev/null 2>&1; then
  nohup setsid @CTL@ work "$JOB" "$ATTEMPT" "$RUN/training_summary.json" >> "$LOG" 2>&1 < /dev/null &
else
  nohup @CTL@ work "$JOB" "$ATTEMPT" "$RUN/training_summary.json" >> "$LOG" 2>&1 < /dev/null &
fi
echo $! > "$PID_FILE"
echo "학습을 분리 프로세스로 띄웠습니다 (pid $(cat "$PID_FILE")). 로그: $LOG"
if [ "$GARBAGE" = "1" ]; then printf 'progress \xff\xfe\n'; fi
'''

FAKE_INFER = r'''#!/usr/bin/env bash
# Fake colab/run_infer_val.sh for tests/test_autopilot.py: the real script's arguments, run and output
# names, log and pid file, detached __body and copy to $KW_PERSIST/runs/<name>/<out>/, with a planned worker
# in place of kw.infer_val. The __body re-exec uses an absolute path so leftover checks can find it.
set -euo pipefail
TARGET="${1:?target}"
EPOCH="${2:?epoch}"
MODE="${3:-start}"
KW_RUNS="${KW_RUNS:-/content/runs}"
KW_PERSIST="${KW_PERSIST:-/content/persist}"
export KW_PERSIST KW_RUNS
KW_FMT="${KW_FMT:-v1h_v1c}"
if [ "$TARGET" = "bench200" ]; then
  NAME="${KW_ADAPTER_RUN:-expB_${KW_FMT}_all${KW_TAG:+_$KW_TAG}}"
  OUT_NAME="bench200_e${EPOCH}${KW_OUT_TAG:+_$KW_OUT_TAG}"
  JOB="bench:$EPOCH"
else
  NAME="expB_${KW_FMT}_f${TARGET}${KW_TAG:+_$KW_TAG}"
  OUT_NAME="val_e${EPOCH}${KW_OUT_TAG:+_$KW_OUT_TAG}"
  JOB="infer:$TARGET:$EPOCH"
fi
RUN="$KW_RUNS/$NAME"
OUT="$RUN/$OUT_NAME"
LOG="$RUN/$OUT_NAME.log"
PID_FILE="$RUN/$OUT_NAME.pid"
KEEP="$KW_PERSIST/runs/$NAME/$OUT_NAME"
alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }
case "$MODE" in
  start|__body) ;;
  *) echo "모르는 동작: $MODE (start)"; exit 2 ;;
esac
mkdir -p "$RUN"
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
if [ "$MODE" = "start" ]; then
  if alive; then echo "이미 추론 중입니다 (pid $(cat "$PID_FILE"))"; exit 0; fi
  eval "$(@CTL@ begin "$JOB")"
  [ "$DELAY" = "0" ] || sleep "$DELAY"
  case "$B" in rc*) echo "어댑터가 없습니다: 가짜 (시작 거부)"; exit "${B#rc}" ;; esac
  if command -v setsid >/dev/null 2>&1; then
    nohup setsid bash "$SELF" "$TARGET" "$EPOCH" __body "$ATTEMPT" >> "$LOG" 2>&1 < /dev/null &
  else
    nohup bash "$SELF" "$TARGET" "$EPOCH" __body "$ATTEMPT" >> "$LOG" 2>&1 < /dev/null &
  fi
  echo $! > "$PID_FILE"
  echo "추론을 분리 프로세스로 띄웠습니다 (pid $(cat "$PID_FILE")). 로그: $LOG"
  if [ "$GARBAGE" = "1" ]; then printf 'progress \xff\xfe\n'; fi
  exit 0
fi
ATTEMPT="${4:?attempt}"
STATUS=0
@CTL@ work "$JOB" "$ATTEMPT" "$OUT/summary.json" || STATUS=$?
if [ -f "$OUT/summary.json" ]; then
  mkdir -p "$KEEP"
  cp -R "$OUT/." "$KEEP/"
  echo "결과를 보관 폴더로 복사했습니다: $KEEP"
fi
echo "INFER_VAL_EXIT $STATUS"
exit "$STATUS"
'''

# util-linux setsid, as used by the real scripts on a background job: setsid() in place, then exec.
SETSID_SHIM = r'''
import os, sys
try:
    os.setsid()
except OSError:
    pass
os.execvp(sys.argv[1], sys.argv[1:])
'''

RUNNER = r'''
"""A Colab scratch cell: exec(open(autopilot).read()). A SystemExit is shown by IPython, not fatal."""
import sys, traceback
path = sys.argv[1]
cell_globals = {"__name__": "__main__", "__builtins__": __builtins__}
try:
    exec(compile(open(path, encoding="utf-8").read(), path, "exec"), cell_globals)
except SystemExit as exc:
    print(f"CELL_SYSTEMEXIT {exc.code}", flush=True)
    sys.exit(0)
except BaseException:
    print("CELL_CRASH", flush=True)
    traceback.print_exc()
    sys.stdout.flush()
    sys.exit(3)
print("CELL_DONE", flush=True)
'''

COLAB_REC = r'''
"""Fake google.colab recorder: which job processes were alive at each call."""
import json, os, signal, subprocess, time
from pathlib import Path

EVENTS = Path(@EVENTS@)
CALLS = Path(@CALLS@)
ROOT = @ROOT@


def _proc(pid):
    out = subprocess.run(["ps", "-o", "stat=,command=", "-p", str(pid)], capture_output=True, text=True).stdout
    return out.strip()


def alive_jobs():
    pids = {}
    if EVENTS.exists():
        for line in EVENTS.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["event"] == "worker_start":
                pids[rec["pid"]] = rec["job"]
    runs = Path(os.environ.get("KW_RUNS", "/nonexistent"))
    for pid_file in runs.glob("*/*.pid"):
        try:
            pids.setdefault(int(pid_file.read_text().strip()), f"{pid_file.parent.name}/{pid_file.name}")
        except (OSError, ValueError):
            pass
    alive = []
    for pid, job in sorted(pids.items()):
        info = _proc(pid)
        if info and not info.split()[0].startswith("Z"):
            alive.append({"pid": pid, "job": job, "ps": info[:200]})
    return alive


def record(call, kill=False):
    alive = alive_jobs()
    with open(CALLS, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "call": call, "alive": alive}, ensure_ascii=False) + "\n")
    if kill:   # deleting the VM takes every process with it
        for a in alive:
            if ROOT in a["ps"] or "run_infer_val.sh" in a["ps"] or "run_expB.sh" in a["ps"]:
                try:
                    os.kill(a["pid"], signal.SIGKILL)
                except OSError:
                    pass
    if os.environ.get("FAKE_COLAB_FAIL") == call:
        raise RuntimeError(f"가짜 {call} 실패")
    if kill and os.environ.get("FAKE_COLAB_UNASSIGN_RETURNS") != "1":
        print("FAKE_VM_DELETED", flush=True)   # the kernel goes with the VM
        os._exit(0)
'''


def job_paths(job, runs, persist):
    """The autopilot's describe(): command, log, pid and completion file of a job."""
    parts = job.split(":")
    if parts[0] == "train":
        name = f"expB_{FMT}_all" if parts[1] == "none" else f"expB_{FMT}_f{parts[1]}"
        run = runs / name
        return {"cmd": ["bash", "colab/run_expB.sh", parts[1]], "run": run, "log": run / "train.log",
                "pid": run / "train.pid", "done": run / "training_summary.json"}
    if parts[0] == "bench":
        name, out, cmd = f"expB_{FMT}_all", f"bench200_e{parts[1]}", ["bench200", parts[1]]
    else:
        name, out, cmd = f"expB_{FMT}_f{parts[1]}", f"val_e{parts[2]}", [parts[1], parts[2]]
    run = runs / name
    return {"cmd": ["bash", "colab/run_infer_val.sh", *cmd], "run": run, "log": run / f"{out}.log",
            "pid": run / f"{out}.pid", "done": persist / "runs" / name / out / "summary.json"}


# ------------------------------------------------------------------------------------------------
# Harness
# ------------------------------------------------------------------------------------------------

class StatusWatcher(threading.Thread):
    """Reads status.json as fast as it can while the autopilot runs; every read must be valid JSON."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path, self.reads, self.errors, self.states = path, 0, [], []
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                raw = self.path.read_bytes()
            except OSError:
                raw = None
            if raw is not None:
                self.reads += 1
                try:
                    state = json.loads(raw.decode("utf-8")).get("state")
                    if not self.states or self.states[-1] != state:
                        self.states.append(state)
                except ValueError as exc:
                    self.errors.append(f"{exc}: {raw[:120]!r}")
            time.sleep(0.003)

    def stop(self):
        self._halt.set()
        self.join(2)


@dataclass
class Trigger:
    when: object        # callable(harness) -> bool
    do: object          # callable(harness, proc)
    fired_at: float = None


@dataclass
class Result:
    rc: int
    out: str
    t0: float
    elapsed: float
    status: dict
    watcher: StatusWatcher
    events: list
    calls: list
    aplog: str

    def starts(self):
        """Jobs started while this autopilot ran, in order."""
        return [e["job"] for e in self.events if e["event"] == "start" and e["t"] >= self.t0]

    def results(self):
        return {r["job"]: r for r in (self.status or {}).get("results", [])}

    def calls_named(self, name):
        return [c for c in self.calls if c["call"] == name]

    def tail(self, n=40):
        return "\n".join(self.out.splitlines()[-n:])


class Harness:
    def __init__(self, root, real_scripts=False):
        self.root = Path(root)
        self.repo, self.runs, self.persist = self.root / "repo", self.root / "runs", self.root / "persist"
        self.fake, self.bin, self.colab_pkg = self.root / "fake", self.root / "bin", self.root / "fakecolab"
        self.stop_file = self.persist / "AUTOPILOT_STOP"
        self.status_file = self.persist / "autopilot" / "status.json"
        self.events_file, self.calls_file = self.fake / "events.jsonl", self.fake / "colab_calls.jsonl"
        self.procs, self.extra_env, self.n_runs = [], {}, 0
        for d in (self.repo / "colab", self.runs, self.persist, self.fake, self.bin,
                  self.colab_pkg / "google" / "colab"):
            d.mkdir(parents=True, exist_ok=True)
        ctl = self.fake / "fakectl.py"
        ctl.write_text(FAKECTL, encoding="utf-8")
        ctl_cmd = f"{shlex.quote(PY)} {shlex.quote(str(ctl))}"
        if real_scripts:
            shutil.copy(REAL_EXPB, self.repo / "colab" / "run_expB.sh")
            shutil.copy(REAL_INFER, self.repo / "colab" / "run_infer_val.sh")
            fakepy = self.bin / "fake-python3"
            fakepy.write_text(f"#!/bin/bash\nexec {ctl_cmd} pywork \"$@\"\n", encoding="utf-8")
            fakepy.chmod(0o755)
            data, model = self.root / "kw_data", self.root / "model"
            for f in (data / "train_fmt" / FMT / "train.jsonl", data / "val" / "idmap.csv",
                      model / "config.json", self.root / "folds.json"):
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text("{}\n", encoding="utf-8")
            self.extra_env = {"PY": str(fakepy), "KW_RAW_DIR": str(self.root), "KW_DATA_DIR": str(data),
                              "KW_MODEL": str(model), "KW_FOLDS": str(self.root / "folds.json")}
        else:
            (self.repo / "colab" / "run_expB.sh").write_text(FAKE_EXPB.replace("@CTL@", ctl_cmd), encoding="utf-8")
            (self.repo / "colab" / "run_infer_val.sh").write_text(FAKE_INFER.replace("@CTL@", ctl_cmd),
                                                                    encoding="utf-8")
        shim = self.fake / "setsid_shim.py"
        shim.write_text(SETSID_SHIM, encoding="utf-8")
        (self.bin / "setsid").write_text(f"#!/bin/bash\nexec {shlex.quote(PY)} {shlex.quote(str(shim))} \"$@\"\n",
                                         encoding="utf-8")
        (self.bin / "setsid").chmod(0o755)
        self.runner = self.fake / "runner.py"
        self.runner.write_text(RUNNER, encoding="utf-8")
        pkg = self.colab_pkg / "google"
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "colab" / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "colab" / "_rec.py").write_text(
            COLAB_REC.replace("@EVENTS@", repr(str(self.events_file))).replace("@CALLS@", repr(str(self.calls_file)))
            .replace("@ROOT@", repr(str(self.root))), encoding="utf-8")
        (pkg / "colab" / "drive.py").write_text(
            "from . import _rec\n\ndef flush_and_unmount(timeout_ms=24 * 60 * 60 * 1000):\n"
            "    _rec.record('flush_and_unmount')\n", encoding="utf-8")
        (pkg / "colab" / "runtime.py").write_text(
            "from . import _rec\n\ndef unassign():\n    _rec.record('unassign', kill=True)\n", encoding="utf-8")
        self.plan({})

    # ---- setup helpers ----------------------------------------------------------------------------
    def plan(self, mapping):
        (self.fake / "plan.json").write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")

    def paths(self, job):
        return job_paths(job, self.runs, self.persist)

    def env(self, **over):
        e = {k: v for k, v in os.environ.items()
             if not k.startswith(("KW_", "AP_", "PYTORCH_", "FAKE_")) and k not in ("PYTHONPATH", "PY")}
        e.update(KW_REPO=str(self.repo), KW_RUNS=str(self.runs), KW_PERSIST=str(self.persist),
                 AP_POLL="0.2", AP_HANG_MIN="0.03", AP_SHUTDOWN="0", PYTHONDONTWRITEBYTECODE="1",
                 PYTHONIOENCODING="utf-8", PYTHONPATH=str(self.colab_pkg),
                 PATH=f"{self.bin}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
                 # Colab-only parts off by default: package check, kw_env.sh, the watchdog process, local files
                 AP_WATCHDOG="0", AP_EXPECT_VERSIONS="", AP_ENV_FILE="", AP_LOCAL_DIR=str(self.root / "local"))
        e.update(self.extra_env)
        if self.extra_env:
            e["AP_KEEP_ENV"] = ",".join(sorted(self.extra_env))
        for k, v in over.items():
            if v is None:
                e.pop(k, None)
            else:
                e[k] = str(v)
        return e

    def mark_done(self, job):
        done = self.paths(job)["done"]
        done.parent.mkdir(parents=True, exist_ok=True)
        if job.startswith("train"):
            # like kw.train_lora: epoch adapters, their tars in the Drive mirror, then the summary
            mirror = self.persist / "ckpt" / done.parent.name
            mirror.mkdir(parents=True, exist_ok=True)
            for epoch in (1, 2, 3):
                (done.parent / f"epoch-{epoch}").mkdir(exist_ok=True)
                (done.parent / f"epoch-{epoch}" / "adapter_model.safetensors").write_bytes(b"fake")
                (mirror / f"epoch-{epoch}.tar").write_bytes(b"fake tar")
            done.write_text('{"fake": "done before the autopilot", "adapters": ["epoch-1", "epoch-2", "epoch-3"]}\n',
                            encoding="utf-8")
            return
        done.write_text('{"fake": "done before the autopilot"}\n', encoding="utf-8")

    def prelaunch(self, job, **env):
        """Start a job the way a notebook cell does, before the autopilot runs (it must adopt it)."""
        proc = subprocess.run(self.paths(job)["cmd"], cwd=self.repo, env=self.env(**env), capture_output=True,
                              text=True, timeout=30)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        key = job + (f"@{env['KW_TAG']}" if env.get("KW_TAG") else "")
        self.wait_for(lambda: self.has_event("worker_start", key), 10, f"{key} worker did not start")

    # ---- observation helpers ------------------------------------------------------------------------
    def events(self):
        if not self.events_file.exists():
            return []
        return [json.loads(line) for line in self.events_file.read_text(encoding="utf-8").splitlines() if line]

    def calls(self):
        if not self.calls_file.exists():
            return []
        return [json.loads(line) for line in self.calls_file.read_text(encoding="utf-8").splitlines() if line]

    def has_event(self, kind, job):
        return any(e["event"] == kind and e["job"] == job for e in self.events())

    def log_lines(self, job):
        try:
            return len(self.paths(job)["log"].read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            return 0

    def aplog(self):
        try:
            return (self.persist / "autopilot" / "autopilot.log").read_text(encoding="utf-8")
        except OSError:
            return ""

    @staticmethod
    def wait_for(cond, timeout, message):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if cond():
                return
            time.sleep(0.05)
        raise AssertionError(message)

    def worker_pgids(self):
        return {e["pgid"] for e in self.events() if e["event"] == "worker_start"}

    def our_processes(self):
        out = subprocess.run(["ps", "axww", "-o", "pid=,ppid=,pgid=,stat=,command="], capture_output=True,
                             text=True).stdout
        pgids, found = self.worker_pgids(), []
        for line in out.splitlines():
            parts = line.split(None, 4)
            if len(parts) < 5 or int(parts[0]) == os.getpid():
                continue
            pid, ppid, pgid, stat, cmd = int(parts[0]), int(parts[1]), int(parts[2]), parts[3], parts[4]
            ours = str(self.root) in cmd or (pgid in pgids and any(k in cmd for k in ("run_expB.sh", "run_infer_val.sh",
                                                                                         "fakectl", "fake-python3")))
            if ours:
                found.append({"pid": pid, "ppid": ppid, "pgid": pgid, "stat": stat, "cmd": cmd[-300:]})
        return found

    def alive_job_processes(self):
        return [p for p in self.our_processes() if "Z" not in p["stat"] and "runner.py" not in p["cmd"]]

    def assert_no_leftovers(self, grace=2.0):
        deadline = time.time() + grace
        while time.time() < deadline and self.alive_job_processes():
            time.sleep(0.1)
        left = self.alive_job_processes()
        assert not left, f"job processes still running after the autopilot finished: {left}"

    def zombies(self):
        out = subprocess.run(["ps", "axww", "-o", "pid=,ppid=,stat=,command="], capture_output=True, text=True).stdout
        mine = []
        for line in out.splitlines():
            parts = line.split(None, 3)
            if len(parts) >= 3 and int(parts[1]) == os.getpid() and "Z" in parts[2]:
                mine.append(line.strip())
        return mine + [f"{p['pid']} {p['stat']} {p['cmd']}" for p in self.our_processes() if "Z" in p["stat"]]

    def cleanup(self):
        """Kill the autopilot and every job process this test left behind. Returns what was killed."""
        for p in self.procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
                p.wait(5)
        killed, own_group = [], os.getpgid(0)
        for _ in range(50):
            left = [p for p in self.our_processes() if "Z" not in p["stat"]]
            if not left:
                break
            for p in left:
                killed.append(p)
                if p["pgid"] != own_group:
                    try:
                        os.killpg(p["pgid"], signal.SIGKILL)
                    except OSError:
                        pass
                try:
                    os.kill(p["pid"], signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.1)
        for d in self.persist.rglob("*"):
            if d.is_dir() and not os.access(d, os.R_OK | os.X_OK):
                d.chmod(0o755)
        return killed

    # ---- running the autopilot ---------------------------------------------------------------------
    def run(self, timeout=60, triggers=(), **env):
        self.n_runs += 1
        out_path = self.root / f"autopilot_out_{self.n_runs}.txt"
        watcher = StatusWatcher(self.status_file)
        watcher.start()
        t0 = time.time()
        with open(out_path, "wb") as out:
            proc = subprocess.Popen([PY, str(self.runner), str(AUTOPILOT)], cwd=self.root, env=self.env(**env),
                                    stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        self.procs.append(proc)
        pending = list(triggers)
        try:
            while proc.poll() is None:
                if time.time() - t0 > timeout:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    raise AssertionError(f"autopilot still running after {timeout}s (endless wait or loop?)\n"
                                         + out_path.read_text(encoding="utf-8", errors="replace")[-3000:])
                for trig in list(pending):
                    if trig.when(self):
                        trig.fired_at = time.time()
                        trig.do(self, proc)
                        pending.remove(trig)
                time.sleep(0.02)
        finally:
            watcher.stop()
        try:
            status = json.loads(self.status_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            status = None
        return Result(rc=proc.returncode, out=out_path.read_text(encoding="utf-8", errors="replace"), t0=t0,
                      elapsed=time.time() - t0, status=status, watcher=watcher, events=self.events(),
                      calls=self.calls(), aplog=self.aplog())


@pytest.fixture
def h(tmp_path):
    harness = Harness(tmp_path)
    yield harness
    harness.cleanup()
    assert not harness.zombies(), f"zombie processes after the test: {harness.zombies()}"


@pytest.fixture
def real(tmp_path):
    harness = Harness(tmp_path, real_scripts=True)
    yield harness
    harness.cleanup()
    assert not harness.zombies(), f"zombie processes after the test: {harness.zombies()}"


@pytest.fixture(scope="module", autouse=True)
def no_orphans_after_module(tmp_path_factory):
    """After every test in this file: nothing started under the pytest temp root may still run."""
    yield
    root = str(tmp_path_factory.getbasetemp())
    out = subprocess.run(["ps", "axww", "-o", "pid=,ppid=,stat=,command="], capture_output=True, text=True).stdout
    rows = [line.split(None, 3) for line in out.splitlines()]
    parent = {int(r[0]): int(r[1]) for r in rows if len(r) >= 3}
    ancestors, pid = set(), os.getpid()
    while pid and pid not in ancestors:          # pytest and the shell that started it name the basetemp too
        ancestors.add(pid)
        pid = parent.get(pid, 0)
    left = [" ".join(r) for r in rows if len(r) == 4 and root + os.sep in r[3] and int(r[0]) not in ancestors]
    for line in left:
        try:
            os.kill(int(line.split()[0]), signal.SIGKILL)
        except (OSError, ValueError):
            pass
    assert not left, f"orphan processes after test_autopilot.py: {left}"


# ------------------------------------------------------------------------------------------------
# Shared checks
# ------------------------------------------------------------------------------------------------

def assert_cell_ok(res):
    assert "CELL_CRASH" not in res.out, "the notebook cell crashed:\n" + res.tail()
    assert not res.watcher.errors, f"status.json was not valid JSON on {len(res.watcher.errors)} reads: " \
                                   f"{res.watcher.errors[:3]}"
    assert res.watcher.reads > 0, "status.json was never written"


def assert_shut_down_once(res):
    flush, unassign = res.calls_named("flush_and_unmount"), res.calls_named("unassign")
    assert len(unassign) == 1, f"runtime.unassign called {len(unassign)} times (want 1)\n" + res.tail()
    assert len(flush) == 1 and flush[0]["t"] <= unassign[0]["t"], f"flush_and_unmount calls {flush}"
    assert not flush[0]["alive"], f"Drive unmounted while job processes were alive: {flush[0]['alive']}"
    assert not unassign[0]["alive"], f"runtime deleted while job processes were alive: {unassign[0]['alive']}"


def assert_no_shutdown(res):
    assert not res.calls, f"google.colab was called: {res.calls}"


def worker_intervals(events, until):
    spans = {}
    for e in events:
        key = (e["job"], e.get("attempt"))
        if e["event"] == "worker_start":
            spans[key] = [e["t"], None]
        elif e["event"] in END_EVENTS and key in spans and spans[key][1] is None:
            spans[key][1] = e["t"]
    return {k: (a, b if b is not None else until) for k, (a, b) in spans.items()}


def overlapping_workers(events, until):
    spans = sorted(worker_intervals(events, until).items(), key=lambda kv: kv[1][0])
    return [(a[0], b[0]) for i, a in enumerate(spans) for b in spans[i + 1:] if b[1][0] < a[1][1]]


def stop_file_trigger(job, lines=3):
    return Trigger(when=lambda hh: hh.has_event("worker_start", job) and hh.log_lines(job) >= lines,
                   do=lambda hh, proc: hh.stop_file.write_text("stop\n"))


# ------------------------------------------------------------------------------------------------
# Fast scenarios (default suite)
# ------------------------------------------------------------------------------------------------

def test_already_done_jobs_are_not_started(h):
    h.mark_done("train:none")
    h.mark_done("bench:3")
    res = h.run(AP_JOBS="train:none,bench:3", timeout=20)
    assert_cell_ok(res)
    assert res.starts() == []
    assert {j: r["result"] for j, r in res.results().items()} == {"train:none": "already_done", "bench:3": "already_done"}
    assert res.status["state"] == "finished" and res.status["shutdown_reason"] == "큐를 모두 처리함"
    assert_no_shutdown(res)


@pytest.mark.parametrize("job,queue,done_first", [
    ("train:none", "train:none,bench:3", None),
    pytest.param("infer:0:3", "train:0,infer:0:3,infer:0:2", "train:0", marks=pytest.mark.slow),
])
def test_adopts_already_running_job(h, job, queue, done_first):
    if done_first:
        h.mark_done(done_first)
    h.plan({job: [{"b": "ok", "secs": 1.5}], "_default": {"b": "ok", "secs": 0.3}})
    h.prelaunch(job)
    res = h.run(AP_JOBS=queue, timeout=30)
    assert_cell_ok(res)
    every_start = [e for e in res.events if e["event"] == "start" and e["job"] == job]
    assert len(every_start) == 1, f"{job} started {len(every_start)} times (the autopilot launched a second copy)"
    assert job not in res.starts()
    rec = res.results()[job]
    assert rec["result"] == "ok" and rec["attempts"] == 1, rec
    assert "이미 돌고 있어" in res.out
    done_t = next(e["t"] for e in res.events if e["event"] == "worker_done" and e["job"] == job)
    later = [e for e in res.events if e["event"] == "start" and e["t"] >= res.t0]
    assert later and all(e["t"] > done_t for e in later), "a queued job started while the adopted job still ran"
    assert not overlapping_workers(res.events, time.time())
    h.assert_no_leftovers()


@pytest.mark.parametrize("first", ["fail_fast", "fail_after_output", "rc2"])
def test_failure_then_retry_ok(h, first):
    h.plan({"train:none": [first, "ok"]})
    res = h.run(AP_JOBS="train:none", timeout=30)
    assert_cell_ok(res)
    assert res.starts() == ["train:none", "train:none"]
    rec = res.results()["train:none"]
    assert rec["result"] == "ok" and rec["attempts"] == 2, rec
    assert res.status["shutdown_reason"] == "큐를 모두 처리함"
    assert "CELL_SYSTEMEXIT 0" in res.out
    h.assert_no_leftovers()


def test_dependency_skip_and_queue_continues(h):
    h.plan({"train:0": ["fail_fast", "fail_fast"], "_default": {"b": "ok", "secs": 0.3}})
    res = h.run(AP_JOBS="train:0,infer:0:3,infer:0:2,train:1,infer:1:3", timeout=40)
    assert_cell_ok(res)
    assert res.starts() == ["train:0", "train:0", "train:1", "infer:1:3"]
    results = {j: r["result"] for j, r in res.results().items()}
    assert results == {"train:0": "failed", "infer:0:3": "skipped", "infer:0:2": "skipped",
                       "train:1": "ok", "infer:1:3": "ok"}
    assert res.status["shutdown_reason"] == "큐를 모두 처리함"
    assert (h.persist / "runs" / f"expB_{FMT}_f1" / "val_e3" / "summary.json").is_file()
    h.assert_no_leftovers()


def test_status_json_valid_at_all_times(h):
    h.plan({"train:none": [{"b": "ok", "secs": 1.5}]})
    res = h.run(AP_JOBS="train:none", AP_POLL="0.05", timeout=30)
    assert_cell_ok(res)
    assert res.watcher.reads > 50, res.watcher.reads
    assert res.watcher.states[-1] == "finished" and "running" in res.watcher.states, res.watcher.states
    for key in ("time", "state", "current", "elapsed_hours", "estimated_units", "jobs", "results", "shutdown_reason"):
        assert key in res.status
    assert not (h.persist / "autopilot" / "status.json.tmp").exists()


@pytest.mark.parametrize("how", ["pid", pytest.param("process_group", marks=pytest.mark.slow)])
def test_keyboard_interrupt_leaves_job_and_runtime(h, how):
    """Cell stop (■): only the autopilot stops; the detached job keeps running; no shutdown."""
    h.plan({"train:none": [{"b": "ok", "secs": 30}]})

    def interrupt(hh, proc):
        (os.kill if how == "pid" else os.killpg)(proc.pid, signal.SIGINT)

    trig = Trigger(when=lambda hh: hh.log_lines("train:none") >= 5, do=interrupt)
    res = h.run(AP_JOBS="train:none,bench:3", AP_SHUTDOWN="1", triggers=[trig], timeout=20)
    assert trig.fired_at, "SIGINT was never sent"
    assert_cell_ok(res)
    assert "CELL_DONE" in res.out
    assert "셀 중단" in res.out
    assert res.status["state"] == "interrupted"
    assert_no_shutdown(res)
    time.sleep(0.5)
    worker = next(e["pid"] for e in h.events() if e["event"] == "worker_start" and e["job"] == "train:none")
    assert worker in {p["pid"] for p in h.alive_job_processes()}, "the background training died with the autopilot"
    assert not h.has_event("worker_term", "train:none")


# ------------------------------------------------------------------------------------------------
# Slow scenarios (shutdown pause, hang and kill timers)
# ------------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_full_default_queue_all_ok(h):
    h.plan({"_default": {"b": "ok", "secs": 0.4}})
    res = h.run(AP_SHUTDOWN="1", timeout=120)
    assert_cell_ok(res)
    assert res.starts() == DEFAULT_ORDER, res.starts()
    assert all(r["result"] == "ok" and r["attempts"] == 1 for r in res.results().values()), res.results()
    assert not overlapping_workers(res.events, time.time()), "two jobs ran at once"
    # the allocator setting goes to training only; inference and bench200 run like the grading server
    starts = [e for e in res.events if e["event"] == "worker_start"]
    assert all(e["alloc"] == "expandable_segments:True" for e in starts if e["job"].startswith("train"))
    assert all(e["alloc"] != "expandable_segments:True" for e in starts if not e["job"].startswith("train"))
    assert_shut_down_once(res)
    assert res.status["state"] == "shutting_down" and res.status["shutdown_reason"] == "큐를 모두 처리함"
    logs = h.persist / "autopilot" / "run_logs"
    for name, files in {f"expB_{FMT}_all": ("train.log", "training_summary.json", "bench200_e3.log"),
                        **{f"expB_{FMT}_f{k}": ("train.log", "training_summary.json", "val_e3.log", "val_e2.log")
                           for k in range(3)}}.items():
        for f in files:
            copied = logs / name / f
            assert copied.is_file(), f"not copied to Drive: {copied}"
            assert copied.read_bytes() == (h.runs / name / f).read_bytes()
        assert not list((logs / name).glob("*.pid"))
    unassign_t = res.calls_named("unassign")[0]["t"]
    assert all(p.stat().st_mtime <= unassign_t for p in logs.rglob("*") if p.is_file())
    h.assert_no_leftovers()


@pytest.mark.slow
@pytest.mark.parametrize("job,queue,done_first", [
    ("train:none", "train:none", None),
    ("infer:0:3", "infer:0:3", "train:0"),
])
def test_hang_detected_killed_and_retried(h, job, queue, done_first):
    if done_first:
        h.mark_done(done_first)
    h.plan({job: ["hang", "ok"]})
    res = h.run(AP_JOBS=queue, timeout=40)
    assert_cell_ok(res)
    assert res.starts() == [job, job]
    assert any(e["event"] == "worker_term" and e["job"] == job and e["attempt"] == 1 for e in res.events), \
        "the hung worker was not terminated"
    rec = res.results()[job]
    assert rec["result"] == "ok" and rec["attempts"] == 2, rec
    assert "멈춘 것으로 보고" in res.out
    assert not overlapping_workers(res.events, time.time()), "retry started while the hung worker still lived"
    h.assert_no_leftovers()


@pytest.mark.slow
def test_two_consecutive_failures_abort_and_shut_down(h):
    h.plan({"train:0": ["rc2", "rc2"], "train:1": ["fail_fast", "fail_after_output"]})
    res = h.run(AP_JOBS="train:0,train:1,train:2", AP_SHUTDOWN="1", timeout=60)
    assert_cell_ok(res)
    assert res.starts() == ["train:0", "train:0", "train:1", "train:1"]
    assert {j: r["result"] for j, r in res.results().items()} == {"train:0": "failed", "train:1": "failed"}
    assert "연달아 2개 실패" in res.status["shutdown_reason"]
    assert_shut_down_once(res)
    h.assert_no_leftovers()


@pytest.mark.slow
@pytest.mark.parametrize("job,queue,done_first", [
    ("train:none", "train:none,bench:3", None),
    ("infer:0:3", "infer:0:3,infer:0:2", "train:0"),
])
def test_stop_file_mid_job_stops_job_and_shuts_down(h, job, queue, done_first):
    if done_first:
        h.mark_done(done_first)
    h.plan({job: [{"b": "ok", "secs": 30}]})
    res = h.run(AP_JOBS=queue, AP_SHUTDOWN="1", triggers=[stop_file_trigger(job)], timeout=40)
    assert_cell_ok(res)
    assert res.starts() == [job]
    assert res.results()[job]["result"] == "stopped"
    assert res.status["shutdown_reason"] == "중지 파일이 생겼습니다"
    if job.startswith("train"):
        assert h.has_event("stop_cmd", job), "run_expB.sh stop was not called"
    assert h.has_event("worker_term", job), "the job was not terminated before shutdown"
    assert_shut_down_once(res)
    h.assert_no_leftovers()


@pytest.mark.slow
def test_time_cap_stops_job_and_shuts_down(h):
    h.plan({"train:none": [{"b": "ok", "secs": 30}]})
    res = h.run(AP_JOBS="train:none,bench:3", AP_SHUTDOWN="1", AP_MAX_HOURS="0.0008", timeout=40)
    assert_cell_ok(res)
    assert res.starts() == ["train:none"]
    assert res.results()["train:none"]["result"] == "stopped"
    assert res.status["shutdown_reason"].startswith("시간 상한")
    assert h.has_event("stop_cmd", "train:none") and h.has_event("worker_term", "train:none")
    assert_shut_down_once(res)
    assert res.calls_named("unassign")[0]["t"] - res.t0 < 2.88 + 5 + 4
    h.assert_no_leftovers()


@pytest.mark.slow
@pytest.mark.parametrize("injection", ["garbage_start_output", "drive_error_in_done_check"])
def test_autopilot_exception_falls_back_waits_then_shuts_down(h, injection):
    if injection == "garbage_start_output":   # start() decodes the script output: UnicodeDecodeError
        job, queue = "train:none", "train:none,bench:3"
        h.plan({job: [{"b": "ok", "secs": 2, "garbage": True}]})
        blocked = None
    else:   # Drive hiccup: is_file() on $KW_PERSIST/runs/<name>/<out>/summary.json raises PermissionError
        job, queue = "infer:0:3", "infer:0:3,infer:0:2"
        h.mark_done("train:0")
        h.plan({job: [{"b": "ok", "secs": 2}]})
        h.prelaunch(job)
        blocked = h.persist / "runs" / f"expB_{FMT}_f0"   # only the KEEP copy and the done check go here
        blocked.mkdir(parents=True)
        blocked.chmod(0)
    try:
        res = h.run(AP_JOBS=queue, AP_SHUTDOWN="1", timeout=40)
    finally:
        if blocked is not None:
            blocked.chmod(0o755)
    assert_cell_ok(res)
    if injection == "garbage_start_output":
        assert "자동 진행기 오류" in res.out
    else:   # a Drive error in a done check is now "not known yet" (logged), not an autopilot error
        assert "완료 확인 중 파일 오류" in res.out or "자동 진행기 오류" in res.out
    assert h.has_event("worker_done", job), "the running job did not finish on its own"
    assert not h.has_event("worker_term", job)
    assert_shut_down_once(res)
    done_t = next(e["t"] for e in res.events if e["event"] == "worker_done")
    assert res.calls_named("unassign")[0]["t"] > done_t
    h.assert_no_leftovers()


# ---- scenarios that probe gaps (see the findings in the test report) ---------------------------------

@pytest.mark.slow
def test_stop_file_at_start_halts_adopted_job_before_shutdown(h):
    """A stop file already on Drive when the autopilot starts is a leftover: refuse to run, touch nothing.
    (Acting on it would delete the runtime under the adopted training.) The job keeps running."""
    h.plan({"train:none": [{"b": "ok", "secs": 4}]})
    h.prelaunch("train:none")
    h.stop_file.write_text("stop\n")
    res = h.run(AP_JOBS="train:none,bench:3", AP_SHUTDOWN="1", timeout=40)
    assert_cell_ok(res)
    assert "시작하지 않습니다" in res.out and "중지 파일이 이미 있습니다" in res.out
    assert res.status["state"] == "refused"
    assert res.calls_named("unassign") == [] and res.calls_named("flush_and_unmount") == []
    assert not h.has_event("worker_term", "train:none") and not h.has_event("stop_cmd", "train:none")
    assert h.stop_file.exists(), "a refused start must not consume the stop file"
    h.wait_for(lambda: h.has_event("worker_done", "train:none"), 15, "the adopted job should finish on its own")


@pytest.mark.slow
def test_fallback_stop_file_halts_job_before_shutdown(h):
    """After an autopilot error the fallback waits; a stop file then must stop the job before unassign."""
    h.plan({"train:none": [{"b": "ok", "secs": 30, "garbage": True}]})
    trig = Trigger(when=lambda hh: "자동 진행기 오류" in hh.aplog() and hh.log_lines("train:none") >= 8,
                   do=lambda hh, proc: hh.stop_file.write_text("stop\n"))
    res = h.run(AP_JOBS="train:none", AP_SHUTDOWN="1", triggers=[trig], timeout=40)
    assert trig.fired_at
    assert_cell_ok(res)
    assert_shut_down_once(res)


@pytest.mark.slow
def test_fallback_does_not_wait_on_a_hung_job_until_time_cap(h):
    """After an autopilot error, a job that stops logging should not keep the runtime for AP_MAX_HOURS."""
    h.plan({"train:none": [{"b": "hang", "garbage": True}]})
    res = h.run(AP_JOBS="train:none", AP_SHUTDOWN="1", AP_MAX_HOURS="0.004", timeout=60)   # cap 14.4 s
    assert_cell_ok(res)
    unassign = res.calls_named("unassign")
    assert unassign, "never shut down"
    waited = unassign[0]["t"] - res.t0
    assert waited < 1.8 + 5 + 5, (f"fallback kept the runtime {waited:.1f}s for a job with no log output "
                                  f"(hang limit 1.8s, time cap 14.4s); alive at unassign: {unassign[0]['alive']}")


@pytest.mark.slow
def test_runtime_not_deleted_under_a_running_job_outside_the_queue(h):
    """AP_JOBS without the running training (bench needs it, so it is skipped): the runtime must not go."""
    h.plan({"train:none": [{"b": "ok", "secs": 12}]})
    h.prelaunch("train:none")
    res = h.run(AP_JOBS="bench:3", AP_SHUTDOWN="1", timeout=40)
    assert_cell_ok(res)
    assert_shut_down_once(res)


@pytest.mark.slow
def test_no_second_job_while_another_job_holds_the_gpu(h):
    """A tagged run (KW_TAG=s43) is training; the queue's train:none must not start beside it on the GPU."""
    h.plan({"train:none@s43": [{"b": "ok", "secs": 6}], "train:none": [{"b": "ok", "secs": 0.5}]})
    h.prelaunch("train:none", KW_TAG="s43")
    res = h.run(AP_JOBS="train:none", AP_SHUTDOWN="1", timeout=40)
    assert_cell_ok(res)
    overlaps = overlapping_workers(res.events, res.calls_named("unassign")[0]["t"] if res.calls else time.time())
    problems = []
    if overlaps:
        problems.append(f"jobs ran at the same time: {overlaps}")
    if res.calls_named("unassign") and res.calls_named("unassign")[0]["alive"]:
        problems.append(f"runtime deleted while alive: {res.calls_named('unassign')[0]['alive']}")
    assert not problems, "; ".join(problems)


@pytest.mark.slow
def test_time_cap_checked_before_starting_the_next_job(h):
    h.plan({"train:0": [{"b": "rc2", "start_delay": 1.2}, {"b": "rc2", "start_delay": 1.2}],
            "train:1": [{"b": "ok", "secs": 30}]})
    res = h.run(AP_JOBS="train:0,train:1", AP_MAX_HOURS="0.0005", AP_MAX_CONSEC_FAIL="5", timeout=40)   # 1.8 s
    assert_cell_ok(res)
    assert "train:1" not in res.starts(), "train:1 was started after the time cap had passed (then stopped)"


@pytest.mark.slow
def test_unassign_failure_does_not_crash_the_cell(h):
    h.plan({"_default": {"b": "ok", "secs": 0.3}})
    res = h.run(AP_JOBS="train:none", AP_SHUTDOWN="1", FAKE_COLAB_FAIL="unassign", AP_UNASSIGN_RETRY_SEC="0.2", timeout=60)
    assert "CELL_CRASH" not in res.out, (f"cell crashed; flush calls {len(res.calls_named('flush_and_unmount'))}, "
                                         f"unassign calls {len(res.calls_named('unassign'))}\n" + res.tail(15))


# ---- the real colab scripts with a fake python ---------------------------------------------------------

@pytest.mark.slow
def test_real_scripts_adopt_queue_and_shutdown(real):
    real.plan({"train:none": [{"b": "ok", "secs": 1.5}], "_default": {"b": "ok", "secs": 0.4}})
    real.prelaunch("train:none")
    res = real.run(AP_JOBS="train:none,bench:3,train:0,infer:0:3", AP_SHUTDOWN="1", timeout=90)
    assert_cell_ok(res)
    assert res.starts() == ["bench:3", "train:0", "infer:0:3"], res.starts()
    assert [e["job"] for e in res.events if e["event"] == "start"].count("train:none") == 1
    assert all(r["result"] == "ok" for r in res.results().values()), res.results()
    for job in ("bench:3", "infer:0:3"):
        assert real.paths(job)["done"].is_file()
    assert not overlapping_workers(res.events, time.time())
    assert_shut_down_once(res)
    assert (real.persist / "autopilot" / "run_logs" / f"expB_{FMT}_f0" / "val_e3.log").is_file()
    real.assert_no_leftovers()


@pytest.mark.slow
def test_real_scripts_stop_file_stops_training(real):
    real.plan({"train:0": [{"b": "ok", "secs": 30}]})
    res = real.run(AP_JOBS="train:0,infer:0:3", AP_SHUTDOWN="1", triggers=[stop_file_trigger("train:0")],
                   timeout=40)
    assert_cell_ok(res)
    assert res.results()["train:0"]["result"] == "stopped"
    assert real.has_event("worker_term", "train:0")
    assert_shut_down_once(res)
    real.assert_no_leftovers()


@pytest.mark.slow
def test_real_scripts_jobs_get_the_kw_env_pythonpath(real):
    """Notebook cells `source /content/kw_env.sh` (PYTHONPATH=/content/kw_site, the pinned wheelhouse)
    before every job script; jobs the autopilot starts from the Python kernel must get the same path."""
    site = real.root / "kw_site"
    site.mkdir()
    env_file = real.root / "kw_env.sh"
    env_file.write_text(f'export PYTHONPATH="{site}${{PYTHONPATH:+:$PYTHONPATH}}"\n', encoding="utf-8")
    res = real.run(AP_JOBS="train:none", KW_ENV_FILE=str(env_file), AP_ENV_FILE=str(env_file), timeout=30)
    assert_cell_ok(res)
    paths = [e["pythonpath"] for e in res.events if e["event"] == "worker_start"]
    assert paths and all(str(site) in p.split(os.pathsep) for p in paths), \
        f"job PYTHONPATH {paths} lacks {site} (kw_env.sh is never sourced)"


# ------------------------------------------------------------------------------------------------
# rehearse:<tag> (colab/rehearse_v1.sh, v1 pair rehearsal; done = $KW_PERSIST/rehearsal/<tag>/DONE)
# ------------------------------------------------------------------------------------------------

FAKE_REHEARSE = r'''#!/usr/bin/env bash
# Fake colab/rehearse_v1.sh: same pid/log/DONE paths as the real script, a short detached body.
set -euo pipefail
TAG="${1:?tag}"; MODE="${2:-start}"
LOG="$KW_RUNS/rehearse_$TAG.log"; PID_FILE="$KW_RUNS/rehearse_$TAG.pid"; KEEP="$KW_PERSIST/rehearsal/$TAG"
mkdir -p "$KW_RUNS"
if [ "$MODE" = "start" ]; then
  nohup bash "$0" "$TAG" __body >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PID_FILE"
  echo "리허설을 분리 프로세스로 띄웠습니다"
  exit 0
fi
echo "rehearsing $TAG"; sleep 1; mkdir -p "$KEEP"; date > "$KEEP/DONE"
'''


def test_rehearse_job_runs_and_finishes_by_its_done_marker(h):
    (h.repo / "colab" / "v1").mkdir(parents=True, exist_ok=True)
    (h.repo / "colab" / "v1" / "t1.json").write_text("{}\n", encoding="utf-8")
    (h.repo / "colab" / "rehearse_v1.sh").write_text(FAKE_REHEARSE, encoding="utf-8")
    res = h.run(AP_JOBS="rehearse:t1", timeout=30)
    assert_cell_ok(res)
    assert res.results()["rehearse:t1"]["result"] == "ok", res.tail()
    assert (h.persist / "rehearsal" / "t1" / "DONE").is_file()
    assert res.status["shutdown_reason"] == "큐를 모두 처리함"


def test_rehearse_job_without_its_config_is_refused_before_anything_starts(h):
    res = h.run(AP_JOBS="rehearse:nope", timeout=20)
    assert res.status["state"] == "refused"
    assert "colab/v1/nope.json" in res.aplog
    assert_no_shutdown(res)


FAKE_SESSION = r'''#!/usr/bin/env bash
# Fake colab/session_<name>.sh: same pid/log/DONE paths as the real scripts, a short detached body.
set -euo pipefail
NAME="$(basename "$0" .sh)"; NAME="${NAME#session_}"; MODE="${1:-start}"
LOG="$KW_RUNS/session_$NAME.log"; PID_FILE="$KW_RUNS/session_$NAME.pid"; KEEP="$KW_PERSIST/sessions/$NAME"
mkdir -p "$KW_RUNS"
if [ "$MODE" = "start" ]; then
  nohup bash "$0" __body >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PID_FILE"
  echo "세션 작업을 분리 프로세스로 띄웠습니다"
  exit 0
fi
echo "session $NAME"; sleep 1; mkdir -p "$KEEP"; date > "$KEEP/DONE"
'''


def test_session_job_runs_and_finishes_by_its_done_marker(h):
    (h.repo / "colab" / "session_s1.sh").write_text(FAKE_SESSION, encoding="utf-8")
    res = h.run(AP_JOBS="session:s1", timeout=30)
    assert_cell_ok(res)
    assert res.results()["session:s1"]["result"] == "ok", res.tail()
    assert (h.persist / "sessions" / "s1" / "DONE").is_file()


def test_session_job_without_its_script_is_refused(h):
    res = h.run(AP_JOBS="session:nope", timeout=20)
    assert res.status["state"] == "refused"
    assert "colab/session_nope.sh" in res.aplog
    assert_no_shutdown(res)
