"""Colab 자동 진행기: 실험 B 작업을 차례로 돌리고, 할 일이 없어지면 런타임을 스스로 삭제한다.

Colab 은 런타임이 붙어 있는 동안 계속 단위가 나간다. 이 진행기는 작업 사이에 사람을 기다리며 런타임을
켜 두지 않으려고 만들었다. 큐가 끝나거나, 연달아 실패하거나, 시간 상한에 닿거나, Drive 에 중지 파일이
생기면 로그를 Drive 로 옮기고 Drive 를 비운 뒤(`drive.flush_and_unmount`, 상한 AP_FLUSH_MIN 분) 런타임을
삭제한다(`google.colab.runtime.unassign`, 실패하면 다시 시도).

쓰는 법 (Drive 가 연결되고 expB 노트북 셀 3·4 준비가 끝난 런타임의 노트북 셀이나 스크래치 셀에서):

    exec(open('/content/drive/MyDrive/kwater/code/autopilot.py').read())

셀은 큐가 끝날 때까지 돈다(셀이 도는 동안에는 유휴로 끊기지 않는다). Colab Pro 는 탭을 닫으면 런타임이
회수될 수 있으니 탭은 열어 둔다.

감시 프로세스: 진행기는 시작할 때 따로 도는 감시 프로세스를 하나 띄운다. 진행기는 폴링마다 로컬 디스크의
심장박동 파일을 갱신한다. 그 파일이 AP_WATCHDOG_MIN 분(기본 30) 넘게 그대로이고 살아 있는 작업도 없으면
(셀을 중단했거나 커널이 멈췄거나 진행기가 죽은 경우), 감시 프로세스가 Drive 를 비우고 런타임을 지운다.
시간 상한(AP_MAX_HOURS)에서 1시간이 더 지나면 작업이 살아 있어도 지운다. 셀을 중단한 뒤 런타임을 계속 쓰려면
`open('/content/autopilot.disarm','w').close()` 로 감시를 끈다.

밖에서 조종하기 (Drive, 맥의 커넥터로도 된다)
  $KW_PERSIST 안에 이름이 AUTOPILOT_STOP 으로 시작하는 파일을 만들면(구글 문서로 바뀐 .gdoc 도 인정):
  지금 작업을 멈추고(학습은 체크포인트가 남는다) 정리한 뒤 런타임을 지운다. 처리한 파일은
  AUTOPILOT_STOP.done-<시각> 으로 이름을 바꾼다. 진행기를 시작할 때 이미 있으면 아무것도 하지 않고 거절한다.
상태 보기
  $KW_PERSIST/autopilot/status.json, autopilot.log, run_logs/ (끝날 때 실행 폴더의 로그·요약 사본)

작업 표기 (AP_JOBS, 쉼표로 구분, 적힌 순서대로)
  train:none | train:<fold>          colab/run_expB.sh <fold|none>
  bench:<epoch>                      colab/run_infer_val.sh bench200 <epoch>   (전체 학습 어댑터, 시간 실측)
  infer:<fold>:<epoch>               colab/run_infer_val.sh <fold> <epoch>     (fold 검증 추론과 채점)
  rehearse:<tag>                     colab/rehearse_v1.sh <tag>                (v1 쌍 리허설, 설정 colab/v1/<tag>.json;
                                     끝나면 $KW_PERSIST/rehearsal/<tag>/DONE)
  session:<name>                     colab/session_<name>.sh                   (한 세션에 묶은 GPU 작업;
                                     끝나면 $KW_PERSIST/sessions/<name>/DONE)

작업은 `source /content/kw_env.sh` 뒤에 띄운다(대회 버전 transformers·peft 가 든 /content/kw_site 경로).
시작할 때 그 환경에서 transformers·peft 버전을 확인하고, AP_EXPECT_VERSIONS 와 다르면 새 작업은 띄우지 않는다
(이미 돌던 작업만 기다린 뒤 정리한다).
완료 판정: 학습은 프로세스가 끝난 뒤 실행 폴더나 보관 폴더의 training_summary.json, 추론은 보관 폴더의
summary.json. 학습이 끝나면 보관 폴더에 epoch-N.tar 가 다 있는지 확인하고, 없으면 로컬 어댑터로 다시 만든다.
이미 돌고 있는 작업은 새로 띄우지 않고 그대로 기다린다. 추론은 그 fold 학습이 끝났을 때만 돈다.
실패하면 한 번 다시 시도한다("중단:" 으로 끝난 학습은 설정 문제라 다시 하지 않는다). 로그가 AP_HANG_MIN 분
동안 안 늘면 멈춘 것으로 보고 죽인 뒤 다시 시도한다. 연달아 AP_MAX_CONSEC_FAIL 개 실패하면 큐를 멈춘다.
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 는 학습에만 준다(11/28 점검의 예약 메모리 조각화).
추론·시간 실측은 채점 서버와 같게 기본 할당기로 돈다.

환경 변수 (기본값)
  KW_REPO (/content/kw)  KW_RUNS (/content/runs)  KW_PERSIST (/content/drive/MyDrive/kwater/expB)  KW_FMT (v1h_v1c)
  AP_JOBS (DEFAULT_JOBS)  AP_POLL (30초)  AP_HANG_MIN (20)  AP_MAX_HOURS (8)  AP_RETRIES (1)  AP_MAX_CONSEC_FAIL (2)
  AP_SHUTDOWN (1; 0 이면 지우지 않고 그렇게 하려 했다고만 적는다)  AP_FLUSH_MIN (20)  AP_UNITS_PER_HOUR (2.33)
  AP_ENV_FILE (/content/kw_env.sh; 빈 값이면 쓰지 않음)  AP_EXPECT_VERSIONS ("4.57.1 0.17.1"; 빈 값이면 확인 안 함)
  AP_LOCAL_DIR (/content; 심장박동·감시 파일)  AP_WATCHDOG (AP_SHUTDOWN 과 같음)  AP_WATCHDOG_MIN (30)
  AP_REQUIRE_MOUNT (/content/drive; KW_PERSIST 가 그 아래면 마운트돼 있어야 시작)
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path

DEFAULT_JOBS = ("train:none,bench:3,"
                "train:0,infer:0:3,infer:0:2,"
                "train:1,infer:1:3,infer:1:2,"
                "train:2,infer:2:3,infer:2:2")

# Variables the job scripts read. The autopilot clears them so every job runs with the documented defaults,
# then sets the few it owns. (A KW_ADAPTER_RUN left in the kernel would move the bench pid/log elsewhere.)
_CLEARED = ("KW_UNITS_BEFORE", "KW_UNITS_AFTER", "KW_DETACH", "KW_TAG", "KW_OUT_TAG", "KW_TRAIN_ARGS", "KW_INFER_ARGS",
            "KW_ADAPTER_RUN", "KW_MODEL", "KW_FOLDS", "KW_DATA_DIR", "KW_RAW_DIR", "PY", "PYTORCH_CUDA_ALLOC_CONF")

WATCHDOG_SOURCE = r'''
import json, os, subprocess, sys, time, urllib.request
cfg = json.loads(sys.argv[1])
local = cfg["local_dir"]
beat, disarm, logf = (os.path.join(local, n) for n in ("autopilot.heartbeat", "autopilot.disarm", "autopilot_watchdog.log"))
def log(msg):
    line = time.strftime("[%Y-%m-%d %H:%M:%S] ") + "감시: " + msg
    for path in (logf, cfg.get("drive_log")):
        if not path:
            continue
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass
def alive(pid_file):
    try:
        pid = int(open(pid_file).read().strip())
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith("State:"):
                    return "Z" not in line.split()[1]
    except OSError:
        pass
    return True
def any_job_alive():
    runs = cfg["runs"]
    try:
        names = os.listdir(runs)
    except OSError:
        return False
    for name in names:
        folder = os.path.join(runs, name)
        if name.endswith(".pid") and os.path.isfile(folder):
            # rehearse:/session: jobs keep their pid at the top of the runs folder
            if alive(folder):
                return True
            continue
        try:
            files = os.listdir(folder)
        except OSError:
            continue
        if any(f.endswith(".pid") and alive(os.path.join(folder, f)) for f in files):
            return True
    return False
def fire(reason):
    log("런타임을 지웁니다: " + reason)
    if cfg["shutdown"]:
        try:
            subprocess.run([sys.executable, "-c", "from google.colab import drive; drive.flush_and_unmount(timeout_ms=%d)"
                            % cfg["flush_ms"]], timeout=cfg["flush_ms"] / 1000 + 120)
        except Exception as exc:
            log("Drive 정리 실패: %r" % (exc,))
        for attempt in range(1, 6):
            try:
                subprocess.run([sys.executable, "-c", "from google.colab import runtime; runtime.unassign()"], timeout=120)
            except Exception as exc:
                log("unassign 시도 %d 실패: %r" % (attempt, exc))
            addr = os.environ.get("TBE_RUNTIME_ADDR")
            if addr:
                try:
                    urllib.request.urlopen(urllib.request.Request("http://%s/unassign" % addr, data=b"", method="POST"),
                                           timeout=60).read()
                except Exception as exc:
                    log("unassign POST 시도 %d 실패: %r" % (attempt, exc))
            time.sleep(60)
        log("런타임 삭제가 확인되지 않았습니다. Colab 화면에서 직접 지우세요")
    else:
        with open(os.path.join(local, "autopilot.watchdog_fired"), "w") as f:
            f.write(reason + "\n")
    sys.exit(0)
log("시작 (pid %d, 박동이 %g분 넘게 멈추고 작업이 없으면, 또는 %s 이후면 지움)"
    % (os.getpid(), cfg["stale_sec"] / 60, time.strftime("%H:%M", time.localtime(cfg["hard_deadline"]))))
while True:
    if os.path.exists(disarm):
        log("disarm 파일이 있어 감시를 끝냅니다")
        sys.exit(0)
    now = time.time()
    try:
        age = now - os.path.getmtime(beat)
    except OSError:
        age = now - cfg["started"]
    if now > cfg["hard_deadline"]:
        fire("시간 상한을 1시간 넘김")
    if age > cfg["stale_sec"] and not any_job_alive():
        fire("진행기 박동이 %.0f분째 없고 살아 있는 작업도 없음" % (age / 60))
    time.sleep(cfg["interval"])
'''


class _Stop(Exception):
    """Raised inside the job loop when the stop file appears or the time cap is reached."""


class Autopilot:
    def __init__(self, env=None):
        env = dict(os.environ if env is None else env)
        self.env = env
        self.repo = Path(env.get("KW_REPO", "/content/kw"))
        self.runs = Path(env.get("KW_RUNS", "/content/runs"))
        self.persist = Path(env.get("KW_PERSIST", "/content/drive/MyDrive/kwater/expB"))
        self.fmt = env.get("KW_FMT", "v1h_v1c")
        self.jobs = [j.strip() for j in env.get("AP_JOBS", DEFAULT_JOBS).split(",") if j.strip()]
        self.poll = float(env.get("AP_POLL", "30"))
        self.hang_sec = float(env.get("AP_HANG_MIN", "20")) * 60
        self.max_sec = float(env.get("AP_MAX_HOURS", "8")) * 3600
        self.retries = int(env.get("AP_RETRIES", "1"))
        self.max_consec_fail = int(env.get("AP_MAX_CONSEC_FAIL", "2"))
        self.do_shutdown = env.get("AP_SHUTDOWN", "1") == "1"
        self.flush_ms = int(float(env.get("AP_FLUSH_MIN", "20")) * 60_000)
        self.unassign_retry_sec = float(env.get("AP_UNASSIGN_RETRY_SEC", "60"))
        self.units_per_hour = float(env.get("AP_UNITS_PER_HOUR", "2.33"))
        self.env_file = env.get("AP_ENV_FILE", "/content/kw_env.sh")
        self.expect_versions = env.get("AP_EXPECT_VERSIONS", "4.57.1 0.17.1").split()
        self.local = Path(env.get("AP_LOCAL_DIR", "/content"))
        self.watchdog_on = env.get("AP_WATCHDOG", "1" if self.do_shutdown else "0") == "1"
        self.watchdog_sec = float(env.get("AP_WATCHDOG_MIN", "30")) * 60
        self.require_mount = env.get("AP_REQUIRE_MOUNT", "/content/drive")
        self.home = self.persist / "autopilot"
        self.heartbeat = self.local / "autopilot.heartbeat"
        self.started = time.time()
        self.results = []          # one dict per job: job, result, attempts, started, ended, note
        self.current = None
        self.current_desc = None
        self.shutdown_reason = None
        self.shutdown_attempted = False
        self.stopping = False      # a stop file or the time cap: running jobs are stopped, not waited for
        self.may_start_jobs = True
        keep = {k.strip() for k in env.get("AP_KEEP_ENV", "").split(",") if k.strip()}   # tests only
        base = {k: v for k, v in env.items() if k not in _CLEARED or k in keep}
        base.update(KW_RUNS=str(self.runs), KW_PERSIST=str(self.persist), KW_FMT=self.fmt)
        self.infer_env = base
        self.train_env = {**base, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}

    # ---- small helpers ------------------------------------------------------------------------
    def now(self):
        return time.strftime("%Y-%m-%d %H:%M:%S")

    def log(self, message):
        line = f"[{self.now()}] {message}"
        print(line, flush=True)
        if self.shutdown_attempted:
            return        # Drive may be unmounted: never write under the mountpoint after flush
        try:
            self.home.mkdir(parents=True, exist_ok=True)
            with open(self.home / "autopilot.log", "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError as exc:
            print(f"[{self.now()}] 주의: 보관 폴더에 로그를 못 씀 ({exc})", flush=True)

    def elapsed(self):
        return time.time() - self.started

    def beat(self):
        try:
            self.local.mkdir(parents=True, exist_ok=True)
            self.heartbeat.write_text(self.now() + "\n")
        except OSError:
            pass

    def write_status(self, state):
        self.beat()
        if self.shutdown_attempted:
            return
        key = json.dumps([state, self.current, self.results, self.shutdown_reason], ensure_ascii=False, default=str)
        if key == getattr(self, "_status_key", None) and time.time() - getattr(self, "_status_time", 0) < 120:
            return    # unchanged: rewrite at most every 2 minutes (each replace is a new file on Drive)
        status = {"time": self.now(), "state": state, "current": self.current,
                  "elapsed_hours": round(self.elapsed() / 3600, 3),
                  "estimated_units": round(self.elapsed() / 3600 * self.units_per_hour, 2),
                  "jobs": self.jobs, "results": self.results, "shutdown_reason": self.shutdown_reason}
        try:
            self.home.mkdir(parents=True, exist_ok=True)
            tmp = self.home / ".status.json.tmp"
            tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.home / "status.json")   # readers never see a half-written file
            self._status_key, self._status_time = key, time.time()
        except OSError as exc:
            print(f"[{self.now()}] 주의: 상태 파일을 못 씀 ({exc})", flush=True)

    def stop_files(self):
        try:
            return sorted(n for n in os.listdir(self.persist)
                          if n.startswith("AUTOPILOT_STOP") and ".done-" not in n)
        except OSError:
            return []

    def consume_stop_files(self):
        for name in self.stop_files():
            try:
                os.replace(self.persist / name, self.persist / f"{name}.done-{time.strftime('%Y%m%d_%H%M%S')}")
            except OSError as exc:
                self.log(f"  주의: 중지 파일 {name} 의 이름을 못 바꿈 ({exc}). 다음 시작 전에 지우세요")

    @staticmethod
    def pid_alive(pid_file):
        try:
            pid = int(Path(pid_file).read_text().strip())
        except (OSError, ValueError):
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        try:   # a zombie still answers kill(0); it is not running
            with open(f"/proc/{pid}/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("State:"):
                        return "Z" not in line.split()[1]
        except OSError:
            pass
        return True

    @staticmethod
    def kill_pid_file(pid_file, grace=60):
        try:
            pid = int(Path(pid_file).read_text().strip())
        except (OSError, ValueError):
            return
        for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 10)):
            try:
                os.killpg(pid, sig)        # launched with setsid: the pid is its own group leader
            except OSError:
                try:
                    os.kill(pid, sig)
                except OSError:
                    return
            deadline = time.time() + wait
            while time.time() < deadline:
                if not Autopilot.pid_alive(pid_file):
                    return
                time.sleep(1)

    def safe_done(self, d):
        try:
            return bool(d["done"]())
        except OSError as exc:       # a Drive hiccup (e.g. ENOTCONN) is "not known yet", not a crash
            self.log(f"  주의: 완료 확인 중 파일 오류 ({exc})")
            return False

    def wrap(self, script, *args):
        """bash command that first loads the package path of setup_env.sh, then runs the script."""
        if self.env_file:
            return ["bash", "-c", f'source "{self.env_file}" 2>/dev/null || true; exec bash "$@"', "_", script, *args]
        return ["bash", script, *args]

    # ---- job description ----------------------------------------------------------------------
    def describe(self, job):
        parts = job.split(":")
        kind = parts[0]
        if kind == "train" and len(parts) == 2:
            fold = parts[1]
            if fold != "none" and not fold.isdigit():
                raise ValueError(f"모르는 작업 표기: {job}")
            name = f"expB_{self.fmt}_all" if fold == "none" else f"expB_{self.fmt}_f{fold}"
            run = self.runs / name
            mirror = self.persist / "ckpt" / name
            return {"kind": "train", "name": name, "run": run, "mirror": mirror, "env": self.train_env,
                    "cmd": self.wrap("colab/run_expB.sh", fold), "stop_cmd": self.wrap("colab/run_expB.sh", fold, "stop"),
                    "log": run / "train.log", "pid": run / "train.pid",
                    "done": lambda: (run / "training_summary.json").is_file() or (mirror / "training_summary.json").is_file(),
                    "needs": None}
        if kind == "bench" and len(parts) == 2 and parts[1].isdigit():
            epoch = parts[1]
            return self._infer(f"expB_{self.fmt}_all", f"bench200_e{epoch}",
                               self.wrap("colab/run_infer_val.sh", "bench200", epoch), "train:none")
        if kind == "infer" and len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
            fold, epoch = parts[1], parts[2]
            return self._infer(f"expB_{self.fmt}_f{fold}", f"val_e{epoch}",
                               self.wrap("colab/run_infer_val.sh", fold, epoch), f"train:{fold}")
        if kind == "rehearse" and len(parts) == 2 and parts[1].replace("_", "").replace("-", "").isalnum():
            tag = parts[1]
            if not (self.repo / "colab" / "v1" / f"{tag}.json").is_file():
                raise ValueError(f"리허설 설정이 없습니다: colab/v1/{tag}.json ({job})")
            keep = self.persist / "rehearsal" / tag
            return {"kind": "rehearse", "name": f"rehearse_{tag}", "run": self.runs / f"rehearse_{tag}",
                    "env": self.infer_env, "cmd": self.wrap("colab/rehearse_v1.sh", tag), "stop_cmd": None,
                    "log": self.runs / f"rehearse_{tag}.log", "pid": self.runs / f"rehearse_{tag}.pid",
                    "done": lambda: (keep / "DONE").is_file(), "needs": None}
        if kind == "session" and len(parts) == 2 and parts[1].replace("_", "").isalnum():
            name = parts[1]
            if not (self.repo / "colab" / f"session_{name}.sh").is_file():
                raise ValueError(f"세션 스크립트가 없습니다: colab/session_{name}.sh ({job})")
            keep = self.persist / "sessions" / name
            return {"kind": "session", "name": f"session_{name}", "run": self.runs / f"session_{name}",
                    "env": self.infer_env, "cmd": self.wrap(f"colab/session_{name}.sh"), "stop_cmd": None,
                    "log": self.runs / f"session_{name}.log", "pid": self.runs / f"session_{name}.pid",
                    "done": lambda: (keep / "DONE").is_file(), "needs": None}
        raise ValueError(f"모르는 작업 표기: {job}")

    def _infer(self, name, out_name, cmd, needs):
        run = self.runs / name
        keep = self.persist / "runs" / name / out_name
        return {"kind": "infer", "name": name, "run": run, "out_name": out_name, "env": self.infer_env,
                "cmd": cmd, "stop_cmd": None, "log": run / f"{out_name}.log", "pid": run / f"{out_name}.pid",
                "done": lambda: (keep / "summary.json").is_file(), "needs": needs}

    # ---- checks before the queue --------------------------------------------------------------
    def preflight(self):
        """-> None if the queue may run, else a reason (nothing is started and nothing is shut down)."""
        if not self.jobs:
            return "AP_JOBS 가 비어 있습니다"
        for job in self.jobs:
            try:
                self.describe(job)
            except ValueError as exc:
                return str(exc)
        if self.require_mount and str(self.persist).startswith(self.require_mount.rstrip("/") + "/") \
                and not os.path.ismount(self.require_mount):
            return f"{self.require_mount} 가 마운트돼 있지 않습니다. Drive 를 연결한 뒤 다시 시작하세요"
        stale = self.stop_files()
        if stale:
            return (f"보관 폴더에 중지 파일이 이미 있습니다({', '.join(stale)}). 지우고 다시 시작하세요"
                    " (예전 중지 요청이 새 실행을 멈추지 않게 하려는 것입니다)")
        return None

    def check_versions(self):
        if not self.expect_versions:
            return True
        code = "import transformers, peft; print(transformers.__version__, peft.__version__)"
        cmd = ["bash", "-c", f'source "{self.env_file}" 2>/dev/null || true; exec python3 -c "$1"', "_", code] \
            if self.env_file else ["python3", "-c", code]
        try:
            proc = subprocess.run(cmd, cwd=self.repo, env=self.infer_env, capture_output=True, text=True, timeout=300)
            got = proc.stdout.split()
        except (OSError, subprocess.SubprocessError) as exc:
            got = [f"error:{exc}"]
        ok = got[-2:] == self.expect_versions
        self.log(f"패키지 확인 (작업과 같은 환경): transformers·peft = {' '.join(got[-2:]) or '?'} "
                 f"{'(맞음)' if ok else '(기대값 ' + ' '.join(self.expect_versions) + ' 와 다름: 새 작업은 띄우지 않음)'}")
        return ok

    # ---- running one job ----------------------------------------------------------------------
    def start(self, d):
        try:
            d["pid"].unlink()
        except OSError:
            pass
        try:
            proc = subprocess.run(d["cmd"], cwd=self.repo, env=d["env"], capture_output=True, text=True, timeout=900)
        except (OSError, subprocess.SubprocessError) as exc:
            self.log(f"  시작 명령 실패: {exc}")
            return -1
        for line in (proc.stdout + proc.stderr).splitlines()[-8:]:
            self.log("  | " + line)
        if proc.returncode == 0:
            for _ in range(20):
                if d["pid"].is_file():
                    break
                time.sleep(0.5)
            else:
                self.log(f"  pid 파일이 생기지 않았습니다: {d['pid']}")
                return -2
        return proc.returncode

    def check_stop(self, d):
        if self.stop_files():
            self.consume_stop_files()
            self.halt(d, "중지 파일")
            self.stopping = True
            raise _Stop("중지 파일이 생겼습니다")
        if self.elapsed() > self.max_sec:
            self.halt(d, "시간 상한")
            self.stopping = True
            raise _Stop(f"시간 상한 {self.max_sec / 3600:g}시간")

    def live_pid_files(self, exclude=None):
        try:
            files = list(self.runs.glob("*/*.pid")) + list(self.runs.glob("*.pid"))   # top level: rehearse/session jobs
        except OSError:
            return []
        return [p for p in files if p != exclude and self.pid_alive(p)]

    @staticmethod
    def _folder_size(pid_file):
        try:
            return sum(f.stat().st_size for f in Path(pid_file).parent.iterdir() if f.is_file())
        except OSError:
            return -1

    def wait_others(self, exclude=None, why="다른 작업"):
        """Wait while a job other than `exclude` is alive (one GPU job at a time; never flush under a writer).
        Same hang check as wait(): no file change in its run folder for hang_sec -> kill it. Raises _Stop."""
        last_size, last_change, told = None, time.time(), False
        while True:
            live = self.live_pid_files(exclude)
            if not live:
                return
            if not told:
                self.log(f"  {why}이(가) 아직 돌고 있어 끝날 때까지 기다립니다: {', '.join(str(p) for p in live)}")
                told = True
            if self.stop_files() or self.elapsed() > self.max_sec:
                reason = "중지 파일이 생겼습니다" if self.stop_files() else f"시간 상한 {self.max_sec / 3600:g}시간"
                self.consume_stop_files()
                for p in live:
                    self.log(f"  {reason}: {p} 를 멈춥니다")
                    self.kill_pid_file(p)
                self.stopping = True
                raise _Stop(reason)
            size = sum(self._folder_size(p) for p in live)
            if size != last_size:
                last_size, last_change = size, time.time()
            elif time.time() - last_change > self.hang_sec:
                for p in live:
                    self.log(f"  {p} 의 실행 폴더가 {self.hang_sec / 60:g}분 동안 그대로라 멈춘 것으로 보고 끝냅니다")
                    self.kill_pid_file(p)
                return
            self.write_status("waiting_other_job")
            time.sleep(self.poll)

    def wait(self, d):
        """Wait while the job's process lives. Returns 'exited' or 'hung'. Raises _Stop."""
        last_size, last_change = None, time.time()
        while self.pid_alive(d["pid"]):
            self.check_stop(d)
            try:
                size = d["log"].stat().st_size
            except OSError:
                size = -1
            if size != last_size:
                last_size, last_change = size, time.time()
            elif time.time() - last_change > self.hang_sec:
                self.log(f"  로그가 {self.hang_sec / 60:g}분 동안 그대로라 멈춘 것으로 보고 프로세스를 끝냅니다")
                self.kill_pid_file(d["pid"])
                return "hung"
            self.write_status("running")
            time.sleep(self.poll)
        return "exited"

    def halt(self, d, why):
        if d is None or not self.pid_alive(d["pid"]):
            return
        self.log(f"  {why}: 지금 작업({self.current})을 멈춥니다")
        if d.get("stop_cmd"):
            try:
                subprocess.run(d["stop_cmd"], cwd=self.repo, env=d["env"], capture_output=True, text=True, timeout=120)
            except (OSError, subprocess.SubprocessError) as exc:
                self.log(f"  멈춤 명령 실패: {exc}")
        self.kill_pid_file(d["pid"])

    def log_offset(self, d):
        try:
            return d["log"].stat().st_size
        except OSError:
            return 0

    def new_log_text(self, d, offset):
        try:
            with open(d["log"], "rb") as f:
                f.seek(offset)
                return f.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def verify_mirror(self, d):
        """Every epoch adapter of a finished training must be on Drive; re-tar from local if not. -> list of gaps."""
        summary = None
        for path in (d["run"] / "training_summary.json", d["mirror"] / "training_summary.json"):
            try:
                summary = json.loads(path.read_text(encoding="utf-8"))
                break
            except (OSError, ValueError):
                continue
        adapters = (summary or {}).get("adapters") or []
        gaps = []
        for adapter in adapters:
            tar_path = d["mirror"] / f"{adapter}.tar"
            if tar_path.is_file() and tar_path.stat().st_size > 0:
                continue
            local = d["run"] / adapter
            if local.is_dir():
                try:
                    tar_path.parent.mkdir(parents=True, exist_ok=True)
                    partial = tar_path.with_name("." + tar_path.name + ".tmp")
                    with tarfile.open(partial, "w") as archive:
                        for path in sorted(local.iterdir()):
                            archive.add(path, arcname=f"{local.name}/{path.name}")
                    os.replace(partial, tar_path)
                    self.log(f"  보관 폴더에 없던 {adapter}.tar 를 로컬 어댑터로 다시 만들었습니다")
                    continue
                except OSError as exc:
                    self.log(f"  {adapter}.tar 를 보관 폴더에 다시 만들지 못했습니다 ({exc})")
            gaps.append(adapter)
        if not adapters:
            gaps.append("training_summary.json 의 adapters 가 비어 있음")
        return gaps

    def run_job(self, job):
        d = self.describe(job)
        self.current_desc = d
        record = {"job": job, "result": None, "attempts": 0, "started": self.now(), "ended": None, "note": ""}
        self.results.append(record)
        self.current = job
        if not self.pid_alive(d["pid"]):
            if d["needs"] and not self.safe_done(self.describe(d["needs"])):
                record.update(result="skipped", ended=self.now(), note=f"{d['needs']} 가 끝나지 않음")
                self.log(f"{job}: 건너뜀 ({record['note']})")
                return record
            if self.safe_done(d):
                record.update(result="already_done", ended=self.now())
                self.log(f"{job}: 이미 끝나 있음")
                return self._after_train(d, record)
        while record["attempts"] <= self.retries:
            record["attempts"] += 1
            offset = self.log_offset(d)
            if self.pid_alive(d["pid"]):
                self.log(f"{job}: 이미 돌고 있어 그대로 기다립니다 (시도 {record['attempts']}로 셈)")
            else:
                self.check_stop(d)
                if not self.may_start_jobs:
                    record.update(result="skipped", ended=self.now(), note="패키지 버전이 달라 새 작업을 띄우지 않음")
                    self.log(f"{job}: 건너뜀 ({record['note']})")
                    return record
                self.wait_others(exclude=d["pid"])      # one GPU job at a time (e.g. a tagged or manual run)
                self.check_stop(d)
                self.log(f"{job}: 시작 (시도 {record['attempts']})")
                rc = self.start(d)
                if rc != 0:
                    record["note"] = f"시작 실패 (코드 {rc})"
                    self.log(f"{job}: {record['note']}")
                    continue
            how = self.wait(d)
            if self.safe_done(d):
                record.update(result="ok", ended=self.now())
                self.log(f"{job}: 끝남")
                return self._after_train(d, record)
            text = self.new_log_text(d, offset)
            record["note"] = "멈춤(로그 정지)" if how == "hung" else "프로세스가 끝났지만 완료 파일이 없음"
            self.log(f"{job}: {record['note']}")
            for line in text.splitlines()[-6:]:
                self.log("  | " + line)
            if d["kind"] == "train" and any(l.startswith("중단:") for l in text.splitlines()):
                record["note"] += " · 설정 문제로 중단돼 다시 시도하지 않음"
                break
        record.update(result="failed", ended=self.now())
        return record

    def _after_train(self, d, record):
        if d["kind"] != "train":
            return record
        gaps = self.verify_mirror(d)
        if gaps:
            record["note"] = (record["note"] + " · " if record["note"] else "") + f"Drive 사본 없음: {', '.join(gaps)}"
            record["mirror_gaps"] = gaps
            self.log(f"  주의: {d['name']} 의 어댑터가 Drive 에 다 없습니다 ({', '.join(gaps)})")
        return record

    # ---- the queue ----------------------------------------------------------------------------
    def run(self):
        self.log(f"자동 진행기 시작: 작업 {len(self.jobs)}개 ({', '.join(self.jobs)}), 폴링 {self.poll:g}초, "
                 f"멈춤 판정 {self.hang_sec / 60:g}분, 시간 상한 {self.max_sec / 3600:g}시간, "
                 f"끝나면 런타임 {'삭제' if self.do_shutdown else '유지(시험)'}")
        reason = self.preflight()
        if reason:
            self.log("시작하지 않습니다: " + reason)
            self.write_status("refused")
            return "refused"
        self.start_watchdog()
        self.may_start_jobs = self.check_versions()
        consecutive = 0
        try:
            for job in self.jobs:
                record = self.run_job(job)
                self.write_status("running")
                if record.get("mirror_gaps"):
                    self.shutdown_reason = f"{job} 의 어댑터를 Drive 에 남기지 못함 (Drive 용량·연결 확인)"
                    break
                if record["result"] == "failed":
                    consecutive += 1
                    if consecutive >= self.max_consec_fail:
                        self.shutdown_reason = f"작업이 연달아 {consecutive}개 실패"
                        break
                elif record["result"] in ("ok", "already_done"):
                    consecutive = 0
            else:
                self.shutdown_reason = ("큐를 모두 처리함" if self.may_start_jobs
                                        else "패키지 버전이 달라 새 작업 없이 정리함")
        except _Stop as stop:
            self.shutdown_reason = str(stop)
            if self.results and self.results[-1]["ended"] is None:
                self.results[-1].update(result="stopped", ended=self.now())
        self.finish()
        return "finished"

    def finish(self):
        # Never flush Drive or delete the runtime while any job process lives. After a stop or the time cap,
        # stop them; otherwise (queue done, failures) let them finish, with the hang check and the time cap.
        if self.stopping:
            self.halt(self.current_desc, "정리 전")
            for p in self.live_pid_files():
                self.log(f"  정리 전: {p} 를 멈춥니다")
                self.kill_pid_file(p)
        else:
            try:
                self.wait_others(why="큐 밖의 작업")
            except _Stop as stop:
                self.shutdown_reason = f"{self.shutdown_reason} · {stop}"
        for p in self.live_pid_files():
            self.log(f"  아직 살아 있어 끝냅니다: {p}")
            self.kill_pid_file(p)
        self.current = None
        self.log(f"정리: {self.shutdown_reason}")
        for r in self.results:
            self.log(f"  {r['job']}: {r['result']} (시도 {r['attempts']}) {r['note']}")
        self.copy_logs()
        self.write_status("shutting_down" if self.do_shutdown else "finished")
        self.shutdown()

    def copy_logs(self):
        """Small files of every run folder to Drive (/content disappears with the runtime), plus the raw
        answers of an inference that did not finish, so its finished batches are not lost."""
        dest_root = self.home / "run_logs"
        copied = 0
        try:
            for f in sorted(p for p in self.runs.iterdir() if p.is_file()):   # top-level logs of rehearse/session jobs
                if f.suffix in (".log", ".json", ".jsonl") and f.stat().st_size < 50 * 2 ** 20:
                    (dest_root / "_top").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dest_root / "_top" / f.name)
                    copied += 1
            for run in sorted(p for p in self.runs.iterdir() if p.is_dir()):
                for f in run.iterdir():
                    if f.is_file() and f.suffix in (".log", ".json", ".jsonl") and f.stat().st_size < 50 * 2 ** 20:
                        (dest_root / run.name).mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, dest_root / run.name / f.name)
                        copied += 1
                    elif f.is_dir() and (f / "raw.jsonl").is_file() and not (f / "summary.json").is_file():
                        part = self.persist / "runs" / run.name / f"{f.name}.partial"
                        part.mkdir(parents=True, exist_ok=True)
                        for small in ("raw.jsonl", "run.json"):
                            if (f / small).is_file():
                                shutil.copy2(f / small, part / small)
                                copied += 1
        except OSError as exc:
            self.log(f"  주의: 로그 복사 중 오류 ({exc})")
        self.log(f"  실행 폴더의 로그·요약 {copied}개를 Drive 로 복사했습니다")

    # ---- shutdown -----------------------------------------------------------------------------
    def start_watchdog(self):
        if not self.watchdog_on:
            return
        try:
            self.local.mkdir(parents=True, exist_ok=True)
            pid_path = self.local / "autopilot_watchdog.pid"
            if pid_path.is_file():       # an older watchdog of an earlier autopilot: replace it
                self.kill_pid_file(pid_path, grace=5)
            (self.local / "autopilot.disarm").unlink(missing_ok=True)
            self.beat()
            script = self.local / "autopilot_watchdog.py"
            script.write_text(WATCHDOG_SOURCE, encoding="utf-8")
            cfg = {"local_dir": str(self.local), "runs": str(self.runs), "started": self.started,
                   "stale_sec": self.watchdog_sec, "interval": max(5.0, min(60.0, self.watchdog_sec / 10)),
                   "hard_deadline": self.started + self.max_sec + 3600, "flush_ms": self.flush_ms,
                   "shutdown": self.do_shutdown, "drive_log": str(self.home / "autopilot.log")}
            proc = subprocess.Popen([sys.executable, str(script), json.dumps(cfg)], start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    env=self.infer_env)
            pid_path.write_text(f"{proc.pid}\n")
            self.log(f"감시 프로세스 시작 (pid {proc.pid}): 박동이 {self.watchdog_sec / 60:g}분 넘게 멈추고 작업이 없으면 런타임 삭제")
        except OSError as exc:
            self.log(f"주의: 감시 프로세스를 못 띄움 ({exc})")

    def shutdown(self):
        if self.shutdown_attempted:
            return
        if not self.do_shutdown:
            self.log("AP_SHUTDOWN=0: 런타임을 지우지 않습니다 (시험 모드)")
            self.shutdown_attempted = True
            return
        self.log(f"Drive 를 비우고(최대 {self.flush_ms / 60000:g}분) 런타임을 삭제합니다")
        self.shutdown_attempted = True     # from here on nothing is written under the Drive mountpoint
        try:
            from google.colab import drive
            drive.flush_and_unmount(timeout_ms=self.flush_ms)
            print("Drive flush_and_unmount 끝", flush=True)
        except Exception as exc:   # noqa: BLE001 - shutting down regardless
            print(f"주의: Drive 정리 실패 ({exc}). 그래도 런타임을 삭제합니다", flush=True)
        for attempt in range(1, 6):
            error = []

            def call():
                try:
                    from google.colab import runtime
                    runtime.unassign()
                except Exception as exc:   # noqa: BLE001
                    error.append(exc)

            worker = threading.Thread(target=call, daemon=True)
            worker.start()
            worker.join(timeout=120)
            if worker.is_alive():
                print(f"unassign 시도 {attempt}: 120초 안에 끝나지 않음", flush=True)
            elif error:
                print(f"unassign 시도 {attempt} 실패: {error[0]!r}", flush=True)
            else:
                print("unassign 요청 보냄", flush=True)
            time.sleep(self.unassign_retry_sec)
        print("런타임 삭제가 확인되지 않았습니다. Colab 화면의 '런타임 연결 해제 및 삭제'로 지우세요. "
              "감시 프로세스도 다시 시도합니다", flush=True)


def fallback(ap, exc):
    """The autopilot itself failed: let the current job finish (with the hang check), then shut down anyway."""
    if ap.shutdown_attempted:
        return
    ap.log("자동 진행기 오류: " + "".join(traceback.format_exception_only(type(exc), exc)).strip())
    ap.log(traceback.format_exc())
    # Wait for the current job, or for any live job when the error came before one was chosen,
    # with the hang check (a pid whose folder's files stop changing counts as hung).
    def live_pid_files():
        if ap.current_desc is not None:
            return [ap.current_desc["pid"]] if Autopilot.pid_alive(ap.current_desc["pid"]) else []
        try:
            return [p for p in list(ap.runs.glob("*/*.pid")) + list(ap.runs.glob("*.pid")) if Autopilot.pid_alive(p)]
        except OSError:
            return []

    def folder_size(pid_file):
        try:
            return sum(f.stat().st_size for f in Path(pid_file).parent.iterdir() if f.is_file())
        except OSError:
            return -1

    last_size, last_change = None, time.time()
    while True:
        live = live_pid_files()
        if not live or ap.elapsed() >= ap.max_sec or ap.stop_files():
            break
        size = sum(folder_size(p) for p in live)
        if size != last_size:
            last_size, last_change = size, time.time()
        elif time.time() - last_change > ap.hang_sec:
            break
        ap.beat()
        time.sleep(ap.poll)
    for p in live_pid_files():
        ap.log(f"  남은 프로세스를 멈춥니다: {p}")
        Autopilot.kill_pid_file(p)
    ap.consume_stop_files()
    ap.shutdown_reason = "자동 진행기 오류 뒤 정리"
    ap.finish()


def main(env=None):
    ap = None
    try:
        ap = Autopilot(env)
        ap.run()
    except KeyboardInterrupt:
        if ap is not None:
            ap.log("셀 중단: 진행기만 멈춥니다. 돌던 작업은 그대로이고, 감시 프로세스가 작업이 끝나고 "
                   f"{ap.watchdog_sec / 60:g}분 뒤 런타임을 지웁니다 (계속 쓰려면 /content/autopilot.disarm 을 만드세요)")
            ap.write_status("interrupted")
    except Exception as exc:   # noqa: BLE001
        if ap is None:
            print("자동 진행기를 만들지 못했습니다: " + repr(exc), flush=True)
            return None
        try:
            fallback(ap, exc)
        except KeyboardInterrupt:
            ap.log("셀 중단(오류 처리 중): 감시 프로세스가 정리합니다")
        except Exception as exc2:   # noqa: BLE001
            print("오류 처리 중 다시 오류: " + repr(exc2) + ". 감시 프로세스가 정리합니다", flush=True)
    return ap


if __name__ == "__main__":
    _ap = main()
    if "get_ipython" not in globals() and _ap is not None and not _ap.do_shutdown:
        sys.exit(0 if _ap.results and all(r["result"] in ("ok", "already_done") for r in _ap.results) else 1)
