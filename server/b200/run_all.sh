#!/usr/bin/env bash
# B200 실행 꾸러미 (bundle) entry point: run unattended on one multi-GPU server (8x B200 plan, 12/05), inside the
# PyTorch container (README_교수님.md). Every phase logs under $W/b200_logs and is idempotent: running the same command
# again continues (finished jobs are skipped, training resumes from its checkpoints, the chosen environment rung stays).
#
#   bash run_all.sh                 # all phases: preflight env smoke model data bench jobs package
#   bash run_all.sh status          # read-only progress (also: preflight | env | smoke | model | data | bench | jobs |
#                                   #   package | wipe); "package" alone packs whatever finished, e.g. after a stop
#   KW_HOURS=12 (default)           # the whole run, setup and checks included, ends within this many hours
#   KW_DRYRUN=1 bash run_all.sh     # print what would run (no GPU needed)
#
# Environment ladder (B200 research 12/02: torch 2.11 pins triton 3.6.0, below fla's Blackwell minimum 3.7.1, and Qwen3.5
# GDN training has NaN / misaligned-address reports on exactly B200 + torch 2.11 + triton 3.6):
#   rung A  the image's torch 2.11 + triton 3.6.0 + fla-core 0.6.0 (what the A100 runs used)
#   rung B  A with triton 3.7.1 from the bundle's wheels (fla's Blackwell minimum)
#   rung C  fla-core removed: transformers' own torch implementation of the gated delta rule (slower, no Triton)
# smoke = tools/b200_kernel_check.py (fla vs the float32 torch reference at the 27B shapes); bench = 4 training steps of
# the v2 fold-0 run vs the A100 step losses (tools/b200_bench_check.py). A failure moves one rung down and checks again;
# past C the run stops with the reason in $W/b200_logs/STATUS, except a bench failure on C: the VLM jobs are then off
# ($W/b200_logs/vlm_off) and only the classifier jobs run. SDPA's cuDNN backend is off (KW_SDP_NO_CUDNN=1).
#
# Inputs (next to this script, made on the Mac by tools/build_b200_bundle.sh): code.tar.gz, data.tar, jobs.txt,
# requirements_base.txt, requirements_pinned.txt, requirements_triton_fallback.txt, wheels/, BUNDLE_MANIFEST.sha256,
# DATA_FILES.sha256. Work area $KW_B200_WORK (default /work), about 300 GB free (preflight warns below 250 GiB and stops
# below 150 GiB, less the 27B weights already there on a restart; a job does not start below KW_MIN_FREE_GIB, 30).
# Disk (review 096ab49): a finished (OK) job's resume checkpoints are deleted after its collect, the probe and bench
# checkpoints after the probe phase, and package moves the adapters into the models tar (tar --remove-files).
# Weights, two ways: the server downloads the pinned public revision from the Hub (internet), or the weights folder
# from Drive (tools/build_b200_weights.sh: the 27B files + kw_assets.json with every sha256) is put at $B/weights
# or given as KW_WEIGHTS_DIR; it is copied to $W/work/models and every file checked against kw_assets.json.
# Jobs (planning 12/02): one shared queue in jobs.txt order (tier 1 first: base v2 folds 1, 2, all and the fold-0
# validation; tier 2 seeds of the same recipe; tier 3 few variants); each free GPU takes the next line. A job starts
# only if its estimated end (A100 hours / bench speed) is at least KW_MARGIN_HOURS (0.75) before the limit, and is
# killed at 2x its estimate or at the end of the window. A VLM member group (folds 0-2, all) is admitted on its longest
# line (+0.5 h for a fold line) and closed whole once a line is skipped for time; a GPU whose two jobs in a row fail
# within 15 min takes no more jobs (each such job is released once for another GPU). No selection on the server: the fixed list only. Each finished job is copied into $W/b200_results/<job>/ at once (PROGRESS.txt lists them),
# so a stop at any time keeps every finished job.
# Result: $W/b200_results_<UTC date>.tar.gz (bf16 adapters, validation records, logs, SHA256SUMS; no checkpoints).
set -uo pipefail
B="$(cd "$(dirname "$0")" && pwd)"; W="${KW_B200_WORK:-/work}"; DRY="${KW_DRYRUN:-}"; PY="${KW_PYTHON:-python}"
LOG="$W/b200_logs"; UP="$W/upload"; JOBS_DIR="$W/jobs"; WORK="$W/work"; RES="$W/b200_results"
WEIGHTS="${KW_WEIGHTS_DIR:-$B/weights}"; CLAIMS="$W/.claims"
HOURS="${KW_HOURS:-12}"; RESERVE=1500   # 25 min kept for packing at the end (resume checkpoints, three files)
MARGIN_H="${KW_MARGIN_HOURS:-0.75}"  # Gemini plan 12/02: no job starts whose estimated end is later than limit - 45 min
                                     # (per-job collect is minutes, the final pack of about 25 GB with the full queue,
                                     # no gzip, 5-10 min, plus the fold models; RESERVE 25 min)
MIN_FREE="${KW_MIN_FREE_GIB:-30}"    # GiB free at $W below which a worker starts no further job
export KW_QWEN35_MODEL=27b KW_SDP_NO_CUDNN="${KW_SDP_NO_CUDNN-1}" PYTHONDONTWRITEBYTECODE=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_BREAK_SYSTEM_PACKAGES=1   # the pytorch 2.11 image is a Debian system python (PEP 668); rehearsal 12/02
mkdir -p "$LOG" 2>/dev/null || { echo "cannot write $LOG"; exit 2; }
if ! [[ "$HOURS" =~ ^[0-9]+$ ]] || [ "$((10#$HOURS))" -lt 1 ]; then   # bash arithmetic: a fraction would leave END empty
  echo "STOPPED KW_HOURS must be a whole number of hours such as 8 (got '$HOURS')" | tee "$LOG/STATUS"; exit 2; fi
HOURS=$((10#$HOURS)); END=$(( $(date +%s) + HOURS * 3600 ))
say() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG/run_all.log"; }
x() { if [ -n "$DRY" ]; then echo "+ $*" | tee -a "$LOG/run_all.log"; else "$@"; fi; }
stop() {        # reason: logged, STATUS written, the logs packed for return, exit
  say "STOP: $1"; echo "STOPPED $1" > "$LOG/STATUS"
  [ -n "$DRY" ] || tar -czf "$W/b200_logs_$(date -u +%Y%m%d_%H%M).tar.gz" -C "$W" "$(basename "$LOG")" 2>/dev/null
  exit 3
}
left() { echo $(( END - RESERVE - $(date +%s) )); }   # seconds left for work in this run
rung() { cat "$LOG/rung" 2>/dev/null || echo A; }
src() { if [ -d "$B/wheels" ]; then echo "--no-index --find-links $B/wheels"; fi; }
free_gib() { df -Pk "$W" | awk 'NR==2 {print int($4/1048576)}'; }
drop_ckpt() {   # job folders...: their resume checkpoints (adapter + AdamW state, about 1.4 GB each, 2 kept per run); the
  [ -n "$DRY" ] && return 0   # epoch-N adapters stay (gen jobs read them, collect casts them)
  local j; for j in "$@"; do rm -rf "$j"/private/runs/*/ckpt; done
}

preflight() {   # GPU, driver, disk, internet, bundle hashes: a mismatch stops here with the reason in the log
  say "preflight"
  (cd "$B" && x sha256sum -c --quiet BUNDLE_MANIFEST.sha256) > "$LOG/manifest_check.txt" 2>&1 || stop "bundle files differ from BUNDLE_MANIFEST.sha256 (copy again)"
  if [ -n "$DRY" ]; then say "(dry) skip hardware checks"; echo online > "$LOG/internet"; return; fi
  command -v nvidia-smi > /dev/null || stop "nvidia-smi not found (run the container with --gpus all)"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv > "$LOG/gpus.csv" 2>&1 \
    || stop "nvidia-smi failed: $(tail -n 2 "$LOG/gpus.csv")"
  local n mem drv free
  n=$(($(wc -l < "$LOG/gpus.csv") - 1))
  mem=$(awk -F', ' 'NR>1 {gsub(/ MiB/,"",$3); if (min=="" || $3+0<min) min=$3+0} END {print min}' "$LOG/gpus.csv")
  drv=$(awk -F', ' 'NR==2 {print $4}' "$LOG/gpus.csv")
  say "GPUs $n, smallest memory ${mem} MiB, driver $drv"
  [ "$n" -ge 1 ] || stop "no GPU"
  [ "${mem:-0}" -ge 76800 ] || stop "a GPU has less than 75 GiB (${mem} MiB); the 27B bf16 LoRA needs about 60-70 GiB"
  [ "${drv%%.*}" -ge 570 ] || stop "driver $drv is older than 570 (CUDA 12.8 needs >= 570)"
  timeout --kill-after=60 600 "$PY" -c 'import torch, sys; torch.zeros(1, device="cuda"); print("cuda init ok", torch.cuda.device_count())' \
    > "$LOG/cuda_init.txt" 2>&1 \
    || stop "CUDA does not start ($(tail -n 1 "$LOG/cuda_init.txt")). On HGX B200 check: systemctl status nvidia-fabricmanager"
  local have need=150 want=250   # GiB: hard stop / warning; a restart has the 27B (about 52 GiB) on disk already
  free=$(free_gib); have=$(du -sk "$WORK/models/Qwen3.8-27B" 2>/dev/null | awk '{print int($1/1048576)}')
  need=$((need - ${have:-0})); want=$((want - ${have:-0})); [ "$need" -ge 40 ] || need=40
  say "free disk at $W: ${free} GiB (27B weights already there: ${have:-0} GiB)"
  [ "$free" -ge "$need" ] || stop "need >= $need GiB free at $W (weights 54 GB, data, checkpoints; 300 GB advised), have ${free} GiB"
  [ "$free" -ge "$want" ] || say "WARNING: ${free} GiB free at $W, under the advised $want GiB; jobs stop starting below $MIN_FREE GiB"
  if "$PY" -c 'import urllib.request; urllib.request.urlopen("https://huggingface.co", timeout=15)' > /dev/null 2>&1; then
    echo online > "$LOG/internet"; say "internet: huggingface.co reachable"
  else echo offline > "$LOG/internet"; say "internet: huggingface.co NOT reachable (weights must be in $WEIGHTS)"
    [ -f "$WEIGHTS/kw_assets.json" ] || stop "no internet and no weights folder ($WEIGHTS with kw_assets.json)"; fi
}

apply_rung() {  # the container starts from the image each time: re-apply the chosen rung
  case "$(rung)" in
    A) ;;
    B) x "$PY" -m pip install -q --no-cache-dir --no-deps --require-hashes $(src) -r "$B/requirements_triton_fallback.txt" \
         >> "$LOG/pip_rung.log" 2>&1 || stop "rung B: triton 3.7.1 install failed ($LOG/pip_rung.log)" ;;
    C) x "$PY" -m pip uninstall -y -q fla-core >> "$LOG/pip_rung.log" 2>&1; true ;;
  esac
  [ -n "$DRY" ] || "$PY" -c 'import importlib.util as u, sys
t = __import__("triton").__version__ if u.find_spec("triton") else None
print("rung", sys.argv[1], "triton", t, "fla", bool(u.find_spec("fla")))' "$(rung)" | tee -a "$LOG/run_all.log"
}

next_rung() {   # reason -> one rung down (A -> B -> C), or stop
  case "$(rung)" in A) echo B > "$LOG/rung" ;; B) echo C > "$LOG/rung" ;; *) stop "$1 (every rung tried; logs in $LOG)" ;; esac
  say "$1 -> rung $(rung)"
  rm -f "$LOG/bench_ok"
  apply_rung
}

env_setup() {   # code, then the pinned packages on top of the image's torch (from wheels/ without internet)
  say "env"
  [ -f "$WORK/kw/BUNDLE_COMMIT" ] || { x mkdir -p "$WORK/kw" && x tar -xzf "$B/code.tar.gz" -C "$WORK/kw"; } || stop "code.tar.gz unpack failed"
  if [ -d "$B/wheels/torch" ] && ! "$PY" -c 'import torch' > /dev/null 2>&1; then   # offline venv route (KW_WITH_TORCH)
    x "$PY" -m pip install -q --no-cache-dir --no-index --find-links "$B/wheels/torch" "torch==2.11.0+cu128" \
      > "$LOG/pip_torch.log" 2>&1 || stop "torch from wheels/torch failed ($LOG/pip_torch.log)"
  fi
  x "$PY" -m pip install -q --no-cache-dir --ignore-installed $(src) -r "$B/requirements_base.txt" > "$LOG/pip_base.log" 2>&1 \
    || stop "pip base packages failed ($LOG/pip_base.log)"
  x "$PY" -m pip install -q --no-cache-dir --ignore-installed --no-deps --require-hashes $(src) -r "$B/requirements_pinned.txt" \
    > "$LOG/pip_pinned.log" 2>&1 || stop "pip pinned packages failed ($LOG/pip_pinned.log)"
  # optional, EVA-02 classifier only: timm (and torchvision when the image has none); a failure never stops the run,
  # the EVA probe then fails and only the EVA jobs drop
  if ! "$PY" -c 'import torchvision' > /dev/null 2>&1; then
    x "$PY" -m pip install -q --no-cache-dir --no-deps --require-hashes $(src) -r "$B/requirements_torchvision.txt" \
      >> "$LOG/pip_extra.log" 2>&1 || say "torchvision install failed ($LOG/pip_extra.log): the EVA classifier will drop"
  fi
  x "$PY" -m pip install -q --no-cache-dir --no-deps --require-hashes $(src) -r "$B/requirements_clf_extra.txt" \
    >> "$LOG/pip_extra.log" 2>&1 || say "timm install failed ($LOG/pip_extra.log): the EVA classifier will drop"
  apply_rung
  x timeout --kill-after=60 600 "$PY" - > "$LOG/versions.txt" 2>&1 <<'PY' || stop "environment check failed or hung ($LOG/versions.txt)"
import sys, torch, transformers, peft, accelerate
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("transformers", transformers.__version__, "peft", peft.__version__, "accelerate", accelerate.__version__)
arch = torch.cuda.get_arch_list(); print("arch list", arch)
cap = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]; print("capabilities", cap)
want = {"transformers": "5.2.0", "peft": "0.19.1", "accelerate": "1.10.1"}
bad = {k: v for k, v in want.items() if {"transformers": transformers.__version__, "peft": peft.__version__, "accelerate": accelerate.__version__}[k] != v}
if bad: sys.exit(f"version mismatch {bad}")
need = {f"sm_{a}{b}" for a, b in cap}
if not need <= set(arch): sys.exit(f"torch has no kernels for {need - set(arch)}")
PY
}

smoke() {       # kernel check on the current rung; a failure moves down and checks again
  say "smoke"
  local rc
  while true; do   # 30 min at most: a Triton or GPU hang is a failure (rc 124/137) and moves one rung down
    x timeout --kill-after=60 1800 "$PY" "$WORK/kw/tools/b200_kernel_check.py" --json "$LOG/kernel_$(rung).json" \
      > "$LOG/kernel_$(rung).txt" 2>&1; rc=$?
    [ -n "$DRY" ] && return 0
    if [ "$(rung)" = C ]; then   # no fla on purpose: only the GPU matmul part counts (exit 2 = fla absent)
      [ "$rc" = 2 ] && { say "rung C: GPUs ok, torch gated delta rule"; return 0; }
      stop "GPU check failed on rung C ($LOG/kernel_C.txt)"
    fi
    [ "$rc" = 0 ] && { say "kernel check passed on rung $(rung)"; return 0; }
    next_rung "kernel check failed on rung $(rung) (rc $rc, $LOG/kernel_$(rung).json)"
  done
}

model() {       # the pinned public 27B revision: from the Drive weights folder when given, else from the Hub (no token)
  say "model"
  local m="$WORK/models/Qwen3.8-27B"
  if [ -f "$WEIGHTS/kw_assets.json" ]; then
    if [ ! -f "$m/.weights_checked" ]; then
      say "weights from $WEIGHTS (copy and sha256 check, a few minutes)"
      x mkdir -p "$m" && x cp -a "$WEIGHTS/." "$m/" || stop "copying the weights folder failed"
      x "$PY" - "$m" > "$LOG/weights_check.txt" 2>&1 <<'PY' || stop "weights differ from kw_assets.json ($LOG/weights_check.txt)"
import hashlib, json, sys
from pathlib import Path
m = Path(sys.argv[1]); rec = json.loads((m / "kw_assets.json").read_text())
bad = []
for name, want in rec["sha256"].items():
    h = hashlib.sha256()
    with open(m / name, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    if h.hexdigest() != want:
        bad.append(name)
print("checked", len(rec["sha256"]), "files, revision", rec["revision"], "bad", bad)
sys.exit(1 if bad or not rec.get("verified_against_hub") else 0)
PY
      x cp "$m/kw_assets.json" "$LOG/model_assets.json"; [ -n "$DRY" ] || touch "$m/.weights_checked"
    fi
  elif [ "$(cat "$LOG/internet" 2>/dev/null)" != online ]; then stop "no internet and no weights folder"; fi
  (if [ -z "$DRY" ]; then cd "$WORK/kw" || exit 2; fi   # 3 attempts of at most 3 h (55.6 GB; the hub resumes partial files)
   for a in 1 2 3; do
     x timeout --kill-after=60 10800 "$PY" -m kw.qwen35 download --out "$m" --assets "$LOG/model_assets.json" && exit 0
     echo "download attempt $a failed (rc $?)"; [ "$a" = 3 ] || sleep 120
   done; exit 1) > "$LOG/model.log" 2>&1 || stop "weights download / check failed after 3 attempts ($LOG/model.log)"
}

data() {        # provided photos and labels, B0 adapters, external crops: unpacked once, every file checked
  say "data"
  [ -f "$UP/.data_checked" ] && return 0
  x mkdir -p "$UP" && x tar -xf "$B/data.tar" -C "$UP" || stop "data.tar unpack failed"
  (if [ -z "$DRY" ]; then cd "$UP" || exit 2; fi; x sha256sum -c --quiet "$B/DATA_FILES.sha256") > "$LOG/data_check.txt" 2>&1 \
    || stop "unpacked data differ from DATA_FILES.sha256 ($LOG/data_check.txt)"
  [ -n "$DRY" ] || touch "$UP/.data_checked"
}

prepare() {     # name [pre_run]: a job's private root, a hard-link copy of upload (kw --private-root refuses paths
  local p="$JOBS_DIR/$1/private" t n=0   # resolving outside); pre_run unpacks every upload/pre/<run>_eN.tar (members
  [ -f "$p/inputs.sha256" ] && return 0  # epoch-N/...) into runs/<run>/, e.g. the A100 v2 fold-0 epoch-2 and epoch-3
  x mkdir -p "$p" && { x cp -al "$UP/." "$p/" 2>/dev/null || x cp -a "$UP/." "$p/"; }
  if [ -n "${2:-}" ]; then
    x mkdir -p "$p/runs/$2"
    if [ -n "$DRY" ]; then x tar -xf "$UP/pre/$2_e*.tar" -C "$p/runs/$2"; else
      for t in "$UP/pre/$2"_e*.tar; do [ -f "$t" ] && tar -xf "$t" -C "$p/runs/$2" && n=$((n + 1)); done
      if [ "$n" -gt 0 ]; then say "pre-run $2: $n adapters unpacked"; else say "pre-run $2 missing"; fi
    fi
  fi
  [ -n "$DRY" ] || ( cd "$p" && find . -type f ! -name 'inputs.sha256*' ! -name .data_checked -print0 | xargs -0 sha256sum | sed 's|  \./|  |' > inputs.sha256.tmp && mv inputs.sha256.tmp inputs.sha256 )
}

run_job() {     # gpu name recipe "steps" hours seconds [envs...]: one server/vast_cls_v2.sh run, killed after `seconds`
  local gpu="$1" name="$2" recipe="$3" steps="$4" hours="$5" secs="$6"; shift 6
  local rl="$JOBS_DIR/$name/run.log" pre="" e; [ -n "$DRY" ] && rl=/dev/null
  for e in "$@"; do case "$e" in KW_PRE_RUN=*) pre="${e#KW_PRE_RUN=}" ;; esac; done
  prepare "$name" "$pre"; x mkdir -p "$JOBS_DIR/$name"
  # a restart counts the job's budget from now: vast_cls_v2.sh keeps out/started_epoch of the first launch (downtime
  # included), so a resumed job would stop at once on "budget"; `timeout` below bounds this launch anyway
  [ -n "$DRY" ] || rm -f "$JOBS_DIR/$name/private/out/started_epoch"
  (if [ -z "$DRY" ]; then cd "$WORK/kw" || exit 2; fi
   x timeout --kill-after=120 "$secs" env CUDA_VISIBLE_DEVICES="$gpu" KW_SHM="$JOBS_DIR/$name/private" KW_WORK="$WORK" \
     KW_RECIPE="$recipe" KW_PLAN="env inputs $steps" KW_BUDGET_HOURS="$hours" KW_RUN_MAX_HOURS="$hours" KW_DROP_RUNS=0 \
     KW_KILL_AT=$(( $(date +%s) + secs )) "$@" bash server/vast_cls_v2.sh) > "$rl" 2>&1
}

collect_one() { # copy one finished (or stopped) job's records and bf16 adapters into the results folder right away
  x "$PY" "$WORK/kw/tools/collect_results.py" --jobs "$JOBS_DIR" --out "$RES" --only "$1" >> "$LOG/collect.log" 2>&1 \
    || say "collect $1 reported problems ($LOG/collect.log)"
  [ -n "$DRY" ] || { mkdir -p "$RES"; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $1 $(cat "$JOBS_DIR/$1/private/out/DONE" 2>/dev/null || echo 'stopped (no DONE)')" >> "$RES/PROGRESS.txt"; }
}

decode_check() { # bench job: greedy generation (fla recurrent kernel, causal_conv1d_update: every OOF and gen step) of 8
  local name="$1" p="$JOBS_DIR/$1/private" o rc; o="$LOG/decode_$(rung)"   # fold-0 photos with the shipped A100 v2 fold-0
  # epoch-3 adapter on GPU 0, 15 min at most. Returns 0 pass, 1 a kernel-like failure (hang, crash, GPU error, no finite
  # header), 2 a setup fault (Python error before any GPU trouble): the caller moves a rung down only on 1
  if [ -z "$DRY" ]; then
    [ -f "$UP/pre/v2_f0_e3.tar" ] || { say "decode check skipped (no pre/v2_f0_e3.tar in the bundle)"; return 0; }
    rm -rf "$p/decode" "$o" && mkdir -p "$p/decode" && tar -xf "$UP/pre/v2_f0_e3.tar" -C "$p/decode" || return 2
  fi
  (if [ -z "$DRY" ]; then cd "$WORK/kw" || exit 2; fi
   x timeout --kill-after=60 900 env CUDA_VISIBLE_DEVICES=0 KW_DATA_DIR="$p/kw_data" KW_RAW_DIR="$p/kw_data" \
     PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY" -m kw.infer_cls_v2 --model "$WORK/models/Qwen3.8-27B" \
     --adapter "$p/decode/epoch-3" --folds-file splits/folds_v1_k3_seed42.json --fold 0 --limit 8 --no-prefix \
     --batch-size 8 --out "$o") > "$LOG/decode_$(rung).log" 2>&1; rc=$?
  [ -n "$DRY" ] && return 0
  rm -rf "$p/decode"
  if [ "$rc" != 0 ]; then   # the last lines go to run_all.log: whoever reads it can tell a false rung-down from a real one
    say "decode check rc $rc, last lines of $LOG/decode_$(rung).log:"
    tail -n 5 "$LOG/decode_$(rung).log" | sed 's/^/  | /' | tee -a "$LOG/run_all.log"
    case "$rc" in 124|134|137|139) return 1 ;; esac   # timeout, abort, kill, segfault
    grep -qiE "cuda|triton|fla[./]|cublas|cudnn|nccl|misaligned|illegal (memory|instruction)|out of memory" "$LOG/decode_$(rung).log" \
      && return 1
    return 2
  fi
  "$PY" - "$o" >> "$LOG/decode_$(rung).log" 2>&1 <<'PY'   # rc 0, 8 records, finite header logits (at least one parsed)
import json, math, sys
d = sys.argv[1]; n = json.load(open(f"{d}/summary.json"))["n"]
rows = [json.loads(l) for l in open(f"{d}/raw.jsonl") if l.strip()]
vals = [v for r in rows for v in list((r.get("header_logits") or {}).values()) + list((r.get("header_probs") or {}).values())]
ok = n == 8 and len(rows) == 8 and bool(vals) and all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)
print("decode check", "pass" if ok else "fail", {"n": n, "parsed": sum(bool(r.get("header_probs")) for r in rows), "values": len(vals)})
sys.exit(0 if ok else 1)
PY
}

bench() {       # 4 training steps of the v2 fold-0 run on GPU 0 vs the A100 record, then the decode check; a failure
  say "bench"   # moves one rung down
  [ -f "$LOG/bench_ok" ] && { say "bench passed before on rung $(cat "$LOG/bench_ok")"; return 0; }
  [ -f "$LOG/vlm_off" ] && { say "bench failed on every rung before ($(cat "$LOG/vlm_off")): classifier jobs only"; return 0; }
  local name
  while true; do
    name="bench_$(rung)"
    [ "$(left)" -gt 1800 ] || stop "less than 30 min left for the bench (KW_HOURS=$HOURS)"
    say "bench on rung $(rung) ($name, GPU 0)"
    run_job 0 "$name" v2 cand_f0 24 "$(min "$(left)" 5400)" KW_TRAIN_MAX_STEPS=4 < /dev/null   # 90 min at most (a hang = a failure)
    [ -n "$DRY" ] && { decode_check "$name" < /dev/null; return 0; }
    cp "$JOBS_DIR/$name/run.log" "$LOG/bench_$(rung)_run.log" 2>/dev/null
    local d; d=$(cat "$JOBS_DIR/$name/private/out/DONE" 2>/dev/null || echo "no DONE")
    case "$d" in   # only a training failure or a hang says something about the kernels; anything earlier is a setup fault
      OK*|"FAILED train_"*|"no DONE") ;;
      *) stop "bench job stopped before training ($d): not a kernel problem, see $LOG/bench_$(rung)_run.log" ;;
    esac
    if "$PY" "$WORK/kw/tools/b200_bench_check.py" --log "$JOBS_DIR/$name/private/out/train_v2_f0.log" \
         --ref "$WORK/kw/server/b200/ref_v2f0_a100_steps.json" --json "$LOG/bench_$(rung).json" > "$LOG/bench_$(rung).txt" 2>&1; then
      cp "$LOG/bench_$(rung).json" "$LOG/bench.json"
      say "bench passed on rung $(rung): $(grep -o '"speed_vs_a100": [0-9.]*' "$LOG/bench.json")"
      local dc; decode_check "$name" < /dev/null; dc=$?
      if [ "$dc" = 0 ]; then
        rung > "$LOG/bench_ok"; say "decode check passed on rung $(rung)"; return 0
      elif [ "$dc" = 2 ] || [ "$(rung)" = C ]; then   # a setup fault says nothing about the kernels, and training works
        rung > "$LOG/bench_ok"          # here: keep the rung and the run (fold scoring may fail) rather than stop it
        say "decode check failed on rung $(rung) (rc $dc, $LOG/decode_$(rung).log): continuing on this rung"; return 0
      fi
      next_rung "decode check failed on rung $(rung) ($LOG/decode_$(rung).log)"
    else
      if [ "$(rung)" = C ]; then   # every rung failed: the VLM jobs are off, the classifiers (no 27B, no fla) still run
        echo "bench failed on rung C: $(tail -n 1 "$LOG/bench_C.txt" 2>/dev/null)" > "$LOG/vlm_off"   # (review c643f83)
        say "VLM jobs off (the bench failed on every rung, $LOG/bench_C.txt): classifier jobs only"
        [ -n "$DRY" ] || { mkdir -p "$RES"; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) VLM jobs off: the bench failed on every rung (b200_logs/bench_C.txt); classifier jobs only" >> "$RES/PROGRESS.txt"; }
        return 0
      fi
      next_rung "bench failed on rung $(rung) ($LOG/bench_$(rung).txt)"
    fi
    smoke
  done
}

min() { if [ "$1" -lt "$2" ]; then echo "$1"; else echo "$2"; fi; }

group_of() { local n="$1"; [[ "$n" == clf_* ]] && { echo "$n"; return; }; n="${n%_all}"; echo "${n%_f[0-9]}"; }

probe_one() {   # gpu group "jobs.txt line": a few steps of the group's fold-0 job; prints ok | oom | fail:<why>
  local gpu="$1" group="$2" tier name recipe steps a100h envs pname pstep d log; read -r tier name recipe steps a100h envs <<< "$3"
  shift 3; pname="probe_$group"
  if [[ "$group" == clf_* ]]; then pstep="${group}_f0"; envs="$envs KW_CLF_MAX_STEPS=3 KW_CLF_SAVE_FOLD=0 $*"
  else pstep="cand_f0"; envs="$envs KW_TRAIN_MAX_STEPS=3 $*"; fi
  if [ "$group" = curr ]; then   # cross the curriculum stage boundary within 3 steps: 16 external rows = one stage-1 step,
    envs="$envs KW_V2_EPOCHS=2 KW_V2_EXT_ONLY_EPOCHS=1 KW_V2_MIX_FROM=2 KW_V2_EXT_LIMIT=16"   # then steps 2-3 in stage 2
  fi
  [ -n "$DRY" ] || rm -rf "$JOBS_DIR/$pname"
  # shellcheck disable=SC2086
  run_job "$gpu" "$pname" "$recipe" "$pstep" 2 "$(min "$(left)" 2400)" $envs < /dev/null > /dev/null   # stdout = the result
  [ -n "$DRY" ] && { echo ok; return; }
  d="$JOBS_DIR/$pname/private"; log="$JOBS_DIR/$pname/run.log"
  if grep -qiE "out of memory|OutOfMemoryError" "$log" "$d"/out/*.log 2>/dev/null; then echo oom; return; fi
  if [ "$group" = curr ] && ! grep -q '"stage": "provided"' "$d/runs/v2_f0/steps.jsonl" 2>/dev/null; then
    echo "fail:the probe did not reach the organizer stage"; return; fi
  if [[ "$group" == clf_* ]]; then
    [ -s "$d/runs/${pstep}/oof_f0.jsonl" ] && [ -f "$d/runs/${pstep}/summary.json" ] && { echo ok; return; }
    echo "fail:no OOF or summary (run.log)"; return
  fi
  "$PY" - "$d/out/train_v2_f0.log" > /dev/null 2>&1 <<'PY' || { echo "fail:no finite training loss (train_v2_f0.log)"; return; }
import json, math, sys
rows = [json.loads(l[6:]) for l in open(sys.argv[1], errors="replace") if l.startswith("train {")]
sys.exit(0 if rows and all(math.isfinite(r["loss"]) for r in rows) else 1)
PY
  ls -d "$d"/runs/v2_f0/ckpt/step-* > /dev/null 2>&1 || { echo "fail:no checkpoint saved"; return; }
  "$PY" "$WORK/kw/tools/collect_results.py" --jobs "$JOBS_DIR" --out "$W/probe_collect" --only "$pname" > /dev/null 2>&1 \
    || { echo "fail:collect failed"; return; }
  echo ok
}

probe_gpu() {   # gpu "group|line" ...: this GPU's probes in order; results to $LOG/probe.txt
  local gpu="$1" item group line r; shift
  for item in "$@"; do
    group="${item%%|*}"; line="${item#*|}"
    r=$(probe_one "$gpu" "$group" "$line")
    if [ "$r" = oom ] && [[ "$group" == clf_* ]]; then      # memory: once more with half the batch (no accumulation flag)
      say "probe $group: out of memory, retry with batch 8"; r=$(probe_one "$gpu" "$group" "$line" KW_CLF_BATCH=8)
      [ "$r" = ok ] && echo "$group KW_CLF_BATCH=8" >> "$LOG/probe_env.txt"
    fi
    echo "$group $r" >> "$LOG/probe.txt"; say "probe $group: $r"
    if [ "$r" != ok ]; then
      echo "$group" >> "$LOG/probe_failed.txt"
      [ -n "$DRY" ] || { mkdir -p "$RES"; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) recipe $group dropped: probe $r" >> "$RES/PROGRESS.txt"; }
    fi
  done
}

probe() {       # every recipe group of jobs.txt except v2 (the bench covers it): a few steps each, in parallel on the GPUs
  say "probe"
  [ -f "$LOG/probe_done" ] && { say "probe done before"; drop_ckpt "$JOBS_DIR"/probe_* "$JOBS_DIR"/bench_*; return 0; }
  local ngpu g i=0 group; declare -A seen; local -a lists
  ngpu=$([ -n "$DRY" ] && echo "${KW_DRY_GPUS:-8}" || nvidia-smi -L | wc -l)
  rm -f "$LOG/probe.txt" "$LOG/probe_failed.txt" "$LOG/probe_env.txt"
  while read -r line; do
    group=$(group_of "$(awk '{print $2}' <<< "$line")")
    [ "$group" = v2 ] && continue; [[ "$group" == gen_* ]] && continue   # gen jobs train nothing: no probe
    [ -f "$LOG/vlm_off" ] && [[ "$group" != clf_* ]] && continue         # VLM jobs off: classifier probes only
    [ -n "${seen[$group]:-}" ] && continue; seen[$group]=1
    lists[$((i % ngpu))]+="${group}|${line}"$'\n'; i=$((i + 1))
  done < <(grep -v '^[[:space:]]*#' "$B/jobs.txt" | grep -v '^[[:space:]]*$')
  for ((g = 0; g < ngpu; g++)); do
    [ -n "${lists[$g]:-}" ] || continue
    mapfile -t items < <(printf '%s' "${lists[$g]}")
    probe_gpu "$g" "${items[@]}" &
  done
  wait
  [ -n "$DRY" ] || touch "$LOG/probe_done"
  drop_ckpt "$JOBS_DIR"/probe_* "$JOBS_DIR"/bench_*   # setup runs: their checkpoints are never resumed
  say "probe: $(grep -c ' ok$' "$LOG/probe.txt" 2>/dev/null || echo 0) ok, $(sort -u "$LOG/probe_failed.txt" 2>/dev/null | wc -l | tr -d ' ') dropped"
}


estimate() {    # a100_hours -> "est cap" hours here (speed: the median of finished jobs' A100-h / hours, else the
  local speed     # bench's; cap = 2 x est, at least 1 h)
  speed=$(awk '{print $2}' "$LOG/speeds.txt" 2>/dev/null | sort -g | awk '{v[NR] = $1} END {if (NR) print (NR % 2 ? v[(NR + 1) / 2] : (v[NR / 2] + v[NR / 2 + 1]) / 2)}')
  [ -n "$speed" ] || speed=$(grep -o '"speed_vs_a100": [0-9.]*' "$LOG/bench.json" 2>/dev/null | awk '{print $2}')
  awk -v h="$1" -v s="${speed:-1}" 'BEGIN { if (s <= 0) s = 1; e = h / s; c = 2 * e; if (c < 1) c = 1; printf "%.2f %.1f\n", e, c }'
}

job_ok() {      # name: DONE says OK, and a classifier job also has its all-data model (vast_cls_v2.sh ends a classifier
  grep -qs '^OK' "$JOBS_DIR/$1/private/out/DONE" || return 1   # job "OK" even when a step failed; review c643f83)
  [[ "$1" != clf_* ]] || [ -f "$JOBS_DIR/$1/private/runs/${1}_all/summary.json" ]
}

vlm_group() {   # name -> its group when the time decision is per group (the VLM members: not v2, clf_*, gen_*), else ""
  local g; g=$(group_of "$1")
  [[ "$1" == clf_* || "$1" == gen_* || "$g" == v2 ]] || echo "$g"
}

group_hours() { # group -> the largest a100_hours of its jobs.txt lines (as group_of: strip _all, then _fN)
  grep -v '^[[:space:]]*#' "$B/jobs.txt" \
    | awk -v g="$1" 'NF { n = $2; sub(/_all$/, "", n); sub(/_f[0-9]$/, "", n); if (n == g && $5 + 0 > m) m = $5 + 0 } END { print m + 0 }'
}

worker() {      # one GPU takes the next unclaimed jobs.txt line (file order = priority); a failed job does not stop it,
  local gpu="$1" tier name recipe steps a100h envs est cap l secs vg tst why pass fails=0 mine=" "   # but two in a row
  for pass in 1 2; do   # that fail within 15 min do (review c643f83); pass 2: lines another GPU released after a fast
  while read -r tier name recipe steps a100h envs; do   # failure (.retry) when this GPU was already past them
    if [ "$pass" = 2 ] && { [ ! -d "$CLAIMS/$name.retry" ] || [[ "$mine" == *" $name "* ]]; }; then continue; fi
    if job_ok "$name"; then continue; fi
    if [ -f "$LOG/vlm_off" ] && [[ "$name" != clf_* ]]; then continue; fi   # the bench failed on every rung: classifiers only
    if grep -qxF "$(group_of "$name")" "$LOG/probe_failed.txt" 2>/dev/null; then continue; fi   # its recipe failed the probe
    if [ -z "$DRY" ] && [ "$(free_gib)" -lt "$MIN_FREE" ] 2>/dev/null; then   # disk nearly full: start nothing, unclaimed
      if mkdir "$CLAIMS/$name.lowdisk" 2>/dev/null; then                     # (a GPU may take it once space is back)
        say "GPU $gpu: skip $name (tier $tier, $(free_gib) GiB free at $W, under $MIN_FREE GiB)"
        mkdir -p "$RES"; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $name not started (disk: under $MIN_FREE GiB free)" >> "$RES/PROGRESS.txt"
      fi
      continue
    fi
    mkdir "$CLAIMS/$name" 2>/dev/null || continue                      # another GPU has it
    vg=$(vlm_group "$name")
    if [ -n "$vg" ] && [ -d "$CLAIMS/$vg.closed" ]; then                # a line of its group was skipped for time
      say "GPU $gpu: skip $name (tier $tier, group $vg closed for time)"
      [ -n "$DRY" ] || { mkdir -p "$RES"; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $name skipped (group $vg closed for time)" >> "$RES/PROGRESS.txt"; }
      continue
    fi
    envs="$envs $(awk -v g="$(group_of "$name")" '$1 == g {sub($1 " ", ""); print}' "$LOG/probe_env.txt" 2>/dev/null)"
    read -r est cap <<< "$(estimate "$a100h")"
    # classifiers: each step is bounded by KW_CLF_MAX_MIN, not by the VLM speed, so a fast bench must not shrink the cap
    # below the A100 figure (it would cut the last fold, the OOF step)
    [[ "$name" == clf_* ]] && cap=$(awk -v c="$cap" -v a="$a100h" 'BEGIN { printf "%.1f", (a + 0 > c + 0 ? a : c) }')
    # a VLM group (folds 0-2 and all) is useful only whole: every line is admitted on the group's longest estimate, a
    # fold line with 0.5 h more (the group's later lines start later), so the time test fails on f0 rather than on _all
    tst="$est"; why=""
    if [ -n "$vg" ]; then
      read -r tst _ <<< "$(estimate "$(group_hours "$vg")")"
      [[ "$name" == *_all ]] || tst=$(awk -v e="$tst" 'BEGIN { printf "%.2f", e + 0.5 }')
      why=", group $vg ${tst} h"
    fi
    l=$(left)
    if awk -v e="$tst" -v n="$(date +%s)" -v end="$END" -v m="$MARGIN_H" 'BEGIN { exit !(n + e * 3600 > end - m * 3600) }'; then
      say "GPU $gpu: skip $name (tier $tier, estimate ${est} h${why} would end later than ${MARGIN_H} h before the limit)"
      [ -n "$DRY" ] || { mkdir -p "$RES"; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $name skipped (no time)" >> "$RES/PROGRESS.txt"; }
      if [ -n "$vg" ] && mkdir "$CLAIMS/$vg.closed" 2>/dev/null; then   # its remaining lines free their GPUs for later jobs
        say "GPU $gpu: group $vg closed for time: its remaining lines are skipped"
        [ -n "$DRY" ] || echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) group $vg closed for time ($name skipped): its remaining lines are skipped" >> "$RES/PROGRESS.txt"
      fi
      continue
    fi
    secs=$(min "$l" "$(awk -v c="$cap" 'BEGIN { printf "%d", c * 3600 + 0.5 }')")
    say "GPU $gpu: start $name (tier $tier, $recipe: $steps; estimate ${est} h, stop after $((secs / 60)) min; ${envs:-no extra env})"
    local t0 resumed=""; t0=$(date +%s)
    [ -d "$JOBS_DIR/$name/private/runs" ] && [ -n "$(ls -A "$JOBS_DIR/$name/private/runs" 2>/dev/null)" ] && resumed=1
    # shellcheck disable=SC2086
    run_job "$gpu" "$name" "$recipe" "${steps//,/ }" "$cap" "$secs" $envs < /dev/null
    # measured speed (A100-h / hours) for later estimates: not for resumed jobs (part of the work was done before) nor
    # classifiers (rough A100 figure) nor a shipped pre-run scored without training (v2_f0), and at most 1.5 x the bench
    # speed (planning 12/02 queue simulation)
    if [ -z "$DRY" ] && [ -z "$resumed" ] && [[ "$name" != clf_* ]] && [[ "$envs" != *KW_PRE_RUN=* ]] \
       && grep -qs '^OK' "$JOBS_DIR/$name/private/out/DONE"; then
      local b; b=$(grep -o '"speed_vs_a100": [0-9.]*' "$LOG/bench.json" 2>/dev/null | awk '{print $2}')
      awk -v n="$name" -v h="$a100h" -v s="$(( $(date +%s) - t0 ))" -v b="${b:-0}" \
        'BEGIN { if (s > 60) { v = h * 3600 / s; if (b > 0 && v > 1.5 * b) v = 1.5 * b; printf "%s %.3f\n", n, v } }' >> "$LOG/speeds.txt"
    fi
    say "GPU $gpu: $name ended: $(cat "$JOBS_DIR/$name/private/out/DONE" 2>/dev/null || echo 'no DONE (stopped or failed; run.log)')"
    collect_one "$name" < /dev/null
    # finished: its resume checkpoints go (a failed or stopped job keeps them, so a restart resumes it)
    if job_ok "$name"; then fails=0; drop_ckpt "$JOBS_DIR/$name"
    elif [ -z "$DRY" ] && [ $(( $(date +%s) - t0 )) -lt 900 ]; then   # failed within 15 min: this GPU (fault, memory
      [[ "$name" == clf_* ]] || fails=$((fails + 1))                   # held by another process) or the job itself; a
      if mkdir "$CLAIMS/$name.retry" 2>/dev/null; then                 # classifier (another code path) never counts
        rmdir "$CLAIMS/$name"; mine+="$name "; say "GPU $gpu: $name failed within 15 min: released once for another GPU"
      fi
      if [ "$fails" -ge 2 ]; then   # the GPU itself is checked; job-side failures must not stop healthy GPUs (review dce7037)
        if gpu_healthy "$gpu"; then
          say "GPU $gpu: two fast failures, GPU healthy: keeps taking jobs"; fails=0
        elif mkdir "$CLAIMS/breaker.1" 2>/dev/null || mkdir "$CLAIMS/breaker.2" 2>/dev/null; then   # at most two GPUs stop
          say "GPU $gpu: two jobs in a row failed within 15 min and the GPU check failed ($LOG/gpu${gpu}_health.txt): GPU $gpu takes no more jobs"
          mkdir -p "$RES"; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) GPU $gpu takes no more jobs: two fast failures and a failed GPU check" >> "$RES/PROGRESS.txt"
          return 0
        else
          say "GPU $gpu: two fast failures and a failed GPU check, but two GPUs already stopped: keeps taking jobs"; fails=0
        fi
      fi
    else fails=0; fi
  done < <(grep -v '^[[:space:]]*#' "$B/jobs.txt" | grep -v '^[[:space:]]*$')
  done
}

gpu_healthy() { # gpu -> 0 when a 70 GiB allocation and a bf16 4096^2 matmul work on it within 180 s (log: gpu<N>_health.txt)
  CUDA_VISIBLE_DEVICES="$1" timeout --kill-after=30 180 "$PY" - > "$LOG/gpu$1_health.txt" 2>&1 <<'PY'
import torch
x = torch.empty(70 * 2**30 // 2, dtype=torch.bfloat16, device="cuda")
del x
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
r = float((a @ a).float().abs().mean())
assert r == r and r > 0
print("healthy", torch.cuda.get_device_name(0), round(r, 3))
PY
}

jobs() {        # one worker per GPU; their PIDs are kept here (never `jobs -p`: this function shadows the builtin)
  say "jobs (rung $(rung), $(( $(left) / 60 )) min left)"
  local ngpu g p alive poll=15 deadline=$(( END - RESERVE + 600 ))   # every job's timeout has fired 10 min before this
  local -a pids=()
  ngpu=$([ -n "$DRY" ] && echo "${KW_DRY_GPUS:-8}" || nvidia-smi -L | wc -l)   # tests: KW_DRY_GPUS=1 (one log writer)
  [ -n "$DRY" ] && poll=1
  rm -rf "$CLAIMS" && mkdir -p "$CLAIMS"
  for ((g = 0; g < ngpu; g++)); do worker "$g" & pids+=("$!"); done
  while :; do      # a worker stuck past every timeout (e.g. a process in uninterruptible GPU sleep) must not block package
    alive=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ "$alive" = 0 ] && break
    if [ "$(date +%s)" -ge "$deadline" ]; then
      say "workers still running 10 min past the job limit: stopped, packaging what finished"
      for p in "${pids[@]}"; do pkill -TERM -P "$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null; done
      break
    fi
    sleep "$poll"
  done
  say "all GPU queues finished"
}

package() {     # every job collected again (quick for finished ones), summary, SHA256SUMS, then up to three files:
  say "package"  # scores and logs (send first), the adapters and classifier models (large, planning 12/02) and, optional
  # and packed last, the classifier fold models (planning 12/03)
  x "$PY" "$WORK/kw/tools/collect_results.py" --jobs "$JOBS_DIR" --out "$RES" --logs "$LOG" >> "$LOG/collect.log" 2>&1 \
    || say "collect reported problems ($LOG/collect.log)"
  local ts r j scores models folds
  ts=$(date -u +%Y%m%d_%H%M); r="$(basename "$RES")"; j="$(basename "$JOBS_DIR")"
  scores="$W/b200_results_${ts}_scores.tar"; models="$W/b200_results_${ts}_models.tar"   # no gzip: speed (planning)
  folds="$W/b200_results_${ts}_foldmodels.tar"
  x tar -cf "$scores" -C "$W" --exclude='*_bf16.tar' --exclude='*/model/*.safetensors' --exclude='*/resume_ckpt/*.tar*' \
    "$r" || stop "packing the scores failed"
  # the adapters, models and resume checkpoints (runs that did not finish) move into the models tar (GNU tar
  # --remove-files: not stored twice on a nearly full disk; SHA256SUMS in the scores tar still lists them, and a later
  # package casts them again from the jobs' epoch-N)
  if [ -n "$DRY" ]; then echo "+ tar --remove-files -cf $models (the *_bf16.tar adapters, model/*.safetensors and resume checkpoints)" | tee -a "$LOG/run_all.log"
  else (cd "$W" && find "$r" \( -name '*_bf16.tar' -o -path '*/model/*.safetensors' -o -path '*/resume_ckpt/*/step-*.tar' \) \
          -print > "$LOG/models_list.txt" && tar --remove-files -cf "$models" -T "$LOG/models_list.txt") \
      || stop "packing the models failed"
    sha256sum "$scores" "$models" | tee -a "$LOG/run_all.log"; ls -la "$scores" "$models"; fi
  # third file, optional, last: the classifier fold models straight from the jobs (never copied into the results, so
  # no second copy on disk); a failure here never touches the two files above
  if [ -n "$DRY" ]; then echo "+ tar --remove-files -cf $folds (classifier fold models jobs/clf_*/.../fold_model)" | tee -a "$LOG/run_all.log"
  else (cd "$W" && find "$j" -path "$j/clf_*/private/runs/clf_*_f[0-9]/fold_model/*" -type f -print) > "$LOG/foldmodels_list.txt"
    if [ -e "$folds" ] || [ -e "${folds%.tar}_partial.tar" ]; then folds="$W/b200_results_${ts}_$$_foldmodels.tar"; fi   # same minute
    if [ ! -s "$LOG/foldmodels_list.txt" ]; then   # none (or an earlier package already took them): nothing is removed
      say "no classifier fold models to pack (optional; scores and models are complete)$(ls -t "$W"/b200_results_*_foldmodels.tar 2>/dev/null | head -n 1 | sed 's/^/; an earlier package wrote /')"
    elif (cd "$W" && tar --remove-files -cf "$folds" -T "$LOG/foldmodels_list.txt"); then
      sha256sum "$folds" | tee -a "$LOG/run_all.log"; ls -la "$folds"
    elif [ -e "$folds" ]; then   # --remove-files may already have deleted packed sources: keep what was written, never rm
      mv -f "$folds" "${folds%.tar}_partial.tar"
      say "fold models only partly packed: ${folds%.tar}_partial.tar (optional; scores and models are complete)"
    else say "fold models not packed (optional; scores and models are complete)"; fi
    # every fold-model file in $W goes back, oldest first: an earlier package's too, and a partial one
    folds=$(cd "$W" && ls -tr b200_results_*_foldmodels.tar b200_results_*_foldmodels_partial.tar 2>/dev/null | sed "s|^|$W/|" | tr '\n' ' ')
    folds="${folds% }"; fi
  echo "DONE $scores $models${folds:+ $folds}" > "$LOG/STATUS"
  say "done: $scores (scores and logs, send first) and $models (adapters and models)${folds:+; optional, send last: $folds (classifier fold models)}"
}

status() {      # read-only
  local bs; bs=$(cat "$LOG/bench_ok" 2>/dev/null || echo not yet)
  [ -f "$LOG/vlm_off" ] && bs="failed on every rung, VLM jobs off (classifiers only)"
  echo "status: $(cat "$LOG/STATUS" 2>/dev/null || echo running) | rung $(rung) | bench $bs"
  tail -n 5 "$LOG/run_all.log" 2>/dev/null
  echo "finished jobs (already in $RES):"; cat "$RES/PROGRESS.txt" 2>/dev/null
  local d
  for d in "$JOBS_DIR"/*/; do
    [ -d "$d" ] || continue
    printf '%-14s %s | %s\n' "$(basename "$d")" "$(cat "$d/private/out/DONE" 2>/dev/null || echo running/waiting)" \
      "$(grep '^train {' "$d"/private/out/train_*.log 2>/dev/null | tail -n 1 | grep -o '"epoch": [0-9]*, "step": [0-9]*')"
  done
  if command -v nvidia-smi > /dev/null; then nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; fi
}

wipe() {        # after the result file is returned: provided photos, labels, crops, every private copy and the results
  say "wipe"
  x rm -rf "$UP" "$JOBS_DIR" "$RES" "$CLAIMS" "$W"/b200_results_*.tar.gz
  [ -n "$DRY" ] || { ls -la "$W"; du -sh "$W" 2>/dev/null; }
  echo "also delete the bundle folder itself (it holds data.tar): rm -rf $B"
}

[ -n "${KW_SOURCE_ONLY:-}" ] && return 0 2> /dev/null   # tests: source the functions without running a phase
PHASES="${*:-preflight env smoke model data bench probe jobs package}"
for ph in $PHASES; do   # checked before anything runs: docker options typed after the image name land here (README §2)
  case "$ph" in
    preflight|env|smoke|model|data|bench|probe|jobs|collect|package|status|wipe) ;;
    *) echo "STOPPED unknown phase '$ph' in '$PHASES' (docker options such as -e and -v go before the image name)" \
         | tee "$LOG/STATUS"; exit 2 ;;
  esac
done
case " $PHASES " in   # a new run (a restart included) clears the STATUS of the last one; status and wipe only read
  *" status "*|*" wipe "*) ;;
  *) rm -f "$LOG/STATUS"; say "run start: phases '$PHASES', KW_HOURS=$HOURS" ;;
esac
for ph in $PHASES; do
  case "$ph" in
    preflight) preflight ;; env) env_setup ;; smoke) smoke ;; model) model ;; data) data ;; bench) bench ;; probe) probe ;;
    jobs) jobs ;; collect|package) package ;; status) status ;; wipe) wipe ;;
  esac
done
