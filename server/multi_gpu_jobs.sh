#!/usr/bin/env bash
# Several LoRA_cls_v2 / base-v2 training jobs on one multi-GPU server (8× B200 plan, 03_계획/다음학습_설계/B200_서버_계획.md),
# one job per GPU, each a server/vast_cls_v2.sh run with its own private root. Runs ON the server.
#
#   KW_ROOT=/data/kw bash server/multi_gpu_jobs.sh model                 # download / verify the 27B weights once
#   KW_ROOT=/data/kw KW_JOBS="0:v2f1:v2:cand_f1;1:v2f2:v2:cand_f2;2:v2all:v2:full" KW_BUDGET_HOURS=3 \
#     bash server/multi_gpu_jobs.sh launch                                # one job per "gpu:name:recipe:steps"
#   KW_ROOT=/data/kw bash server/multi_gpu_jobs.sh status | stop | wipe
#
# Layout under KW_ROOT:
#   work/kw            code (git archive of next-train, BUNDLE_COMMIT inside)
#   work/models/Qwen3.8-27B   shared weights (the "model" action; jobs skip their own model step)
#   upload/kw_data/{val/,train_fmt/v1h_v1c/train.jsonl}   provided data (rsync from the Mac)
#   upload/b0/adapter_f{0,1,2}_e3_bf16.tar, upload/b0/b0_f0_hf_val_e3.jsonl   (only for jobs that validate b0)
#   upload/v2/{ext/,train.jsonl,soft_targets.jsonl}   base-v2 inputs (what the recipe should see; J/S only if present)
#   jobs/<name>/private   the job's private root: a copy of upload (kw --private-root refuses paths outside it, and a
#                         symlink resolving outside is refused too), out/, runs/; jobs/<name>/run.log
# Per-job env: CUDA_VISIBLE_DEVICES=<gpu>; KW_V2_SEED / KW_V2_NOMIX pass through to the v2 recipe (KW_JOB_ENV_<name>).
# KW_DRYRUN=1 prints the commands only.
set -uo pipefail
ROOT="${KW_ROOT:?KW_ROOT (server folder)}"; DRY="${KW_DRYRUN:-}"; PY="${KW_PYTHON:-python}"
WORK="$ROOT/work"; UP="$ROOT/upload"; JOBS_DIR="$ROOT/jobs"
x() { if [ -n "$DRY" ]; then echo "+ $*"; else "$@"; fi; }

model() {
  x mkdir -p "$WORK/models"
  if [ -n "$DRY" ]; then echo "+ (cd $WORK/kw && KW_QWEN35_MODEL=27b $PY -m kw.qwen35 download --out $WORK/models/Qwen3.8-27B)"; return; fi
  ( cd "$WORK/kw" && KW_QWEN35_MODEL=27b HF_HUB_OFFLINE=0 "$PY" -m kw.qwen35 download --out "$WORK/models/Qwen3.8-27B" --assets "$ROOT/model_assets.json" )
}

prepare() {   # name -> jobs/<name>/private as a real copy of upload (hard links when on the same disk), and its hashes
  local p="$JOBS_DIR/$1/private"
  [ -d "$p/kw_data" ] && return 0
  x mkdir -p "$p"
  x cp -al "$UP/." "$p/" 2>/dev/null || x cp -a "$UP/." "$p/"
  if [ -z "$DRY" ]; then ( cd "$p" && find . -type f ! -name inputs.sha256 -print0 | xargs -0 sha256sum | sed 's|  \./|  |' > inputs.sha256 ); fi
}

launch() {
  local spec gpu name recipe steps extra
  IFS=';' read -r -a specs <<< "${KW_JOBS:?KW_JOBS (gpu:name:recipe:steps;...)}"
  for spec in "${specs[@]}"; do
    IFS=':' read -r gpu name recipe steps <<< "$spec"
    [ -n "$name" ] && [ -n "$recipe" ] && [ -n "$steps" ] || { echo "bad job spec: $spec"; exit 2; }
    prepare "$name"
    extra="KW_JOB_ENV_${name//[^A-Za-z0-9_]/_}"
    x mkdir -p "$JOBS_DIR/$name"
    if [ -n "$DRY" ]; then
      echo "+ CUDA_VISIBLE_DEVICES=$gpu KW_SHM=$JOBS_DIR/$name/private KW_WORK=$WORK KW_RECIPE=$recipe KW_PLAN='env inputs $steps adapters' ${!extra:-} bash $WORK/kw/server/vast_cls_v2.sh"
      continue
    fi
    # shellcheck disable=SC2086
    ( cd "$WORK/kw" && env CUDA_VISIBLE_DEVICES="$gpu" KW_SHM="$JOBS_DIR/$name/private" KW_WORK="$WORK" KW_RECIPE="$recipe" \
        KW_PLAN="env inputs $steps adapters" KW_BUDGET_HOURS="${KW_BUDGET_HOURS:?KW_BUDGET_HOURS}" \
        KW_RUN_MAX_HOURS="${KW_RUN_MAX_HOURS:-3}" KW_DROP_RUNS=0 ${!extra:-} \
        nohup bash server/vast_cls_v2.sh > "$JOBS_DIR/$name/run.log" 2>&1 & echo $! > "$JOBS_DIR/$name/pid" )
    echo "launched $name on GPU $gpu ($recipe: $steps)"
  done
}

status() {
  local d
  for d in "$JOBS_DIR"/*/; do
    [ -d "$d" ] || continue
    printf '%-12s %s | %s\n' "$(basename "$d")" "$(cat "$d/private/out/DONE" 2>/dev/null || echo running)" \
      "$(tail -n 1 "$d/private/out/steps.log" 2>/dev/null)"
  done
  if command -v nvidia-smi > /dev/null; then nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; fi
}

stop() { local f; for f in "$JOBS_DIR"/*/pid; do [ -f "$f" ] && x kill "$(cat "$f")" 2>/dev/null; done; true; }

wipe() {   # the provided data, AI Hub crops and every private copy; keeps nothing private on the server
  x rm -rf "$UP" "$JOBS_DIR" "$ROOT/model_assets.json"
  [ -n "$DRY" ] || { ls -la "$ROOT"; du -sh "$ROOT" 2>/dev/null; }
}

case "${1:-}" in
  model) model ;;
  launch) launch ;;
  status) status ;;
  stop) stop ;;
  wipe) wipe ;;
  *) echo "usage: KW_ROOT=... $0 model|launch|status|stop|wipe"; exit 2 ;;
esac
