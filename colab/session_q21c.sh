#!/usr/bin/env bash
# GPU 한 세션: Q21 8B 판의 실제 실행 조건 판정 — 03_계획/지금_할_일.md 분류 갈래 1·3번.
# autopilot 의 session:q21c 작업이 부른다(보통 같은 런타임에서 session:q21b 다음). 설정은 코드 묶음이 아니라 Drive 의
# $KW_PERSIST/configs/q21c.json 이다: 맥이 q21b 의 fold 기록으로 중첩 임계값·융합 계수·fold별 A 프로브를 만들어
# 올린다(tools/q21b_judge.py). 설정이 없으면 Q21C_WAIT_MIN 분(기본 90)까지 기다리고, 그래도 없으면 끝낸다.
#
#   bash colab/session_q21c.sh              분리 프로세스로 띄운다
#   bash colab/session_q21c.sh status       진행 상황
#
# 하는 일 (결과는 사진 없이 $KW_PERSIST 아래, 마지막에 $KW_PERSIST/sessions/q21c/DONE)
#  0. q21b(또는 조각 q21b_f1·f2·all 셋)가 OK 로 끝났는지 확인(아니면 바로 끝냄). 8B 가중치가 없으면 받고 확인(tools/q21_verify_weights.py).
#  1. fold 0·1·2 마다 그 fold 의 8B 어댑터(에폭 3) + 그 fold 를 뺀 A 프로브 + 그 fold 의 중첩 임계값·융합 계수로
#     머리줄만(47토큰) 강제, 설정의 배치·묶기(제출 조건, 기본 배치 4·묶기 4) → runs/expB_v1h_v1c_f<k>_q21a8b/val_e3_<forced.out_tag>
#  2. 전체 데이터 어댑터 + 최종 임계값 + 전체 A 프로브로 bench200 전체 생성(설정의 bench.runs, 기본 배치 4·묶기 4 와 배치 8·묶기 8): 시간과 최대 메모리
#     (기록용. 정식 리허설은 ZIP 을 만든 뒤 따로)
# 조각 실행 (런타임 하나에 6시간을 넘기지 않으려고): session:q21c_forced 는 1만(q21b_f1·f2 가 OK 여야 함),
# session:q21c_bench 는 2만(q21b_all 이 OK 여야 함). 둘 다 같은 Drive 설정 configs/q21c.json 을 읽는다.
set -uo pipefail

TAG="${Q21C_TAG:-q21c}"
PART="${Q21C_PART:-every}"
MODE="${1:-start}"
KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export KW_RAW_DIR="${KW_RAW_DIR:-/content}"
export KW_DATA_DIR="${KW_DATA_DIR:-/content/kw_data}"
KW_RUNS="${KW_RUNS:-/content/runs}"
if [ -z "${KW_PERSIST:-}" ]; then
  if [ -d /content/drive/MyDrive/kwater ]; then KW_PERSIST=/content/drive/MyDrive/kwater/expB; else KW_PERSIST=/content/persist; fi
fi
export KW_PERSIST KW_RUNS
KW_FMT="${KW_FMT:-v1h_v1c}"
KW_FOLDS="${KW_FOLDS:-$KW_REPO/splits/folds_v1_k3_seed42.json}"
PY="${PY:-python3}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
DRIVE_CFG="$KW_PERSIST/configs/q21c.json"
DRIVE_FILES="$KW_PERSIST/configs/q21c"
LOG="$KW_RUNS/session_$TAG.log"
PID_FILE="$KW_RUNS/session_$TAG.pid"
KEEP="$KW_PERSIST/sessions/$TAG"
SCRATCH="${KW_SCRATCH:-/content/scratch}"
LOCAL="$SCRATCH/$TAG"
WAIT_MIN="${Q21C_WAIT_MIN:-90}"

alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }
case "$MODE" in
  status)
    if alive; then echo "상태: 진행 중 (pid $(cat "$PID_FILE"))"; else echo "상태: 프로세스 없음"; fi
    [ -f "$LOG" ] && grep -aE '^\[[0-9:]+\]' "$LOG" | tail -n 12; [ -f "$KEEP/DONE" ] && cat "$KEEP/DONE"; exit 0 ;;
  start|__body) ;;
  *) echo "모르는 동작: $MODE (start, status)"; exit 2 ;;
esac
mkdir -p "$KW_RUNS"
if [ "$MODE" = "start" ] && [ "${KW_DETACH:-1}" != "0" ]; then
  if alive; then echo "이미 진행 중입니다 (pid $(cat "$PID_FILE"))"; exit 0; fi
  if command -v setsid >/dev/null 2>&1; then nohup setsid bash "$0" __body >> "$LOG" 2>&1 < /dev/null &
  else nohup bash "$0" __body >> "$LOG" 2>&1 < /dev/null &
  fi
  echo $! > "$PID_FILE"
  echo "세션 작업을 분리 프로세스로 띄웠습니다 (pid $(cat "$PID_FILE")). 로그: $LOG"
  exit 0
fi

cd "$KW_REPO" || exit 2
mkdir -p "$KEEP" "$SCRATCH" "$LOCAL"; rm -f "$KEEP/DONE"
for v in $("$PY" -c 'import dataclasses; from kw.rt.config import RuntimeConfig
print(" ".join("KW_" + f.name.upper() for f in dataclasses.fields(RuntimeConfig)))'); do unset "$v"; done
unset KW_TAG KW_OUT_TAG KW_TRAIN_ARGS KW_INFER_ARGS KW_ADAPTER_RUN KW_MODEL KW_UNITS_BEFORE KW_UNITS_AFTER KW_MODELS_DIR

say() { echo "[$(date -u +%H:%M:%S)] $*"; }
STEPS="$KEEP/steps.jsonl"
ATTEMPT=$(( $(cat "$STEPS" 2>/dev/null | grep -c '"step": "session_start"') + 1 ))
step() { echo "{\"attempt\": $ATTEMPT, \"step\": \"$1\", \"rc\": $2, \"seconds\": $3, \"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$STEPS"; say "STEP $1: 종료 코드 $2 · $3초"; }
since() { echo $(( $(date +%s) - $1 )); }
finish() { cp "$LOG" "$KEEP/session.log" 2>/dev/null || true; echo "$1 $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$KEEP/DONE"; say "끝: $1 ($KEEP)"; }
incomplete() { cp "$LOG" "$KEEP/session.log" 2>/dev/null || true; say "미완료: $1. DONE 없이 끝냅니다"; exit 1; }
keep_copy() { [ -d "$1" ] || return 0; mkdir -p "$2" && cp -R "$1/." "$2/"; }

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$KEEP/gpu.txt" 2>&1
step session_start 0 0
say "세션 $TAG 시작 (시도 $ATTEMPT): $(cat "$KEEP/gpu.txt") · 코드 $(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)"

# ---- 0. q21b result and the Drive config ---------------------------------------------------------------------
ok_done() { [ "$(head -c 2 "$KW_PERSIST/sessions/$1/DONE" 2>/dev/null)" = "OK" ]; }
case "$PART" in
  forced) DO_FORCED=1; DO_BENCH=0; ok_done q21b || { ok_done q21b_f1 && ok_done q21b_f2; } ;;
  bench)  DO_FORCED=0; DO_BENCH=1; ok_done q21b || ok_done q21b_all ;;
  *)      DO_FORCED=1; DO_BENCH=1; ok_done q21b || { ok_done q21b_f1 && ok_done q21b_f2 && ok_done q21b_all; } ;;
esac
if [ "$?" != "0" ]; then
  say "조각 $PART 에 필요한 q21b 작업이 OK 로 끝나지 않았습니다. 기다리지 않고 끝냅니다"
  finish "FAILED q21b_not_ok"; exit 1
fi
say "조각 $PART: 강제 판정 $DO_FORCED · bench $DO_BENCH"
t0=$(date +%s); n=0
while [ ! -f "$DRIVE_CFG" ]; do
  waited=$(( ($(date +%s) - t0) / 60 ))
  if [ "$waited" -ge "$WAIT_MIN" ]; then
    say "$WAIT_MIN 분 동안 $DRIVE_CFG 가 오지 않았습니다. 끝냅니다(런타임은 autopilot 이 지운다)"
    step wait_config 1 "$(since "$t0")"; finish "FAILED no_config"; exit 1
  fi
  # one line every 4 minutes, so the autopilot's 20-minute hang check sees the log grow
  [ $(( n % 8 )) = 0 ] && say "설정을 기다리는 중: $DRIVE_CFG (${waited}분 / ${WAIT_MIN}분)"
  n=$(( n + 1 )); sleep 30
done
step wait_config 0 "$(since "$t0")"
sleep 20    # let Drive finish the probe files uploaded together with the config
cp "$DRIVE_CFG" "$LOCAL/q21c.json"
CFG="$LOCAL/q21c.json"
cp "$CFG" "$KEEP/config_used.json"
jget() { "$PY" -c 'import json,sys; v=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): v=v[int(k)] if isinstance(v, list) else v[k]
print(v if isinstance(v,str) else json.dumps(v, ensure_ascii=False))' "$CFG" "$1"; }
jlist() { jget "$1" | "$PY" -c 'import json,sys; print(" ".join(str(k) for k in json.load(sys.stdin)))'; }
say "설정: $(jget note 2>/dev/null || echo '-')"

# Every probe named in the config: copy to local disk, check sha256 (a probe that differs stops that run)
probe_local() {  # $1 = file name in configs/q21c, $2 = sha256 -> prints the local path or nothing
  [ -n "$1" ] && [ "$1" != "null" ] || return 0
  cp "$DRIVE_FILES/$1" "$LOCAL/$1" 2>/dev/null || { say "프로브가 Drive 에 없습니다: $1"; return 1; }
  [ "$(sha256sum "$LOCAL/$1" | cut -d' ' -f1)" = "$2" ] || { say "프로브 sha256 이 다릅니다: $1"; return 1; }
  echo "$LOCAL/$1"
}

MODEL_DIR="$(jget model.local_dir)"; REV="$(jget model.revision)"
MARK="$MODEL_DIR/.q21_verified_${REV:0:12}"
if [ -f "$MARK" ]; then
  say "8B 가중치가 이미 확인돼 있습니다: $MODEL_DIR"
else
  t0=$(date +%s); mkdir -p "$MODEL_DIR"
  env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE -u PYTHONPATH HF_HUB_DISABLE_PROGRESS_BARS=1 \
    timeout 5400 hf download "$(jget model.repo)" --revision "$REV" --local-dir "$MODEL_DIR" > "$SCRATCH/hf_download_q21c.log" 2>&1
  step download "$?" "$(since "$t0")"
  "$PY" tools/q21_verify_weights.py "$CFG" "$MODEL_DIR" "$KEEP/assets.json"; VRC=$?
  step verify_weights "$VRC" "$(since "$t0")"
  if [ "$VRC" != "0" ]; then rm -rf "$MODEL_DIR"; incomplete "weights"; fi
  touch "$MARK"
fi

KTAG="$(jget adapter_tag)"; EP="$(jget epoch)"
run_name() { if [ "$1" = "none" ]; then echo "expB_${KW_FMT}_all_$KTAG"; else echo "expB_${KW_FMT}_f$1_$KTAG"; fi; }
ensure_adapter() {  # $1 = fold or none: returns 0 when RUN/epoch-EP holds an adapter, and, if the config names a
                    # sha256 for it, that adapter. The sha256 used is appended to $KEEP/adapters.txt either way.
  local n run mirror want got; n="$(run_name "$1")"; run="$KW_RUNS/$n"; mirror="$KW_PERSIST/ckpt/$n"
  mkdir -p "$run"
  [ -f "$run/epoch-$EP/adapter_model.safetensors" ] || { [ -f "$mirror/epoch-$EP.tar" ] && tar -xf "$mirror/epoch-$EP.tar" -C "$run"; }
  got="$(sha256sum "$run/epoch-$EP/adapter_model.safetensors" 2>/dev/null | cut -d' ' -f1)"
  [ -n "$got" ] || return 1
  echo "$1 $n epoch-$EP $got" >> "$KEEP/adapters.txt"
  want="$(jget "adapter_sha256.$1" 2>/dev/null || echo null)"
  [ "$want" = "null" ] || [ -z "$want" ] || [ "$got" = "$want" ]
}
FUSION_ENV=()
fusion_env() {  # $1 = probe local path or "", $2 = weight: fills FUSION_ENV (empty = header P(Y) alone)
  FUSION_ENV=()
  [ -n "$1" ] || return 0
  FUSION_ENV=(KW_FUSION_PROBE="$1" KW_FUSION_MODE="$(jget fusion.mode)" KW_FUSION_WEIGHT_A="$2" KW_FUSION_CODES="$(jget fusion.codes)")
}

# ---- 1. header-forced judgment on the three folds (submission settings) -----------------------------------------
OTAG="$(jget forced.out_tag)"; FBS="$(jget forced.batch_size)"; FPOOL="$(jget forced.pool_below)"; FTOK="$(jget forced.max_new_tokens)"
for K in $( [ "$DO_FORCED" = 1 ] && jlist forced.folds ); do
  NAME="$(run_name "$K")"; RUN="$KW_RUNS/$NAME"; OUT_NAME="val_e${EP}_$OTAG"
  if [ -f "$KW_PERSIST/runs/$NAME/$OUT_NAME/summary.json" ]; then say "$NAME/$OUT_NAME: 이미 있습니다"; continue; fi
  if ! ensure_adapter "$K"; then say "fold $K: 어댑터가 없거나 sha256 이 다릅니다"; step "forced_f$K" 2 0; continue; fi
  PROBE=""
  if [ "$(jget "folds.$K.probe")" != "null" ]; then
    PROBE="$(probe_local "$(jget "folds.$K.probe")" "$(jget "folds.$K.probe_sha256")")" || { step "forced_f$K" 3 0; continue; }
  fi
  fusion_env "$PROBE" "$(jget "folds.$K.weight_a")"
  rm -rf "$RUN/$OUT_NAME"
  t0=$(date +%s)
  say "fold $K: 머리줄 강제 ${FTOK}토큰, 배치 $FBS, 묶기 $FPOOL, 프로브 ${PROBE:+$(basename "$PROBE")} w=$(jget "folds.$K.weight_a")"
  env KW_HEADER_THRESHOLDS="$(jget "folds.$K.thresholds")" "${FUSION_ENV[@]}" \
    "$PY" tools/q21_measure.py -- --folds-file "$KW_FOLDS" --fold "$K" --model "$MODEL_DIR" --adapter "$RUN/epoch-$EP" \
    --out "$RUN/$OUT_NAME" --max-new-tokens "$FTOK" --batch-size "$FBS" --pool-below "$FPOOL" \
    --log-file "$KW_PERSIST/experiments_log.jsonl" --notes "colab $TAG $NAME $OUT_NAME code=$(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)" 2>&1
  FRC=$?
  keep_copy "$RUN/$OUT_NAME" "$KW_PERSIST/runs/$NAME/$OUT_NAME"
  step "forced_f$K" "$FRC" "$(since "$t0")"
done

# ---- 2. bench200 with the all-data adapter and the final settings: time and peak memory -------------------------
# bench.runs: [{"tag", "batch_size", "pool_below"}, ...] (11/29 계획 세션: 배치 4·묶기 4 와 배치 8·묶기 8 을 같이 잰다;
# 배치 4 가 24분 안이면 제출은 배치 4). Without runs, the single bench.tag / batch_size / pool_below.
# An out-of-memory run stops at the first OOM (--abort-on-oom) and is recorded, not retried.
NAME="$(run_name none)"; RUN="$KW_RUNS/$NAME"
BENCH_RUNS="$("$PY" - "$CFG" <<'EOF'
import json, sys
b = json.load(open(sys.argv[1]))["bench"]
runs = b.get("runs") or [{"tag": b["tag"], "batch_size": b["batch_size"], "pool_below": b["pool_below"]}]
print(" ".join(f"{r['tag']}:{int(r['batch_size'])}:{int(r['pool_below'])}" for r in runs))
EOF
)"
bench_done() {  # $1 = output folder name: finished, or stopped by an out-of-memory error (recorded)
  local f="$KW_PERSIST/runs/$NAME/$1"
  [ -f "$f/summary.json" ] && return 0
  [ -f "$f/measure.json" ] && "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("oom_aborted") else 1)' "$f/measure.json"
}
if [ "$DO_BENCH" != 1 ]; then
  say "bench200: 이 조각에서는 하지 않습니다"
elif ! ensure_adapter none; then
  say "전체 데이터 어댑터가 없거나 sha256 이 다릅니다"; step bench 2 0
else
  PROBE=""
  if [ "$(jget bench.probe)" != "null" ]; then PROBE="$(probe_local "$(jget bench.probe)" "$(jget bench.probe_sha256)")" || PROBE="__bad__"; fi
  if [ "$PROBE" = "__bad__" ]; then step bench 3 0; else
    fusion_env "$PROBE" "$(jget bench.weight_a)"
    for SPEC in $BENCH_RUNS; do
      BTAG="${SPEC%%:*}"; REST="${SPEC#*:}"; BBS="${REST%%:*}"; BPOOL="${REST#*:}"
      OUT_NAME="bench200_e${EP}_$BTAG"
      if bench_done "$OUT_NAME"; then say "$NAME/$OUT_NAME: 이미 있습니다"; continue; fi
      rm -rf "$RUN/$OUT_NAME" "$KW_PERSIST/runs/$NAME/$OUT_NAME"
      t0=$(date +%s)
      say "bench200 $BTAG: 전체 생성, 배치 $BBS, 묶기 $BPOOL, 최종 임계값"
      env KW_HEADER_THRESHOLDS="$(jget bench.thresholds)" "${FUSION_ENV[@]}" \
        "$PY" tools/q21_measure.py --abort-on-oom -- --input-dir "$KW_DATA_DIR/val/bench200" --no-score \
        --model "$MODEL_DIR" --adapter "$RUN/epoch-$EP" --out "$RUN/$OUT_NAME" --batch-size "$BBS" \
        --pool-below "$BPOOL" --log-file "$KW_PERSIST/experiments_log.jsonl" \
        --notes "colab $TAG $NAME $OUT_NAME code=$(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)" 2>&1
      BRC=$?
      keep_copy "$RUN/$OUT_NAME" "$KW_PERSIST/runs/$NAME/$OUT_NAME"
      step "bench_$BTAG" "$BRC" "$(since "$t0")"
    done
  fi
fi

MISSING=""
for K in $( [ "$DO_FORCED" = 1 ] && jlist forced.folds ); do [ -f "$KW_PERSIST/runs/$(run_name "$K")/val_e${EP}_$OTAG/summary.json" ] || MISSING="${MISSING:+$MISSING,}forced_f$K"; done
if [ "$DO_BENCH" = 1 ]; then
  for SPEC in $BENCH_RUNS; do bench_done "bench200_e${EP}_${SPEC%%:*}" || MISSING="${MISSING:+$MISSING,}bench_${SPEC%%:*}"; done
fi
[ -z "$MISSING" ] || incomplete "$MISSING"     # no DONE: the autopilot tries once more, finished runs are skipped
finish OK
