#!/usr/bin/env bash
# D1: 주최 측 베이스라인을 고치지 않고 L4에서 200장 실측한다 (python -m kw.bench_baseline).
#
#   bash colab/run_d1_baseline.sh                       환경 확인 → 검증 입력 준비 → 실측 → 원출력 캡처 2차 실행 → 보고서
#                                                       (분리 프로세스로 띄우고 바로 돌아온다)
#   bash colab/run_d1_baseline.sh status                진행 상황. 끝났으면 보고서
#   bash colab/run_d1_baseline.sh wait 240              끝나거나 240초가 지날 때까지 기다린 뒤 상황 출력
#   bash colab/run_d1_baseline.sh units 91.2 90.1 35    단위 잔액(전, 후)과 두 번 읽은 사이의 분을 넣어 보고서를 마무리
#                                                       (GPU 를 쓰지 않는다. 분을 빼면 하네스 실행 시간으로 계산)
#
# 전제: $KW_RAW_DIR 에 kwater-baseline(base_model 포함)과 kwater-train 이 풀려 있고, 이 저장소(코드 묶음)가
# 풀려 있고, colab/setup_env.sh 를 한 번 실행했다. 검증 입력($KW_DATA_DIR/val/bench200)은 없으면 여기서 만든다.
# 중간에 끊기면 같은 명령을 다시 실행한다. 끝난 실행(1차, 캡처)은 다시 돌리지 않는다.
#
# 결과: $KW_RUNS/<이름>/report.md, report.json 과 실행별 로그·출력. 끝나면 $KW_PERSIST/runs/<이름>/ 으로 복사한다
# (사진은 들어 있지 않다). 실험 기록 한 줄은 $KW_PERSIST/experiments_log.jsonl 에 붙는다.
#
# 환경 변수
#   KW_REPO (이 스크립트의 저장소)  KW_RAW_DIR (/content)  KW_DATA_DIR (/content/kw_data)  KW_RUNS (/content/runs)
#   KW_PERSIST        보관 폴더 (기본: Drive 가 있으면 /content/drive/MyDrive/kwater/d1, 없으면 /content/persist)
#   KW_BASELINE_DIR   베이스라인 폴더 (기본 $KW_RAW_DIR/kwater-baseline)
#   KW_D1_INPUT       입력 폴더 (기본 $KW_DATA_DIR/val/bench200)
#   KW_LABEL          보고서에 붙일 이름 (기본: GPU 이름에서 만든다. 예: L4)
#   KW_TAG            실행 이름 뒤에 붙일 꼬리표 (설정을 바꿔 다시 잴 때)
#   KW_D1_CAPTURE     0 이면 캡처 2차 실행을 하지 않는다 (기본 1)
#   KW_D1_FRESH       1 이면 이전 결과를 지우고 새로 잰다 (기본: 이어서)
#   KW_D1_ARGS        kw.bench_baseline 에 덧붙일 인자 (예: "--env KW_BATCH=8")
#   KW_UNITS_BEFORE   시작 전 단위 잔액 (보고서에 남는다)
#   KW_VAL_DIGEST     기대하는 검증 입력 digest (기본: 맥에서 pil 로 만든 값)
#   KW_D1_DRY_RUN     1 이면 GPU 없이 가짜 베이스라인과 시험용 입력으로 같은 흐름을 돈다 (맥에서 확인용)
#   KW_D1_DRY_DIR     그때 쓸 작업 폴더 (기본: 임시 폴더)
#   PY (python3)      KW_DETACH (1; 0 이면 분리하지 않고 끝날 때까지 기다린다)
set -euo pipefail

MODE="${1:-start}"

# Absolute path of this file: the detached copy is started after a cd.
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PY:-python3}"
DRY="${KW_D1_DRY_RUN:-0}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false

if [ "$DRY" = "1" ]; then
  # Everything under one scratch folder: nothing on Drive, nothing in the repository.
  if [ -z "${KW_D1_DRY_DIR:-}" ]; then
    KW_D1_DRY_DIR="$(mktemp -d "${TMPDIR:-/tmp}/kw_d1_dry.XXXXXX")"
  fi
  export KW_D1_DRY_DIR
  mkdir -p "$KW_D1_DRY_DIR"
  KW_RUNS="$KW_D1_DRY_DIR/runs"
  KW_PERSIST="$KW_D1_DRY_DIR/persist"
  BASELINE="$KW_D1_DRY_DIR/baseline"
  INPUT="$KW_D1_DRY_DIR/input"
  LABEL="${KW_LABEL:-dryrun}"
  KW_DETACH="${KW_DETACH:-0}"          # a dry run waits for the result unless told otherwise
  export KW_ALLOW_ENV_MISMATCH=1
else
  export KW_RAW_DIR="${KW_RAW_DIR:-/content}"
  export KW_DATA_DIR="${KW_DATA_DIR:-/content/kw_data}"
  KW_RUNS="${KW_RUNS:-/content/runs}"
  if [ -z "${KW_PERSIST:-}" ]; then
    if [ -d /content/drive/MyDrive/kwater ]; then KW_PERSIST=/content/drive/MyDrive/kwater/d1; else KW_PERSIST=/content/persist; fi
  fi
  BASELINE="${KW_BASELINE_DIR:-$KW_RAW_DIR/kwater-baseline}"
  INPUT="${KW_D1_INPUT:-$KW_DATA_DIR/val/bench200}"
  export HF_HUB_OFFLINE=1
  # The wheelhouse packages installed by colab/setup_env.sh (target mode) come first on the path.
  if [ -f "${KW_ENV_FILE:-/content/kw_env.sh}" ]; then
    # shellcheck disable=SC1090
    . "${KW_ENV_FILE:-/content/kw_env.sh}"
  fi
  if [ -n "${KW_LABEL:-}" ]; then
    LABEL="$KW_LABEL"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    # "Tesla L4" -> L4, "NVIDIA A100-SXM4-40GB" -> A100
    LABEL="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 | sed -E 's/^(NVIDIA|Tesla) +//; s/[^A-Za-z0-9].*$//')"
    LABEL="${LABEL:-gpu}"
  else
    LABEL="nogpu"
  fi
fi
export KW_RUNS KW_PERSIST

NAME="d1_baseline_${LABEL}${KW_TAG:+_$KW_TAG}"
RUN="$KW_RUNS/$NAME"
LOG="$KW_RUNS/$NAME.log"
PID_FILE="$KW_RUNS/$NAME.pid"
EXIT_FILE="$KW_RUNS/$NAME.exit"
KEEP="$KW_PERSIST/runs/$NAME"
EXP_LOG="$KW_PERSIST/experiments_log.jsonl"
CODE="$(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)"
VAL_DIGEST="${KW_VAL_DIGEST:-d7c18a192bf50ea78dfd68c9c017c628c6febeb83dde063fef8c818f44071a35}"

alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

finish() {
  # The exit code is also left in a file: `status` can report it when the run was not detached.
  echo "$1" > "$EXIT_FILE"
  echo "D1_BASELINE_EXIT $1"
  exit "$1"
}

keep() {
  # RUN holds logs, JSON and submission files only: no photo is copied to Drive from here.
  if [ -f "$RUN/report.json" ]; then
    mkdir -p "$KEEP"
    cp -R "$RUN/." "$KEEP/"
    echo "결과를 보관 폴더로 복사했습니다: $KEEP"
  fi
}

harness() {
  # Arguments shared by the measurement and by the report-only pass.
  local extra=()
  if [ -f "$INPUT/truth.jsonl" ]; then extra+=(--truth "$INPUT/truth.jsonl"); fi
  # shellcheck disable=SC2086
  "$PY" -m kw.bench_baseline --baseline-dir "$BASELINE" --input-dir "$INPUT" --out-dir "$RUN" --label "$LABEL" \
    --log-file "$EXP_LOG" ${extra[@]+"${extra[@]}"} "$@" ${KW_D1_ARGS:-}
}

status() {
  if alive; then echo "상태: 실측 중 (pid $(cat "$PID_FILE"))"; else echo "상태: 실측 프로세스 없음"; fi
  if [ -f "$LOG" ]; then tail -n 8 "$LOG"; fi
  if ! alive && [ -f "$RUN/report.md" ]; then
    echo "----- $RUN/report.md"
    cat "$RUN/report.md"
  fi
  if ! alive && [ -f "$EXIT_FILE" ]; then echo "D1_BASELINE_EXIT $(cat "$EXIT_FILE")"; fi
}

case "$MODE" in
  status) status; exit 0 ;;
  wait)
    LIMIT="${2:-240}"; WAITED=0
    while alive && [ "$WAITED" -lt "$LIMIT" ]; do sleep 10; WAITED=$((WAITED + 10)); done
    status; exit 0 ;;
  units)
    BEFORE="${2:?단위 잔액(전)을 주세요}"; AFTER="${3:?단위 잔액(후)을 주세요}"
    cd "$KW_REPO"
    mkdir -p "$KW_PERSIST"
    harness --report-only --units-before "$BEFORE" --units-after "$AFTER" ${4:+--units-elapsed-min "$4"} \
      --notes "colab $NAME units code=$CODE"
    keep
    sed -n '/^## 5\. /,/^## 6\. /p' "$RUN/report.md"
    exit 0 ;;
  start|__body) ;;
  *) echo "모르는 동작: $MODE (start, status, wait, units)"; exit 2 ;;
esac

mkdir -p "$KW_RUNS" "$KW_PERSIST"
cd "$KW_REPO"
if [ "$MODE" = "start" ] && [ "${KW_DETACH:-1}" != "0" ]; then
  if alive; then echo "이미 실측 중입니다 (pid $(cat "$PID_FILE"))"; exit 0; fi
  if command -v setsid >/dev/null 2>&1; then
    nohup setsid bash "$SELF" __body >> "$LOG" 2>&1 < /dev/null &
  else
    nohup bash "$SELF" __body >> "$LOG" 2>&1 < /dev/null &
  fi
  echo $! > "$PID_FILE"
  echo "실측을 분리 프로세스로 띄웠습니다 (pid $(cat "$PID_FILE")). 로그: $LOG"
  echo "진행 확인: bash colab/run_d1_baseline.sh status   ·   기다리기: bash colab/run_d1_baseline.sh wait 240"
  exit 0
fi

rm -f "$EXIT_FILE"
echo "== 1/4 환경 ($NAME, code=$CODE) =="
if [ "$DRY" = "1" ]; then
  echo "시험 실행(KW_D1_DRY_RUN=1): 가짜 베이스라인과 시험용 입력을 씁니다. 숫자는 실측값이 아닙니다. 작업 폴더: $KW_D1_DRY_DIR"
  if [ ! -f "$BASELINE/main.py" ]; then
    mkdir -p "$BASELINE"
    # A copy, so that the fixture in the repository stays as it is (and __pycache__ is left behind).
    (cd "$KW_REPO/tests/fixtures/fake_baseline" && tar -cf - --exclude __pycache__ .) | (cd "$BASELINE" && tar -xf -)
  fi
  if [ ! -f "$INPUT/manifest.jsonl" ]; then
    "$PY" -m kw.bench_baseline --make-demo-input "$INPUT" --demo-n 40
  fi
  export FAKE_BASELINE_SLEEP="${FAKE_BASELINE_SLEEP:-0.05}"
else
  ENV_OK=0
  PY="$PY" KW_BASELINE_DIR="$BASELINE" bash "$KW_REPO/colab/setup_env.sh" --check || ENV_OK=$?
  if [ "$ENV_OK" != "0" ] && [ "${KW_ALLOW_ENV_MISMATCH:-0}" != "1" ]; then
    echo "환경이 채점 환경과 다릅니다. 먼저 bash colab/setup_env.sh 를 실행하세요 (무시하려면 KW_ALLOW_ENV_MISMATCH=1)."
    finish 2
  fi
  for need in "$BASELINE/main.py" "$BASELINE/adapter/adapter_model.safetensors" "$BASELINE/base_model/config.json" \
              "$BASELINE/assets/laws.jsonl" "$KW_REPO/kit_local/kit/check_output.py"; do
    [ -e "$need" ] || { echo "없습니다: $need (docs/D1_베이스라인_실측.md 2절의 준비를 먼저 하세요)"; finish 2; }
  done
fi

echo "== 2/4 검증 입력 =="
if [ "$DRY" != "1" ]; then
  if [ ! -f "$INPUT/manifest.jsonl" ]; then
    [ -f "$KW_RAW_DIR/kwater-train/train.jsonl" ] || { echo "없습니다: $KW_RAW_DIR/kwater-train/train.jsonl"; finish 2; }
    echo "검증 입력이 없어 만듭니다: $KW_DATA_DIR/val (1분쯤)"
    "$PY" -m kw.evalinput build
    "$PY" -m kw.evalinput verify | tail -n 3
  fi
  GOT="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['digest'])" "$(dirname "$INPUT")/build_info.json" 2>/dev/null || echo 없음)"
  if [ "$GOT" = "$VAL_DIGEST" ]; then
    echo "검증 입력 digest 가 맥에서 만든 것과 같습니다: $GOT"
  else
    echo "주의: 검증 입력 digest 가 다릅니다 (지금 $GOT · 기대 $VAL_DIGEST). Pillow 버전이 다르면 JPG 바이트가 달라집니다."
    echo "      시간·메모리 측정에는 영향이 없고, 점수는 맥에서 만든 입력의 점수와 조금 다를 수 있습니다."
  fi
fi
[ -f "$INPUT/manifest.jsonl" ] || { echo "입력 폴더에 manifest.jsonl 이 없습니다: $INPUT"; finish 2; }
echo "입력 $(wc -l < "$INPUT/manifest.jsonl" | tr -d ' ')장: $INPUT"

echo "== 3/4 실측 =="
FLAGS=(--resume)
if [ "${KW_D1_FRESH:-0}" = "1" ]; then FLAGS=(--overwrite); fi
if [ "${KW_D1_CAPTURE:-1}" != "0" ]; then FLAGS+=(--capture); fi
if [ -n "${KW_UNITS_BEFORE:-}" ]; then FLAGS+=(--units-before "$KW_UNITS_BEFORE"); fi
STATUS=0
harness "${FLAGS[@]}" --notes "colab $NAME code=$CODE" || STATUS=$?

echo "== 4/4 보관 =="
keep
if [ -f "$RUN/report.md" ]; then
  echo "----- $RUN/report.md"
  cat "$RUN/report.md"
fi
finish "$STATUS"
