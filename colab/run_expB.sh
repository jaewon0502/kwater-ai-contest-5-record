#!/usr/bin/env bash
# 실험 B LoRA 학습을 Colab에서 띄운다 (분리 프로세스, 이어 달리기).
#
#   bash colab/run_expB.sh <fold|none>            학습 시작 또는 이어 달리기 (바로 돌아온다)
#   bash colab/run_expB.sh <fold|none> status     진행 상황 한 번 출력
#   bash colab/run_expB.sh <fold|none> wait 240   끝나거나 240초가 지날 때까지 기다린 뒤 상황 출력
#   bash colab/run_expB.sh <fold|none> stop       학습 프로세스 종료 (체크포인트는 남는다)
#
# <fold> 는 3-fold 분할에서 검증용으로 뺄 fold 번호(0, 1, 2), none 은 전체 학습.
# 세션이 끊겼으면 데이터와 코드를 다시 풀고 같은 명령을 다시 실행한다. 로컬 체크포인트가 없으면
# $KW_PERSIST/ckpt/<실행 이름>/ 의 tar 에서 이어 간다. 자세한 절차: docs/실험B_실행.md
#
# 바꿀 수 있는 환경 변수 (괄호 안이 기본값)
#   KW_FMT (v1h_v1c)        학습 형식 폴더. data/train_fmt/$KW_FMT/train.jsonl 을 쓴다 (v1h_v1c = Y/N 머리줄 + 압축 프롬프트)
#   KW_RAW_DIR (/content)   kwater-train, kwater-baseline 이 있는 곳
#   KW_DATA_DIR (/content/kw_data)   train_fmt/, val/ 이 있는 곳
#   KW_RUNS (/content/runs) 실행 폴더 (런타임 로컬 디스크)
#   KW_PERSIST (Drive 가 붙어 있으면 /content/drive/MyDrive/kwater/expB, 아니면 /content/persist)
#   KW_MODEL ($KW_RAW_DIR/kwater-baseline/base_model)
#   KW_FOLDS (splits/folds_v1_k3_seed42.json)
#   KW_UNITS_BEFORE         시작할 때의 단위 잔액 (실험 기록에 남는다)
#   KW_TRAIN_ARGS           kw.train_lora 에 그대로 덧붙일 인자 (예: "--seed 43", "--max-pixels 1048576")
#   KW_TAG                  실행 이름 뒤에 붙일 꼬리표 (예: s43). 설정을 바꾸면 꼭 붙인다
#   KW_DETACH (1)           0 이면 분리하지 않고 이 셸에서 실행
set -euo pipefail

FOLD="${1:?fold 번호(0, 1, 2) 또는 none 을 주세요}"
MODE="${2:-start}"

KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export KW_RAW_DIR="${KW_RAW_DIR:-/content}"
export KW_DATA_DIR="${KW_DATA_DIR:-/content/kw_data}"
KW_RUNS="${KW_RUNS:-/content/runs}"
if [ -z "${KW_PERSIST:-}" ]; then
  if [ -d /content/drive/MyDrive/kwater ]; then KW_PERSIST=/content/drive/MyDrive/kwater/expB; else KW_PERSIST=/content/persist; fi
fi
KW_FMT="${KW_FMT:-v1h_v1c}"
KW_MODEL="${KW_MODEL:-$KW_RAW_DIR/kwater-baseline/base_model}"
KW_FOLDS="${KW_FOLDS:-$KW_REPO/splits/folds_v1_k3_seed42.json}"
PY="${PY:-python3}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1

if [ "$FOLD" = "none" ]; then NAME="expB_${KW_FMT}_all"; else NAME="expB_${KW_FMT}_f${FOLD}"; fi
NAME="${NAME}${KW_TAG:+_$KW_TAG}"
RUN="$KW_RUNS/$NAME"
MIRROR="$KW_PERSIST/ckpt/$NAME"
LOG="$RUN/train.log"
PID_FILE="$RUN/train.pid"

alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

status() {
  if alive; then echo "상태: 학습 중 (pid $(cat "$PID_FILE"))"; else echo "상태: 학습 프로세스 없음"; fi
  if [ -f "$LOG" ]; then
    grep -E '^(이어 달리기|처음부터|epoch_complete|TRAIN_COMPLETE|중단|--max-steps)' "$LOG" | tail -n 6 || true
    grep '^train ' "$LOG" | tail -n 3 || true
    if ! alive && ! grep -q '^TRAIN_COMPLETE' "$LOG"; then echo "--- 로그 끝 ---"; tail -n 15 "$LOG"; fi
  fi
  echo "로컬 체크포인트: $(ls "$RUN/ckpt" 2>/dev/null | tr '\n' ' ')"
  echo "보관 폴더($MIRROR): $(ls "$MIRROR" 2>/dev/null | tr '\n' ' ')"
  echo "끝난 에폭 어댑터: $(ls -d "$RUN"/epoch-* 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"
}

case "$MODE" in
  status) status; exit 0 ;;
  wait)
    LIMIT="${3:-240}"; WAITED=0
    while alive && [ "$WAITED" -lt "$LIMIT" ]; do sleep 10; WAITED=$((WAITED + 10)); done
    status; exit 0 ;;
  stop)
    if alive; then kill "$(cat "$PID_FILE")"; echo "종료 신호를 보냈습니다 (pid $(cat "$PID_FILE"))"; else echo "돌고 있는 학습이 없습니다"; fi
    exit 0 ;;
  start) ;;
  *) echo "모르는 동작: $MODE (start, status, wait, stop)"; exit 2 ;;
esac

TRAIN_FILE="$KW_DATA_DIR/train_fmt/$KW_FMT/train.jsonl"
for need in "$TRAIN_FILE" "$KW_DATA_DIR/val/idmap.csv" "$KW_MODEL/config.json" "$KW_FOLDS"; do
  [ -e "$need" ] || { echo "없습니다: $need (docs/실험B_실행.md 의 준비 단계를 먼저 하세요)"; exit 2; }
done
mkdir -p "$RUN" "$MIRROR"
if alive; then echo "이미 학습 중입니다 (pid $(cat "$PID_FILE")). 상태: bash colab/run_expB.sh $FOLD status"; exit 0; fi

CMD=("$PY" -m kw.train_lora --model "$KW_MODEL" --train-file "$TRAIN_FILE" --images jpeg
     --holdout "$FOLD" --out "$RUN" --ckpt-mirror "$MIRROR" --log-file "$KW_PERSIST/experiments_log.jsonl"
     --notes "colab ${NAME} code=$(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)")
[ "$FOLD" = "none" ] || CMD+=(--folds-file "$KW_FOLDS")
[ -z "${KW_UNITS_BEFORE:-}" ] || CMD+=(--units-before "$KW_UNITS_BEFORE")
# shellcheck disable=SC2206
CMD+=(${KW_TRAIN_ARGS:-})

cd "$KW_REPO"
echo "실행 이름 $NAME · 실행 폴더 $RUN · 보관 폴더 $MIRROR"
if [ "${KW_DETACH:-1}" = "0" ]; then
  exec "${CMD[@]}"
fi
if command -v setsid >/dev/null 2>&1; then
  nohup setsid "${CMD[@]}" >> "$LOG" 2>&1 < /dev/null &
else
  nohup "${CMD[@]}" >> "$LOG" 2>&1 < /dev/null &
fi
echo $! > "$PID_FILE"
echo "학습을 분리 프로세스로 띄웠습니다 (pid $(cat "$PID_FILE")). 로그: $LOG"
echo "진행 확인: bash colab/run_expB.sh $FOLD status   ·   기다리기: bash colab/run_expB.sh $FOLD wait 240"
