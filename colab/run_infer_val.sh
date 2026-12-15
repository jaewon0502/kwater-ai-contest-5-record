#!/usr/bin/env bash
# 학습한 어댑터로 검증 추론 → 후처리 → 형식 점검 → 채점 (kw.infer_val).
#
#   bash colab/run_infer_val.sh <fold> <epoch>            fold 의 사진을 그 fold 를 빼고 학습한 어댑터로 추론
#   bash colab/run_infer_val.sh <fold> <epoch> status     진행 상황, 끝났으면 점수 요약
#   bash colab/run_infer_val.sh <fold> <epoch> wait 240   끝나거나 240초가 지날 때까지 기다린 뒤 상황 출력
#   bash colab/run_infer_val.sh bench200 <epoch>          시간 실측용 200장, 채점 안 함 (KW_ADAPTER_RUN 으로 어댑터의 실행 이름 지정)
#
# 결과는 <실행 폴더>/val_e<epoch>/ (bench200 은 bench200_e<epoch>/) 에 쓰고, 끝나면 사진이 아닌 파일
# (raw.jsonl, output/, input/, 점수와 요약)을 $KW_PERSIST/runs/<실행 이름>/ 아래로 복사한다.
# 중간에 끊기면 같은 명령을 다시 실행한다. 끝난 배치는 건너뛴다.
#
# 환경 변수 (colab/run_expB.sh 의 것에 더해)
#   KW_INFER_ARGS     kw.infer_val 에 덧붙일 인자 (예: "--plan chunk", "--pool-below 3", "--max-new-tokens 500")
#   KW_ADAPTER_RUN    bench200 일 때 어댑터를 가져올 실행 이름 (기본 expB_<형식>_all)
#   KW_OUT_TAG        결과 폴더 이름 뒤에 붙일 꼬리표 (같은 어댑터를 다른 설정으로 다시 잴 때)
#   KW_UNITS_BEFORE / KW_UNITS_AFTER   단위 잔액 (실험 기록에 남는다)
set -euo pipefail

TARGET="${1:?fold 번호(0, 1, 2) 또는 bench200 을 주세요}"
EPOCH="${2:?에폭 번호(예: 3)를 주세요}"
MODE="${3:-start}"

KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export KW_RAW_DIR="${KW_RAW_DIR:-/content}"
export KW_DATA_DIR="${KW_DATA_DIR:-/content/kw_data}"
KW_RUNS="${KW_RUNS:-/content/runs}"
if [ -z "${KW_PERSIST:-}" ]; then
  if [ -d /content/drive/MyDrive/kwater ]; then KW_PERSIST=/content/drive/MyDrive/kwater/expB; else KW_PERSIST=/content/persist; fi
fi
export KW_PERSIST KW_RUNS
KW_FMT="${KW_FMT:-v1h_v1c}"
KW_MODEL="${KW_MODEL:-$KW_RAW_DIR/kwater-baseline/base_model}"
KW_FOLDS="${KW_FOLDS:-$KW_REPO/splits/folds_v1_k3_seed42.json}"
PY="${PY:-python3}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1

if [ "$TARGET" = "bench200" ]; then
  NAME="${KW_ADAPTER_RUN:-expB_${KW_FMT}_all${KW_TAG:+_$KW_TAG}}"
  OUT_NAME="bench200_e${EPOCH}${KW_OUT_TAG:+_$KW_OUT_TAG}"
  # bench200 is drawn from every fold, so it holds training photos of any adapter: timing and format only.
  INPUT=(--input-dir "$KW_DATA_DIR/val/bench200" --no-score)
else
  NAME="expB_${KW_FMT}_f${TARGET}${KW_TAG:+_$KW_TAG}"
  OUT_NAME="val_e${EPOCH}${KW_OUT_TAG:+_$KW_OUT_TAG}"
  INPUT=(--folds-file "$KW_FOLDS" --fold "$TARGET")
fi
RUN="$KW_RUNS/$NAME"
ADAPTER="$RUN/epoch-$EPOCH"
OUT="$RUN/$OUT_NAME"
LOG="$RUN/$OUT_NAME.log"
PID_FILE="$RUN/$OUT_NAME.pid"
KEEP="$KW_PERSIST/runs/$NAME/$OUT_NAME"

alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

status() {
  if alive; then echo "상태: 추론 중 (pid $(cat "$PID_FILE"))"; else echo "상태: 추론 프로세스 없음"; fi
  [ -f "$OUT/raw.jsonl" ] && echo "raw.jsonl $(wc -l < "$OUT/raw.jsonl")줄"
  [ -f "$LOG" ] && tail -n 6 "$LOG"
  if [ -f "$OUT/summary.json" ]; then
    "$PY" - "$OUT/summary.json" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))["scores"]
t = s["timing"]
print(f"형식 점검 {'통과' if s['format_ok'] else '실패'} (유효 결과 {s['kit_valid']}/{s['kit_total']})")
if "rule_score" in s:
    print(f"규칙 점수 {s['rule_score']:.2f} / 70 · 주요 8종 {s['major8_score']:.2f} · 무효 {s['n_invalid']} · 빠짐 {s['n_missing']}")
    print("코드별 F1: " + ", ".join(f"{c} {r['f1']:.2f}" for c, r in s["per_code"].items() if r["f1"] is not None))
print(f"생성 {t['generate_seconds']:.0f}초 (사진당 {t['seconds_per_photo']:.2f}초) · 배치 {t['n_batches']}개 (패딩 {t['n_padded_batches']}개) · "
      f"상한 도달 {t['n_hit_cap']}장 · 출력 없음 {t['n_no_text']}장 · 헤더 확률 {t['n_with_header_probs']}장 · 파싱 실패 {s['postprocess'].get('n_parse_failed')}장")
EOF
  fi
}

case "$MODE" in
  status) status; exit 0 ;;
  wait)
    LIMIT="${4:-240}"; WAITED=0
    while alive && [ "$WAITED" -lt "$LIMIT" ]; do sleep 10; WAITED=$((WAITED + 10)); done
    status; exit 0 ;;
  start|__body) ;;
  *) echo "모르는 동작: $MODE (start, status, wait)"; exit 2 ;;
esac

mkdir -p "$RUN"
cd "$KW_REPO"
if [ ! -f "$ADAPTER/adapter_model.safetensors" ] && [ -f "$KW_PERSIST/ckpt/$NAME/epoch-$EPOCH.tar" ]; then
  echo "어댑터를 보관 폴더에서 풉니다: $KW_PERSIST/ckpt/$NAME/epoch-$EPOCH.tar"
  tar -xf "$KW_PERSIST/ckpt/$NAME/epoch-$EPOCH.tar" -C "$RUN"
fi
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "어댑터가 없습니다: $ADAPTER (학습이 그 에폭까지 끝났는지 확인하세요)"; exit 2; }

if [ "$MODE" = "start" ] && [ "${KW_DETACH:-1}" != "0" ]; then
  if alive; then echo "이미 추론 중입니다 (pid $(cat "$PID_FILE"))"; exit 0; fi
  if command -v setsid >/dev/null 2>&1; then
    nohup setsid bash "$0" "$TARGET" "$EPOCH" __body >> "$LOG" 2>&1 < /dev/null &
  else
    nohup bash "$0" "$TARGET" "$EPOCH" __body >> "$LOG" 2>&1 < /dev/null &
  fi
  echo $! > "$PID_FILE"
  echo "추론을 분리 프로세스로 띄웠습니다 (pid $(cat "$PID_FILE")). 로그: $LOG"
  echo "진행 확인: bash colab/run_infer_val.sh $TARGET $EPOCH status   ·   기다리기: bash colab/run_infer_val.sh $TARGET $EPOCH wait 240"
  exit 0
fi

mkdir -p "$KW_PERSIST"
STATUS=0
# shellcheck disable=SC2086
"$PY" -m kw.infer_val "${INPUT[@]}" --model "$KW_MODEL" --adapter "$ADAPTER" --out "$OUT" \
  --log-file "$KW_PERSIST/experiments_log.jsonl" --notes "colab $NAME $OUT_NAME code=$(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)" \
  ${KW_UNITS_BEFORE:+--units-before "$KW_UNITS_BEFORE"} ${KW_UNITS_AFTER:+--units-after "$KW_UNITS_AFTER"} \
  ${KW_INFER_ARGS:-} || STATUS=$?
if [ -f "$OUT/summary.json" ]; then
  mkdir -p "$KEEP"
  cp -R "$OUT/." "$KEEP/"
  echo "결과를 보관 폴더로 복사했습니다: $KEEP"
fi
echo "INFER_VAL_EXIT $STATUS"
exit "$STATUS"
