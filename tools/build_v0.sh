#!/usr/bin/env bash
# 첫 실제 후보 v0 를 만든다: 운영사 공개 어댑터와 기반 모델을 우리 실행 코드(kw/rt)로 돌리는 제출 ZIP.
#
#   bash tools/build_v0.sh             dist/v0_public_adapter.zip 을 만들고 포장 점검을 한다 (약 9GB, 1~2분)
#   bash tools/build_v0.sh --kit       이어서 키트(kit_local/run_local.sh)로 돌려 본다
#   bash tools/build_v0.sh --kit-only  이미 만든 ZIP 을 포장 점검만 다시 하고 키트로 돌린다
#   (--keep-run 을 함께 주면 키트가 푼 제출물 사본 약 8.4GB 를 지우지 않는다)
#
# 들어가는 것 (tools/pack_zip.py 가 tools/assemble_submission.py 로 모은다):
#   base_model/, adapter/   운영사 베이스라인(00_원자료/data/kwater-baseline)의 것을 수정 없이.
#                           같은 디스크면 하드 링크로 모아 디스크를 더 쓰지 않고, 원본은 건드리지 않는다
#   system_prompt.txt       베이스라인의 프롬프트 그대로 (답 형식도 베이스라인 그대로)
#   kw/rt, main.py          우리 실행 코드. 후처리가 베이스라인의 내부 코드 이름을 대회 코드로 바꾼다
#   wheelhouse/, requirements.lock, laws.jsonl, assets.json, README.md, kw_config.json(템플릿 기본값)
#
# 맥(애플 실리콘)에서 --kit 은 ZIP 검사, 오프라인 설치, 보안 제한 없는 실행, 출력 검사까지만 한다.
# GPU 가 없으므로 모델은 올라가지 않고 모든 사진이 "보이는 위험 없음" 줄로 나오는 것이 정상이다:
# 종료 코드 0, 유효 결과 10/10 이면 통과. 실제 모델 실행은 L4 에서 따로 확인해야 한다.
#
# 환경 변수: KW_RAW_DIR (기본: 저장소 옆 00_원자료/data), KW_DIST (기본: dist), PY (기본: .venv/bin/python),
#            KWATER_TIME_LIMIT (기본 1800), KWATER_NO_GPU (기본 1; GPU 가 있는 x86-64 리눅스에서는 0)
set -euo pipefail

BUILD=1
WITH_KIT=0
KEEP_RUN=0
for arg in "$@"; do
  case "$arg" in
    --kit) WITH_KIT=1 ;;
    --kit-only) WITH_KIT=1; BUILD=0 ;;
    --keep-run) KEEP_RUN=1 ;;
    *) echo "모르는 인자: $arg (--kit, --kit-only, --keep-run)"; exit 2 ;;
  esac
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="${KW_RAW_DIR:-$REPO/../00_원자료/data}"
BASELINE="$RAW/kwater-baseline"
DIST="${KW_DIST:-$REPO/dist}"
PY="${PY:-$REPO/.venv/bin/python}"
NAME="v0_public_adapter"
ZIP="$DIST/$NAME.zip"
export PYTHONDONTWRITEBYTECODE=1

cd "$REPO"

# Size, modification time and mode of every source file: packing must leave them as they were.
source_state() {
  "$PY" -B -c '
import os, sys
for root in sys.argv[1:]:
    for folder, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            info = os.stat(os.path.join(folder, name))
            print(os.path.join(folder, name), info.st_size, info.st_mtime_ns, oct(info.st_mode))
' "$BASELINE/base_model" "$BASELINE/adapter" "$BASELINE/wheelhouse" "$BASELINE/system_prompt.txt" | cksum
}

if [ "$BUILD" = 1 ]; then
  for need in base_model/config.json adapter/adapter_config.json system_prompt.txt wheelhouse assets/laws.jsonl; do
    [ -e "$BASELINE/$need" ] || { echo "운영사 베이스라인 파일이 없습니다: $BASELINE/$need"; exit 2; }
  done
  echo "[포장] $ZIP"
  BEFORE="$(source_state)"
  SECONDS=0
  "$PY" -B tools/pack_zip.py --name "$NAME" --out "$ZIP" --link hard \
    --model-dir "$BASELINE/base_model" --adapter-dir "$BASELINE/adapter" --prompt "$BASELINE/system_prompt.txt"
  echo "포장 ${SECONDS}초"
  if [ "$(source_state)" != "$BEFORE" ]; then
    echo "원본(00_원자료)의 크기·수정 시각·권한이 달라졌습니다. 확인이 필요합니다."
    exit 1
  fi
  echo "원본 확인: 베이스라인 파일의 크기·수정 시각·권한이 포장 전과 같습니다"
else
  [ -f "$ZIP" ] || { echo "ZIP 이 없습니다: $ZIP (먼저 bash tools/build_v0.sh)"; exit 2; }
  echo "[포장 점검] $ZIP"
  "$PY" -B tools/pack_zip.py --check "$ZIP"
fi

if [ "$WITH_KIT" = 0 ]; then
  echo "키트로 돌려 보려면: bash tools/build_v0.sh --kit-only"
  exit 0
fi

LOG="$DIST/$NAME.kit.log"
echo "[키트] 기록: $LOG"
SECONDS=0
# The kit leaves a watcher behind (a sleep as long as the time limit) that keeps its output open.
# Reading the kit through a pipe would therefore wait up to 30 minutes after RESULT, so the kit
# writes to the file and the file is followed instead.
: > "$LOG"
( cd "$REPO/kit_local" && KWATER_NO_GPU="${KWATER_NO_GPU:-1}" KWATER_TIME_LIMIT="${KWATER_TIME_LIMIT:-1800}" \
    exec ./run_local.sh "$ZIP" ) > "$LOG" 2>&1 &
KIT_PID=$!
tail -n +1 -f "$LOG" &
TAIL_PID=$!
KIT_RC=0
wait "$KIT_PID" || KIT_RC=$?
sleep 1
kill "$TAIL_PID" 2>/dev/null || true
wait "$TAIL_PID" 2>/dev/null || true
echo "키트 ${SECONDS}초 (run_local.sh 종료 코드 $KIT_RC)" | tee -a "$LOG"

RUN_DIR="$(sed -n 's/^작업 폴더: //p' "$LOG" | head -n 1)"
if [ "$KEEP_RUN" = 0 ] && [ -n "$RUN_DIR" ] && [ -d "$RUN_DIR/code" ]; then
  rm -rf "$RUN_DIR/code" "$RUN_DIR/venv"       # the unpacked copy of the model; output/ and run.log stay
  echo "키트가 푼 사본을 지웠습니다(결과와 기록은 남김): $RUN_DIR"
fi

FAILED=0
expect() {    # expect "설명" "기록에서 찾을 정규식"
  if grep -q -E "$2" "$LOG"; then echo "  [확인] $1"; else echo "  [없음] $1"; FAILED=1; fi
}
echo "키트 결과 확인:"
expect "[1/4] ZIP 검사: seed 와 lock=1" '^  seed=[0-9]+ lock=1$'
expect "[2/4] 오프라인 설치 성공 (wheel 5개)" '^Successfully installed accelerate-1\.10\.1 huggingface-hub-0\.36\.0 peft-0\.17\.1 tokenizers-0\.22\.1 transformers-4\.57\.1$'
expect "[3/4] 종료 코드 0" '^  종료 코드 0, '
expect "[4/4] 유효 결과 10/10" '^유효 결과 10/10$'
expect "마지막 줄 RESULT OK 또는 SKIP" '^RESULT (OK|SKIP) '
if [ "$FAILED" = 1 ]; then
  echo "키트 점검에서 빠진 단계가 있습니다. $LOG 를 확인하세요."
  exit 1
fi
echo "키트 점검 통과 (맥에서는 실행 단계의 보안 제한·시간·GPU 는 확인되지 않습니다)"
