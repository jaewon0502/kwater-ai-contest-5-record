#!/usr/bin/env bash
# 제출 ZIP 하나를 운영사 키트(kit_local/run_local.sh, Docker)로 돌리고, 통과 표시 다섯 줄을 기록에서 확인한다.
#
#   bash tools/kit_check.sh dist/check_fake.zip            기록은 ZIP 옆 <이름>.kit.log
#   bash tools/kit_check.sh dist/NAME.zip --keep-run       키트가 푼 제출물 사본(code/, venv/)을 지우지 않는다
#
# 통과(종료 코드 0)는 아래 다섯 줄이 모두 기록에 있을 때다. 하나라도 없으면 1, 실행할 수 없으면 2.
#   [1/4] seed=<수> lock=1      [2/4] Successfully installed ...      [3/4] 종료 코드 0
#   [4/4] 유효 결과 N/N (N = 예시 입력의 사진 수)                       마지막 줄 RESULT OK 또는 SKIP
# 맥(애플 실리콘)에서는 main.py 가 실패해도 마지막 줄이 RESULT SKIP 이라서, 종료 코드와 유효 결과를 직접 본다.
# 맥에서 확인되는 범위는 ZIP 검사, 오프라인 설치, 보안 제한 없는 실행, 출력 형식까지다 (docs/ZIP_포장과_키트점검.md 5절).
#
# 키트는 시간 상한만큼 자는 감시 프로세스를 남기고 그 프로세스가 출력을 붙잡는다. 그래서 키트 출력은
# 파이프가 아니라 파일로 받고, 끝난 뒤에 그 파일을 보여 준다.
#
# 환경 변수: KWATER_TIME_LIMIT (기본 1800), KWATER_NO_GPU (기본 1; GPU 가 있는 x86-64 리눅스에서는 0)
set -euo pipefail

ZIP=""
KEEP_RUN=0
for arg in "$@"; do
  case "$arg" in
    --keep-run) KEEP_RUN=1 ;;
    -*) echo "모르는 인자: $arg (--keep-run)"; exit 2 ;;
    *) [ -z "$ZIP" ] || { echo "ZIP 은 하나만 줍니다"; exit 2; }; ZIP="$arg" ;;
  esac
done
[ -n "$ZIP" ] || { echo "사용법: bash tools/kit_check.sh dist/NAME.zip [--keep-run]"; exit 2; }
[ -f "$ZIP" ] || { echo "ZIP 이 없습니다: $ZIP"; exit 2; }
docker info > /dev/null 2>&1 || { echo "Docker 가 꺼져 있습니다. Docker Desktop 을 켠 뒤 다시 실행하세요."; exit 2; }

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ZIP="$(cd "$(dirname "$ZIP")" && pwd)/$(basename "$ZIP")"
LOG="${ZIP%.zip}.kit.log"
N="$(grep -c . "$REPO/kit_local/sample-input/manifest.jsonl")"

echo "[키트] $ZIP"
echo "[키트] 기록: $LOG"
SECONDS=0
KIT_RC=0
( cd "$REPO/kit_local" && KWATER_NO_GPU="${KWATER_NO_GPU:-1}" KWATER_TIME_LIMIT="${KWATER_TIME_LIMIT:-1800}" \
    exec ./run_local.sh "$ZIP" ) > "$LOG" 2>&1 || KIT_RC=$?
echo "키트 ${SECONDS}초 (run_local.sh 종료 코드 $KIT_RC)" >> "$LOG"
grep -E '^(\[[1-4]/4\]|  seed=|Successfully installed|  종료 코드|유효 결과|OK |E0[1-7] |RESULT |키트 [0-9]+초|실행 요약:|저장:)' "$LOG" || true

RUN_DIR="$(sed -n 's/^작업 폴더: //p' "$LOG" | head -n 1)"
if [ "$KEEP_RUN" = 0 ] && [ -n "$RUN_DIR" ] && [ -d "$RUN_DIR/code" ]; then
  rm -rf "$RUN_DIR/code" "$RUN_DIR/venv"       # the unpacked copy of the submission; output/ and run.log stay
fi

FAILED=0
expect() {    # expect "설명" "기록에서 찾을 정규식"
  if grep -q -E "$2" "$LOG"; then echo "  [확인] $1"; else echo "  [없음] $1"; FAILED=1; fi
}
echo "키트 결과 확인:"
expect "[1/4] ZIP 검사: seed 와 lock=1" '^  seed=[0-9]+ lock=1$'
expect "[2/4] 오프라인 설치 성공" '^Successfully installed '
expect "[3/4] 종료 코드 0" '^  종료 코드 0, '
expect "[4/4] 유효 결과 $N/$N" "^유효 결과 $N/$N\$"
expect "마지막 줄 RESULT OK 또는 SKIP" '^RESULT (OK|SKIP) '
if [ "$FAILED" = 1 ]; then
  echo "키트 점검에서 빠진 단계가 있습니다. $LOG 를 확인하세요."
  exit 1
fi
echo "키트 점검 통과 (맥에서는 실행 단계의 보안 제한·시간·GPU 는 확인되지 않습니다)"
