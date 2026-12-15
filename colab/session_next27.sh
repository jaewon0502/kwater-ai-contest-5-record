#!/usr/bin/env bash
# GPU 한 세션(Colab A100 80GB): 다음 27B 학습 후보 하나 (브랜치 next-train, 03_계획/다음학습_설계/실행절차.md).
# colab/session_q35.sh 를 설정 colab/v1/next27_<후보>.json, 이름 n27_<후보> 로 다시 쓴다. autopilot 의 session:n27<후보>
# 작업이 colab/session_n27<후보>.sh 를 부르고, 그 파일이 KW_N27=<후보> 로 이 스크립트를 부른다.
#
#   KW_N27=a bash colab/session_next27.sh            분리 프로세스로 띄운다
#   KW_N27=a bash colab/session_next27.sh status     진행 상황
#
# big27 세션과 다른 점: GPU 가 70GB 미만이면 시작하지 않는다(4비트 QLoRA 로 바꿔 돌리지 않는다). 기준 판 B0 가 bf16
# 학습이라 4비트 결과는 후보 판정에 쓸 수 없다. 결과는 $KW_PERSIST/sessions/n27_<후보>/ 와 $KW_PERSIST/runs/<실행 이름>/.
set -uo pipefail
KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CAND="${KW_N27:?KW_N27=<후보> 가 필요합니다 (colab/v1/next27_<후보>.json)}"
export KW_Q35_TAG="n27_$CAND" KW_QWEN35_MODEL=27b
export KW_Q35_CFG="${KW_Q35_CFG:-$KW_REPO/colab/v1/next27_$CAND.json}"
[ -f "$KW_Q35_CFG" ] || { echo "설정 파일이 없습니다: $KW_Q35_CFG"; exit 2; }
MODE="${1:-start}"
PERSIST="${KW_PERSIST:-$( [ -d /content/drive/MyDrive/kwater ] && echo /content/drive/MyDrive/kwater/expB || echo /content/persist )}"
# "requires": ["r1024"] / ["dmix"] / ["any"]: gates written by the probe session (n27_p, tools/next27_compare.py probe).
# A gate that did not pass → DONE "SKIPPED ..." and exit 0, so the autopilot goes on to the next job without a GPU minute.
REQ="$(python3 -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1])).get("requires") or []))' "$KW_Q35_CFG")"
if [ "$MODE" != status ] && [ -n "$REQ" ]; then
  GATES="${KW_N27_GATES:-$PERSIST/sessions/n27_p/gates.json}"
  KEEP_SKIP="$PERSIST/sessions/n27_$CAND"
  if [ ! -f "$GATES" ]; then
    mkdir -p "$KEEP_SKIP" && echo "FAILED no gates file $GATES $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$KEEP_SKIP/DONE"
    echo "탐침 관문 파일이 없습니다: $GATES"; exit 3
  fi
  for g in $REQ; do
    if [ "$(python3 -c 'import json,sys; print(bool(json.load(open(sys.argv[1]))[sys.argv[2]]["pass"]))' "$GATES" "$g")" != True ]; then
      mkdir -p "$KEEP_SKIP" && echo "SKIPPED gate $g did not pass ($GATES) $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$KEEP_SKIP/DONE"
      echo "관문 $g 을 넘지 못해 n27_$CAND 를 건너뜁니다"; exit 0
    fi
  done
  echo "관문 통과: $REQ"
fi
if [ "${KW_N27_DRYRUN:-0}" = 1 ]; then echo "DRYRUN exec session_q35.sh $* (cfg $KW_Q35_CFG)"; exit 0; fi
if [ "$MODE" != status ] && [ "${KW_Q35_REHEARSAL:-0}" != 1 ]; then
  MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ')"
  if ! [ "${MIB:-0}" -ge 70000 ] 2>/dev/null; then
    KEEP="${KW_PERSIST:-/content/drive/MyDrive/kwater/expB}/sessions/n27_$CAND"
    mkdir -p "$KEEP" && echo "FAILED gpu ${MIB:-none}MiB (A100 80GB 가 필요합니다) $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$KEEP/DONE"
    echo "GPU 메모리 ${MIB:-?}MiB: A100 80GB 가 아니라 시작하지 않습니다"; exit 3
  fi
fi
exec bash "$KW_REPO/colab/session_q35.sh" "$@"
