#!/usr/bin/env bash
# GPU 한 세션: Qwen/Qwen3.8-27B fold 0 LoRA 학습 (큰 모델 갈래, 02_검증/큰모델_실행가능성.md "학습 계획").
# colab/session_q35.sh(Qwen3.5 계열 학습 세션)를 이름 big27 로 다시 쓴다. autopilot 의 session:big27 작업이 부른다.
#
#   bash colab/session_big27.sh            분리 프로세스로 띄운다
#   bash colab/session_big27.sh status     진행 상황
#
# GPU 메모리로 설정을 고른다:
#   70GB 이상 (A100 80GB)  colab/v1/big27.json       bf16 LoRA, 학습 뒤 에폭 1·2·3 머리줄 검증(bf16 본체 + 어댑터)
#   그 밖 (A100 40GB, L4)  colab/v1/big27_4bit.json  QLoRA NF4(--load-in-4bit). bf16 27B(55.6GB)가 안 들어가 검증·JIT 측정은
#                                                    건너뛰고, 검증은 배포 조건(EXL3 본체 + 어댑터, L4)에서 따로 한다
# 공통: transformers 5.2.0 환경(/content/kw_site_q35), 고정 리비전 받기(VM 디스크 /content/models, 55.59GB, Hub LFS 해시 대조),
# LoRA 대상 점검(496모듈 · 116,727,808 파라미터, 맥에서 잰 값), 20스텝마다 체크포인트와 Drive 보관($KW_PERSIST/ckpt/...),
# 같은 명령으로 이어 감. 결과는 $KW_PERSIST/sessions/big27/.
set -uo pipefail
KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export KW_Q35_TAG=big27 KW_QWEN35_MODEL=27b
if [ -z "${KW_Q35_CFG:-}" ]; then
  MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ')"
  if [ "${MIB:-0}" -ge 70000 ] 2>/dev/null; then KW_Q35_CFG="$KW_REPO/colab/v1/big27.json"
  else KW_Q35_CFG="$KW_REPO/colab/v1/big27_4bit.json"; fi
fi
export KW_Q35_CFG
exec bash "$KW_REPO/colab/session_q35.sh" "$@"
