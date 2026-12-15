#!/usr/bin/env bash
# 실험 B 학습 전 점검: 환경 확인 → 가장 긴 샘플로 메모리 최대치 → 20 옵티마이저 스텝으로 시간 실측.
#
#   bash colab/run_preflight.sh <fold>            세 단계를 차례로 실행 (분리 프로세스, 바로 돌아온다)
#   bash colab/run_preflight.sh <fold> status     진행 상황과, 끝났으면 판정 표
#   bash colab/run_preflight.sh <fold> wait 240   끝나거나 240초가 지날 때까지 기다린 뒤 상황 출력
#
# 20스텝은 본 학습의 실행 폴더($KW_RUNS/expB_<형식>_f<fold>)에 그대로 남는다. 판정이 통과면
# `bash colab/run_expB.sh <fold>` 가 21번째 스텝부터 이어 간다(같은 설정일 때).
#
# 판정 기준 (환경 변수로 바꿀 수 있다)
#   KW_MEM_LIMIT_GIB (21)     최대 예약 메모리가 이 값 이하 (L4 24GB 기준)
#   KW_FOLD_LIMIT_MIN (180)   fold 하나의 예상 학습 시간이 이 값 이하
#   KW_UNITS_PER_HOUR (2.33)  예상 단위 계산에 쓰는 시간당 소모 (11/27 L4 고용량 RAM 화면 표시값)
#   KW_PREFLIGHT_STEPS (20)   시간 실측에 쓰는 옵티마이저 스텝 수
# 나머지 환경 변수는 colab/run_expB.sh 와 같다.
set -euo pipefail

FOLD="${1:?fold 번호(0, 1, 2)를 주세요}"
MODE="${2:-start}"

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

NAME="expB_${KW_FMT}_f${FOLD}${KW_TAG:+_$KW_TAG}"
RUN="$KW_RUNS/$NAME"
PRE="$KW_RUNS/preflight_${KW_FMT}_f${FOLD}${KW_TAG:+_$KW_TAG}"
LOG="$PRE/preflight.log"
PID_FILE="$PRE/preflight.pid"
STEPS="${KW_PREFLIGHT_STEPS:-20}"
TRAIN_FILE="$KW_DATA_DIR/train_fmt/$KW_FMT/train.jsonl"
CODE="$(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)"

alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

verdict() {
  "$PY" - "$PRE" "$RUN" "${KW_MEM_LIMIT_GIB:-21}" "${KW_FOLD_LIMIT_MIN:-180}" "${KW_UNITS_PER_HOUR:-2.33}" <<'EOF'
import json, sys
from pathlib import Path
pre, run, mem_limit, fold_limit, rate = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
if not (pre / "preflight.json").is_file() or not (run / "timing.json").is_file():
    print("아직 판정할 자료가 없습니다 (preflight.json, timing.json 이 둘 다 있어야 합니다)")
    sys.exit(0)
worst = json.loads((pre / "preflight.json").read_text())
timed = json.loads((run / "timing.json").read_text())
memory = {**worst["peak_memory_gib"]}
t = timed["timing"]
peak = max(memory.get("reserved", 0), timed["peak_memory_gib"].get("reserved", 0), memory.get("process_rss", 0))
fold_min, full_min = t["this_run"]["minutes"], t["full_set"]["minutes"]
print("| 항목 | 값 |")
print("|---|---|")
print(f"| 가장 긴 샘플 {len(worst['samples'])}장의 최대 메모리 (GiB) | " + ", ".join(f"{k} {v:.2f}" for k, v in memory.items()) + " |")
print(f"| 본 학습 첫 {t['steps_measured']}스텝 구간의 최대 메모리 (GiB) | " + ", ".join(f"{k} {v:.2f}" for k, v in timed['peak_memory_gib'].items()) + " |")
print(f"| 스텝당 시간 (평균 / 중앙값, 첫 스텝 제외) | {t['sec_per_step_mean']:.1f}초 / {t['sec_per_step_median']:.1f}초 (잰 스텝 {t['steps_measured']}개) |")
print(f"| 가장 긴 샘플에서의 스텝당 시간 (상한) | {worst['timing']['sec_per_step_mean']:.1f}초 |")
print(f"| 이 fold 학습 예상 | {t['this_run']['steps']}스텝, {fold_min:.0f}분, 약 {fold_min / 60 * rate:.1f}단위 |")
print(f"| 전체 데이터 학습 예상 | {t['full_set']['steps']}스텝, {full_min:.0f}분, 약 {full_min / 60 * rate:.1f}단위 |")
ok_mem, ok_time = peak <= mem_limit, fold_min <= fold_limit
print(f"| 메모리 판정 (최대 {peak:.2f} ≤ {mem_limit:g} GiB) | {'통과' if ok_mem else '실패'} |")
print(f"| 시간 판정 (fold {fold_min:.0f}분 ≤ {fold_limit:g}분) | {'통과' if ok_time else '실패'} |")
print("PREFLIGHT_VERDICT " + ("PASS" if ok_mem and ok_time else "FAIL"))
EOF
}

status() {
  if alive; then echo "상태: 점검 중 (pid $(cat "$PID_FILE"))"; else echo "상태: 점검 프로세스 없음"; fi
  [ -f "$LOG" ] && tail -n 12 "$LOG"
  alive || verdict
}

case "$MODE" in
  status) status; exit 0 ;;
  wait)
    LIMIT="${3:-240}"; WAITED=0
    while alive && [ "$WAITED" -lt "$LIMIT" ]; do sleep 10; WAITED=$((WAITED + 10)); done
    status; exit 0 ;;
  start|__body) ;;
  *) echo "모르는 동작: $MODE (start, status, wait)"; exit 2 ;;
esac

mkdir -p "$PRE" "$RUN"
cd "$KW_REPO"
if [ "$MODE" = "start" ] && [ "${KW_DETACH:-1}" != "0" ]; then
  if alive; then echo "이미 점검 중입니다 (pid $(cat "$PID_FILE"))"; exit 0; fi
  if command -v setsid >/dev/null 2>&1; then
    nohup setsid bash "$0" "$FOLD" __body >> "$LOG" 2>&1 < /dev/null &
  else
    nohup bash "$0" "$FOLD" __body >> "$LOG" 2>&1 < /dev/null &
  fi
  echo $! > "$PID_FILE"
  echo "점검을 분리 프로세스로 띄웠습니다 (pid $(cat "$PID_FILE")). 로그: $LOG"
  echo "진행 확인: bash colab/run_preflight.sh $FOLD status   ·   기다리기: bash colab/run_preflight.sh $FOLD wait 240"
  exit 0
fi

echo "== 1/3 환경 =="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "nvidia-smi 가 없습니다"
fi
"$PY" - <<'EOF'
import importlib.metadata as md, os, sys, torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda)
versions = {name: md.version(name) for name in ("transformers", "peft", "accelerate", "tokenizers", "huggingface-hub", "numpy", "pillow", "safetensors", "jsonschema")}
print(" | ".join(f"{k} {v}" for k, v in versions.items()))
problems = []
if not torch.cuda.is_available():
    problems.append("CUDA GPU가 없습니다")
elif not torch.cuda.is_bf16_supported():
    problems.append("bf16 을 지원하지 않는 GPU입니다")
else:
    print("gpu", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}GiB")
for name, want in (("transformers", "4.57.1"), ("peft", "0.17.1")):
    if versions[name] != want:
        problems.append(f"{name} {versions[name]} (필요: {want}. wheelhouse 설치를 먼저 하세요)")
if not torch.__version__.startswith("2.11.0"):
    print(f"주의: torch {torch.__version__} 는 채점 이미지(2.11.0+cu128)와 다릅니다. 시간은 근사치로 봅니다.")
if not sys.version.startswith("3.12"):
    print(f"주의: python {sys.version.split()[0]} 는 채점 이미지(3.12)와 다릅니다.")
if problems and os.environ.get("KW_ALLOW_ENV_MISMATCH") != "1":
    sys.exit("환경 문제: " + "; ".join(problems))
for problem in problems:
    print("주의(무시하고 진행):", problem)
EOF
for need in "$TRAIN_FILE" "$KW_DATA_DIR/val/idmap.csv" "$KW_MODEL/config.json" "$KW_FOLDS" "$KW_REPO/kit_local/kit/check_output.py"; do
  [ -e "$need" ] || { echo "없습니다: $need (docs/실험B_실행.md 의 준비 단계를 먼저 하세요)"; exit 2; }
done
echo "학습 파일 $(wc -l < "$TRAIN_FILE")행 · JPEG 사본 $(find "$KW_DATA_DIR/val" -path '*fold*/images/*.jpg' | wc -l)장"

COMMON=("$PY" -m kw.train_lora --model "$KW_MODEL" --train-file "$TRAIN_FILE" --images jpeg
        --folds-file "$KW_FOLDS" --holdout "$FOLD" --log-file "$KW_PERSIST/experiments_log.jsonl")
mkdir -p "$KW_PERSIST"

echo "== 2/3 가장 긴 샘플로 메모리 최대치 (옵티마이저 2스텝) =="
# shellcheck disable=SC2086
"${COMMON[@]}" --out "$PRE" --preflight --preflight-steps 2 --notes "colab preflight $NAME code=$CODE" ${KW_TRAIN_ARGS:-}

echo "== 3/3 본 학습의 첫 ${STEPS}스텝 (시간 실측, 체크포인트가 남는다) =="
# shellcheck disable=SC2086
"${COMMON[@]}" --out "$RUN" --ckpt-mirror "$KW_PERSIST/ckpt/$NAME" --max-steps "$STEPS" \
  --notes "colab $NAME first ${STEPS} steps code=$CODE" ${KW_UNITS_BEFORE:+--units-before "$KW_UNITS_BEFORE"} ${KW_TRAIN_ARGS:-}

echo "== 판정 =="
verdict
