#!/usr/bin/env bash
# GPU 한 세션: Q16 (코드별 A·B 융합을 머리줄 강제 조건에서) + Q17 (속도 설정) — 03_계획/모델개선_운영계획.md 5절.
# 설정은 colab/v1/q16q17.json. autopilot 의 session:q16q17 작업이 부른다(분리 프로세스).
#
#   bash colab/session_q16q17.sh            분리 프로세스로 띄운다
#   bash colab/session_q16q17.sh status     진행 상황
#   KW_DETACH=0 bash colab/session_q16q17.sh  셀에서 바로 돌린다
#
# 하는 일 (결과는 사진 없이 $KW_PERSIST 아래에 남고 마지막에 $KW_PERSIST/sessions/q16q17/DONE)
#  0. 전체 데이터 어댑터 epoch-3 준비(없으면 step 체크포인트에서 다시 만들고 sha256 확인). 보관 폴더에 epoch-3.tar 가
#     없으면 하나 만들어 둔다(다음 세션이 바로 쓰게).
#  0b. (설정에 q20_check 가 있을 때만) Q20 점검: fold 0·전체 데이터 어댑터로 bench200 머리줄
#  1. Q16: fold 0·1·2 마다 그 fold 어댑터 + 그 fold 를 뺀 A 프로브 + 코드별 융합(로그오즈, 5종) + 중첩 임계값으로
#     머리줄만(47토큰) 강제 → runs/expB_v1h_v1c_f<k>/val_e3_fused47 (맥에서 val_e3_forced47 와 강제 대 강제로 비교)
#  2. Q17: v1b 임계값으로 bench200 전체 생성, 설정의 q17.bench_runs 마다(11/28 23시 계획: pool_below 8·배치 16 하나)
#     설정에 q17.merged 가 있을 때만 LoRA 병합본. 묶지 않은 기준은 v1b 리허설 출력(rehearsal/v1b)
#     fold 0 머리줄 강제(v1b fold 0 임계값)를 q17.fold0_forced.pools 로 → val_e3_forced47_p<P> (묶지 않은 val_e3_forced47 와 비교)
set -uo pipefail

TAG=q16q17
MODE="${1:-start}"
KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export KW_RAW_DIR="${KW_RAW_DIR:-/content}"
export KW_DATA_DIR="${KW_DATA_DIR:-/content/kw_data}"
KW_RUNS="${KW_RUNS:-/content/runs}"
if [ -z "${KW_PERSIST:-}" ]; then
  if [ -d /content/drive/MyDrive/kwater ]; then KW_PERSIST=/content/drive/MyDrive/kwater/expB; else KW_PERSIST=/content/persist; fi
fi
export KW_PERSIST KW_RUNS
PY="${PY:-python3}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
CFG="$KW_REPO/colab/v1/$TAG.json"
LOG="$KW_RUNS/session_$TAG.log"
PID_FILE="$KW_RUNS/session_$TAG.pid"
KEEP="$KW_PERSIST/sessions/$TAG"
BASE="$KW_RAW_DIR/kwater-baseline"

alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }
case "$MODE" in
  status)
    if alive; then echo "상태: 진행 중 (pid $(cat "$PID_FILE"))"; else echo "상태: 프로세스 없음"; fi
    [ -f "$LOG" ] && grep -aE '^\[[0-9:]+\]' "$LOG" | tail -n 12; [ -f "$KEEP/DONE" ] && cat "$KEEP/DONE"; exit 0 ;;
  start|__body) ;;
  *) echo "모르는 동작: $MODE (start, status)"; exit 2 ;;
esac
[ -f "$CFG" ] || { echo "설정 파일이 없습니다: $CFG"; exit 2; }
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

cd "$KW_REPO"
mkdir -p "$KEEP" /content/scratch; rm -f "$KEEP/DONE"
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
jget() { "$PY" -c 'import json,sys; v=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): v=v[int(k)] if isinstance(v, list) else v[k]
print(v if isinstance(v,str) else json.dumps(v, ensure_ascii=False))' "$CFG" "$1"; }
STEPS="$KEEP/steps.jsonl"; : > "$STEPS"
step() {  # $1=name $2=rc $3=seconds
  echo "{\"step\": \"$1\", \"rc\": $2, \"seconds\": $3}" >> "$STEPS"; say "STEP $1: 종료 코드 $2 · $3초"
}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$KEEP/gpu.txt" 2>&1
"$PY" -c 'import torch, transformers, peft, sys; print(sys.version.split()[0], torch.__version__, transformers.__version__, peft.__version__)' > "$KEEP/versions.txt" 2>&1
say "세션 $TAG 시작: $(cat "$KEEP/gpu.txt") · $(cat "$KEEP/versions.txt") · 코드 $(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)"

# ---- 0. all-data adapter ---------------------------------------------------------------------------------
ADAPTER_RUN="$(jget adapter_run)"; EPOCH="$(jget epoch)"; WANT_SHA="$(jget adapter_sha256)"
RUN="$KW_RUNS/$ADAPTER_RUN"; ADAPTER="$RUN/epoch-$EPOCH"; MIRROR="$KW_PERSIST/ckpt/$ADAPTER_RUN"
mkdir -p "$RUN"
[ ! -f "$ADAPTER/adapter_model.safetensors" ] && [ -f "$MIRROR/epoch-$EPOCH.tar" ] && tar -xf "$MIRROR/epoch-$EPOCH.tar" -C "$RUN"
if [ ! -f "$ADAPTER/adapter_model.safetensors" ]; then
  "$PY" - "$MIRROR" "$RUN" "$EPOCH" <<'EOF'
import json, shutil, sys, tarfile, tempfile
from pathlib import Path
mirror, run, epoch = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
for tar_path in sorted(mirror.glob("step-*.tar"), reverse=True):
    with tempfile.TemporaryDirectory(dir="/content/scratch") as tmp, tarfile.open(tar_path) as tar:
        tar.extractall(tmp)
        step = next(Path(tmp).iterdir())
        state = json.loads((step / "state.json").read_text())
        hit = [h for h in state["history"] if h["epoch"] == epoch]
        if not hit or hit[0]["global_step"] != state["global_step"]:
            continue
        meta = json.loads((step / "kw_train_meta.json").read_text())
        meta.update(epoch=epoch, train_loss=hit[0]["train_loss"])
        out = run / f"epoch-{epoch}"
        out.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_model.safetensors", "adapter_config.json", "README.md"):
            shutil.copyfile(step / name, out / name)
        (out / "kw_train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{tar_path.name} -> {out}")
        break
else:
    sys.exit("no checkpoint tar ends that epoch")
EOF
fi
GOT_SHA="$(sha256sum "$ADAPTER/adapter_model.safetensors" 2>/dev/null | cut -d' ' -f1)"
if [ "$GOT_SHA" != "$WANT_SHA" ]; then
  echo "{\"ok\": false, \"reason\": \"adapter sha256 mismatch\", \"got\": \"$GOT_SHA\"}" > "$KEEP/summary.json"
  echo "FAILED adapter" > "$KEEP/DONE"; say "중단: 어댑터 sha256 이 맞지 않습니다 ($GOT_SHA)"; exit 1
fi
if [ ! -f "$MIRROR/epoch-$EPOCH.tar" ]; then
  tar -cf "/content/scratch/epoch-$EPOCH.tar" -C "$RUN" "epoch-$EPOCH" && cp "/content/scratch/epoch-$EPOCH.tar" "$MIRROR/epoch-$EPOCH.tar.tmp" \
    && mv "$MIRROR/epoch-$EPOCH.tar.tmp" "$MIRROR/epoch-$EPOCH.tar" && say "보관 폴더에 epoch-$EPOCH.tar 를 만들었습니다"
fi
say "전체 데이터 어댑터 준비: sha256 $GOT_SHA"

# ---- 0b. Q20 check: fold-0 adapter vs all-data adapter on bench200, header only (47 tokens) ---------------
# Mac compares per-code P(Y) and prediction counts on the bench200 photos fold 0 trained on (folds 1, 2).
# Same harness and batching for both adapters: unforced, and forced with the v1b thresholds (the shipped setting).
V1B_THR="$(jget q17.header_thresholds)"
# (11/28 23시 계획: 이 점검은 하지 않는다. 설정에 q20_check 가 없으면 건너뛴다)
for AR in $(jget q20_check.adapter_runs 2>/dev/null | "$PY" -c 'import json,sys; print(" ".join(json.load(sys.stdin)))' 2>/dev/null); do
  say "Q20 점검 $AR: bench200 머리줄(강제 없음)"
  t0=$(date +%s)
  KW_DETACH=0 KW_ADAPTER_RUN="$AR" KW_OUT_TAG=q20_hdr47 KW_INFER_ARGS="--max-new-tokens 47" \
    bash colab/run_infer_val.sh bench200 "$EPOCH" 2>&1
  step "q20_${AR}_hdr47" "${PIPESTATUS[0]}" $(( $(date +%s) - t0 ))
  say "Q20 점검 $AR: bench200 머리줄(v1b 임계값으로 강제)"
  t0=$(date +%s)
  KW_DETACH=0 KW_ADAPTER_RUN="$AR" KW_HEADER_THRESHOLDS="$V1B_THR" KW_OUT_TAG=q20_forced47 KW_INFER_ARGS="--max-new-tokens 47" \
    bash colab/run_infer_val.sh bench200 "$EPOCH" 2>&1
  step "q20_${AR}_forced47" "${PIPESTATUS[0]}" $(( $(date +%s) - t0 ))
done

# ---- 1. Q16: header-forced per-code fusion on the validation folds -----------------------------------------
FMODE="$(jget q16.fusion_mode)"; FWEIGHT="$(jget q16.fusion_weight_a)"; FCODES="$(jget q16.fusion_codes)"
PROBE_DIR="$(jget q16.probe_dir)"; OUT_TAG="$(jget q16.out_tag)"; QEPOCH="$(jget q16.epoch)"
for K in $(jget q16.folds | "$PY" -c 'import json,sys; print(" ".join(str(k) for k in json.load(sys.stdin)))'); do
  PROBE="$PROBE_DIR/probe_a_f$K.npz"; WANT="$(jget "q16.probe_sha256.f$K")"
  GOT="$(sha256sum "$PROBE" 2>/dev/null | cut -d' ' -f1)"
  if [ "$GOT" != "$WANT" ]; then say "Q16 fold $K 건너뜀: 프로브 sha256 불일치 ($GOT)"; step "q16_f$K" 3 0; continue; fi
  THR="$(jget "q16.thresholds.f$K")"
  say "Q16 fold $K: 융합 강제 (프로브 ${WANT:0:12}, $FMODE, w=$FWEIGHT)"
  t0=$(date +%s)
  KW_DETACH=0 KW_HEADER_THRESHOLDS="$THR" KW_FUSION_PROBE="$PROBE" KW_FUSION_MODE="$FMODE" KW_FUSION_WEIGHT_A="$FWEIGHT" \
    KW_FUSION_CODES="$FCODES" KW_OUT_TAG="$OUT_TAG" KW_INFER_ARGS="--max-new-tokens 47" bash colab/run_infer_val.sh "$K" "$QEPOCH" 2>&1
  step "q16_f$K" "${PIPESTATUS[0]}" $(( $(date +%s) - t0 ))
done

# ---- 2. Q17: speed settings on bench200 (v1b thresholds, full generation) ----------------------------------
N_RUNS="$(jget q17.bench_runs | "$PY" -c 'import json,sys; print(len(json.load(sys.stdin)))')"
for i in $(seq 0 $((N_RUNS - 1))); do
  RTAG="$(jget "q17.bench_runs.$i.tag")"; RARGS="$(jget "q17.bench_runs.$i.args")"
  say "Q17 $RTAG: bench200 ($RARGS)"
  t0=$(date +%s)
  KW_DETACH=0 KW_HEADER_THRESHOLDS="$V1B_THR" KW_OUT_TAG="$RTAG" KW_INFER_ARGS="$RARGS" bash colab/run_infer_val.sh bench200 "$EPOCH" 2>&1
  step "$RTAG" "${PIPESTATUS[0]}" $(( $(date +%s) - t0 ))
done
MTAG="$(jget q17.merged.tag 2>/dev/null || true)"; MARGS="$(jget q17.merged.args 2>/dev/null || true)"
if [ -n "$MTAG" ]; then   # (11/28 23시 계획: 병합본은 재지 않는다. 설정에 q17.merged 가 없으면 건너뛴다)
say "Q17 병합본: tools/merge_lora.py"
t0=$(date +%s)
"$PY" tools/merge_lora.py --model "$BASE/base_model" --adapter "$ADAPTER" --out /content/merged_v1b --device cuda 2>&1 | tail -n 5
step merge "${PIPESTATUS[0]}" $(( $(date +%s) - t0 ))
fi
if [ -n "$MTAG" ] && [ -d /content/merged_v1b ]; then
  OUT="$RUN/bench200_e${EPOCH}_$MTAG"
  t0=$(date +%s)
  KW_HEADER_THRESHOLDS="$V1B_THR" "$PY" -m kw.infer_val --input-dir "$KW_DATA_DIR/val/bench200" --no-score --model /content/merged_v1b \
    --out "$OUT" --log-file "$KW_PERSIST/experiments_log.jsonl" --notes "colab $TAG $MTAG code=$(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null)" $MARGS 2>&1
  step "$MTAG" "${PIPESTATUS[0]}" $(( $(date +%s) - t0 ))
  [ -f "$OUT/summary.json" ] && mkdir -p "$KW_PERSIST/runs/$ADAPTER_RUN/$(basename "$OUT")" && cp -R "$OUT/." "$KW_PERSIST/runs/$ADAPTER_RUN/$(basename "$OUT")/"
  rm -rf /content/merged_v1b
fi
F0_THR="$(jget q17.fold0_forced.thresholds)"
for P in $(jget q17.fold0_forced.pools | "$PY" -c 'import json,sys; print(" ".join(str(k) for k in json.load(sys.stdin)))'); do
  say "Q17 fold 0 머리줄 강제, pool_below $P"
  t0=$(date +%s)
  KW_DETACH=0 KW_HEADER_THRESHOLDS="$F0_THR" KW_OUT_TAG="forced47_p$P" KW_INFER_ARGS="--max-new-tokens 47 --pool-below $P" \
    bash colab/run_infer_val.sh 0 "$EPOCH" 2>&1
  step "forced47_p$P" "${PIPESTATUS[0]}" $(( $(date +%s) - t0 ))
done

cp "$LOG" "$KEEP/session.log" 2>/dev/null || true
date -u +%Y-%m-%dT%H:%M:%SZ > "$KEEP/DONE"
say "끝: $KEEP"
