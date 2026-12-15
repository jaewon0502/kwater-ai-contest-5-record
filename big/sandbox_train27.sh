#!/usr/bin/env bash
# Inside an HF sandbox (big/hf_sandbox_big27.sh spawns it): Qwen/Qwen3.8-27B fold 0 LoRA, then fold 0 header-only
# validation. Every step is skipped when its result is already there, so the same command continues after a restart
# (kw.train_lora resumes from /work/runs/<name>/ckpt or from the tars in /work/mirror/<name>).
#
# Layout (made by hf_sandbox_big27.sh up): /work/kw (code), /work/kw_data/val (JPEG photos + idmap + truth),
# /work/kw_data/train_fmt/v1h_v1c/train.jsonl. Output: /work/out (small files the Mac pulls), /work/mirror/<name>
# (checkpoint tars the Mac pulls), /work/runs/<name> (local run folder, epoch adapters).
set -uo pipefail
cd /work/kw || exit 2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export KW_DATA_DIR=/work/kw_data KW_RAW_DIR=/work/kw_data KW_QWEN35_MODEL=27b
# KW_FOLD: 0, 1, 2 (that fold held out) or all (every row). KW_VAL_EPOCHS: bf16 header-only validation of these
# epochs on the held-out fold ("" = none; only fold 0 is the quantization reference).
FOLD="${KW_FOLD:-0}"
VAL_EPOCHS="${KW_VAL_EPOCHS-3 2 1}"
OUT=/work/out; mkdir -p "$OUT"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/steps.log"; }
step() { echo "{\"step\": \"$1\", \"rc\": $2, \"seconds\": $3, \"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$OUT/steps.jsonl"; say "STEP $1 rc $2 ${3}s"; }
since() { echo $(( $(date +%s) - $1 )); }
rm -f "$OUT/DONE"

# 1. environment: the Qwen3.5 set of colab/q35_requirements.lock on the image's torch (and triton, gcc for its JIT)
t=$(date +%s)
if [ ! -f /work/.env_ok ]; then
  # the image's system python is PEP 668 "externally managed": this throwaway VM is the whole environment
  # Pinned to what ran on 11/29: the four versions the fold-0 and fold-1 runs recorded (dist/big27/out and
  # dist/big27_1/out experiments_log.jsonl "packages" = big/repro27/reference_train27.json runs f0/f1). The fold-2 and
  # all-data runs (the shipped adapter) kept no package list; the seven left unpinned were recorded by no run.
  pip install -q --no-cache-dir --break-system-packages safetensors==0.8.0 pillow==12.1.1 jsonschema==4.26.0 numpy==2.4.3 \
    regex pyyaml tqdm requests packaging filelock fsspec \
    > "$OUT/pip.log" 2>&1 \
    && pip install -q --no-cache-dir --break-system-packages --no-deps --require-hashes -r colab/q35_requirements.lock >> "$OUT/pip.log" 2>&1 \
    && touch /work/.env_ok
fi
python -c 'import sys, torch, triton, transformers, peft, fla; print("ENV", sys.version.split()[0], torch.__version__, torch.version.cuda, triton.__version__, transformers.__version__, peft.__version__, fla.__version__, torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GiB")' \
  2>&1 | tee "$OUT/versions.txt"
step env "${PIPESTATUS[0]}" "$(since "$t")"
pip freeze --all > "$OUT/pip_freeze.txt" 2>/dev/null       # every installed version, for the reproduction record
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$OUT/gpu.txt" 2>/dev/null

# 2. the pinned bf16 original on the sandbox disk, every file checked against the Hub's LFS sha256
MODEL=/work/models/Qwen3.8-27B
t=$(date +%s)
HF_HUB_OFFLINE=0 python -m kw.qwen35 download --out "$MODEL" --assets "$OUT/assets.json" 2>&1 | tail -n 3
rc=${PIPESTATUS[0]}; step download "$rc" "$(since "$t")"
[ "$rc" = 0 ] || { say "download failed"; echo "FAILED download" > "$OUT/DONE"; exit 1; }

# 3. LoRA targets (expect 496 modules, 116,727,808 parameters, every layer's token mixer)
python -m kw.qwen35 lora-report --model "$MODEL" --json "$OUT/lora_report.json" 2>&1 | tail -n 4
step lora_report "${PIPESTATUS[0]}" 0

# 4. fold 0 training: the current recipe (bf16 LoRA r16, prompt v1c_h, 3 epochs, 384 visual tokens, seed 42)
if [ "$FOLD" = all ]; then NAME=expB_v1h_v1c_all_big27; HOLDOUT=none; else NAME=expB_v1h_v1c_f${FOLD}_big27; HOLDOUT=$FOLD; VAL_EPOCHS="${VAL_EPOCHS}"; fi
[ "$FOLD" = all ] && VAL_EPOCHS=""
RUN=/work/runs/$NAME; MIRROR=/work/mirror/$NAME
mkdir -p "$MIRROR"
if [ -f "$RUN/training_summary.json" ]; then
  say "training already finished"
else
  t=$(date +%s)
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 2000 > "$OUT/smi_train.csv" 2>/dev/null & SMI=$!
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m kw.train_lora --model "$MODEL" \
    --train-file "$KW_DATA_DIR/train_fmt/v1h_v1c/train.jsonl" --images jpeg --holdout "$HOLDOUT" \
    --folds-file splits/folds_v1_k3_seed42.json --out "$RUN" --ckpt-mirror "$MIRROR" --ckpt-every 20 --keep 2 \
    --log-file "$OUT/experiments_log.jsonl" --notes "hf sandbox big27 code=$(cat BUNDLE_COMMIT 2>/dev/null || echo unknown)" \
    2>&1 | tee -a "$OUT/train.log"
  rc=${PIPESTATUS[0]}; kill "$SMI" 2>/dev/null
  step train "$rc" "$(since "$t")"
  [ "$rc" = 0 ] || { say "training stopped (rc $rc); the same command resumes"; echo "FAILED train" > "$OUT/DONE"; exit 1; }
fi
cp "$RUN/training_summary.json" "$OUT/" 2>/dev/null
# epoch adapters as bf16 (233MB instead of fp32 467MB): what the EXL3 runs and the ZIP use; the Mac pulls these
for e in 1 2 3; do
  [ -d "$RUN/epoch-$e" ] && [ ! -f "$OUT/adapter_e${e}_bf16.tar" ] || continue
  python - "$RUN/epoch-$e" "$RUN/epoch-$e-bf16" <<'PY'
import shutil, sys, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
for f in src.iterdir():
    if f.name.endswith(".safetensors"):
        save_file({k: v.to(torch.bfloat16).contiguous() for k, v in load_file(str(f)).items()}, str(dst / f.name),
                  metadata={"format": "pt"})
    elif f.is_file():
        shutil.copy2(f, dst / f.name)
PY
  tar -C "$RUN" -cf "$OUT/.adapter_e${e}_bf16.tar.tmp" "epoch-$e-bf16" && mv "$OUT/.adapter_e${e}_bf16.tar.tmp" "$OUT/adapter_e${e}_bf16.tar"
done

# 5. fold 0 header-only validation, no forcing (the AP x 70 comparison: 4B 47.75, 8B 49.69)
for e in $VAL_EPOCHS; do
  V="$OUT/val_e${e}_hdr"
  [ -f "$V/raw.jsonl" ] && continue
  t=$(date +%s)
  python -m kw.infer_val --folds-file splits/folds_v1_k3_seed42.json --fold "$FOLD" --adapter "$RUN/epoch-$e" \
    --model "$MODEL" --out "$V" --max-new-tokens header 2>&1 | tail -n 4
  step "val_e$e" "${PIPESTATUS[0]}" "$(since "$t")"
done
echo "OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/DONE"
say "done"
