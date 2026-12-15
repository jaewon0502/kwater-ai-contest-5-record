#!/usr/bin/env bash
# Seed-2 judgement measurement (02_검증/분류_v2_20261130/prereg_seed2.md 2-1), inside the organiser's scoring image on an
# HF l4x1 sandbox. The setup and runtime settings of the 2-1 probe's P384 run (02_검증/분류_v2_20261130/probe21/
# probe21_l4.sh: wheelhouse, pinned EXL3 4.00bpw, kit-identical offline install, gcc, prompt estimate 1700, shipped GEMM
# tune file and Triton cache, hgemm_f16acc 0, concurrency 16, batch 50, header only), then one validation per adapter:
#   val_b0_f0   B0 fold-0 e3 (drift check against the 52.19 OOF raw)
#   val_s2_f{0,1,2}  seed-2 fold e3 adapters on their own held-out folds
# KW_L4_SPECS (tag:fold list) overrides the four validations, e.g. "b0_f0:0 s2_f0:0 distill_f0:0" for the fall
# distillation judgement (prereg_distill_fall.md §2); each tag reads /work/in/<tag>_e3_bf16.tar.
# Inputs in /work/in: b0_f0_e3_bf16.tar, s2_f{0,1,2}_e3_bf16.tar (each one top folder epoch-3-bf16/),
# coop_autotune_v1.bin, triton_cache.tar. Code in /work/kw (big-exl3 4b3e658, the probe's code), photos in /work/kw_data.
# KW_S2L4_DRY=1 prints the commands only (Mac stub test).
set -uo pipefail
OUT=/work/out; K=/work/kw; SUB=/work/sub; IN=/work/in; DRY="${KW_S2L4_DRY:-}"
[ -n "$DRY" ] && { OUT="${KW_S2L4_OUT:?}"; K="${KW_S2L4_K:-.}"; IN="${KW_S2L4_IN:-/work/in}"; }
mkdir -p "$OUT"; rm -f "$OUT/DONE"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/steps.log"; }
step() { echo "{\"step\": \"$1\", \"rc\": $2, \"seconds\": $3}" >> "$OUT/steps.jsonl"; say "STEP $1 rc $2 ${3}s"; }
since() { echo $(( $(date +%s) - $1 )); }
run() { echo "+ $*" >> "$OUT/commands.log"; [ -n "$DRY" ] && return 0; "$@"; }
cd "$K" || exit 2
export KW_DATA_DIR=/work/kw_data KW_RAW_DIR=/work/kw_data TRITON_CACHE_DIR=/work/tcache PYTHONUNBUFFERED=1 \
       HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
if [ -z "$DRY" ]; then
  mkdir -p "$SUB" /work/adapters "$TRITON_CACHE_DIR"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$OUT/gpu.txt"
  t=$(date +%s); python big/build_wheelhouse.py --out "$SUB" > "$OUT/wheelhouse.json" 2> "$OUT/wheelhouse.err"; step wheelhouse $? "$(since "$t")"
  t=$(date +%s)
  python -c 'from huggingface_hub import snapshot_download; snapshot_download("turboderp/Qwen3.8-27B-exl3", revision="113cf7ab958054860e43fb7f3063b1af19171095", local_dir="/work/sub/model")' > /dev/null 2>&1
  rc=$?; rm -rf "$SUB/model/.cache"; step model "$rc" "$(since "$t")"; [ "$rc" = 0 ] || { echo "FAILED model" > "$OUT/DONE"; exit 1; }
  rm -rf /venv; t=$(date +%s)
  python -m venv --system-site-packages --without-pip /venv && python -m pip --python /venv/bin/python install --no-index \
    --find-links "$SUB/wheelhouse" --only-binary=:all: --require-hashes --no-cache-dir -r "$SUB/requirements.lock" > "$OUT/offline_install.log" 2>&1
  rc=$?; step offline_install "$rc" "$(since "$t")"; [ "$rc" = 0 ] || { echo "FAILED install" > "$OUT/DONE"; exit 1; }
  t=$(date +%s)
  apt-get update -qq > /dev/null 2>&1 && apt-get install -y -qq --no-install-recommends gcc libc6-dev python3.12-dev > /dev/null 2>&1
  step apt_gcc $? "$(since "$t")"
  sha256sum "$IN"/* > "$OUT/inputs_here.sha256"
fi
export KW_EXL3_PROMPT_TOKENS_ESTIMATE=1700 KW_EXL3_TUNE_CACHE="$IN/coop_autotune_v1.bin" KW_EXL3_HGEMM_F16ACC=0 \
       KW_EXL3_TUNE_CACHE_SHA256=79d8b851ecdd01d377a695408e066d343b866c0a2e6c4744eefb4300e145ba4a
for spec in ${KW_L4_SPECS:-b0_f0:0 s2_f0:0 s2_f1:1 s2_f2:2}; do
  tag="${spec%%:*}"; rest="${spec#*:}"; fold="${rest%%:*}"; px=""; [ "$rest" != "$fold" ] && px="${rest#*:}"
  name="val_$tag"; A="/work/adapters/$tag/epoch-3-bf16"; pxargs=()
  [ -n "$px" ] && pxargs=(--max-pixels "$px" --allow-prompt-mismatch)     # tag:fold:max_pixels (base v2 at 1024)
  [ -f "$OUT/$name/summary.json" ] && { say "$name already done"; continue; }
  run rm -rf "/work/adapters/$tag"; run mkdir -p "/work/adapters/$tag"
  run tar -xf "$IN/${tag}_e3_bf16.tar" -C "/work/adapters/$tag"
  if [ -z "$DRY" ]; then
    [ -d "$A" ] || { say "$tag: no epoch-3-bf16 in its tar"; echo "FAILED adapter_$tag" > "$OUT/DONE"; exit 1; }
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$OUT/smi_$name.csv" 2>/dev/null & smi=$!
  fi
  t=$(date +%s)
  run /venv/bin/python -m big.exl3_val --exl3-model "$SUB/model" --exl3-adapter "$A" --concurrency 16 \
    --triton-cache-tar "$IN/triton_cache.tar" -- --folds-file splits/folds_v1_k3_seed42.json --fold "$fold" --adapter "$A" \
    --model "$SUB/model" --out "$OUT/$name" --max-new-tokens header --batch-size 50 ${pxargs[@]+"${pxargs[@]}"}
  rc=$?
  if [ -z "$DRY" ]; then kill "$smi" 2>/dev/null; say "  peak $(sort -n "$OUT/smi_$name.csv" | tail -1)MiB"; fi
  step "$name" "$rc" "$(since "$t")"
  [ "$rc" = 0 ] || { echo "FAILED $name" > "$OUT/DONE"; exit 1; }
done
echo "OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/DONE"; say "done"
