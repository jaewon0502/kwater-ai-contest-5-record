#!/usr/bin/env bash
# One GPU job (a list of steps, big/gpu_batch27.py) inside the organiser's scoring image (HF sandbox l4x1; spawned by
# big/hf_sandbox_batch27.sh). The setup is big/sandbox_l4.sh's, which made the oof27 runs: wheelhouse, the pinned
# 4.00bpw model, the kit-identical offline install, gcc, every uploaded adapter cast to bf16. Then the spec's steps,
# under the spec's deadline (each step also has its own limit). DONE is always written (an EXIT trap), so the Mac loop
# stops and kills the sandbox; the sandbox's own idle timeout (30 min) ends it if the Mac loop is gone.
#
# Layout (hf_sandbox_batch27.sh up): /work/kw code, /work/kw_data (photos, idmap, laws), /work/inputs/spec.json and
# the spec's inputs, /work/adapters/<tag>.tar. Out: /work/out/{steps.log, steps.jsonl, steps_batch.jsonl, batch.json,
# <step>/..., DONE}.
set -uo pipefail
OUT=/work/out; mkdir -p "$OUT"; rm -f "$OUT/DONE"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/steps.log"; }
step() { echo "{\"step\": \"$1\", \"rc\": $2, \"seconds\": $3}" >> "$OUT/steps.jsonl"; say "STEP $1 rc $2 ${3}s"; }
since() { echo $(( $(date +%s) - $1 )); }
STATE="FAILED unexpected_exit"
finish() { STATE="$1"; exit 0; }
on_exit() { [ -f "$OUT/DONE" ] || { say "DONE $STATE"; echo "$STATE" > "$OUT/DONE"; }; }
trap on_exit EXIT
K=/work/kw; SUB=/work/sub; mkdir -p "$SUB" /work/adapters /work/in
cd "$K" || finish "FAILED no_code"
export KW_DATA_DIR=/work/kw_data KW_RAW_DIR=/work/kw_data TRITON_CACHE_DIR=/work/tcache PYTHONUNBUFFERED=1 \
       HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TRITON_CACHE_DIR"
SPEC=/work/inputs/spec.json
[ -f "$SPEC" ] || finish "FAILED no_spec"
DEADLINE=$(python -c 'import json,sys; print(int(json.load(open(sys.argv[1])).get("deadline_sec", 8400)))' "$SPEC")
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$OUT/gpu.txt"

# 1. setup (big/sandbox_l4.sh), each step with a time limit
t=$(date +%s); timeout 900 python big/build_wheelhouse.py --out "$SUB" > "$OUT/wheelhouse.json" 2> "$OUT/wheelhouse.err"; rc=$?
step wheelhouse "$rc" "$(since "$t")"; [ "$rc" -eq 0 ] || finish "FAILED wheelhouse"
t=$(date +%s)
timeout 1800 python -c 'from huggingface_hub import snapshot_download; snapshot_download("turboderp/Qwen3.8-27B-exl3", revision="113cf7ab958054860e43fb7f3063b1af19171095", local_dir="/work/sub/model")' > /dev/null 2>&1
rc=$?; rm -rf "$SUB/model/.cache"; step model "$rc" "$(since "$t")"; [ "$rc" -eq 0 ] || finish "FAILED model"
rm -rf /venv; t=$(date +%s)
timeout 900 bash -c 'python -m venv --system-site-packages --without-pip /venv && python -m pip --python /venv/bin/python install --no-index \
  --find-links "$0/wheelhouse" --only-binary=:all: --require-hashes --no-cache-dir -r "$0/requirements.lock"' "$SUB" > "$OUT/offline_install.log" 2>&1
rc=$?; step offline_install "$rc" "$(since "$t")"; [ "$rc" -eq 0 ] || finish "FAILED offline_install"
t=$(date +%s)
timeout 600 bash -c 'apt-get update -qq > /dev/null 2>&1 && apt-get install -y -qq --no-install-recommends gcc libc6-dev python3.12-dev > /dev/null 2>&1'
step apt_gcc $? "$(since "$t")"

# 2. adapters: unpack, cast to bf16 (big/sandbox_l4.sh)
for archive in /work/adapters/*.tar; do
  [ -f "$archive" ] || continue
  tag=$(basename "$archive" .tar); dst=/work/adapters/$tag; tmp=/work/adapters/.x_$tag
  rm -rf "$dst" "$tmp"; mkdir -p "$tmp"; tar -xf "$archive" -C "$tmp"
  src=$(dirname "$(find "$tmp" -name adapter_config.json | head -1)")
  /venv/bin/python - "$src" "$dst" <<'PY'
import shutil, sys, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True)
for f in src.iterdir():
    if f.name.endswith(".safetensors"):
        save_file({k: v.to(torch.bfloat16).contiguous() for k, v in load_file(str(f)).items()}, str(dst / f.name),
                  metadata={"format": "pt"})
    elif f.is_file():
        shutil.copy2(f, dst / f.name)
PY
  rc=$?; rm -rf "$tmp"; step "adapter_$tag" "$rc" 0; [ "$rc" -eq 0 ] || finish "FAILED adapter_$tag"
done

# 3. the steps, under the spec's deadline (+10 min for the last step's own limit to act first)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 2000 > "$OUT/smi.csv" 2>/dev/null & smi=$!
t=$(date +%s)
timeout $(( DEADLINE + 600 )) /venv/bin/python -m big.gpu_batch27 run --spec "$SPEC" --out "$OUT" > "$OUT/batch_run.json" 2> "$OUT/batch_run.err"
rc=$?; kill "$smi" 2>/dev/null
step batch "$rc" "$(since "$t")"
say "  $(cat "$OUT/batch_run.json" 2>/dev/null | head -c 300) peak $(sort -n "$OUT/smi.csv" 2>/dev/null | tail -1)MiB"
du -sh /work/in 2>/dev/null | tee -a "$OUT/steps.log"
if [ "$rc" -eq 0 ] && grep -q '"failed": \[\]' "$OUT/batch_run.json"; then finish "OK"; else finish "PARTIAL batch_rc_$rc"; fi
