#!/usr/bin/env bash
# EXL3 fold validation inside the organiser's scoring image (HF sandbox l4x1; big/hf_sandbox_l4.sh spawns it).
# Measurement, not a scoring rehearsal: it runs as root outside the kit sandbox, with gcc installed, so the
# runs also fill a Triton cache with real photo shapes (shipped later as the base of the submission's cache).
#
# Layout (made by hf_sandbox_l4.sh up): /work/kw code, /work/kw_data/val (photos, idmap, truth),
# /work/kw_data/kwater-baseline/assets/laws.jsonl, /work/adapters/<tag>.tar (a kw.train_lora epoch folder).
# RUNS: "tag:fold:yn[:variant[:bench]] ..." (yn 1 = exact_yn_head on; variant = a branch of
# turboderp/Qwen3.8-27B-exl3, default 4.00bpw, fetched on first use and deleted after its last run).
# Each run is big.exl3_val (kw.infer_val on ExLlamaV3), concurrency 16, LoRA safe path, LoRA call counts:
#   header only, no forcing, on fold <fold>          -> /work/out/val_<tag>_<variant>[_yn]/
#   bench: bench200, full answers (600 tokens), header forced at the v1b thresholds, not scored: the 200-photo time
#   and peak memory of 03_계획/양자화_로직.md 4절    -> /work/out/bench_<tag>_<variant>[_yn]/
set -uo pipefail
OUT=/work/out; mkdir -p "$OUT"; rm -f "$OUT/DONE"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/steps.log"; }
step() { echo "{\"step\": \"$1\", \"rc\": $2, \"seconds\": $3}" >> "$OUT/steps.jsonl"; say "STEP $1 rc $2 ${3}s"; }
since() { echo $(( $(date +%s) - $1 )); }
K=/work/kw; SUB=/work/sub; mkdir -p "$SUB" /work/adapters
cd "$K" || exit 2
export KW_DATA_DIR=/work/kw_data KW_RAW_DIR=/work/kw_data TRITON_CACHE_DIR=/work/tcache PYTHONUNBUFFERED=1 \
       HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TRITON_CACHE_DIR"
RUNS="${RUNS:-}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$OUT/gpu.txt"

# 1. wheelhouse, model, the kit-identical offline install, gcc (kept), the y/n head rows
t=$(date +%s); python big/build_wheelhouse.py --out "$SUB" > "$OUT/wheelhouse.json" 2> "$OUT/wheelhouse.err"; step wheelhouse $? "$(since "$t")"
t=$(date +%s)
python -c 'from huggingface_hub import snapshot_download; snapshot_download("turboderp/Qwen3.8-27B-exl3", revision="113cf7ab958054860e43fb7f3063b1af19171095", local_dir="/work/sub/model")' > /dev/null 2>&1
rc=$?; rm -rf "$SUB/model/.cache"; step model "$rc" "$(since "$t")"
fetch() {   # variant -> folder (4.00bpw is the pinned one above; others at the branch head, revision recorded)
  local v="$1"
  if [ "$v" = 4.00bpw ]; then echo "$SUB/model"; return; fi
  local dir="/work/models/$v"
  if [ ! -f "$dir/config.json" ]; then
    local t0; t0=$(date +%s)
    python - "$v" "$dir" <<'PY' >> "$OUT/variants.jsonl" 2>> "$OUT/variants.err"
import json, sys
from huggingface_hub import HfApi, snapshot_download
v, d = sys.argv[1:3]
rev = next(b.target_commit for b in HfApi().list_repo_refs("turboderp/Qwen3.8-27B-exl3").branches if b.name == v)
snapshot_download("turboderp/Qwen3.8-27B-exl3", revision=rev, local_dir=d,
                  ignore_patterns=["cal_trace*", "qbench*", "kld_table*", "noise_attrib*", "rfn_*", "recipe_*", "measurement*"])
print(json.dumps({"variant": v, "revision": rev, "dir": d}))
PY
    local rc=$?; rm -rf "$dir/.cache"; step "fetch_$v" "$rc" "$(since "$t0")" >&2     # stdout carries only the path
  fi
  echo "$dir"
}
rm -rf /venv; t=$(date +%s)
python -m venv --system-site-packages --without-pip /venv && python -m pip --python /venv/bin/python install --no-index \
  --find-links "$SUB/wheelhouse" --only-binary=:all: --require-hashes --no-cache-dir -r "$SUB/requirements.lock" > "$OUT/offline_install.log" 2>&1
step offline_install $? "$(since "$t")"
t=$(date +%s)
apt-get update -qq > /dev/null 2>&1 && apt-get install -y -qq --no-install-recommends gcc libc6-dev python3.12-dev > /dev/null 2>&1
step apt_gcc $? "$(since "$t")"
t=$(date +%s)
python -m big.extract_yn_head --repo Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
  --tokenizer "$SUB/model/tokenizer.json" --out "$SUB/yn_head.safetensors" > "$OUT/yn_head.json" 2>&1
step yn_head $? "$(since "$t")"
cp "$SUB/yn_head.safetensors" "$OUT/" 2>/dev/null

# 2. adapters: unpack, cast to bf16 (what the ZIP ships)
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
  rm -rf "$tmp"; say "adapter $tag ready ($(du -sh "$dst" | cut -f1))"
done

# 3. the runs
python - > /work/bench_config.json <<'PY'
import json
v1b = json.load(open("colab/v1/v1b.json"))["config"]["normal"]["header_thresholds"]
print(json.dumps({"header_thresholds": v1b, "batch_size": 50, "max_new_tokens": 600}))
PY
last_use() {   # the index of the last run that uses variant $1
  local i=0 last=-1 s v
  for s in $RUNS; do v=$(echo "$s" | cut -d: -f4); [ "${v:-4.00bpw}" = "$1" ] && last=$i; i=$((i + 1)); done
  echo "$last"
}
index=-1
for spec in $RUNS; do
  index=$((index + 1))
  IFS=: read -r tag fold yn variant mode <<< "$spec"
  variant="${variant:-4.00bpw}"
  model=$(fetch "$variant")
  suffix="${variant}"; extra=()
  if [ "$yn" = 1 ]; then suffix="${suffix}_yn"; extra=(--exact-yn-head "$SUB/yn_head.safetensors"); fi
  if [ "$mode" = bench ]; then
    name="bench_${tag}_${suffix}"
    task=(--input-dir /work/kw_data/val/bench200 --no-score --config /work/bench_config.json --max-new-tokens 600)
  else
    name="val_${tag}_${suffix}"
    [ "$variant" = 4.00bpw ] && [ -z "$mode" ] && name="val_${tag}_exl3$([ "$yn" = 1 ] && echo yn)"   # the first session's names
    task=(--folds-file splits/folds_v1_k3_seed42.json --fold "$fold" --max-new-tokens header --batch-size 50)
  fi
  if [ ! -f "$OUT/$name/summary.json" ]; then
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$OUT/smi_$name.csv" 2>/dev/null & smi=$!
  t=$(date +%s)
  /venv/bin/python -m big.exl3_val --exl3-model "$model" --exl3-adapter "/work/adapters/$tag" --concurrency 16 \
    --lora-count "${extra[@]}" -- "${task[@]}" --adapter "/work/adapters/$tag" --model "$model" --out "$OUT/$name" \
    > "$OUT/$name.log" 2>&1
  rc=$?; kill "$smi" 2>/dev/null
  step "$name" "$rc" "$(since "$t")"
  say "  peak $(sort -n "$OUT/smi_$name.csv" | tail -1)MiB, $(grep -o '"modules_without_decode_calls": \[[^]]*\]' "$OUT/$name/exl3_stats.json" 2>/dev/null | head -1)"
  fi
  if [ "$variant" != 4.00bpw ] && [ "$(last_use "$variant")" = "$index" ]; then rm -rf "/work/models/$variant"; fi
done

# 4. the cache these runs filled (real photos, LoRA safe path, concurrency 16)
( cd "$TRITON_CACHE_DIR" && tar -cf "$OUT/tcache_l4.tar" . ); ls -la "$OUT/tcache_l4.tar" >> "$OUT/steps.log"
echo "OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/DONE"; say "done"
