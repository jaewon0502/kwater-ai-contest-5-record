#!/usr/bin/env bash
# Final rehearsal of the 27B submission folder inside the organiser's scoring image (HF sandbox l4x1;
# big/hf_sandbox_final27.sh spawns it). The folder is built here by big/assemble27.py from the same commit the
# Mac packs, so the two folders can be compared file by file (sha256 list in /work/out/folder_sha256.txt).
#
# Inputs (hf_sandbox_final27.sh up): /work/kw code, /work/bench200 (manifest, images, truth), /work/raw/idmap.csv,
# /work/raw/kwater-baseline/assets/laws.jsonl, /work/in/adapter.tar (epoch folder, bf16), /work/in/thresholds.json,
# /work/in/tcache_base.tar (optional: the cache big/sandbox_l4.sh filled with real photos).
#  1. wheelhouse, model, yn_head, the folder (big.assemble27), the kit-identical offline install
#  2. gcc for this part only: the folder's own main.py on drawn pictures, LoRA safe path, concurrency 16, every job
#     to 600 tokens (warm_no_stop) and batch sizes that are not multiples of 16, on top of tcache_base
#  3. gcc (and every cc / clang / c89 / c99) moved away and checked; triton_cache.tar written into the folder
#  4. two scoring-condition runs on bench200 (uid 10001, kit sandbox_exec.py seccomp, fresh HOME=TMPDIR, read-only
#     folder): time, peak memory, launcher builds (must be 0), LoRA coverage, format, score, same output twice
set -uo pipefail
OUT=/work/out; mkdir -p "$OUT"; rm -f "$OUT/DONE"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/steps.log"; }
step() { echo "{\"step\": \"$1\", \"rc\": $2, \"seconds\": $3}" >> "$OUT/steps.jsonl"; say "STEP $1 rc $2 ${3}s"; }
since() { echo $(( $(date +%s) - $1 )); }
K=/work/kw; WH=/work/wh; SUB=/work/submission; MODEL=/work/model   # SUB: a name no earlier job on the VM used
fail() { say "FAILED: $1"; echo "FAILED $1 $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/DONE"; exit 1; }
cd "$K" || exit 2
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$OUT/gpu.txt"

# 1. parts and the folder
t=$(date +%s); python big/build_wheelhouse.py --out "$WH" > "$OUT/wheelhouse.json" 2> "$OUT/wheelhouse.err"; step wheelhouse $? "$(since "$t")"
t=$(date +%s)
python -c 'from huggingface_hub import snapshot_download; snapshot_download("turboderp/Qwen3.8-27B-exl3", revision="113cf7ab958054860e43fb7f3063b1af19171095", local_dir="/work/model")' > /dev/null 2>&1
rc=$?; rm -rf "$MODEL/.cache"; step model "$rc" "$(since "$t")"
python -m big.extract_yn_head --repo Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
  --tokenizer "$MODEL/tokenizer.json" --out /work/in/yn_head.safetensors > "$OUT/yn_head.json" 2>&1; step yn_head $? 0
mkdir -p /work/in/adapter_x && tar -xf /work/in/adapter.tar -C /work/in/adapter_x
ADAPTER=$(dirname "$(find /work/in/adapter_x -name adapter_config.json | head -1)")
YN_ARG=(); [ "${YN:-1}" = 1 ] && YN_ARG=(--yn-head /work/in/yn_head.safetensors)
tar -cf /work/in/empty_cache.tar -T /dev/null
t=$(date +%s)
python -m big.assemble27 --out "$SUB" --model-dir "$MODEL" --adapter-dir "$ADAPTER" --wheel-dir "$WH" \
  --triton-cache-tar /work/in/empty_cache.tar --thresholds /work/in/thresholds.json "${YN_ARG[@]}" \
  --laws /work/raw/kwater-baseline/assets/laws.jsonl --link hard --force > "$OUT/assemble.json" 2>&1
rc=$?; step assemble "$rc" "$(since "$t")"; [ "$rc" = 0 ] || fail assemble
rm -rf /venv; t=$(date +%s)
python -m venv --system-site-packages --without-pip /venv && python -m pip --python /venv/bin/python install --no-index \
  --find-links "$SUB/wheelhouse" --only-binary=:all: --require-hashes --no-cache-dir -r "$SUB/requirements.lock" > "$OUT/offline_install.log" 2>&1
rc=$?; INSTALL_SEC=$(since "$t"); step offline_install "$rc" "$INSTALL_SEC"; [ "$rc" = 0 ] || fail offline_install

# drawn pictures: 87 = batches of 50 and 37 (tails of 2 and 5 jobs), sizes as in the first rehearsal
python - <<'EOF'
import json, random
from pathlib import Path
from PIL import Image, ImageDraw
out = Path("/work/warm"); (out / "images").mkdir(parents=True, exist_ok=True)
sizes = [(640, 480), (480, 640), (1280, 960), (800, 600), (1024, 1024), (1600, 900), (720, 1280), (512, 384),
         (4032, 3024), (3024, 4032), (1920, 1080), (300, 200)]
ids = []
for i in range(87):
    rng = random.Random(1000 + i); w, h = sizes[i % len(sizes)]
    im = Image.new("RGB", (w, h), tuple(rng.randrange(256) for _ in range(3))); d = ImageDraw.Draw(im)
    for _ in range(40):
        x, y = rng.randrange(w), rng.randrange(h)
        d.rectangle([x, y, x + rng.randrange(20, w // 3 + 21), y + rng.randrange(20, h // 3 + 21)], fill=tuple(rng.randrange(256) for _ in range(3)))
    image_id = f"{i:032x}"; im.save(out / "images" / f"{image_id}.jpg", quality=90); ids.append(image_id)
(out / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids))
EOF
chmod -R a+rX /work/warm /work/bench200 "$K"

TC=/work/tcache; mkdir -p "$TC"; [ -f /work/in/tcache_base.tar ] && tar -xf /work/in/tcache_base.tar -C "$TC"
run() {  # name input strict [KEY=VALUE ... for the run's KW_EXL3_* overrides]
  local name="$1" input="$2" strict="$3"; shift 3
  local out="/work/o_$name" scr="/work/s_$name" envs=()
  for kv in "$@"; do envs+=("KW_EXL3_$kv"); done
  rm -rf "$out" "$scr"; mkdir -p "$out" "$scr"
  if [ "$strict" = 0 ]; then mkdir -p "$scr/kw_cache/triton"; cp -a "$TC/." "$scr/kw_cache/triton/"; fi
  chown -R 10001:10001 "$out" "$scr"
  chmod -R a+rX "$SUB"; chmod -R a-w "$SUB"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$OUT/smi_$name.csv" 2>/dev/null & local smi=$!
  local t2; t2=$(date +%s)
  ( cd "$SUB" && setpriv --reuid=10001 --regid=10001 --clear-groups env -i \
      PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
      HOME="$scr" TMPDIR="$scr" LANG=C.UTF-8 KWATER_SEED=42 PYTHONHASHSEED=42 KW_DEBUG_DIR="$scr/debug" "${envs[@]}" \
      timeout -s KILL 1800 python -I "$K/kit_local/kit/sandbox_exec.py" --mode seccomp --cpus 0-5 -- \
      /venv/bin/python main.py --input-dir "$input" --output-dir "$out" ) > "$OUT/run_$name.log" 2>&1
  local r=$? sec; sec=$(since "$t2"); kill "$smi" 2>/dev/null
  chmod -R u+w "$SUB"
  local peak; peak=$(sort -n "$OUT/smi_$name.csv" | tail -1)
  cp "$scr/exl3_stats.json" "$OUT/stats_$name.json" 2>/dev/null; cp "$scr/debug/raw.jsonl" "$OUT/raw_$name.jsonl" 2>/dev/null
  cp "$out/submission.jsonl" "$OUT/submission_$name.jsonl" 2>/dev/null
  python -I "$K/kit_local/kit/check_output.py" "$input" "$out" > "$OUT/check_$name.txt" 2>&1
  if [ -f "$input/truth.jsonl" ]; then
    python -m kw.scoring --pred "$out/submission.jsonl" --truth "$input/truth.jsonl" --idmap /work/raw/idmap.csv --json "$OUT/score_$name.json" > /dev/null 2>&1
  fi
  [ "$strict" = 0 ] && cp -a "$scr/kw_cache/triton/." "$TC/" 2>/dev/null
  local builds; builds=$(python -c "import json,sys; print(len(json.load(open(sys.argv[1])).get('triton_launcher_builds', [])))" "$OUT/stats_$name.json" 2>/dev/null)
  echo "{\"name\": \"$name\", \"rc\": $r, \"run_sec\": $sec, \"install_sec\": $INSTALL_SEC, \"smi_peak_mib\": ${peak:-null}, \"builds\": ${builds:-null}, \"strict\": $strict}" > "$OUT/run_$name.json"
  say "run $name: rc $r, ${sec}s, peak ${peak}MiB, builds ${builds}, $(grep -o '유효 결과 [0-9/]*' "$OUT/check_$name.txt" | head -1)"
}

# 2. cache: gcc present only here
t=$(date +%s)
apt-get update -qq > /dev/null 2>&1 && apt-get install -y -qq --no-install-recommends gcc libc6-dev python3.12-dev > /dev/null 2>&1
step apt_gcc $? "$(since "$t")"
run warm_long /work/warm 0 WARM_NO_STOP=1
run warm_real /work/bench200 0
( cd "$TC" && tar -cf "$SUB/triton_cache.tar" . ); ls -la "$SUB/triton_cache.tar" > "$OUT/triton_cache_tar.txt"
cp "$SUB/triton_cache.tar" "$OUT/triton_cache.tar"

# 3. every C compiler away
mkdir -p /hidden
for f in /usr/bin/gcc* /usr/bin/cc /usr/bin/x86_64-linux-gnu-gcc* /usr/bin/c89* /usr/bin/c99* /usr/bin/clang* /usr/bin/tcc \
         /usr/local/bin/gcc* /usr/local/bin/cc /usr/local/bin/clang*; do
  { [ -e "$f" ] || [ -L "$f" ]; } && mv "$f" /hidden/
done
{ for c in gcc cc clang c89 c99 tcc; do printf '%s: ' "$c"; command -v "$c" || echo none; done
  python -c 'import shutil; print("python which gcc/clang:", shutil.which("gcc"), shutil.which("clang"))'; } > "$OUT/compiler_after_removal.txt" 2>&1

# 4. scoring-condition runs, twice
run strict1 /work/bench200 1 LORA_COUNT=1
run strict2 /work/bench200 1
for n in warm_long warm_real strict1 strict2; do
  python -c "import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if r['rc'] == 0 else 1)" "$OUT/run_$n.json" || fail "run_$n"
done
cmp -s "$OUT/submission_strict1.jsonl" "$OUT/submission_strict2.jsonl"; echo "same_output=$([ $? = 0 ] && echo yes || echo no)" > "$OUT/determinism.txt"
( cd "$SUB" && find . -type f | sort | xargs sha256sum ) > "$OUT/folder_sha256.txt"
du -sb "$SUB" "$SUB/model" "$SUB/adapter" "$SUB/wheelhouse" "$SUB/triton_cache.tar" > "$OUT/sizes.txt" 2>/dev/null
b1=$(python -c "import json; print(json.load(open('$OUT/run_strict1.json'))['builds'])"); b2=$(python -c "import json; print(json.load(open('$OUT/run_strict2.json'))['builds'])")
echo "OK builds $b1/$b2 $(cat "$OUT/determinism.txt") $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/DONE"; say "done"
