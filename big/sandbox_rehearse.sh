#!/usr/bin/env bash
# Final rehearsal inside the organiser's scoring image (HF sandbox, L4; big/hf_sandbox_rehearse.sh spawns it).
# /work/kw = code, /work/bench200 = the 200 bench photos (manifest, images, truth), /work/raw/kwater-baseline/assets/
# laws.jsonl, /work/raw/idmap.csv. Results: /work/out (pulled by the Mac), then the sandbox is killed with the photos.
#  1. wheelhouse (big/build_wheelhouse.py), model (turboderp/Qwen3.8-27B-exl3 4.00bpw, pinned), submission folder
#  2. kit-identical offline install into /venv (time recorded)
#  3. gcc installed only now; Triton cache filled by the real main.py on DRAWN pictures (never bench200) for every
#     path the runs below use: concurrency 8, 16, and 16 with the random r16 adapter (LoRA safe path)
#  4. gcc removed; three scoring-condition runs on bench200: uid 10001, kit sandbox_exec.py seccomp, HOME=TMPDIR=fresh
#     scratch, read-only submission folder, image PATH: c16, c8, c16+LoRA. Peak memory, time, format, score, builds.
set -uo pipefail
OUT=/work/out; mkdir -p "$OUT"; rm -f "$OUT/DONE"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/steps.log"; }
step() { echo "{\"step\": \"$1\", \"rc\": $2, \"seconds\": $3}" >> "$OUT/steps.jsonl"; say "STEP $1 rc $2 ${3}s"; }
since() { echo $(( $(date +%s) - $1 )); }
K=/work/kw; SUB=/work/sub; mkdir -p "$SUB"
cd "$K" || exit 2
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$OUT/gpu.txt"
python -c 'import sys, torch, triton; print(sys.version.split()[0], torch.__version__, triton.__version__)' > "$OUT/image_versions.txt"

# 1. wheelhouse, model, submission folder
t=$(date +%s); python big/build_wheelhouse.py --out "$SUB" > "$OUT/wheelhouse.json" 2> "$OUT/wheelhouse.err"; step wheelhouse $? "$(since "$t")"
t=$(date +%s)
python -c 'from huggingface_hub import snapshot_download; snapshot_download("turboderp/Qwen3.8-27B-exl3", revision="113cf7ab958054860e43fb7f3063b1af19171095", local_dir="/work/sub/model")' > /dev/null 2>&1
rc=$?; rm -rf "$SUB/model/.cache"; step model "$rc" "$(since "$t")"
cp big/main.py "$SUB/main.py"; cp submission_template/main.py "$SUB/base_main.py"
mkdir -p "$SUB/kw" "$SUB/big"; cp kw/__init__.py "$SUB/kw/"; cp -R kw/rt "$SUB/kw/rt"; rm -rf "$SUB/kw/rt/__pycache__"
cp big/__init__.py big/exl3gen.py "$SUB/big/"; cp prompts/system_prompt_v1c_h.txt "$SUB/system_prompt.txt"
cp /work/raw/kwater-baseline/assets/laws.jsonl "$SUB/laws.jsonl"
python - "$SUB" <<'EOF'
import json, sys
from pathlib import Path
sub = Path(sys.argv[1]); v1b = json.loads(Path("colab/v1/v1b.json").read_text())
(sub / "kw_config.json").write_text(json.dumps({"model_dir": "model", "adapter_dir": "", "prompt_file": "system_prompt.txt",
    "laws_file": "laws.jsonl", "batch_size": 50, "max_new_tokens": 600, "include_rare_codes": False, "max_refs": 1,
    "fake_model": "", "header_thresholds": v1b["config"]["normal"]["header_thresholds"]}, indent=1))
(sub / "assets.json").write_text(json.dumps({"schema_version": "1.0", "seed": 42, "assets": [
    {"kind": "model", "name": "Qwen/Qwen3.8-27B (EXL3 4.0bpw)", "source": "https://huggingface.co/turboderp/Qwen3.8-27B-exl3",
     "revision": "113cf7ab958054860e43fb7f3063b1af19171095", "license": "apache-2.0", "use": "rehearsal"},
    {"kind": "library", "name": "exllamav3", "source": "https://github.com/turboderp-org/exllamav3", "revision": "v1.6.7",
     "license": "MIT", "use": "inference engine"}]}, indent=1))
(sub / "README.md").write_text("# big-exl3 rehearsal\n")
EOF
python big/random_lora.py --model "$SUB/model" --out "$SUB/adapter_r16" --rank 16 --seed 0 > "$OUT/adapter_r16.json" 2>&1 || true

# 2. kit-identical offline install (the image's own python and pip)
rm -rf /venv; t=$(date +%s)
python -m venv --system-site-packages --without-pip /venv && python -m pip --python /venv/bin/python install --no-index \
  --find-links "$SUB/wheelhouse" --only-binary=:all: --require-hashes --no-cache-dir -r "$SUB/requirements.lock" > "$OUT/offline_install.log" 2>&1
rc=$?; INSTALL_SEC=$(since "$t"); echo "$INSTALL_SEC" > "$OUT/install_sec.txt"; step offline_install "$rc" "$INSTALL_SEC"
# random_lora needs exllamav3: retry now that it is installed
[ -f "$SUB/adapter_r16/adapter_config.json" ] || /venv/bin/python big/random_lora.py --model "$SUB/model" --out "$SUB/adapter_r16" --rank 16 --seed 0 > "$OUT/adapter_r16.json" 2>&1

# drawn warm-up pictures (no competition photo)
python - <<'EOF'
import json, random
from pathlib import Path
from PIL import Image, ImageDraw
out = Path("/work/warm"); (out / "images").mkdir(parents=True, exist_ok=True)
sizes = [(640, 480), (480, 640), (1280, 960), (800, 600), (1024, 1024), (1600, 900), (720, 1280), (512, 384),
         (4032, 3024), (3024, 4032), (1920, 1080), (300, 200)]
ids = []
for i in range(48):
    rng = random.Random(i); w, h = sizes[i % len(sizes)]
    im = Image.new("RGB", (w, h), tuple(rng.randrange(256) for _ in range(3))); d = ImageDraw.Draw(im)
    for _ in range(40):
        x, y = rng.randrange(w), rng.randrange(h)
        d.rectangle([x, y, x + rng.randrange(20, w // 3 + 21), y + rng.randrange(20, h // 3 + 21)], fill=tuple(rng.randrange(256) for _ in range(3)))
    image_id = f"{i:032x}"; im.save(out / "images" / f"{image_id}.jpg", quality=90); ids.append(image_id)
(out / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids))
EOF
chmod -R a+rX /work/warm /work/bench200 "$K"

TC=/work/tcache; mkdir -p "$TC"
run() {  # name input conc adapter strict
  local name="$1" input="$2" conc="$3" adapter="$4" strict="$5" out="/work/o_$1" scr="/work/s_$1"
  rm -rf "$out" "$scr"; mkdir -p "$out" "$scr"
  if [ "$strict" = 0 ]; then mkdir -p "$scr/kw_cache/triton"; cp -a "$TC/." "$scr/kw_cache/triton/"; fi
  chown -R 10001:10001 "$out" "$scr"
  python - "$SUB/exl3_config.json" "$conc" "$adapter" <<'EOF'
import json, sys
json.dump({"model_dir": "model", "adapter_dir": sys.argv[3], "concurrency": int(sys.argv[2]),
           "triton_cache_tar": "triton_cache.tar", "lora_safe": True}, open(sys.argv[1], "w"), indent=1)
EOF
  chmod -R a+rX "$SUB"; chmod -R a-w "$SUB"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$OUT/smi_$name.csv" 2>/dev/null & local smi=$!
  local t2; t2=$(date +%s)
  ( cd "$SUB" && setpriv --reuid=10001 --regid=10001 --clear-groups env -i \
      PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
      HOME="$scr" TMPDIR="$scr" LANG=C.UTF-8 KWATER_SEED=42 PYTHONHASHSEED=42 KW_DEBUG_DIR="$scr/debug" \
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
  echo "{\"name\": \"$name\", \"rc\": $r, \"run_sec\": $sec, \"install_sec\": $INSTALL_SEC, \"smi_peak_mib\": ${peak:-null}, \"concurrency\": $conc, \"adapter\": \"$adapter\", \"strict\": $strict}" > "$OUT/run_$name.json"
  say "run $name: rc $r, ${sec}s, peak ${peak}MiB, $(grep -o '유효 결과 [0-9/]*' "$OUT/check_$name.txt" | head -1), $(grep -o '생성기 없음[^.]*' "$OUT/run_$name.log" | head -1)"
}

# 3. Triton cache, gcc present only for this part
t=$(date +%s)
apt-get update -qq > /dev/null 2>&1 && apt-get install -y -qq --no-install-recommends gcc libc6-dev python3.12-dev > /dev/null 2>&1
step apt_gcc $? "$(since "$t")"
rm -f "$SUB/triton_cache.tar"
run warm8 /work/warm 8 "" 0
run warm16 /work/warm 16 "" 0
run warmlora /work/warm 16 adapter_r16 0
( cd "$TC" && tar -cf "$SUB/triton_cache.tar" . ); ls -la "$SUB/triton_cache.tar" > "$OUT/triton_cache_tar.txt"
mkdir -p /hidden; for f in /usr/bin/gcc* /usr/bin/cc /usr/bin/x86_64-linux-gnu-gcc* /usr/bin/c89* /usr/bin/c99*; do [ -e "$f" ] && mv "$f" /hidden/; done
command -v gcc cc > "$OUT/compiler_after_removal.txt" 2>&1; echo "rc=$?" >> "$OUT/compiler_after_removal.txt"

# 4. scoring-condition runs on bench200
run b16 /work/bench200 16 "" 1
run b8 /work/bench200 8 "" 1
run lora /work/bench200 16 adapter_r16 1
du -sb "$SUB" "$SUB/model" "$SUB/wheelhouse" "$SUB/triton_cache.tar" > "$OUT/sizes.txt" 2>/dev/null
echo "OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/DONE"; say "done"
