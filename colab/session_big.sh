#!/usr/bin/env bash
# GPU 한 세션: 큰 모델 실행 가능성 (Qwen/Qwen3.8-27B EXL3 4.0bpw + ExLlamaV3 1.6.7), 학습 없음.
# 브랜치 big-exl3. 결과 문서: 02_검증/큰모델_실행가능성.md. autopilot 의 session:big 작업이 부른다.
#
#   bash colab/session_big.sh              분리 프로세스로 띄운다
#   bash colab/session_big.sh status       진행 상황
#   KW_DETACH=0 bash colab/session_big.sh  셀에서 바로 돌린다
#
# 하는 일 (단계마다 steps.jsonl 에 종료 코드와 초)
#  1. 채점 이미지와 같은 파이썬: uv 로 CPython 3.12 를 /opt/uvpy 에 받고, 키트 README 8절 패키지 목록
#     (torch 2.11.0+cu128, triton 3.6.0 …)을 그 판에 그대로 설치한다. 모델 가중치는 동시에 받는다.
#  2. 제출 폴더 조립: wheelhouse/ + requirements.lock (big/build_wheelhouse.py, ExLlamaV3 휠은 '+' 없는 이름으로
#     다시 묶음), main.py(big/main.py) + base_main.py(submission_template/main.py), kw/rt, big/, 모델, 프롬프트(v1c_h),
#     법령, kw_config.json(v1b 임계값), exl3_config.json, assets.json, README.md
#  3. 키트와 같은 오프라인 설치(venv --system-site-packages, --no-index --only-binary --require-hashes). 시간 기록
#  4. 머리줄 점검: 한 번에 읽고 강제(생성 작업 안) 대 두 번(판정 자리마다 1토큰 작업), 사진 8장
#  5. LoRA 점검: 임의 r16 어댑터(눈에 띄게 큰 값)로 기본 경로와 안전 경로(고속 디코드 경로 끔)의 P(Y)
#  6. 준비 실행(컴파일러 있음, 샌드박스): bench200 밖 사진으로 Triton 커널 캐시를 채워 triton_cache.tar 로 싣는다
#  7. 본 실행(채점처럼: uid 10001, seccomp 샌드박스, PATH 에 컴파일러 없음, HOME=TMPDIR=새 scratch, 읽기 전용 제출 폴더):
#     bench200 동시 8장, 동시 16장, 임의 r16 LoRA(안전 경로). nvidia-smi 1초 간격 최대값, 형식 검사, 로컬 채점
#  8. summary.json, DONE. 사진은 Drive 로 옮기지 않는다(출력 jsonl, 로그, 통계만)
set -uo pipefail

TAG=big
MODE="${1:-start}"
KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export KW_RAW_DIR="${KW_RAW_DIR:-/content}" KW_DATA_DIR="${KW_DATA_DIR:-/content/kw_data}"
KW_RUNS="${KW_RUNS:-/content/runs}"
KW_PERSIST="${KW_PERSIST:-/content/drive/MyDrive/kwater/big}"
export KW_PERSIST KW_RUNS
LOG="$KW_RUNS/session_$TAG.log"
PID_FILE="$KW_RUNS/session_$TAG.pid"
KEEP="$KW_PERSIST/sessions/$TAG"
W="${KW_BIG_WORK:-/content/big}"
MODEL_REPO=turboderp/Qwen3.8-27B-exl3
MODEL_REV=113cf7ab958054860e43fb7f3063b1af19171095      # branch 4.00bpw
DRIVE_ZIP="${KW_DRIVE_ZIP:-/content/drive/MyDrive/kwater/kwater_upload.zip}"

alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }
case "$MODE" in
  status)
    if alive; then echo "상태: 진행 중 (pid $(cat "$PID_FILE"))"; else echo "상태: 프로세스 없음"; fi
    [ -f "$LOG" ] && grep -aE '^\[[0-9:]+\]' "$LOG" | tail -n 15; [ -f "$KEEP/DONE" ] && cat "$KEEP/DONE"; exit 0 ;;
  start|__body) ;;
  *) echo "모르는 동작: $MODE (start, status)"; exit 2 ;;
esac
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

cd "$KW_REPO" || exit 2
mkdir -p "$KEEP" "$W"; rm -f "$KEEP/DONE"
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
STEPS="$KEEP/steps.jsonl"
step() { echo "{\"step\": \"$1\", \"rc\": $2, \"seconds\": $3, \"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$STEPS"; say "STEP $1: 종료 코드 $2 · $3초"
        cp "$LOG" "$KEEP/session.log" 2>/dev/null; sync "$KEEP/steps.jsonl" 2>/dev/null; }   # each number reaches Drive right away
since() { echo $(( $(date +%s) - $1 )); }
SMI_PID=""
smi_start() { SMI_PID=""; nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$1" 2>/dev/null & SMI_PID=$!; }
smi_stop() { if [ -n "$SMI_PID" ]; then kill "$SMI_PID" 2>/dev/null; wait "$SMI_PID" 2>/dev/null; fi; SMI_PID=""; }
finish() { say "세션 끝: $1"; echo "$1 $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$KEEP/DONE"; exit 0; }
trap 'smi_stop' EXIT

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$KEEP/gpu.txt" 2>&1
{ nproc; free -g | head -2; df -h /content | tail -1; } > "$KEEP/machine.txt" 2>&1
say "세션 $TAG 시작: $(cat "$KEEP/gpu.txt") · 코드 $(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)"
grep -q "L4" "$KEEP/gpu.txt" || finish "FAILED not_L4"
step session_start 0 0

# ---- 1. 파이썬 3.12 + 채점 이미지 패키지, 모델 받기(동시) --------------------------------------------
SUB="$W/sub"; mkdir -p "$SUB"
t=$(date +%s)
( s0=$(date +%s); env -u HF_HUB_OFFLINE hf download "$MODEL_REPO" --revision "$MODEL_REV" --local-dir "$SUB/model" > "$W/model_dl.log" 2>&1
  echo $? > "$W/model_dl.rc"; echo $(( $(date +%s) - s0 )) > "$W/model_dl.sec" ) &   # weights go to the VM disk, never Drive
DL_PID=$!
command -v uv >/dev/null 2>&1 || pip install -q uv > "$W/uv_install.log" 2>&1
export UV_PYTHON_INSTALL_DIR=/opt/uvpy
uv python install 3.12 > "$W/py312.log" 2>&1
PY312="$(uv python find --managed-python 3.12 2>/dev/null || uv python find 3.12)"
say "CPython: $PY312 ($("$PY312" -V 2>&1))"
rm -f "$("$PY312" -c 'import sysconfig;print(sysconfig.get_paths()["stdlib"])')/EXTERNALLY-MANAGED" 2>/dev/null
"$PY312" -m ensurepip > "$W/ensurepip.log" 2>&1 || true
t1=$(date +%s)
uv pip install --python "$PY312" --break-system-packages --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
  -r big/image_requirements.txt > "$W/image_pkgs.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  say "이미지 목록 그대로는 설치 실패(rc $rc), pip 로 다시"; tail -5 "$W/image_pkgs.log"
  "$PY312" -m pip install --break-system-packages --no-cache-dir --only-binary=:all: --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu128 -r big/image_requirements.txt >> "$W/image_pkgs.log" 2>&1
  rc=$?
fi
step image_packages $rc "$(since $t1)"
"$PY312" -c 'import sys, torch, triton, numpy, PIL, tokenizers, safetensors; print(sys.version.split()[0], torch.__version__, torch.version.cuda, triton.__version__, numpy.__version__, PIL.__version__, tokenizers.__version__, torch.cuda.is_available())' > "$KEEP/versions.txt" 2>&1
"$PY312" -m pip freeze > "$KEEP/base_freeze.txt" 2>/dev/null
say "기본 환경: $(cat "$KEEP/versions.txt")"
[ $rc -eq 0 ] || finish "FAILED image_packages"

# ---- 2. 학습 데이터·검증 입력 (사진은 VM 안에서만) -------------------------------------------------------
t1=$(date +%s)
[ -f /content/kwater-train/train.jsonl ] || unzip -q -n "$DRIVE_ZIP" -d /content
[ -f "$KW_DATA_DIR/val/bench200/manifest.jsonl" ] || python3 -m kw.evalinput build > "$W/evalinput.log" 2>&1
BENCH="$KW_DATA_DIR/val/bench200"
WARM="$W/warm_in"
python3 - "$KW_DATA_DIR/val" "$WARM" 32 <<'EOF'
import json, shutil, sys
from pathlib import Path
val, out, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
bench = {json.loads(l)["image_id"] for l in (val / "bench200" / "manifest.jsonl").read_text().splitlines() if l.strip()}
(out / "images").mkdir(parents=True, exist_ok=True)
chosen = []
for fold in sorted(val.glob("fold*")):
    for line in (fold / "manifest.jsonl").read_text().splitlines():
        if line.strip():
            image_id = json.loads(line)["image_id"]
            if image_id not in bench and image_id not in chosen:
                chosen.append(image_id)
chosen = sorted(chosen)[:n]
for image_id in chosen:
    src = next(f / "images" / f"{image_id}.jpg" for f in sorted(val.glob("fold*")) if (f / "images" / f"{image_id}.jpg").is_file())
    shutil.copyfile(src, out / "images" / f"{image_id}.jpg")
(out / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in chosen))
print(len(chosen), "warm-up photos, none in bench200")
EOF
chmod -R a+rX "$KW_DATA_DIR" "$WARM"
step data $? "$(since $t1)"
[ -f "$BENCH/manifest.jsonl" ] || finish "FAILED no_bench200"

# ---- 3. 제출 폴더 조립 ---------------------------------------------------------------------------------
t1=$(date +%s)
"$PY312" big/build_wheelhouse.py --out "$SUB" --cache "$W/wheelcache" > "$KEEP/wheelhouse.json" 2> "$W/wheelhouse.err"
rc=$?
step wheelhouse $rc "$(since $t1)"
[ $rc -eq 0 ] || { tail -5 "$W/wheelhouse.err"; finish "FAILED wheelhouse"; }
cp big/main.py "$SUB/main.py"; cp submission_template/main.py "$SUB/base_main.py"
mkdir -p "$SUB/kw" "$SUB/big"; cp kw/__init__.py "$SUB/kw/"; rm -rf "$SUB/kw/rt"; cp -R kw/rt "$SUB/kw/rt"
rm -rf "$SUB/kw/rt/__pycache__"; cp big/__init__.py big/exl3gen.py "$SUB/big/"
cp prompts/system_prompt_v1c_h.txt "$SUB/system_prompt.txt"
cp /content/kwater-baseline/assets/laws.jsonl "$SUB/laws.jsonl"
python3 - "$SUB" <<'EOF'
import json, sys
from pathlib import Path
sub = Path(sys.argv[1])
v1b = json.loads(Path("colab/v1/v1b.json").read_text())
cfg = {"model_dir": "model", "adapter_dir": "", "prompt_file": "system_prompt.txt", "laws_file": "laws.jsonl",
       "batch_size": 50, "max_new_tokens": 600, "include_rare_codes": False, "max_refs": 1, "fake_model": "",
       "header_thresholds": v1b["config"]["normal"]["header_thresholds"]}
(sub / "kw_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
assets = {"schema_version": "1.0", "seed": 42, "assets": [
    {"kind": "model", "name": "Qwen/Qwen3.8-27B (EXL3 4.0bpw)", "source": "https://huggingface.co/turboderp/Qwen3.8-27B-exl3",
     "revision": "113cf7ab958054860e43fb7f3063b1af19171095", "license": "apache-2.0", "use": "feasibility test, no training"},
    {"kind": "library", "name": "exllamav3", "source": "https://github.com/turboderp-org/exllamav3", "revision": "v1.6.7",
     "license": "MIT", "use": "inference engine"}]}
(sub / "assets.json").write_text(json.dumps(assets, ensure_ascii=False, indent=1))
(sub / "README.md").write_text("# big-exl3 feasibility test\n\nQwen3.8-27B EXL3 4.0bpw on ExLlamaV3 1.6.7. Not a submission.\n")
EOF
wait $DL_PID; DLRC=$(cat "$W/model_dl.rc" 2>/dev/null || echo 1)
DLSEC=$(cat "$W/model_dl.sec" 2>/dev/null || echo 0)
step model_download "$DLRC" "$DLSEC"
echo "{\"seconds\": $DLSEC, \"bytes\": $(du -sb "$SUB/model" | cut -f1), \"while\": \"image package install ran at the same time\"}" > "$KEEP/model_download.json"
[ "$DLRC" = 0 ] || { tail -5 "$W/model_dl.log"; finish "FAILED model_download"; }
rm -rf "$SUB/model/.cache"
du -sb "$SUB/model" | cut -f1 > "$KEEP/model_bytes.txt"
( cd "$SUB/model" && ls -la ) > "$KEEP/model_files.txt"
python3 - "$SUB/model" > "$KEEP/model_check.json" <<'EOF'
import hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1])
want = {"model-00001-of-00002.safetensors": 8471336006, "model-00002-of-00002.safetensors": 8389473789}
print(json.dumps({n: {"bytes": (d / n).stat().st_size, "ok": (d / n).stat().st_size == s} for n, s in want.items()}))
EOF

# ---- 4. 키트와 같은 오프라인 설치 ------------------------------------------------------------------------
VENV="$W/venv"; rm -rf "$VENV"
t1=$(date +%s)
"$PY312" -m venv --system-site-packages --without-pip "$VENV" && "$PY312" -m pip --python "$VENV/bin/python" install \
  --no-index --find-links "$SUB/wheelhouse" --only-binary=:all: --require-hashes --no-cache-dir -r "$SUB/requirements.lock" \
  > "$W/offline_install.log" 2>&1
rc=$?
INSTALL_SEC=$(since $t1)
echo "$INSTALL_SEC" > "$KEEP/install_sec.txt"; cp "$W/offline_install.log" "$KEEP/"
step offline_install $rc "$INSTALL_SEC"
[ $rc -eq 0 ] || finish "FAILED offline_install"
"$VENV/bin/python" -c 'import exllamav3, torch; print(exllamav3.__file__, torch.__version__)' > "$KEEP/import_check.txt" 2>&1

# ---- 5. 머리줄 점검과 LoRA 점검 (root, 컴파일러 있음, 커널 캐시는 $W/tcache 에 모은다) ------------------------
TC="$W/tcache"; mkdir -p "$TC"
hc() {  # $1 = name, rest = header_check args
  local name="$1"; shift
  local t2; t2=$(date +%s)
  ( cd "$SUB" && TRITON_CACHE_DIR="$TC" TMPDIR="$W/hc_tmp" HOME="$W/hc_tmp" KW_EXL3_TRITON_CACHE_TAR="" \
    "$VENV/bin/python" "$KW_REPO/big/header_check.py" --root "$SUB" --input "$BENCH" --out "$KEEP/$name.json" "$@" ) \
    > "$W/$name.log" 2>&1
  local r=$?
  cp "$W/$name.log" "$KEEP/"; tail -n 2 "$W/$name.log"
  step "$name" $r "$(since $t2)"
}
mkdir -p "$W/hc_tmp"
hc header_check --n 8
"$VENV/bin/python" big/random_lora.py --model "$SUB/model" --out "$W/lora_check" --rank 16 --seed 1 > "$KEEP/lora_check_adapter.json" 2> "$W/lora_check.err"
sed -i 's/"kw_note"/"kw_b_std_note": "x20 for the check", "kw_note"/' "$W/lora_check/adapter_config.json" 2>/dev/null
"$VENV/bin/python" - "$W/lora_check" <<'EOF'
import sys, torch
from safetensors.torch import load_file, save_file
p = sys.argv[1] + "/adapter_model.safetensors"
t = load_file(p)
save_file({k: (v.float() * 20).to(v.dtype) if ".lora_B." in k else v for k, v in t.items()}, p)
EOF
hc lora_check_default --n 4 --adapter "$W/lora_check"
hc lora_check_safe --n 4 --adapter "$W/lora_check" --safe
"$VENV/bin/python" big/random_lora.py --model "$SUB/model" --out "$SUB/adapter_r16" --rank 16 --seed 0 > "$KEEP/adapter_r16.json" 2> "$W/adapter_r16.err"
step random_lora $? 0

# ---- 6/7. 샌드박스 실행 --------------------------------------------------------------------------------------
id -u 10001 >/dev/null 2>&1 || useradd -u 10001 -M -s /usr/sbin/nologin runner 2>/dev/null
mkdir -p "$W/nocc"; chmod 755 /content "$W" "$W/nocc"
SANDBOX="$KW_REPO/kit_local/kit/sandbox_exec.py"
LDP="${LD_LIBRARY_PATH:-/usr/lib64-nvidia}"
run_sub() {  # $1 name, $2 input dir, $3 concurrency, $4 adapter ("" none), $5 strict (1 = no compiler), $6 limit sec
  local name="$1" input="$2" conc="$3" adapter="$4" strict="$5" limit="$6"
  local out="$W/out_$name" scr="$W/scr_$name"
  rm -rf "$out" "$scr"; mkdir -p "$out" "$scr"
  if [ "$strict" = 0 ] && [ -d "$TC" ]; then mkdir -p "$scr/kw_cache/triton" && cp -a "$TC/." "$scr/kw_cache/triton/"; fi
  chown -R 10001:10001 "$out" "$scr"
  python3 - "$SUB/exl3_config.json" "$conc" "$adapter" <<'EOF'
import json, sys
json.dump({"model_dir": "model", "adapter_dir": sys.argv[3], "concurrency": int(sys.argv[2]),
           "triton_cache_tar": "triton_cache.tar", "lora_safe": True}, open(sys.argv[1], "w"), indent=1)
EOF
  chmod -R a+rX "$SUB"; chmod -R a-w "$SUB"
  local path="/usr/local/bin:/usr/bin:/bin"; [ "$strict" = 1 ] && path="$W/nocc"
  say "실행 $name: 사진 $(grep -c . "$input/manifest.jsonl")장, 동시 $conc, 어댑터 ${adapter:-없음}, 컴파일러 $([ "$strict" = 1 ] && echo 없음 || echo 있음)"
  smi_start "$W/smi_$name.csv"
  local t2; t2=$(date +%s)
  ( cd "$SUB" && /usr/bin/setpriv --reuid=10001 --regid=10001 --clear-groups /usr/bin/env -i PATH="$path" HOME="$scr" TMPDIR="$scr" \
      LANG=C.UTF-8 LD_LIBRARY_PATH="$LDP" KWATER_SEED=42 PYTHONHASHSEED=42 KW_DEBUG_DIR="$scr/debug" \
      /usr/bin/timeout -s KILL "$limit" "$PY312" -I "$SANDBOX" --mode seccomp --cpus 0-5 -- \
      "$VENV/bin/python" main.py --input-dir "$input" --output-dir "$out" ) > "$W/run_$name.log" 2>&1
  local r=$?
  local sec; sec=$(since $t2)
  smi_stop
  chmod -R u+w "$SUB"
  local k="$KEEP/run_$name"; mkdir -p "$k"
  cp "$W/run_$name.log" "$W/smi_$name.csv" "$k/" 2>/dev/null
  cp "$scr/exl3_stats.json" "$k/" 2>/dev/null; cp "$out/submission.jsonl" "$k/" 2>/dev/null
  cp "$scr/debug/raw.jsonl" "$k/raw.jsonl" 2>/dev/null
  "$PY312" -I "$KW_REPO/kit_local/kit/check_output.py" "$input" "$out" > "$k/check_output.txt" 2>&1
  if [ -f "$input/truth.jsonl" ] && [ -f "$out/submission.jsonl" ]; then
    python3 -m kw.scoring --pred "$out/submission.jsonl" --truth "$input/truth.jsonl" --idmap "$KW_DATA_DIR/val/idmap.csv" \
      --json "$k/score.json" > "$k/score.txt" 2>&1
  fi
  local peak; peak=$(sort -n "$W/smi_$name.csv" 2>/dev/null | tail -1)
  echo "{\"name\": \"$name\", \"rc\": $r, \"run_sec\": $sec, \"install_sec\": $INSTALL_SEC, \"smi_peak_mib\": ${peak:-null}, \"concurrency\": $conc, \"adapter\": \"$adapter\", \"strict\": $strict}" > "$k/run.json"
  if [ "$strict" = 0 ]; then mkdir -p "$TC" && cp -a "$scr/kw_cache/triton/." "$TC/" 2>/dev/null; fi
  say "  $name: 종료 코드 $r · ${sec}초 · nvidia-smi 최대 ${peak:-?}MiB · $(grep -E '유효 결과' "$k/check_output.txt" | head -1)"
  grep -aE "생성 중단|실패|Traceback|Error|EACCES|Permission|network use" "$W/run_$name.log" | head -5
  step "run_$name" $r "$sec"
}
rm -f "$SUB/triton_cache.tar"
run_sub warm16 "$WARM" 16 "" 0 1200
run_sub warmlora "$WARM" 16 adapter_r16 0 1200
( cd "$TC" && tar -cf "$SUB/triton_cache.tar" . ) && ls -la "$SUB/triton_cache.tar" > "$KEEP/triton_cache_tar.txt"
tar -tf "$SUB/triton_cache.tar" | grep -c -v '/$' >> "$KEEP/triton_cache_tar.txt"
run_sub b8 "$BENCH" 8 "" 1 1800
run_sub b16 "$BENCH" 16 "" 1 1800
LCONC=16; grep -q '"rc": 0' "$KEEP/run_b16/run.json" 2>/dev/null || LCONC=8
run_sub lora "$BENCH" "$LCONC" adapter_r16 1 1800

# ---- 8. 요약 ---------------------------------------------------------------------------------------------
du -sb "$SUB" | cut -f1 > "$KEEP/submission_bytes.txt"
du -sb "$SUB/wheelhouse" "$SUB/model" "$SUB/triton_cache.tar" "$SUB/adapter_r16" >> "$KEEP/submission_bytes.txt" 2>/dev/null
python3 - "$KEEP" <<'EOF'
import json, sys
from pathlib import Path
keep = Path(sys.argv[1])
def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None
out = {"gpu": (keep / "gpu.txt").read_text().strip() if (keep / "gpu.txt").exists() else None,
       "versions": (keep / "versions.txt").read_text().strip() if (keep / "versions.txt").exists() else None,
       "install_sec": load(keep / "install_sec.txt"), "wheelhouse": load(keep / "wheelhouse.json"),
       "header_check": {k: v for k, v in (load(keep / "header_check.json") or {}).items() if k != "photos"},
       "lora_check_default": {k: v for k, v in (load(keep / "lora_check_default.json") or {}).items() if k != "photos"},
       "lora_check_safe": {k: v for k, v in (load(keep / "lora_check_safe.json") or {}).items() if k != "photos"},
       "runs": {}}
for d in sorted(keep.glob("run_*")):
    r = load(d / "run.json") or {}
    s = load(d / "exl3_stats.json") or {}
    r["stats"] = {k: v for k, v in s.items() if k != "calls"}
    r["calls"] = s.get("calls")
    r["check_output"] = (d / "check_output.txt").read_text()[-600:] if (d / "check_output.txt").exists() else None
    r["score"] = load(d / "score.json")
    out["runs"][d.name] = r
(keep / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("summary written")
EOF
finish "OK"
