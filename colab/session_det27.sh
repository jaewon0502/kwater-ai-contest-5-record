#!/usr/bin/env bash
# GPU 한 세션(Colab L4): 27B 제출물의 실행 간 차이가 ExLlamaV3 GEMM 커널 자동 선택에서 오는지 확인하고, 고정 파일로
# 두 번 같은 출력이 나오는지 본다. 브랜치 big-exl3. autopilot 의 session:det27 작업이 부른다. 학습 없음.
# 근거와 결과: 02_검증/큰모델_실행가능성.md (결정성). 원인 분석: 11/30 새벽 분석(커널 자동 선택이 프로세스마다 시간 측정,
# 고른 결과는 TMPDIR 아래에 저장되어 실행마다 사라짐; exllamav3_ext/quant/coop_autotune.cu:83-127, exl3_gemm.cu:310-372).
#
#   bash colab/session_det27.sh              분리 프로세스로 띄운다
#   bash colab/session_det27.sh status       진행 상황
#
# Drive 입력 (kwater/big/det27/): adapter.tar (전체 데이터 에폭 3 bf16), thresholds.json, triton_cache.tar (HF 리허설 것)
# 하는 일 (단계마다 steps.jsonl)
#  1. 채점 이미지와 같은 파이썬 3.12 + 키트 README 8절 패키지, 동시에 EXL3 4.00bpw 를 VM 디스크로 받기
#  2. bench200 과 그 밖의 사진 32장(데우기용), 사진은 VM 안에서만
#  3. 제출 폴더를 big/assemble27.py 로 조립(첫 제출물과 같은 구성, 커널 선택 파일 없음), 키트와 같은 오프라인 설치
#  4. W: 데우기(32장, 동시 16, 컴파일러 있음) → Triton 캐시를 이 VM 기준으로 채워 폴더의 triton_cache.tar 로 고정
#  5. E1: big/tune_probe.py 를 새 프로세스로 세 번(P1-P3, 빈 파일에서) + P1 을 씨앗으로 한 번(P4) → 파일 비교
#  6. E2: 실행 A — 파일 없이(지금 제출물과 같은 조건), bench200, 동시 16. 실행이 남긴 선택 파일을 보관
#  7. E3: 실행 D, E — 폴더에 P1 파일을 실어(exl3_config tune_cache), 같은 조건으로 두 번. D == E 이면 해결
#  8. E4: 실행 C — A 가 남긴 파일을 실어 한 번. C == A 이면 A 의 차이도 커널 선택 때문
#  9. 비교(submission 바이트, raw 머리줄 P(Y), 글), 레코드 증가, 요약 → Drive. 사진은 옮기지 않는다
# 모든 실행: uid 10001, 키트 seccomp 샌드박스, 새 HOME=TMPDIR, 읽기 전용 폴더. 컴파일러는 두되(코랩에서는 HF 이미지와
# 캐시 열쇠가 달라 빌드가 생길 수 있음, 11/29 18:30 기록) 실행 사이에 Triton 캐시는 폴더의 고정 tar 만 쓴다.
set -uo pipefail

TAG=det27
MODE="${1:-start}"
KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export KW_RAW_DIR="${KW_RAW_DIR:-/content}" KW_DATA_DIR="${KW_DATA_DIR:-/content/kw_data}"
KW_RUNS="${KW_RUNS:-/content/runs}"
KW_PERSIST="${KW_PERSIST:-/content/drive/MyDrive/kwater/big}"
export KW_PERSIST KW_RUNS
LOG="$KW_RUNS/session_$TAG.log"
PID_FILE="$KW_RUNS/session_$TAG.pid"
KEEP="$KW_PERSIST/sessions/$TAG"
IN="$KW_PERSIST/det27"
W="${KW_DET_WORK:-/content/det27}"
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
        cp "$LOG" "$KEEP/session.log" 2>/dev/null; sync "$KEEP/steps.jsonl" 2>/dev/null; }
since() { echo $(( $(date +%s) - $1 )); }
SMI_PID=""
smi_start() { SMI_PID=""; nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$1" 2>/dev/null & SMI_PID=$!; }
smi_stop() { if [ -n "$SMI_PID" ]; then kill "$SMI_PID" 2>/dev/null; wait "$SMI_PID" 2>/dev/null; fi; SMI_PID=""; }
finish() { say "세션 끝: $1"; echo "$1 $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$KEEP/DONE"; exit 0; }
trap 'smi_stop' EXIT

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$KEEP/gpu.txt" 2>&1
nvidia-smi --query-gpu=name,multiprocessor_count --format=csv,noheader >> "$KEEP/gpu.txt" 2>/dev/null
say "세션 $TAG 시작: $(head -1 "$KEEP/gpu.txt") · 코드 $(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)"
grep -q "L4" "$KEEP/gpu.txt" || finish "FAILED not_L4"
# Inputs: a file, or (the Drive connector takes at most 10 MB per file) its parts NAME.part000... with NAME.sha256
mkdir -p "$W/in"
for f in adapter.tar thresholds.json triton_cache.tar; do
  if [ -f "$IN/$f" ]; then cp "$IN/$f" "$W/in/$f"
  elif ls "$IN/$f".part* > /dev/null 2>&1; then cat $(ls "$IN/$f".part* | sort) > "$W/in/$f"
  else finish "FAILED missing_input_$f"; fi
  if [ -f "$IN/$f.sha256" ]; then
    [ "$(sha256sum "$W/in/$f" | cut -d' ' -f1)" = "$(cut -d' ' -f1 < "$IN/$f.sha256")" ] || finish "FAILED sha256_$f"
  fi
done
step session_start 0 0

# ---- 1. 파이썬 3.12 + 채점 이미지 패키지, 모델 받기(동시) --------------------------------------------
MODEL="$W/model"
t=$(date +%s)
( s0=$(date +%s); env -u HF_HUB_OFFLINE hf download "$MODEL_REPO" --revision "$MODEL_REV" --local-dir "$MODEL" > "$W/model_dl.log" 2>&1
  echo $? > "$W/model_dl.rc"; echo $(( $(date +%s) - s0 )) > "$W/model_dl.sec" ) &
DL_PID=$!
command -v uv >/dev/null 2>&1 || pip install -q uv > "$W/uv_install.log" 2>&1
export UV_PYTHON_INSTALL_DIR=/opt/uvpy
uv python install 3.12 > "$W/py312.log" 2>&1
PY312="$(uv python find --managed-python 3.12 2>/dev/null || uv python find 3.12)"
rm -f "$("$PY312" -c 'import sysconfig;print(sysconfig.get_paths()["stdlib"])')/EXTERNALLY-MANAGED" 2>/dev/null
"$PY312" -m ensurepip > "$W/ensurepip.log" 2>&1 || true
t1=$(date +%s)
uv pip install --python "$PY312" --break-system-packages --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
  -r big/image_requirements.txt > "$W/image_pkgs.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  "$PY312" -m pip install --break-system-packages --no-cache-dir --only-binary=:all: --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu128 -r big/image_requirements.txt >> "$W/image_pkgs.log" 2>&1
  rc=$?
fi
step image_packages $rc "$(since $t1)"
"$PY312" -c 'import sys, torch, triton; print(sys.version.split()[0], torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.get_device_properties(0).multi_processor_count)' > "$KEEP/versions.txt" 2>&1
[ $rc -eq 0 ] || finish "FAILED image_packages"

# ---- 2. 사진 (VM 안에서만) ---------------------------------------------------------------------------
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
EOF
chmod -R a+rX "$KW_DATA_DIR" "$WARM"
step data $? "$(since $t1)"
[ -f "$BENCH/manifest.jsonl" ] || finish "FAILED no_bench200"

# ---- 3. 제출 폴더 조립, 오프라인 설치 -----------------------------------------------------------------
t1=$(date +%s)
"$PY312" big/build_wheelhouse.py --out "$W/wh" --cache "$W/wheelcache" > "$KEEP/wheelhouse.json" 2> "$W/wheelhouse.err"
rc=$?; step wheelhouse $rc "$(since $t1)"; [ $rc -eq 0 ] || finish "FAILED wheelhouse"
wait $DL_PID; DLRC=$(cat "$W/model_dl.rc" 2>/dev/null || echo 1)
step model_download "$DLRC" "$(cat "$W/model_dl.sec" 2>/dev/null || echo 0)"
[ "$DLRC" = 0 ] || finish "FAILED model_download"
rm -rf "$MODEL/.cache"
mkdir -p "$W/adapter_x" && tar -xf "$W/in/adapter.tar" -C "$W/adapter_x"
ADAPTER=$(dirname "$(find "$W/adapter_x" -name adapter_config.json | head -1)")
SUB="$W/submission"
t1=$(date +%s)
# KW_RAW_DIR=/content would make every folder under /content "inside the raw data" for assemble_submission's
# guard (first try 11/30 02:29 KST failed there); rehearse_v1.sh drops both variables the same way.
env -u KW_RAW_DIR -u KW_DATA_DIR "$PY312" -m big.assemble27 --out "$SUB" --model-dir "$MODEL" --adapter-dir "$ADAPTER" --wheel-dir "$W/wh" \
  --triton-cache-tar "$W/in/triton_cache.tar" --thresholds "$W/in/thresholds.json" \
  --laws /content/kwater-baseline/assets/laws.jsonl --link hard --force > "$KEEP/assemble.json" 2>&1
rc=$?; step assemble $rc "$(since $t1)"; [ $rc -eq 0 ] || finish "FAILED assemble"
VENV="$W/venv"; rm -rf "$VENV"
t1=$(date +%s)
"$PY312" -m venv --system-site-packages --without-pip "$VENV" && "$PY312" -m pip --python "$VENV/bin/python" install \
  --no-index --find-links "$SUB/wheelhouse" --only-binary=:all: --require-hashes --no-cache-dir -r "$SUB/requirements.lock" \
  > "$W/offline_install.log" 2>&1
rc=$?; step offline_install $rc "$(since $t1)"; [ $rc -eq 0 ] || finish "FAILED offline_install"

# ---- 실행 도구 ------------------------------------------------------------------------------------------
id -u 10001 >/dev/null 2>&1 || useradd -u 10001 -M -s /usr/sbin/nologin runner 2>/dev/null
chmod 755 /content "$W"
SANDBOX="$KW_REPO/kit_local/kit/sandbox_exec.py"
LDP="${LD_LIBRARY_PATH:-/usr/lib64-nvidia}"
set_tune() {  # $1 = file to ship as the folder's coop_autotune_v1.bin, "" = none
  chmod -R u+w "$SUB"
  rm -f "$SUB/coop_autotune_v1.bin"
  local name=""; if [ -n "$1" ]; then cp "$1" "$SUB/coop_autotune_v1.bin"; name="coop_autotune_v1.bin"; fi
  "$PY312" - "$SUB/exl3_config.json" "$name" <<'EOF'
import json, sys
p, name = sys.argv[1], sys.argv[2]
cfg = json.load(open(p)); cfg["tune_cache"] = name
json.dump(cfg, open(p, "w"), indent=1)
EOF
}
run_x() {  # $1 name, $2 input dir, $3 limit sec; the folder as it is (exl3_config, triton_cache.tar, tune file)
  local name="$1" input="$2" limit="$3"
  local out="$W/out_$name" scr="$W/scr_$name" k="$KEEP/run_$name"
  rm -rf "$out" "$scr"; mkdir -p "$out" "$scr" "$k"; chown -R 10001:10001 "$out" "$scr"
  chmod -R a+rX "$SUB"; chmod -R a-w "$SUB"
  say "실행 $name: 사진 $(grep -c . "$input/manifest.jsonl")장, 커널 선택 파일 $(grep -o '"tune_cache": "[^"]*"' "$SUB/exl3_config.json")"
  smi_start "$W/smi_$name.csv"
  local t2; t2=$(date +%s)
  ( cd "$SUB" && /usr/bin/setpriv --reuid=10001 --regid=10001 --clear-groups /usr/bin/env -i PATH="/usr/local/bin:/usr/bin:/bin" \
      HOME="$scr" TMPDIR="$scr" LANG=C.UTF-8 LD_LIBRARY_PATH="$LDP" KWATER_SEED=42 PYTHONHASHSEED=42 KW_DEBUG_DIR="$scr/debug" \
      /usr/bin/timeout -s KILL "$limit" "$PY312" -I "$SANDBOX" --mode seccomp --cpus 0-5 -- \
      "$VENV/bin/python" main.py --input-dir "$input" --output-dir "$out" ) > "$W/run_$name.log" 2>&1
  local r=$? sec; sec=$(since $t2); smi_stop
  chmod -R u+w "$SUB"
  cp "$W/run_$name.log" "$W/smi_$name.csv" "$k/" 2>/dev/null
  cp "$scr/exl3_stats.json" "$k/" 2>/dev/null; cp "$out/submission.jsonl" "$k/" 2>/dev/null
  cp "$scr/debug/raw.jsonl" "$k/raw.jsonl" 2>/dev/null
  local used; used=$(find "$scr/kw_cache" -name coop_autotune_v1.bin 2>/dev/null | head -1)
  [ -n "$used" ] && cp "$used" "$k/coop_autotune_v1.bin"
  "$PY312" -I "$KW_REPO/kit_local/kit/check_output.py" "$input" "$out" > "$k/check_output.txt" 2>&1
  local peak; peak=$(sort -n "$W/smi_$name.csv" 2>/dev/null | tail -1)
  echo "{\"name\": \"$name\", \"rc\": $r, \"run_sec\": $sec, \"smi_peak_mib\": ${peak:-null}}" > "$k/run.json"
  say "  $name: 종료 코드 $r · ${sec}초 · 최대 ${peak:-?}MiB · $(grep -E '유효 결과' "$k/check_output.txt" | head -1) · $(grep -o '커널 선택 [0-9]*건' "$W/run_$name.log" | tail -1)"
  step "run_$name" $r "$sec"
}

# ---- 4. W: Triton 캐시를 이 VM 기준으로 채워 고정 ---------------------------------------------------------
set_tune ""
run_x warm "$WARM" 1200
WARM_CACHE=$(find "$W/scr_warm/kw_cache" -maxdepth 1 -type d -name triton | head -1)
if [ -n "$WARM_CACHE" ]; then
  chmod -R u+w "$SUB"; ( cd "$WARM_CACHE" && tar -cf "$SUB/triton_cache.tar" . ); cp "$SUB/triton_cache.tar" "$KEEP/triton_cache_colab.tar"
fi
step freeze_triton $? 0

# ---- 5. E1: 모양 데우기 세 번 + 씨앗 한 번 ----------------------------------------------------------------
probe() {  # $1 name, $2 seed file or ""
  local t2; t2=$(date +%s); mkdir -p "$W/tune/$1"
  ( cd "$SUB" && TMPDIR="$W/tune/$1" HOME="$W/tune/$1" TRITON_CACHE_DIR="$W/tune/$1/triton" \
      "$VENV/bin/python" "$KW_REPO/big/tune_probe.py" --root "$SUB" --out "$W/tune/$1" ${2:+--seed "$2"} ) > "$W/probe_$1.log" 2>&1
  local r=$?; cp "$W/probe_$1.log" "$W/tune/$1/probe.json" "$KEEP/" 2>/dev/null
  cp "$W/tune/$1/probe.json" "$KEEP/probe_$1.json" 2>/dev/null; cp "$W/tune/$1/coop_autotune_v1.bin" "$KEEP/tune_$1.bin" 2>/dev/null
  step "probe_$1" $r "$(since $t2)"
}
probe P1 ""; probe P2 ""; probe P3 ""; probe P4 "$W/tune/P1/coop_autotune_v1.bin"
"$PY312" big/tune_diff.py "$W/tune/P1/coop_autotune_v1.bin" "$W/tune/P2/coop_autotune_v1.bin" "$W/tune/P3/coop_autotune_v1.bin" \
  > "$KEEP/tune_diff_P.txt" 2>&1
[ -f "$W/tune/P1/coop_autotune_v1.bin" ] || finish "FAILED no_probe_file"

# ---- 6-8. 실행 A(파일 없음), D·E(P1 파일), C(A 의 파일) -----------------------------------------------------
set_tune "";                               run_x A "$BENCH" 1800
set_tune "$W/tune/P1/coop_autotune_v1.bin"; run_x D "$BENCH" 1800
set_tune "$W/tune/P1/coop_autotune_v1.bin"; run_x E "$BENCH" 1800
if [ -f "$KEEP/run_A/coop_autotune_v1.bin" ]; then set_tune "$KEEP/run_A/coop_autotune_v1.bin"; run_x C "$BENCH" 1800; fi
"$PY312" big/tune_diff.py "$W/tune/P1/coop_autotune_v1.bin" "$KEEP/run_A/coop_autotune_v1.bin" > "$KEEP/tune_diff_P1_A.txt" 2>&1

# ---- 9. 비교와 요약 ----------------------------------------------------------------------------------------
"$PY312" - "$KEEP" <<'EOF'
import json, sys
from pathlib import Path
keep = Path(sys.argv[1])
def lines(name, f):
    p = keep / f"run_{name}" / f
    return {json.loads(l)["image_id"]: l for l in p.read_text().splitlines() if l.strip()} if p.is_file() else None
def compare(a, b):
    sa, sb = lines(a, "submission.jsonl"), lines(b, "submission.jsonl")
    ra, rb = lines(a, "raw.jsonl"), lines(b, "raw.jsonl")
    if not (sa and sb and ra and rb):
        return {"missing": True}
    pa = {i: json.loads(v).get("header_probs") for i, v in ra.items()}
    pb = {i: json.loads(v).get("header_probs") for i, v in rb.items()}
    ta = {i: json.loads(v).get("text") for i, v in ra.items()}
    tb = {i: json.loads(v).get("text") for i, v in rb.items()}
    same_file = (keep / f"run_{a}" / "submission.jsonl").read_bytes() == (keep / f"run_{b}" / "submission.jsonl").read_bytes()
    return {"submission_bytes_identical": same_file, "lines_differ": sum(sa[i] != sb.get(i) for i in sa),
            "header_cells_differ": sum(1 for i in pa for c in (pa[i] or {}) if (pb.get(i) or {}).get(c) != pa[i][c]),
            "texts_differ": sum(ta[i] != tb.get(i) for i in ta)}
def stats(name):
    p = keep / f"run_{name}" / "exl3_stats.json"
    s = json.loads(p.read_text()) if p.is_file() else {}
    return {"tune_cache": s.get("tune_cache"), "triton_launcher_builds": len(s.get("triton_launcher_builds", [])),
            "triton_files": [s.get("triton_cache_files_at_start"), s.get("triton_cache_files_now")]}
out = {"pairs": {"D_vs_E": compare("D", "E"), "A_vs_C": compare("A", "C"), "A_vs_D": compare("A", "D")},
       "runs": {n: {**json.loads((keep / f"run_{n}" / "run.json").read_text()), **stats(n)}
                for n in ("warm", "A", "D", "E", "C") if (keep / f"run_{n}" / "run.json").is_file()},
       "probes": {n: json.loads((keep / f"probe_{n}.json").read_text()) for n in ("P1", "P2", "P3", "P4") if (keep / f"probe_{n}.json").is_file()}}
(keep / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out["pairs"], ensure_ascii=False))
EOF
finish "OK"
