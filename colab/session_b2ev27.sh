#!/usr/bin/env bash
# GPU 한 세션(Colab L4), 브랜치 big-exl3. autopilot 의 session:b2ev27 작업이 부른다. 학습 없음, 채점 이미지 필요 없음.
# 본인 승인 11/30 20:2x (이 세션 질문 "준비되면 바로 시작": Colab L4 런타임 하나, 약 3.5단위, 상한 4단위, 맥 스텁 시험 뒤).
# 근거: docs/27B_A4_실행기.md (oof_evidence), docs/27B_phase0.md 0-3·0-4 (묶음 2). 순서는 기다리는 쪽이 많은 것부터.
#
#   bash colab/session_b2ev27.sh            분리 프로세스로 띄운다
#   bash colab/session_b2ev27.sh status     진행 상황
#
# 하는 일 (단계마다 steps.jsonl, 결과는 Drive kwater/big/sessions/b2ev27/)
#  1. 파이썬 3.12 + 키트 README 8절 패키지, 동시에 EXL3 4.00bpw 받기 (det27 과 같음)
#  2. 사진: Drive ZIP 을 VM 에 풀고 kw.evalinput build (fold 폴더, bench200). 사진·라벨은 VM 밖으로 내보내지 않는다
#  3. 제출 폴더 조립(전체 학습 어댑터, 배포 임계값, P1 커널 선택 파일, hgemm 0 = v2_det 와 같은 구성)과 오프라인 설치
#  4. EV: fold k = 0, 1, 2 전체 답(600 토큰, 머리줄 배포 임계값으로 강제, P1, hgemm 0), fold 어댑터 k.
#     fold 마다 big/oof_agree27.py 로 지난 머리줄 OOF 와 견줘 멈춤 규칙(평균 |ΔP| > 0.05 또는 뒤집힌 칸 > 10%)에 걸리면
#     남은 fold 는 건너뛰고 묶음 2 로 간다. 어댑터 자체는 sha256 고정값과 kw_train_meta 의 holdout 검사로 확인된다
#  5. 0-4: big/adapter_switch27.py, X = fold 0 어댑터, Y = 전체 학습 어댑터, bench200 앞 32장. fresh1, fresh2, sw0, sw1, sw2
#  6. 0-3: big/vendor/exl3_recompile_1_6_7.py -eb 8 → E8 = 그 판 + fold 0 어댑터, fold 0 348장 머리줄만, 강제 없음, P1, hgemm 0
# Drive 로 가는 것: 모델 출력(raw.jsonl, y.jsonl 등), 요약·통계·로그. 판정(loss, AP)은 맥에서 big/judge27.py 로 한다.
#
# Drive 입력: kwater/big/b2ev27/ f0.tar f1.tar f2.tar (각 NAME.part000... 과 NAME.sha256), thresholds.json, tune_P1.bin,
#   oof_hdr_f0.jsonl oof_hdr_f1.jsonl oof_hdr_f2.jsonl (dist/oof27/oof_raw/f*/hdr/raw.jsonl);
#   kwater/big/det27/ adapter.tar (전체 학습 어댑터, 배포와 같은 2a5f69ed), triton_cache.tar (det27 과 같은 것)
set -uo pipefail

TAG=b2ev27
MODE="${1:-start}"
KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export KW_RAW_DIR="${KW_RAW_DIR:-/content}" KW_DATA_DIR="${KW_DATA_DIR:-/content/kw_data}"
KW_RUNS="${KW_RUNS:-/content/runs}"
KW_PERSIST="${KW_PERSIST:-/content/drive/MyDrive/kwater/big}"
export KW_PERSIST KW_RUNS
LOG="$KW_RUNS/session_$TAG.log"
PID_FILE="$KW_RUNS/session_$TAG.pid"
KEEP="$KW_PERSIST/sessions/$TAG"
IN="$KW_PERSIST/b2ev27"
DET_IN="$KW_PERSIST/det27"
W="${KW_B2EV_WORK:-/content/b2ev27}"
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
finish() {  # keeps the VM-only logs (setup, runs) on Drive, so a failure can be read without another runtime
  say "세션 끝: $1"; mkdir -p "$KEEP/logs"; cp "$W"/*.log "$W"/*.err "$KEEP/logs/" 2>/dev/null
  echo "$1 $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$KEEP/DONE"; exit 0; }
SESSION_T0=$(date +%s)
BUDGET_MIN="${KW_B2EV_BUDGET_MIN:-98}"     # autopilot AP_MAX_HOURS 1.7 = 102 min from cell 4; keep a few minutes spare
left_min() { echo $(( BUDGET_MIN - ($(date +%s) - SESSION_T0) / 60 )); }
trap 'smi_stop' EXIT

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$KEEP/gpu.txt" 2>&1
nvidia-smi --query-gpu=name,multiprocessor_count --format=csv,noheader >> "$KEEP/gpu.txt" 2>/dev/null
say "세션 $TAG 시작: $(head -1 "$KEEP/gpu.txt") · 코드 $(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)"
grep -q "L4" "$KEEP/gpu.txt" || finish "FAILED not_L4"
# Inputs: a file, or (the Drive connector takes at most 10 MB per file) its parts NAME.part000... with NAME.sha256
fetch_in() {  # $1 folder, $2 name, $3 expected sha256 or ""
  local src="$1" f="$2" want="$3"
  if [ -f "$src/$f" ]; then cp "$src/$f" "$W/in/$f"
  elif ls "$src/$f".part* > /dev/null 2>&1; then cat $(ls "$src/$f".part* | sort) > "$W/in/$f"
  else finish "FAILED missing_input_$f"; fi
  local got; got=$(sha256sum "$W/in/$f" | cut -d' ' -f1)
  if [ -f "$src/$f.sha256" ] && [ "$got" != "$(cut -d' ' -f1 < "$src/$f.sha256")" ]; then finish "FAILED sha256_$f"; fi
  if [ -n "$want" ] && [ "$got" != "$want" ]; then finish "FAILED sha256_pinned_$f"; fi
  return 0
}
mkdir -p "$W/in"
fetch_in "$IN" f0.tar 81848e1822b217a461aba79e35caec1355a593250bc426fde75eef80eb3c8a91
fetch_in "$IN" f1.tar 13b8a90a304f6db0b8cd6ab27351dabcc6dcebb0cf68bf28a63a74e713b1a00b
fetch_in "$IN" f2.tar a6bf0c71a2179e2c8f45c3e978106c3e14b4c01b180145449cae9eb3bc2fff3a
fetch_in "$IN" thresholds.json 50a0f1a0e1c19cf12963b2b23667c70932317822b06818389422e86702f5e47d
fetch_in "$IN" tune_P1.bin 79d8b851ecdd01d377a695408e066d343b866c0a2e6c4744eefb4300e145ba4a
fetch_in "$IN" oof_hdr_f0.jsonl 047b37c9e804e04396f27b10fd57e1fdc88b85e0b57af24d7844ba4b5f40b709
fetch_in "$IN" oof_hdr_f1.jsonl cc60a91dbbf8d8915a8b0bfa288dc28e7d2c0d7a98004ed449cbbd2656ebf3d5
fetch_in "$IN" oof_hdr_f2.jsonl 2aa504d7e0e54143389ed6d59da4dc2143164451554c71f0fccea8453fbc1b5b
fetch_in "$DET_IN" adapter.tar 2a5f69edf220fba68db952e6fb55a3e2f63b996b01c2315b7a34687f91cd6135
fetch_in "$DET_IN" triton_cache.tar ""
untar() {  # $1 tar, $2 folder name under $W -> prints the adapter folder (the one holding adapter_config.json)
  local dir="${W:?}/${2:?}"
  rm -rf "${dir:?}"; mkdir -p "$dir" && tar -xf "$1" -C "$dir" && dirname "$(find "$dir" -name adapter_config.json | head -1)"
}
AD_ALL=$(untar "$W/in/adapter.tar" adapter_all)
AD_F0=$(untar "$W/in/f0.tar" adapter_f0); AD_F1=$(untar "$W/in/f1.tar" adapter_f1); AD_F2=$(untar "$W/in/f2.tar" adapter_f2)
for d in "$AD_ALL" "$AD_F0" "$AD_F1" "$AD_F2"; do [ -f "$d/adapter_config.json" ] || finish "FAILED adapter_untar"; done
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
rc=0
[ -f /content/kwater-train/train.jsonl ] || unzip -q -n "$DRIVE_ZIP" -d /content || rc=$?
[ -f "$KW_DATA_DIR/val/idmap.csv" ] || python3 -m kw.evalinput build > "$W/evalinput.log" 2>&1 || rc=$?
chmod -R a+rX "$KW_DATA_DIR"
step data $rc "$(since $t1)"
BENCH="$KW_DATA_DIR/val/bench200"
for d in fold0 fold1 fold2 bench200; do [ -f "$KW_DATA_DIR/val/$d/manifest.jsonl" ] || finish "FAILED no_$d"; done

# ---- 3. 제출 폴더 조립(v2_det 구성), 오프라인 설치 ---------------------------------------------------------
t1=$(date +%s)
"$PY312" big/build_wheelhouse.py --out "$W/wh" --cache "$W/wheelcache" > "$KEEP/wheelhouse.json" 2> "$W/wheelhouse.err"
rc=$?; step wheelhouse $rc "$(since $t1)"; [ $rc -eq 0 ] || finish "FAILED wheelhouse"
wait $DL_PID; DLRC=$(cat "$W/model_dl.rc" 2>/dev/null || echo 1)
step model_download "$DLRC" "$(cat "$W/model_dl.sec" 2>/dev/null || echo 0)"
[ "$DLRC" = 0 ] || finish "FAILED model_download"
rm -rf "${MODEL:?}/.cache"
SUB="$W/submission"
t1=$(date +%s)
env -u KW_RAW_DIR -u KW_DATA_DIR "$PY312" -m big.assemble27 --out "$SUB" --model-dir "$MODEL" --adapter-dir "$AD_ALL" --wheel-dir "$W/wh" \
  --triton-cache-tar "$W/in/triton_cache.tar" --thresholds "$W/in/thresholds.json" --tune-cache "$W/in/tune_P1.bin" --hgemm-f16acc 0 \
  --laws /content/kwater-baseline/assets/laws.jsonl --link hard --force > "$KEEP/assemble.json" 2>&1
rc=$?; step assemble $rc "$(since $t1)"; [ $rc -eq 0 ] || finish "FAILED assemble"
VENV="${W:?}/venv"; rm -rf "${VENV:?}"
t1=$(date +%s)
"$PY312" -m venv --system-site-packages --without-pip "$VENV" && "$PY312" -m pip --python "$VENV/bin/python" install \
  --no-index --find-links "$SUB/wheelhouse" --only-binary=:all: --require-hashes --no-cache-dir -r "$SUB/requirements.lock" \
  > "$W/offline_install.log" 2>&1
rc=$?; step offline_install $rc "$(since $t1)"; [ $rc -eq 0 ] || finish "FAILED offline_install"
"$PY312" - "$W/in/thresholds.json" "$W/ev_config.json" <<'EOF'
import json, sys
th = json.load(open(sys.argv[1]))
th = th.get("header_thresholds", th)
json.dump({"header_thresholds": th, "batch_size": 50, "max_new_tokens": 600}, open(sys.argv[2], "w"), indent=1)
EOF

# exl3_val 실행 하나: P1 의 새 사본(실행이 기록을 더해도 다음 실행에 번지지 않게), hgemm 0, 새 HOME/TMPDIR
val_run() {  # $1 name, $2 model dir, $3 adapter dir, $4.. infer_val arguments (after --)
  local name="${1:?}" model="$2" ad="$3"; shift 3
  local out="${W:?}/out_${name}" home="${W:?}/home_${name}"
  rm -rf "${out:?}" "${home:?}"; mkdir -p "$home/tmp" "$home/tune"
  cp "$W/in/tune_P1.bin" "$home/tune/coop_autotune_v1.bin"
  smi_start "$W/smi_$name.csv"
  local t2; t2=$(date +%s)
  ( cd "$KW_REPO" && HOME="$home" TMPDIR="$home/tmp" TRITON_CACHE_DIR="$home/triton" PYTHONHASHSEED=42 KWATER_SEED=42 \
      EXLLAMAV3_TUNE_CACHE="$home/tune/coop_autotune_v1.bin" KW_EXL3_HGEMM_F16ACC=0 \
      "$VENV/bin/python" -m big.exl3_val --exl3-model "$model" --exl3-adapter "$ad" --concurrency 16 \
      --triton-cache-tar "$W/in/triton_cache.tar" -- "$@" --adapter "$ad" --model "$model" --out "$out" ) > "$W/$name.log" 2>&1
  local r=$? sec; sec=$(since $t2); smi_stop
  mkdir -p "$KEEP/$name"
  for f in raw.jsonl run.json summary.json exl3_stats.json; do cp "$out/$f" "$KEEP/$name/" 2>/dev/null; done
  cp "$W/$name.log" "$W/smi_$name.csv" "$KEEP/$name/" 2>/dev/null
  local peak; peak=$(sort -n "$W/smi_$name.csv" 2>/dev/null | tail -1)
  echo "{\"name\": \"$name\", \"rc\": $r, \"seconds\": $sec, \"smi_peak_mib\": ${peak:-null}}" > "$KEEP/$name/run_session.json"
  say "$name: 종료 코드 $r · ${sec}초 · 최대 ${peak:-?}MiB · 줄 $(grep -c . "$out/raw.jsonl" 2>/dev/null || echo 0)"
  step "$name" $r "$sec"
  return $r
}

# ---- 4. EV: 3 fold 전체 답 ---------------------------------------------------------------------------
EV_STATE=OK
for k in 0 1 2; do
  name="ev_f$k"
  if [ -f "$KEEP/$name/agree.json" ] && grep -q '"verdict": "agree"' "$KEEP/$name/agree.json"; then say "$name: 이미 끝남"; continue; fi
  case $k in 0) ad="$AD_F0" ;; 1) ad="$AD_F1" ;; 2) ad="$AD_F2" ;; esac
  val_run "$name" "$MODEL" "$ad" --folds-file splits/folds_v1_k3_seed42.json --fold "$k" --max-new-tokens 600 \
    --batch-size 50 --config "$W/ev_config.json" || { EV_STATE="FAILED_$name"; break; }
  "$VENV/bin/python" big/oof_agree27.py --run "$W/out_$name/raw.jsonl" --ref "$W/in/oof_hdr_f$k.jsonl" \
    --thresholds "$W/in/thresholds.json" --out "$KEEP/$name/agree.json" > "$W/agree_$k.log" 2>&1
  r=$?; say "$name 일치 확인: $(tail -1 "$W/agree_$k.log")"; step "agree_f$k" $r 0
  if [ $r -eq 3 ]; then EV_STATE="STOP_agree_f$k"; break; fi        # the stop rule
  [ $r -eq 0 ] || { EV_STATE="FAILED_agree_tool_f$k"; break; }     # the check itself failed (no agree.json)
done
say "EV: $EV_STATE"

# ---- 5. 0-4: 한 프로세스에서 어댑터 바꾸기 ---------------------------------------------------------------
SW="${W:?}/sw"; mkdir -p "$SW"
sw_run() {  # $1 name, $2.. adapter_switch27 run arguments
  local name="${1:?}"; shift
  local home="${W:?}/home_sw_${name}" out="${SW:?}/${name}"
  rm -rf "${home:?}" "${out:?}"; mkdir -p "$home/tmp"
  local t2; t2=$(date +%s)
  ( cd "$SUB" && HOME="$home" TMPDIR="$home/tmp" PYTHONHASHSEED=42 KWATER_SEED=42 \
      "$VENV/bin/python" "$KW_REPO/big/adapter_switch27.py" run --root "$SUB" "$@" --adapter-y "$AD_ALL" --n 32 \
      --images "$BENCH" --out "$out" ) > "$W/sw_$name.log" 2>&1
  local r=$?; mkdir -p "$KEEP/sw/$name"; cp "$out"/*.json* "$W/sw_$name.log" "$KEEP/sw/$name/" 2>/dev/null
  step "sw_$name" $r "$(since $t2)"
}
SKIPPED=""
if [ "$(left_min)" -lt 20 ]; then say "0-4 건너뜀: 남은 시간 $(left_min)분"; SKIPPED="$SKIPPED sw_time"; else
chmod -R a+rX "$SUB"
# no -I: PYTHONHASHSEED=42 must reach the process, as the kit's harness gives it to main.py (run_x of det27); the
# script puts --root first on sys.path itself, so big.exl3gen and kw.rt come from the assembled folder
sw_run fresh1
sw_run fresh2
sw_run sw0 --adapter-x "$AD_F0" --reset 0
sw_run sw1 --adapter-x "$AD_F0" --reset 1
sw_run sw2 --adapter-x "$AD_F0" --reset 2
"$VENV/bin/python" big/adapter_switch27.py compare "$SW"/fresh1/y.jsonl "$SW"/fresh2/y.jsonl "$SW"/sw0/y.jsonl \
  "$SW"/sw1/y.jsonl "$SW"/sw2/y.jsonl --out "$KEEP/sw/compare.json" > "$W/sw_compare.log" 2>&1
step sw_compare $? 0
fi

# ---- 6. 0-3: 임베딩 8비트 다시 묶기와 E8 ----------------------------------------------------------------
if [ "$(left_min)" -lt 28 ]; then say "0-3 건너뜀: 남은 시간 $(left_min)분"; SKIPPED="$SKIPPED e8_time"; else
EB8="${W:?}/model_eb8"; rm -rf "${EB8:?}"
t1=$(date +%s)
"$VENV/bin/python" big/vendor/exl3_recompile_1_6_7.py -i "$MODEL" -o "$EB8" -eb 8 > "$W/recompile.log" 2>&1
rc=$?; cp "$W/recompile.log" "$KEEP/recompile.log" 2>/dev/null
du -sb "$MODEL" "$EB8" > "$KEEP/eb8_sizes.txt" 2>/dev/null; cp "$EB8/config.json" "$KEEP/eb8_config.json" 2>/dev/null
step recompile $rc "$(since $t1)"
if [ $rc -eq 0 ] && grep -q "Quantized:" "$W/recompile.log"; then       # the table really went to 8 bits
  val_run e8 "$EB8" "$AD_F0" --folds-file splits/folds_v1_k3_seed42.json --fold 0 --max-new-tokens header --batch-size 50
else
  say "E8 건너뜀: recompile 종료 코드 $rc, Quantized 줄 $(grep -c "Quantized:" "$W/recompile.log" 2>/dev/null || echo 0)"; SKIPPED="$SKIPPED e8_recompile"
fi
rm -rf "${EB8:?}"
fi

if [ "$EV_STATE" = OK ] && [ -z "$SKIPPED" ]; then finish "OK"; else finish "PARTIAL ${EV_STATE}${SKIPPED:+ skipped:$SKIPPED}"; fi
