#!/usr/bin/env bash
# GPU 한 세션(Colab L4): B200 J 조합 제출 폴더의 리허설. 브랜치 big-p10. autopilot 의 session:p10j 작업이 부른다. 학습 없음.
# 조합(02_검증/B200_결과분석_20261206): 생성 어댑터 J(j_all e3) + 머리줄 멤버 noext(noext_all e3, 1024) + kNN 0.3,
# knobs_J.json, 문장 모드 caselib2_refs(사례집 v2.4), MTP 머리를 뺀 EXL3 4.00bpw.
#
#   bash colab/session_p10j.sh              분리 프로세스로 띄운다
#   bash colab/session_p10j.sh status       진행 상황
#
# Drive 입력 (kwater/big/p10j/, 맥에서 올림): j_adapter.tar, noext_adapter.tar (각 epoch-3-bf16 폴더), knn_corpus.tar
#   (corpus.npz, corpus.npz.sha256.json), knobs_J.json, thresholds_single_J.json, triton_cache.tar·coop_autotune_v1.bin
#   (제출본 casebook24 의 것), expect.json (맥 폴더의 파일별 sha256, MTP 뺀 조각과 SigLIP2 탑의 sha256), SHA256SUMS
# 큰 파일은 Colab 이 Hub 에서 받는다: EXL3 모델(rev 113cf7ab), google/siglip2-so400m-patch16-512(rev ceea1cba).
# 하는 일 (단계마다 steps.jsonl)
#  1. 입력 sha256 확인, 모델·SigLIP2 내려받기(동시), 채점 이미지와 같은 파이썬 3.12 + 패키지
#  2. bench200, 데우기 32장, 300장(bench200 + 100장). 사진은 VM 안에서만
#  3. MTP 빼기(tools/strip_mtp27.py)와 SigLIP2 탑 만들기(tools/export_siglip_vision.py), 맥과 sha256 대조
#  4. 제출 폴더 조립(맥과 같은 명령), 맥 폴더와 파일별 sha256 대조, 키트와 같은 오프라인 설치
#  5. warm: 데우기 32장(컴파일러 있음). 실린 Triton 캐시에 없던 파일을 세고, 이 VM 의 캐시를 폴더에 고정
#  6. strict1, strict2: bench200 두 번(새 프로세스, uid 10001, seccomp, 새 HOME=TMPDIR, 읽기 전용 폴더, 상한 1800초)
#  7. p300: 300장 한 번(상한 3600초, P300=0 이면 건너뜀)
#     STRICT2=0 이면 strict2 를 건너뛴다. P10J_GPU(정규식, 기본 L4)에 맞는 GPU 에서만 돈다. Colab 에 L4 가 없을 때
#     P10J_GPU='L4|A100' 으로 A100 에서 돌리면 동작 확인용이다: 실린 Triton 캐시·GEMM 선택 기록이 L4 것이라 다시
#     컴파일하고 다시 재므로, 시간·새 커널·결정성은 L4 판정이 아니다(summary.json 의 pass 는 null, on_l4 false).
#  8. 비교(바이트, 머리줄 P(Y), 합산 확률, 글), 판정 방식(blend / single) 집계, 요약 → Drive. 사진은 옮기지 않는다
# 기준(docs/27B_p10_실행기.md): 설치 + 실행 1,560초 이하, GPU 메모리 21,504MiB 이하, 두 번 같은 출력.
# 채점 이미지가 아니라 Colab 이라 시간·캐시는 근사다(CPU, 드라이버, Triton 캐시 열쇠가 다를 수 있음).
set -uo pipefail

TAG=p10j
MODE="${1:-start}"
KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export KW_RAW_DIR="${KW_RAW_DIR:-/content}" KW_DATA_DIR="${KW_DATA_DIR:-/content/kw_data}"
KW_RUNS="${KW_RUNS:-/content/runs}"
KW_PERSIST="${KW_PERSIST:-/content/drive/MyDrive/kwater/big}"
export KW_PERSIST KW_RUNS
LOG="$KW_RUNS/session_$TAG.log"
PID_FILE="$KW_RUNS/session_$TAG.pid"
KEEP="$KW_PERSIST/sessions/$TAG"
IN="$KW_PERSIST/$TAG"
W="${KW_P10J_WORK:-/content/p10j}"
MODEL_REPO=turboderp/Qwen3.8-27B-exl3
MODEL_REV=113cf7ab958054860e43fb7f3063b1af19171095      # branch 4.00bpw
SIGLIP_REPO=google/siglip2-so400m-patch16-512
SIGLIP_REV=ceea1cba8130d8271436da4828633198c176a775
DRIVE_ZIP="${KW_DRIVE_ZIP:-/content/drive/MyDrive/kwater/kwater_upload.zip}"
P300="${P300:-1}"
STRICT2="${STRICT2:-1}"
P10J_GPU="${P10J_GPU:-L4}"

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
finish() { say "세션 끝: $1"; cp "$LOG" "$KEEP/session.log" 2>/dev/null; echo "$1 $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$KEEP/DONE"; exit 0; }
# Heartbeat: autopilot treats a session log that stops growing for AP_HANG_MIN as hung, and a run of 300 photos
# writes nothing here for up to an hour. Each run has its own KILL timeout, and AP_MAX_HOURS caps the session.
( while sleep 300; do say "진행 중"; done ) & HB_PID=$!
trap 'smi_stop; kill $HB_PID 2>/dev/null' EXIT

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$KEEP/gpu.txt" 2>&1
nvidia-smi --query-gpu=name,multiprocessor_count --format=csv,noheader >> "$KEEP/gpu.txt" 2>/dev/null
say "세션 $TAG 시작: $(head -1 "$KEEP/gpu.txt") · 코드 $(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)"
head -1 "$KEEP/gpu.txt" | grep -qE "$P10J_GPU" || finish "FAILED gpu_not_allowed"

# ---- 1. 입력, 내려받기, 파이썬 ------------------------------------------------------------------------------
mkdir -p "$W/in"
cp "$IN"/* "$W/in/" 2>/dev/null
( cd "$W/in" && sha256sum -c SHA256SUMS ) > "$KEEP/inputs_sha256.txt" 2>&1 || finish "FAILED inputs_sha256"
for f in j_adapter.tar noext_adapter.tar knn_corpus.tar knobs_J.json thresholds_single_J.json triton_cache.tar \
         coop_autotune_v1.bin expect.json; do
  [ -f "$W/in/$f" ] || finish "FAILED missing_input_$f"
done
step inputs 0 0
MODEL="$W/model"; SIGSRC="$W/siglip_src"
( s0=$(date +%s); env -u HF_HUB_OFFLINE hf download "$MODEL_REPO" --revision "$MODEL_REV" --local-dir "$MODEL" > "$W/model_dl.log" 2>&1
  r1=$?; env -u HF_HUB_OFFLINE hf download "$SIGLIP_REPO" model.safetensors config.json --revision "$SIGLIP_REV" \
    --local-dir "$SIGSRC" > "$W/siglip_dl.log" 2>&1
  r2=$?; echo $(( r1 + r2 )) > "$W/model_dl.rc"; echo $(( $(date +%s) - s0 )) > "$W/model_dl.sec" ) &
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
"$PY312" -c 'import sys, torch, triton, transformers; print(sys.version.split()[0], torch.__version__, torch.version.cuda, triton.__version__, transformers.__version__, torch.cuda.get_device_properties(0).multi_processor_count)' > "$KEEP/versions.txt" 2>&1
[ $rc -eq 0 ] || finish "FAILED image_packages"

# ---- 2. 사진 (VM 안에서만) ---------------------------------------------------------------------------
t1=$(date +%s)
[ -f /content/kwater-train/train.jsonl ] || unzip -q -n "$DRIVE_ZIP" -d /content
[ -f "$KW_DATA_DIR/val/bench200/manifest.jsonl" ] || python3 -m kw.evalinput build > "$W/evalinput.log" 2>&1
BENCH="$KW_DATA_DIR/val/bench200"; WARM="$W/warm_in"; P3="$W/p300_in"
python3 - "$KW_DATA_DIR/val" "$WARM" "$P3" <<'EOF'
import json, shutil, sys
from pathlib import Path
val, warm, p300 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
bench = [json.loads(l)["image_id"] for l in (val / "bench200" / "manifest.jsonl").read_text().splitlines() if l.strip()]
others = sorted({json.loads(l)["image_id"] for f in sorted(val.glob("fold*"))
                 for l in (f / "manifest.jsonl").read_text().splitlines() if l.strip()} - set(bench))
def src(i):
    return next(f / "images" / f"{i}.jpg" for f in sorted(val.glob("fold*")) if (f / "images" / f"{i}.jpg").is_file())
def put(out, ids, truth=None):
    (out / "images").mkdir(parents=True, exist_ok=True)
    for i in ids:
        p = val / "bench200" / "images" / f"{i}.jpg"
        shutil.copyfile(p if p.is_file() else src(i), out / "images" / f"{i}.jpg")
    (out / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids))
    if truth:
        rows = {json.loads(l)["image_id"]: l for l in (val / "all" / "truth.jsonl").read_text().splitlines() if l.strip()}
        (out / "truth.jsonl").write_text("".join(rows[i] + "\n" for i in ids if i in rows))
put(warm, others[:32])
put(p300, bench + others[32:132], truth=True)
EOF
chmod -R a+rX "$KW_DATA_DIR" "$WARM" "$P3"
step data $? "$(since $t1)"
[ -f "$BENCH/manifest.jsonl" ] || finish "FAILED no_bench200"

# ---- 3. 휠, 모델(MTP 빼기), SigLIP2 탑 -------------------------------------------------------------------------
t1=$(date +%s)
"$PY312" big/build_wheelhouse.py --out "$W/wh" --cache "$W/wheelcache" > "$KEEP/wheelhouse.json" 2> "$W/wheelhouse.err"
rc=$?; step wheelhouse $rc "$(since $t1)"; [ $rc -eq 0 ] || finish "FAILED wheelhouse"
wait $DL_PID; DLRC=$(cat "$W/model_dl.rc" 2>/dev/null || echo 1)
step model_download "$DLRC" "$(cat "$W/model_dl.sec" 2>/dev/null || echo 0)"
[ "$DLRC" = 0 ] || finish "FAILED model_download"
rm -rf "$MODEL/.cache" "$SIGSRC/.cache"
t1=$(date +%s)
"$PY312" tools/strip_mtp27.py --model "$MODEL" --out "$W/model_nomtp" --link > "$KEEP/strip_mtp.txt" 2>&1
rc=$?; step strip_mtp $rc "$(since $t1)"; [ $rc -eq 0 ] || finish "FAILED strip_mtp"
cp "$W/model_nomtp.strip_report.json" "$KEEP/" 2>/dev/null
mkdir -p "$W/knn"; t1=$(date +%s)
"$PY312" tools/export_siglip_vision.py --src "$SIGSRC" --out "$W/knn/siglip2" > "$KEEP/export_siglip.txt" 2>&1
rc=$?; step export_siglip $rc "$(since $t1)"; [ $rc -eq 0 ] || finish "FAILED export_siglip"
tar -xf "$W/in/knn_corpus.tar" -C "$W/knn"
"$PY312" - "$W" <<'EOF' > "$KEEP/parts_check.json"; rc=$?
import hashlib, json, sys
from pathlib import Path
w = Path(sys.argv[1]); exp = json.loads((w / "in" / "expect.json").read_text())
rep = json.loads((w / "model_nomtp.strip_report.json").read_text())
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
got = {"model_nomtp_shard2": rep["shards"]["model-00002-of-00002.safetensors"]["sha256_after"],
       "siglip2_model": sha(w / "knn" / "siglip2" / "model.safetensors"),
       "siglip2_config": sha(w / "knn" / "siglip2" / "config.json"),
       "corpus": sha(w / "knn" / "corpus.npz")}
res = {k: {"got": v, "expected": exp["parts"].get(k), "same": v == exp["parts"].get(k)} for k, v in got.items()}
print(json.dumps(res, indent=1))
# the model shard and the corpus must be the Mac's; a SigLIP2 export with other bytes is recorded, not fatal
sys.exit(0 if res["model_nomtp_shard2"]["same"] and res["corpus"]["same"] else 1)
EOF
step parts_sha256 $rc 0; [ $rc -eq 0 ] || finish "FAILED parts_sha256"

# ---- 4. 조립, 맥 폴더와 대조, 오프라인 설치 ---------------------------------------------------------------------
for a in j noext; do mkdir -p "$W/${a}_x" && tar -xf "$W/in/${a}_adapter.tar" -C "$W/${a}_x"; done
JA=$(dirname "$(find "$W/j_x" -name adapter_config.json | head -1)")
NA=$(dirname "$(find "$W/noext_x" -name adapter_config.json | head -1)")
SUB="$W/submission"; t1=$(date +%s)
# KW_RAW_DIR=/content would make every folder under /content "inside the raw data" for assemble_submission's guard
env -u KW_RAW_DIR -u KW_DATA_DIR "$PY312" -m big.assemble27 --out "$SUB" --model-dir "$W/model_nomtp" --adapter-dir "$JA" \
  --wheel-dir "$W/wh" --triton-cache-tar "$W/in/triton_cache.tar" --thresholds "$W/in/thresholds_single_J.json" \
  --caselib submission_v1t/caselib_v2_4.json --laws /content/kwater-baseline/assets/laws.jsonl \
  --tune-cache "$W/in/coop_autotune_v1.bin" --text-mode caselib2_refs --knobs "$W/in/knobs_J.json" \
  --extra members/noext="$NA" --extra knn/corpus.npz="$W/knn/corpus.npz" \
  --extra knn/corpus.npz.sha256.json="$W/knn/corpus.npz.sha256.json" --extra knn/siglip2="$W/knn/siglip2" \
  --link hard --force > "$KEEP/assemble.json" 2>&1
rc=$?; step assemble $rc "$(since $t1)"; [ $rc -eq 0 ] || finish "FAILED assemble"
"$PY312" - "$SUB" "$W/in/expect.json" <<'EOF' > "$KEEP/folder_compare.json"
import hashlib, json, sys
from pathlib import Path
sub, exp = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())["folder"]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
got = {str(p.relative_to(sub)): sha(p) for p in sorted(sub.rglob("*")) if p.is_file()}
diff = sorted(k for k in set(got) | set(exp) if got.get(k) != exp.get(k))
print(json.dumps({"files": len(got), "expected": len(exp), "differ": diff,
                  "same_except_wheels": all(k.startswith("wheelhouse/") or k == "requirements.lock" or k == "assets.json"
                                            for k in diff)}, ensure_ascii=False, indent=1))
EOF
step folder_compare 0 0
VENV="$W/venv"; rm -rf "$VENV"; t1=$(date +%s)
"$PY312" -m venv --system-site-packages --without-pip "$VENV" && "$PY312" -m pip --python "$VENV/bin/python" install \
  --no-index --find-links "$SUB/wheelhouse" --only-binary=:all: --require-hashes --no-cache-dir -r "$SUB/requirements.lock" \
  > "$W/offline_install.log" 2>&1
rc=$?; INSTALL_SEC=$(since $t1); step offline_install $rc "$INSTALL_SEC"; [ $rc -eq 0 ] || finish "FAILED offline_install"

# ---- 실행 도구 ------------------------------------------------------------------------------------------
id -u 10001 >/dev/null 2>&1 || useradd -u 10001 -M -s /usr/sbin/nologin runner 2>/dev/null
chmod 755 /content "$W"
SANDBOX="$KW_REPO/kit_local/kit/sandbox_exec.py"
LDP="${LD_LIBRARY_PATH:-/usr/lib64-nvidia}"
run_x() {  # $1 name, $2 input dir, $3 limit sec
  local name="$1" input="$2" limit="$3"
  local out="$W/out_$name" scr="$W/scr_$name" k="$KEEP/run_$name"
  rm -rf "$out" "$scr"; mkdir -p "$out" "$scr" "$k"; chown -R 10001:10001 "$out" "$scr"
  chmod -R a+rX "$SUB"; chmod -R a-w "$SUB"
  say "실행 $name: 사진 $(grep -c . "$input/manifest.jsonl")장"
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
  "$PY312" -I "$KW_REPO/kit_local/kit/check_output.py" "$input" "$out" > "$k/check_output.txt" 2>&1
  if [ -f "$input/truth.jsonl" ]; then
    python3 -m kw.scoring --pred "$out/submission.jsonl" --truth "$input/truth.jsonl" --json "$k/score.json" > /dev/null 2>&1
  fi
  local peak; peak=$(sort -n "$W/smi_$name.csv" 2>/dev/null | tail -1)
  echo "{\"name\": \"$name\", \"rc\": $r, \"run_sec\": $sec, \"install_sec\": $INSTALL_SEC, \"e2e_sec\": $((INSTALL_SEC + sec)), \"smi_peak_mib\": ${peak:-null}}" > "$k/run.json"
  say "  $name: 종료 코드 $r · ${sec}초 · 최대 ${peak:-?}MiB · $(grep -E '유효 결과' "$k/check_output.txt" | head -1)"
  step "run_$name" $r "$sec"
}

# ---- 5. warm: 이 VM 의 Triton 캐시를 채워 고정 ---------------------------------------------------------------
tar -tf "$SUB/triton_cache.tar" | sort > "$W/tcache_shipped.txt"
run_x warm "$WARM" 1200
WARM_CACHE=$(find "$W/scr_warm/kw_cache" -maxdepth 1 -type d -name triton | head -1)
if [ -n "$WARM_CACHE" ]; then
  ( cd "$WARM_CACHE" && find . -type f | sort ) > "$W/tcache_warm.txt"
  comm -13 "$W/tcache_shipped.txt" "$W/tcache_warm.txt" > "$KEEP/tcache_new_files.txt"
  chmod -R u+w "$SUB"; ( cd "$WARM_CACHE" && tar -cf "$SUB/triton_cache.tar" . )
fi
step freeze_triton $? 0

# ---- 6-7. strict1, strict2, p300 --------------------------------------------------------------------------
run_x strict1 "$BENCH" 1800
[ "$STRICT2" = 1 ] && run_x strict2 "$BENCH" 1800
[ "$P300" = 1 ] && run_x p300 "$P3" 3600

# ---- 8. 비교와 요약 ----------------------------------------------------------------------------------------
"$PY312" - "$KEEP" <<'EOF'
import collections, json, sys
from pathlib import Path
keep = Path(sys.argv[1])
def rows(name, f):
    p = keep / f"run_{name}" / f
    return {json.loads(l)["image_id"]: json.loads(l) for l in p.read_text().splitlines() if l.strip()} if p.is_file() else None
def compare(a, b):
    ra, rb = rows(a, "raw.jsonl"), rows(b, "raw.jsonl")
    fa, fb = keep / f"run_{a}" / "submission.jsonl", keep / f"run_{b}" / "submission.jsonl"
    if not (ra and rb and fa.is_file() and fb.is_file()):
        return {"missing": True}
    res = {"submission_bytes_identical": fa.read_bytes() == fb.read_bytes(), "only_in_one": len(set(ra) ^ set(rb))}
    for key in ("header_probs", "ensemble_probs", "decision_mode", "text"):
        res[f"{key}_lines_differ"] = sum(ra[i].get(key) != (rb.get(i) or {}).get(key) for i in ra)
    res["pass"] = bool(res["submission_bytes_identical"] and not res["only_in_one"]
                       and not any(v for k, v in res.items() if k.endswith("_lines_differ")))
    return res
def run(name):
    p = keep / f"run_{name}" / "run.json"
    if not p.is_file():
        return None
    r = json.loads(p.read_text())
    s = keep / f"run_{name}" / "exl3_stats.json"
    st = json.loads(s.read_text()) if s.is_file() else {}
    raw = rows(name, "raw.jsonl") or {}
    r["decision_modes"] = dict(collections.Counter(str(v.get("decision_mode")) for v in raw.values()))
    r["blend"] = {k: (st.get("blend") or {}).get(k) for k in ("plan", "photos_blend", "photos_single", "stopped", "calls")}
    r["seconds"] = st.get("seconds"); r["tune_cache"] = st.get("tune_cache")
    r["triton_launcher_builds"] = len(st.get("triton_launcher_builds", []))
    sc = keep / f"run_{name}" / "score.json"
    if sc.is_file():
        r["score"] = json.loads(sc.read_text())
    ck = keep / f"run_{name}" / "check_output.txt"
    r["check_output"] = next((l for l in ck.read_text().splitlines() if "유효 결과" in l), None) if ck.is_file() else None
    return r
runs = {n: run(n) for n in ("warm", "strict1", "strict2", "p300")}
det = compare("strict1", "strict2")
s1, s2 = runs["strict1"], runs["strict2"]
peaks = [x["smi_peak_mib"] for x in (s1, s2) if x and x.get("smi_peak_mib") is not None]
new_tc = (keep / "tcache_new_files.txt").read_text().split() if (keep / "tcache_new_files.txt").is_file() else None
out = {"gate": {"e2e_limit_sec": 1560, "peak_limit_mib": 21504},
       "pass": bool(s1 and s2 and s1["rc"] == 0 and s2["rc"] == 0 and max(s1["e2e_sec"], s2["e2e_sec"]) <= 1560
                    and len(peaks) == 2 and max(peaks) <= 21504 and det.get("pass")),
       "determinism": det, "runs": runs, "peak_mib": max(peaks) if peaks else None,
       "triton_new_files_in_warm": None if new_tc is None else {"n": len(new_tc), "cubin": sum(f.endswith(".cubin") for f in new_tc),
                                                                 "so": sum(f.endswith(".so") for f in new_tc)}}
gpu_lines = (keep / "gpu.txt").read_text().splitlines() if (keep / "gpu.txt").is_file() else []
out["gpu"] = gpu_lines[0] if gpu_lines else None
out["on_l4"] = bool(out["gpu"]) and out["gpu"].split(",")[0].strip() in ("NVIDIA L4", "L4")
if not out["on_l4"]:
    out["pass"] = None
    out["note"] = "L4 가 아님: 동작 확인용. 시간, 새 Triton 파일, GEMM 선택, 두 번 실행의 일치는 L4 판정이 아니다"
(keep / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps({"pass": out["pass"], "gpu": out["gpu"], "determinism": det, "peak_mib": out["peak_mib"]}, ensure_ascii=False))
EOF
finish "OK"
