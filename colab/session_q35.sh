#!/usr/bin/env bash
# GPU 한 세션: Q21 ② Qwen/Qwen3.5-4B 기반 모델 맞비교, fold 0 — 03_계획/모델개선_운영계획.md 5절 Q21, 6절 기반 모델 줄.
# 설정은 colab/v1/q35b.json(이름 q35b; 본선의 q21b 는 8B 세션). autopilot 의 session:q21b 작업이 부른다(분리 프로세스). autopilot 은 KW_* 를 지우고
# /content/kw_env.sh(4.57.1)를 읽힌 뒤 이 스크립트를 띄우므로, 여기서 KW_* 를 다시 정하고 Qwen3.5 환경을 직접 읽는다.
#
#   bash colab/session_q35.sh            분리 프로세스로 띄운다
#   bash colab/session_q35.sh status     진행 상황
#   KW_DETACH=0 bash colab/session_q35.sh  셀에서 바로 돌린다
#
# 하는 일 (사진 없는 결과는 $KW_PERSIST 아래, 마지막에 $KW_PERSIST/sessions/q21b/DONE). 단계마다 종료 코드와 초를
# $KEEP/steps.jsonl 에 남기고, 끝난 단계는 다시 돌리지 않는다(같은 명령을 다시 실행하면 이어 간다).
#  0. colab/setup_env_q35.sh: transformers 5.2.0·peft 0.19.1·fla-core 0.6.0 을 /content/kw_site_q35 에 (torch·triton 은 이미지 것).
#     버전·fla 빠른 경로 여부 → $KEEP/versions.json
#  1. Qwen/Qwen3.5-4B 를 고정 리비전으로 Hub 에서 /content/models/Qwen3.5-4B 로 받는다. 파일별 바이트·sha256 을 Hub LFS 값과
#     대조해 라이선스와 함께 $KEEP/assets.json 에 적는다(이미 받았으면 건너뜀)
#  2. LoRA 대상 점검: 4B config 를 meta 장치에 올려(가중치 없이) 층 종류별 LoRA 모듈 수·학습 파라미터 수 → $KEEP/lora_report.json.
#     선형 어텐션 층에 LoRA 가 빠졌거나 수가 설정의 expect 와 다르면 여기서 멈춘다(학습도 같은 점검을 다시 한다)
#  3. 머리줄 토큰 수(이 토크나이저 기준) → $KEEP/header_length.txt, 생성 프롬프트(enable_thinking=False) → $KEEP/prompt_rendered.txt
#  4. Triton JIT 측정: 빈 TRITON_CACHE_DIR 에서 기반 모델로 사진 한 장 generate 를 [A, A, B, B] → $KEEP/jit_probe.json
#  5. fold 0 학습: 지금 레시피 그대로(bf16 LoRA r16, 프롬프트 v1c_h, 3에폭, 384토큰, 시드 42), 실행 이름 expB_v1h_v1c_f0_q21b35
#  6. 에폭 1·2·3 머리줄만 검증(강제 없음, --max-new-tokens header) → val_e<k>_hdr<N>
#  7. bench200 전체 생성, v1b 임계값으로 머리줄 강제, 배치 4·8 × pool_below 0·8. 실행마다 빈 TRITON_CACHE_DIR(채점 서버의 새
#     /scratch 와 같게)과 nvidia-smi 최대 메모리 → $KEEP/bench/<tag>.json
#  8. 한국어 문장 25장(bench200 중 fold 0 사진, 에폭 3): 한자·되풀이·생각 흔적 자동 집계 → $KEEP/korean_25.json
#  9. 요약 → $KEEP/summary.json, 로그 사본 → $KEEP/session.log
#
# 맥 리허설 전용 (tests/test_session_q35.py): KW_Q35_CFG 로 다른 설정 파일(초소형 모델·합성 사진), KW_Q35_REHEARSAL=1 이면
# 0단계 설치와 1단계 받기를 건너뛰고 추론에 --allow-cpu 를 붙인다. KW_SCRATCH (/content/scratch) 는 Triton 캐시 폴더 자리.
set -uo pipefail

TAG="${KW_Q35_TAG:-q35b}"          # colab/session_big27.sh reuses this script for Qwen3.8-27B (big27)
MODE="${1:-start}"
KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export KW_RAW_DIR="${KW_RAW_DIR:-/content}"
export KW_DATA_DIR="${KW_DATA_DIR:-/content/kw_data}"
KW_RUNS="${KW_RUNS:-/content/runs}"
if [ -z "${KW_PERSIST:-}" ]; then
  if [ -d /content/drive/MyDrive/kwater ]; then KW_PERSIST=/content/drive/MyDrive/kwater/expB; else KW_PERSIST=/content/persist; fi
fi
export KW_PERSIST KW_RUNS
export KW_FMT="${KW_FMT:-v1h_v1c}"
PY="${PY:-python3}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
CFG="${KW_Q35_CFG:-$KW_REPO/colab/v1/$TAG.json}"
LOG="$KW_RUNS/session_$TAG.log"
PID_FILE="$KW_RUNS/session_$TAG.pid"
KEEP="$KW_PERSIST/sessions/$TAG"
Q35_ENV="${KW_ENV_Q35:-/content/kw_env_q35.sh}"
Q35_VERSIONS="${KW_Q35_VERSIONS:-/content/kw_q35_versions.json}"
SCRATCH="${KW_SCRATCH:-/content/scratch}"
REHEARSAL="${KW_Q35_REHEARSAL:-0}"
CPU_ARGS=""; [ "$REHEARSAL" = 1 ] && CPU_ARGS="--allow-cpu"

alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }
case "$MODE" in
  status)
    if alive; then echo "상태: 진행 중 (pid $(cat "$PID_FILE"))"; else echo "상태: 프로세스 없음"; fi
    [ -f "$LOG" ] && grep -aE '^\[[0-9:]+\]' "$LOG" | tail -n 14; [ -f "$KEEP/DONE" ] && cat "$KEEP/DONE"; exit 0 ;;
  start|__body) ;;
  *) echo "모르는 동작: $MODE (start, status)"; exit 2 ;;
esac
[ -f "$CFG" ] || { echo "설정 파일이 없습니다: $CFG"; exit 2; }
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

cd "$KW_REPO"
mkdir -p "$KEEP/bench" "$KEEP/train" "$SCRATCH"; rm -f "$KEEP/DONE"
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
jget() { "$PY" -c 'import json,sys; v=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): v=v[int(k)] if isinstance(v, list) else v[k]
print(v if isinstance(v,str) else json.dumps(v, ensure_ascii=False))' "$CFG" "$1"; }
cget() { "$PY" -c 'import json,sys; v=json.load(open(sys.argv[1]))      # $1 = dotted key, $2 = default when absent
for k in sys.argv[2].split("."):
    v = v.get(k) if isinstance(v, dict) else None
    if v is None: break
print(sys.argv[3] if v is None else (v if isinstance(v, str) else json.dumps(v)))' "$CFG" "$1" "$2"; }
STEPS="$KEEP/steps.jsonl"
SESSION_ID="$(date -u +%Y%m%dT%H%M%SZ)"
step() {  # $1=name $2=rc $3=seconds [$4=extra JSON object members, e.g. "\"peak_mib\": 123"]
  echo "{\"session\": \"$SESSION_ID\", \"step\": \"$1\", \"rc\": $2, \"seconds\": $3${4:+, $4}}" >> "$STEPS"
  say "STEP $1: 종료 코드 $2 · $3초${4:+ · $4}"
}
finish() {  # $1 = DONE text; the summary is written whatever happened
  "$PY" - "$KEEP" "$CFG" "$KW_PERSIST" "$KW_RUNS" <<'EOF' 2>&1 | tail -n 40
import json, statistics, sys
from pathlib import Path
keep, cfg_path, persist, runs = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
def load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
fold = cfg["train"]["fold"]
name = f"expB_v1h_v1c_all_{cfg['train']['kw_tag']}" if str(fold) == "none" else f"expB_v1h_v1c_f{fold}_{cfg['train']['kw_tag']}"
out = {"tag": cfg["tag"], "run_name": name, "model": cfg["model"], "steps": []}
for line in (keep / "steps.jsonl").read_text(encoding="utf-8").splitlines() if (keep / "steps.jsonl").is_file() else []:
    try:
        out["steps"].append(json.loads(line))
    except ValueError:
        pass
versions = load(keep / "versions.json") or {}
out["versions"] = {k: (v.get("version") if isinstance(v, dict) else v) for k, v in (versions.get("packages") or {}).items()}
out["versions"].update({k: versions.get(k) for k in ("python", "cuda", "gpu", "fla_available", "causal_conv1d_available")})
assets = load(keep / "assets.json") or {}
out["assets"] = {k: assets.get(k) for k in ("name", "revision", "license", "size_bytes", "verified_against_hub", "download_seconds")}
lora = load(keep / "lora_report.json") or {}
out["lora"] = {"modules": lora.get("modules"), "trainable_parameters": lora.get("trainable_parameters"),
               "by_layer_type": {t: {k: e[k] for k in ("layers", "layers_with_mixer_lora", "modules")}
                                 for t, e in (lora.get("layer_types") or {}).items()}}
header = keep / "header_length.txt"
out["header_length"] = int(header.read_text().strip()) if header.is_file() and header.read_text().strip().isdigit() else None
out["jit_probe"] = load(keep / "jit_probe.json")
train = load(keep / "train" / "training_summary.json") or {}
timing = (load(keep / "train" / "timing.json") or {}).get("timing") or train.get("timing_last_session") or {}
steps_file = keep / "train" / "steps.jsonl"
first = []
if steps_file.is_file():
    secs = [json.loads(l)["seconds"] for l in steps_file.read_text().splitlines() if l.strip()]
    if len(secs) > 2:
        first = {"first_step_seconds": secs[0], "median_after": statistics.median(secs[1:]),
                 "first_minus_median": round(secs[0] - statistics.median(secs[1:]), 2)}
out["train"] = {"optimizer_steps": train.get("optimizer_steps"), "training_seconds": train.get("training_seconds"),
                "history": train.get("history"), "trainable_parameters": train.get("trainable_parameters"),
                "sec_per_step_mean": timing.get("sec_per_step_mean"), "first_step": first or None,
                "peak_memory_gib": train.get("peak_memory_gib_last_session"), "n_resumes": train.get("n_resumes")}
def infer(out_name):
    s = load(persist / "runs" / name / out_name / "summary.json")
    if not s:
        return None
    sc, t = s["scores"], s["scores"]["timing"]
    row = {k: sc.get(k) for k in ("format_ok", "rule_score", "major8_score", "n_invalid")}
    row.update({k: t.get(k) for k in ("n_photos", "generate_seconds", "seconds_per_photo", "load_seconds", "n_batches",
                                      "n_padded_batches", "new_tokens_mean", "new_tokens_max", "n_hit_cap", "n_with_header_probs")})
    row["max_new_tokens"] = s["config"].get("max_new_tokens")
    return row
n = out["header_length"]
out["validate"] = {f"e{e}": infer(f"val_e{e}_hdr{n}") for e in cfg["validate"]["epochs"]}
out["extra_vals"] = {x["tag"]: infer(f"val_{x['tag']}_hdr{n}")
                     for x in (cfg.get("extra_vals") or [])}
out["bench"] = {}
for run in cfg["bench"]["runs"]:
    row = infer(f"bench200_e{cfg['bench']['epoch']}_{run['tag']}")
    if row is not None:
        row["peak_gpu_mib"] = (load(keep / "bench" / f"{run['tag']}.json") or {}).get("peak_mib")
        row["args"] = run["args"]
    out["bench"][run["tag"]] = row
korean = load(keep / "korean_25.json") or {}
out["korean_25"] = {"n": korean.get("n"), "totals": korean.get("totals"), "totals_all_photos": korean.get("totals_all_photos")}
(keep / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: out[k] for k in ("header_length", "lora", "train", "validate", "extra_vals", "bench", "korean_25")}, ensure_ascii=False))
EOF
  cp "$LOG" "$KEEP/session.log" 2>/dev/null || true
  echo "$1 $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$KEEP/DONE"
  say "끝($1): $KEEP"
}
fail() { say "중단: $2"; finish "FAILED $1"; exit 1; }
persisted() { [ -f "$KW_PERSIST/runs/$1/$2/summary.json" ]; }   # $1 run name, $2 output folder name

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$KEEP/gpu.txt" 2>&1
say "세션 $TAG 시작 ($SESSION_ID): $(cat "$KEEP/gpu.txt") · 코드 $(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)"

# ---- 0. the Qwen3.5 environment -----------------------------------------------------------------------------
if [ "$REHEARSAL" = 1 ]; then
  say "리허설: 설치를 건너뛰고 지금 파이썬($PY)을 씁니다"
else
  t0=$(date +%s)
  bash colab/setup_env_q35.sh 2>&1 | tail -n 40
  RC=${PIPESTATUS[0]}
  step setup_env "$RC" $(( $(date +%s) - t0 ))
  [ "$RC" = 0 ] && [ -f "$Q35_ENV" ] || fail env "colab/setup_env_q35.sh 가 실패했습니다 ($Q35_VERSIONS 참고)"
  # shellcheck disable=SC1090
  . "$Q35_ENV"
  cp "$Q35_VERSIONS" "$KEEP/versions.json" 2>/dev/null || true
fi
"$PY" - "$CFG" <<'EOF' || fail env "설치된 버전이 설정의 expect 와 다릅니다"
import json, sys
import fla, peft, transformers
from kw import qwen35
cfg = json.load(open(sys.argv[1]))
want = cfg["expect"]
got = {"transformers": transformers.__version__, "peft": peft.__version__, "fla_core": getattr(fla, "__version__", "?")}
print("Qwen3.5 환경: " + " · ".join(f"{k} {v}" for k, v in got.items()))
assert all(got[k] == want[k] for k in got), (got, want)
assert (cfg["model"]["repo"], cfg["model"]["revision"]) == (qwen35.REPO_ID, qwen35.REVISION), "q35b.json 과 kw/qwen35.py 의 리비전이 다릅니다"
EOF
MODEL="$(jget model.dir)"

# ---- 1. the model, at the pinned revision --------------------------------------------------------------------
if [ "$REHEARSAL" = 1 ]; then
  say "리허설: 받기를 건너뜁니다 ($MODEL)"
else
  t0=$(date +%s)
  HF_HUB_OFFLINE=0 "$PY" -m kw.qwen35 download --out "$MODEL" --assets "$KEEP/assets.json" 2>&1
  RC=${PIPESTATUS[0]}
  step download "$RC" $(( $(date +%s) - t0 ))
  [ "$RC" = 0 ] || fail download "모델을 받지 못했거나 Hub 값과 다릅니다"
fi

# ---- 2. LoRA targets on the 4B config (meta device, no weights) -----------------------------------------------
t0=$(date +%s)
"$PY" -m kw.qwen35 lora-report --model "$MODEL" --json "$KEEP/lora_report.json" 2>&1
RC=${PIPESTATUS[0]}
step lora_report "$RC" $(( $(date +%s) - t0 ))
[ "$RC" = 0 ] || fail lora "LoRA 가 빠진 층이 있습니다 ($KEEP/lora_report.json)"
"$PY" - "$CFG" "$KEEP/lora_report.json" <<'EOF' || fail lora "LoRA 모듈·파라미터 수가 맥에서 잰 값과 다릅니다"
import json, sys
want, got = json.load(open(sys.argv[1]))["expect"], json.load(open(sys.argv[2]))
print(f"LoRA 점검: 모듈 {got['modules']} (기대 {want['lora_modules']}) · 학습 파라미터 {got['trainable_parameters']:,} (기대 {want['trainable_parameters']:,})")
assert got["modules"] == want["lora_modules"] and got["trainable_parameters"] == want["trainable_parameters"]
EOF

# ---- 3. header length and the rendered prompt --------------------------------------------------------------
t0=$(date +%s)
N="$("$PY" -m kw.qwen35 header-length --model "$MODEL" 2>/dev/null | tail -n 1)"
"$PY" -m kw.qwen35 prompt --model "$MODEL" > "$KEEP/prompt_rendered.txt" 2> "$KEEP/prompt_tokens.txt"
RC=$?
case "$N" in ''|*[!0-9]*) fail header "머리줄 토큰 수를 세지 못했습니다 ($N)" ;; esac
echo "$N" > "$KEEP/header_length.txt"
step header_length "$RC" $(( $(date +%s) - t0 )) "\"header_tokens\": $N"
HDR_TAG="hdr$N"

# ---- 4. Triton JIT on an empty cache (base model, no adapter) -------------------------------------------------
if [ ! -f "$KEEP/jit_probe.json" ] && [ -n "$(jget jit_probe.images)" ]; then      # "" = skip (big27 below 80GB)
  JIT_CACHE="$SCRATCH/triton_jit_probe_$SESSION_ID"; mkdir -p "$JIT_CACHE"
  t0=$(date +%s)
  TRITON_CACHE_DIR="$JIT_CACHE" "$PY" -m kw.qwen35 jit-probe --model "$MODEL" --images "$KW_DATA_DIR/$(jget jit_probe.images)" \
    --max-new-tokens "$(jget jit_probe.max_new_tokens)" --out "$KEEP/jit_probe.json" $CPU_ARGS 2>&1 | tail -n 3
  step jit_probe "${PIPESTATUS[0]}" $(( $(date +%s) - t0 ))
fi

# ---- 5. fold 0 training, the current recipe ---------------------------------------------------------------------
FOLD="$(jget train.fold)"; KTAG="$(jget train.kw_tag)"
NAME="expB_${KW_FMT}_f${FOLD}_${KTAG}"
[ "$FOLD" = none ] && NAME="expB_${KW_FMT}_all_${KTAG}"      # colab/run_expB.sh names a full-data run "all"
RUN="$KW_RUNS/$NAME"; MIRROR="$KW_PERSIST/ckpt/$NAME"
if [ "$(cget train.skip false)" = true ]; then
  say "학습 없음 (설정 train.skip): $NAME 은 결과 폴더 이름으로만 쓴다"
elif [ -f "$RUN/training_summary.json" ] || [ -f "$MIRROR/training_summary.json" ]; then
  say "학습은 이미 끝났습니다 ($NAME)"
else
  say "fold $FOLD 학습: $NAME ($(jget train.train_args))"
  BNB_PATH=""
  case " $(jget train.train_args) " in
    *" --load-in-4bit "*)     # QLoRA (big27 below 80GB): bitsandbytes pinned as in colab/v1/q21a.json, installed apart
      BNB_DIR="${KW_BNB_DIR:-/content/kw_bnb}"
      if [ ! -f "$BNB_DIR/.installed_0.50.2" ]; then
        rm -rf "$BNB_DIR"; mkdir -p "$BNB_DIR"
        printf 'bitsandbytes==0.50.2 --hash=sha256:55348a9a4a21bfd99cf8c7b32fe67b4030ae5c2a05738e03c1747f65fa6ec283\n' > "$SCRATCH/bnb_req.txt"
        env -u PYTHONPATH "$PY" -m pip install --quiet --no-cache-dir --no-deps --target "$BNB_DIR" --require-hashes \
          -r "$SCRATCH/bnb_req.txt" 2>&1 | tail -n 3 && touch "$BNB_DIR/.installed_0.50.2"
      fi
      PYTHONPATH="$BNB_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c 'import bitsandbytes as b; print("bitsandbytes", b.__version__)' \
        || fail train "bitsandbytes 를 불러오지 못했습니다"
      BNB_PATH="$BNB_DIR" ;;
  esac
  t0=$(date +%s)
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True KW_DETACH=0 KW_MODEL="$MODEL" KW_TAG="$KTAG" \
    PYTHONPATH="${BNB_PATH:+$BNB_PATH:}${PYTHONPATH:-}" \
    KW_TRAIN_ARGS="$(jget train.train_args)" bash colab/run_expB.sh "$FOLD" 2>&1
  RC=${PIPESTATUS[0]}
  step train "$RC" $(( $(date +%s) - t0 ))
  [ "$RC" = 0 ] || fail train "학습이 실패했습니다 ($RUN/train.log 대신 이 로그를 보세요)"
fi
for f in training_summary.json timing.json steps.jsonl; do
  { [ -f "$RUN/$f" ] && cp "$RUN/$f" "$KEEP/train/$f"; } || { [ -f "$MIRROR/$f" ] && cp "$MIRROR/$f" "$KEEP/train/$f"; } || true
done

# ---- 6. header-only validation of every epoch (no forcing) --------------------------------------------------
for E in $(jget validate.epochs | "$PY" -c 'import json,sys; print(" ".join(str(k) for k in json.load(sys.stdin)))'); do
  OUT_NAME="val_e${E}_${HDR_TAG}"
  if persisted "$NAME" "$OUT_NAME"; then say "검증 $OUT_NAME 은 이미 있습니다"; continue; fi
  say "검증: 에폭 $E 머리줄만 ($N토큰, 강제 없음)"
  t0=$(date +%s)
  KW_DETACH=0 KW_MODEL="$MODEL" KW_TAG="$KTAG" KW_OUT_TAG="$HDR_TAG" KW_INFER_ARGS="--max-new-tokens header $CPU_ARGS" \
    bash colab/run_infer_val.sh "$(jget validate.fold)" "$E" 2>&1
  step "val_e$E" "${PIPESTATUS[0]}" $(( $(date +%s) - t0 ))
done

# ---- 6b. extra validations (branch next-train, 03_계획/다음학습_설계/실행절차.md) ------------------------------------
# cfg "extra_vals": [{"tag": "b0e3", "adapter": "<.tar or folder under $KW_PERSIST, or absolute>", "infer_args": "..."}].
# Each adapter (for example the baseline B0 adapter of the same fold, trained elsewhere) is validated header-only on
# validate.fold exactly like step 6, so a candidate and its baseline are scored in the same runtime → $KW_PERSIST/runs/
# $NAME/val_<tag>_<hdrN>. "infer_args" are extra kw.infer_val arguments (for example "--max-pixels 1048576
# --allow-prompt-mismatch"), "fold" scores another fold than validate.fold (with "--allow-train-overlap" in infer_args
# for photos the adapter trained on). Absent from every earlier config, so this step does nothing for them.
# cfg "probe_gates": true (the probe session n27_p) then writes $KEEP/gates.json with tools/next27_compare.py probe.
N_EXTRA="$("$PY" -c 'import json,sys; print(len(json.load(open(sys.argv[1])).get("extra_vals") or []))' "$CFG")"
resolve_adapter() {   # $1 = entry; prints the adapter folder (a .tar is unpacked once under $KW_RUNS/inputs)
  P="$1"; case "$P" in /*) ;; *) P="$KW_PERSIST/$P" ;; esac
  # the Mac's Drive connector takes at most 10 MB per file: NAME.part000... (+ NAME.sha256) are joined here, as in det27
  if [ ! -f "$P" ] && ls "$P".part* > /dev/null 2>&1; then
    J="$KW_RUNS/inputs/$(basename "$P")"; mkdir -p "$KW_RUNS/inputs"
    if [ ! -f "$J" ]; then cat $(ls "$P".part* | sort) > "$J.tmp" && mv "$J.tmp" "$J"; fi
    if [ -f "$P.sha256" ] && [ "$( (sha256sum "$J" 2>/dev/null || shasum -a 256 "$J") | cut -d' ' -f1)" != "$(cut -d' ' -f1 < "$P.sha256")" ]; then
      echo "$J.sha256-mismatch"; return 0
    fi
    P="$J"
  fi
  if [ -f "$P" ]; then
    D="$KW_RUNS/inputs/$(basename "$P" .tar)"
    [ -d "$D" ] || { mkdir -p "$D" && tar -xf "$P" -C "$D"; }
    dirname "$(find "$D" -name adapter_config.json | head -n 1)"
  else echo "$P"; fi
}
xget() { "$PY" -c 'import json,sys; v=json.load(open(sys.argv[1]))["extra_vals"][int(sys.argv[2])].get(sys.argv[3], ""); print(v)' "$CFG" "$1" "$2"; }
for i in $("$PY" -c "print(*range($N_EXTRA))"); do      # not seq: BSD seq 0 -1 counts down
  XTAG="$(xget "$i" tag)"; OUT_NAME="val_${XTAG}_${HDR_TAG}"
  if persisted "$NAME" "$OUT_NAME"; then say "검증 $OUT_NAME 은 이미 있습니다"; continue; fi
  XADAPTER="$(resolve_adapter "$(xget "$i" adapter)")"
  [ -f "$XADAPTER/adapter_config.json" ] || { say "검증 $XTAG: 어댑터가 없습니다 ($XADAPTER)"; step "val_$XTAG" 2 0; continue; }
  say "검증: $XTAG 머리줄만 ($N토큰, 강제 없음, $XADAPTER $(xget "$i" infer_args))"
  OUT="$RUN/$OUT_NAME"; mkdir -p "$RUN"
  t0=$(date +%s)
  # shellcheck disable=SC2046
  XFOLD="$(xget "$i" fold)"; [ -n "$XFOLD" ] || XFOLD="$(jget validate.fold)"
  "$PY" -m kw.infer_val --folds-file "${KW_FOLDS:-$KW_REPO/splits/folds_v1_k3_seed42.json}" --fold "$XFOLD" \
    --model "$MODEL" --adapter "$XADAPTER" --out "$OUT" --max-new-tokens header \
    --log-file "$KW_PERSIST/experiments_log.jsonl" --notes "colab $NAME $OUT_NAME" $(xget "$i" infer_args) $CPU_ARGS 2>&1 | tail -n 4
  RC=${PIPESTATUS[0]}
  if [ -f "$OUT/summary.json" ]; then mkdir -p "$KW_PERSIST/runs/$NAME/$OUT_NAME" && cp -R "$OUT/." "$KW_PERSIST/runs/$NAME/$OUT_NAME/"; fi
  step "val_$XTAG" "$RC" $(( $(date +%s) - t0 ))
done

if [ "$(cget probe_gates false)" = true ]; then
  t0=$(date +%s)
  HF_REF="$(cget probe_hf_ref "")"; [ -n "$HF_REF" ] && HF_REF="$KW_PERSIST/$HF_REF"
  "$PY" tools/next27_compare.py probe --runs "$KW_PERSIST/runs/$NAME" --hdr "$HDR_TAG" --json "$KEEP/gates.json" \
    ${HF_REF:+--hf-ref "$HF_REF"} 2>&1 | tail -n 6
  step probe_gates "${PIPESTATUS[0]}" $(( $(date +%s) - t0 ))
fi

# ---- 7. bench200 full generation, v1b thresholds, batch x pool_below ------------------------------------------
BEPOCH="$(jget bench.epoch)"; V1B_THR="$(jget bench.header_thresholds)"
N_RUNS="$(jget bench.runs | "$PY" -c 'import json,sys; print(len(json.load(sys.stdin)))')"
for i in $("$PY" -c "print(*range($N_RUNS))"); do      # not seq: BSD seq 0 -1 counts down
  RTAG="$(jget "bench.runs.$i.tag")"; RARGS="$(jget "bench.runs.$i.args")"
  OUT_NAME="bench200_e${BEPOCH}_$RTAG"
  if persisted "$NAME" "$OUT_NAME" && [ -f "$KEEP/bench/$RTAG.json" ]; then say "bench $RTAG 는 이미 있습니다"; continue; fi
  CACHE="$SCRATCH/triton_${RTAG}_$SESSION_ID"; mkdir -p "$CACHE"      # empty, like the server's fresh /scratch
  MEM="$KEEP/bench/$RTAG.gpu_mem.txt"; : > "$MEM"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 >> "$MEM" 2>/dev/null &
  SAMPLER=$!
  say "bench200 $RTAG ($RARGS, v1b 임계값으로 머리줄 강제, 전체 생성)"
  t0=$(date +%s)
  TRITON_CACHE_DIR="$CACHE" KW_DETACH=0 KW_MODEL="$MODEL" KW_ADAPTER_RUN="$NAME" KW_HEADER_THRESHOLDS="$V1B_THR" \
    KW_OUT_TAG="$RTAG" KW_INFER_ARGS="$RARGS $CPU_ARGS" bash colab/run_infer_val.sh bench200 "$BEPOCH" 2>&1
  RC=${PIPESTATUS[0]}; SECONDS_RUN=$(( $(date +%s) - t0 ))
  kill "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null
  PEAK="$(sort -n "$MEM" | tail -n 1)"; PEAK="${PEAK:-null}"
  NCACHE="$(find "$CACHE" -type f 2>/dev/null | wc -l | tr -d ' ')"
  echo "{\"tag\": \"$RTAG\", \"args\": \"$RARGS\", \"peak_mib\": $PEAK, \"samples\": $(wc -l < "$MEM" | tr -d ' '), \"rc\": $RC, \"seconds\": $SECONDS_RUN, \"triton_cache_files\": $NCACHE}" \
    > "$KEEP/bench/$RTAG.json"
  step "$RTAG" "$RC" "$SECONDS_RUN" "\"peak_mib\": $PEAK"
done

# ---- 8. Korean sentences of 25 held-out photos --------------------------------------------------------------
KFROM="$(jget korean.from)"
RAW="$KW_PERSIST/runs/$NAME/bench200_e${BEPOCH}_$KFROM/raw.jsonl"
[ -f "$RAW" ] || RAW="$KW_RUNS/$NAME/bench200_e${BEPOCH}_$KFROM/raw.jsonl"
if [ "$N_RUNS" = 0 ] && [ ! -f "$RAW" ]; then
  say "bench200 실행이 설정에 없어 한국어 문장 집계를 건너뜁니다"
else
  KFOLDS="$(jget korean.folds_file)"; case "$KFOLDS" in /*) ;; *) KFOLDS="$KW_REPO/$KFOLDS" ;; esac
  t0=$(date +%s)
  "$PY" -m kw.qwen35 text-report --raw "$RAW" --n "$(jget korean.n)" --folds-file "$KFOLDS" \
    --fold "$(jget korean.fold)" --out "$KEEP/korean_25.json" 2>&1 | tail -n 3
  step korean "${PIPESTATUS[0]}" $(( $(date +%s) - t0 ))
fi

# ---- 9. summary -------------------------------------------------------------------------------------------
finish ok
