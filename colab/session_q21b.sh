#!/usr/bin/env bash
# GPU 한 세션: Q21 8B 3 fold와 전체 학습 — 03_계획/지금_할_일.md 분류 갈래 1번. fold 0 은 q21a 에서 끝났다.
# 설정은 colab/v1/q21b.json. autopilot 의 session:q21b 작업이 부른다(분리 프로세스). expB 노트북 셀 1~4 가 끝난 런타임에서.
# (11/29 계획 세션 규칙: 런타임 하나에 6시간 넘는 일을 걸지 않고, fold 마다 작업을 나눈다) 조각 실행:
#   session:q21b_f1   8B 특징 + fold 1 학습·검증      Q21B_PART=f1   (기록 sessions/q21b_f1)
#   session:q21b_f2   fold 2 학습·검증                Q21B_PART=f2   (기록 sessions/q21b_f2)
#   session:q21b_all  전체 데이터 학습                Q21B_PART=none (기록 sessions/q21b_all)
#   조각 이름 없이(session:q21b) 부르면 예전처럼 전부 한 번에 한다.
# 시작할 때 Drive 남은 공간을 재고 설정의 min_drive_free_gb 보다 적으면 아무것도 하지 않고 끝낸다.
#
#   bash colab/session_q21b.sh              분리 프로세스로 띄운다
#   bash colab/session_q21b.sh status       진행 상황
#   KW_DETACH=0 bash colab/session_q21b.sh  셀에서 바로 돌린다
#
# 같은 명령을 다시 돌리면 끝난 단계는 건너뛴다(학습은 체크포인트에서 잇는다). 다시 돌리려면 DONE 을 지운다.
# 결과는 사진 없이 $KW_PERSIST 아래에 남는다:
#   sessions/q21b/   steps.jsonl, bnb.json, assets.json, summary.json, session.log, train_<fold>.log,
#                    emb/<인코더 키>/val[@l4-bf16]/ (ids.json, meta.json, lastmean.npy, mergermean.npy), DONE
#   ckpt/expB_v1h_v1c_f{1,2}_q21a8b/, ckpt/expB_v1h_v1c_all_q21a8b/   체크포인트와 에폭 어댑터 tar
#   runs/expB_v1h_v1c_f{1,2}_q21a8b/val_e3_hdr47/                     raw.jsonl, output/, summary.json, measure.json
#
# 하는 일 (순서는 결과가 일찍 나오게: 특징 → fold 1 → fold 2 → 전체)
#  1. bitsandbytes 를 고정 버전·해시로 따로 설치하고 GPU 에서 점검(q21a 와 같음). 학습할 때만 PYTHONPATH 앞에 붙인다.
#  2. 8B 가중치를 리비전 고정으로 /content/models 에 받고 tools/q21_verify_weights.py 로 확인. 다르면 멈춘다.
#  3. 8B 비전 타워 특징(lastmean, mergermean)을 1,045장에: float32 기준 하나, bf16 변형 하나(kw.expa.embed).
#     A 프로브(코드별 융합)를 8B 특징으로 다시 맞추는 데 쓴다. 특징 행렬만 Drive 로 옮긴다(사진 없음).
#  4. fold 1 학습(QLoRA, q21a 와 같은 레시피·꼬리표) → fold 1 머리줄만 47토큰, 강제 없음, 에폭 3, 배치 8
#  5. fold 2 학습 → fold 2 같은 검증
#  6. 전체 데이터 학습(198스텝)
#  메모리 부족이면 기록하고 멈춘다(다른 설정으로 바꿔 다시 돌리지 않는다).
set -uo pipefail

TAG="${Q21B_TAG:-q21b}"
PART="${Q21B_PART:-every}"
MODE="${1:-start}"
KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export KW_RAW_DIR="${KW_RAW_DIR:-/content}"
export KW_DATA_DIR="${KW_DATA_DIR:-/content/kw_data}"
KW_RUNS="${KW_RUNS:-/content/runs}"
if [ -z "${KW_PERSIST:-}" ]; then
  if [ -d /content/drive/MyDrive/kwater ]; then KW_PERSIST=/content/drive/MyDrive/kwater/expB; else KW_PERSIST=/content/persist; fi
fi
export KW_PERSIST KW_RUNS
KW_FMT="${KW_FMT:-v1h_v1c}"
KW_FOLDS="${KW_FOLDS:-$KW_REPO/splits/folds_v1_k3_seed42.json}"
PY="${PY:-python3}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
CFG="$KW_REPO/colab/v1/q21b.json"
LOG="$KW_RUNS/session_$TAG.log"
PID_FILE="$KW_RUNS/session_$TAG.pid"
KEEP="$KW_PERSIST/sessions/$TAG"
SCRATCH="${KW_SCRATCH:-/content/scratch}"

alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }
case "$MODE" in
  status)
    if alive; then echo "상태: 진행 중 (pid $(cat "$PID_FILE"))"; else echo "상태: 프로세스 없음"; fi
    [ -f "$LOG" ] && grep -aE '^\[[0-9:]+\]' "$LOG" | tail -n 12; [ -f "$KEEP/DONE" ] && cat "$KEEP/DONE"; exit 0 ;;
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

cd "$KW_REPO" || exit 2
mkdir -p "$KEEP" "$SCRATCH"; rm -f "$KEEP/DONE"
# Every KW_<FIELD> of kw.rt.config.RuntimeConfig left in the kernel would change the runs below. Each step sets the ones it needs.
for v in $("$PY" -c 'import dataclasses; from kw.rt.config import RuntimeConfig
print(" ".join("KW_" + f.name.upper() for f in dataclasses.fields(RuntimeConfig)))'); do unset "$v"; done
unset KW_TAG KW_OUT_TAG KW_TRAIN_ARGS KW_INFER_ARGS KW_ADAPTER_RUN KW_MODEL KW_UNITS_BEFORE KW_UNITS_AFTER KW_MODELS_DIR

say() { echo "[$(date -u +%H:%M:%S)] $*"; }
jget() { "$PY" -c 'import json,sys; v=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): v=v[int(k)] if isinstance(v, list) else v[k]
print(v if isinstance(v,str) else json.dumps(v, ensure_ascii=False))' "$CFG" "$1"; }
jlist() { jget "$1" | "$PY" -c 'import json,sys; print(" ".join(str(k) for k in json.load(sys.stdin)))'; }
jlen() { jget "$1" | "$PY" -c 'import json,sys; print(len(json.load(sys.stdin)))'; }
STEPS="$KEEP/steps.jsonl"
ATTEMPT=$(( $(cat "$STEPS" 2>/dev/null | grep -c '"step": "session_start"') + 1 ))
step() {  # $1=name $2=rc $3=seconds
  echo "{\"attempt\": $ATTEMPT, \"step\": \"$1\", \"rc\": $2, \"seconds\": $3, \"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$STEPS"
  say "STEP $1: 종료 코드 $2 · $3초"
}
since() { echo $(( $(date +%s) - $1 )); }
keep_copy() {  # $1=local folder $2=Drive folder (no photos in either)
  [ -d "$1" ] || return 0
  mkdir -p "$2" && cp -R "$1/." "$2/"
}
SMI_PID=""
smi_start() { SMI_PID=""; command -v nvidia-smi >/dev/null 2>&1 || return 0
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$1" 2>/dev/null & SMI_PID=$!; }
smi_stop() { if [ -n "$SMI_PID" ]; then kill "$SMI_PID" 2>/dev/null; wait "$SMI_PID" 2>/dev/null; fi; SMI_PID=""; }

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$KEEP/gpu.txt" 2>&1
"$PY" -c 'import torch, transformers, peft, sys; print(sys.version.split()[0], torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__)' > "$KEEP/versions.txt" 2>&1
step session_start 0 0
say "세션 $TAG 시작 (시도 $ATTEMPT): $(cat "$KEEP/gpu.txt") · $(cat "$KEEP/versions.txt") · 코드 $(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)"

case "$PART" in
  every) TRAIN_ORDER="$(jlist train.order)"; DO_EMBED=1 ;;
  f1) TRAIN_ORDER=1; DO_EMBED=1 ;;
  f2) TRAIN_ORDER=2; DO_EMBED=0 ;;
  none) TRAIN_ORDER=none; DO_EMBED=0 ;;
  *) say "모르는 조각: $PART"; echo "FAILED part $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$KEEP/DONE"; exit 2 ;;
esac
say "조각 $PART: 학습 $TRAIN_ORDER · 특징 $([ "$DO_EMBED" = 1 ] && echo 예 || echo 아니오)"
# Drive free space (the 11/28 full-Drive incident): record it, and stop before any GPU work below the floor
FREE_B="$(df -B1 --output=avail "$KW_PERSIST" 2>/dev/null | tail -n 1 | tr -d ' ')"
MIN_GB="$(jget min_drive_free_gb 2>/dev/null || echo 6)"
echo "$(df -h "$KW_PERSIST" 2>/dev/null | tail -n 1)" > "$KEEP/drive_df.txt"
if [ -n "$FREE_B" ] && [ "$FREE_B" -eq "$FREE_B" ] 2>/dev/null; then
  say "Drive 남은 공간 $(( FREE_B / 1024 / 1024 / 1024 ))GiB (하한 ${MIN_GB}GB)"
  if [ "$FREE_B" -lt $(( MIN_GB * 1000 * 1000 * 1000 )) ]; then
    say "Drive 남은 공간이 하한보다 적어 시작하지 않습니다"; step drive_space 1 0
    echo "FAILED drive_space $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$KEEP/DONE"; cp "$LOG" "$KEEP/session.log" 2>/dev/null; exit 1
  fi
else
  say "Drive 남은 공간을 읽지 못했습니다(df: $(cat "$KEEP/drive_df.txt")). 그대로 진행합니다"
fi
MODEL_DIR="$(jget model.local_dir)"
REV="$(jget model.revision)"
KTAG="$(jget train.kw_tag)"; TARGS="$(jget train.args)"
VTAG="$(jget validate.out_tag)"; VE="$(jget validate.epoch)"
ENC="$(jget embed.encoder)"
run_name() { if [ "$1" = "none" ]; then echo "expB_${KW_FMT}_all_$KTAG"; else echo "expB_${KW_FMT}_f$1_$KTAG"; fi; }
train_done() { local n; n="$(run_name "$1")"; [ -f "$KW_RUNS/$n/training_summary.json" ] || [ -f "$KW_PERSIST/ckpt/$n/training_summary.json" ]; }
ensure_adapter() {  # $1=fold $2=epoch: local adapter folder, else the epoch tar of the mirror
  local n run mirror; n="$(run_name "$1")"; run="$KW_RUNS/$n"; mirror="$KW_PERSIST/ckpt/$n"
  [ -f "$run/epoch-$2/adapter_model.safetensors" ] && return 0
  mkdir -p "$run"; [ -f "$mirror/epoch-$2.tar" ] && tar -xf "$mirror/epoch-$2.tar" -C "$run"
  [ -f "$run/epoch-$2/adapter_model.safetensors" ]
}
val_done() { [ -f "$KW_PERSIST/runs/$(run_name "$1")/val_e${VE}_$VTAG/summary.json" ]; }
emb_key() { "$PY" -c 'import sys; from kw.expa import embed; print(embed.SPECS[sys.argv[1]].key)' "$ENC"; }
emb_done() {  # $1=source $2=variant ("" = reference)
  local sub="$1"; [ -n "$2" ] && sub="$1@$2"
  [ -f "$KEEP/emb/$(emb_key)/$sub/meta.json" ] && [ -f "$KEEP/emb/$(emb_key)/$sub/mergermean.npy" ]
}

write_summary() {  # $1 = status line
  "$PY" - "$CFG" "$KEEP" "$KW_PERSIST" "$KW_FMT" "$1" "$(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)" <<'EOF'
import json, sys
from pathlib import Path
cfg_path, keep, persist, fmt, status, code = sys.argv[1:7]
cfg, keep, persist = json.load(open(cfg_path)), Path(keep), Path(persist)
def load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
def text(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None
tag = cfg["train"]["kw_tag"]
name = lambda f: f"expB_{fmt}_all_{tag}" if f == "none" else f"expB_{fmt}_f{f}_{tag}"
out = {"tag": cfg["tag"], "status": status, "ok": status.startswith("OK"), "code": code,
       "gpu": text(keep / "gpu.txt"), "versions": text(keep / "versions.txt"), "bitsandbytes": load(keep / "bnb.json")}
assets = load(keep / "assets.json") or {}
out["assets"] = {k: assets.get(k) for k in ("ok", "repo", "revision", "license", "index_total_size", "safetensors_bytes", "problems")}
out["train"] = {}
for f in cfg["train"]["order"]:
    ts = load(persist / "ckpt" / name(f) / "training_summary.json")
    r = {"name": name(f), "done": ts is not None, "oom": (keep / f"train_oom_{f}").is_file()}
    if ts:
        r.update(optimizer_steps=ts.get("optimizer_steps"), training_seconds=ts.get("training_seconds"),
                 n_resumes=ts.get("n_resumes"), trainable_parameters=ts.get("trainable_parameters"),
                 peak_memory_gib_last_session=ts.get("peak_memory_gib_last_session"),
                 quantization=(ts.get("core") or {}).get("quantization"),
                 train_loss_by_epoch={str(h["epoch"]): h["train_loss"] for h in ts.get("history", [])})
        r["trainable_parameters_match"] = ts.get("trainable_parameters") == cfg["train"]["expected_trainable_parameters"]
    out["train"][f] = r
vt, ve = cfg["validate"]["out_tag"], cfg["validate"]["epoch"]
out["validate"] = {}
for f in cfg["validate"]["folds"]:
    folder = persist / "runs" / name(f) / f"val_e{ve}_{vt}"
    m, s = load(folder / "measure.json"), load(folder / "summary.json")
    r = {"folder": str(folder), "complete": s is not None}
    if m:
        r.update({k: m.get(k) for k in ("rc", "wall_seconds", "oom_events", "torch_peak_gib", "nvidia_smi_peak_mib", "n_records")})
    if s:
        t = s["scores"].get("timing", {})
        r.update(generate_seconds=t.get("generate_seconds"), n_with_header_probs=t.get("n_with_header_probs"),
                 format_ok=s["scores"].get("format_ok"), rule_score=s["scores"].get("rule_score"))
    out["validate"][f] = r
out["embed"] = {}
for folder in sorted((keep / "emb").glob("*/*/meta.json")):
    meta = load(folder)
    out["embed"][f"{folder.parent.parent.name}/{folder.parent.name}"] = {k: meta.get(k) for k in (
        "n_images", "features", "dtype", "device", "embed_sec", "accel_mem_peak_gib", "vision_params")} if meta else None
steps = []
for line in (text(keep / "steps.jsonl") or "").splitlines():
    try:
        steps.append(json.loads(line))
    except ValueError:
        pass
out["steps"] = steps
(keep / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
EOF
}
wrap_up() { smi_stop; write_summary "$1" || say "주의: summary.json 을 쓰지 못했습니다"; cp "$LOG" "$KEEP/session.log" 2>/dev/null || true; }
finish() { wrap_up "$1"; echo "$1 $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$KEEP/DONE"; say "끝: $1 ($KEEP)"; }
incomplete() { wrap_up "INCOMPLETE $1"; say "미완료: $1. DONE 없이 끝냅니다(autopilot 이 한 번 더 시도하고, 끝난 단계는 건너뜁니다)"; exit 1; }

NEED_TRAIN=0
for F in $TRAIN_ORDER; do train_done "$F" || NEED_TRAIN=1; done

# ---- 1. bitsandbytes (training only; the same install and checks as session_q21a.sh) -------------------------
BNB_DIR=""
bnb_check() {  # $1 = target dir; one NF4 layer forward/backward on the GPU against its own dequantized weight
  PYTHONPATH="$1${PYTHONPATH:+:$PYTHONPATH}" "$PY" - <<'EOF'
import importlib.metadata as md
import torch
import bitsandbytes as bnb
layer = bnb.nn.Linear4bit(256, 128, bias=False, compute_dtype=torch.bfloat16, compress_statistics=True, quant_type="nf4").to("cuda")
x = torch.randn(4, 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
y = layer(x)
w = bnb.functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state).float()
err = (y.float() - x.detach().float() @ w.t()).abs().max().item()
y.float().sum().backward()
assert y.dtype == torch.bfloat16 and x.grad is not None and bool(torch.isfinite(x.grad).all()) and err < 0.05, err
print(md.version("bitsandbytes"), bnb.__file__, f"max_abs_err={err:.2e}", torch.__version__, torch.version.cuda)
EOF
}
if [ "$NEED_TRAIN" = "0" ]; then
  say "학습이 모두 끝나 bitsandbytes 는 건너뜁니다"
else
  t0=$(date +%s); TRIED="[]"; BNB_VERSION=""
  for i in $(seq 0 $(( $(jlen bitsandbytes) - 1 ))); do
    BV="$(jget "bitsandbytes.$i.version")"; BS="$(jget "bitsandbytes.$i.sha256")"; BD="$(jget "bitsandbytes.$i.dir")"
    if [ ! -f "$BD/.q21a_installed_$BV" ]; then
      rm -rf "$BD"; mkdir -p "$BD"
      printf 'bitsandbytes==%s --hash=sha256:%s\n' "$BV" "$BS" > "$SCRATCH/bnb_req.txt"
      env -u PYTHONPATH "$PY" -m pip install --quiet --no-cache-dir --no-deps --target "$BD" --require-hashes -r "$SCRATCH/bnb_req.txt" 2>&1 | tail -n 3 \
        && touch "$BD/.q21a_installed_$BV"
    fi
    OUTPUT="$(bnb_check "$BD" 2>&1)"; CRC=$?
    case "$(printf '%s\n' "$OUTPUT" | tail -n 1)" in "$BV "*) ;; *) CRC=1 ;; esac
    CHECK="$(printf '%s\n' "$OUTPUT" | tail -n 4)"
    QLORA=""
    if [ "$CRC" = "0" ]; then
      QOUT="$(PYTHONPATH="$BD${PYTHONPATH:+:$PYTHONPATH}" "$PY" tools/q21_qlora_check.py --work "$SCRATCH/qlora_check_$BV" 2>&1)"; CRC=$?
      QLORA="$(printf '%s\n' "$QOUT" | sed -n 's/^QLORA_CHECK //p' | tail -n 1)"
      [ -n "$QLORA" ] || QLORA="$(printf '%s\n' "$QOUT" | tail -n 4)"
      say "QLoRA 경로 점검 ($BV): 종료 코드 $CRC · $QLORA"
    fi
    TRIED="$("$PY" -c 'import json,sys
t = json.loads(sys.argv[1])
try:
    q = json.loads(sys.argv[5])
except ValueError:
    q = sys.argv[5] or None
t.append({"version": sys.argv[2], "sha256": sys.argv[3], "layer_check": sys.argv[4], "qlora_check": q, "ok": sys.argv[6] == "0"})
print(json.dumps(t, ensure_ascii=False))' "$TRIED" "$BV" "$BS" "$CHECK" "$QLORA" "$CRC")"
    if [ "$CRC" = "0" ]; then BNB_DIR="$BD"; BNB_VERSION="$BV"; say "bitsandbytes $BV 점검 통과: $(printf '%s\n' "$OUTPUT" | tail -n 1)"; break; fi
    say "bitsandbytes $BV 점검 실패: $CHECK"
  done
  "$PY" -c 'import json,sys; print(json.dumps({"dir": sys.argv[1] or None, "version": sys.argv[2] or None, "tried": json.loads(sys.argv[3])}, ensure_ascii=False, indent=2))' \
    "$BNB_DIR" "$BNB_VERSION" "$TRIED" > "$KEEP/bnb.json"
  step bitsandbytes "$([ -n "$BNB_DIR" ] && echo 0 || echo 1)" "$(since "$t0")"
  if [ -z "$BNB_DIR" ]; then finish "FAILED bitsandbytes"; exit 1; fi
fi

# ---- 2. base model weights (Hugging Face -> runtime disk) -------------------------------------------------
MARK="$MODEL_DIR/.q21_verified_${REV:0:12}"
if [ -f "$MARK" ]; then
  say "8B 가중치가 이미 확인돼 있습니다: $MODEL_DIR"
else
  t0=$(date +%s); mkdir -p "$MODEL_DIR"
  REPO_ID="$(jget model.repo)"
  DL_TIMEOUT="$(jget model.download_timeout_s 2>/dev/null || echo 5400)"
  ( last=""; while sleep 60; do now="$(du -sb "$MODEL_DIR" 2>/dev/null | cut -f1)"; [ "$now" != "$last" ] && say "내려받는 중: $now 바이트"; last="$now"; done ) & BEAT=$!
  DRC=1
  if command -v hf >/dev/null 2>&1; then
    env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE -u PYTHONPATH HF_HUB_DISABLE_PROGRESS_BARS=1 \
      timeout "$DL_TIMEOUT" hf download "$REPO_ID" --revision "$REV" --local-dir "$MODEL_DIR" > "$SCRATCH/hf_download.log" 2>&1 && DRC=0
  fi
  if [ "$DRC" != "0" ]; then
    say "hf 명령이 없거나 실패해 huggingface_hub.snapshot_download 로 받습니다"; tail -n 5 "$SCRATCH/hf_download.log" 2>/dev/null
    env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE -u PYTHONPATH HF_HUB_DISABLE_PROGRESS_BARS=1 timeout "$DL_TIMEOUT" "$PY" -c \
      'import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' \
      "$REPO_ID" "$REV" "$MODEL_DIR" >> "$SCRATCH/hf_download.log" 2>&1 && DRC=0
  fi
  kill "$BEAT" 2>/dev/null; wait "$BEAT" 2>/dev/null
  step download "$DRC" "$(since "$t0")"
  t0=$(date +%s)
  "$PY" tools/q21_verify_weights.py "$CFG" "$MODEL_DIR" "$KEEP/assets.json"
  VRC=$?
  step verify_weights "$VRC" "$(since "$t0")"
  if [ "$VRC" != "0" ]; then rm -rf "$MODEL_DIR"; incomplete "weights"; fi
  touch "$MARK"
fi

# ---- 3. 8B vision-tower features of the 1,045 validation photos (A probe of the 8B fusion) ---------------------
KEY="$(emb_key)"
for i in $( [ "$DO_EMBED" = 1 ] && seq 0 $(( $(jlen embed.runs) - 1 )) ); do
  SRC="$(jget "embed.runs.$i.source")"; DT="$(jget "embed.runs.$i.dtype")"; VAR="$(jget "embed.runs.$i.variant")"
  SUB="$SRC"; [ -n "$VAR" ] && SUB="$SRC@$VAR"
  if emb_done "$SRC" "$VAR"; then say "특징 $KEY/$SUB: 이미 있습니다"; continue; fi
  t0=$(date +%s)
  say "특징 $KEY/$SUB: $DT"
  ARGS=(--encoder "$ENC" --source "$SRC" --device cuda --dtype "$DT" --no-log)
  [ -n "$VAR" ] && ARGS+=(--variant "$VAR")
  KW_MODELS_DIR="$(dirname "$MODEL_DIR")" "$PY" -m kw.expa.embed run "${ARGS[@]}" > "$SCRATCH/embed_$i.json" 2>&1
  ERC=$?
  tail -n 4 "$SCRATCH/embed_$i.json"
  [ "$ERC" = "0" ] && keep_copy "$KW_DATA_DIR/emb/$KEY/$SUB" "$KEEP/emb/$KEY/$SUB"
  step "embed_$SUB" "$ERC" "$(since "$t0")"
done

# ---- 4-6. training (fold 1, fold 2, all) with the fold validation right after each fold -------------------------
for F in $TRAIN_ORDER; do
  NAME="$(run_name "$F")"; RUN="$KW_RUNS/$NAME"; MIRROR="$KW_PERSIST/ckpt/$NAME"
  mkdir -p "$RUN"
  if train_done "$F"; then
    say "학습이 이미 끝났습니다: $NAME"
  else
    t0=$(date +%s)
    say "학습 시작: $NAME ($TARGS) · bitsandbytes $BNB_DIR"
    smi_start "$RUN/smi_train.csv"
    KW_DETACH=0 KW_MODEL="$MODEL_DIR" KW_TAG="$KTAG" KW_TRAIN_ARGS="$TARGS" KW_FOLDS="$KW_FOLDS" \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$BNB_DIR${PYTHONPATH:+:$PYTHONPATH}" \
      bash colab/run_expB.sh "$F" 2>&1 | tee -a "$RUN/train.log"
    TRC=${PIPESTATUS[0]}
    smi_stop
    step "train_$F" "$TRC" "$(since "$t0")"
    cp "$RUN/train.log" "$KEEP/train_$F.log" 2>/dev/null
    if ! train_done "$F"; then
      if grep -qaE 'OutOfMemoryError|CUDA out of memory' "$RUN/train.log"; then
        touch "$KEEP/train_oom_$F"
        say "학습 $F 이 GPU 메모리 부족으로 멈췄습니다. 다른 설정으로 바꾸지 않고 여기서 끝냅니다"
        finish "FAILED train_oom_$F"; exit 1
      fi
      if grep -qa '^중단:' "$RUN/train.log"; then finish "FAILED train_refused_$F"; exit 1; fi
      incomplete "train_${F}_rc$TRC"
    fi
  fi
  case " $(jlist validate.folds) " in *" $F "*) ;; *) continue ;; esac
  OUT_NAME="val_e${VE}_$VTAG"
  if val_done "$F"; then say "$NAME/$OUT_NAME: 이미 있습니다"; continue; fi
  if ! ensure_adapter "$F" "$VE"; then say "$NAME/$OUT_NAME: 에폭 $VE 어댑터가 없습니다"; step "val_$F" 2 0; continue; fi
  t0=$(date +%s)
  say "$NAME/$OUT_NAME: fold $F 머리줄만 $(jget validate.max_new_tokens)토큰, 강제 없음, 배치 $(jget validate.batch_size), bf16"
  "$PY" tools/q21_measure.py -- --folds-file "$KW_FOLDS" --fold "$F" --model "$MODEL_DIR" --adapter "$RUN/epoch-$VE" \
    --out "$RUN/$OUT_NAME" --max-new-tokens "$(jget validate.max_new_tokens)" --batch-size "$(jget validate.batch_size)" \
    --log-file "$KW_PERSIST/experiments_log.jsonl" --notes "colab $TAG $NAME $OUT_NAME code=$(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)" 2>&1
  VRC=$?
  keep_copy "$RUN/$OUT_NAME" "$KW_PERSIST/runs/$NAME/$OUT_NAME"
  step "val_$F" "$VRC" "$(since "$t0")"
done

MISSING=""
for i in $( [ "$DO_EMBED" = 1 ] && seq 0 $(( $(jlen embed.runs) - 1 )) ); do
  emb_done "$(jget "embed.runs.$i.source")" "$(jget "embed.runs.$i.variant")" || MISSING="${MISSING:+$MISSING,}embed_$i"
done
for F in $TRAIN_ORDER; do
  train_done "$F" || MISSING="${MISSING:+$MISSING,}train_$F"
  case " $(jlist validate.folds) " in *" $F "*) val_done "$F" || MISSING="${MISSING:+$MISSING,}val_$F" ;; esac
done
[ -z "$MISSING" ] || incomplete "$MISSING"
finish OK
