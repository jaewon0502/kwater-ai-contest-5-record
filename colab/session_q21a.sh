#!/usr/bin/env bash
# GPU 한 세션: Q21 ① Qwen/Qwen3-VL-8B-Instruct, fold 0 — 03_계획/모델개선_운영계획.md 5절 Q21, 6절 "기반 모델" 줄.
# 설정은 colab/v1/q21a.json. autopilot 의 session:q21a 작업이 부른다(분리 프로세스). expB 노트북 셀 1~4 가 끝난 런타임에서.
#
#   bash colab/session_q21a.sh              분리 프로세스로 띄운다
#   bash colab/session_q21a.sh status       진행 상황
#   KW_DETACH=0 bash colab/session_q21a.sh  셀에서 바로 돌린다
#
# 같은 명령을 다시 돌리면 끝난 단계는 건너뛴다(학습은 체크포인트에서 잇는다). 다시 돌리려면 DONE 을 지운다.
# 결과는 사진 없이 $KW_PERSIST 아래에 남는다:
#   sessions/q21a/   steps.jsonl, bnb.json, assets.json, summary.json, ap_fold0.{md,json}, korean25.txt,
#                    text_checks.json, train.log, session.log, DONE ("OK <시각>" 또는 "FAILED <이유> <시각>")
#   ckpt/expB_v1h_v1c_f0_q21a8b/                학습 체크포인트와 에폭 어댑터 tar (kw.train_lora --ckpt-mirror)
#   runs/expB_v1h_v1c_f0_q21a8b/<결과 폴더>/    raw.jsonl, output/, summary.json, measure.json (tools/q21_measure.py)
#
# 하는 일
#  1. bitsandbytes 를 q21a.json 에 고정한 버전·해시로 /content/kw_bnb 에 따로 설치하고 GPU 에서 점검한다: 4비트 층 하나,
#     이어서 tools/q21_qlora_check.py (초소형 모델로 kw.train_lora 의 QLoRA 경로 전체: 4비트 로드, LoRA, 기울기 체크포인트,
#     역전파, 저장, bf16 기반 모델에 다시 올리기). 안 되면 고정해 둔 다음 버전. 학습할 때만 PYTHONPATH 앞에 붙인다. 기록은 bnb.json.
#  2. 8B 가중치를 허깅페이스에서 리비전 고정으로 /content/models 에 받는다(맥을 거치지 않음). safetensors 파일별 sha256,
#     총 바이트, 인덱스 total_size, README 의 라이선스를 assets.json 에 적고 q21a.json 의 기대값과 다르면 멈춘다.
#  3. fold 0 학습: kw.train_lora --load-in-4bit (QLoRA NF4, 이중 양자화, bf16 계산), KW_TAG q21a8b, 나머지는 지금 레시피.
#     메모리 부족이면 기록하고 멈춘다(다른 정밀도나 설정으로 바꿔 다시 돌리지 않는다).
#  4. 에폭 1·2·3 어댑터를 bf16 기반 모델에 올려 fold 0 머리줄만(47토큰, 임계값 강제 없음) → val_e<k>_hdr47.
#     배치는 q21a.json 의 validate.batch_size. 메모리 부족이 나면 kw.infer_val 이 배치를 반으로 나눠 다시 하고 그 횟수를 적는다.
#  5. bench200 전체 생성, 에폭 3 어댑터, v1b 임계값으로 머리줄 강제: 배치 4·묶기 0, 배치 8·묶기 0, 배치 8·묶기 8.
#     시간, 생성 초, torch 최대 할당·예약, nvidia-smi 최대를 measure.json 에. 메모리 부족이면 그 판만 멈추고 적는다.
#  6. bench200 출력에서 25장 한국어 문장 + 한자·되풀이·생각 흔적 집계 (tools/q21_judge.py texts)
#  7. fold 0 매크로 AP×70 (참고용, 맥의 tools/q21_judge.py ap 가 판정 기준), summary.json, DONE
set -uo pipefail

TAG=q21a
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
CFG="$KW_REPO/colab/v1/$TAG.json"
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
# Every KW_<FIELD> of kw.rt.config.RuntimeConfig left in the kernel would change the runs below (e.g. a stray
# KW_HEADER_THRESHOLDS would force the validation header). Each step sets the ones it needs.
for v in $("$PY" -c 'import dataclasses; from kw.rt.config import RuntimeConfig
print(" ".join("KW_" + f.name.upper() for f in dataclasses.fields(RuntimeConfig)))'); do unset "$v"; done
unset KW_TAG KW_OUT_TAG KW_TRAIN_ARGS KW_INFER_ARGS KW_ADAPTER_RUN KW_MODEL KW_UNITS_BEFORE KW_UNITS_AFTER

say() { echo "[$(date -u +%H:%M:%S)] $*"; }
jget() { "$PY" -c 'import json,sys; v=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): v=v[int(k)] if isinstance(v, list) else v[k]
print(v if isinstance(v,str) else json.dumps(v, ensure_ascii=False))' "$CFG" "$1"; }
jlist() { jget "$1" | "$PY" -c 'import json,sys; print(" ".join(str(k) for k in json.load(sys.stdin)))'; }
STEPS="$KEEP/steps.jsonl"
ATTEMPT=$(( $(cat "$STEPS" 2>/dev/null | grep -c '"step": "session_start"') + 1 ))
step() {  # $1=name $2=rc $3=seconds
  echo "{\"attempt\": $ATTEMPT, \"step\": \"$1\", \"rc\": $2, \"seconds\": $3, \"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$STEPS"
  say "STEP $1: 종료 코드 $2 · $3초"
}
since() { echo $(( $(date +%s) - $1 )); }
keep_copy() {  # $1=local result folder $2=Drive folder: every file of a kw.infer_val folder (no photos in it)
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

FOLD="$(jget train.fold)"
NAME="expB_${KW_FMT}_f${FOLD}_$(jget train.kw_tag)"
RUN="$KW_RUNS/$NAME"; MIRROR="$KW_PERSIST/ckpt/$NAME"; RESULTS="$KW_PERSIST/runs/$NAME"
MODEL_DIR="$(jget model.local_dir)"
VTAG="$(jget validate.out_tag)"; BE="$(jget bench.epoch)"
N_BENCH="$(jget bench.runs | "$PY" -c 'import json,sys; print(len(json.load(sys.stdin)))')"
mkdir -p "$RUN" "$RESULTS"

write_summary() {  # $1 = status line; everything is read back from the files the steps left
  "$PY" - "$CFG" "$KEEP" "$RUN" "$MIRROR" "$RESULTS" "$1" "$(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)" <<'EOF'
import json, sys
from pathlib import Path
cfg_path, keep, run, mirror, results, status, code = sys.argv[1:8]
cfg, keep, run, mirror, results = json.load(open(cfg_path)), Path(keep), Path(run), Path(mirror), Path(results)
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
def smi_peak(path):
    try:
        values = [float(x) for x in Path(path).read_text().split() if x.replace(".", "", 1).isdigit()]
    except OSError:
        return None
    return max(values) if values else None
out = {"tag": cfg["tag"], "status": status, "ok": status.startswith("OK"), "code": code,
       "gpu": text(keep / "gpu.txt"), "versions": text(keep / "versions.txt"), "bitsandbytes": load(keep / "bnb.json")}
assets = load(keep / "assets.json") or {}
out["assets"] = {k: assets.get(k) for k in ("ok", "repo", "revision", "license", "index_total_size", "safetensors_bytes", "problems")}
ts = load(run / "training_summary.json") or load(mirror / "training_summary.json")
train = {"name": run.name, "done": ts is not None, "oom": (keep / "train_oom").is_file(),
         "nvidia_smi_peak_mib_this_session": smi_peak(run / "smi_train.csv"),
         "expected_trainable_parameters": cfg["train"]["expected_trainable_parameters"],
         "expected_optimizer_steps": cfg["train"]["expected_optimizer_steps"]}
if ts:
    timing = ts.get("timing_last_session") or {}
    train.update(optimizer_steps=ts.get("optimizer_steps"), training_seconds=ts.get("training_seconds"),
                 n_resumes=ts.get("n_resumes"), trainable_parameters=ts.get("trainable_parameters"),
                 peak_memory_gib_last_session=ts.get("peak_memory_gib_last_session"),
                 sec_per_step_mean=timing.get("sec_per_step_mean"), quantization=(ts.get("core") or {}).get("quantization"),
                 train_loss_by_epoch={str(h["epoch"]): h["train_loss"] for h in ts.get("history", [])})
    train["trainable_parameters_match"] = ts.get("trainable_parameters") == cfg["train"]["expected_trainable_parameters"]
out["train"] = train
def result(folder):
    m, s = load(folder / "measure.json"), load(folder / "summary.json")
    if m is None and s is None:
        return None
    r = {"folder": folder.name, "complete": s is not None}
    if m:
        r.update({k: m.get(k) for k in ("rc", "wall_seconds", "resumed_records", "oom_aborted", "oom_events",
                                        "torch_peak_gib", "nvidia_smi_peak_mib", "batch_size", "pool_below",
                                        "max_new_tokens", "n_records", "error")})
    if s:
        t = s["scores"].get("timing", {})
        r.update(load_seconds=t.get("load_seconds"), generate_seconds=t.get("generate_seconds"),
                 n_batches=t.get("n_batches"), n_padded_batches=t.get("n_padded_batches"),
                 new_tokens_mean=t.get("new_tokens_mean"), n_hit_cap=t.get("n_hit_cap"),
                 n_with_header_probs=t.get("n_with_header_probs"), format_ok=s["scores"].get("format_ok"),
                 postprocess=s["scores"].get("postprocess"), rule_score=s["scores"].get("rule_score"),
                 batch_size=s["config"].get("batch_size"), pool_below=s["config"].get("pool_below"),
                 header_forced=s["config"].get("header_forced", False))
        raw = folder / "raw.jsonl"
        if raw.is_file():
            labels = [json.loads(l).get("batch", "") for l in raw.read_text(encoding="utf-8").splitlines() if l.strip()]
            r["n_photos_in_split_batches"] = sum(1 for b in labels if b and not b.isdigit())   # "012a": an OOM halved it
    return r
vt = cfg["validate"]["out_tag"]
out["validate"] = {f"e{e}": result(results / f"val_e{e}_{vt}") for e in cfg["validate"]["epochs"]}
be = cfg["bench"]["epoch"]
out["bench"] = {r["tag"]: result(results / f"bench200_e{be}_{r['tag']}") for r in cfg["bench"]["runs"]}
checks = load(keep / "text_checks.json")
if checks:
    checks.pop("examples", None)
out["texts"] = {"checks": checks, "source": text(keep / "texts_source.txt")}
ap = load(keep / "ap_fold0.json")
out["ap_fold0"] = None if ap is None else {
    "baseline": ap.get("baseline"),
    "runs": {k: {x: v.get(x) for x in ("macro_ap70", "five_ap70", "delta_macro_ap70", "delta_five_ap70", "n_missing_header_probs")}
             for k, v in ap.get("runs", {}).items()}}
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

wrap_up() {  # $1 = status line: summary.json and log copies
  smi_stop
  write_summary "$1" || say "주의: summary.json 을 쓰지 못했습니다"
  cp "$LOG" "$KEEP/session.log" 2>/dev/null || true
  if [ -f "$RUN/train.log" ]; then cp "$RUN/train.log" "$KEEP/train.log"; fi
}
finish() {  # $1 = "OK" or "FAILED <reason>": DONE is written, the autopilot does not run the session again
  wrap_up "$1"
  echo "$1 $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$KEEP/DONE"
  say "끝: $1 ($KEEP)"
}
incomplete() {  # $1 = reason: no DONE, so the autopilot tries the session once more (finished steps are skipped)
  wrap_up "INCOMPLETE $1"
  say "미완료: $1. DONE 없이 끝냅니다(autopilot 이 한 번 더 시도하고, 끝난 단계는 건너뜁니다)"
  exit 1
}

train_done() { [ -f "$RUN/training_summary.json" ] || [ -f "$MIRROR/training_summary.json" ]; }
ensure_adapter() {  # $1 = epoch: local adapter folder, else the epoch tar of the mirror
  [ -f "$RUN/epoch-$1/adapter_model.safetensors" ] && return 0
  [ -f "$MIRROR/epoch-$1.tar" ] && tar -xf "$MIRROR/epoch-$1.tar" -C "$RUN"
  [ -f "$RUN/epoch-$1/adapter_model.safetensors" ]
}
val_done() { [ -f "$RESULTS/val_e$1_$VTAG/summary.json" ]; }
bench_done() {  # $1 = run tag: finished, or stopped by an out-of-memory error (recorded, not retried)
  local folder="$RESULTS/bench200_e${BE}_$1"
  [ -f "$folder/summary.json" ] && return 0
  [ -f "$folder/measure.json" ] && "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("oom_aborted") else 1)' "$folder/measure.json"
}
NEED_MODEL=0
train_done || NEED_MODEL=1
for E in $(jlist validate.epochs); do val_done "$E" || NEED_MODEL=1; done
for i in $(seq 0 $((N_BENCH - 1))); do bench_done "$(jget "bench.runs.$i.tag")" || NEED_MODEL=1; done

# ---- 1. bitsandbytes (training only) ----------------------------------------------------------------------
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
if train_done; then
  say "학습이 이미 끝나 bitsandbytes 는 건너뜁니다"
else
  t0=$(date +%s); TRIED="[]"; BNB_VERSION=""
  for i in $(seq 0 $(( $(jget bitsandbytes | "$PY" -c 'import json,sys; print(len(json.load(sys.stdin)))') - 1 ))); do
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
    if [ "$CRC" = "0" ]; then   # the kw.train_lora QLoRA path end to end on the tiny model (load, LoRA, GC, backward, save, bf16 reload)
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
if [ "$NEED_MODEL" = "0" ]; then
  say "남은 GPU 단계가 없어 8B 가중치를 받지 않습니다"
elif [ -f "$MODEL_DIR/.q21a_verified" ] && [ -f "$KEEP/assets.json" ]; then
  say "8B 가중치가 이미 확인돼 있습니다: $MODEL_DIR"
else
  t0=$(date +%s); mkdir -p "$MODEL_DIR"
  REPO_ID="$(jget model.repo)"; REV="$(jget model.revision)"
  # Heartbeat only while the byte count grows: a silent stall stops the log, so the autopilot hang check (20 min)
  # can fire. Each download command also has a wall-clock cap (DL_TIMEOUT); a stall ends as a failed download.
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
  "$PY" - "$CFG" "$MODEL_DIR" "$KEEP/assets.json" <<'EOF'
import hashlib, json, sys, time
from pathlib import Path
cfg, model_dir, out = json.load(open(sys.argv[1]))["model"], Path(sys.argv[2]), Path(sys.argv[3])
def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()
problems, files = [], {}
for name, want in sorted(cfg["safetensors_sha256"].items()):
    path = model_dir / name
    if not path.is_file():
        problems.append(f"missing {name}")
        continue
    files[name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    if files[name]["sha256"] != want:
        problems.append(f"sha256 {name}")
extra = sorted(p.name for p in model_dir.glob("*.safetensors") if p.name not in cfg["safetensors_sha256"])
if extra:
    problems.append(f"unexpected weight files {extra}")
total = sum(f["bytes"] for f in files.values())
if total != cfg["safetensors_bytes"]:
    problems.append(f"safetensors bytes {total} != {cfg['safetensors_bytes']}")
index_total = None
try:
    index_total = json.loads((model_dir / "model.safetensors.index.json").read_text())["metadata"]["total_size"]
except (OSError, ValueError, KeyError) as exc:
    problems.append(f"index: {exc}")
if index_total != cfg["index_total_size"]:
    problems.append(f"index total_size {index_total} != {cfg['index_total_size']}")
license_value = None
try:
    lines = (model_dir / "README.md").read_text(encoding="utf-8").splitlines()
    if lines and lines[0].strip() == "---":
        for line in lines[1:]:
            if line.strip() == "---":
                break
            if line.split(":", 1)[0].strip() == "license":
                license_value = line.split(":", 1)[1].strip()
except OSError as exc:
    problems.append(f"README: {exc}")
if license_value != cfg["license"]:
    problems.append(f"license {license_value!r} != {cfg['license']!r}")
config = {}
try:
    config = json.loads((model_dir / "config.json").read_text())
except (OSError, ValueError) as exc:
    problems.append(f"config: {exc}")
text_cfg = config.get("text_config", {})
others = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(model_dir.iterdir())
          if p.is_file() and p.suffix in (".json", ".txt", ".md", ".jinja")}
record = {"ok": not problems, "problems": problems, "repo": cfg["repo"], "revision": cfg["revision"],
          "local_dir": str(model_dir), "license": license_value, "license_source": "README.md front matter",
          "index_total_size": index_total, "safetensors_bytes": total, "safetensors": files, "other_files": others,
          "model_type": config.get("model_type"), "architectures": config.get("architectures"),
          "num_hidden_layers": text_cfg.get("num_hidden_layers"), "hidden_size": text_cfg.get("hidden_size"),
          "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(("가중치 확인: 이상 없음" if not problems else "가중치 확인 실패: " + "; ".join(problems)) +
      f" · {total:,} 바이트 · 인덱스 {index_total} · 라이선스 {license_value}")
sys.exit(0 if not problems else 1)
EOF
  VRC=$?
  step verify_weights "$VRC" "$(since "$t0")"
  if [ "$VRC" != "0" ]; then
    rm -rf "$MODEL_DIR"          # a retry downloads everything again instead of trusting a damaged folder
    incomplete "weights"
  fi
  touch "$MODEL_DIR/.q21a_verified"
fi

# ---- 3. fold 0 training, 4-bit QLoRA ------------------------------------------------------------------------
if train_done; then
  say "학습이 이미 끝났습니다: $NAME"
else
  t0=$(date +%s)
  say "fold $FOLD 학습 시작: $NAME ($(jget train.args)) · bitsandbytes $BNB_DIR"
  smi_start "$RUN/smi_train.csv"
  KW_DETACH=0 KW_MODEL="$MODEL_DIR" KW_TAG="$(jget train.kw_tag)" KW_TRAIN_ARGS="$(jget train.args)" KW_FOLDS="$KW_FOLDS" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$BNB_DIR${PYTHONPATH:+:$PYTHONPATH}" \
    bash colab/run_expB.sh "$FOLD" 2>&1 | tee -a "$RUN/train.log"
  TRC=${PIPESTATUS[0]}
  smi_stop
  step train "$TRC" "$(since "$t0")"
  cp "$RUN/train.log" "$KEEP/train.log" 2>/dev/null
  if ! train_done; then
    if grep -qaE 'OutOfMemoryError|CUDA out of memory' "$RUN/train.log"; then
      touch "$KEEP/train_oom"
      say "학습이 GPU 메모리 부족으로 멈췄습니다. 다른 설정으로 바꾸지 않고 여기서 끝냅니다(체크포인트는 $MIRROR)"
      finish "FAILED train_oom"; exit 1
    fi
    if grep -qa '^중단:' "$RUN/train.log"; then finish "FAILED train_refused"; exit 1; fi    # wrong checkpoint / settings
    incomplete "train_rc$TRC"                                                                   # a retry resumes
  fi
fi
"$PY" - "$( [ -f "$RUN/training_summary.json" ] && echo "$RUN/training_summary.json" || echo "$MIRROR/training_summary.json")" \
  "$(jget train.expected_trainable_parameters)" <<'EOF' 2>&1 | while read -r line; do say "$line"; done
import json, sys
s, want = json.load(open(sys.argv[1])), int(sys.argv[2])
got = s.get("trainable_parameters")
print(f"학습 파라미터 {got:,} (기대 {want:,}{', 다름' if got != want else ''}) · 스텝 {s.get('optimizer_steps')} · "
      f"{(s.get('training_seconds') or 0) / 60:.0f}분 · 최대 메모리 {s.get('peak_memory_gib_last_session')}")
EOF

# ---- 4. bf16 header-only validation of fold 0, epochs 1..3 (no forcing) ---------------------------------------
for E in $(jlist validate.epochs); do
  OUT_NAME="val_e${E}_$VTAG"
  if val_done "$E"; then say "$OUT_NAME: 이미 있습니다"; continue; fi
  if ! ensure_adapter "$E"; then say "$OUT_NAME: 에폭 $E 어댑터가 없습니다"; step "val_e$E" 2 0; continue; fi
  t0=$(date +%s)
  say "$OUT_NAME: fold $FOLD 머리줄만 $(jget validate.max_new_tokens)토큰, 강제 없음, 배치 $(jget validate.batch_size), bf16"
  "$PY" tools/q21_measure.py -- --folds-file "$KW_FOLDS" --fold "$FOLD" --model "$MODEL_DIR" --adapter "$RUN/epoch-$E" \
    --out "$RUN/$OUT_NAME" --max-new-tokens "$(jget validate.max_new_tokens)" --batch-size "$(jget validate.batch_size)" \
    --log-file "$KW_PERSIST/experiments_log.jsonl" --notes "colab $TAG $NAME $OUT_NAME code=$(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)" 2>&1
  VRC=$?
  keep_copy "$RUN/$OUT_NAME" "$RESULTS/$OUT_NAME"
  step "val_e$E" "$VRC" "$(since "$t0")"
done

# ---- 5. bench200: time and peak memory, epoch-3 adapter, v1b thresholds forced --------------------------------
V1B="$(jget bench.header_thresholds)"
BENCH_LEFT=0
for i in $(seq 0 $((N_BENCH - 1))); do bench_done "$(jget "bench.runs.$i.tag")" || BENCH_LEFT=1; done
if [ "$BENCH_LEFT" = "0" ]; then
  say "bench200: 모든 판이 이미 있습니다"
elif ensure_adapter "$BE"; then
  for i in $(seq 0 $((N_BENCH - 1))); do
    RTAG="$(jget "bench.runs.$i.tag")"; RBS="$(jget "bench.runs.$i.batch_size")"; RPOOL="$(jget "bench.runs.$i.pool_below")"
    OUT_NAME="bench200_e${BE}_$RTAG"
    if bench_done "$RTAG"; then say "$OUT_NAME: 이미 있습니다"; continue; fi
    if [ -e "$RUN/$OUT_NAME" ] || [ -e "$RESULTS/$OUT_NAME" ]; then
      # An interrupted timing run: start over, so wall time and peak memory come from one uninterrupted process.
      say "$OUT_NAME: 끊긴 이전 실행을 지우고 처음부터 잽니다"; rm -rf "$RUN/$OUT_NAME" "$RESULTS/$OUT_NAME"
    fi
    t0=$(date +%s)
    say "$OUT_NAME: bench200 전체 생성, 배치 $RBS, pool_below $RPOOL, v1b 임계값 강제"
    KW_HEADER_THRESHOLDS="$V1B" "$PY" tools/q21_measure.py --abort-on-oom -- --input-dir "$KW_DATA_DIR/val/bench200" --no-score \
      --model "$MODEL_DIR" --adapter "$RUN/epoch-$BE" --out "$RUN/$OUT_NAME" --batch-size "$RBS" --pool-below "$RPOOL" \
      --log-file "$KW_PERSIST/experiments_log.jsonl" --notes "colab $TAG $NAME $OUT_NAME code=$(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)" 2>&1
    BRC=$?
    keep_copy "$RUN/$OUT_NAME" "$RESULTS/$OUT_NAME"
    step "$RTAG" "$BRC" "$(since "$t0")"
  done
else
  say "bench200: 에폭 $BE 어댑터가 없어 건너뜁니다"; step bench_adapter 2 0
fi

# ---- 6. Korean sentences of 25 photos + Hanja / looping / thinking counts ------------------------------------
t0=$(date +%s); SRC=""
for i in $(seq 0 $((N_BENCH - 1))); do
  F="$RESULTS/bench200_e${BE}_$(jget "bench.runs.$i.tag")"
  if [ -f "$F/summary.json" ] && [ -f "$F/raw.jsonl" ]; then SRC="$F/raw.jsonl"; break; fi
done
if [ -n "$SRC" ]; then
  echo "$SRC" > "$KEEP/texts_source.txt"
  "$PY" tools/q21_judge.py texts --raw "$SRC" --n "$(jget texts.n)" --out "$KEEP/korean25.txt" --json "$KEEP/text_checks.json" 2>&1
  step texts "$?" "$(since "$t0")"
else
  say "끝난 bench200 출력이 없어 문장 점검을 건너뜁니다"; step texts 2 0
fi

# ---- 7. fold-0 AP (for reference; the verdict is tools/q21_judge.py ap on the Mac) ------------------------------
t0=$(date +%s); AP_ARGS=()
for E in $(jlist validate.epochs); do
  [ -f "$RESULTS/val_e${E}_$VTAG/raw.jsonl" ] && AP_ARGS+=(--run "8B_e$E=$RESULTS/val_e${E}_$VTAG/raw.jsonl")
done
B4="$KW_PERSIST/runs/expB_${KW_FMT}_f${FOLD}/val_e3/raw.jsonl"
[ -f "$B4" ] && AP_ARGS+=(--run "4B_e3=$B4" --baseline 4B_e3)
if [ "${#AP_ARGS[@]}" -gt 0 ]; then
  "$PY" tools/q21_judge.py ap --fold "$FOLD" --folds-file "$KW_FOLDS" "${AP_ARGS[@]}" --json "$KEEP/ap_fold0.json" > "$KEEP/ap_fold0.md" 2>&1
  step ap "$?" "$(since "$t0")"
  head -n 8 "$KEEP/ap_fold0.md"
fi

MISSING=""
for E in $(jlist validate.epochs); do val_done "$E" || MISSING="${MISSING:+$MISSING,}val_e$E"; done
for i in $(seq 0 $((N_BENCH - 1))); do
  RTAG="$(jget "bench.runs.$i.tag")"; bench_done "$RTAG" || MISSING="${MISSING:+$MISSING,}$RTAG"
done
[ -z "$MISSING" ] || incomplete "$MISSING"
finish OK
