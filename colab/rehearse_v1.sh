#!/usr/bin/env bash
# v1 쌍 리허설 (Colab L4, 관문 B 의 L4 항목과 Q3 확인). 설정은 colab/v1/<tag>.json 에 적는다.
#
#   bash colab/rehearse_v1.sh <tag>            분리 프로세스로 띄운다 (autopilot 의 rehearse:<tag> 작업이 부르는 방식)
#   bash colab/rehearse_v1.sh <tag> status     진행 상황
#   KW_DETACH=0 bash colab/rehearse_v1.sh <tag>  셀에서 바로 돌린다
#
# 하는 일 (차례대로, 결과는 사진 없이 $KW_PERSIST/rehearsal/<tag>/ 에 남고 마지막에 DONE 을 쓴다)
#  1. 어댑터 준비: $KW_RUNS/<adapter_run>/epoch-<epoch>. 없으면 보관 폴더의 epoch-<epoch>.tar 에서 풀고,
#     그것도 없으면 그 에폭 끝의 step 체크포인트 tar 에서 어댑터를 꺼내 kw_train_meta.json 을 에폭 값으로 고쳐 쓴다
#     (kw/train_lora.py 는 에폭 어댑터를 저장한 직후 같은 상태로 체크포인트를 저장한다). 그 뒤
#     adapter_model.safetensors 의 sha256 이 설정의 adapter_sha256(맥 ZIP 에 든 것)과 같아야 한다.
#  2. Q3 확인 (설정에 forced 가 있으면): fold 마다 그 fold 어댑터로 머리줄만(47토큰) 임계값을 강제해 생성하고,
#     tools/forced_exactness.py 로 강제하지 않은 검증 실행(val_e<epoch>)의 오프라인 판정과 비교한다.
#  3. 제출 폴더 두 개(normal, min)를 tools/assemble_submission.py 로 조립한다. 맥에서 ZIP 을 만들 때와 같은
#     모델·어댑터·프롬프트·법령·wheelhouse·kw_config 이다. 폴더의 모든 파일 sha256 목록을 남긴다(맥 ZIP 과 대조).
#  4. main.py 실행: kit10(normal), bench200 normal 두 번, bench200 min 한 번. 종료 코드, 초, 형식 점검.
#  5. 비교: normal 두 번의 출력이 바이트까지 같은지, normal 과 min 의 위험 코드·위험성 수준이 사진마다 같은지,
#     bench200 normal 의 머리줄이 강제하지 않은 bench200 실행의 오프라인 판정과 같은지(forced_exactness).
set -uo pipefail

TAG="${1:?설정 이름(colab/v1/<tag>.json)을 주세요}"
MODE="${2:-start}"
KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export KW_RAW_DIR="${KW_RAW_DIR:-/content}"
export KW_DATA_DIR="${KW_DATA_DIR:-/content/kw_data}"
KW_RUNS="${KW_RUNS:-/content/runs}"
if [ -z "${KW_PERSIST:-}" ]; then
  if [ -d /content/drive/MyDrive/kwater ]; then KW_PERSIST=/content/drive/MyDrive/kwater/expB; else KW_PERSIST=/content/persist; fi
fi
export KW_PERSIST KW_RUNS
PY="${PY:-python3}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
CFG="$KW_REPO/colab/v1/$TAG.json"
WORK="$KW_RUNS/rehearse_$TAG"
LOG="$KW_RUNS/rehearse_$TAG.log"
PID_FILE="$KW_RUNS/rehearse_$TAG.pid"
KEEP="$KW_PERSIST/rehearsal/$TAG"
BASE="$KW_RAW_DIR/kwater-baseline"

alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }
case "$MODE" in
  status)
    if alive; then echo "상태: 리허설 중 (pid $(cat "$PID_FILE"))"; else echo "상태: 리허설 프로세스 없음"; fi
    [ -f "$LOG" ] && tail -n 12 "$LOG"; [ -f "$KEEP/DONE" ] && cat "$KEEP/DONE"; exit 0 ;;
  start|__body) ;;
  *) echo "모르는 동작: $MODE (start, status)"; exit 2 ;;
esac
[ -f "$CFG" ] || { echo "설정 파일이 없습니다: $CFG"; exit 2; }
mkdir -p "$KW_RUNS"

if [ "$MODE" = "start" ] && [ "${KW_DETACH:-1}" != "0" ]; then
  if alive; then echo "이미 리허설 중입니다 (pid $(cat "$PID_FILE"))"; exit 0; fi
  if command -v setsid >/dev/null 2>&1; then
    nohup setsid bash "$0" "$TAG" __body >> "$LOG" 2>&1 < /dev/null &
  else
    nohup bash "$0" "$TAG" __body >> "$LOG" 2>&1 < /dev/null &
  fi
  echo $! > "$PID_FILE"
  echo "리허설을 분리 프로세스로 띄웠습니다 (pid $(cat "$PID_FILE")). 로그: $LOG"
  exit 0
fi

cd "$KW_REPO"
rm -rf "$WORK"; mkdir -p "$WORK" "$KEEP" /content/scratch
rm -f "$KEEP/DONE"
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
jget() { "$PY" -c 'import json,sys; v=json.load(open(sys.argv[1]));
for k in sys.argv[2].split("."): v=v[k]
print(v if isinstance(v,str) else json.dumps(v, ensure_ascii=False))' "$CFG" "$1"; }

ADAPTER_RUN="$(jget adapter_run)"; EPOCH="$(jget epoch)"; WANT_SHA="$(jget adapter_sha256)"
PROMPT="$KW_REPO/$(jget prompt)"
# Q21: an 8B candidate names its base model folder (downloaded and checked by colab/session_q21b/c.sh in this
# runtime); without the key the 4B baseline model is used as before.
BASE_MODEL="$(jget base_model_dir 2>/dev/null || true)"; [ -n "$BASE_MODEL" ] || BASE_MODEL="$BASE/base_model"
[ -f "$BASE_MODEL/config.json" ] || { echo "{\"ok\": false, \"reason\": \"base model missing: $BASE_MODEL\"}" > "$KEEP/summary.json"; echo "FAILED base model" > "$KEEP/DONE"; say "중단: 기반 모델이 없습니다 ($BASE_MODEL)"; exit 1; }
say "리허설 $TAG 시작: 어댑터 $ADAPTER_RUN epoch-$EPOCH, 프롬프트 $(basename "$PROMPT"), 코드 $(cat "$KW_REPO/BUNDLE_COMMIT" 2>/dev/null || echo unknown)"
"$PY" - > "$WORK/env.json" <<'EOF'
import json, platform, subprocess
info = {"python": platform.python_version()}
try:
    import torch, transformers, peft
    info.update(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                transformers=transformers.__version__, peft=peft.__version__)
except Exception as exc:                       # noqa: BLE001
    info["import_error"] = repr(exc)
try:
    info["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                        capture_output=True, text=True, timeout=30).stdout.strip()
except Exception as exc:                       # noqa: BLE001
    info["nvidia_smi"] = repr(exc)
print(json.dumps(info))
EOF
say "환경: $(cat "$WORK/env.json")"

# ---- 1. adapter ----------------------------------------------------------------------------------------
RUN="$KW_RUNS/$ADAPTER_RUN"; ADAPTER="$RUN/epoch-$EPOCH"; MIRROR="$KW_PERSIST/ckpt/$ADAPTER_RUN"
mkdir -p "$RUN"
if [ ! -f "$ADAPTER/adapter_model.safetensors" ] && [ -f "$MIRROR/epoch-$EPOCH.tar" ]; then
  say "어댑터를 보관 폴더에서 풉니다: $MIRROR/epoch-$EPOCH.tar"; tar -xf "$MIRROR/epoch-$EPOCH.tar" -C "$RUN"
fi
if [ ! -f "$ADAPTER/adapter_model.safetensors" ]; then
  say "epoch-$EPOCH.tar 가 없어 체크포인트에서 어댑터를 꺼냅니다"
  "$PY" - "$MIRROR" "$RUN" "$EPOCH" <<'EOF' || { say "어댑터를 만들지 못했습니다"; }
import json, shutil, sys, tarfile, tempfile
from pathlib import Path
mirror, run, epoch = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
for tar_path in sorted(mirror.glob("step-*.tar"), reverse=True):
    with tempfile.TemporaryDirectory(dir="/content/scratch") as tmp, tarfile.open(tar_path) as tar:
        tar.extractall(tmp)
        step = next(Path(tmp).iterdir())
        state = json.loads((step / "state.json").read_text())
        hit = [h for h in state["history"] if h["epoch"] == epoch]
        if not hit or hit[0]["global_step"] != state["global_step"]:
            continue
        meta = json.loads((step / "kw_train_meta.json").read_text())
        meta.update(epoch=epoch, train_loss=hit[0]["train_loss"])
        out = run / f"epoch-{epoch}"
        out.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_model.safetensors", "adapter_config.json", "README.md"):
            shutil.copyfile(step / name, out / name)
        (out / "kw_train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{tar_path.name} -> {out}")
        break
else:
    sys.exit("no checkpoint tar ends that epoch")
EOF
fi
GOT_SHA="$(sha256sum "$ADAPTER/adapter_model.safetensors" 2>/dev/null | cut -d' ' -f1)"
say "어댑터 sha256 $GOT_SHA (기대 $WANT_SHA)"
# "any": the adapter was trained in this same runtime (8B, session q21b_all) and the Mac ZIP is built afterwards from
# the same Drive epoch tar; the sha256 is recorded (adapter_sha256.txt) and checked against the ZIP on the Mac.
if [ -z "$GOT_SHA" ] || { [ "$WANT_SHA" != "any" ] && [ "$GOT_SHA" != "$WANT_SHA" ]; }; then
  echo "{\"ok\": false, \"reason\": \"adapter sha256 mismatch\", \"got\": \"$GOT_SHA\"}" > "$KEEP/summary.json"
  cp "$WORK/env.json" "$KEEP/"; echo "FAILED adapter" > "$KEEP/DONE"; say "중단: 어댑터가 맥의 것과 다릅니다"; exit 1
fi
sha256sum "$ADAPTER"/* > "$WORK/adapter_sha256.txt"

# ---- 2. Q3: header-only forced runs on the validation folds -------------------------------------------
FORCED_FOLDS="$(jget forced.folds 2>/dev/null || echo '[]')"
FORCED_EPOCH="$(jget forced.epoch 2>/dev/null || echo "$EPOCH")"
for K in $(echo "$FORCED_FOLDS" | "$PY" -c 'import json,sys; print(" ".join(str(k) for k in json.load(sys.stdin)))'); do
  THR="$(jget "forced.thresholds.f$K")"
  echo "$THR" > "$WORK/thr_f$K.json"
  say "Q3: fold $K 머리줄만 강제 (임계값 $THR)"
  KW_DETACH=0 KW_HEADER_THRESHOLDS="$THR" KW_OUT_TAG=forced47 KW_INFER_ARGS="--max-new-tokens 47" \
    bash colab/run_infer_val.sh "$K" "$FORCED_EPOCH" 2>&1
  UNFORCED="$KW_PERSIST/runs/expB_v1h_v1c_f$K/val_e$FORCED_EPOCH/raw.jsonl"
  FORCED="$KW_RUNS/expB_v1h_v1c_f$K/val_e${FORCED_EPOCH}_forced47/raw.jsonl"
  "$PY" tools/forced_exactness.py --raw "$UNFORCED" --thresholds "$WORK/thr_f$K.json" --forced "$FORCED" \
    --json "$WORK/forced_exactness_f$K.json" > "$WORK/forced_exactness_f$K.txt" 2>&1
  say "Q3 fold $K: 종료 코드 $? · $(tail -n 3 "$WORK/forced_exactness_f$K.txt" | tr '\n' ' ')"
done

# ---- 3. submission folders -------------------------------------------------------------------------------
FUSION_SRC="$(jget fusion_probe_src 2>/dev/null || true)"    # A·B fusion: the probe .npz to ship (absolute path)
FUSION_ARGS=()
if [ -n "$FUSION_SRC" ]; then
  [ -f "$FUSION_SRC" ] || { echo "{\"ok\": false, \"reason\": \"fusion probe missing: $FUSION_SRC\"}" > "$KEEP/summary.json"; echo "FAILED fusion probe" > "$KEEP/DONE"; say "중단: 결합 프로브가 없습니다 ($FUSION_SRC)"; exit 1; }
  FUSION_ARGS=(--fusion-probe "$FUSION_SRC")
  say "A·B 결합 프로브: $FUSION_SRC (sha256 $(sha256sum "$FUSION_SRC" | cut -d' ' -f1))"
fi
# Variants to assemble and run: config "rehearse_variants" (default normal and min). A candidate that is only
# submitted with normal sentences (v1c) skips the min folder, its bench run and the pair comparison.
VARIANTS="$(jget rehearse_variants 2>/dev/null | "$PY" -c 'import json,sys; print(" ".join(json.load(sys.stdin)))' 2>/dev/null)"
[ -n "$VARIANTS" ] || VARIANTS="normal min"
say "조립·실행할 판: $VARIANTS"
CASELIB_SRC="$(jget caselib_src 2>/dev/null || true)"     # text mode caselib: the casebook to ship (repo-relative)
CASELIB_ARGS=()
[ -n "$CASELIB_SRC" ] && CASELIB_ARGS=(--caselib "$KW_REPO/$CASELIB_SRC")
for VARIANT in $VARIANTS; do
  CONF="$(jget "config.$VARIANT")"
  VARIANT_CASELIB=()
  case "$CONF" in *'"caselib_file"'*) VARIANT_CASELIB=(${CASELIB_ARGS[@]+"${CASELIB_ARGS[@]}"}) ;; esac
  SUB="/content/sub_v1_$VARIANT"
  chmod -R u+w "$SUB" 2>/dev/null || true
  env -u KW_RAW_DIR -u KW_DATA_DIR "$PY" tools/assemble_submission.py --out "$SUB" --force --link hard \
    --model-dir "$BASE_MODEL" --adapter-dir "$ADAPTER" --prompt "$PROMPT" --laws "$BASE/assets/laws.jsonl" \
    --wheelhouse "$BASE/wheelhouse" --assets-json "$KW_REPO/$(jget assets_json)" --readme "$KW_REPO/$(jget readme)" \
    ${FUSION_ARGS[@]+"${FUSION_ARGS[@]}"} ${VARIANT_CASELIB[@]+"${VARIANT_CASELIB[@]}"} --config-json "$CONF" > "$WORK/assemble_$VARIANT.log" 2>&1
  if [ ! -f "$SUB/main.py" ]; then
    cat "$WORK/assemble_$VARIANT.log"; cp "$WORK"/*.log "$WORK"/*.json "$KEEP/" 2>/dev/null
    echo "FAILED assemble $VARIANT" > "$KEEP/DONE"; say "중단: $VARIANT 조립 실패"; exit 1
  fi
  ( cd "$SUB" && find . -type f | LC_ALL=C sort | xargs -d '\n' sha256sum ) > "$WORK/folder_sha256_$VARIANT.txt"
  chmod -R a-w "$SUB"
  say "조립 $VARIANT: $(wc -l < "$WORK/folder_sha256_$VARIANT.txt")개 파일 · kw_config $(cat "$SUB/kw_config.json" | tr -d '\n' | cut -c1-300)"
done

# ---- 4. main.py runs -------------------------------------------------------------------------------------
KIT_INPUT=/content/kwater-local-kit/sample-input
BENCH_INPUT="$KW_DATA_DIR/val/bench200"
run() {  # $1=name $2=variant $3=input
  local O="$WORK/out_$1" D="$WORK/dbg_$1"; rm -rf "$O" "$D"; mkdir -p "$O" "$D"
  local t0 smi=""; t0=$(date +%s)
  command -v nvidia-smi >/dev/null 2>&1 && { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$WORK/smi_$1.csv" 2>/dev/null & smi=$!; }
  ( cd "/content/sub_v1_$2" && HOME=/content/scratch TMPDIR=/content/scratch KWATER_SEED=42 PYTHONHASHSEED=42 \
    KW_DEBUG_DIR="$D" timeout 3000 "$PY" main.py --input-dir "$3" --output-dir "$O" ) 2>&1 | tee "$WORK/run_$1.log"
  local rc=${PIPESTATUS[0]} t1; t1=$(date +%s)
  [ -n "$smi" ] && { kill "$smi" 2>/dev/null; wait "$smi" 2>/dev/null; }
  local peak; peak="$(sort -n "$WORK/smi_$1.csv" 2>/dev/null | tail -n 1)"; [ -n "$peak" ] || peak=null
  "$PY" -m kw.formatcheck --input-dir "$3" --output-dir "$O" --codes major --json "$WORK/fc_$1.json" > "$WORK/fc_$1.txt" 2>&1
  echo "{\"name\": \"$1\", \"variant\": \"$2\", \"input\": \"$3\", \"rc\": $rc, \"seconds\": $((t1 - t0)), \"nvidia_smi_peak_mib\": $peak}" >> "$WORK/runs.jsonl"
  say "RUN $1 ($2): 종료 코드 $rc · $((t1 - t0))초 · 최대 ${peak}MiB · $(head -n 1 "$WORK/fc_$1.txt")"
}
# Config "rehearse_kit10" (default true) and "rehearse_bench_normal_runs" (default 2): an equivalence check of new
# runtime code against an earlier rehearsal needs one bench200 normal run and no kit run.
KIT10="$(jget rehearse_kit10 2>/dev/null || echo true)"; N_NORMAL="$(jget rehearse_bench_normal_runs 2>/dev/null || echo 2)"
[ "$KIT10" = "false" ] || { [ -d "$KIT_INPUT" ] && run kit10 normal "$KIT_INPUT"; }
[ -f "$BENCH_INPUT/manifest.jsonl" ] || "$PY" -m kw.evalinput build > "$WORK/evalinput.log" 2>&1
run bench_normal_a normal "$BENCH_INPUT"
[ "$N_NORMAL" -ge 2 ] && run bench_normal_b normal "$BENCH_INPUT"
case " $VARIANTS " in *" min "*) run bench_min_a min "$BENCH_INPUT" ;; esac

# ---- 5. comparisons ----------------------------------------------------------------------------------------
UNFORCED_BENCH="$KW_PERSIST/runs/$ADAPTER_RUN/bench200_e$EPOCH/raw.jsonl"
if [ -z "$FUSION_SRC" ] && [ -f "$UNFORCED_BENCH" ] && [ -f "$WORK/dbg_bench_normal_a/raw.jsonl" ]; then
  # (with fusion the unforced bench run has no probe_probs; the Mac compares recorded probe_probs instead)
  echo "$(jget config.normal)" > "$WORK/kw_config_normal.json"
  "$PY" tools/forced_exactness.py --raw "$UNFORCED_BENCH" --thresholds "$WORK/kw_config_normal.json" \
    --forced "$WORK/dbg_bench_normal_a/raw.jsonl" --json "$WORK/forced_exactness_bench.json" > "$WORK/forced_exactness_bench.txt" 2>&1
fi
"$PY" - "$WORK" "$CFG" > "$WORK/summary.json" <<'EOF'
import json, sys
from pathlib import Path
work, cfg = Path(sys.argv[1]), json.load(open(sys.argv[2]))
def lines(name):
    p = work / f"out_{name}" / "submission.jsonl"
    return {json.loads(l)["image_id"]: json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()} if p.is_file() else {}
def risk(line):
    return {c: (h or {}).get("risk_level") for c, h in sorted((line.get("hazards") or {}).items())}
runs = [json.loads(l) for l in (work / "runs.jsonl").read_text().splitlines() if l.strip()]
for r in runs:
    fc = work / f"fc_{r['name']}.json"
    r["formatcheck"] = json.loads(fc.read_text()) if fc.is_file() else None
a, b, m = lines("bench_normal_a"), lines("bench_normal_b"), lines("bench_min_a")
pa, pb = work / "out_bench_normal_a" / "submission.jsonl", work / "out_bench_normal_b" / "submission.jsonl"
same_bytes = pa.is_file() and pb.is_file() and pa.read_bytes() == pb.read_bytes()
pair_diff = [i for i in a if sorted((a[i].get("hazards") or {})) != sorted((m.get(i, {}).get("hazards") or {})) or risk(a[i]) != risk(m.get(i, {}))]
codes = {}
for line in a.values():
    for c in (line.get("hazards") or {}):
        codes[c] = codes.get(c, 0) + 1
paired = bool(m)   # no min run when rehearse_variants leaves it out
out = {"tag": cfg.get("tag"), "runs": runs, "repro_identical_bytes": same_bytes, "pair_n": len(a) if paired else None,
       "pair_missing_in_min": len(set(a) - set(m)) if paired else None,
       "pair_code_or_risk_differs": len(pair_diff) if paired else None, "pair_differs_ids": pair_diff[:20] if paired else None,
       "bench_normal_code_counts": codes,
       "bench_normal_photos_with_codes": sum(1 for l in a.values() if l.get("hazards"))}
for name in ("forced_exactness_bench",) + tuple(p.stem for p in sorted(work.glob("forced_exactness_f*.json"))):
    p = work / f"{name}.json"
    if p.is_file():
        out[name] = json.loads(p.read_text())
print(json.dumps(out, ensure_ascii=False, indent=1))
EOF
say "요약: $(head -c 1500 "$WORK/summary.json" | tr '\n' ' ')"

# ---- keep (no photos: outputs, logs, hashes) ----------------------------------------------------------------
for f in "$WORK"/*.json "$WORK"/*.jsonl "$WORK"/*.txt "$WORK"/*.log; do [ -f "$f" ] && cp "$f" "$KEEP/"; done
for d in "$WORK"/out_* "$WORK"/dbg_*; do [ -d "$d" ] && mkdir -p "$KEEP/$(basename "$d")" && cp "$d"/*.jsonl "$KEEP/$(basename "$d")/" 2>/dev/null; done
cp "$LOG" "$KEEP/rehearse.log" 2>/dev/null || true
date -u +%Y-%m-%dT%H:%M:%SZ > "$KEEP/DONE"
say "끝: $KEEP"
