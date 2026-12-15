#!/usr/bin/env bash
# External-data (AI Hub 71407 selection) 27B run on a rented GPU server: no Colab, no Hugging Face jobs.
# Procedure, gates and memory notes: 03_계획/다음학습_설계/외부데이터_실행절차.md. Every step is skipped when its result
# is already there, so the same command continues after a stop (kw.train_lora resumes from runs/<name>/ckpt).
#
# Layout under KW_SRV_ROOT (made by hand, 외부데이터_실행절차.md 2절):
#   kw/                    code bundle (git archive of branch next-train; BUNDLE_COMMIT inside)
#   kw_data/val/           provided photos as JPEG copies + idmap.csv + all/truth.jsonl (kw.evalinput layout)
#   kw_data/train_fmt/v1h_v1c/train.jsonl
#   ext/head_labels.jsonl ext/train_ext.jsonl ext/crops/<sample_id>.jpg   (02_검증/외부데이터_라벨링_20261130 outputs)
#   ext/manifest_mac.json  (optional) tools/ext27_check.py output made on the Mac; its sha256 block must match here
#   b0/adapter_f{0,1,2}_e3_bf16.tar   the current adapter set (HF-trained B0, 06_코드_big/dist/big27*/out)
#   models/Qwen3.8-27B     downloaded by step "model" (every file checked against the Hub's LFS sha256)
# Output: out/ (logs, steps.jsonl, ext_manifest.json, preflight, val/<tag>/raw.jsonl, gate_*.json, DONE),
#         runs/<name>/ (training folders), adapters/<name>_e3_bf16.tar (what comes back to the Mac).
#
# KW_SRV_PLAN   steps in order (default below). "all" (full training with the external photos) runs only when
#               out/gate_final.json says adopt, or with KW_SRV_FORCE_ALL=1 after the user decided on a gray verdict.
# KW_GPU_MODE   auto (default) | single (one GPU >= 70 GiB) | split (kw.gpu_split over every visible GPU)
# KW_SRV_DRYRUN 1 = print the commands and run nothing
set -uo pipefail
ROOT="${KW_SRV_ROOT:?KW_SRV_ROOT 를 정하세요 (외부데이터_실행절차.md 2절)}"
DRY="${KW_SRV_DRYRUN:-}"
PLAN="${KW_SRV_PLAN:-env model check preflight c0_f0 ext_f0 val_f0 gate0 ext_f1 val_f1 ext_f2 val_f2 gate adapters}"
PY="${KW_SRV_PYTHON:-python}"
cd "$ROOT/kw" || exit 2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export KW_DATA_DIR="$ROOT/kw_data" KW_RAW_DIR="$ROOT/kw_data" KW_QWEN35_MODEL=27b
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT="$ROOT/out"; RUNS="$ROOT/runs"; EXT="$ROOT/ext"; MODEL="$ROOT/models/Qwen3.8-27B"; FOLDS=splits/folds_v1_k3_seed42.json
mkdir -p "$OUT/val" "$RUNS" "$ROOT/adapters"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/steps.log"; }
step() { echo "{\"step\": \"$1\", \"rc\": $2, \"seconds\": $3, \"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$OUT/steps.jsonl"; say "STEP $1 rc $2 ${3}s"; }
since() { echo $(( $(date +%s) - $1 )); }
run() { echo "+ $*" >> "$OUT/commands.log"; echo "+ $*" >&2; [ -n "$DRY" ] && return 0; "$@"; }
die() { say "$1"; echo "FAILED $2" > "$OUT/DONE"; exit "${3:-1}"; }
rm -f "$OUT/DONE"
CODE=$(cat BUNDLE_COMMIT 2>/dev/null || echo unknown)

# GPU placement: one card >= 70 GiB as B0 (A100 80GB: 58.4 GiB reserved), or the model spread over several cards.
gpu_mode() {
  if [ -n "$DRY" ]; then case "${KW_GPU_MODE:-auto}" in split) echo split ;; *) echo single ;; esac; return; fi
  "$PY" - "${KW_GPU_MODE:-auto}" <<'PY'
import sys, torch
want = sys.argv[1]
n = torch.cuda.device_count()
total = [torch.cuda.get_device_properties(i).total_memory / 2 ** 30 for i in range(n)]
single = n >= 1 and total[0] >= 70
split = n >= 2 and sum(total) >= 80 and min(total) >= 20
if want == "single" and single or want == "auto" and single:
    print("single")
elif want in ("split", "auto") and split:
    print("split")
else:
    print(f"none GPU {n}장 {[round(t, 1) for t in total]} GiB: 70GiB 이상 한 장이나, 합 80GiB 이상(장당 20GiB 이상) 여러 장이 필요")
PY
}
MODE=$(gpu_mode)
case "$MODE" in
  single) MOD=() ;;
  split) MOD=(-m kw.gpu_split --) ;;
  *) die "GPU 부족: $MODE (외부데이터_실행절차.md 5절)" gpu 3 ;;
esac
pymod() { local m="$1"; shift; if [ "${#MOD[@]}" -eq 0 ]; then run "$PY" -m "$m" "$@"; else run "$PY" "${MOD[@]}" "$m" "$@"; fi; }
say "code $CODE, GPU mode $MODE, plan: $PLAN"

TRAIN_COMMON=(--model "$MODEL" --train-file "$KW_DATA_DIR/train_fmt/v1h_v1c/train.jsonl" --images jpeg
              --folds-file "$FOLDS" --ckpt-every 20 --keep 2 --log-file "$OUT/experiments_log.jsonl")
EXT_ARGS=(--ext-heads "$EXT/head_labels.jsonl" --ext-train "$EXT/train_ext.jsonl" --ext-images "$EXT/crops"
          --ext-image-mode crop)

train() {   # name holdout [extra args...]
  local name="$1" holdout="$2"; shift 2
  [ -f "$RUNS/$name/training_summary.json" ] && { say "$name: already trained"; return 0; }
  local t; t=$(date +%s)
  pymod kw.train_lora "${TRAIN_COMMON[@]}" --holdout "$holdout" --out "$RUNS/$name" \
    --notes "server ext27 $name code=$CODE" "$@" 2>&1 | tee -a "$OUT/train_$name.log"
  local rc=${PIPESTATUS[0]}; step "train_$name" "$rc" "$(since "$t")"
  [ "$rc" = 0 ] || die "training $name stopped (rc $rc); the same command resumes" "train_$name"
}

val() {     # tag fold adapter_dir (kw.infer_val writes summary.json last and continues a half-written raw.jsonl)
  local tag="$1" fold="$2" adapter="$3" v="$OUT/val/$1"
  [ -f "$v/summary.json" ] && { say "$tag: already validated"; return 0; }
  local t; t=$(date +%s)
  pymod kw.infer_val --folds-file "$FOLDS" --fold "$fold" --adapter "$adapter" --model "$MODEL" --out "$v" \
    --max-new-tokens header 2>&1 | tail -n 4 | tee -a "$OUT/val.log"
  local rc=${PIPESTATUS[0]}; step "val_$tag" "$rc" "$(since "$t")"
  [ "$rc" = 0 ] || die "validation $tag failed (rc $rc)" "val_$tag"
}

b0_unpack() {   # fold: the HF-trained B0 e3 adapter (bf16), unpacked once into b0/f<k>/epoch-3-bf16 (temp folder, then mv)
  local k="$1" d="$ROOT/b0/f$1"
  [ -d "$d/epoch-3-bf16" ] && return 0
  rm -rf "$d.tmp" && mkdir -p "$d.tmp" && run tar -xf "$ROOT/b0/adapter_f${k}_e3_bf16.tar" -C "$d.tmp" \
    && mkdir -p "$d" && run mv "$d.tmp/epoch-3-bf16" "$d/epoch-3-bf16" || die "b0 fold $k adapter missing or unreadable" b0
}

to_bf16() {     # run folder: epoch-3 -> epoch-3-bf16, the precision of the B0 adapters, so b0 / c0 / ext are read alike
  local src="$1/epoch-3" dst="$1/epoch-3-bf16"
  [ -f "$dst/adapter_model.safetensors" ] && return 0
  run "$PY" - "$src" "$dst" <<'PY' || die "bf16 conversion of $src failed" bf16
import shutil, sys, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
tmp = dst.with_name(dst.name + ".tmp")
if tmp.exists():
    shutil.rmtree(tmp)
tmp.mkdir(parents=True)
for f in src.iterdir():
    if f.name.endswith(".safetensors"):
        save_file({k: v.to(torch.bfloat16).contiguous() for k, v in load_file(str(f)).items()}, str(tmp / f.name),
                  metadata={"format": "pt"})
    elif f.is_file():
        shutil.copy2(f, tmp / f.name)
if dst.exists():
    shutil.rmtree(dst)
tmp.rename(dst)
PY
}

verdict() {   # gate file [default when dry and the file is absent]
  if [ ! -f "$1" ] && [ -n "$DRY" ]; then echo "${2:-continue}"; return; fi
  "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["verdict"])' "$1" 2>/dev/null || echo missing
}

for s in $PLAN; do
  case "$s" in
    env)
      t=$(date +%s)
      run "$PY" -c 'import sys, torch, transformers, peft, accelerate, fla
want = {"transformers": "5.2.0", "peft": "0.19.1", "accelerate": "1.10.1", "fla": "0.6.0"}
got = {"transformers": transformers.__version__, "peft": peft.__version__, "accelerate": accelerate.__version__, "fla": fla.__version__}
print("ENV", sys.version.split()[0], torch.__version__, torch.version.cuda, got,
      [(torch.cuda.get_device_name(i), round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)) for i in range(torch.cuda.device_count())])
bad = {k: (got[k], v) for k, v in want.items() if got[k] != v}
sys.exit(f"versions differ from colab/q35_requirements.lock: {bad}" if bad else 0)' 2>&1 | tee "$OUT/versions.txt"
      rc=${PIPESTATUS[0]}; step env "$rc" "$(since "$t")"; [ "$rc" = 0 ] || die "environment check failed" env ;;
    model)
      t=$(date +%s)
      HF_HUB_OFFLINE=0 run "$PY" -m kw.qwen35 download --out "$MODEL" --assets "$OUT/assets.json" 2>&1 | tail -n 3
      rc=${PIPESTATUS[0]}; step model "$rc" "$(since "$t")"; [ "$rc" = 0 ] || die "model download failed" model ;;
    check)
      t=$(date +%s)
      run "$PY" tools/ext27_check.py --heads "$EXT/head_labels.jsonl" --train "$EXT/train_ext.jsonl" --images "$EXT/crops" \
        --image-mode crop --json "$OUT/ext_manifest.json" 2>&1 | tail -n 30 | tee "$OUT/ext_check.log"
      rc=${PIPESTATUS[0]}
      if [ "$rc" = 0 ] && [ -z "$DRY" ] && [ -f "$EXT/manifest_mac.json" ]; then
        "$PY" -c 'import json,sys; a,b=(json.load(open(p))["sha256"] for p in sys.argv[1:]); sys.exit(0 if a==b else "sha256 differs from the Mac manifest: %s vs %s" % (a,b))' \
          "$EXT/manifest_mac.json" "$OUT/ext_manifest.json" || rc=4
      fi
      step check "$rc" "$(since "$t")"; [ "$rc" = 0 ] || die "external inputs failed the check" check ;;
    preflight)
      [ -f "$RUNS/preflight_ext_f0/preflight.json" ] && { say "preflight: done"; continue; }
      t=$(date +%s)
      pymod kw.train_lora "${TRAIN_COMMON[@]}" --holdout 0 --out "$RUNS/preflight_ext_f0" --preflight "${EXT_ARGS[@]}" \
        2>&1 | tail -n 12 | tee "$OUT/preflight.log"
      rc=${PIPESTATUS[0]}; step preflight "$rc" "$(since "$t")"; [ "$rc" = 0 ] || die "preflight failed (memory?)" preflight
      [ -z "$DRY" ] && cp "$RUNS/preflight_ext_f0/preflight.json" "$OUT/preflight_ext_f0.json" ;;
    c0_f0) train c0_f0 0 ;;
    ext_f[012]) k=${s#ext_f}; train "ext_f$k" "$k" "${EXT_ARGS[@]}" ;;
    val_f[012])
      k=${s#val_f}
      b0_unpack "$k"
      val "b0_f$k" "$k" "$ROOT/b0/f$k/epoch-3-bf16"
      to_bf16 "$RUNS/ext_f$k"
      val "ext_f$k" "$k" "$RUNS/ext_f$k/epoch-3-bf16"
      if [ "$k" = 0 ]; then to_bf16 "$RUNS/c0_f0"; val c0_f0 0 "$RUNS/c0_f0/epoch-3-bf16"; fi ;;
    gate0)
      [ -n "$DRY" ] || rm -f "$OUT/gate_fold0.json"
      t=$(date +%s)
      run "$PY" tools/ext27_gate.py fold0 --b0 "$OUT/val/b0_f0/raw.jsonl" --c0 "$OUT/val/c0_f0/raw.jsonl" \
        --ext "$OUT/val/ext_f0/raw.jsonl" --json "$OUT/gate_fold0.json" 2>&1 | tail -n 3
      step gate0 "${PIPESTATUS[0]}" "$(since "$t")"
      v=$(verdict "$OUT/gate_fold0.json" continue); say "fold-0 gate: $v"
      if [ "$v" != continue ]; then echo "STOPPED gate0 $v" > "$OUT/DONE"; say "stopped by the fold-0 gate ($v)"; exit 0; fi ;;
    gate)
      [ -n "$DRY" ] || rm -f "$OUT/gate_final.json"
      t=$(date +%s)
      run "$PY" tools/ext27_gate.py final --ext "0=$OUT/val/ext_f0/raw.jsonl" --ext "1=$OUT/val/ext_f1/raw.jsonl" \
        --ext "2=$OUT/val/ext_f2/raw.jsonl" --b0 "0=$OUT/val/b0_f0/raw.jsonl" --b0 "1=$OUT/val/b0_f1/raw.jsonl" \
        --b0 "2=$OUT/val/b0_f2/raw.jsonl" --json "$OUT/gate_final.json" 2>&1 | tail -n 3
      step gate "${PIPESTATUS[0]}" "$(since "$t")"
      say "final gate: $(verdict "$OUT/gate_final.json" gray)" ;;
    all)
      v=$(verdict "$OUT/gate_final.json" adopt)
      if [ "$v" != adopt ] && [ "${KW_SRV_FORCE_ALL:-}" != 1 ]; then
        die "full training needs the final verdict adopt (got $v) or KW_SRV_FORCE_ALL=1 after the user's decision" all 5
      fi
      train ext_all none "${EXT_ARGS[@]}" ;;
    adapters)
      for d in "$RUNS"/ext_f0 "$RUNS"/ext_f1 "$RUNS"/ext_f2 "$RUNS"/ext_all "$RUNS"/c0_f0; do
        name=$(basename "$d"); tarf="$ROOT/adapters/${name}_e3_bf16.tar"
        [ -d "$d/epoch-3" ] && [ ! -f "$tarf" ] || continue
        to_bf16 "$d"
        run tar -C "$d" -cf "$tarf.tmp" epoch-3-bf16 && run mv "$tarf.tmp" "$tarf"
      done
      [ -z "$DRY" ] && (cd "$ROOT/adapters" && sha256sum ./*.tar > SHA256SUMS 2>/dev/null || shasum -a 256 ./*.tar > SHA256SUMS) ;;
    *) die "unknown step $s" plan 2 ;;
  esac
done
echo "OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/DONE"
say "done"
