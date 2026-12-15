#!/usr/bin/env bash
# One model of the merge-then-quantize path on a plain Linux GPU server (not the HF sandbox, not Colab):
# merge the adapter into the bf16 original -> calibration rows -> ExLlamaV3 1.6.7 conversion at the current settings
# -> output check -> (fold 0-2 only) header-only validation of the held-out fold without adapter.
# Procedure, decision rule and what comes after: docs/27B_합친판_양자화.md. Every step is skipped when its result is
# already there, so the same command continues after a stop (the converter resumes from its work dir). The inputs are
# fingerprinted on the first run ($D/inputs.json); a later run with another adapter, base, rows file, prompt or
# calibration setting under the same TAG is refused (give it its own TAG).
#
#   BASE=/srv/Qwen3.8-27B ADAPTER_TAR=/srv/in/f0_e3.tar FOLD=0 TRAIN_FILE=/srv/data/train_fmt/v1h_v1c/train.jsonl \
#   KW_DATA_DIR=/srv/data WORK=/srv/m27 PY=/srv/venv/bin/python bash big/merged27_fold.sh
#   DRY=1 ... bash big/merged27_fold.sh        # print the commands only, write nothing
#
# Inputs (environment; relative paths are taken from the directory the script is started in):
#   BASE          unquantized Qwen/Qwen3.8-27B revision 37561816, e.g. from
#                 KW_QWEN35_MODEL=27b python -m kw.qwen35 download --out $BASE --assets <a path OUTSIDE $BASE>
#                 (every file checked against the Hub's sha256; any extra file in $BASE ends up in the model)
#   ADAPTER_TAR   kw.train_lora epoch adapter tar (one folder with kw_train_meta.json); fp32 or bf16
#   FOLD          0, 1, 2 (held out of the adapter, the calibration and measured) or all (the ZIP model; no measuring).
#                 The adapter's kw_train_meta.json split must be exactly folds_v1_k3_seed42:holdout<FOLD> (or all).
#   TRAIN_FILE    the kw.train_lora rows the adapter was trained on (calibration answers: training labels)
#   KW_DATA_DIR   data root of kw.infer_val (val photos, idmap, truth); needed for FOLD 0-2
#   WORK          output root. About 125 GB free while one model is built: merged 55.6 + converter work dir up to
#                 48 + output 17. After a clean check the merged folder, the work dir and cal.safetensors (it holds
#                 the training answers as token ids) are deleted unless KEEP_MERGED=1 / KEEP_CAL=1.
#   PY            python with torch 2.11.0+cu128, the shipped exllamav3 1.6.7 wheel, triton, transformers, pillow,
#                 safetensors, tokenizers, numpy (e.g. big/image_requirements.txt + the wheelhouse); gcc on PATH
#   CAL           ours (default: our rows + the bundled mix, big/make_cal27.py) or default (no -cd: the bundled mix)
#   ROWS_OURS / ROWS_GENERAL   calibration rows (default 200 / 50; ROWS_GENERAL 0 or at least 8)
#   PROMPT_FILE   default prompts/system_prompt_v1c_h.txt (checked against the adapter's prompt_sha256)
#   MERGED_DIR    where the merged folder goes (default $WORK/$TAG/merged). Give the CAL=ours and CAL=default runs
#                 of one adapter the same MERGED_DIR and KEEP_MERGED=1 on the first, and the second skips the merge.
#   TUNE          coop_autotune_v1.bin for the measurement (KW_EXL3_TUNE_CACHE); optional
#   UNFUSED       1 = measure on the safe (unfused) path; takes effect only once big/exl3gen.py has the "unfused"
#                 setting (docs/27B_합친판_양자화.md 5-2, choice A; not in the runner yet)
#   TAG           run name (default f<FOLD>_<CAL>); one TAG per adapter
set -uo pipefail
abspath() { case "$1" in /*|"") printf '%s' "$1";; *) printf '%s/%s' "$PWD" "$1";; esac; }
BASE=$(abspath "${BASE:?}"); ADAPTER_TAR=$(abspath "${ADAPTER_TAR:?}"); TRAIN_FILE=$(abspath "${TRAIN_FILE:?}")
WORK=$(abspath "${WORK:?}"); KW_DATA_DIR=$(abspath "${KW_DATA_DIR:-}"); TUNE=$(abspath "${TUNE:-}")
[ -z "${MERGED_DIR:-}" ] || MERGED_DIR=$(abspath "$MERGED_DIR")
: "${FOLD:?}"
cd "$(dirname "$0")/.." || exit 2
PY="${PY:-python}"; CAL="${CAL:-ours}"; ROWS_OURS="${ROWS_OURS:-200}"; ROWS_GENERAL="${ROWS_GENERAL:-50}"
PROMPT_FILE="${PROMPT_FILE:-prompts/system_prompt_v1c_h.txt}"; TAG="${TAG:-f${FOLD}_${CAL}}"; DRY="${DRY:-0}"
FOLDS=splits/folds_v1_k3_seed42.json
D="$WORK/$TAG"; MERGED="${MERGED_DIR:-$D/merged}"; EXL3="$D/exl3"; CW="$D/convert_work"
case "$FOLD" in 0|1|2) HOLDOUT="$FOLD"; WANT_SPLIT="$(basename "$FOLDS" .json):holdout$FOLD";; all) HOLDOUT=none; WANT_SPLIT=all;;
  *) echo "FOLD must be 0, 1, 2 or all"; exit 2;; esac
case "$CAL" in ours|default) ;; *) echo "CAL must be ours or default"; exit 2;; esac
[ "$DRY" = 1 ] || mkdir -p "$D"
# DRY=1 writes nothing: commands are printed, logs go to the terminal only
say() { if [ "$DRY" = 1 ]; then echo "# $*"; else echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$D/steps.log"; fi; }
step() { [ "$DRY" = 1 ] || echo "{\"step\": \"$1\", \"rc\": $2, \"seconds\": $3, \"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$D/steps.jsonl"; say "STEP $1 rc $2 ${3}s"; }
since() { echo $(( $(date +%s) - $1 )); }
run() { if [ "$DRY" = 1 ]; then printf '%q ' "$@"; echo; return 0; fi; "$@"; }
sink() { if [ "$DRY" = 1 ]; then cat; else cat > "$1"; fi; }          # stdout of a run into a file
logto() { if [ "$DRY" = 1 ]; then cat; else tee -a "$1"; fi; }
fail() { say "STOP: $*"; exit 1; }
sha() { "$PY" -c 'import hashlib, sys; h = hashlib.sha256(); f = open(sys.argv[1], "rb"); [h.update(c) for c in iter(lambda: f.read(1 << 22), b"")]; print(h.hexdigest())' "$1"; }
split_of() { "$PY" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("split", ""))' "$1"; }

# 0. this server, and the inputs of this TAG (refuse a run whose inputs differ from the first run's)
if [ "$DRY" != 1 ]; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$D/gpu.txt" 2>&1
  "$PY" -c 'import sys, torch, exllamav3, triton, transformers, PIL, safetensors, tokenizers, numpy; print(sys.version.split()[0], torch.__version__, torch.version.cuda, exllamav3.__version__, triton.__version__, transformers.__version__, torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GiB")' \
    > "$D/versions.txt" 2>&1 || fail "python environment: $(tail -1 "$D/versions.txt")"
  grep -q " 1.6.7 " "$D/versions.txt" || fail "exllamav3 is not 1.6.7: $(cat "$D/versions.txt")"
  [ -z "${TORCH_ALLOW_TF32_CUBLAS_OVERRIDE:-}" ] || fail "unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE (doc/convert.md)"
  free_gb=$(df -Pk "$WORK" | awk 'NR==2 {print int($4 / 1048576)}')
  say "server: $(cat "$D/gpu.txt"); $(cat "$D/versions.txt"); ${free_gb} GB free in $WORK"
  if [ ! -f "$EXL3/quantization_config.json" ] && [ ! -f "$MERGED/merge_info.json" ] && [ "$free_gb" -lt 125 ] \
     && [ "${FORCE_DISK:-0}" != 1 ]; then
    fail "${free_gb} GB free in $WORK, about 125 GB needed (FORCE_DISK=1 to try anyway)"
  fi
  inputs=$(printf '{"adapter_tar_sha256": "%s", "base_config_sha256": "%s", "train_file_sha256": "%s", "prompt_sha256": "%s", "fold": "%s", "cal": "%s", "rows_ours": "%s", "rows_general": "%s"}' \
    "$(sha "$ADAPTER_TAR")" "$(sha "$BASE/config.json")" "$(sha "$TRAIN_FILE")" "$(sha "$PROMPT_FILE")" "$FOLD" "$CAL" "$ROWS_OURS" "$ROWS_GENERAL")
  if [ -f "$D/inputs.json" ]; then
    [ "$(cat "$D/inputs.json")" = "$inputs" ] || fail "inputs differ from the first run of $TAG ($D/inputs.json): use another TAG"
  else
    echo "$inputs" > "$D/inputs.json"
  fi
fi

# 1. merge (fp16 merged weights: what the converter reads; kw_train_meta.json and merge_info.json go along).
#    The adapter's training split is checked before anything is written, and again on every run.
SRC_JSON="${MERGED%/}.source.json"           # next to the merged folder, not inside it (the converter copies files)
if [ -f "$EXL3/quantization_config.json" ] || [ -f "$MERGED/merge_info.json" ]; then
  say "merge: already there"
  if [ "$DRY" != 1 ] && [ -f "$MERGED/merge_info.json" ] && [ ! -f "$EXL3/quantization_config.json" ]; then
    [ "$(cat "$SRC_JSON" 2>/dev/null)" = "$(sha "$ADAPTER_TAR") $(sha "$BASE/config.json")" ] \
      || fail "$MERGED was merged from another adapter or base ($SRC_JSON)"
  fi
else
  t=$(date +%s)
  run "$PY" big/merge_adapter27.py --base "$BASE" --adapter-tar "$ADAPTER_TAR" --check-only --expect-modules 496 \
    --report "$D/merge_check.json" || fail "merge check"
  if [ "$DRY" != 1 ]; then
    got=$("$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])).get("train_meta") or {}; print(m.get("split", ""))' "$D/merge_check.json")
    [ "$got" = "$WANT_SPLIT" ] || fail "the adapter's training split is '$got', FOLD=$FOLD needs '$WANT_SPLIT'"
  fi
  run "$PY" big/merge_adapter27.py --base "$BASE" --adapter-tar "$ADAPTER_TAR" --out "$MERGED" --expect-modules 496 \
    --report "$D/merge.json"
  rc=$?; step merge "$rc" "$(since "$t")"; [ "$rc" = 0 ] || fail "merge (delete $MERGED before running again)"
  [ "$DRY" = 1 ] || echo "$(sha "$ADAPTER_TAR") $(sha "$BASE/config.json")" > "$SRC_JSON"
fi
if [ "$DRY" != 1 ]; then
  for meta in "$MERGED/kw_train_meta.json" "$EXL3/kw_train_meta.json"; do
    [ -f "$meta" ] || continue
    got=$(split_of "$meta")
    [ "$got" = "$WANT_SPLIT" ] || fail "$meta: training split '$got', FOLD=$FOLD needs '$WANT_SPLIT'"
  done
fi

# 2. calibration rows (the fold's training side only; counts and hashes in cal.json, no label text).
#    -cr is the file's own row count (the converter silently drops rows beyond -cr).
CD=(); ROWS=250
if [ "$CAL" = ours ]; then
  if [ ! -f "$EXL3/quantization_config.json" ] && [ ! -f "$D/cal.safetensors" ]; then
    t=$(date +%s)
    run "$PY" big/make_cal27.py --model-dir "$MERGED" --tokenizer exl3 --train-file "$TRAIN_FILE" --folds-file "$FOLDS" \
      --holdout "$HOLDOUT" --prompt-file "$PROMPT_FILE" --rows-ours "$ROWS_OURS" --rows-general "$ROWS_GENERAL" \
      --cols 2048 --out "$D/cal.safetensors" --manifest "$D/cal.json"
    rc=$?; step calibration "$rc" "$(since "$t")"; [ "$rc" = 0 ] || fail "calibration rows"
  fi
  CD=(-cd "$D/cal.safetensors")
  if [ "$DRY" = 1 ]; then ROWS=$((ROWS_OURS + ROWS_GENERAL)); else
    ROWS=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["rows"])' "$D/cal.json") || fail "cal.json"; fi
fi

# 3. conversion at the current settings (-vb 16: the 1.6.7 default would quantize the vision tower to 6 bits;
#    --out_scales always: turboderp's 1.4.2 setting). --out_scales and -cpi are not kept by a resume, so it repeats
#    them. quantization_config.json is the converter's last file: its presence means the conversion finished.
if [ -f "$EXL3/quantization_config.json" ]; then
  say "convert: already there"
else
  t=$(date +%s)
  if [ -f "$CW/args.json" ]; then
    run "$PY" -m exllamav3.conversion.convert_model -w "$CW" -r --out_scales always -cpi 900 2>&1 | logto "$D/convert.log"
  else
    run "$PY" -m exllamav3.conversion.convert_model -i "$MERGED" -o "$EXL3" -w "$CW" -b 4.0 -hb 6 -mb 4 -vb 16 -eb 16 \
      --out_scales always -cb mul1 -cr "$ROWS" -cc 2048 -ss 8192 -d 0 -cpi 900 ${CD[@]+"${CD[@]}"} 2>&1 | logto "$D/convert.log"
  fi
  rc=${PIPESTATUS[0]}; step convert "$rc" "$(since "$t")"
  [ "$rc" = 0 ] || fail "conversion (see convert.log; the same command resumes)"
  [ "$DRY" = 1 ] || [ -f "$EXL3/quantization_config.json" ] || fail "conversion ended without quantization_config.json (see convert.log)"
fi

# 4. the output keeps the current settings and shapes (same tune keys), and carries the merge markers
if [ ! -f "$D/check.json" ]; then
  run "$PY" big/check_exl3_out27.py --model "$EXL3" --expect-merged --sha256-out "$D/exl3_sha256.json" | sink "$D/check.json.tmp"
  rc=${PIPESTATUS[0]}; step check "$rc" 0
  if [ "$DRY" != 1 ]; then
    if [ "$rc" = 0 ]; then mv "$D/check.json.tmp" "$D/check.json"; else mv "$D/check.json.tmp" "$D/check.json.bad"; fail "output check (see check.json.bad)"; fi
  fi
fi
if [ "$DRY" != 1 ]; then
  if [ "${KEEP_MERGED:-0}" != 1 ] && [ -d "$MERGED" ]; then
    rm -rf "$MERGED" "$SRC_JSON"; say "merged folder deleted (rebuilt from BASE + ADAPTER_TAR on demand)"
  fi
  [ -d "$CW" ] && rm -rf "$CW" && say "converter work dir deleted"
  if [ "${KEEP_CAL:-0}" != 1 ] && [ -f "$D/cal.safetensors" ]; then
    rm -f "$D/cal.safetensors"; say "cal.safetensors deleted (training answers as token ids; cal.json keeps its sha256)"
  fi
fi

# 5. fold 0-2: header-only, unforced validation of the held-out fold without adapter (kw.infer_val resumes an existing
#    raw.jsonl at the same --out, which is why one TAG serves one adapter)
if [ "$HOLDOUT" != none ]; then
  [ -n "$KW_DATA_DIR" ] || fail "KW_DATA_DIR is needed to measure fold $FOLD"
  V="$D/val_f${FOLD}"
  if [ ! -f "$V/summary.json" ]; then
    t=$(date +%s)
    smi=""; [ "$DRY" = 1 ] || { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$D/smi_val.csv" 2>/dev/null & smi=$!; }
    run env KW_DATA_DIR="$KW_DATA_DIR" KW_RAW_DIR="${KW_RAW_DIR:-$KW_DATA_DIR}" KW_EXL3_HGEMM_F16ACC=0 \
      KW_EXL3_TUNE_CACHE="$TUNE" KW_EXL3_UNFUSED="${UNFUSED:-}" "$PY" -m big.exl3_val --exl3-model "$EXL3" --concurrency 16 -- \
      --folds-file "$FOLDS" --fold "$FOLD" --model "$EXL3" --out "$V" --max-new-tokens header --batch-size 50 2>&1 | sink "$D/val.log"
    rc=${PIPESTATUS[0]}; [ -z "$smi" ] || kill "$smi" 2>/dev/null
    step "val_f$FOLD" "$rc" "$(since "$t")"; [ "$rc" = 0 ] || fail "validation (see val.log)"
  fi
  say "raw: $V/raw.jsonl -> python -m big.judge27 loss --fold $FOLD (docs/27B_합친판_양자화.md 3절)"
fi
say "done $TAG"
