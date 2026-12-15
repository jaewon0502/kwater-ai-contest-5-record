#!/usr/bin/env bash
# LoRA_cls_v2 on one 80GB GPU: a Vast.ai instance, or (11/30 19:28 plan) a Hugging Face a100-large sandbox through
# server/hf_cls_v2.sh, which sets KW_SHM=/work/private, KW_WORK=/work and one KW_PLAN per sandbox (session C, C-4; 03_계획/다음학습_설계/학습입력_형식.md, C6_시간비용.md,
# 02_검증/분류_v2_20261130/prereg_C5.md, prereg_2-4.md). Run on the instance by server/vast_drive.sh start; every step
# is skipped when its result is there, so the same command continues (training resumes from runs/<name>/ckpt).
#
# Private data lives only under $SHM (RAM, gone with the instance; the Mac pulls out/ and checkpoints every few
# minutes): kw_data/ (val JPEGs + idmap + truth, train_fmt/v1h_v1c/train.jsonl), b0/adapter_f{0,1,2}_e3_bf16.tar,
# bundle/ (session B's teacher bundle), built/, runs/, out/. Public weights and code live on disk: $WORK/kw (code),
# $WORK/models/Qwen3.8-27B. No HF token on the instance.
#
# KW_PLAN       steps (default below). Recipes: cand = soft + analysis + pairs (whatever the bundle has, at 384 visual
#               tokens since probe 2-1 failed); d1 = cand without analysis; d2 = d1 without pairs (prereg_C5 order).
# KW_BUDGET_HOURS     wall-clock hours this script may spend in total (checked before every step; required)
# KW_RUN_MAX_HOURS    per training run limit for kw.train_lora --max-projected-hours (default 2.5)
# KW_DRYRUN=1         print the commands only
# KW_DROP_RUNS=0      after a failed fold-0 gate stop and report instead of training the next recipe (the user
#                     approves drop runs separately; server/hf_cls_v2.sh sets 0 unless told otherwise)
# KW_RECIPE           start with this recipe (cand | d1 | d2): a fold 1 / 2 / all sandbox continues the fold-0 choice;
#                     s2 = the B0 recipe with --seed $KW_SEED2 (default 1042) only (prereg_seed2.md), no bundle inputs;
#                     distill = the B0 recipe with --soft-targets $SHM/distill/soft_targets.jsonl --soft-allow-positive;
#                     v2 = base v2 (prereg_base_v2_f0.md): 1024 px, decision mix 0.3 from epoch 2, no-hazard decision weight
#                     2.0 in the mixed epochs, and $SHM/v2/{train.jsonl,
#                     soft_targets.jsonl, ext/} when present
# harm0               prereg_seed2 2-0: tools/seed2_gate.py fold0 (mean(b0, s2) − b0 macro AP×70 >= 0, else stop)
# KW_CKPT_MIRROR      folder for checkpoint tars (kw.train_lora --ckpt-mirror <it>/<run>) that the Mac pulls (HF)
# envcheck            b0 fold 0 measured here vs the HF bf16 record of the same adapter (b0/b0_f0_hf_val_e3.jsonl):
#                     |diff| <= 0.3 macro AP×70 or stop. With the B0 training image this replaces c0 (no retrain).
# LoRA_text (kw.train_text): text/sft.jsonl and text/dpo.jsonl under $SHM come from tools/text_build.py on the Mac
# (vast_drive.sh push with KW_TEXT_TRAIN); without them the text steps are skipped (LoRA_text on Colab instead).
# The 20-step DPO preflight decides whether DPO fits in this GPU (peak below 76 GiB) before the full DPO run.
set -uo pipefail
SHM="${KW_SHM:-/dev/shm/kw}"; WORK="${KW_WORK:-/workspace}"; DRY="${KW_DRYRUN:-}"; PY="${KW_PYTHON:-python}"
PLAN="${KW_PLAN:-env shm inputs model build c0_f0 cand_f0 val_f0 gate0 cand_f1 val_f1 cand_f2 val_f2 gate full text_sft text_dpo_pre text_dpo adapters}"
BUDGET="${KW_BUDGET_HOURS:?KW_BUDGET_HOURS (본인 예산 ÷ 시간당 가격)}"; RUNMAX="${KW_RUN_MAX_HOURS:-2.5}"
cd "$WORK/kw" || exit 2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export KW_DATA_DIR="$SHM/kw_data" KW_RAW_DIR="$SHM/kw_data" KW_QWEN35_MODEL=27b PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT="$SHM/out"; RUNS="$SHM/runs"; BUILT="$SHM/built"; MODEL="$WORK/models/Qwen3.8-27B"; FOLDS=splits/folds_v1_k3_seed42.json
mkdir -p "$OUT/val" "$RUNS"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/steps.log"; }
step() { echo "{\"step\": \"$1\", \"rc\": $2, \"seconds\": $3, \"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$OUT/steps.jsonl"; say "STEP $1 rc $2 ${3}s"; }
since() { echo $(( $(date +%s) - $1 )); }
run() { echo "+ $*" >> "$OUT/commands.log"; echo "+ $*" >&2; [ -n "$DRY" ] && return 0; "$@"; }
die() { say "$1"; echo "FAILED $2" > "$OUT/DONE"; exit "${3:-1}"; }
rm -f "$OUT/DONE"
[ -f "$OUT/started_epoch" ] || date +%s > "$OUT/started_epoch"
if [ -n "${KW_RECIPE:-}" ] && [ ! -f "$OUT/recipe" ]; then echo "$KW_RECIPE" > "$OUT/recipe"; fi
# B200 c1 member: KW_V2_SOFT_FILE is a path under $SHM (jobs.txt cannot expand $SHM); a missing file stops the job here,
# since recipe_args runs in a subshell and could not stop it (it would train plain v2 under the c1 name)
if [ -n "${KW_V2_SOFT_FILE:-}" ] && [ -z "$DRY" ] && [ ! -f "$SHM/$KW_V2_SOFT_FILE" ]; then die "soft target file $SHM/$KW_V2_SOFT_FILE missing" soft_file 2; fi
budget_ok() {   # stop before a step once the wall-clock budget is spent
  local used; used=$(( $(date +%s) - $(cat "$OUT/started_epoch") ))
  "$PY" -c "import sys; sys.exit(0 if $used / 3600 < $BUDGET else 1)" || die "예산 시간 ${BUDGET}h 를 다 썼습니다 (${used}s). 본인 결정 필요" budget 5
}
verdict() { if [ ! -f "$1" ] && [ -n "$DRY" ]; then echo "${2:-pass}"; return; fi
  "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["verdict"])' "$1" 2>/dev/null || echo missing; }
CODE=$(cat BUNDLE_COMMIT 2>/dev/null || echo unknown)
say "code $CODE, plan: $PLAN, budget ${BUDGET}h, per run ${RUNMAX}h"

COMMON=(--model "$MODEL" --train-file "$KW_DATA_DIR/train_fmt/v1h_v1c/train.jsonl" --images jpeg --folds-file "$FOLDS"
        --ckpt-every 20 --keep 2 --log-file "$OUT/experiments_log.jsonl" --private-root "$SHM"
        --max-projected-hours "$RUNMAX")
recipe_args() {   # recipe -> the extra kw.train_lora arguments (only the inputs the bundle produced)
  local r="$1" a=()
  if [ "$r" = s2 ]; then echo "--seed ${KW_SEED2:-1042}"; return; fi   # the B0 command with the seed changed, nothing else
  if [ "$r" = distill ]; then          # prereg_distill_fall.md: fall targets t = 0.7 y + 0.3 p, every epoch, nothing else
    echo "--soft-targets $SHM/distill/soft_targets.jsonl --soft-allow-positive"; return; fi
  if [ "$r" = v2 ]; then               # prereg_base_v2_f0.md: R + O always; J, S, D when their inputs were shipped
    a=()
    [ "${KW_V2_PIXELS:-1048576}" = default ] || a+=(--max-pixels "${KW_V2_PIXELS:-1048576}")   # "default": 384 tokens (-R arm)
    [ -n "${KW_V2_NOMIX:-}" ] || a+=(--decision-mix "${KW_V2_MIX:-0.3}" --decision-mix-from-epoch "${KW_V2_MIX_FROM:-2}" \
      --none-decision-weight "${KW_V2_NONEW:-2.0}")   # A1 arm drops O and N; B200 cls-lora: KW_V2_MIX 0.8, KW_V2_MIX_FROM 1
    [ -n "${KW_V2_EPOCHS:-}" ] && a+=(--epochs "$KW_V2_EPOCHS")                     # B200 new members: 4 (e2, e3, e4 scored)
    [ -n "${KW_V2_LR:-}" ] && a+=(--lr "$KW_V2_LR")                                 # B200 low-lr member: 4e-5
    [ -n "${KW_V2_LORA_R:-}" ] && a+=(--lora-r "$KW_V2_LORA_R")                     # low-lr member: 32 (alpha 64)
    [ -n "${KW_V2_LORA_DROPOUT:-}" ] && a+=(--lora-dropout "$KW_V2_LORA_DROPOUT")   # low-lr member: 0.1
    [ -n "${KW_V2_EXT_ONLY_EPOCHS:-}" ] && a+=(--ext-only-epochs "$KW_V2_EXT_ONLY_EPOCHS")   # curriculum: external epochs first
    [ -n "${KW_V2_LORA_VISION:-}" ] && a+=(--lora-vision)                           # clsvis: LoRA on the vision Linear layers
    [ -n "${KW_V2_SEED:-}" ] && a+=(--seed "$KW_V2_SEED")                                                    # seed arms
    [ -f "$SHM/v2/train.jsonl" ] && a+=(--train-file "$SHM/v2/train.jsonl")        # J: the later --train-file wins
    if [ -n "${KW_V2_TEXT:-}" ] && [ -f "$SHM/v2_text/train.jsonl" ]; then a+=(--train-file "$SHM/v2_text/train.jsonl"); fi
    [ -f "$SHM/v2/soft_targets.jsonl" ] && a+=(--soft-targets "$SHM/v2/soft_targets.jsonl" --soft-allow-positive)
    [ -n "${KW_V2_SOFT_FILE:-}" ] && a+=(--soft-targets "$SHM/$KW_V2_SOFT_FILE" --soft-allow-positive)   # B200 c1 member
    local ext="$SHM/v2/ext"; [ "${KW_V2_EXT_SET:-}" = xl ] && ext="$SHM/v2_xl/ext"      # B200 tier 3: the XL external set
    [ "${KW_V2_EXT_SET:-}" = clean ] && ext="$SHM/v2_clean/ext"                          # Gemini 4: tools/ext_dedupe.py
    if [ -n "${KW_V2_EXT_LIMIT:-}" ] && [ -f "$ext/head_labels.jsonl" ]; then   # B200 probe only: the first N external rows
      local lim="$SHM/v2_ext_limit"                                          # (curriculum probe: stage 1 = one step)
      if [ -z "$DRY" ]; then
        mkdir -p "$lim" && ln -sfn "$ext/crops" "$lim/crops" && "$PY" - "$ext" "$lim" "$KW_V2_EXT_LIMIT" <<'PY' >&2
import json, sys
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
heads = [l for l in open(f"{src}/head_labels.jsonl", encoding="utf-8") if l.strip()][:n]
keep = {json.loads(l)["sample_id"] for l in heads}
open(f"{dst}/head_labels.jsonl", "w", encoding="utf-8").writelines(heads)
open(f"{dst}/train_ext.jsonl", "w", encoding="utf-8").writelines(
    l for l in open(f"{src}/train_ext.jsonl", encoding="utf-8") if l.strip() and json.loads(l)["sample_id"] in keep)
PY
      fi
      ext="$lim"
    fi
    if [ -z "${KW_V2_NOEXT:-}" ] && [ -f "$ext/head_labels.jsonl" ]; then a+=(--ext-heads "$ext/head_labels.jsonl" \
      --ext-train "$ext/train_ext.jsonl" --ext-images "$ext/crops" --ext-image-mode crop); fi   # -D arm: KW_V2_NOEXT
    echo "${a[@]}"; return; fi
  [ -f "$BUILT/soft_targets.jsonl" ] && a+=(--soft-targets "$BUILT/soft_targets.jsonl")
  [ "$r" = cand ] && a+=(--analysis "$BUILT/analysis_train.jsonl")
  if [ "$r" != d2 ] && [ -s "$BUILT/pairs_train.jsonl" ]; then a+=(--pairs "$BUILT/pairs_train.jsonl"); fi
  # the stage-1 boundary exists only with soft targets or pairs (kw.train_lora refuses it otherwise)
  if [ -f "$BUILT/soft_targets.jsonl" ] || { [ "$r" != d2 ] && [ -s "$BUILT/pairs_train.jsonl" ]; }; then
    a+=(--epochs 3 --soft-last-epoch 2); fi
  echo "${a[@]}"
}
train() {   # name holdout recipe(c0|cand|d1|d2)
  local name="$1" holdout="$2" r="$3" extra=()
  [ -f "$RUNS/$name/training_summary.json" ] && { say "$name: trained"; return 0; }
  budget_ok
  [ "$r" != c0 ] && read -r -a extra <<< "$(recipe_args "$r")"
  local t; t=$(date +%s)
  [ -n "${KW_CKPT_MIRROR:-}" ] && extra+=(--ckpt-mirror "$KW_CKPT_MIRROR/$name")
  [ -n "${KW_TRAIN_MAX_STEPS:-}" ] && extra+=(--max-steps "$KW_TRAIN_MAX_STEPS")   # B200 bench: a few steps, then stop
  run "$PY" -m kw.train_lora "${COMMON[@]}" --holdout "$holdout" --out "$RUNS/$name" --notes "cls_v2 $name code=$CODE" \
    ${extra[@]+"${extra[@]}"} 2>&1 | tee -a "$OUT/train_$name.log"
  local rc=${PIPESTATUS[0]}; step "train_$name" "$rc" "$(since "$t")"
  [ "$rc" = 77 ] && die "$name: 어림 학습 시간이 ${RUNMAX}h 를 넘어 멈춤 (projection.json). 본인 결정 필요" "budget_$name" 6
  [ "$rc" = 0 ] || die "training $name stopped (rc $rc); the same command resumes" "train_$name"
}
val() {     # tag fold adapter_dir no-prefix(0|1)
  local tag="$1" fold="$2" adapter="$3" np=() v="$OUT/val/$1"
  [ -f "$v/summary.json" ] && { say "$tag: validated"; return 0; }
  budget_ok
  [ "$4" = 1 ] && np=(--no-prefix)
  local t; t=$(date +%s)
  run "$PY" -m kw.infer_cls_v2 --model "$MODEL" --adapter "$adapter" --folds-file "$FOLDS" --fold "$fold" --out "$v" \
    --batch-size 8 ${np[@]+"${np[@]}"} 2>&1 | tail -n 3 | tee -a "$OUT/val.log"
  local rc=${PIPESTATUS[0]}; step "val_$tag" "$rc" "$(since "$t")"
  [ "$rc" = 0 ] || die "validation $tag failed (rc $rc)" "val_$tag"
}
b0_unpack() {
  local d="$SHM/b0/f$1"; [ -d "$d/epoch-3-bf16" ] && return 0
  rm -rf "$d.tmp" && mkdir -p "$d.tmp" && run tar -xf "$SHM/b0/adapter_f$1_e3_bf16.tar" -C "$d.tmp" && mkdir -p "$d" \
    && run mv "$d.tmp/epoch-3-bf16" "$d/epoch-3-bf16" || die "b0 fold $1 adapter missing" b0
}
chosen() { cat "$OUT/recipe" 2>/dev/null || echo cand; }     # the recipe that passed fold 0 (written by gate0)
nopfx() { [ "$1" = cand ] && echo 0 || echo 1; }             # only the cand recipe writes analysis lines

for s in $PLAN; do
  case "$s" in
    env)
      run "$PY" -c 'import sys, torch, transformers, peft, accelerate
want = {"transformers": "5.2.0", "peft": "0.19.1", "accelerate": "1.10.1"}
got = {"transformers": transformers.__version__, "peft": peft.__version__, "accelerate": accelerate.__version__}
print("ENV", sys.version.split()[0], torch.__version__, torch.version.cuda, got, [(torch.cuda.get_device_name(i), round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)) for i in range(torch.cuda.device_count())])
bad = {k: (got[k], v) for k, v in want.items() if got[k] != v}
if bad or not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 75 * 2**30:
    sys.exit(f"environment: versions {bad}, or no GPU with 75 GiB")' 2>&1 | tee "$OUT/versions.txt"
      [ "${PIPESTATUS[0]}" = 0 ] || die "environment check failed" env ;;
    shm)
      run "$PY" -c 'import shutil, sys; free = shutil.disk_usage(sys.argv[1]).free / 2**30; print(f"/dev/shm free {free:.1f} GiB"); sys.exit(0 if free >= 20 else "need 20 GiB in /dev/shm")' "$(dirname "$SHM")" \
        2>&1 | tee -a "$OUT/steps.log"; [ "${PIPESTATUS[0]}" = 0 ] || die "/dev/shm too small" shm ;;
    inputs)   # hashes written on the Mac by vast_drive.sh push
      if [ -z "$DRY" ]; then (cd "$SHM" && sha256sum -c --quiet inputs.sha256) || die "input hashes differ from the Mac's" inputs; fi
      say "inputs: hashes match" ;;
    model)
      t=$(date +%s); HF_HUB_OFFLINE=0 run "$PY" -m kw.qwen35 download --out "$MODEL" --assets "$OUT/assets.json" 2>&1 | tail -n 3
      rc=${PIPESTATUS[0]}; step model "$rc" "$(since "$t")"; [ "$rc" = 0 ] || die "model download failed" model ;;
    build)
      [ -f "$BUILT/build_summary.json" ] && { say "built"; continue; }
      run "$PY" tools/cls_v2_bundle.py build --bundle "$SHM/bundle" --out "$BUILT" 2>&1 | tail -n 5 | tee -a "$OUT/build.log"
      [ "${PIPESTATUS[0]}" = 0 ] || die "bundle check or build refused (build.log)" build ;;
    c0_f0) train c0_f0 0 c0 ;;
    cand_f0) r=$(chosen); train "${r}_f0" 0 "$r" ;;
    val_f0)
      b0_unpack 0; val b0_f0 0 "$SHM/b0/f0/epoch-3-bf16" 1
      if [ -d "$RUNS/c0_f0" ] || [[ " $PLAN " == *" c0_f0 "* ]]; then val c0_f0 0 "$RUNS/c0_f0/epoch-3" 1; fi
      r=$(chosen); val "${r}_f0" 0 "$RUNS/${r}_f0/epoch-3" "$(nopfx "$r")" ;;
    oof_f[012])   # B200 bundle (planning 12/02): this job's epoch-3 and epoch-2 adapters on fold K (no B0), then a
      k=${s#oof_f}; r=$(chosen)    # threshold-free summary; thresholds and selection are made on the Mac
      for e in 3 2 4; do      # epoch 3 keeps the plain tag; 2 and 4 (when trained, KW_V2_EPOCHS=4) get _e2 / _e4
        [ "$e" = 4 ] && [ "${KW_V2_EPOCHS:-3}" -lt 4 ] && continue
        [ "$e" -le "${KW_V2_EXT_ONLY_EPOCHS:-0}" ] && continue     # curriculum: external-only epochs are header-only
        tag="${r}_f$k"; [ "$e" = 3 ] || tag="${r}_f${k}_e$e"
        val "$tag" "$k" "$RUNS/${r}_f$k/epoch-$e" "$(nopfx "$r")"
      done
      run "$PY" tools/b200_oof_summary.py --val "$OUT/val" --json "$OUT/oof_f$k.json" 2>&1 | tail -n 1 | tee -a "$OUT/steps.log" ;;
    clf_*_org_f[012]|clf_*_org_all|clf_*_e2o_f[012]|clf_*_e2o_all)   # siglip2, dinov2, convnext, eva02
      # B200 classifiers (Gemini plan 5, tools/train_img_clf.py): org = organizer rows only; e2o = external rows first,
      # then organizer only (the cleaned external set when shipped). Fold K writes oof_fK.jsonl (+ TTA, p_none, logits,
      # embeddings), all writes model/. A failed step is logged and the next runs (no die): independent of the LoRA members.
      m=${s#clf_}; v=${m#*_}; v=${v%_*}; m=${m%%_*}; k=${s##*_}; k=${k#f}; d="$RUNS/$s"
      [ -f "$d/summary.json" ] && { say "$s: done"; continue; }
      budget_ok; t=$(date +%s); ext=(); stage=org
      if [ "$v" = e2o ]; then
        stage=ext_then_org; e="$SHM/v2_clean/ext"; [ -f "$e/head_labels.jsonl" ] || e="$SHM/v2/ext"
        ext=(--ext-heads "$e/head_labels.jsonl" --ext-train "$e/train_ext.jsonl" --ext-images "$e/crops" --ext-image-mode crop)
      fi
      run "$PY" tools/train_img_clf.py --model "$m" --fold "$k" --stage "$stage" --out "$d" --allow-download \
        --max-minutes "${KW_CLF_MAX_MIN:-60}" ${KW_CLF_MAX_STEPS:+--max-steps "$KW_CLF_MAX_STEPS"} \
        ${KW_CLF_BATCH:+--batch-size "$KW_CLF_BATCH"} ${ext[@]+"${ext[@]}"} 2>&1 | tail -n 5 | tee -a "$OUT/clf.log"
      rc=${PIPESTATUS[0]}; step "$s" "$rc" "$(since "$t")"; [ "$rc" = 0 ] || say "$s stopped (rc $rc); see clf.log" ;;
    gen_f[012])   # B200 fold sentences (lowest priority): full generation (kw.infer_val, the runner's generator path) of
      # the last-epoch adapter of the fold job KW_GEN_FROM on fold K; waits while that job runs, skips if it never ran
      k=${s#gen_f}; r=$(chosen); e="${KW_V2_EPOCHS:-3}"; g="$OUT/gen/${r}_f${k}_e$e"
      if [ "${KW_GEN_FROM:-}" = self ]; then   # planning 12/03 (C4): this job's own fold adapter, right after its OOF. Capped
        # at KW_GEN_SELF_MAX_MIN (60) min and at the job's end (budget, KW_KILL_AT = run_all's outer timeout) minus
        # KW_GEN_MARGIN_S; skipped below KW_GEN_SELF_MIN_MIN (20) min. Never stops the job: no budget_ok, no die, so the
        # adapters and OOF already written keep the job OK
        a="$RUNS/${r}_f$k/epoch-$e"
        [ -f "$g/summary.json" ] && { say "gen_f$k: done"; continue; }
        dl=$(awk -v s="$(cat "$OUT/started_epoch" 2>/dev/null || date +%s)" -v b="$BUDGET" 'BEGIN { printf "%d", s + b * 3600 }')
        if [ -n "${KW_KILL_AT:-}" ] && [ "$KW_KILL_AT" -lt "$dl" ]; then dl=$KW_KILL_AT; fi
        lim=$(( dl - $(date +%s) - ${KW_GEN_MARGIN_S:-600} )); cap=$(( ${KW_GEN_SELF_MAX_MIN:-60} * 60 ))
        [ "$lim" -gt "$cap" ] && lim=$cap
        if [ -z "$DRY" ]; then
          [ -d "$a" ] || { say "gen_f$k (self): no adapter $a; skipped"; continue; }
          [ "$lim" -ge $(( ${KW_GEN_SELF_MIN_MIN:-20} * 60 )) ] || { say "gen_f$k (self): ${lim}s left; skipped (budget)"; continue; }
        elif [ "$lim" -le 0 ]; then lim=3600; fi
        t=$(date +%s)
        run timeout --kill-after=60 "$lim" "$PY" -m kw.infer_val --folds-file "$FOLDS" --fold "$k" --model "$MODEL" \
          --adapter "$a" --out "$g" 2>&1 | tail -n 3 | tee -a "$OUT/gen.log"
        rc=${PIPESTATUS[0]}; step "gen_f$k" "$rc" "$(since "$t")"
        [ "$rc" = 0 ] || say "gen_f$k (self) stopped (rc $rc; 124 = time cap); the job stays OK"
        continue
      fi
      src="$(dirname "$(dirname "$SHM")")/${KW_GEN_FROM:?KW_GEN_FROM (the fold job)}/private"; a="$src/runs/${r}_f$k/epoch-$e"
      [ -f "$g/summary.json" ] && { say "gen_f$k: done"; continue; }
      if [ -z "$DRY" ]; then
        [ -d "$src" ] || { say "gen_f$k: $KW_GEN_FROM never started; skipped"; continue; }
        n=0; while [ ! -f "$src/out/DONE" ] && [ "$n" -lt "${KW_GEN_WAIT_MIN:-45}" ]; do sleep 60; n=$((n + 1)); done
        [ -f "$src/out/DONE" ] || { say "gen_f$k: $KW_GEN_FROM not finished after $n min; skipped"; continue; }
        [ -d "$a" ] || { say "gen_f$k: no adapter $a ($(cat "$src/out/DONE")); skipped"; continue; }
      fi
      budget_ok; t=$(date +%s)
      run "$PY" -m kw.infer_val --folds-file "$FOLDS" --fold "$k" --model "$MODEL" --adapter "$a" --out "$g" \
        2>&1 | tail -n 3 | tee -a "$OUT/gen.log"
      rc=${PIPESTATUS[0]}; step "gen_f$k" "$rc" "$(since "$t")"; [ "$rc" = 0 ] || say "gen_f$k stopped (rc $rc); see gen.log" ;;
    envcheck)
      ref="$SHM/b0/b0_f0_hf_val_e3.jsonl"; [ -f "$ref" ] || { say "envcheck: no HF reference record, skipped"; continue; }
      run "$PY" tools/next27_compare.py ap --cand "$OUT/val/b0_f0/raw.jsonl" --base "$ref" --json "$OUT/envcheck.json" > /dev/null 2>&1
      if [ -z "$DRY" ]; then
        "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1]))["diff"]["macro_ap70"]; print(f"envcheck b0 f0 here - HF record: {d:+.3f}"); sys.exit(0 if abs(d) <= 0.3 else 1)' \
          "$OUT/envcheck.json" 2>&1 | tee -a "$OUT/steps.log"
        [ "${PIPESTATUS[0]}" = 0 ] || { echo "STOPPED envcheck" > "$OUT/DONE"; say "b0 does not reproduce the HF record within 0.3; stop"; exit 0; }
      fi ;;
    harm0)   # prereg_seed2 2-0 (bf16, this sandbox): continue to folds 1 and 2 only when the mean is not worse at fold 0
      r=$(chosen); g="$OUT/harm0.json"; [ -n "$DRY" ] || rm -f "$g"
      run "$PY" tools/seed2_gate.py fold0 --b0 "$OUT/val/b0_f0/raw.jsonl" --s2 "$OUT/val/${r}_f0/raw.jsonl" --json "$g" 2>&1 | tail -n 1
      v=$(verdict "$g" continue); say "seed-2 fold-0 check: $v"
      [ "$v" = continue ] || { echo "STOPPED harm0 $v" > "$OUT/DONE"; say "the seed-2 mean is worse at fold 0 ($v); stop"; exit 0; } ;;
    gate0)   # prereg_C5: pass at +1.2; on fail run the next recipe (cand -> d1 -> d2), at most two more
      while true; do
        r=$(chosen); g="$OUT/gate0_$r.json"
        [ -n "$DRY" ] || rm -f "$g"
        c0arg=(); if [ -f "$OUT/val/c0_f0/summary.json" ] || [[ " $PLAN " == *" c0_f0 "* ]]; then c0arg=(--c0 "$OUT/val/c0_f0/raw.jsonl"); fi
        run "$PY" tools/cls_v2_gate.py fold0 --c5 --b0 "$OUT/val/b0_f0/raw.jsonl" ${c0arg[@]+"${c0arg[@]}"} \
          --cand "$OUT/val/${r}_f0/raw.jsonl" --json "$g" 2>&1 | tail -n 1
        v=$(verdict "$g" pass); say "fold-0 gate ($r): $v"
        case "$v" in
          pass) echo "$r" > "$OUT/recipe"; break ;;
          stop_env|invalid|missing) echo "STOPPED gate0 $r $v" > "$OUT/DONE"; say "stopped ($v)"; exit 0 ;;
        esac
        case "$r" in cand) next=d1 ;; d1) next=d2 ;; *) echo "STOPPED gate0 all_failed" > "$OUT/DONE"; say "every recipe failed fold 0; keep the current adapter"; exit 0 ;; esac
        if [ "${KW_DROP_RUNS:-1}" = 0 ]; then echo "STOPPED gate0 $r fail (next would be $next; drop runs need approval)" > "$OUT/DONE"; say "fold 0 failed for $r; stop before $next (KW_DROP_RUNS=0)"; exit 0; fi
        if [ -z "$(recipe_args "$next")" ]; then echo "STOPPED gate0 nothing_left" > "$OUT/DONE"; say "$next would be the B0 recipe again; stop"; exit 0; fi
        echo "$next" > "$OUT/recipe"; train "${next}_f0" 0 "$next"; val "${next}_f0" 0 "$RUNS/${next}_f0/epoch-3" "$(nopfx "$next")"
      done ;;
    cand_f[12]) k=${s#cand_f}; r=$(chosen); train "${r}_f$k" "$k" "$r" ;;
    val_f[12])
      k=${s#val_f}; r=$(chosen); b0_unpack "$k"
      val "b0_f$k" "$k" "$SHM/b0/f$k/epoch-3-bf16" 1
      val "${r}_f$k" "$k" "$RUNS/${r}_f$k/epoch-3" "$(nopfx "$r")" ;;
    gate)
      r=$(chosen); g="$OUT/gate_final.json"; [ -n "$DRY" ] || rm -f "$g"
      run "$PY" tools/cls_v2_gate.py final --cand "0=$OUT/val/${r}_f0/raw.jsonl" --cand "1=$OUT/val/${r}_f1/raw.jsonl" \
        --cand "2=$OUT/val/${r}_f2/raw.jsonl" --b0 "0=$OUT/val/b0_f0/raw.jsonl" --b0 "1=$OUT/val/b0_f1/raw.jsonl" \
        --b0 "2=$OUT/val/b0_f2/raw.jsonl" --json "$g" 2>&1 | tail -n 1
      v=$(verdict "$g" adopt); say "final gate ($r): $v"
      [ "$v" = adopt ] || { echo "STOPPED gate $r $v" > "$OUT/DONE"; say "not adopted; keep the current adapter"; exit 0; } ;;
    full) r=$(chosen); train "${r}_all" none "$r" ;;
    text_sft)
      [ -f "$SHM/text/sft.jsonl" ] || { say "text: no sft.jsonl, skipped"; continue; }
      [ -f "$RUNS/text_sft/training_summary.json" ] && { say "text_sft: trained"; continue; }
      budget_ok; t=$(date +%s)
      run "$PY" -m kw.train_text --mode sft --model "$MODEL" --rows "$SHM/text/sft.jsonl" --images jpeg \
        --folds-file "$FOLDS" --holdout-fold 0 --out "$RUNS/text_sft" 2>&1 | tee -a "$OUT/train_text_sft.log"
      rc=${PIPESTATUS[0]}; step train_text_sft "$rc" "$(since "$t")"; [ "$rc" = 0 ] || die "text_sft stopped (rc $rc)" text_sft ;;
    text_dpo_pre|text_dpo)
      [ -s "$SHM/text/dpo.jsonl" ] || { say "text: no dpo pairs (judge gate failed or none), DPO skipped"; continue; }
      pre=(); name=text_dpo
      if [ "$s" = text_dpo_pre ]; then pre=(--preflight --preflight-steps 20); name=text_dpo_pre; fi
      [ -f "$RUNS/$name/training_summary.json" ] || [ -f "$RUNS/$name/preflight.json" ] && { say "$name: done"; continue; }
      if [ "$s" = text_dpo ] && [ -z "$DRY" ]; then
        "$PY" -c 'import json,sys; p=json.load(open(sys.argv[1])); m=max(p["peak_memory_gib"].values()); print(f"dpo preflight peak {m:.1f} GiB"); sys.exit(0 if m < 76 else 1)' \
          "$RUNS/text_dpo_pre/preflight.json" 2>&1 | tee -a "$OUT/steps.log" || { say "DPO does not fit (preflight); SFT only"; continue; }
      fi
      budget_ok; t=$(date +%s)
      run "$PY" -m kw.train_text --mode dpo --model "$MODEL" --rows "$SHM/text/dpo.jsonl" --images jpeg \
        --folds-file "$FOLDS" --holdout-fold 0 --ref-adapter "$RUNS/text_sft/epoch-3" --out "$RUNS/$name" \
        ${pre[@]+"${pre[@]}"} 2>&1 | tee -a "$OUT/train_$name.log"
      rc=${PIPESTATUS[0]}; step "train_$name" "$rc" "$(since "$t")"; [ "$rc" = 0 ] || die "$name stopped (rc $rc)" "$name" ;;
    adapters)
      mkdir -p "$OUT/adapters"
      for d in "$RUNS"/*; do
        [ -d "$d/epoch-3" ] || continue
        n=$(basename "$d"); [ -f "$OUT/adapters/${n}_e3.tar" ] && continue
        run tar -C "$d" -cf "$OUT/adapters/${n}_e3.tar.tmp" epoch-3 && run mv "$OUT/adapters/${n}_e3.tar.tmp" "$OUT/adapters/${n}_e3.tar"
      done
      [ -n "$DRY" ] || (cd "$OUT/adapters" && sha256sum ./*.tar > SHA256SUMS) ;;
    *) die "unknown step $s" plan 2 ;;
  esac
done
echo "OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/DONE"
say "done"
