#!/usr/bin/env bash
# LoRA_cls_v2 / LoRA_text jobs on Hugging Face a100-large sandboxes, driven from this Mac (11/30 19:28 plan: HF Jobs
# and Colab only). One private sandbox per job so the jobs run in parallel; each pays its own setup (model download,
# install, upload: about 0.25 h). No repo or bucket; the provided photos, the teacher bundle and every result live on
# the sandbox disk only and go with `kill`; checkpoint tars and results are pulled to $LOCAL on this Mac.
#
#   KW_JOB=s2f0|s2f1|s2f2|s2all KW_BUDGET_HOURS=<h> KW_MAX_HOURS=<h> server/hf_cls_v2.sh up | loop | ...   (seed 2)
#   KW_JOB=f0|f1|f2|all|text KW_BUNDLE=<teacher_bundle> [KW_TEXT_TRAIN=<text_build out>] [KW_RECIPE=cand|d1|d2] \
#   KW_BUDGET_HOURS=<h> KW_MAX_HOURS=<h> server/hf_cls_v2.sh up | loop | pull | kill | resume
#
# Plans: f0 = cand fold 0 + b0 / cand validation + envcheck (b0 vs its HF record, instead of a c0 retrain) + the
# prereg_C5 gate (and its drop runs); f1 / f2 = the chosen recipe's fold run + b0 / cand validation; all = full run;
# text = LoRA_text SFT, DPO preflight, DPO.
# Seed 2 (02_검증/분류_v2_20261130/prereg_seed2.md): the B0 recipe with --seed 1042 only, no bundle. s2f0 = fold-0 run,
# its adapter tar, b0 / s2 bf16 validation, envcheck, the 2-0 check (harm0); s2f1 / s2f2 = fold runs only (the 3-fold
# judgement is made on L4 with server/hf_s2_l4.sh); s2all = full run (only after an adopt). The final 3-fold gate (tools/cls_v2_gate.py final) runs on this Mac.
# Time limit: the run script stops at KW_BUDGET_HOURS before a step; loop kills the sandbox once it has existed
# KW_MAX_HOURS, whatever it is doing (sandboxes have no hard timeout of their own). Cost: a100-large $2.50/hour.
# Runs only after the user's own go-ahead in session C. KW_DRYRUN=1 prints the commands only.
set -euo pipefail
cd "$(dirname "$0")/.."
P="$(cd .. && pwd)"
HF="${HF_CLI:-$P/06_코드/.venv-hf/bin/hf}"
DATA="${KW_DATA_SRC:-$P/06_코드/data}"; BIG="$P/06_코드_big/dist"
JOB="${KW_JOB:?KW_JOB (f0|f1|f2|all|text|s2f0|s2f1|s2f2|s2all|d0|d1|d2|dall|v2f0|v2f1|v2f2|v2all)}"; DRY="${KW_DRYRUN:-}"
LOCAL="${KW_LOCAL:-$P/02_검증/분류_v2_20261130/hf/$JOB}"; mkdir -p "$LOCAL/out" "$LOCAL/mirror"
STAGE="${KW_STAGE:-${TMPDIR:-/tmp}/kw_clsv2_stage_$JOB}"
IMAGE="${KW_SANDBOX_IMAGE:-pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel}"
case "$JOB" in
  f0) PLAN="env inputs model build cand_f0 val_f0 envcheck gate0 adapters" ;;
  f1) PLAN="env inputs model build cand_f1 val_f1 adapters" ;;
  f2) PLAN="env inputs model build cand_f2 val_f2 adapters" ;;
  all) PLAN="env inputs model build full adapters" ;;
  text) PLAN="env inputs model text_sft text_dpo_pre text_dpo adapters" ;;
  s2f0) PLAN="env inputs model cand_f0 adapters val_f0 envcheck harm0" ;;
  s2f1) PLAN="env inputs model cand_f1 adapters" ;;
  s2f2) PLAN="env inputs model cand_f2 adapters" ;;
  s2all) PLAN="env inputs model full adapters" ;;
  d0) PLAN="env inputs model cand_f0 adapters" ;;      # fall distillation (prereg_distill_fall.md): fold 0, judged on L4
  d1) PLAN="env inputs model cand_f1 adapters" ;;
  d2) PLAN="env inputs model cand_f2 adapters" ;;
  dall) PLAN="env inputs model full adapters" ;;
  v2f0) PLAN="env inputs model cand_f0 adapters" ;;     # base v2 (prereg_base_v2_f0.md): fold 0, judged on L4
  v2f1) PLAN="env inputs model cand_f1 adapters" ;;
  v2f2) PLAN="env inputs model cand_f2 adapters" ;;
  v2all) PLAN="env inputs model full adapters" ;;
  *) echo "KW_JOB must be f0, f1, f2, all, text, s2f0, s2f1, s2f2, s2all, d0, d1, d2, dall, v2f0, v2f1, v2f2 or v2all"; exit 2 ;;
esac
case "$JOB" in s2*) KW_RECIPE=s2 ;; d0|d1|d2|dall) KW_RECIPE=distill ;; v2f0|v2f1|v2f2|v2all) KW_RECIPE=v2 ;; esac
ID_FILE="$LOCAL/sandbox.id"; LEDGER="$LOCAL/ledger.jsonl"
export HF_HUB_DISABLE_TELEMETRY=1
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\", \"sandbox\": \"$(cat "$ID_FILE" 2>/dev/null)\"}" >> "$LEDGER"; echo "[$(date +%H:%M:%S)] $1"; }
sid() { cat "$ID_FILE"; }
TO=$(command -v timeout || command -v gtimeout || true)   # every hf call is time-limited: a hung call once stalled a
hf() { if [ -n "$DRY" ]; then echo "+ hf $*"; elif [ -n "$TO" ]; then "$TO" "${KW_HF_TIMEOUT:-900}" "$HF" "$@"; else "$HF" "$@"; fi; }   # pull loop for hours (session A, 12/01)
B0_TARS=("$BIG/l4_inputs/f0_e3_bf16.tar" "$BIG/big27_1/out/adapter_e3_bf16.tar" "$BIG/big27_2/out/adapter_e3_bf16.tar")
B0_HF_VAL="$BIG/big27/out/val_e3_hdr/raw.jsonl"

absp() { case "$1" in /*) echo "$1" ;; *) echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")" ;; esac; }   # symlinks need absolute targets

pack() {   # code at HEAD (clean tree), and a private tar staged outside the repo (deleted after upload)
  local code; code=$(git rev-parse --short=12 HEAD)
  if [ -n "$DRY" ]; then echo "+ pack code $code, private tar for $JOB in $STAGE"; return; fi
  [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "커밋되지 않은 변경이 있습니다"; exit 2; }
  rm -rf "$STAGE" && mkdir -p "$STAGE/p/kw_data/train_fmt/v1h_v1c" "$STAGE/p/b0"
  git archive --format=tar --add-virtual-file="BUNDLE_COMMIT:$code" HEAD | gzip -n > "$STAGE/code.tar.gz"
  ln -s "$DATA/val" "$STAGE/p/kw_data/val"
  cp "$DATA/train_fmt/v1h_v1c/train.jsonl" "$STAGE/p/kw_data/train_fmt/v1h_v1c/train.jsonl"
  case "$JOB" in             # only the B0 adapter this job validates against (uploads are slow from this Mac)
    f0|s2f0) ln -s "${B0_TARS[0]}" "$STAGE/p/b0/adapter_f0_e3_bf16.tar"; ln -s "$B0_HF_VAL" "$STAGE/p/b0/b0_f0_hf_val_e3.jsonl" ;;
    f1) ln -s "${B0_TARS[1]}" "$STAGE/p/b0/adapter_f1_e3_bf16.tar" ;;
    f2) ln -s "${B0_TARS[2]}" "$STAGE/p/b0/adapter_f2_e3_bf16.tar" ;;
  esac
  case "$JOB" in text|s2*) ;; d0|d1|d2|dall) mkdir -p "$STAGE/p/distill"
      ln -s "$(absp "${KW_DISTILL:?KW_DISTILL (soft_targets.jsonl of tools/distill_targets.py for this fold)}")" "$STAGE/p/distill/soft_targets.jsonl" ;;
    v2*) local V; V="$(absp "${KW_V2_DIR:?KW_V2_DIR (folder with any of train.jsonl, soft_targets.jsonl, ext/)}")"; mkdir -p "$STAGE/p/v2"
      for f in train.jsonl soft_targets.jsonl ext; do [ -e "$V/$f" ] && ln -s "$V/$f" "$STAGE/p/v2/$f"; done ;;
    *) ln -s "$(absp "${KW_BUNDLE:?KW_BUNDLE}")" "$STAGE/p/bundle" ;; esac
  if [ "$JOB" = text ]; then ln -s "${KW_TEXT_TRAIN:?KW_TEXT_TRAIN}" "$STAGE/p/text"; fi
  ( cd "$STAGE/p" && find -L . -type f -print0 | xargs -0 shasum -a 256 | sed 's|  \./|  |' ) > "$STAGE/inputs.sha256"
  cp "$STAGE/inputs.sha256" "$STAGE/p/inputs.sha256"
  tar -C "$STAGE/p" -chf "$STAGE/private.tar" .
  ls -la "$STAGE/code.tar.gz" "$STAGE/private.tar"
}

create() {
  if [ -n "$DRY" ]; then echo "dry-sandbox" > "$ID_FILE"; echo "+ hf sandbox create $IMAGE --flavor a100-large"; return; fi
  # the CLI waits only 120 s for the sandbox to be ready and then cancels it; B0's training image needs longer
  "$(dirname "$HF")/python" - "$IMAGE" "$ID_FILE" "kwater-clsv2-$JOB" <<'PY'
import sys
from huggingface_hub._sandbox import Sandbox
image, id_file, label = sys.argv[1:4]
box = Sandbox.create(image=image, flavor="a100-large", idle_timeout="30m", labels={label: "1"}, start_timeout=1200)
open(id_file, "w").write(box.id + "\n")
box.close()
PY
  date +%s > "$LOCAL/created_epoch"
  note "created $(sid) ($IMAGE, a100-large, job $JOB)"
}

upload() {   # one 750 MB copy timed out (s2f0, 11/30): 90 MB parts with three tries each, joined and hashed there
  hf sandbox exec "$(sid)" mkdir -p /work/kw /work/private /work/private/mirror /work/parts
  hf sandbox cp "$STAGE/code.tar.gz" "$(sid):/work/code.tar.gz"
  local want="dry" got f t
  if [ -z "$DRY" ]; then want=$(shasum -a 256 "$STAGE/private.tar" | cut -c1-64); split -b 90m "$STAGE/private.tar" "$STAGE/part_"; fi
  for f in "$STAGE"/part_*; do
    [ -f "$f" ] || { echo "+ hf sandbox cp <90 MB parts of private.tar>"; continue; }
    for t in 1 2 3; do hf sandbox cp "$f" "$(sid):/work/parts/$(basename "$f")" > /dev/null && break
      [ "$t" = 3 ] && { note "upload of $(basename "$f") failed three times"; exit 3; }; done
  done
  got=$(hf sandbox exec "$(sid)" bash -c 'cat /work/parts/part_* > /work/private.tar && rm -rf /work/parts && sha256sum /work/private.tar | cut -c1-64')
  [ -n "$DRY" ] || [ "$got" = "$want" ] || { note "private.tar sha256 differs after upload ($got vs $want)"; exit 3; }
  hf sandbox exec "$(sid)" bash -c 'tar -xzf /work/code.tar.gz -C /work/kw && tar -xf /work/private.tar -C /work/private && rm -f /work/private.tar /work/code.tar.gz'
  [ -n "$DRY" ] || rm -rf "$STAGE"
  note "uploaded code and the private inputs of job $JOB (staging deleted on this Mac)"
}

spawn() {
  hf sandbox spawn "$(sid)" env KW_PLAN="$PLAN" KW_RECIPE="${KW_RECIPE:-}" KW_DROP_RUNS="${KW_DROP_RUNS:-0}" KW_BUDGET_HOURS="${KW_BUDGET_HOURS:?KW_BUDGET_HOURS}" \
    KW_RUN_MAX_HOURS="${KW_RUN_MAX_HOURS:-2.5}" bash /work/kw/server/hf_cls_v2_inner.sh
  note "spawned job $JOB (plan: $PLAN; recipe ${KW_RECIPE:-cand}; budget ${KW_BUDGET_HOURS}h)"
}

pull() { pull_out; pull_mirror; }

pull_mirror() {   # checkpoint tars (for resume only; skipped once the job is DONE)
  local f d
  for d in $(hf sandbox exec "$(sid)" bash -c "ls /work/private/mirror 2>/dev/null; true"); do
    mkdir -p "$LOCAL/mirror/$d"
    for f in $(hf sandbox exec "$(sid)" bash -c "ls /work/private/mirror/$d 2>/dev/null; true"); do
      [ -f "$LOCAL/mirror/$d/$f" ] || hf sandbox cp "$(sid):/work/private/mirror/$d/$f" "$LOCAL/mirror/$d/$f" || rm -f "$LOCAL/mirror/$d/$f"
    done
  done
}

pull_out() {      # small results and the adapter tars
  local f
  for f in $(hf sandbox exec "$(sid)" bash -c "cd /work/private/out 2>/dev/null && find . -type f -size -600M | sed 's|^./||'"); do
    mkdir -p "$LOCAL/out/$(dirname "$f")"
    case "$f" in *.tar) [ -f "$LOCAL/out/$f" ] && continue ;; esac
    hf sandbox cp "$(sid):/work/private/out/$f" "$LOCAL/out/$f.part" > /dev/null && mv "$LOCAL/out/$f.part" "$LOCAL/out/$f"
  done
  tail -n 2 "$LOCAL/out/steps.log" 2>/dev/null || true
}

too_old() {
  [ -n "${KW_MAX_HOURS:-}" ] && [ -f "$LOCAL/created_epoch" ] || return 1
  [ $(( $(date +%s) - $(cat "$LOCAL/created_epoch") )) -ge "$(printf '%.0f' "$(echo "${KW_MAX_HOURS} * 3600" | bc)")" ]
}

case "${1:-}" in
  up) pack; create; upload; spawn ;;
  pull) pull ;;
  loop)
    while true; do   # results first: at DONE kill at once (the v2f0 run of 12/02 paid 42 min pulling checkpoints after DONE)
      pull_out || note "pull failed (will retry)"
      if [ -f "$LOCAL/out/DONE" ]; then note "DONE: $(cat "$LOCAL/out/DONE")"; hf sandbox kill "$(sid)" -y; note "killed"; break; fi
      pull_mirror || note "mirror pull failed (will retry)"
      if too_old; then note "time limit ${KW_MAX_HOURS}h reached"; pull || true; hf sandbox kill "$(sid)" -y; note "killed"; break; fi
      [ -n "$DRY" ] && break
      sleep 600
    done ;;
  resume)
    pack; create; upload
    for d in "$LOCAL/mirror"/*; do
      [ -d "$d" ] || continue
      hf sandbox exec "$(sid)" mkdir -p "/work/private/mirror/$(basename "$d")"
      for f in "$d"/*; do [ -f "$f" ] && hf sandbox cp "$f" "$(sid):/work/private/mirror/$(basename "$d")/$(basename "$f")"; done
    done
    note "restored pulled checkpoint tars"; spawn ;;
  kill) hf sandbox kill "$(sid)" -y; note "killed" ;;
  *) echo "usage: KW_JOB=... $0 up|pull|loop|resume|kill"; exit 2 ;;
esac
