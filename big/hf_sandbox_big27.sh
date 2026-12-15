#!/usr/bin/env bash
# Qwen/Qwen3.8-27B fold 0 LoRA on a Hugging Face sandbox (A100 80GB, bf16), driven from this Mac. big-exl3 branch.
# Runs only after the user's own go-ahead in the big-model session (it uploads the provided photos to the sandbox).
#
#   big/hf_sandbox_big27.sh up        create the sandbox, upload code + photos, spawn big/sandbox_train27.sh
#   big/hf_sandbox_big27.sh pull      copy new checkpoint tars and the small result files to dist/big27/
#   big/hf_sandbox_big27.sh loop      pull every 10 minutes (this is also the sandbox's activity), and when
#                                     /work/out/DONE appears: pull the results and kill the sandbox
#   big/hf_sandbox_big27.sh resume    a NEW sandbox, upload code + photos + the checkpoint tars kept here, spawn again
#   big/hf_sandbox_big27.sh kill      terminate the sandbox (its disk, with the photos, goes with it)
#
# Data rules: no repo or bucket is created. The photos (data/val JPEGs, 496MB) and the training rows exist only on
# the sandbox's own disk and disappear with `kill`. Checkpoints live outside it, in dist/big27/mirror/ on this Mac
# (one tar every 20 optimizer steps), so a lost sandbox costs at most 20 steps. --idle-timeout 30m: if this Mac stops
# pulling, the sandbox ends itself within about half an hour.
# Cost: a100-large $2.50/hour. Expected: setup + 55.6GB download 15-20 min, fold 0 training 1.5-2.5 h, validation
# 3 epochs x 348 photos header-only 20-40 min -> about 2.5-3.5 h, $6-9 (estimate). Times and dollars go to plan 9절.
set -euo pipefail
cd "$(dirname "$0")/.."
HF="${HF_CLI:-$(pwd)/../06_코드/.venv-hf/bin/hf}"
DATA="${KW_DATA_SRC:-$(pwd)/../06_코드/data}"
# KW_BIG27_FOLD: 0 (default, the first run), 1, 2 or all; each has its own local folder, sandbox id and ledger.
# KW_BIG27_VAL: bf16 validation epochs on the held-out fold (default "3 2 1" for fold 0, none for the others).
# KW_BIG27_MIRROR=0: do not copy the 20-step checkpoint tars to the Mac (disk); the bf16 epoch adapters still come.
FOLD="${KW_BIG27_FOLD:-0}"
if [ "$FOLD" = 0 ]; then LOCAL="dist/big27"; VAL_DEFAULT="3 2 1"; else LOCAL="dist/big27_$FOLD"; VAL_DEFAULT=""; fi
VAL="${KW_BIG27_VAL-$VAL_DEFAULT}"
# branch next-train: KW_KTAG (with KW_TRAIN_ARGS) is a candidate run; it gets its own local folder, sandbox id,
# ledger and run name, so it never touches B0's dist/big27* records.
if [ -n "${KW_KTAG:-}" ]; then LOCAL="dist/big27_${KW_KTAG}_f$FOLD"; fi
PULL_MIRROR="${KW_BIG27_MIRROR:-1}"
MIRROR_LOCAL="$LOCAL/mirror"; mkdir -p "$MIRROR_LOCAL" "$LOCAL/out"
IMAGE="${KW_SANDBOX_IMAGE:-pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel}"
if [ "$FOLD" = all ]; then NAME=expB_v1h_v1c_all_big27${KW_KTAG:+_$KW_KTAG}; else NAME=expB_v1h_v1c_f${FOLD}_big27${KW_KTAG:+_$KW_KTAG}; fi
ID_FILE="$LOCAL/sandbox.id"
LEDGER="$LOCAL/ledger.jsonl"
export HF_HUB_DISABLE_TELEMETRY=1
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\", \"sandbox\": \"$(cat "$ID_FILE" 2>/dev/null)\"}" >> "$LEDGER"; echo "[$(date +%H:%M:%S)] $1"; }
sid() { cat "$ID_FILE"; }

pack() {   # code at HEAD of this branch, and the photos + training rows (never written into the repo)
  git archive --format=tar --add-virtual-file="BUNDLE_COMMIT:$(git rev-parse --short=12 HEAD)" HEAD | gzip -n > "$LOCAL/code.tar.gz"
  tar -C "$DATA" -cf "$LOCAL/data.tar" val train_fmt/v1h_v1c
  tar -C "$DATA/../../00_원자료/data" -rf "$LOCAL/data.tar" kwater-baseline/assets/laws.jsonl   # statute index for post-processing
  ls -la "$LOCAL/code.tar.gz" "$LOCAL/data.tar"
}

create() {
  local out
  out="$("$HF" sandbox create "$IMAGE" --flavor a100-large --idle-timeout 30m --label "kwater-big27-$FOLD" --format quiet)"
  echo "$out" | grep -Eo '[A-Za-z0-9_-]{12,}' | tail -n 1 > "$ID_FILE"
  note "created $(sid) ($IMAGE, a100-large)"
}

upload() {
  "$HF" sandbox exec "$(sid)" mkdir -p /work/kw /work/kw_data /work/mirror/$NAME /work/out
  "$HF" sandbox cp "$LOCAL/code.tar.gz" "$(sid):/work/code.tar.gz"
  "$HF" sandbox cp "$LOCAL/data.tar" "$(sid):/work/data.tar"
  "$HF" sandbox exec "$(sid)" bash -c 'tar -xzf /work/code.tar.gz -C /work/kw && tar -xf /work/data.tar -C /work/kw_data && rm -f /work/data.tar /work/code.tar.gz && du -sh /work/kw_data'
  note "uploaded code $(git rev-parse --short=12 HEAD) and photos"
}

spawn() {
  "$HF" sandbox spawn "$(sid)" env KW_FOLD="$FOLD" KW_VAL_EPOCHS="$VAL" KW_TRAIN_ARGS="${KW_TRAIN_ARGS:-}" KW_KTAG="${KW_KTAG:-}" bash /work/kw/big/sandbox_train27.sh
  note "spawned sandbox_train27.sh (fold $FOLD, bf16 validation epochs: ${VAL:-none})"
}

pull() {
  local have remote f
  if [ "$PULL_MIRROR" = 1 ]; then
    remote="$("$HF" sandbox exec "$(sid)" bash -c "ls /work/mirror/$NAME 2>/dev/null; true")"
    for f in $remote; do        # a tar pruned between the listing and the copy is skipped (next pull gets the newer one)
      [ -f "$MIRROR_LOCAL/$f" ] || "$HF" sandbox cp "$(sid):/work/mirror/$NAME/$f" "$MIRROR_LOCAL/$f" || rm -f "$MIRROR_LOCAL/$f"
    done
  fi
  for f in $("$HF" sandbox exec "$(sid)" bash -c "cd /work/out && find . -maxdepth 2 -type f -size -400M | sed 's|^./||'"); do
    mkdir -p "$LOCAL/out/$(dirname "$f")"
    case "$f" in *.tar) [ -f "$LOCAL/out/$f" ] && continue ;; esac      # written once (epoch adapters): copy once
    "$HF" sandbox cp "$(sid):/work/out/$f" "$LOCAL/out/$f.part" > /dev/null && mv "$LOCAL/out/$f.part" "$LOCAL/out/$f"
  done
  tail -n 3 "$LOCAL/out/steps.log" 2>/dev/null || true
}

case "${1:-}" in
  up) pack; create; upload; spawn ;;
  pull) pull ;;
  loop)
    while true; do
      pull || note "pull failed (will retry)"
      if [ -f "$LOCAL/out/DONE" ]; then note "DONE: $(cat "$LOCAL/out/DONE")"; "$HF" sandbox kill "$(sid)" -y; note "killed"; break; fi
      sleep 600
    done ;;
  resume)
    pack; create; upload
    for f in "$MIRROR_LOCAL"/*; do [ -f "$f" ] && "$HF" sandbox cp "$f" "$(sid):/work/mirror/$NAME/$(basename "$f")"; done
    note "restored $(ls "$MIRROR_LOCAL" | wc -l | tr -d ' ') checkpoint files"
    spawn ;;
  kill) "$HF" sandbox kill "$(sid)" -y; note "killed" ;;
  *) echo "usage: $0 up|pull|loop|resume|kill"; exit 2 ;;
esac
