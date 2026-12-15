#!/usr/bin/env bash
# Mac side of server/vast_cls_v2.sh (session C, C-4). The user rents the instance and gives the SSH details; this
# script never creates, stops or destroys instances and never sends an HF token.
#
#   VAST_HOST=... VAST_PORT=... [VAST_USER=root] [VAST_KEY=~/.ssh/id_ed25519] KW_BUNDLE=<teacher_bundle dir> \
#     server/vast_drive.sh push | start | loop | verify | wipe | restore
#
# push     code (git archive of HEAD) -> $WORK/kw; provided data (06_코드/data/val, train_fmt/v1h_v1c/train.jsonl),
#          the B0 adapters and the teacher bundle are streamed by tar over ssh straight into /dev/shm/kw (no copy is
#          written on the Mac); inputs.sha256 (made here) lets the instance's "inputs" step check every file.
# start    runs vast_cls_v2.sh in the background (KW_BUDGET_HOURS, KW_RUN_MAX_HOURS, KW_PLAN passed through).
# loop     every PULL_MINUTES (5) pulls /dev/shm/kw/out and runs/ (logs, checkpoints, adapters) to LOCAL until DONE.
# verify   checks the pulled adapter tars against the instance's SHA256SUMS.
# wipe     deletes /dev/shm/kw on the instance and confirms it is gone; then tells the user to Destroy the instance.
# restore  on a NEW instance after a loss: push, then the pulled runs/ go back so training resumes from checkpoints.
# KW_DRYRUN=1 prints the commands only.
set -euo pipefail
P="/Users/jaewon/Downloads/수자원공사 AI 안전대회"
REPO="$P/06_코드_next"; DATA="$P/06_코드/data"; BIG="$P/06_코드_big/dist"
LOCAL="${KW_LOCAL:-$P/02_검증/분류_v2_20261130/vast}"
WORK="${KW_WORK:-/workspace}"; SHM="${KW_SHM:-/dev/shm/kw}"; DRY="${KW_DRYRUN:-}"
B0_TARS=("$BIG/l4_inputs/f0_e3_bf16.tar" "$BIG/big27_1/out/adapter_e3_bf16.tar" "$BIG/big27_2/out/adapter_e3_bf16.tar")
mkdir -p "$LOCAL"
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\"}" >> "$LOCAL/ledger.jsonl"; echo "[$(date +%H:%M:%S)] $1"; }
ssh_cmd() { echo ssh -p "${VAST_PORT:?VAST_PORT}" ${VAST_KEY:+-i "$VAST_KEY"} -o StrictHostKeyChecking=accept-new \
  -o ServerAliveInterval=30 "${VAST_USER:-root}@${VAST_HOST:?VAST_HOST}"; }
remote() { if [ -n "$DRY" ]; then echo "+ remote: $*"; else $(ssh_cmd) "$@"; fi; }
stream() {   # local tar arguments... -> remote directory (tar over ssh)
  local dest="$1"; shift
  if [ -n "$DRY" ]; then echo "+ tar $* | remote tar -x -C $dest"; return; fi
  tar "$@" | $(ssh_cmd) "mkdir -p '$dest' && tar -xf - -C '$dest'"
}
rsync_pull() { if [ -n "$DRY" ]; then echo "+ rsync $1 -> $2"; return; fi
  rsync -az --partial -e "ssh -p $VAST_PORT ${VAST_KEY:+-i $VAST_KEY} -o StrictHostKeyChecking=accept-new" \
    "${VAST_USER:-root}@$VAST_HOST:$1" "$2"; }

push() {
  local code bundle="${KW_BUNDLE:?KW_BUNDLE (session B teacher_bundle folder)}" sums
  code=$(git -C "$REPO" rev-parse --short=12 HEAD)
  [ -z "$(git -C "$REPO" status --porcelain --untracked-files=no)" ] || { echo "커밋되지 않은 변경이 있습니다"; exit 2; }
  if [ -n "$DRY" ]; then echo "+ git archive $code | remote tar -x -C $WORK/kw"; else
    git -C "$REPO" archive --format=tar --add-virtual-file="BUNDLE_COMMIT:$code" HEAD | $(ssh_cmd) "rm -rf '$WORK/kw' && mkdir -p '$WORK/kw' && tar -xf - -C '$WORK/kw'"; fi
  stream "$SHM/kw_data" -C "$DATA" -cf - val train_fmt/v1h_v1c/train.jsonl
  stream "$SHM" -C "$(dirname "$bundle")" -cf - -s "|^$(basename "$bundle")|bundle|" "$(basename "$bundle")"
  local k=0
  for t in "${B0_TARS[@]}"; do
    stream "$SHM/b0" -C "$(dirname "$t")" -cf - -s "|^$(basename "$t")\$|adapter_f${k}_e3_bf16.tar|" "$(basename "$t")"
    k=$((k + 1))
  done
  sums="$LOCAL/inputs.sha256"
  ( cd "$DATA" && find val train_fmt/v1h_v1c/train.jsonl -type f -print0 | xargs -0 shasum -a 256 | sed 's|  |  kw_data/|' ) > "$sums"
  ( cd "$(dirname "$bundle")" && find "$(basename "$bundle")" -type f -print0 | xargs -0 shasum -a 256 \
      | sed "s|  $(basename "$bundle")/|  bundle/|" ) >> "$sums"
  k=0; for t in "${B0_TARS[@]}"; do echo "$(shasum -a 256 "$t" | cut -d' ' -f1)  b0/adapter_f${k}_e3_bf16.tar" >> "$sums"; k=$((k + 1)); done
  if [ -n "${KW_TEXT_TRAIN:-}" ]; then     # tools/text_build.py output folder (sft.jsonl, dpo.jsonl)
    stream "$SHM/text" -C "$KW_TEXT_TRAIN" -cf - sft.jsonl dpo.jsonl
    for f in sft.jsonl dpo.jsonl; do echo "$(shasum -a 256 "$KW_TEXT_TRAIN/$f" | cut -d' ' -f1)  text/$f" >> "$sums"; done
  fi
  if [ -n "$DRY" ]; then echo "+ upload inputs.sha256"; else $(ssh_cmd) "cat > '$SHM/inputs.sha256'" < "$sums"; fi
  note "pushed code $code, provided data, bundle $(basename "$bundle"), B0 adapters ($(wc -l < "$sums") files hashed)"
}

case "${1:-}" in
  push) push ;;
  start)
    remote "mkdir -p $SHM/out && cd $WORK/kw && KW_BUDGET_HOURS=${KW_BUDGET_HOURS:?KW_BUDGET_HOURS} KW_RUN_MAX_HOURS=${KW_RUN_MAX_HOURS:-2.5} \
      ${KW_PLAN:+KW_PLAN='$KW_PLAN'} nohup bash server/vast_cls_v2.sh > $SHM/out/run.log 2>&1 &"
    note "started vast_cls_v2.sh (budget ${KW_BUDGET_HOURS}h)" ;;
  loop)
    while true; do
      rsync_pull "$SHM/out/" "$LOCAL/out/" || note "pull out failed (will retry)"
      rsync_pull "$SHM/runs/" "$LOCAL/runs/" || note "pull runs failed (will retry)"
      tail -n 2 "$LOCAL/out/steps.log" 2>/dev/null || true
      if [ -f "$LOCAL/out/DONE" ]; then note "DONE: $(cat "$LOCAL/out/DONE")"; break; fi
      [ -n "$DRY" ] && break
      sleep $(( ${PULL_MINUTES:-5} * 60 ))
    done ;;
  verify)
    (cd "$LOCAL/out/adapters" && shasum -a 256 -c SHA256SUMS) && note "adapter tars match the instance's SHA256SUMS" ;;
  wipe)
    remote "rm -rf '$SHM' && test ! -e '$SHM' && echo WIPED"
    note "wiped $SHM on the instance. 본인: Vast.ai 콘솔에서 이 인스턴스를 Destroy 하세요 (Stop 이 아님)" ;;
  restore)
    push
    if [ -n "$DRY" ]; then echo "+ upload $LOCAL/runs -> $SHM/runs"; else
      tar -C "$LOCAL" -cf - runs | $(ssh_cmd) "tar -xf - -C '$SHM'"; fi
    note "restored pulled runs/ to a new instance" ;;
  *) echo "usage: VAST_HOST=... VAST_PORT=... KW_BUNDLE=... $0 push|start|loop|verify|wipe|restore"; exit 2 ;;
esac
