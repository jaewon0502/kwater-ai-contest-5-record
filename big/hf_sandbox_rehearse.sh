#!/usr/bin/env bash
# Final rehearsal in the organiser's scoring image on a Hugging Face sandbox (l4x1), driven from this Mac (big-exl3).
# Approved by the user on 11/29 19:2x: the 200 bench photos go to this private sandbox only and disappear with `kill`.
#
#   big/hf_sandbox_rehearse.sh up     create, upload code + bench200 + statute index + idmap, spawn big/sandbox_rehearse.sh
#   big/hf_sandbox_rehearse.sh loop   pull /work/out every 10 minutes; at DONE pull everything and kill the sandbox
#   big/hf_sandbox_rehearse.sh kill
# No repo or bucket. Cost: l4x1 $0.80/hour, expected about 1 hour.
set -euo pipefail
cd "$(dirname "$0")/.."
HF="${HF_CLI:-$(pwd)/../06_코드/.venv-hf/bin/hf}"
DATA="$(pwd)/../06_코드/data"; RAW="$(pwd)/../00_원자료/data"
IMAGE="ghcr.io/jiwoochris/kwater-runtime@sha256:2e924d941c41876e9eb1de79a1af7eaf796aacb1210fb86f6ff3345cc7c58d64"
LOCAL="dist/rehearse"; mkdir -p "$LOCAL/out"; ID_FILE="$LOCAL/sandbox.id"; LEDGER="$LOCAL/ledger.jsonl"
export HF_HUB_DISABLE_TELEMETRY=1
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\", \"sandbox\": \"$(cat "$ID_FILE" 2>/dev/null)\"}" >> "$LEDGER"; echo "[$(date +%H:%M:%S)] $1"; }
sid() { cat "$ID_FILE"; }

pull() {
  local f
  for f in $("$HF" sandbox exec "$(sid)" bash -c "cd /work/out 2>/dev/null && find . -maxdepth 1 -type f | sed 's|^./||'"); do
    "$HF" sandbox cp "$(sid):/work/out/$f" "$LOCAL/out/$f" > /dev/null
  done
  tail -n 2 "$LOCAL/out/steps.log" 2>/dev/null || true
}

case "${1:-}" in
  up)
    git archive --format=tar --add-virtual-file="BUNDLE_COMMIT:$(git rev-parse --short=12 HEAD)" HEAD | gzip -n > "$LOCAL/code.tar.gz"
    tar -C "$DATA/val" -cf "$LOCAL/data.tar" bench200 idmap.csv
    tar -C "$RAW" -rf "$LOCAL/data.tar" kwater-baseline/assets/laws.jsonl
    out="$("$HF" sandbox create "$IMAGE" --flavor l4x1 --idle-timeout 30m --label kwater-big-rehearse --format quiet)"
    echo "$out" | grep -Eo '[A-Za-z0-9_-]{12,}' | tail -n 1 > "$ID_FILE"; note "created $(sid) (scoring image, l4x1)"
    "$HF" sandbox exec "$(sid)" mkdir -p /work/kw /work/raw /work/out > /dev/null
    "$HF" sandbox cp "$LOCAL/code.tar.gz" "$(sid):/work/code.tar.gz" > /dev/null
    "$HF" sandbox cp "$LOCAL/data.tar" "$(sid):/work/data.tar" > /dev/null
    "$HF" sandbox exec "$(sid)" bash -c 'tar -xzf /work/code.tar.gz -C /work/kw && mkdir -p /work/tmpd && tar -xf /work/data.tar -C /work/tmpd \
      && mv /work/tmpd/bench200 /work/bench200 && mv /work/tmpd/idmap.csv /work/raw/idmap.csv && mv /work/tmpd/kwater-baseline /work/raw/ \
      && rm -rf /work/tmpd /work/data.tar /work/code.tar.gz && ls /work/bench200/images | wc -l'
    note "uploaded code $(git rev-parse --short=12 HEAD), bench200, statute index"
    "$HF" sandbox spawn "$(sid)" bash /work/kw/big/sandbox_rehearse.sh > /dev/null; note "spawned sandbox_rehearse.sh" ;;
  loop)
    while true; do
      pull || note "pull failed (will retry)"
      if [ -f "$LOCAL/out/DONE" ]; then note "DONE: $(cat "$LOCAL/out/DONE")"; "$HF" sandbox kill "$(sid)" -y > /dev/null; note "killed"; break; fi
      sleep 600
    done ;;
  kill) "$HF" sandbox kill "$(sid)" -y; note "killed" ;;
  *) echo "usage: $0 up|loop|kill"; exit 2 ;;
esac
