#!/usr/bin/env bash
# Final rehearsal of the 27B submission folder in the scoring image on an HF sandbox (l4x1), driven from this Mac.
# Approved by the user on 11/29 21:1x ("전부 띄움"): bench200 goes to this private sandbox only and disappears
# with `kill`. No repo or bucket.
#
#   KW_FINAL_ADAPTER=dist/big27_all/out/adapter_e3_bf16.tar KW_FINAL_THRESHOLDS=dist/oof27/thresholds.json \
#   KW_FINAL_TCACHE=dist/l4_measure/out/tcache_l4.tar KW_FINAL_YN=1 big/hf_sandbox_final27.sh up
#   big/hf_sandbox_final27.sh loop      pull /work/out every 5 minutes; at DONE pull and kill
#   big/hf_sandbox_final27.sh kill
set -euo pipefail
cd "$(dirname "$0")/.."
HF="${HF_CLI:-$(pwd)/../06_코드/.venv-hf/bin/hf}"
DATA="$(pwd)/../06_코드/data"; RAW="$(pwd)/../00_원자료/data"
IMAGE="ghcr.io/jiwoochris/kwater-runtime@sha256:2e924d941c41876e9eb1de79a1af7eaf796aacb1210fb86f6ff3345cc7c58d64"
LOCAL="dist/final27"; mkdir -p "$LOCAL/out"; ID_FILE="$LOCAL/sandbox.id"; LEDGER="$LOCAL/ledger.jsonl"
export HF_HUB_DISABLE_TELEMETRY=1
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\", \"sandbox\": \"$(cat "$ID_FILE" 2>/dev/null)\"}" >> "$LEDGER"; echo "[$(date +%H:%M:%S)] $1"; }
sid() { cat "$ID_FILE"; }

pull() {
  local f
  for f in $("$HF" sandbox exec "$(sid)" bash -c "cd /work/out 2>/dev/null && find . -maxdepth 1 -type f -size -400M | sed 's|^./||'"); do
    case "$f" in *.tar) [ -f "$LOCAL/out/$f" ] && continue ;; esac
    "$HF" sandbox cp "$(sid):/work/out/$f" "$LOCAL/out/$f.part" > /dev/null && mv "$LOCAL/out/$f.part" "$LOCAL/out/$f"
  done
  tail -n 2 "$LOCAL/out/steps.log" 2>/dev/null || true
}

case "${1:-}" in
  up)
    : "${KW_FINAL_ADAPTER:?}" "${KW_FINAL_THRESHOLDS:?}"
    git archive --format=tar --add-virtual-file="BUNDLE_COMMIT:$(git rev-parse --short=12 HEAD)" HEAD | gzip -n > "$LOCAL/code.tar.gz"
    tar -C "$DATA/val" -cf "$LOCAL/data.tar" bench200 idmap.csv
    tar -C "$RAW" -rf "$LOCAL/data.tar" kwater-baseline/assets/laws.jsonl
    "$(dirname "$HF")/python" - "$IMAGE" "$ID_FILE" <<'PY'
import sys
from huggingface_hub._sandbox import Sandbox
box = Sandbox.create(image=sys.argv[1], flavor="l4x1", idle_timeout="30m", labels={"kwater-big-final": "27b"}, start_timeout=1200)
open(sys.argv[2], "w").write(box.id + "\n")
box.close()
PY
    note "created $(sid) (scoring image, l4x1, final)"
    "$HF" sandbox exec "$(sid)" mkdir -p /work/kw /work/raw /work/in /work/out > /dev/null
    "$HF" sandbox cp "$LOCAL/code.tar.gz" "$(sid):/work/code.tar.gz" > /dev/null
    "$HF" sandbox cp "$LOCAL/data.tar" "$(sid):/work/data.tar" > /dev/null
    "$HF" sandbox cp "$KW_FINAL_ADAPTER" "$(sid):/work/in/adapter.tar" > /dev/null
    "$HF" sandbox cp "$KW_FINAL_THRESHOLDS" "$(sid):/work/in/thresholds.json" > /dev/null
    [ -n "${KW_FINAL_TCACHE:-}" ] && "$HF" sandbox cp "$KW_FINAL_TCACHE" "$(sid):/work/in/tcache_base.tar" > /dev/null
    "$HF" sandbox exec "$(sid)" bash -c 'tar -xzf /work/code.tar.gz -C /work/kw && mkdir -p /work/tmpd && tar -xf /work/data.tar -C /work/tmpd \
      && mv /work/tmpd/bench200 /work/bench200 && mv /work/tmpd/idmap.csv /work/raw/idmap.csv && mv /work/tmpd/kwater-baseline /work/raw/ \
      && rm -rf /work/tmpd /work/data.tar /work/code.tar.gz' > /dev/null
    rm -f "$LOCAL/data.tar"
    note "uploaded code $(git rev-parse --short=12 HEAD), bench200, adapter $(shasum -a 256 "$KW_FINAL_ADAPTER" | cut -c1-12), thresholds"
    "$HF" sandbox spawn "$(sid)" env YN="${KW_FINAL_YN:-1}" bash /work/kw/big/sandbox_final27.sh > /dev/null
    note "spawned sandbox_final27.sh (yn ${KW_FINAL_YN:-1})" ;;
  loop)
    while true; do
      pull || note "pull failed (will retry)"
      if [ -f "$LOCAL/out/DONE" ]; then note "DONE: $(cat "$LOCAL/out/DONE")"; "$HF" sandbox kill "$(sid)" -y > /dev/null; note "killed"; break; fi
      sleep 300
    done ;;
  pull) pull ;;
  kill) "$HF" sandbox kill "$(sid)" -y; note "killed" ;;
  *) echo "usage: $0 up|loop|pull|kill"; exit 2 ;;
esac
