#!/usr/bin/env bash
# hf_sandbox_l4.sh with a prepared photo tar (KW_L4_DATA: val/idmap.csv, val/all, only the photos the runs read,
# optionally val/bench200) instead of the whole data/val: the Mac's upload is about 1.5 MB/s (11/29 21:3x).
# EXL3 fold validation in the scoring image on a Hugging Face sandbox (l4x1), driven from this Mac (big-exl3).
# Approved by the user on 11/29 21:1x ("전부 띄움"): the provided photos go to this private sandbox only and
# disappear with `kill`. No repo or bucket.
#
#   KW_L4_TAG=measure KW_L4_ADAPTERS="f0_e3=dist/big27/mirror/epoch-3.tar f0_e2=dist/big27/mirror/epoch-2.tar" \
#   KW_L4_RUNS="f0_e3:0:0 f0_e3:0:1 f0_e2:0:0 f0_e2:0:1" big/hf_sandbox_l4.sh up
#   KW_L4_TAG=measure big/hf_sandbox_l4.sh loop      pull /work/out every 5 minutes; at DONE pull and kill
#   KW_L4_TAG=measure big/hf_sandbox_l4.sh kill
# Cost: l4x1 $0.80/hour.
set -euo pipefail
cd "$(dirname "$0")/.."
HF="${HF_CLI:-$(pwd)/../06_코드/.venv-hf/bin/hf}"
DATA="$(pwd)/../06_코드/data"; RAW="$(pwd)/../00_원자료/data"
IMAGE="ghcr.io/jiwoochris/kwater-runtime@sha256:2e924d941c41876e9eb1de79a1af7eaf796aacb1210fb86f6ff3345cc7c58d64"
TAG="${KW_L4_TAG:?KW_L4_TAG}"
LOCAL="dist/l4_$TAG"; mkdir -p "$LOCAL/out"; ID_FILE="$LOCAL/sandbox.id"; LEDGER="$LOCAL/ledger.jsonl"
export HF_HUB_DISABLE_TELEMETRY=1
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\", \"sandbox\": \"$(cat "$ID_FILE" 2>/dev/null)\"}" >> "$LEDGER"; echo "[$(date +%H:%M:%S)] $1"; }
sid() { cat "$ID_FILE"; }

pull() {
  local f
  for f in $("$HF" sandbox exec "$(sid)" bash -c "cd /work/out 2>/dev/null && find . -type f -size -400M | sed 's|^./||'"); do
    mkdir -p "$LOCAL/out/$(dirname "$f")"
    case "$f" in *.tar|*.safetensors) [ -f "$LOCAL/out/$f" ] && continue ;; esac
    "$HF" sandbox cp "$(sid):/work/out/$f" "$LOCAL/out/$f.part" > /dev/null && mv "$LOCAL/out/$f.part" "$LOCAL/out/$f"
  done
  tail -n 2 "$LOCAL/out/steps.log" 2>/dev/null || true
}

case "${1:-}" in
  up)
    git archive --format=tar --add-virtual-file="BUNDLE_COMMIT:$(git rev-parse --short=12 HEAD)" HEAD | gzip -n > "$LOCAL/code.tar.gz"
    cp "${KW_L4_DATA:?KW_L4_DATA}" "$LOCAL/data.tar"
    tar -C "$RAW" -rf "$LOCAL/data.tar" kwater-baseline/assets/laws.jsonl
    # the CLI waits 120 s for the sandbox to be ready, which the 10 GB scoring image can miss (11/29 21:23):
    # the Python API with a 10-minute start timeout instead
    "$(dirname "$HF")/python" - "$IMAGE" "$TAG" "$ID_FILE" <<'PY'
import sys
from huggingface_hub._sandbox import Sandbox
image, tag, id_file = sys.argv[1:4]
box = Sandbox.create(image=image, flavor="l4x1", idle_timeout="30m", labels={"kwater-big-l4": tag}, start_timeout=600)
open(id_file, "w").write(box.id + "\n")
box.close()
PY
    note "created $(sid) (scoring image, l4x1, $TAG)"
    "$HF" sandbox exec "$(sid)" mkdir -p /work/kw /work/kw_data /work/adapters /work/out > /dev/null
    "$HF" sandbox cp "$LOCAL/code.tar.gz" "$(sid):/work/code.tar.gz" > /dev/null
    "$HF" sandbox cp "$LOCAL/data.tar" "$(sid):/work/data.tar" > /dev/null
    for pair in ${KW_L4_ADAPTERS:-}; do
      "$HF" sandbox cp "${pair#*=}" "$(sid):/work/adapters/${pair%%=*}.tar" > /dev/null
    done
    "$HF" sandbox exec "$(sid)" bash -c 'tar -xzf /work/code.tar.gz -C /work/kw && tar -xf /work/data.tar -C /work/kw_data \
      && rm -f /work/data.tar /work/code.tar.gz && ls /work/kw_data/val | head -3 && ls -la /work/adapters' > /dev/null
    rm -f "$LOCAL/data.tar"
    note "uploaded code $(git rev-parse --short=12 HEAD), photos, adapters: ${KW_L4_ADAPTERS:-none}"
    "$HF" sandbox spawn "$(sid)" env RUNS="${KW_L4_RUNS:-}" bash /work/kw/big/sandbox_l4.sh > /dev/null
    note "spawned sandbox_l4.sh (runs: ${KW_L4_RUNS:-none})" ;;
  loop)
    while true; do
      pull || note "pull failed (will retry)"
      if [ -f "$LOCAL/out/DONE" ]; then note "DONE: $(cat "$LOCAL/out/DONE")"; "$HF" sandbox kill "$(sid)" -y > /dev/null; note "killed"; break; fi
      sleep 300
    done ;;
  pull) pull ;;
  kill) "$HF" sandbox kill "$(sid)" -y; note "killed" ;;
  *) echo "usage: KW_L4_TAG=... $0 up|loop|pull|kill"; exit 2 ;;
esac
