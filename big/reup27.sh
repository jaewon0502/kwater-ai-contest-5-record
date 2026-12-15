#!/usr/bin/env bash
# Re-send the code and photos to an existing training sandbox whose upload failed, then spawn the training and
# run the usual pull-and-kill loop (big/hf_sandbox_big27.sh loop). Uploads one sandbox at a time.
#   KW_BIG27_FOLD=all KW_BIG27_MIRROR=1 big/reup27.sh
set -euo pipefail
cd "$(dirname "$0")/.."
HF="${HF_CLI:-$(pwd)/../06_코드/.venv-hf/bin/hf}"
FOLD="${KW_BIG27_FOLD:?}"
LOCAL="dist/big27_$FOLD"; ID="$(cat "$LOCAL/sandbox.id")"; NAME=expB_v1h_v1c_${FOLD/#/f}_big27
[ "$FOLD" = all ] && NAME=expB_v1h_v1c_all_big27
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\", \"sandbox\": \"$ID\"}" >> "$LOCAL/ledger.jsonl"; echo "[$(date +%H:%M:%S)] $1"; }
"$HF" sandbox exec "$ID" bash -c "rm -f /work/data.tar /work/code.tar.gz; mkdir -p /work/kw /work/kw_data /work/mirror/$NAME /work/out" > /dev/null
"$HF" sandbox cp "$LOCAL/code.tar.gz" "$ID:/work/code.tar.gz" > /dev/null
"$HF" sandbox cp "$LOCAL/data.tar" "$ID:/work/data.tar" > /dev/null
"$HF" sandbox exec "$ID" bash -c 'tar -xzf /work/code.tar.gz -C /work/kw && tar -xf /work/data.tar -C /work/kw_data && rm -f /work/data.tar /work/code.tar.gz && du -sh /work/kw_data'
note "re-uploaded code and photos (first upload timed out)"
"$HF" sandbox spawn "$ID" env KW_FOLD="$FOLD" KW_VAL_EPOCHS="" bash /work/kw/big/sandbox_train27.sh > /dev/null
note "spawned sandbox_train27.sh (fold $FOLD, bf16 validation epochs: none)"
