#!/usr/bin/env bash
# When a training sandbox writes /work/out/DONE: stop its Mac loop, take only the epoch-3 bf16 adapter and the
# logs (the Mac link is slow; epochs 1-2 are not used), and kill the sandbox.   KW_BIG27_FOLD=2 big/fetch27_e3.sh
set -uo pipefail
cd "$(dirname "$0")/.."
HF="${HF_CLI:-$(pwd)/../06_코드/.venv-hf/bin/hf}"
FOLD="${KW_BIG27_FOLD:?}"; LOCAL="dist/big27_$FOLD"; ID="$(cat "$LOCAL/sandbox.id")"
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\", \"sandbox\": \"$ID\"}" >> "$LOCAL/ledger.jsonl"; echo "[$(date +%H:%M:%S)] $1"; }
until [ "$("$HF" sandbox exec "$ID" bash -c 'test -f /work/out/DONE && cat /work/out/DONE || echo no' 2>/dev/null | tail -1)" != no ]; do sleep 30; done
done_line="$("$HF" sandbox exec "$ID" cat /work/out/DONE 2>/dev/null | tail -1)"; note "DONE seen: $done_line"
for p in $(pgrep -f "hf_sandbox_big27.sh loop"); do
  lsof -a -p "$p" -d 1 2>/dev/null | grep -q "$LOCAL/loop.log" && { pkill -P "$p"; kill "$p"; note "stopped the Mac loop $p"; }
done
for f in adapter_e3_bf16.tar training_summary.json train.log steps.log steps.jsonl; do
  "$HF" sandbox cp "$ID:/work/out/$f" "$LOCAL/out/$f.part" > /dev/null && mv "$LOCAL/out/$f.part" "$LOCAL/out/$f"
done
ls -la "$LOCAL/out/adapter_e3_bf16.tar" && "$HF" sandbox kill "$ID" -y > /dev/null && note "killed (epoch-3 bf16 adapter and logs taken)"
