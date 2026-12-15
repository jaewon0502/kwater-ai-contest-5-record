#!/usr/bin/env bash
# fold 1 and fold 2 out-of-fold P(Y) on the chosen EXL3 model (4.00bpw), on the prepared L4 sandbox dist/l4_oof:
# as each bf16 epoch-3 adapter reaches the Mac (dist/big27_<k>/out/adapter_e3_bf16.tar), send it and run
# big/sandbox_l4.sh for that fold (one spawn at a time); after fold 2, pull everything and kill the sandbox.
# 2-1 on or off: dist/l4_oof/yn.txt ("1" or "0", read at each spawn; default 0).
set -uo pipefail
cd "$(dirname "$0")/.."
HF="${HF_CLI:-$(pwd)/../06_코드/.venv-hf/bin/hf}"
export KW_L4_TAG=oof; LOCAL=dist/l4_oof; ID="$(cat "$LOCAL/sandbox.id")"
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\", \"sandbox\": \"$ID\"}" >> "$LOCAL/ledger.jsonl"; echo "[$(date +%H:%M:%S)] $1"; }
remote_done() { "$HF" sandbox exec "$ID" bash -c 'test -f /work/out/DONE && echo yes || echo no' 2>/dev/null | tail -1; }
for k in 1 2; do
  tar_local="dist/big27_$k/out/adapter_e3_bf16.tar"
  until [ -f "$tar_local" ]; do sleep 30; "$HF" sandbox exec "$ID" true > /dev/null 2>&1; done       # keeps the sandbox active
  until [ "$(remote_done)" = yes ]; do sleep 30; done
  "$HF" sandbox cp "$tar_local" "$ID:/work/adapters/f${k}_e3.tar" > /dev/null && note "adapter f${k}_e3 sent"
  yn="$(cat "$LOCAL/yn.txt" 2>/dev/null || echo 0)"
  "$HF" sandbox spawn "$ID" env RUNS="f${k}_e3:${k}:${yn}" bash /work/kw/big/sandbox_l4.sh > /dev/null
  note "spawned sandbox_l4.sh (fold $k, yn $yn)"
  sleep 60
done
until [ "$(remote_done)" = yes ]; do sleep 60; KW_L4_TAG=oof bash big/hf_sandbox_l4b.sh pull > /dev/null 2>&1; done
KW_L4_TAG=oof bash big/hf_sandbox_l4b.sh pull > /dev/null 2>&1
"$HF" sandbox kill "$ID" -y > /dev/null && note "killed"
