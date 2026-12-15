#!/usr/bin/env bash
# Re-send code, a prepared photo tar and adapters to an existing L4 sandbox (KW_L4_TAG) whose upload timed out,
# then spawn big/sandbox_l4.sh. Same variables as hf_sandbox_l4b.sh; the loop is hf_sandbox_l4b.sh loop.
set -euo pipefail
cd "$(dirname "$0")/.."
HF="${HF_CLI:-$(pwd)/../06_코드/.venv-hf/bin/hf}"; RAW="$(pwd)/../00_원자료/data"
TAG="${KW_L4_TAG:?}"; LOCAL="dist/l4_$TAG"; ID="$(cat "$LOCAL/sandbox.id")"
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\", \"sandbox\": \"$ID\"}" >> "$LOCAL/ledger.jsonl"; echo "[$(date +%H:%M:%S)] $1"; }
git archive --format=tar --add-virtual-file="BUNDLE_COMMIT:$(git rev-parse --short=12 HEAD)" HEAD | gzip -n > "$LOCAL/code.tar.gz"
cp "${KW_L4_DATA:?}" "$LOCAL/data.tar"; tar -C "$RAW" -rf "$LOCAL/data.tar" kwater-baseline/assets/laws.jsonl
"$HF" sandbox exec "$ID" bash -c 'rm -rf /work/data.tar /work/code.tar.gz /work/adapters; mkdir -p /work/kw /work/kw_data /work/adapters /work/out' > /dev/null
"$HF" sandbox cp "$LOCAL/code.tar.gz" "$ID:/work/code.tar.gz" > /dev/null
"$HF" sandbox cp "$LOCAL/data.tar" "$ID:/work/data.tar" > /dev/null
for pair in ${KW_L4_ADAPTERS:-}; do "$HF" sandbox cp "${pair#*=}" "$ID:/work/adapters/${pair%%=*}.tar" > /dev/null; done
"$HF" sandbox exec "$ID" bash -c 'tar -xzf /work/code.tar.gz -C /work/kw && tar -xf /work/data.tar -C /work/kw_data && rm -f /work/data.tar /work/code.tar.gz' > /dev/null
rm -f "$LOCAL/data.tar"
note "re-uploaded code $(git rev-parse --short=12 HEAD), photos, adapters: ${KW_L4_ADAPTERS:-none}"
"$HF" sandbox spawn "$ID" env RUNS="${KW_L4_RUNS:-}" bash /work/kw/big/sandbox_l4.sh > /dev/null
note "spawned sandbox_l4.sh (runs: ${KW_L4_RUNS:-none})"
