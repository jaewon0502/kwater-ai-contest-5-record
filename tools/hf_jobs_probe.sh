#!/bin/sh
# Launch tools/hf_l4_probe.py on a Hugging Face Jobs L4 inside the organiser's scoring image.
# No competition data leaves this Mac: the probe uses a public model and synthetic images.
#
#   tools/hf_jobs_probe.sh            # launch (detached), prints the job id
#   .venv-hf/bin/hf jobs logs <id>    # read the output; the last line is PROBE_RESULT {...}
#
# Cost: l4x1 is $0.80/hour (hf jobs hardware, 2026-11-28); the probe should take 15-25 minutes.
set -eu
cd "$(dirname "$0")/.."
IMAGE="ghcr.io/jiwoochris/kwater-runtime@sha256:2e924d941c41876e9eb1de79a1af7eaf796aacb1210fb86f6ff3345cc7c58d64"
HF=".venv-hf/bin/hf"
SCRIPT_B64="$(base64 < tools/hf_l4_probe.py | tr -d '\n')"
HF_HUB_DISABLE_TELEMETRY=1 "$HF" jobs run \
  --flavor l4x1 \
  --timeout 40m \
  --label kwater-probe \
  --env "PROBE_B64=$SCRIPT_B64" \
  --detach \
  "$IMAGE" \
  bash -c 'echo "$PROBE_B64" | base64 -d > /tmp/hf_l4_probe.py && python /tmp/hf_l4_probe.py'
