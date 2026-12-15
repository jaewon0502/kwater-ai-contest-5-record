#!/bin/sh
# Launch big/triton_diag.py on a Hugging Face Jobs L4 inside the organiser's scoring image (big-exl3).
# No competition data leaves this Mac: a public model (turboderp/Qwen3.8-27B-exl3 4.00bpw), drawn pictures and
# our own prompt text. Five phases in one job, each a fresh process:
#   warm1  c8, gcc present, empty cache        -> fills /cache
#   warm2  c8, gcc present, same cache         -> its `builds` are launchers rebuilt in every process
#   warm16 c16, gcc present, same cache        -> launchers that only concurrency 16 needs
#   (gcc, cc moved away: the scoring image has none)
#   strict8, strict16  no compiler, copy of the warm cache -> does a shipped cache suffice?
#
#   big/hf_triton_diag.sh                  # launch (detached), prints the job id
#   ../06_코드/.venv-hf/bin/hf jobs logs <id> | grep '^DIAG '
#
# Cost: l4x1 $0.80/hour; expected 15-25 minutes (about $0.2-0.35); hard timeout 50 minutes ($0.67).
set -eu
cd "$(dirname "$0")/.."
IMAGE="ghcr.io/jiwoochris/kwater-runtime@sha256:2e924d941c41876e9eb1de79a1af7eaf796aacb1210fb86f6ff3345cc7c58d64"
HF="${HF_CLI:-../06_코드/.venv-hf/bin/hf}"
DIAG_B64="$(base64 < big/triton_diag.py | tr -d '\n')"
HF_HUB_DISABLE_TELEMETRY=1 "$HF" jobs run \
  --flavor l4x1 \
  --timeout 50m \
  --label kwater-big-diag \
  --env "DIAG_B64=$DIAG_B64" \
  --detach \
  "$IMAGE" \
  bash -c '
set -u
echo "SETUP start $(date -u +%T)"
apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq --no-install-recommends gcc libc6-dev python3.12-dev >/dev/null 2>&1 \
  && echo "SETUP apt ok" || echo "SETUP apt FAILED"
python -m venv --system-site-packages /venv
/venv/bin/pip install -q --no-cache-dir \
  "https://github.com/turboderp-org/exllamav3/releases/download/v1.6.7/exllamav3-1.6.7%2Bcu128.torch2.11.0-cp312-cp312-linux_x86_64.whl" \
  rich ninja marisa-trie pydantic "llguidance>=1.7.0" && echo "SETUP pip ok"
/venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download(\"turboderp/Qwen3.8-27B-exl3\", revision=\"113cf7ab958054860e43fb7f3063b1af19171095\", local_dir=\"/models/q38\")" \
  && echo "SETUP model ok $(date -u +%T)"
echo "$DIAG_B64" | base64 -d > /tmp/triton_diag.py
P=/venv/bin/python
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
$P -c "import sys, torch, triton; print(\"ENV\", sys.version.split()[0], torch.__version__, triton.__version__)"
$P /tmp/triton_diag.py --phase warm1  --model /models/q38 --cache /cache --concurrency 8  --images 16
$P /tmp/triton_diag.py --phase warm2  --model /models/q38 --cache /cache --concurrency 8  --images 16
$P /tmp/triton_diag.py --phase warm16 --model /models/q38 --cache /cache --concurrency 16 --images 24
mkdir -p /hidden
for f in /usr/bin/gcc* /usr/bin/cc /usr/bin/x86_64-linux-gnu-gcc* /usr/bin/c89* /usr/bin/c99* /usr/bin/clang*; do
  [ -e "$f" ] && mv "$f" /hidden/
done
command -v gcc cc clang || echo "NO COMPILER on PATH"
cp -a /cache /cache_strict
$P /tmp/triton_diag.py --phase strict8  --model /models/q38 --cache /cache_strict --concurrency 8  --images 16
$P /tmp/triton_diag.py --phase strict16 --model /models/q38 --cache /cache_strict --concurrency 16 --images 24
echo "DIAG_DONE $(date -u +%T)"
'
