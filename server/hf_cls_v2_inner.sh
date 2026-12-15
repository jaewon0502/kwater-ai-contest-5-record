#!/usr/bin/env bash
# Inside a Hugging Face a100-large sandbox in B0's training image (pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel,
# big/hf_sandbox_big27.sh): install the pinned set the way big/sandbox_train27.sh does, then run server/vast_cls_v2.sh
# with the sandbox layout (/work/kw code, /work/private data and results, /work/private/mirror checkpoint tars).
# KW_PLAN / KW_RECIPE / KW_BUDGET_HOURS / KW_RUN_MAX_HOURS come from server/hf_cls_v2.sh spawn.
set -uo pipefail
cd /work/kw || exit 2
mkdir -p /work/private/out /work/private/mirror
if [ ! -f /work/.env_ok ]; then
  pip install -q --no-cache-dir --break-system-packages safetensors regex pyyaml tqdm requests pillow jsonschema \
    packaging filelock fsspec numpy scikit-learn scipy > /work/private/out/pip.log 2>&1 \
    && pip install -q --no-cache-dir --break-system-packages --no-deps --require-hashes -r colab/q35_requirements.lock \
    >> /work/private/out/pip.log 2>&1 && touch /work/.env_ok
fi
export KW_SHM=/work/private KW_WORK=/work KW_CKPT_MIRROR=/work/private/mirror
exec bash server/vast_cls_v2.sh
