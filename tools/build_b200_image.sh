#!/usr/bin/env bash
# The offline route for the B200 bundle's container (server/b200/README_교수님.md §1 나): the public PyTorch image saved
# as one gzip file for Drive, so a server without internet can `docker load` it. About 14 GB (14.1 GB of compressed
# layers in the registry manifest, 12/02); Docker Desktop needs about 30 GB free for the unpacked image while saving.
#
#   bash tools/build_b200_image.sh [OUT_DIR]      # default ../02_검증/B200_꾸러미_20261202/image
#   KW_DRYRUN=1 bash tools/build_b200_image.sh    # print the commands only
# On the server: docker load -i pytorch_2.11.0-cuda12.8-cudnn9-devel.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."
P="$(cd .. && pwd)"
OUT="${1:-$P/02_검증/B200_꾸러미_20261202/image}"
IMAGE="pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel"
FILE="$OUT/pytorch_2.11.0-cuda12.8-cudnn9-devel.tar.gz"
if [ -n "${KW_DRYRUN:-}" ]; then
  echo "+ docker pull --platform linux/amd64 $IMAGE"; echo "+ docker save $IMAGE | gzip > $FILE"; exit 0
fi
command -v docker > /dev/null || { echo "docker not found"; exit 2; }
mkdir -p "$OUT"
docker pull --platform linux/amd64 "$IMAGE"
docker image inspect "$IMAGE" --format '{{.Architecture}} {{.Size}}' | tee "$OUT/image_inspect.txt"
grep -q '^amd64 ' "$OUT/image_inspect.txt" || { echo "the pulled image is not amd64"; exit 3; }
docker save "$IMAGE" | gzip -1 > "$FILE.part" && mv "$FILE.part" "$FILE"
(cd "$OUT" && shasum -a 256 "$(basename "$FILE")" > SHA256SUMS)
du -sh "$FILE"
