#!/usr/bin/env bash
# The Drive route for the B200 bundle's weights (server/b200/run_all.sh, README_교수님.md §1): the pinned public
# Qwen3.8-27B revision downloaded on this Mac, checked against the Hub (sizes and LFS sha256), with kw_assets.json
# (revision, every file's sha256) inside, which run_all.sh checks again on the server. About 54 GB; public weights only.
#
#   bash tools/build_b200_weights.sh [OUT_DIR]      # default ../02_검증/B200_꾸러미_20261202/weights
#   KW_DRYRUN=1 bash tools/build_b200_weights.sh    # print the command only
set -euo pipefail
cd "$(dirname "$0")/.."
P="$(cd .. && pwd)"
OUT="${1:-$P/02_검증/B200_꾸러미_20261202/weights}"
PY="${KW_PYTHON:-$P/06_코드/.venv/bin/python}"
cmd=(env KW_QWEN35_MODEL=27b PYTHONDONTWRITEBYTECODE=1 "$PY" -m kw.qwen35 download --out "$OUT" --assets "$OUT/kw_assets.json")
if [ -n "${KW_DRYRUN:-}" ]; then echo "+ ${cmd[*]}"; exit 0; fi
free=$(df -Pk "$(dirname "$OUT")" 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
[ "${free:-0}" -ge 70 ] || { echo "need >= 70 GiB free next to $OUT, have ${free} GiB"; exit 2; }
mkdir -p "$OUT"
"${cmd[@]}"
"$PY" -c 'import json, sys; r = json.load(open(sys.argv[1])); print("\n".join(f"{h}  {n}" for n, h in sorted(r["sha256"].items())))' \
  "$OUT/kw_assets.json" > "$OUT/SHA256SUMS"   # the hashes download() computed and checked against the Hub
du -sh "$OUT"
