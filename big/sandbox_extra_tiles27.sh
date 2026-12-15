#!/usr/bin/env bash
# Bundle 1 (r1b, 12/01): after the bundle's own steps end (/work/out/DONE), the E1 tiles of every fold in the same
# sandbox under session C's registered control rule (big/tiles27.py --control-rule mean_dp: mean |dP| vs oof27 <= 0.01).
# The bundle's in-job rule (all 8 codes within 0.05 log-odds on 48 of 50 photos) skipped the tiles although the
# controls reproduced oof27 (mean |dP| 0.0009). The control runs are reused (their summary.json); only the tiles run.
# Same environment as big/sandbox_batch27.sh gave the e1 steps. Writes /work/out/extra_steps.jsonl and EXTRA_DONE;
# the Mac pulls, then kills the sandbox (big/hf_sandbox_batch27.sh SPEC TAG kill).
set -uo pipefail
OUT=/work/out
cd /work/kw || exit 2
export KW_DATA_DIR=/work/kw_data KW_RAW_DIR=/work/kw_data TRITON_CACHE_DIR=/work/tcache PYTHONUNBUFFERED=1 \
       HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
while [ ! -f "$OUT/DONE" ]; do sleep 30; done
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/extra_started_utc.txt"
for k in 0 1 2; do
  [ -f "$OUT/e1_f$k/fold$k.json" ] && cp -n "$OUT/e1_f$k/fold$k.json" "$OUT/e1_f$k/fold$k.photos_rule.json"
  t=$(date +%s)
  timeout -k 60 2400 /venv/bin/python -m big.tiles27 run --fold "$k" --control-rule mean_dp \
    --targets /work/inputs/targets_e1.json --val-dir /work/kw_data/val --model /work/sub/model \
    --adapter "/work/adapters/f$k" --work /work/in --out "/work/out/e1_f$k" > "$OUT/extra_e1_f$k.log" 2>&1
  rc=$?
  echo "{\"step\": \"extra_e1_f$k\", \"rc\": $rc, \"seconds\": $(( $(date +%s) - t ))}" >> "$OUT/extra_steps.jsonl"
done
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/EXTRA_DONE"
