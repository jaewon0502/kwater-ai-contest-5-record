#!/usr/bin/env bash
# Inside the rehearsal sandbox (server/hf_b200_rehearsal.sh): rung A end to end with run_all.sh (preflight .. bench,
# the one-job queue, package), then the rung B and C install paths with the kernel check only. Small files to /work/out.
set -u
export KW_B200_WORK=/work/b200 KW_HOURS="${KW_RH_HOURS:-2}" KW_MARGIN_HOURS=0   # a 2-hour window: no end margin
B=/work/bundle; O=/work/out; L=/work/b200/b200_logs
mkdir -p "$O"
p() { echo "[$(date -u +%H:%M:%S)] $*" >> "$O/progress.txt"; }
nvidia-smi > "$O/nvidia-smi.txt" 2>&1; df -h > "$O/df.txt" 2>&1; free -g > "$O/free.txt" 2>&1
p "rung A: run_all.sh (all phases)"
bash "$B/run_all.sh" > "$O/run_all_A.out" 2>&1; echo "rc=$?" >> "$O/run_all_A.out"
mkdir -p "$O/logs_A" && cp -r "$L/." "$O/logs_A/" 2>/dev/null
cp /work/b200/b200_results_*.tar.gz "$O/" 2>/dev/null
p "rung A ended: $(cat "$L/STATUS" 2>/dev/null)"
for r in B C; do
  echo "$r" > "$L/rung"; rm -f "$L/STATUS"
  p "rung $r: env + smoke"
  bash "$B/run_all.sh" "env smoke" > "$O/run_all_$r.out" 2>&1; echo "rc=$?" >> "$O/run_all_$r.out"
  cp "$L"/kernel_"$r".* "$L/pip_rung.log" "$O/" 2>/dev/null
  p "rung $r ended: $(tail -n 1 "$O/run_all_$r.out")"
done
cp "$L/run_all.log" "$O/run_all_final.log" 2>/dev/null
echo "OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$O/DONE"
