#!/usr/bin/env bash
# The rest of the first 27B submission on the one L4 sandbox that is up (dist/l4_oof/sandbox.id; a new L4 twice
# missed the 600 s start that evening): fold 2 OOF -> thresholds -> final rehearsal of the submission folder.
#  1. once oof27_auto has spawned the fold 2 run, stop it (it would kill the sandbox at the end)
#  2. wait for the fold 2 run, pull /work/out to dist/l4_oof/out
#  3. thresholds: big.judge27 select over the EXL3 out-of-fold P(Y) of folds 0, 1, 2 (4.00bpw, 2-1 off)
#  4. wait for the full-data epoch-3 adapter (dist/big27_all/out/adapter_e3_bf16.tar)
#  5. in the same sandbox: /work/out -> /work/out_oof, the final inputs in place, newest code, spawn
#     big/sandbox_final27.sh (YN=0); then hf_sandbox_final27.sh loop pulls and kills at DONE
set -uo pipefail
cd "$(dirname "$0")/.."
HF="${HF_CLI:-$(pwd)/../06_코드/.venv-hf/bin/hf}"; PY=../06_코드/.venv/bin/python; D=../06_코드/data
ID="$(cat dist/l4_oof/sandbox.id)"
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\", \"sandbox\": \"$ID\"}" >> dist/l4_oof/ledger.jsonl; echo "[$(date +%H:%M:%S)] $1"; }
remote_done() { "$HF" sandbox exec "$ID" bash -c 'test -f /work/out/DONE && echo yes || echo no' 2>/dev/null | tail -1; }

until grep -q "spawned sandbox_l4.sh (fold 2" dist/l4_oof/ledger.jsonl 2>/dev/null; do sleep 20; done
pkill -f "big/oof27_auto.sh" && note "stopped oof27_auto after the fold 2 spawn (the chain keeps the sandbox)"
sleep 60
until [ "$(remote_done)" = yes ]; do sleep 30; done
KW_L4_TAG=oof bash big/hf_sandbox_l4b.sh pull > /dev/null 2>&1; note "fold 1-2 OOF pulled"

mkdir -p dist/oof27
KW_DATA_DIR=$D $PY -m big.judge27 select --raw 0=dist/l4_measure/out/val_f0_e3_exl3/raw.jsonl \
  --raw 1=dist/l4_oof/out/val_f1_e3_exl3/raw.jsonl --raw 2=dist/l4_oof/out/val_f2_e3_exl3/raw.jsonl \
  --out dist/oof27/select.json > dist/oof27/select.log 2>&1 || { note "threshold selection failed"; exit 1; }
$PY -c "import json; json.dump(json.load(open('dist/oof27/select.json'))['header_thresholds'], open('dist/oof27/thresholds.json', 'w'), indent=1)"
note "thresholds: $(tr -d '\n ' < dist/oof27/thresholds.json)"

until [ -f dist/big27_all/out/adapter_e3_bf16.tar ]; do sleep 30; "$HF" sandbox exec "$ID" true > /dev/null 2>&1; done
git archive --format=tar --add-virtual-file="BUNDLE_COMMIT:$(git rev-parse --short=12 HEAD)" HEAD | gzip -n > dist/final27_code.tar.gz
"$HF" sandbox exec "$ID" bash -c 'mv /work/out /work/out_oof && mkdir -p /work/out /work/in /work/raw /work/kw_new' > /dev/null
"$HF" sandbox cp dist/final27_code.tar.gz "$ID:/work/code_final.tar.gz" > /dev/null
"$HF" sandbox cp dist/big27_all/out/adapter_e3_bf16.tar "$ID:/work/in/adapter.tar" > /dev/null
"$HF" sandbox cp dist/oof27/thresholds.json "$ID:/work/in/thresholds.json" > /dev/null
"$HF" sandbox exec "$ID" bash -c 'tar -xzf /work/code_final.tar.gz -C /work/kw_new && mv /work/kw /work/kw_old && mv /work/kw_new /work/kw \
  && cp -r /work/kw_data/val/bench200 /work/bench200 && cp /work/kw_data/val/idmap.csv /work/raw/idmap.csv \
  && cp -r /work/kw_data/kwater-baseline /work/raw/ && cp /work/out_oof/tcache_l4.tar /work/in/tcache_base.tar && ls /work/in /work/raw'
mkdir -p dist/final27/out; echo "$ID" > dist/final27/sandbox.id
echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"final rehearsal on the OOF sandbox (code $(git rev-parse --short=12 HEAD), adapter all e3 $(shasum -a 256 dist/big27_all/out/adapter_e3_bf16.tar | cut -c1-12), thresholds dist/oof27/thresholds.json)\", \"sandbox\": \"$ID\"}" >> dist/final27/ledger.jsonl
"$HF" sandbox spawn "$ID" env YN=0 bash /work/kw/big/sandbox_final27.sh > /dev/null
note "spawned sandbox_final27.sh (YN=0)"
bash big/hf_sandbox_final27.sh loop >> dist/final27/loop.log 2>&1
note "final rehearsal loop ended"
