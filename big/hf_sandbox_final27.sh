#!/usr/bin/env bash
# Final rehearsal of the 27B submission folder in the scoring image on an HF sandbox (l4x1), driven from this Mac.
# Every `up` is a paid run that the user approves directly in the big-model session (the first one: 11/29 21:1x,
# "전부 띄움"). The provided photos (bench200, and with KW_FINAL_P300=1 100 more) go to this private sandbox only and
# disappear with `kill`. No repo or bucket. big/sandbox_final27.sh also times a first read from disk and, with p300,
# one 300-photo run (Phase 0-1, 03_계획/세션_프롬프트_20261130/1_큰모델_안전판_런타임.md).
#
#   KW_FINAL_TAG=zip2 KW_FINAL_ADAPTER=dist/big27_all/out/adapter_e3_bf16.tar KW_FINAL_THRESHOLDS=dist/oof27/thresholds.json \
#   KW_FINAL_TCACHE=dist/l4_oof/out/tcache_l4.tar (744 files, the first ZIP's start) \
#   [KW_FINAL_TUNE=dist/det27/out/tune_P1.bin (default; "" = none)] [KW_FINAL_HGEMM=0] [KW_FINAL_YN=0] big/hf_sandbox_final27.sh up
#   KW_FINAL_TAG=zip2 big/hf_sandbox_final27.sh loop      pull /work/out every 5 minutes; at DONE pull and kill
#   KW_FINAL_TAG=zip2 big/hf_sandbox_final27.sh kill
# KW_FINAL_TAG picks the local folder dist/final27_<tag> (none: dist/final27, the first ZIP's rehearsal). `up`
# refuses a folder whose out/ already holds files: pull() keeps an existing .tar, so an old triton_cache.tar would stay.
set -euo pipefail
cd "$(dirname "$0")/.."
HF="${HF_CLI:-$(pwd)/../06_코드/.venv-hf/bin/hf}"
DATA="$(pwd)/../06_코드/data"; RAW="$(pwd)/../00_원자료/data"
IMAGE="ghcr.io/jiwoochris/kwater-runtime@sha256:2e924d941c41876e9eb1de79a1af7eaf796aacb1210fb86f6ff3345cc7c58d64"
LOCAL="dist/final27${KW_FINAL_TAG:+_$KW_FINAL_TAG}"; mkdir -p "$LOCAL/out"; ID_FILE="$LOCAL/sandbox.id"; LEDGER="$LOCAL/ledger.jsonl"
export HF_HUB_DISABLE_TELEMETRY=1
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\", \"sandbox\": \"$(cat "$ID_FILE" 2>/dev/null)\"}" >> "$LEDGER"; echo "[$(date +%H:%M:%S)] $1"; }
sid() { cat "$ID_FILE"; }

pull() {
  local f
  for f in $("$HF" sandbox exec "$(sid)" bash -c "cd /work/out 2>/dev/null && find . -maxdepth 1 -type f -size -400M | sed 's|^./||'"); do
    case "$f" in *.tar) [ -f "$LOCAL/out/$f" ] && continue ;; esac
    "$HF" sandbox cp "$(sid):/work/out/$f" "$LOCAL/out/$f.part" > /dev/null && mv "$LOCAL/out/$f.part" "$LOCAL/out/$f"
  done
  tail -n 2 "$LOCAL/out/steps.log" 2>/dev/null || true
}

case "${1:-}" in
  up)
    : "${KW_FINAL_ADAPTER:?}" "${KW_FINAL_THRESHOLDS:?}"
    if [ -n "$(ls -A "$LOCAL/out")" ]; then echo "$LOCAL/out already holds a run: set another KW_FINAL_TAG"; exit 2; fi
    KW_FINAL_TUNE="${KW_FINAL_TUNE-dist/det27/out/tune_P1.bin}"     # the L4 pick file det27 validated (sha256 79d8b851...)
    [ -z "$KW_FINAL_TUNE" ] || [ -f "$KW_FINAL_TUNE" ] || { echo "tune file not found: $KW_FINAL_TUNE"; exit 2; }
    git archive --format=tar --add-virtual-file="BUNDLE_COMMIT:$(git rev-parse --short=12 HEAD)" HEAD | gzip -n > "$LOCAL/code.tar.gz"
    tar -C "$DATA/val" -cf "$LOCAL/data.tar" bench200 idmap.csv
    if [ "${KW_FINAL_P300:-1}" = 1 ]; then    # bench200 + 100 more provided photos (seed 42, from the k5 fold folders)
      rm -rf "$LOCAL/p300"; "$(dirname "$HF")/python" - "$DATA/val" "$LOCAL/p300" <<'PY'
import json, random, shutil, sys
from pathlib import Path
val, out = Path(sys.argv[1]), Path(sys.argv[2])
ids = lambda m: [json.loads(x)["image_id"] for x in m.read_text().splitlines() if x.strip()]
bench = ids(val / "bench200" / "manifest.jsonl")
where = {i: f for f in sorted(val.glob("fold*")) for i in ids(f / "manifest.jsonl")}
extra = random.Random(42).sample(sorted(set(where) - set(bench)), 100)
(out / "images").mkdir(parents=True)
for i in bench:
    shutil.copyfile(val / "bench200" / "images" / f"{i}.jpg", out / "images" / f"{i}.jpg")
for i in extra:
    shutil.copyfile(where[i] / "images" / f"{i}.jpg", out / "images" / f"{i}.jpg")
(out / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in bench + extra))
print(len(bench) + len(extra))
PY
      tar -C "$LOCAL" -rf "$LOCAL/data.tar" p300 && rm -rf "$LOCAL/p300"
    fi
    tar -C "$RAW" -rf "$LOCAL/data.tar" kwater-baseline/assets/laws.jsonl
    # KW_FINAL_START_TIMEOUT: seconds to wait in HF's queue for an L4 (11/30 20:00: 20 minutes in SCHEDULING, "Waiting
    # for requested hardware"; nothing runs or bills while queued, and create cancels the job when the wait ends)
    "$(dirname "$HF")/python" - "$IMAGE" "$ID_FILE" "${KW_FINAL_START_TIMEOUT:-1200}" <<'PY'
import sys
from huggingface_hub._sandbox import Sandbox
box = Sandbox.create(image=sys.argv[1], flavor="l4x1", idle_timeout="30m", labels={"kwater-big-final": "27b"},
                     start_timeout=float(sys.argv[3]))
open(sys.argv[2], "w").write(box.id + "\n")
box.close()
PY
    note "created $(sid) (scoring image, l4x1, final)"
    "$HF" sandbox exec "$(sid)" mkdir -p /work/kw /work/raw /work/in /work/out > /dev/null
    "$HF" sandbox cp "$LOCAL/code.tar.gz" "$(sid):/work/code.tar.gz" > /dev/null
    "$HF" sandbox cp "$LOCAL/data.tar" "$(sid):/work/data.tar" > /dev/null
    "$HF" sandbox cp "$KW_FINAL_ADAPTER" "$(sid):/work/in/adapter.tar" > /dev/null
    "$HF" sandbox cp "$KW_FINAL_THRESHOLDS" "$(sid):/work/in/thresholds.json" > /dev/null
    [ -n "${KW_FINAL_TCACHE:-}" ] && "$HF" sandbox cp "$KW_FINAL_TCACHE" "$(sid):/work/in/tcache_base.tar" > /dev/null
    [ -n "${KW_FINAL_TUNE:-}" ] && "$HF" sandbox cp "$KW_FINAL_TUNE" "$(sid):/work/in/coop_autotune_v1.bin" > /dev/null
    [ -n "${KW_FINAL_TUNE:-}" ] || note "no tune file (KW_FINAL_TUNE=\"\"): the run stops unless TUNE=0"
    "$HF" sandbox exec "$(sid)" bash -c 'tar -xzf /work/code.tar.gz -C /work/kw && mkdir -p /work/tmpd && tar -xf /work/data.tar -C /work/tmpd \
      && mv /work/tmpd/bench200 /work/bench200 && mv /work/tmpd/idmap.csv /work/raw/idmap.csv && mv /work/tmpd/kwater-baseline /work/raw/ \
      && { [ ! -d /work/tmpd/p300 ] || mv /work/tmpd/p300 /work/p300; } \
      && rm -rf /work/tmpd /work/data.tar /work/code.tar.gz' > /dev/null
    rm -f "$LOCAL/data.tar"
    note "uploaded code $(git rev-parse --short=12 HEAD), bench200$([ "${KW_FINAL_P300:-1}" = 1 ] && echo ' + p300'), adapter $(shasum -a 256 "$KW_FINAL_ADAPTER" | cut -c1-12), thresholds"
    "$HF" sandbox spawn "$(sid)" env YN="${KW_FINAL_YN:-0}" HGEMM="${KW_FINAL_HGEMM:-0}" TUNE="$([ -n "$KW_FINAL_TUNE" ] && echo 1 || echo 0)" bash /work/kw/big/sandbox_final27.sh > /dev/null
    note "spawned sandbox_final27.sh (yn ${KW_FINAL_YN:-0})" ;;
  loop)
    while true; do
      pull || note "pull failed (will retry)"
      if [ -f "$LOCAL/out/DONE" ]; then note "DONE: $(cat "$LOCAL/out/DONE")"; "$HF" sandbox kill "$(sid)" -y > /dev/null; note "killed"; break; fi
      sleep 300
    done ;;
  pull) pull ;;
  kill) "$HF" sandbox kill "$(sid)" -y; note "killed" ;;
  *) echo "usage: $0 up|loop|pull|kill"; exit 2 ;;
esac
