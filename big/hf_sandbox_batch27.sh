#!/usr/bin/env bash
# One GPU job (big/gpu_batch27.py spec) on a Hugging Face sandbox (l4x1, the organiser's scoring image), driven from
# this Mac (branch big-tiles). The path of big/hf_sandbox_l4.sh, which the user approved for fold validation on 11/29
# 21:1x: the provided photos go to this private sandbox only and disappear with `kill`; no repo or bucket. Run `up`
# only after the user's own go-ahead in this session for this job (cost: the spec's estimate, l4x1 $0.80/hour).
#
#   big/hf_sandbox_batch27.sh SPEC TAG up      check inputs, pack, create, upload, spawn (a failure after create kills)
#   big/hf_sandbox_batch27.sh SPEC TAG loop    pull every 5 min; at DONE or past the cap: pull, kill (retried), and
#                                              forget the sandbox only when no job with its label is left running
#   big/hf_sandbox_batch27.sh SPEC TAG pull | kill | check
set -euo pipefail
cd "$(dirname "$0")/.."
SPEC="${1:?spec}"; TAG="${2:?tag}"; CMD="${3:?up|loop|pull|kill|check}"
HF="${HF_CLI:-$(pwd)/../06_코드/.venv-hf/bin/hf}"; HFPY="$(dirname "$HF")/python"
DATA="$(pwd)/../06_코드/data"; RAW="$(pwd)/../00_원자료/data"
PY="${PY:-$(pwd)/../06_코드/.venv/bin/python}"
IMAGE="ghcr.io/jiwoochris/kwater-runtime@sha256:2e924d941c41876e9eb1de79a1af7eaf796aacb1210fb86f6ff3345cc7c58d64"
LOCAL="dist/gpu_batch27/$TAG"; ID_FILE="$LOCAL/sandbox.id"; LEDGER="$LOCAL/ledger.jsonl"; LABEL="kwater-big-batch=$TAG"
DEADLINE=$("$PY" -c 'import json,sys; print(int(json.load(open(sys.argv[1])).get("deadline_sec", 8400)))' "$SPEC")
MAX_SEC="${KW_BATCH_MAX_SEC:-$(( DEADLINE + 1800 ))}"     # the Mac's cap; the sandbox's own deadline acts first
export HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
note() { mkdir -p "$LOCAL"; "$PY" -c 'import json,sys,time; print(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": sys.argv[1], "sandbox": sys.argv[2]}, ensure_ascii=False))' "$1" "$(cat "$ID_FILE" 2>/dev/null)" >> "$LEDGER"; echo "[$(date +%H:%M:%S)] $1"; }
sid() { cat "$ID_FILE"; }

# Every hf call has a time limit (12/01 23:09: one call of a pull hung for 7 hours, the loop stood still, and the
# sandbox ended on its idle timeout with the last 5 steps never pulled). A file that changed is pulled again.
T_CALL="${KW_BATCH_CALL_SEC:-120}"; T_COPY="${KW_BATCH_COPY_SEC:-600}"
hfx() { timeout -k 10 "$T_CALL" "$HF" "$@"; }
pull() {
  local f
  mkdir -p "$LOCAL/out"
  for f in $(hfx sandbox exec "$(sid)" bash -c "cd /work/out 2>/dev/null && find . -type f -size -200M | sed 's|^./||'"); do
    mkdir -p "$LOCAL/out/$(dirname "$f")"
    timeout -k 10 "$T_COPY" "$HF" sandbox cp "$(sid):/work/out/$f" "$LOCAL/out/$f.part" > /dev/null \
      && mv "$LOCAL/out/$f.part" "$LOCAL/out/$f" || note "pull: $f not copied (will retry)"
  done
  tail -n 2 "$LOCAL/out/steps.log" 2>/dev/null || true
}

put() {   # local file -> sandbox path in 64 MB parts, each tried up to 4 times, joined there and checked by sha256
  # (12/01 20:41: one `hf sandbox cp` of the 500 MB data tar ended in an httpx WriteTimeout)
  local src="$1" dst="$2" parts part i want got
  parts="$LOCAL/parts.$(basename "$dst")"; rm -rf "$parts"; mkdir -p "$parts"
  split -b 64m -a 3 "$src" "$parts/p."
  hfx sandbox exec "$(sid)" bash -c "rm -rf '$dst.parts' && mkdir -p '$dst.parts'" > /dev/null
  for part in "$parts"/p.*; do
    for i in 1 2 3 4; do
      timeout -k 10 "$T_COPY" "$HF" sandbox cp "$part" "$(sid):$dst.parts/$(basename "$part")" > /dev/null 2>> "$LOCAL/put.err" && break
      note "put $(basename "$dst") $(basename "$part"): try $i failed"
      [ "$i" = 4 ] && return 1
      sleep 10
    done
  done
  rm -rf "$parts"
  want=$(shasum -a 256 "$src" | cut -c1-64)
  got=$(timeout -k 10 "$T_COPY" "$HF" sandbox exec "$(sid)" bash -c "cat '$dst.parts'/p.* > '$dst' && rm -rf '$dst.parts' && sha256sum '$dst' | cut -c1-64")
  [ "$got" = "$want" ] || { note "put $(basename "$dst"): sha256 differs after the join"; return 1; }
}

check() {   # no running HF job with this job's label
  local left
  left="$(hfx jobs list --label "$LABEL" --format json 2>/dev/null || echo error)"
  if [ "$left" = "[]" ]; then note "check: no running job with label $LABEL"; return 0; fi
  note "check: jobs with label $LABEL still running (or the list failed)"; return 1
}

kill_and_check() {   # retried; the id is forgotten only once nothing with the label runs
  local i
  for i in 1 2 3; do
    hfx sandbox kill "$(sid)" -y > /dev/null 2>&1 && note "kill sent (try $i)" || note "kill failed (try $i)"
    sleep 30
    if check; then rm -f "$ID_FILE"; return 0; fi
  done
  note "STILL RUNNING after 3 kills: sandbox $(sid) (label $LABEL); kill it by hand"; echo "!!! sandbox $(sid) still running" >&2
  return 1
}

case "$CMD" in
  up)
    if [ -e "$LOCAL" ] && [ -n "$(ls -A "$LOCAL" 2>/dev/null)" ]; then echo "$LOCAL is not empty: use a new TAG"; exit 2; fi
    "$PY" -m big.gpu_batch27 verify --spec "$SPEC" || { echo "spec inputs do not match"; exit 2; }
    git diff --quiet HEAD -- big kw splits prompts || { echo "uncommitted changes under big/ kw/ splits/ prompts/: commit first"; exit 2; }
    git ls-files --error-unmatch "$SPEC" > /dev/null 2>&1 || { echo "$SPEC is not committed"; exit 2; }
    mkdir -p "$LOCAL/out"
    git archive --format=tar --add-virtual-file="BUNDLE_COMMIT:$(git rev-parse --short=12 HEAD)" HEAD | gzip -n > "$LOCAL/code.tar.gz"
    "$PY" -m big.gpu_batch27 pack --spec "$SPEC" --data-dir "$DATA" --raw-dir "$RAW" --out "$LOCAL/data.tar" > "$LOCAL/pack.json"
    note "packed: $(cat "$LOCAL/pack.json")"
    "$HFPY" - "$IMAGE" "$ID_FILE" "$TAG" <<'PY'
import sys
from huggingface_hub._sandbox import Sandbox
image, id_file, tag = sys.argv[1:4]
box = Sandbox.create(image=image, flavor="l4x1", idle_timeout="30m", labels={"kwater-big-batch": tag}, start_timeout=1200)
open(id_file, "w").write(box.id + "\n")
box.close()
PY
    note "created $(sid) (scoring image, l4x1, $TAG)"
    date +%s > "$LOCAL/started_at"
    trap 'note "up failed after create: killing"; kill_and_check || true' ERR
    "$HF" sandbox exec "$(sid)" mkdir -p /work/kw /work/kw_data /work/inputs /work/adapters /work/out > /dev/null
    put "$LOCAL/code.tar.gz" /work/code.tar.gz
    put "$LOCAL/data.tar" /work/data.tar
    note "uploaded code and photos"
    put "$SPEC" /work/inputs/spec.json
    for name in $("$PY" -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1])).get("inputs", {})))' "$SPEC"); do
      local_path=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["inputs"][sys.argv[2]]["local"])' "$SPEC" "$name")
      put "$local_path" "/work/inputs/$name"
    done
    for tag in $("$PY" -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1])).get("adapters", {})))' "$SPEC"); do
      local_path=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["adapters"][sys.argv[2]]["local"])' "$SPEC" "$tag")
      put "$local_path" "/work/adapters/$tag.tar"
      note "uploaded adapter $tag"
    done
    "$HF" sandbox exec "$(sid)" bash -c 'tar -xzf /work/code.tar.gz -C /work/kw && tar -xf /work/data.tar -C /work/kw_data \
      && rm -f /work/data.tar /work/code.tar.gz && ls /work/kw_data/val | head -3 && ls -la /work/adapters /work/inputs' > /dev/null
    rm -f "$LOCAL/data.tar"
    note "uploaded code $(git rev-parse --short=12 HEAD), photos, inputs, adapters (spec $(shasum -a 256 "$SPEC" | cut -c1-16))"
    "$HF" sandbox spawn "$(sid)" bash /work/kw/big/sandbox_batch27.sh > /dev/null
    trap - ERR
    note "spawned sandbox_batch27.sh; now run: $0 $SPEC $TAG loop" ;;
  loop)
    started=$(cat "$LOCAL/started_at" 2>/dev/null || date +%s)
    while true; do
      pull || note "pull failed (will retry)"
      if [ -f "$LOCAL/out/DONE" ]; then note "DONE: $(cat "$LOCAL/out/DONE")"; break; fi
      if [ $(( $(date +%s) - started )) -gt "$MAX_SEC" ]; then note "past ${MAX_SEC}s: stopping"; break; fi
      sleep 300
    done
    pull || true
    kill_and_check ;;
  pull) pull ;;
  kill) kill_and_check ;;
  check) check ;;
  *) echo "usage: $0 SPEC TAG up|loop|pull|kill|check"; exit 2 ;;
esac
