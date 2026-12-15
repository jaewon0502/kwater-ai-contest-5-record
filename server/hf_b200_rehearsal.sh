#!/usr/bin/env bash
# B200 bundle rehearsal on one Hugging Face Jobs rtx-pro-6000 sandbox (Blackwell sm120, 96 GB; planning 12/02).
# The real server/b200/run_all.sh, end to end, on a slim bundle (no wheels: pip from PyPI; no B0 / pre adapters) with
# a one-job jobs.txt (server/b200/jobs_rehearsal.txt), then the rung B and C install paths with the kernel check only
# (server/b200/rehearsal_inner.sh). sm120 is not sm100: this checks the scripts, installs and fla's Python-level
# Blackwell branches, not B200's Triton code generation.
#
#   bash server/hf_b200_rehearsal.sh stage    # slim bundle in $STAGE (tools/build_b200_bundle.sh, KW_BUNDLE_SLIM=1)
#   bash server/hf_b200_rehearsal.sh up       # sandbox, upload (data.tar in 90 MB parts, sha256-checked), spawn
#   KW_MAX_MIN=55 bash server/hf_b200_rehearsal.sh loop   # pull /work/out every 2 min; kill at DONE or KW_MAX_MIN
#   bash server/hf_b200_rehearsal.sh kill
# Paid ($2.75/h): start only after the user's own yes. Provided photos go only to this private one-time sandbox; the
# staging copy is deleted after the upload and the sandbox is killed at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
P="$(cd .. && pwd)"; HF="${HF_CLI:-$P/06_코드/.venv-hf/bin/hf}"; DRY="${KW_DRYRUN:-}"
LOCAL="${KW_LOCAL:-$P/02_검증/B200_꾸러미_20261202/rehearsal}"; mkdir -p "$LOCAL/out"
STAGE="${KW_RH_STAGE:-${TMPDIR:-/tmp}/kw_b200_rehearsal}"
FLAVOR="${KW_FLAVOR:-rtx-pro-6000}"; IMAGE="pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel"
ID_FILE="$LOCAL/sandbox.id"; LEDGER="$LOCAL/ledger.jsonl"
export HF_HUB_DISABLE_TELEMETRY=1
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\", \"sandbox\": \"$(cat "$ID_FILE" 2>/dev/null)\"}" >> "$LEDGER"; echo "[$(date +%H:%M:%S)] $1"; }
sid() { cat "$ID_FILE"; }
TO=$(command -v timeout || command -v gtimeout || true)
hf() { if [ -n "$DRY" ]; then echo "+ hf $*"; elif [ -n "$TO" ]; then "$TO" "${KW_HF_TIMEOUT:-900}" "$HF" "$@"; else "$HF" "$@"; fi; }

put() {   # local file -> sandbox path in 90 MB parts, three tries each, joined and sha256-checked there
  local src="$1" dst="$2" want got f t d; d="$STAGE/parts_$(basename "$src")"
  if [ -n "$DRY" ]; then echo "+ put $src -> $dst (90 MB parts)"; return; fi
  want=$(shasum -a 256 "$src" | cut -c1-64); mkdir -p "$d"; split -b 90m "$src" "$d/p_"
  hf sandbox exec "$(sid)" mkdir -p "/work/parts/$(basename "$src")" > /dev/null
  for f in "$d"/p_*; do
    for t in 1 2 3; do hf sandbox cp "$f" "$(sid):/work/parts/$(basename "$src")/$(basename "$f")" > /dev/null && break
      [ "$t" = 3 ] && { note "upload of $src failed three times"; exit 3; }; done
  done
  got=$(hf sandbox exec "$(sid)" bash -c "cat /work/parts/$(basename "$src")/p_* > $dst && rm -rf /work/parts/$(basename "$src") && sha256sum $dst | cut -c1-64")
  [ "$got" = "$want" ] || { note "$dst sha256 differs after upload"; exit 3; }
}

stage() {
  rm -rf "$STAGE" && mkdir -p "$STAGE"
  KW_BUNDLE_SLIM=1 KW_JOBS=server/b200/jobs_rehearsal.txt bash tools/build_b200_bundle.sh "$STAGE/bundle"
  cp server/b200/rehearsal_inner.sh "$STAGE/rehearsal_inner.sh"
  ls -la "$STAGE/bundle"
}

up() {
  [ -n "$DRY" ] || [ -f "$STAGE/bundle/data.tar" ] || { echo "stage 를 먼저 하세요"; exit 2; }
  if [ -n "$DRY" ]; then echo "dry-sandbox" > "$ID_FILE"; echo "+ Sandbox.create($IMAGE, $FLAVOR)"; else
  "$(dirname "$HF")/python" - "$IMAGE" "$ID_FILE" "$FLAVOR" "${KW_START_TIMEOUT:-1800}" <<'PY'
import sys
from huggingface_hub._sandbox import Sandbox
image, id_file, flavor, wait = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
box = Sandbox.create(image=image, flavor=flavor, idle_timeout="30m", labels={"kwater-b200": "rehearsal"}, start_timeout=wait)
open(id_file, "w").write(box.id + "\n")
box.close()
PY
  fi
  date +%s > "$LOCAL/created_epoch"
  note "created $(sid) ($IMAGE, $FLAVOR)"
  hf sandbox exec "$(sid)" mkdir -p /work/bundle /work/out
  local f
  for f in "$STAGE"/bundle/*; do
    [ "$(basename "$f")" = data.tar ] && continue
    hf sandbox cp "$f" "$(sid):/work/bundle/$(basename "$f")" > /dev/null
  done
  put "$STAGE/bundle/data.tar" /work/bundle/data.tar
  hf sandbox cp "$STAGE/rehearsal_inner.sh" "$(sid):/work/rehearsal_inner.sh" > /dev/null
  [ -n "$DRY" ] || { cp "$STAGE/bundle/BUNDLE_MANIFEST.sha256" "$LOCAL/bundle_manifest.sha256"; rm -rf "$STAGE"; }
  note "uploaded the slim bundle (staging deleted)"
  hf sandbox spawn "$(sid)" bash /work/rehearsal_inner.sh
  note "spawned rehearsal_inner.sh"
}

pull() {
  local f
  for f in $(hf sandbox exec "$(sid)" bash -c "cd /work/out 2>/dev/null && find . -type f -size -50M | sed 's|^./||'"); do
    mkdir -p "$LOCAL/out/$(dirname "$f")"
    hf sandbox cp "$(sid):/work/out/$f" "$LOCAL/out/$f.part" > /dev/null && mv "$LOCAL/out/$f.part" "$LOCAL/out/$f"
  done
  tail -n 2 "$LOCAL/out/progress.txt" 2>/dev/null || true
}

too_old() {
  [ -f "$LOCAL/created_epoch" ] || return 1
  [ $(( $(date +%s) - $(cat "$LOCAL/created_epoch") )) -ge $(( ${KW_MAX_MIN:-55} * 60 )) ]
}

case "${1:-}" in
  stage) stage ;;
  up) up ;;
  pull) pull ;;
  loop)
    while true; do
      if [ -n "$DRY" ]; then echo "+ loop: pull, kill at DONE or after ${KW_MAX_MIN:-55} min"; break; fi
      pull || note "pull failed (will retry)"          # results first, then kill at once
      if [ -f "$LOCAL/out/DONE" ]; then note "DONE: $(cat "$LOCAL/out/DONE")"; hf sandbox kill "$(sid)" -y; note "killed"; break; fi
      if too_old; then note "time limit ${KW_MAX_MIN:-55} min reached"; pull || true; hf sandbox kill "$(sid)" -y; note "killed"; break; fi
      sleep 120
    done ;;
  kill) hf sandbox kill "$(sid)" -y; note "killed" ;;
  *) echo "usage: $0 stage|up|loop|pull|kill"; exit 2 ;;
esac
