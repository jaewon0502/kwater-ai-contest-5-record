#!/usr/bin/env bash
# Mac side of the seed-2 judgement measurement (02_검증/분류_v2_20261130/prereg_seed2.md 2-1): one private HF l4x1
# sandbox in the organiser's scoring image, the 2-1 probe's setup (02_검증/분류_v2_20261130/probe21/probe21_drive.sh),
# four header-only EXL3 validations (server/s2_l4_inner.sh), then tools/seed2_gate.py final on this Mac.
#
#   KW_S2_ADAPTERS=<dir with s2_f{0,1,2}_e3.tar from the s2f* jobs> KW_MAX_HOURS=1.3 server/hf_s2_l4.sh stage | up | loop | pull | kill | gate
#   KW_L4_JOB=distill0 KW_DISTILL_ADAPTER=<distill_f0_e3.tar from the d0 job> KW_MAX_HOURS=1.2 server/hf_s2_l4.sh ...
#     fall distillation fold-0 judgement (02_검증/증류_추락_20261201/prereg_distill_fall.md §2): fold-0 photos only,
#     B0 f0, seed-2 f0 (02_검증/분류_v2_20261130/hf/s2f0/out/adapters/s2_f0_e3.tar) and the candidate; gate =
#     tools/distill_gate.py
#
# stage  casts the three fp32 seed-2 fold adapters to bf16 (06_코드_big/big/cast_adapter_bf16.py, read only), builds
#        the photo tar of folds 0-2 (06_코드_big/big/make_l4_subset.py) and the code tar of big-exl3 4b3e658 (the probe's
#        code; git archive, nothing in 06_코드_big changes), all in $KW_S2L4_STAGE outside the repo.
# up     creates the sandbox (l4x1, scoring image, 30 min idle timeout), uploads, deletes the staging folder, spawns.
# loop   pulls /work/out every 3 minutes; kills the sandbox at DONE or once it has existed KW_MAX_HOURS.
# gate   tools/seed2_gate.py final on the pulled raws (writes gate_seed2.json, and select_seed2.json on adopt).
# The provided photos go to this private sandbox only and disappear with kill; no repo, no bucket. Runs only after the
# user's own go-ahead in session C. KW_DRYRUN=1 prints the commands only.
set -euo pipefail
cd "$(dirname "$0")/.."
P="$(cd .. && pwd)"; BIG="$P/06_코드_big"; NEXT="$(pwd)"
HF="${HF_CLI:-$P/06_코드/.venv-hf/bin/hf}"; PY="${KW_MAC_PYTHON:-$P/06_코드/.venv/bin/python}"
L4JOB="${KW_L4_JOB:-s2}"
case "$L4JOB" in
  s2) DEF_LOCAL="$P/02_검증/분류_v2_20261130/hf/s2l4"; SPECS="b0_f0:0 s2_f0:0 s2_f1:1 s2_f2:2"; TAGS="s2_f0 s2_f1 s2_f2"; FOLDS="0 1 2" ;;
  distill0) DEF_LOCAL="$P/02_검증/증류_추락_20261201/hf/l4"; SPECS="b0_f0:0 s2_f0:0 distill_f0:0"; TAGS="s2_f0 distill_f0"; FOLDS="0" ;;
  v2f0) DEF_LOCAL="$P/02_검증/기반v2_20261201/hf/l4"; SPECS="b0_f0:0 s2_f0:0 v2_f0:0:1048576"; TAGS="s2_f0 v2_f0"; FOLDS="0" ;;
  *) echo "KW_L4_JOB must be s2, distill0 or v2f0"; exit 2 ;;
esac
LOCAL="${KW_LOCAL:-$DEF_LOCAL}"; mkdir -p "$LOCAL/out"
STAGE="${KW_S2L4_STAGE:-${TMPDIR:-/tmp}/kw_s2l4_stage}"; DRY="${KW_DRYRUN:-}"
CODE_COMMIT=4b3e658
IMAGE="ghcr.io/jiwoochris/kwater-runtime@sha256:2e924d941c41876e9eb1de79a1af7eaf796aacb1210fb86f6ff3345cc7c58d64"
ID_FILE="$LOCAL/sandbox.id"; LEDGER="$LOCAL/ledger.jsonl"
export HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 KW_DATA_DIR="${KW_DATA_DIR:-$P/06_코드/data}"   # gate reads truth/idmap
note() { echo "{\"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\", \"event\": \"$1\", \"sandbox\": \"$(cat "$ID_FILE" 2>/dev/null)\"}" >> "$LEDGER"; echo "[$(date +%H:%M:%S)] $1"; }
sid() { cat "$ID_FILE"; }
x() { if [ -n "$DRY" ]; then echo "+ $*"; else "$@"; fi; }
TO=$(command -v timeout || command -v gtimeout || true)   # every hf call is time-limited (a hung call once stalled a pull loop)
hf() { if [ -n "$DRY" ]; then echo "+ $HF $*"; elif [ -n "$TO" ]; then "$TO" "${KW_HF_TIMEOUT:-900}" "$HF" "$@"; else "$HF" "$@"; fi; }
put() {   # local file -> sandbox path in 90 MB parts, three tries each, joined and sha256-checked there (a 750 MB
          # one-piece copy timed out on 11/30)
  local src="$1" dst="$2" want got f t d; d="$STAGE/parts_$(basename "$src")"
  if [ -n "$DRY" ]; then echo "+ put $src -> $dst (90 MB parts)"; return; fi
  want=$(shasum -a 256 "$src" | cut -c1-64); mkdir -p "$d"; split -b 90m "$src" "$d/p_"
  hf sandbox exec "$(sid)" mkdir -p "/work/parts/$(basename "$src")" > /dev/null
  for f in "$d"/p_*; do
    for t in 1 2 3; do hf sandbox cp "$f" "$(sid):/work/parts/$(basename "$src")/$(basename "$f")" > /dev/null && break
      [ "$t" = 3 ] && { note "upload of $src failed three times"; exit 3; }; done
  done
  got=$(hf sandbox exec "$(sid)" bash -c "cat /work/parts/$(basename "$src")/p_* > $dst && sha256sum $dst | cut -c1-64")
  [ "$got" = "$want" ] || { note "$dst sha256 differs after upload"; exit 3; }
}

stage() {
  x rm -rf "$STAGE"; x mkdir -p "$STAGE/in"
  local tag src
  for tag in $TAGS; do
    case "$L4JOB:$tag" in
      s2:*) src="${KW_S2_ADAPTERS:?KW_S2_ADAPTERS (folder with s2_f0_e3.tar, s2_f1_e3.tar, s2_f2_e3.tar)}/${tag}_e3.tar" ;;
      distill0:s2_f0) src="$P/02_검증/분류_v2_20261130/hf/s2f0/out/adapters/s2_f0_e3.tar" ;;
      distill0:distill_f0) src="${KW_DISTILL_ADAPTER:?KW_DISTILL_ADAPTER (distill_f0_e3.tar of the d0 job)}" ;;
      v2f0:s2_f0) src="$P/02_검증/분류_v2_20261130/hf/s2f0/out/adapters/s2_f0_e3.tar" ;;
      v2f0:v2_f0) src="${KW_V2_ADAPTER:?KW_V2_ADAPTER (v2_f0_e3.tar of the v2f0 job)}" ;;
    esac
    x "$PY" "$BIG/big/cast_adapter_bf16.py" --src-tar "$src" --out-tar "$STAGE/in/${tag}_e3_bf16.tar"
  done
  x cp "$BIG/dist/l4_inputs/f0_e3_bf16.tar" "$STAGE/in/b0_f0_e3_bf16.tar"
  x cp "$BIG/dist/v2pre/caselib2/coop_autotune_v1.bin" "$BIG/dist/v2pre/caselib2/triton_cache.tar" "$STAGE/in/"
  x cp "$NEXT/server/s2_l4_inner.sh" "$STAGE/s2_l4_inner.sh"
  ( cd "$BIG" && KW_DATA_DIR=../06_코드/data x "$PY" big/make_l4_subset.py --folds $FOLDS --out "$STAGE/data.tar" \
    && x tar -C "$P/00_원자료/data" -rf "$STAGE/data.tar" kwater-baseline/assets/laws.jsonl \
    && if [ -n "$DRY" ]; then echo "+ git archive $CODE_COMMIT"; else git archive --format=tar --add-virtual-file="BUNDLE_COMMIT:$CODE_COMMIT" "$CODE_COMMIT" | gzip -n > "$STAGE/code.tar.gz"; fi )
  [ -n "$DRY" ] || ( cd "$STAGE" && shasum -a 256 in/* > inputs.sha256 && cat inputs.sha256 && ls -la "$STAGE" )
}

up() {
  [ -n "$DRY" ] || [ -f "$STAGE/code.tar.gz" ] || { echo "stage 를 먼저 하세요"; exit 2; }
  if [ -n "$DRY" ]; then echo "dry-sandbox" > "$ID_FILE"; echo "+ Sandbox.create($IMAGE, l4x1)"; else
  "$(dirname "$HF")/python" - "$IMAGE" "$ID_FILE" "${KW_START_TIMEOUT:-1800}" <<'PY'
import sys
from huggingface_hub._sandbox import Sandbox
image, id_file, wait = sys.argv[1], sys.argv[2], int(sys.argv[3])   # 12/02: an l4x1 was not ready in 1800 s
box = Sandbox.create(image=image, flavor="l4x1", idle_timeout="30m", labels={"kwater-cls-v2": "s2l4"}, start_timeout=wait)
open(id_file, "w").write(box.id + "\n")
box.close()
PY
  fi
  date +%s > "$LOCAL/created_epoch"
  note "created $(sid) (scoring image, l4x1)"
  hf sandbox exec "$(sid)" mkdir -p /work/kw /work/kw_data /work/in /work/out
  hf sandbox cp "$STAGE/code.tar.gz" "$(sid):/work/code.tar.gz"
  put "$STAGE/data.tar" /work/data.tar
  for f in b0_f0_e3_bf16.tar $(for t in $TAGS; do echo "${t}_e3_bf16.tar"; done) triton_cache.tar; do
    put "$STAGE/in/$f" "/work/in/$f"
  done
  hf sandbox cp "$STAGE/in/coop_autotune_v1.bin" "$(sid):/work/in/coop_autotune_v1.bin"
  hf sandbox cp "$STAGE/s2_l4_inner.sh" "$(sid):/work/s2_l4_inner.sh"
  hf sandbox exec "$(sid)" bash -c 'tar -xzf /work/code.tar.gz -C /work/kw && tar -xf /work/data.tar -C /work/kw_data && rm -f /work/data.tar /work/code.tar.gz'
  [ -n "$DRY" ] || { cp "$STAGE/inputs.sha256" "$LOCAL/inputs_mac.sha256"; rm -rf "$STAGE"; }
  note "uploaded code $CODE_COMMIT, folds $FOLDS photos, b0_f0 + $TAGS adapters, tune file, triton cache (staging deleted)"
  hf sandbox spawn "$(sid)" env KW_L4_SPECS="$SPECS" bash /work/s2_l4_inner.sh
  note "spawned s2_l4_inner.sh"
}

pull() {
  local f
  for f in $(hf sandbox exec "$(sid)" bash -c "cd /work/out 2>/dev/null && find . -type f -size -50M | sed 's|^./||'"); do
    mkdir -p "$LOCAL/out/$(dirname "$f")"
    hf sandbox cp "$(sid):/work/out/$f" "$LOCAL/out/$f.part" > /dev/null && mv "$LOCAL/out/$f.part" "$LOCAL/out/$f"
  done
  tail -n 2 "$LOCAL/out/steps.log" 2>/dev/null || true
}

too_old() {
  [ -n "${KW_MAX_HOURS:-}" ] && [ -f "$LOCAL/created_epoch" ] || return 1
  [ $(( $(date +%s) - $(cat "$LOCAL/created_epoch") )) -ge "$(printf '%.0f' "$(echo "${KW_MAX_HOURS} * 3600" | bc)")" ]
}

gate() {
  if [ "$L4JOB" = v2f0 ]; then
    x "$PY" tools/v2_gate.py --b0 "$LOCAL/out/val_b0_f0/raw.jsonl" --s2 "$LOCAL/out/val_s2_f0/raw.jsonl" \
      --cand "$LOCAL/out/val_v2_f0/raw.jsonl" --json "$LOCAL/gate_v2_f0.json"
    return
  fi
  if [ "$L4JOB" = distill0 ]; then
    x "$PY" tools/distill_gate.py --b0 "$LOCAL/out/val_b0_f0/raw.jsonl" --s2 "$LOCAL/out/val_s2_f0/raw.jsonl" \
      --cand "$LOCAL/out/val_distill_f0/raw.jsonl" --json "$LOCAL/gate_distill_f0.json"
    return
  fi
  x "$PY" tools/seed2_gate.py final --s2 "0=$LOCAL/out/val_s2_f0/raw.jsonl" --s2 "1=$LOCAL/out/val_s2_f1/raw.jsonl" \
    --s2 "2=$LOCAL/out/val_s2_f2/raw.jsonl" --b0-check "$LOCAL/out/val_b0_f0/raw.jsonl" --work "$LOCAL/avg" \
    --json "$LOCAL/gate_seed2.json" --select "$LOCAL/select_seed2.json"
}

case "${1:-}" in
  stage) stage ;;
  up) up ;;
  pull) pull ;;
  loop)
    while true; do
      pull || note "pull failed (will retry)"
      if [ -f "$LOCAL/out/DONE" ]; then note "DONE: $(cat "$LOCAL/out/DONE")"; hf sandbox kill "$(sid)" -y; note "killed"; break; fi
      if too_old; then note "time limit ${KW_MAX_HOURS}h reached"; pull || true; hf sandbox kill "$(sid)" -y; note "killed"; break; fi
      [ -n "$DRY" ] && break
      sleep 180
    done ;;
  kill) hf sandbox kill "$(sid)" -y; note "killed" ;;
  gate) gate ;;
  *) echo "usage: KW_S2_ADAPTERS=... KW_MAX_HOURS=... $0 stage|up|loop|pull|kill|gate"; exit 2 ;;
esac
