#!/usr/bin/env bash
# Assemble the B200 실행 꾸러미 on the Mac (server/b200/README_교수님.md, run_all.sh). Code is HEAD of a clean tree.
#
#   KW_JOBS=<jobs.txt from the planning session> bash tools/build_b200_bundle.sh [OUT_DIR]
#   KW_DRYRUN=1 ...                             # list what would go in, build nothing
#   KW_BUNDLE_SLIM=1 ...                        # rehearsal (server/hf_b200_rehearsal.sh): no wheels, no B0 / pre adapters
#   KW_WITH_TORCH=1 ...                         # offline venv route: torch 2.11.0+cu128 and its CUDA wheels in
#                                               # wheels/torch (about 4.0 GB; downloaded inside a linux/amd64 container,
#                                               # since pip on this Mac skips the Linux-only CUDA dependencies)
# Weights are a separate folder (tools/build_b200_weights.sh, the Drive route) or come from the Hub on the server.
#
# OUT_DIR (default ../02_검증/B200_꾸러미_20261202/bundle) gets: run_all.sh, README_교수님.md, jobs.txt,
# requirements_{base,pinned,triton_fallback}.txt, wheels/ (linux x86_64 cp312, hash-checked), code.tar.gz (the whole
# commit: training, validation, gate and threshold tools, folds files), data.tar (provided photos + labels, B0
# adapters, external crops with the 714-row head labels and 337-row train_ext, the v2 text targets, pre/ = the A100
# v2 fold-0 epoch-3 and epoch-2 adapters for the v2_f0 scoring job),
# DATA_FILES.sha256 (every file inside data.tar), FILES.txt (sizes), BUNDLE_MANIFEST.sha256 (every bundle file).
# data.tar holds the competition data: it stays on this Mac until the user hands the bundle over. Its headers carry
# owner and group 0 and no names (bsdtar --uid 0 --gid 0 --numeric-owner); code.tar.gz (git archive) has root/root.
# The outer kw_b200_bundle_<commit>.tar the same way: tar --uid 0 --gid 0 --numeric-owner -cf <it> bundle
# (<commit> = the first 7 characters of the code commit; the bundle's README copy names that file, see finish_bundle)

finish_bundle() {   # OUT code: the README copy gets {BUNDLE_COMMIT7} = the first 7 characters of the code commit (the
  local out="$1" code="$2" r="$1/README_교수님.md"   # outer tar's name), then FILES.txt and BUNDLE_MANIFEST.sha256, so
  [[ "$code" =~ ^[0-9a-f]{7,}$ ]] || { echo "bad commit '$code'"; return 2; }   # the manifest hashes the README as shipped
  sed "s/{BUNDLE_COMMIT7}/${code:0:7}/g" "$r" > "$r.tmp" && mv "$r.tmp" "$r"
  if grep -q '{BUNDLE_COMMIT7}' "$r"; then echo "token left in $r"; return 3; fi
  (cd "$out" && { echo "# B200 bundle, code $code, built $(date -u +%Y-%m-%dT%H:%M:%SZ); bytes  path"
    find . -type f ! -name FILES.txt ! -name BUNDLE_MANIFEST.sha256 -print0 | sort -z | xargs -0 stat -f '%z  %N' | sed 's|  \./|  |'
    echo "# data.tar: $(grep -c . DATA_FILES.sha256) files (DATA_FILES.sha256)"; } > FILES.txt)
  (cd "$out" && find . -type f ! -name BUNDLE_MANIFEST.sha256 -print0 | sort -z | xargs -0 shasum -a 256 | sed 's|  \./|  |' > BUNDLE_MANIFEST.sha256)
}
[ -n "${KW_SOURCE_ONLY:-}" ] && return 0 2> /dev/null   # tests: source the functions only

set -euo pipefail
cd "$(dirname "$0")/.."
P="$(cd .. && pwd)"; DRY="${KW_DRYRUN:-}"
OUT="${1:-$P/02_검증/B200_꾸러미_20261202/bundle}"
JOBS="${KW_JOBS:?KW_JOBS (server/b200/jobs_pass.txt or jobs_fail.txt)}"
DATA="${KW_DATA_SRC:-$P/06_코드/data}"; BIG="$P/06_코드_big/dist"
V2="${KW_V2_DIR:-$P/02_검증/기반v2_20261201/v2f0_inputs}"            # exactly what the v2f0 A100 run saw (ext/)
V2_TEXT="${KW_V2_TEXT_FILE:-$P/02_검증/기반v2_20261201/text/train_v2_negfix.jsonl}"   # J (KW_V2_TEXT=1), --strip-negation
C1="${KW_C1_DIR:-$P/02_검증/B200_꾸러미_20261202/c1}"   # c1 soft targets (tools/build_consensus_soft.py)
V2F0="${KW_V2F0_TAR:-$P/02_검증/분류_v2_20261130/hf/v2f0/out/adapters/v2_f0_e3.tar}"   # A100 fold 0 (KW_PRE_RUN=v2_f0)
V2F0_E2="${KW_V2F0_E2_TAR:-$P/02_검증/분류_v2_20261130/hf/v2f0/mirror/v2_f0/epoch-2.tar}"   # its epoch 2 (the mirror copy)
V2XL="${KW_V2_XL_DIR:-}"            # tier 3 external XL set (folder with head_labels.jsonl, train_ext.jsonl, crops/)
V2CLEAN="${KW_V2_CLEAN_DIR:-$P/02_검증/외부라벨_주최식_20261201/clean_093}"   # Gemini 4: tools/ext_dedupe.py output
if [ -n "${KW_DROP_XL:-}" ]; then   # the XL set was not ready: the bundle's jobs.txt drops the XL tier
  grep -v 'KW_V2_EXT_SET=xl' "$JOBS" > "${TMPDIR:-/tmp}/kw_b200_jobs_noxl.txt"; JOBS="${TMPDIR:-/tmp}/kw_b200_jobs_noxl.txt"; fi
uses() { grep -v '^[[:space:]]*#' "$JOBS" | grep -q -- "$1"; }   # does jobs.txt use this step / env?
if uses KW_V2_SOFT_FILE=; then for f in $(grep -v '^[[:space:]]*#' "$JOBS" | grep -o 'KW_V2_SOFT_FILE=v2_c1/[^ ]*' | sed 's|.*v2_c1/||' | sort -u); do
  [ -f "$C1/$f" ] || { echo "jobs.txt uses v2_c1/$f: not in $C1 (tools/build_consensus_soft.py)"; exit 2; }; done; fi
if uses KW_V2_EXT_SET=xl; then [ -n "$V2XL" ] && [ -f "$V2XL/head_labels.jsonl" ] && [ -d "$V2XL/crops" ] \
  || { echo "jobs.txt uses KW_V2_EXT_SET=xl: give KW_V2_XL_DIR (head_labels.jsonl, train_ext.jsonl, crops/)"; exit 2; }; fi
PIP="${KW_PIP:-python3 -m pip}"
B0_TARS=("$BIG/l4_inputs/f0_e3_bf16.tar" "$BIG/big27_1/out/adapter_e3_bf16.tar" "$BIG/big27_2/out/adapter_e3_bf16.tar")
B0_HF_VAL="$BIG/big27/out/val_e3_hdr/raw.jsonl"
STAGE="$OUT.stage"

for f in "$JOBS" "$DATA/val" "$DATA/train_fmt/v1h_v1c/train.jsonl" "${B0_TARS[@]}" "$B0_HF_VAL" "$V2/ext/head_labels.jsonl" \
         "$V2/ext/train_ext.jsonl" "$V2/ext/crops" "$V2_TEXT" "$V2F0" "$V2F0_E2" server/b200/ref_v2f0_a100_steps.json; do
  [ -e "$f" ] || { echo "missing: $f"; exit 2; }
done
# pre/ (KW_PRE_RUN=v2_f0 in jobs.txt): the A100 fold-0 epoch-3 and epoch-2 adapters; run_all.sh unpacks every
# pre/<run>_eN.tar into runs/<run>/, so each tar must hold epoch-N/... only (also checked in a dry run)
PRE=()
if uses KW_PRE_RUN=v2_f0; then PRE=("$V2F0:v2_f0_e3.tar" "$V2F0_E2:v2_f0_e2.tar"); fi
for x in ${PRE[@]+"${PRE[@]}"}; do
  t="${x%:*}"; n="${x##*_e}"; n="${n%.tar}"
  bad=$(tar -tf "$t" | grep -v "^epoch-$n/" | head -n 3 || true)
  [ -z "$bad" ] || { echo "$t: members outside epoch-$n/ ($bad)"; exit 2; }
done
if [ -n "$DRY" ]; then
  echo "would build $OUT from $(git rev-parse --short=12 HEAD) with $JOBS"
  for x in ${PRE[@]+"${PRE[@]}"}; do echo "pre/${x##*:} <- ${x%:*}"; done
  du -shL "$DATA/val" "${B0_TARS[@]}" "$V2/ext/crops" "$V2_TEXT" "$V2F0" "$V2F0_E2" 2>/dev/null
  exit 0
fi
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "커밋되지 않은 변경이 있습니다"; exit 2; }
code=$(git rev-parse --short=12 HEAD)
mkdir -p "$OUT" "$STAGE"
cp server/b200/run_all.sh server/b200/README_교수님.md server/b200/requirements_base.txt server/b200/requirements_pinned.txt \
   server/b200/requirements_triton_fallback.txt server/b200/requirements_clf_extra.txt server/b200/requirements_torchvision.txt "$OUT/"
cp "$JOBS" "$OUT/jobs.txt"
git archive --format=tar --add-virtual-file="BUNDLE_COMMIT:$code" HEAD | gzip -n > "$OUT/code.tar.gz"

# data.tar = the upload/ folder of run_all.sh: kw_data/, b0/, v2/ext/, v2_text/
rm -rf "$STAGE/p" && mkdir -p "$STAGE/p/kw_data/train_fmt/v1h_v1c" "$STAGE/p/b0" "$STAGE/p/v2" "$STAGE/p/v2_text" "$STAGE/p/pre"
ln -s "$DATA/val" "$STAGE/p/kw_data/val"
ln -s "$DATA/train_fmt/v1h_v1c/train.jsonl" "$STAGE/p/kw_data/train_fmt/v1h_v1c/train.jsonl"
LAWS="${KW_LAWS:-$P/00_원자료/data/kwater-baseline/assets/laws.jsonl}"   # kw.infer_val (fold sentences): KW_RAW_DIR=kw_data
[ -f "$LAWS" ] || { echo "missing: $LAWS"; exit 2; }
mkdir -p "$STAGE/p/kw_data/kwater-baseline/assets" && ln -s "$LAWS" "$STAGE/p/kw_data/kwater-baseline/assets/laws.jsonl"
if [ -z "${KW_BUNDLE_SLIM:-}" ] && { uses val_f || uses envcheck; }; then   # B0 only for jobs that validate it
  for k in 0 1 2; do ln -s "${B0_TARS[$k]}" "$STAGE/p/b0/adapter_f${k}_e3_bf16.tar"; done
  ln -s "$B0_HF_VAL" "$STAGE/p/b0/b0_f0_hf_val_e3.jsonl"
fi
for x in ${PRE[@]+"${PRE[@]}"}; do ln -s "${x%:*}" "$STAGE/p/pre/${x##*:}"; done   # listed in DATA_FILES.sha256 below
if [ -n "$V2XL" ]; then mkdir -p "$STAGE/p/v2_xl" && ln -s "$V2XL" "$STAGE/p/v2_xl/ext"; fi
if uses KW_V2_EXT_SET=clean; then [ -f "$V2CLEAN/head_labels.jsonl" ] || { echo "jobs.txt uses KW_V2_EXT_SET=clean: no $V2CLEAN"; exit 2; }
  mkdir -p "$STAGE/p/v2_clean/ext" && for f in head_labels.jsonl train_ext.jsonl crops; do ln -s "$V2CLEAN/$f" "$STAGE/p/v2_clean/ext/$f"; done; fi
if uses KW_V2_SOFT_FILE=; then mkdir -p "$STAGE/p/v2_c1" && for f in "$C1"/soft_*.jsonl; do ln -s "$f" "$STAGE/p/v2_c1/$(basename "$f")"; done; fi
ln -s "$V2/ext" "$STAGE/p/v2/ext"
ln -s "$V2_TEXT" "$STAGE/p/v2_text/train.jsonl"
(cd "$STAGE/p" && find -L . -type f -print0 | sort -z | xargs -0 shasum -a 256 | sed 's|  \./|  |') > "$OUT/DATA_FILES.sha256"
tar --uid 0 --gid 0 --numeric-owner -C "$STAGE/p" -chf "$OUT/data.tar.tmp" . && mv "$OUT/data.tar.tmp" "$OUT/data.tar"
rm -rf "$STAGE"

# wheels: every pinned package for linux x86_64 cp312 (the image's python), checked against the requirement hashes
if [ -z "${KW_BUNDLE_SLIM:-}" ]; then
mkdir -p "$OUT/wheels"
plat=(--only-binary=:all: --platform manylinux_2_28_x86_64 --platform manylinux_2_27_x86_64 --platform manylinux_2_17_x86_64
      --platform manylinux2014_x86_64 --platform any --python-version 3.12 --implementation cp --dest "$OUT/wheels")
$PIP download -q "${plat[@]}" --require-hashes -r server/b200/requirements_base.txt
$PIP download -q "${plat[@]}" --no-deps --require-hashes -r server/b200/requirements_pinned.txt
$PIP download -q "${plat[@]}" --no-deps --require-hashes -r server/b200/requirements_triton_fallback.txt
$PIP download -q "${plat[@]}" --no-deps --require-hashes -r server/b200/requirements_clf_extra.txt
$PIP download -q "${plat[@]}" --no-deps --require-hashes --index-url https://download.pytorch.org/whl/cu128 \
  -r server/b200/requirements_torchvision.txt
fi
if [ -n "${KW_WITH_TORCH:-}" ]; then
  mkdir -p "$OUT/wheels/torch"
  docker run --rm --platform linux/amd64 -v "$OUT/wheels/torch":/out python:3.12-slim pip download -q -d /out \
    --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple "torch==2.11.0+cu128"
  ls "$OUT/wheels/torch" | grep -q '^torch-2.11.0+cu128-cp312' || { echo "torch wheel missing in wheels/torch"; exit 3; }
fi

finish_bundle "$OUT" "$code"   # README commit token, FILES.txt, BUNDLE_MANIFEST.sha256 (last: it hashes all of the above)
echo "bundle $OUT (code $code, jobs $(grep -cv '^[[:space:]]*\(#\|$\)' "$OUT/jobs.txt")); outer tar: kw_b200_bundle_${code:0:7}.tar"
du -sh "$OUT" "$OUT/data.tar" "$OUT/code.tar.gz"; [ -d "$OUT/wheels" ] && du -sh "$OUT/wheels"; true
