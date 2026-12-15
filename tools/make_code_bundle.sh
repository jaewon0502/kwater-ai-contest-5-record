#!/usr/bin/env bash
# Colab 으로 보낼 코드 묶음을 만든다: git 이 추적하는 파일만 dist/kwater_code_<commit>.tar.gz 로.
#
#   bash tools/make_code_bundle.sh                 HEAD 를 묶는다. 커밋 안 된 변경이나 추적 안 되는 파일이 있으면 멈춘다
#   bash tools/make_code_bundle.sh --allow-dirty   멈추지 않고 경고만 한다 (묶음에는 커밋된 내용만 들어간다)
#   bash tools/make_code_bundle.sh --zip           같은 내용을 dist/kw_code.zip 으로도 만든다 (노트북 02 가 찾는 이름)
#
# 묶음 맨 위에 BUNDLE_COMMIT 파일(커밋 12자리)이 들어간다. Colab 에는 .git 이 없어서 colab/*.sh 와
# kw.bench_baseline 이 이 파일로 어느 코드로 돌렸는지 기록한다.
# 사진과 가중치는 들어가지 않는다: 추적 파일만 묶고, 그래도 그런 확장자나 5MB 넘는 파일이 보이면 멈춘다.
# 같은 커밋으로 다시 만들면 바이트까지 같은 파일이 나온다 (gzip 에 시각을 넣지 않는다).
#
# 올릴 곳: Google Drive 의 MyDrive/kwater/code/ . Colab 에서 푸는 법:
#   mkdir -p /content/kw && tar -xzf /content/drive/MyDrive/kwater/code/kwater_code_<commit>.tar.gz -C /content/kw
#
# 환경 변수: KW_REPO (기본: 이 스크립트의 저장소), KW_DIST (기본: $KW_REPO/dist)
set -euo pipefail

ALLOW_DIRTY=0
WITH_ZIP=0
for arg in "$@"; do
  case "$arg" in
    --allow-dirty) ALLOW_DIRTY=1 ;;
    --zip) WITH_ZIP=1 ;;
    *) echo "모르는 인자: $arg (--allow-dirty, --zip)"; exit 2 ;;
  esac
done

KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DIST="${KW_DIST:-$KW_REPO/dist}"

git -C "$KW_REPO" rev-parse --git-dir >/dev/null 2>&1 || { echo "git 저장소가 아닙니다: $KW_REPO"; exit 2; }
COMMIT="$(git -C "$KW_REPO" rev-parse --short=12 HEAD)"

DIRTY="$(git -C "$KW_REPO" status --porcelain)"
if [ -n "$DIRTY" ]; then
  COUNT="$(printf '%s\n' "$DIRTY" | wc -l | tr -d ' ')"
  echo "커밋되지 않은 변경·추적되지 않는 파일 ${COUNT}개. 묶음에는 들어가지 않습니다:"
  printf '%s\n' "$DIRTY" | head -n 20
  if [ "$COUNT" -gt 20 ]; then echo "  ... 외 $((COUNT - 20))개"; fi
  if [ "$ALLOW_DIRTY" != "1" ]; then
    echo "멈춥니다. 커밋한 뒤 다시 실행하거나 --allow-dirty 를 주세요."
    exit 1
  fi
fi

# Tracked files only, but a photo or a weight file committed by mistake must not travel either.
BAD="$(git -C "$KW_REPO" -c core.quotepath=off ls-tree -r -l HEAD | awk -F '\t' '
  { split($1, meta, " "); size = meta[4]; name = $2; lower = tolower(name) }
  lower ~ /\.(jpg|jpeg|png|gif|bmp|webp|tif|tiff|heic|safetensors|bin|pt|pth|ckpt|onnx|gguf|npy|npz|zip|gz|whl)$/ { print "  확장자: " name; next }
  size != "-" && size + 0 > 5 * 1024 * 1024 { print "  5MB 초과: " name " (" size "바이트)" }
')"
if [ -n "$BAD" ]; then
  echo "묶음에 넣으면 안 되는 파일이 추적되고 있습니다:"
  printf '%s\n' "$BAD"
  exit 1
fi

mkdir -p "$DIST"
OUT="$DIST/kwater_code_${COMMIT}.tar.gz"
# gzip -n: no file name and no timestamp in the header, so the same commit gives the same bytes.
git -C "$KW_REPO" archive --format=tar --add-virtual-file="BUNDLE_COMMIT:${COMMIT}" HEAD | gzip -n -9 > "$OUT.tmp"
mv "$OUT.tmp" "$OUT"

sha() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d ' ' -f 1; else shasum -a 256 "$1" | cut -d ' ' -f 1; fi; }

FILES="$(tar -tzf "$OUT" | grep -c -v '/$')"
echo "묶음: $OUT"
echo "  커밋 $COMMIT · 파일 ${FILES}개 · $(wc -c < "$OUT" | tr -d ' ')바이트 · sha256 $(sha "$OUT")"
if [ "$WITH_ZIP" = "1" ]; then
  ZIP="$DIST/kw_code.zip"
  git -C "$KW_REPO" archive --format=zip --add-virtual-file="BUNDLE_COMMIT:${COMMIT}" -o "$ZIP" HEAD
  echo "묶음: $ZIP · sha256 $(sha "$ZIP")"
fi
echo "Drive 의 MyDrive/kwater/code/ 에 올리세요."
