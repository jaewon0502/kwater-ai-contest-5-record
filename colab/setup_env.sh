#!/usr/bin/env bash
# Colab 런타임을 채점 환경 버전에 맞춘다: 베이스라인 wheelhouse 의 휠을 --no-deps 로 설치하고 남은 차이를 표로 찍는다.
#
#   bash colab/setup_env.sh            설치 → 버전 표 (이미 맞으면 설치를 건너뛴다)
#   bash colab/setup_env.sh --check    설치하지 않고 버전 표만. lock 의 패키지 버전이 다르면 종료 코드 1
#   bash colab/setup_env.sh --print    실행할 pip 명령만 찍는다 (아무것도 바꾸지 않는다)
#
# 설치하는 것: 베이스라인 requirements.lock 의 5개(transformers, peft, accelerate, huggingface-hub,
# tokenizers). 채점 서버가 기본 이미지 위에 덮어 설치하는 것과 같은 휠이고, 해시도 lock 과 대조한다.
# torch 는 설치하지 않는다(2.5GB, 런타임 버전을 2026.07 로 고르는 것으로 맞춘다). 차이는 표에 찍힌다.
#
# 설치 위치 (KW_ENV_MODE)
#   target (기본)  $KW_SITE (/content/kw_site) 에 설치하고 $KW_ENV_FILE (/content/kw_env.sh) 에 PYTHONPATH 한 줄을
#                  적는다. 런타임의 dist-packages 는 건드리지 않는다. 이후 셸에서:  source /content/kw_env.sh
#                  (colab/run_d1_baseline.sh 는 이 파일이 있으면 알아서 읽는다)
#   system         런타임의 site-packages 에 바로 설치한다. 노트북 00·02 와 같은 방식이고 /content 밖이 바뀐다.
# target 모드에서 이 스크립트가 쓰는 곳은 $KW_CONTENT_ROOT (/content) 아래뿐이다. pip 캐시도 쓰지 않는다.
#
# 환경 변수: KW_RAW_DIR (/content), KW_BASELINE_DIR ($KW_RAW_DIR/kwater-baseline), KW_SITE, KW_ENV_FILE,
#           KW_ENV_MODE (target), KW_CONTENT_ROOT (/content), PY (python3)
set -euo pipefail

MODE="install"
case "${1:-}" in
  "") ;;
  --check) MODE="check" ;;
  --print) MODE="print" ;;
  *) echo "모르는 인자: $1 (--check, --print)"; exit 2 ;;
esac

KW_CONTENT_ROOT="${KW_CONTENT_ROOT:-/content}"
KW_RAW_DIR="${KW_RAW_DIR:-/content}"
BASE="${KW_BASELINE_DIR:-$KW_RAW_DIR/kwater-baseline}"
KW_SITE="${KW_SITE:-$KW_CONTENT_ROOT/kw_site}"
KW_ENV_FILE="${KW_ENV_FILE:-$KW_CONTENT_ROOT/kw_env.sh}"
KW_ENV_MODE="${KW_ENV_MODE:-target}"
PY="${PY:-python3}"
LOCK="$BASE/requirements.lock"
WHEELS="$BASE/wheelhouse"

case "$KW_ENV_MODE" in
  target|system) ;;
  *) echo "KW_ENV_MODE 는 target 또는 system 입니다: $KW_ENV_MODE"; exit 2 ;;
esac

# An earlier target install is part of the environment being described.
if [ -d "$KW_SITE" ]; then
  case ":${PYTHONPATH:-}:" in
    *":$KW_SITE:"*) ;;
    *) export PYTHONPATH="$KW_SITE${PYTHONPATH:+:$PYTHONPATH}" ;;
  esac
fi

versions() {
  # Prints the table. Exit code 1 when a package of the lock has another version than the lock says.
  "$PY" - "$LOCK" <<'EOF'
import importlib.metadata as md
import re
import sys
from pathlib import Path

# Base image of the scoring server (kit README section 8). The lock's packages replace the image's.
IMAGE = {"torch": "2.11.0+cu128", "torchvision": "0.26.0+cu128", "numpy": "2.2.6", "pillow": "11.3.0",
         "safetensors": "0.8.0", "jsonschema": "4.26.0"}
lock = {}
lock_path = Path(sys.argv[1])
if lock_path.is_file():
    for line in lock_path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s*([A-Za-z0-9_.-]+)==([^\s]+)", line)
        if match:
            lock[match.group(1).lower().replace("_", "-")] = match.group(2)
else:
    print(f"주의: {lock_path} 가 없습니다. lock 과의 비교를 건너뜁니다.")


def installed(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


rows, wrong_lock, gaps = [], [], []
python = sys.version.split()[0]
rows.append(("python", "3.12.x", python, "같음" if python.startswith("3.12.") else "다름"))
if not python.startswith("3.12."):
    gaps.append(f"python {python}")
for name, want in lock.items():
    have = installed(name)
    same = have == want
    rows.append((name, want + " (lock)", have or "없음", "같음" if same else "다름"))
    if not same:
        wrong_lock.append(f"{name} {have or '없음'} (필요 {want})")
for name, want in IMAGE.items():
    have = installed(name)
    same = have == want
    rows.append((name, want + " (이미지)", have or "없음", "같음" if same else "다름"))
    if not same:
        gaps.append(f"{name} {have or '없음'} (이미지 {want})")
print("| 패키지 | 채점 환경 | 지금 | 판정 |")
print("|---|---|---|---|")
for row in rows:
    print("| " + " | ".join(row) + " |")
try:
    import torch
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        print(f"GPU: {torch.cuda.get_device_name(0)} {total:.1f}GiB · CUDA {torch.version.cuda} · bf16 {'지원' if torch.cuda.is_bf16_supported() else '미지원'}")
        if "L4" not in torch.cuda.get_device_name(0):
            gaps.append(f"GPU {torch.cuda.get_device_name(0)} (채점 서버는 L4 24GB)")
    else:
        print("GPU: CUDA 를 쓸 수 없습니다")
        gaps.append("CUDA 없음")
    have = torch.__version__
    if have != IMAGE["torch"]:
        print(f"torch 차이: 지금 {have} · 채점 이미지 {IMAGE['torch']}. 시간 측정은 근사치로 봅니다"
              " (런타임 버전을 2026.07 로 골랐는지 확인하세요).")
    else:
        print(f"torch 차이: 없음 ({have})")
except ImportError:
    print("torch 를 import 할 수 없습니다")
    gaps.append("torch 없음")
print("채점 환경과 다른 것: " + ("; ".join(wrong_lock + gaps) if wrong_lock or gaps else "없음"))
if wrong_lock:
    print("lock 패키지 불일치: " + "; ".join(wrong_lock))
    sys.exit(1)
EOF
}

pip_command() {
  # One argument per line, so that paths with spaces survive.
  if [ "$KW_ENV_MODE" = "target" ]; then
    printf '%s\n' "$PY" -m pip install --quiet --no-cache-dir --no-deps --no-index --find-links "$WHEELS" \
      --upgrade --target "$KW_SITE"
  else
    printf '%s\n' "$PY" -m pip install --quiet --no-deps --no-index --find-links "$WHEELS"
  fi
  if [ -f "$LOCK" ]; then
    printf '%s\n' --require-hashes -r "$LOCK"
  else
    ls "$WHEELS"/*.whl
  fi
}

inside_root() {
  case "$1" in
    "$KW_CONTENT_ROOT"/*) return 0 ;;
    *) return 1 ;;
  esac
}

if [ "$MODE" = "check" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
  fi
  versions
  exit 0
fi

[ -d "$WHEELS" ] || { echo "wheelhouse 가 없습니다: $WHEELS (kwater-baseline 을 먼저 푸세요)"; exit 2; }
if [ "$KW_ENV_MODE" = "target" ]; then
  inside_root "$KW_SITE" || { echo "KW_SITE 가 $KW_CONTENT_ROOT 밖입니다: $KW_SITE"; exit 2; }
  inside_root "$KW_ENV_FILE" || { echo "KW_ENV_FILE 이 $KW_CONTENT_ROOT 밖입니다: $KW_ENV_FILE"; exit 2; }
fi

COMMAND=()
while IFS= read -r part; do COMMAND+=("$part"); done < <(pip_command)

if [ "$MODE" = "print" ]; then
  echo "설치 방식: $KW_ENV_MODE"
  printf '%q ' "${COMMAND[@]}"; echo
  if [ "$KW_ENV_MODE" = "target" ]; then
    echo "그다음 $KW_ENV_FILE 에 PYTHONPATH=$KW_SITE 를 적습니다."
  fi
  exit 0
fi

# Without a lock there is nothing to compare against, so "already the same" cannot be known.
if [ -f "$LOCK" ] && versions >/dev/null 2>&1; then
  echo "lock 의 패키지가 이미 같은 버전입니다. 설치를 건너뜁니다."
else
  echo "설치 ($KW_ENV_MODE): ${COMMAND[*]}"
  if [ "$KW_ENV_MODE" = "target" ]; then
    mkdir -p "$KW_SITE"
  fi
  "${COMMAND[@]}"
fi
if [ "$KW_ENV_MODE" = "target" ] && [ -d "$KW_SITE" ]; then
  {
    echo "# colab/setup_env.sh 가 만든 파일: wheelhouse 패키지를 런타임 것보다 먼저 찾게 한다."
    echo "case \":\${PYTHONPATH:-}:\" in"
    echo "  *\":$KW_SITE:\"*) ;;"
    echo "  *) export PYTHONPATH=\"$KW_SITE\${PYTHONPATH:+:\$PYTHONPATH}\" ;;"
    echo "esac"
  } > "$KW_ENV_FILE"
  # shellcheck disable=SC1090
  . "$KW_ENV_FILE"
  echo "PYTHONPATH 를 $KW_ENV_FILE 에 적었습니다. 다른 셸에서는:  source $KW_ENV_FILE"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
fi
versions
