#!/usr/bin/env bash
# Q21 ② (Qwen/Qwen3.5-4B) 용 별도 환경: transformers 5.2.0 묶음을 /content/kw_site_q35 에 설치하고
# /content/kw_env_q35.sh 를 쓴다. 대회 환경(/content/kw_site, transformers 4.57.1)과 런타임의 site-packages 는 건드리지 않는다.
#
#   bash colab/setup_env_q35.sh            설치 → 확인 (이미 맞으면 설치를 건너뛴다)
#   bash colab/setup_env_q35.sh --check    설치하지 않고 확인만. 맞지 않으면 종료 코드 1
#   bash colab/setup_env_q35.sh --print    실행할 pip 명령만 찍는다
#
# 설치하는 것: colab/q35_requirements.lock 의 15개 (--no-deps --only-binary=:all: --require-hashes). torch 와 triton 은
# Colab 이미지의 것을 그대로 쓴다(fla-core 는 triton >= 3.3 이 필요하다). 이후 셸에서:  source /content/kw_env_q35.sh
# 그 파일은 PYTHONPATH 에서 /content/kw_site(4.57.1)를 빼고 /content/kw_site_q35 를 맨 앞에 둔다(다른 항목은 그대로).
# 확인 결과(파이썬·torch·triton·transformers·peft·fla 등의 버전, fla 빠른 경로를 쓸 수 있는지, Qwen3.5 클래스 import,
# 설치한 패키지의 의존성)는 $KW_Q35_VERSIONS (/content/kw_q35_versions.json) 에 남는다.
#
# 환경 변수: KW_CONTENT_ROOT (/content), KW_SITE_Q35, KW_ENV_Q35, KW_Q35_VERSIONS, KW_SITE (4.57.1 환경, /content/kw_site), PY (python3)
set -euo pipefail

MODE="install"
case "${1:-}" in
  "") ;;
  --check) MODE="check" ;;
  --print) MODE="print" ;;
  *) echo "모르는 인자: $1 (--check, --print)"; exit 2 ;;
esac

KW_REPO="${KW_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
KW_CONTENT_ROOT="${KW_CONTENT_ROOT:-/content}"
KW_SITE_Q35="${KW_SITE_Q35:-$KW_CONTENT_ROOT/kw_site_q35}"
KW_ENV_Q35="${KW_ENV_Q35:-$KW_CONTENT_ROOT/kw_env_q35.sh}"
KW_Q35_VERSIONS="${KW_Q35_VERSIONS:-$KW_CONTENT_ROOT/kw_q35_versions.json}"
KW_SITE_OLD="${KW_SITE:-$KW_CONTENT_ROOT/kw_site}"
LOCK="$KW_REPO/colab/q35_requirements.lock"
PY="${PY:-python3}"

for path in "$KW_SITE_Q35" "$KW_ENV_Q35" "$KW_Q35_VERSIONS"; do
  case "$path" in "$KW_CONTENT_ROOT"/*) ;; *) echo "$KW_CONTENT_ROOT 밖입니다: $path"; exit 2 ;; esac
done
[ -f "$LOCK" ] || { echo "lock 이 없습니다: $LOCK"; exit 2; }

write_env() {
  {
    echo "# colab/setup_env_q35.sh 가 만든 파일: Qwen3.5 용 transformers 5.2.0 묶음($KW_SITE_Q35)을 먼저 찾고 4.57.1 묶음($KW_SITE_OLD)은 뺀다."
    echo "_kw_pp=\"$KW_SITE_Q35\"; _kw_rest=\"\${PYTHONPATH:-}\""
    echo "while [ -n \"\$_kw_rest\" ]; do"
    echo "  _kw_p=\"\${_kw_rest%%:*}\""
    echo "  case \"\$_kw_rest\" in *:*) _kw_rest=\"\${_kw_rest#*:}\" ;; *) _kw_rest=\"\" ;; esac"
    echo "  case \"\$_kw_p\" in \"\"|\"$KW_SITE_Q35\"|\"$KW_SITE_OLD\") ;; *) _kw_pp=\"\$_kw_pp:\$_kw_p\" ;; esac"
    echo "done"
    echo "export PYTHONPATH=\"\$_kw_pp\" KW_Q35_ENV=1"
    echo "unset _kw_pp _kw_rest _kw_p"
  } > "$KW_ENV_Q35"
}

check() {
  # Exit code 1 when a pinned package is not the lock's version, an import fails, or a dependency is missing.
  "$PY" - "$LOCK" "$KW_SITE_Q35" "$KW_Q35_VERSIONS" <<'EOF'
import importlib.metadata as md
import json
import re
import sys
import time
from pathlib import Path

lock_path, site, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
pins = {}
for line in lock_path.read_text(encoding="utf-8").splitlines():
    match = re.match(r"\s*([A-Za-z0-9_.-]+)==([^\s]+)", line)
    if match:
        pins[match.group(1).lower().replace("_", "-")] = match.group(2)
norm = lambda name: re.sub(r"[-_.]+", "-", name).lower()
report = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": sys.version.split()[0],
          "site": str(site), "packages": {}, "wrong": [], "missing_deps": [], "import_errors": []}
dists = {}
for dist in md.distributions():          # sys.path order: the first one is the one Python imports
    dists.setdefault(norm(dist.metadata["Name"] or ""), dist)
for name, want in pins.items():
    dist = dists.get(norm(name))
    have = dist.version if dist else None
    where = str(dist.locate_file("")) if dist else None
    report["packages"][name] = {"version": have, "pinned": want, "location": where}
    if have != want or not (where or "").startswith(str(site)):
        report["wrong"].append(f"{name} {have} at {where} (pinned {want} in {site})")
try:
    from packaging.requirements import Requirement
    from packaging.markers import default_environment
    env = default_environment()
    for name in pins:
        dist = dists.get(norm(name))
        for raw in (dist.requires or []) if dist else []:
            req = Requirement(raw)
            if req.marker is not None and not req.marker.evaluate(dict(env, extra="")):
                continue
            got = dists.get(norm(req.name))
            if got is None or (req.specifier and not req.specifier.contains(got.version, prereleases=True)):
                report["missing_deps"].append(f"{name} needs {raw}; have {got.version if got else 'none'}")
except Exception as exc:          # packaging missing: no dependency check
    report["missing_deps"].append(f"dependency check failed: {type(exc).__name__}: {exc}")
for module in ("torch", "triton", "numpy", "safetensors", "PIL", "einops"):
    try:
        imported = __import__(module)
        report["packages"].setdefault(module, {})["version"] = getattr(imported, "__version__", "?")
    except Exception as exc:
        report["import_errors"].append(f"{module}: {type(exc).__name__}: {exc}")
try:
    import torch
    report["cuda"] = torch.version.cuda
    report["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    import transformers, peft, tokenizers, huggingface_hub
    from transformers import Qwen3_5ForConditionalGeneration  # noqa: F401
    from transformers.utils import import_utils
    report["transformers_file"] = transformers.__file__
    report["fla_available"] = bool(import_utils.is_flash_linear_attention_available())
    report["causal_conv1d_available"] = bool(import_utils.is_causal_conv1d_available())
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule  # noqa: F401
    from fla.modules import FusedRMSNormGated  # noqa: F401
    import triton
    major, minor = (int(x) for x in triton.__version__.split(".")[:2])
    report["triton_ok"] = (major, minor) >= (3, 3)
    if not report["triton_ok"]:
        report["import_errors"].append(f"triton {triton.__version__} < 3.3 (fla-core needs >= 3.3)")
except Exception as exc:
    report["import_errors"].append(f"{type(exc).__name__}: {exc}")
out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
rows = [(k, v.get("version"), v.get("pinned", "(이미지)")) for k, v in report["packages"].items()]
print("| 패키지 | 지금 | 고정 |\n|---|---|---|")
for row in rows:
    print("| " + " | ".join(str(c) for c in row) + " |")
print(f"python {report['python']} · CUDA {report.get('cuda')} · GPU {report.get('gpu')} · fla 빠른 경로 {report.get('fla_available')} "
      f"· causal-conv1d {report.get('causal_conv1d_available')} (없으면 torch 대체)")
for key in ("wrong", "missing_deps", "import_errors"):
    for item in report[key]:
        print(f"문제({key}): {item}")
sys.exit(1 if report["wrong"] or report["import_errors"] or [d for d in report["missing_deps"] if "dependency check failed" not in d] else 0)
EOF
}

COMMAND=("$PY" -m pip install --quiet --no-cache-dir --no-deps --only-binary=:all: --require-hashes --upgrade
         --target "$KW_SITE_Q35" -r "$LOCK")
if [ "$MODE" = "print" ]; then
  printf '%q ' "${COMMAND[@]}"; echo
  echo "그다음 $KW_ENV_Q35 를 씁니다 (PYTHONPATH: $KW_SITE_Q35 앞에, $KW_SITE_OLD 뺌)."
  exit 0
fi

write_env
# shellcheck disable=SC1090
. "$KW_ENV_Q35"
if [ "$MODE" = "check" ]; then
  check
  exit $?
fi
if [ -d "$KW_SITE_Q35" ] && check >/dev/null 2>&1; then
  echo "Qwen3.5 묶음이 이미 맞습니다 ($KW_SITE_Q35). 설치를 건너뜁니다."
else
  echo "설치: ${COMMAND[*]}"
  mkdir -p "$KW_SITE_Q35"
  t0=$(date +%s)
  "${COMMAND[@]}"
  echo "설치 $(( $(date +%s) - t0 ))초"
fi
check
echo "PYTHONPATH 를 $KW_ENV_Q35 에 적었습니다. 다른 셸에서는:  source $KW_ENV_Q35"
