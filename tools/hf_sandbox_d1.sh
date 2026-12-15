#!/usr/bin/env bash
# D1 베이스라인 실측을 Hugging Face 샌드박스(채점 이미지, L4)에서 한 줄로 돌린다.
#
#   bash tools/hf_sandbox_d1.sh plan                    올라갈 파일 목록과 크기만 찍는다 (아무것도 복사하거나 보내지 않음)
#   bash tools/hf_sandbox_d1.sh stage                   data/hf_stage/real/ 에 올릴 묶음을 만든다 (맥 안에서만)
#   bash tools/hf_sandbox_d1.sh --confirm-upload run    샌드박스 생성 → 묶음 복사 → 풀기 → 실측 시작 (분리 프로세스)
#   bash tools/hf_sandbox_d1.sh wait [초]               끝나거나 초가 지날 때까지 로그를 따라간다
#   bash tools/hf_sandbox_d1.sh status                  지금 상태와 로그 끝부분
#   bash tools/hf_sandbox_d1.sh fetch                   결과 폴더를 experiments/d1_hf/<시각>/ 으로 가져온다 (사진이 있으면 거부)
#   bash tools/hf_sandbox_d1.sh kill                    샌드박스를 끝낸다 (기록된 id + 꼬리표 kwater-d1 이 붙은 실행 중 작업 전부)
#   bash tools/hf_sandbox_d1.sh --confirm-upload all    stage → run → wait → fetch → kill. 오류·중단에도 kill 은 반드시 한다
#
# 옵션 (하위 명령 앞뒤 어디든)
#   --dry-run-fake     대회 자료 없이 같은 흐름을 돈다: 여기서 새로 쓴 대역 베이스라인(주최 측 코드 없음), 합성 잡음 사진 10장,
#                      손으로 쓴 정답, 우리 코드 kw/ 만(대회 자료에서 나온 json 3개는 빼고 대체 스키마·대체 키트 검사기를 넣음),
#                      합성 휠 1개로 오프라인 설치 경로까지. 기반 모델 내려받기는 건너뛴다. 기본 flavor cpu-basic
#   --flavor F         기본: 실제 l4x1, 시험 cpu-basic
#   --idle-timeout T   샌드박스가 할 일 없이 이만큼 있으면 스스로 꺼진다. 기본: 실제 60m, 시험 15m
#   --confirm-upload   실제 자료(베이스라인 폴더·어댑터·휠·법령/학습 파일·검증 사진 200장·코드 묶음)를 올리는 run/all 에
#                      꼭 필요하다. 사용자 승인을 받은 뒤에만 준다. 시험 실행에는 필요 없다
#
# 환경 변수
#   KW_BASELINE_SRC     실제 베이스라인 폴더 (기본: ../00_원자료/data/kwater-baseline)
#   KW_D1_INPUT_SRC     실제 검증 입력 (기본: data/val/bench200)
#   KW_HF_WAIT_SEC      all 의 기다리는 상한 (기본: 실제 7200, 시험 900)
#   KW_HF_POLL_SEC      로그를 보는 간격 (기본: 실제 60, 시험 15)
#   KW_HF_START_TIMEOUT 샌드박스가 준비될 때까지 기다리는 초 (기본 1800). `hf sandbox create` 는 120초로 고정이라
#                       채점 이미지(지난 시험에서 스케줄링 331초)에는 짧다. 그래서 생성만 huggingface_hub 의 Sandbox.create 를
#                       직접 부르고, 작업 id 가 생기는 즉시 data/hf_stage/sandbox_id 에 적는다
#
# 남는 것: data/hf_stage/ (git 제외) 에 묶음·목록·sandbox_id·events.log, experiments/d1_hf/<시각>[_dry]/ 에 결과.
# 결과 폴더: run/ (kw.bench_baseline 의 RUN: report.json, report.md, plain/, capture/, raw/, post/),
#            runner.log (샌드박스 안 전 과정), timings.tsv, experiments_log.jsonl (실험 기록 한 줄), EXIT.
# 자세한 설명: docs/HF_sandbox_D1.md
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
export HF_HUB_DISABLE_TELEMETRY=1
HF="$REPO/.venv-hf/bin/hf"
HFPY="$REPO/.venv-hf/bin/python"
PY="$REPO/.venv/bin/python"
IMAGE="ghcr.io/jiwoochris/kwater-runtime@sha256:2e924d941c41876e9eb1de79a1af7eaf796aacb1210fb86f6ff3345cc7c58d64"
LABEL_KEY="kwater-d1"
TOP="$REPO/data/hf_stage"
ID_FILE="$TOP/sandbox_id"
INFO_FILE="$TOP/sandbox_info"
EVENTS="$TOP/events.log"
REMOTE_TAR="/work/stage.tar.gz"
REMOTE_D1="/work/d1"
REMOTE_OUT="/work/out"

FETCH_DEST=""
MODE=real
FLAVOR=""
IDLE=""
CONFIRM=0
CMD=""
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run-fake) MODE=dry ;;
    --flavor) FLAVOR="${2:?--flavor 값이 없습니다}"; shift ;;
    --flavor=*) FLAVOR="${1#--flavor=}" ;;
    --idle-timeout) IDLE="${2:?--idle-timeout 값이 없습니다}"; shift ;;
    --idle-timeout=*) IDLE="${1#--idle-timeout=}" ;;
    --confirm-upload) CONFIRM=1 ;;
    -h|--help) sed -n '2,35p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*) echo "모르는 옵션: $1"; exit 2 ;;
    *) if [ -z "$CMD" ]; then CMD="$1"; else ARGS+=("$1"); fi ;;
  esac
  shift
done
CMD="${CMD:-}"
[ -n "$CMD" ] || { sed -n '2,35p' "${BASH_SOURCE[0]}"; exit 2; }

if [ "$MODE" = dry ]; then
  FLAVOR="${FLAVOR:-cpu-basic}"; IDLE="${IDLE:-15m}"
  WAIT_SEC="${KW_HF_WAIT_SEC:-900}"; POLL_SEC="${KW_HF_POLL_SEC:-15}"
  RUN_LABEL="dry-fake-$FLAVOR"
else
  FLAVOR="${FLAVOR:-l4x1}"; IDLE="${IDLE:-60m}"
  WAIT_SEC="${KW_HF_WAIT_SEC:-7200}"; POLL_SEC="${KW_HF_POLL_SEC:-60}"
  RUN_LABEL="L4-scoring-image"
fi
START_TIMEOUT="${KW_HF_START_TIMEOUT:-1800}"
SD="$TOP/$MODE"
TARBALL="$SD/d1_stage_$MODE.tar.gz"
MANIFEST="$SD/stage_manifest.tsv"
GEN="$SD/gen"
mkdir -p "$TOP"

now() { date '+%Y-%m-%d %H:%M:%S %Z'; }
event() { printf '%s\t%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >> "$EVENTS"; }
sha() { shasum -a 256 "$1" | cut -d ' ' -f 1; }
sandbox_id() { cat "$ID_FILE" 2>/dev/null | tr -d '[:space:]' || true; }
info_get() { sed -n "s/^$1=//p" "$INFO_FILE" 2>/dev/null | head -n 1; }

job_stage() {
  # Stage of a job (RUNNING, SCHEDULING, CANCELED, ...) or "unknown".
  "$HFPY" - "$1" <<'PY' 2>/dev/null || echo unknown
import sys
from huggingface_hub import HfApi
print(HfApi().inspect_job(job_id=sys.argv[1]).status.stage)
PY
}

# ----------------------------------------------------------------------------- files written into the stage

write_runner() {
  # The script that runs inside the sandbox, detached (hf sandbox spawn). Everything after "unpack" happens here,
  # so a dropped `hf sandbox exec` or a closed laptop does not stop the measurement.
  cat > "$1" <<'RUNNER'
#!/usr/bin/env bash
# Runs inside the HF sandbox (organiser scoring image). Started detached by tools/hf_sandbox_d1.sh run.
# Phases: environment → venv + offline install (as the scoring server) → base model (real only) → kw.bench_baseline → EXIT.
set -uo pipefail
WORK="${KW_WORK:-/work}"
D1="$WORK/d1"
OUT="$WORK/out"
mkdir -p "$OUT"
# shellcheck disable=SC1091
. "$D1/stage.env"                       # KW_MODE, KW_INPUT, KW_LABEL, KW_COMMIT
B="$D1/kwater-baseline"
IN="$D1/$KW_INPUT"
VENV="$WORK/venv"
SYS_PY="$(command -v python3 || command -v python)"
echo $$ > "$OUT/runner.pid"
rm -f "$OUT/EXIT"
: > "$OUT/timings.tsv"
trap 'rc=$?; [ -f "$OUT/EXIT" ] || echo "$rc" > "$OUT/EXIT"' EXIT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
T_START=$(date +%s)

phase() { echo; echo "== $* ($(date -u +%Y-%m-%dT%H:%M:%SZ))"; }
timing() { printf '%s\t%s\n' "$1" "$2" >> "$OUT/timings.tsv"; echo "TIMING $1=$2"; }
finish() {
  timing total_sec $(( $(date +%s) - T_START ))
  echo "$1" > "$OUT/EXIT"
  echo "D1_HF_EXIT $1"
  exit "$1"
}

phase "1/5 환경 (mode=$KW_MODE, label=$KW_LABEL, code=$KW_COMMIT, sandbox=${KW_SANDBOX_ID:-?}, flavor=${KW_FLAVOR:-?})"
"$SYS_PY" --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "nvidia-smi 없음 (GPU 없는 flavor)"
echo "cpu $(nproc 2>/dev/null || echo ?)"; free -g 2>/dev/null | head -n 2 || true; df -h "$WORK" 2>/dev/null | tail -n 1 || true
"$SYS_PY" -c "import importlib.metadata as m
for n in ('torch','transformers','peft','accelerate','tokenizers','huggingface-hub','jsonschema','pillow','numpy'):
    try: print(f'  system {n} {m.version(n)}')
    except m.PackageNotFoundError: print(f'  system {n} 없음')"

phase "2/5 가상환경 + 오프라인 설치 (채점 서버와 같은 명령)"
t0=$(date +%s)
"$SYS_PY" -m venv --system-site-packages --without-pip "$VENV" || { echo "venv 생성 실패"; finish 10; }
if [ -f "$B/requirements.lock" ]; then
  timeout 900 "$SYS_PY" -m pip --python "$VENV/bin/python" install --no-index --find-links "$B/wheelhouse" \
    --only-binary=:all: --require-hashes --no-cache-dir -r "$B/requirements.lock" || { echo "오프라인 설치 실패"; finish 11; }
else
  echo "requirements.lock 없음: 설치 건너뜀"
fi
timing install_sec $(( $(date +%s) - t0 ))
"$VENV/bin/python" -c "import importlib.metadata as m, sys
print('  venv python', sys.version.split()[0])
for n in ('torch','transformers','peft','accelerate','tokenizers','huggingface-hub','jsonschema','kwdryrun'):
    try: print(f'  venv {n} {m.version(n)}')
    except m.PackageNotFoundError: pass"

phase "3/5 기반 모델 (공개 Qwen/Qwen3-VL-4B-Instruct, 고정 리비전)"
if [ "$KW_MODE" = real ]; then
  t0=$(date +%s)
  mkdir -p "$B/base_model"
  timeout 1800 env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE "$VENV/bin/python" -c "
import sys
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-VL-4B-Instruct', revision='ebb281ec70b05090aa6165b016eac8ec08e71b17', local_dir=sys.argv[1])
" "$B/base_model" || { echo "기반 모델 내려받기 실패"; finish 12; }
  timing download_sec $(( $(date +%s) - t0 ))
  (cd "$B/base_model" && sha256sum -c - <<'SUMS'
30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9  model-00001-of-00002.safetensors
046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6  model-00002-of-00002.safetensors
edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d  config.json
SUMS
  ) || { echo "기반 모델 sha256 불일치: 멈춥니다"; finish 13; }
else
  echo "시험 실행: 건너뜀"
fi

phase "4/5 실측 (python -m kw.bench_baseline, 가상환경의 파이썬)"
t0=$(date +%s)
cd "$D1/code" || finish 14
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$VENV/bin/python" -m kw.bench_baseline \
  --baseline-dir "$B" --input-dir "$IN" --truth "$IN/truth.jsonl" --out-dir "$OUT/run" \
  --label "$KW_LABEL" --capture --log-file "$OUT/experiments_log.jsonl" \
  --notes "hf-sandbox mode=$KW_MODE flavor=${KW_FLAVOR:-?} sandbox=${KW_SANDBOX_ID:-?} code=$KW_COMMIT"
RC=$?
timing bench_sec $(( $(date +%s) - t0 ))

phase "5/5 끝"
finish "$RC"
RUNNER
  chmod +x "$1"
}

write_fake_baseline() {
  # Dry run only: a stand-in for the organiser baseline written for this tool from the harness's own contract
  # (kw/bench_baseline.py, kw/bench_capture.py), not from the organiser's files. Same command line, the same
  # "infer n/N t s" and "valid model outputs a/b" lines, all-or-nothing parsing with the fallback sentence, and
  # the four names kw.bench_capture wraps. The "model" turns the synthetic truth.jsonl into JSON text and cuts
  # every fifth text in half, so the parse-failure counting has something to count.
  mkdir -p "$1/assets"
  cat > "$1/main.py" <<'FAKE'
"""Dry-run stand-in for the organiser baseline (tools/hf_sandbox_d1.sh). NOT organiser code; no model.

    python main.py --input-dir IN --output-dir OUT      writes OUT/submission.jsonl only
"""
import argparse
import json
import os
import time
from pathlib import Path

FALLBACK = "사진에서 확인되는 위험이 없습니다."     # what kw.bench_baseline counts as a parse failure
LIKELIHOOD = ("최하", "하", "중", "상", "최상")
SEVERITY = ("소", "중", "대", "최대")
BANDS = ((3, "매우낮음"), (6, "낮음"), (8, "보통"), (12, "약간높음"), (15, "높음"), (20, "매우높음"))
BATCH = int(os.environ.get("KW_BATCH", "4"))
FIELDS = ("code", "evidence", "likelihood", "severity", "prevention")


def model_text(row, k):
    items = [{"code": code, "evidence": h["evidence"], "likelihood": h["risk_level"]["likelihood"]["score"],
              "severity": h["risk_level"]["severity"]["score"], "prevention": h["prevention"]}
             for code, h in (row.get("hazards") or {}).items()]
    text = json.dumps({"hazards": items, "note": row.get("scene_evidence", "")}, ensure_ascii=False)
    return text[: len(text) // 2] if k % 5 == 4 else text      # every fifth text stops half way


def parse_prediction(text):
    try:
        obj = json.loads(text)
    except ValueError as exc:
        return None, f"not JSON: {exc}"
    return (obj, None) if isinstance(obj, dict) else (None, "not a JSON object")


def schema_errors(obj):
    items = obj.get("hazards")
    if not isinstance(items, list):
        return ["hazards is not a list"]
    errors = []
    for n, item in enumerate(items):
        if not isinstance(item, dict) or any(key not in item for key in FIELDS):
            errors.append(f"hazards[{n}]: missing field")
        elif not (type(item["likelihood"]) is int and 1 <= item["likelihood"] <= 5
                  and type(item["severity"]) is int and 1 <= item["severity"] <= 4):
            errors.append(f"hazards[{n}]: score out of range")
    return errors


def infer_batched(rows, input_dir):
    time.sleep(float(os.environ.get("FAKE_LOAD_SEC", "0.3")))          # "model load"
    truth_path = Path(input_dir) / "truth.jsonl"
    truth = {}
    if truth_path.is_file():
        for line in truth_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                truth[row["image_id"]] = row
    out, started = [], time.perf_counter()
    for start in range(0, len(rows), BATCH):
        chunk = rows[start:start + BATCH]
        time.sleep(float(os.environ.get("FAKE_BATCH_SEC", "0.05")))
        for k, row in enumerate(chunk, start):
            obj, error = parse_prediction(model_text(truth.get(row["sample_id"], {}), k))
            ok = error is None and not schema_errors(obj)
            out.append({"sample_id": row["sample_id"], "prediction": obj if ok else None})
        print(f"infer {start + len(chunk)}/{len(rows)} {time.perf_counter() - started:.1f}s", flush=True)
    return out


def to_line(image_id, pred):
    hazards = {}
    for item in (pred or {}).get("hazards", []):
        if item["code"] in hazards or len(hazards) >= 3:
            continue
        score = item["likelihood"] * item["severity"]
        hazards[item["code"]] = {
            "evidence": item["evidence"][:240] or "근거",
            "risk_level": {"likelihood": {"grade": LIKELIHOOD[item["likelihood"] - 1], "score": item["likelihood"]},
                           "severity": {"grade": SEVERITY[item["severity"] - 1], "score": item["severity"]},
                           "risk": {"grade": next(g for top, g in BANDS if score <= top), "score": score}},
            "prevention": item["prevention"][:480] or "예방",
        }
    if hazards:
        return {"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": hazards}
    note = FALLBACK if pred is None else ((pred.get("note") or "")[:240] or "위험이 보이지 않는다.")
    return {"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {},
            "scene_evidence": note}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    ids = [json.loads(line)["image_id"] for line in (args.input_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
           if line.strip()]
    results = infer_batched([{"sample_id": i} for i in ids], args.input_dir)
    print(f"valid model outputs {sum(1 for r in results if r['prediction'] is not None)}/{len(results)}", flush=True)
    preds = {r["sample_id"]: r["prediction"] for r in results}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "submission.jsonl").write_text(
        "".join(json.dumps(to_line(i, preds.get(i)), ensure_ascii=False) + "\n" for i in ids), encoding="utf-8")


if __name__ == "__main__":
    main()
FAKE
  # Three made-up articles: only the format checker reads this file (the stand-in never cites a law).
  cat > "$1/assets/laws.jsonl" <<'LAWS'
{"id": "dry:1", "law_name": "시험용 법령", "record_type": "article", "article": "제1조", "title": "시험 조문 1", "status": "active", "text": "제1조(시험 조문 1) 시험용 문장이다."}
{"id": "dry:2", "law_name": "시험용 법령", "record_type": "article", "article": "제2조", "title": "시험 조문 2", "status": "active", "text": "제2조(시험 조문 2) 시험용 문장이다."}
{"id": "dry:3", "law_name": "시험용 법령", "record_type": "article", "article": "제3조", "title": "시험 조문 3", "status": "deleted", "text": "제3조 삭제"}
LAWS
}

write_image_check() {
  # Refuses (exit 3) when a folder holds anything that looks like an image, by extension or by magic bytes.
  cat > "$1" <<'CHECK'
"""Exit 3 if DIR contains an image file (extension or magic bytes), 0 otherwise. Standard library only."""
import os
import sys

EXT = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff", ".heic", ".heif", ".avif", ".jfif"}


def looks_like_image(path):
    try:
        with open(path, "rb") as handle:
            head = handle.read(16)
    except OSError:
        return False
    return (head.startswith(b"\xff\xd8\xff") or head.startswith(b"\x89PNG\r\n\x1a\n") or head[:4] in (b"GIF8",)
            or (head[:4] == b"RIFF" and head[8:12] == b"WEBP") or head[:4] in (b"II*\x00", b"MM\x00*")
            or (head[4:8] == b"ftyp" and head[8:12] in (b"heic", b"heix", b"mif1", b"avif")))


root = sys.argv[1]
bad, n = [], 0
for folder, _dirs, files in os.walk(root):
    for name in files:
        n += 1
        path = os.path.join(folder, name)
        if os.path.splitext(name)[1].lower() in EXT or looks_like_image(path):
            bad.append(os.path.relpath(path, root))
if bad:
    print(f"IMAGE_CHECK_FAIL {len(bad)} image file(s) in {root}: " + ", ".join(sorted(bad)[:10]))
    sys.exit(3)
print(f"IMAGE_CHECK_OK {n} files, no image")
CHECK
}

# ----------------------------------------------------------------------------- stage

write_stage_helper() {
  # Mac-side helper: synthetic dry-run input and wheel, the file list, the staged tree and the tarball.
  cat > "$1" <<'PYHELPER'
"""Staging helper for tools/hf_sandbox_d1.sh (runs on the Mac with .venv/bin/python)."""
import base64, hashlib, json, os, random, shutil, sys, tarfile, zipfile
from pathlib import Path

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def cmd_dry_input(out_dir):
    """10 synthetic noise JPGs, a manifest and a hand-written truth file in the competition format."""
    from PIL import Image
    sys.path.insert(0, os.getcwd())
    from kw.rt.risk import build_risk_level
    out = Path(out_dir)
    (out / "images").mkdir(parents=True)
    ids = [hashlib.md5(f"kwater-hf-dry-v1:{k}".encode()).hexdigest() for k in range(10)]
    # (code, likelihood, severity, evidence, prevention) per photo; [] = no visible hazard. Written for this test,
    # not taken from any label.
    cases = [
        [("fall_height", 4, 3, "시험용 문장: 난간이 없는 높은 작업대 끝에 사람이 서 있다.", "시험용 문장: 작업대 끝에 안전난간을 설치하고 안전대를 착용한다.")],
        [("slip_trip", 3, 2, "시험용 문장: 통로 바닥에 물이 고여 있다.", "시험용 문장: 바닥의 물기를 닦고 미끄럼 방지 조치를 한다.")],
        [],
        [("caught_in_machine", 3, 3, "시험용 문장: 덮개가 열린 회전체 옆에서 작업한다.", "시험용 문장: 회전체 덮개를 닫고 정지 후 작업한다."),
         ("electrical_energy", 2, 4, "시험용 문장: 피복이 벗겨진 전선이 바닥에 놓여 있다.", "시험용 문장: 손상된 전선을 교체하고 전원을 차단한다.")],
        [("struck_by_lifting", 2, 3, "시험용 문장: 인양물 아래에 사람이 있다.", "시험용 문장: 인양 반경 안의 출입을 통제한다.")],
        [],
        [("fire_explosion", 2, 4, "시험용 문장: 용접 불티 근처에 가연물이 쌓여 있다.", "시험용 문장: 가연물을 치우고 소화기를 비치한다.")],
        [("chemical_exposure", 3, 3, "시험용 문장: 뚜껑이 없는 약품 통이 놓여 있다.", "시험용 문장: 약품 통을 밀폐하고 보호구를 착용한다."),
         ("slip_trip", 2, 1, "시험용 문장: 통로에 호스가 놓여 있다.", "시험용 문장: 호스를 정리해 통로를 비운다.")],
        [("other", 2, 2, "시험용 문장: 작업 구역 표시가 없다.", "시험용 문장: 작업 구역을 표시하고 출입을 통제한다.")],
        [],
    ]
    rng = random.Random(20261128)
    truth = []
    for k, (image_id, case) in enumerate(zip(ids, cases)):
        w, h = 64 + 8 * k, 48 + 6 * k
        noise = bytes(rng.getrandbits(8) for _ in range(w * h * 3))
        Image.frombytes("RGB", (w, h), noise).save(out / "images" / f"{image_id}.jpg", "JPEG", quality=85)
        if not case:
            truth.append({"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {},
                          "scene_evidence": "시험용 문장: 합성 잡음 사진이라 확인되는 위험이 없다."})
            continue
        hazards = {code: {"evidence": ev, "risk_level": build_risk_level(lk, sv), "prevention": pv}
                   for code, lk, sv, ev, pv in case}
        truth.append({"schema_version": "1.0", "image_id": image_id, "status": "hazard", "hazards": hazards})
    (out / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    (out / "truth.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in truth), encoding="utf-8")
    print(f"합성 입력 {len(ids)}장: {out}")

def cmd_dry_wheel(wheelhouse, lock):
    """A tiny pure-Python wheel of our own + a hash-pinned lock, so the offline install command runs for real."""
    name, version = "kwdryrun", "0.0.1"
    files = {f"{name}/__init__.py": b'VERSION = "0.0.1"\n',
             f"{name}-{version}.dist-info/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\nSummary: kwater hf sandbox dry-run wheel\n".encode(),
             f"{name}-{version}.dist-info/WHEEL": b"Wheel-Version: 1.0\nGenerator: kw-hf-dry\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    record = []
    for path, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.append(f"{path},sha256={digest},{len(data)}")
    record.append(f"{name}-{version}.dist-info/RECORD,,")
    files[f"{name}-{version}.dist-info/RECORD"] = ("\n".join(record) + "\n").encode()
    Path(wheelhouse).mkdir(parents=True, exist_ok=True)
    wheel = Path(wheelhouse) / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as zf:
        for path, data in files.items():
            info = zipfile.ZipInfo(path, date_time=(2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
    Path(lock).write_text(f"{name}=={version} --hash=sha256:{sha256(wheel)}\n", encoding="utf-8")
    print(f"합성 휠: {wheel.name}")

SKIP_NAMES = {"__pycache__", ".DS_Store"}

def walk(src):
    src = Path(src)
    for folder, dirs, files in os.walk(src):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_NAMES)
        for name in sorted(files):
            if name in SKIP_NAMES or name.startswith("._"):
                continue
            path = Path(folder) / name
            yield path.relative_to(src).as_posix(), path

def entries(spec_path):
    """spec: one JSON object per line: {"dest": "kwater-baseline", "src": DIR, "category": ..., "exclude_top": [...]}
    or {"dest": "code", "tar": BUNDLE, "category": "code", "drop": [...]} or {"dest": "x", "file": PATH, ...}."""
    out = []
    for line in Path(spec_path).read_text(encoding="utf-8").splitlines():
        spec = json.loads(line)
        cat = spec["category"]
        if "src" in spec:
            for rel, path in walk(spec["src"]):
                if rel.split("/")[0] in spec.get("exclude_top", []):
                    continue
                out.append((f"{spec['dest']}/{rel}", cat, ("file", str(path)), path.stat().st_size))
        elif "tar" in spec:
            with tarfile.open(spec["tar"]) as tf:
                for m in tf.getmembers():
                    if not m.isfile() or m.name in spec.get("drop", []):
                        continue
                    out.append((f"{spec['dest']}/{m.name}", cat, ("tar", spec["tar"], m.name), m.size))
        else:
            out.append((spec["dest"], cat, ("file", spec["file"]), Path(spec["file"]).stat().st_size))
    return out

def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024

def summary(rows):
    by = {}
    for dest, cat, _src, size in rows:
        c = by.setdefault(cat, [0, 0])
        c[0] += 1
        c[1] += size
    total = sum(r[3] for r in rows)
    lines = [f"  {cat:<22} {n:>5}개  {human(size):>10}  ({size} B)" for cat, (n, size) in sorted(by.items())]
    lines.append(f"  {'합계':<22} {len(rows):>5}개  {human(total):>10}  ({total} B)")
    return "\n".join(lines)

def cmd_plan(spec_path, listing):
    rows = entries(spec_path)
    with open(listing, "w", encoding="utf-8") as f:
        f.write("category\tsize_bytes\tpath_in_tarball\tsource\n")
        for dest, cat, src, size in rows:
            origin = src[1] if src[0] == "file" else f"{src[1]}::{src[2]}"
            f.write(f"{cat}\t{size}\t{dest}\t{origin}\n")
    print(summary(rows))

def cmd_stage(spec_path, root, tarball, manifest):
    rows = entries(spec_path)
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    tars = {}
    for dest, cat, src, size in rows:
        target = root / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        if src[0] == "file":
            shutil.copy2(src[1], target)
        else:
            tf = tars.get(src[1]) or tars.setdefault(src[1], tarfile.open(src[1]))
            data = tf.extractfile(src[2]).read()
            target.write_bytes(data)
            if tf.getmember(src[2]).mode & 0o111:
                target.chmod(0o755)
    for tf in tars.values():
        tf.close()
    with open(manifest, "w", encoding="utf-8") as f:
        f.write("category\tsize_bytes\tsha256\tpath_in_tarball\n")
        for dest, cat, _src, size in sorted(rows):
            f.write(f"{cat}\t{size}\t{sha256(root / dest)}\t{dest}\n")
    # Python tarfile: no macOS extended attributes or AppleDouble files, owner root, regular files only.
    tmp = tarball + ".tmp"
    with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
        for dest, *_ in sorted(rows):
            info = tf.gettarinfo(str(root / dest), arcname=dest)
            info.uid = info.gid = 0
            info.uname = info.gname = "root"
            with open(root / dest, "rb") as handle:
                tf.addfile(info, handle)
    os.replace(tmp, tarball)
    print(summary(rows))
    print(f"묶음: {tarball} · {os.path.getsize(tarball)} B (gzip) · sha256 {sha256(tarball)}")

{"dry_input": cmd_dry_input, "dry_wheel": cmd_dry_wheel, "plan": cmd_plan, "stage": cmd_stage}[sys.argv[1]](*sys.argv[2:])
PYHELPER
}

py_stage() {
  write_stage_helper "$TOP/stage_helper.py"
  "$PY" "$TOP/stage_helper.py" "$@"
}

prepare_sources() {
  # Builds $SD/spec.jsonl: what goes into the tarball and from where. Writes generated files into $GEN.
  rm -rf "$GEN"; mkdir -p "$GEN"
  write_runner "$GEN/hf_runner.sh"
  write_image_check "$GEN/hf_check_no_images.py"
  local commit; commit="$(git -C "$REPO" rev-parse --short=12 HEAD)"
  local spec="$SD/spec.jsonl"
  if [ "$MODE" = dry ]; then
    # Baseline: a clean-room stand-in written here, plus a synthetic wheel and lock. Not tests/fixtures/fake_baseline:
    # that test double keeps long stretches of the organiser's main.py, risk_schema.py and submission.py verbatim,
    # and baseline code is part of what needs the user's authorisation. Nothing here comes from 00_원자료.
    write_fake_baseline "$GEN/fake_baseline"
    py_stage dry_wheel "$GEN/fake_baseline/wheelhouse" "$GEN/fake_baseline/requirements.lock"
    py_stage dry_input "$GEN/input"
    # Code: tracked kw/ only. law_defaults.json, hazard_defaults.json (built from the training labels and the
    # statute file) and prediction.schema.json (copy of the organiser schema) stay on the Mac; the code falls
    # back without the first two, and a stand-in schema + kit checker written here replace the organiser kit.
    git -C "$REPO" archive --format=tar -o "$GEN/code_kw.tar" HEAD kw
    printf '%s' "$commit" > "$GEN/BUNDLE_COMMIT"
    cat > "$GEN/standin_schema.json" <<'JSON'
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "dry-run stand-in written for tools/hf_sandbox_d1.sh (NOT the organiser schema)",
  "type": "object",
  "required": ["image_id", "status"],
  "properties": {
    "schema_version": {"type": "string"},
    "image_id": {"type": "string"},
    "status": {"enum": ["hazard", "no_visible_hazard"]},
    "scene_evidence": {"$ref": "#/$defs/evidence"},
    "hazards": {"type": "object", "additionalProperties": {"$ref": "#/$defs/hazard"}}
  },
  "$defs": {
    "evidence": {"type": "string", "minLength": 1, "maxLength": 240},
    "prevention": {"type": "string", "minLength": 1, "maxLength": 480},
    "scored": {"type": "object", "required": ["grade", "score"],
               "properties": {"grade": {"type": "string"}, "score": {"type": "integer"}}},
    "hazard": {"type": "object", "required": ["evidence", "risk_level", "prevention"],
               "properties": {"evidence": {"$ref": "#/$defs/evidence"},
                              "prevention": {"$ref": "#/$defs/prevention"},
                              "risk_level": {"type": "object", "required": ["likelihood", "severity", "risk"],
                                             "properties": {"likelihood": {"$ref": "#/$defs/scored"},
                                                            "severity": {"$ref": "#/$defs/scored"},
                                                            "risk": {"$ref": "#/$defs/scored"}}}}}
  }
}
JSON
    cat > "$GEN/standin_check_output.py" <<'KIT'
"""Dry-run stand-in for the organiser's kit/check_output.py (NOT the organiser file).

Counts submission lines that are JSON objects naming a manifest image_id exactly once, and prints the same
summary line the harness reads: "유효 결과 N/M".
"""
import json
import sys
from pathlib import Path

input_dir, output_dir = Path(sys.argv[1]), Path(sys.argv[2])
ids = [json.loads(line)["image_id"] for line in (input_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
       if line.strip()]
path = output_dir / "submission.jsonl"
if not path.is_file():
    print("결과 파일 submission.jsonl 이 없습니다")
    sys.exit(1)
seen = {}
for line in path.read_text(encoding="utf-8").splitlines():
    try:
        obj = json.loads(line)
    except ValueError:
        continue
    if isinstance(obj, dict) and obj.get("image_id") in ids and obj.get("status") in ("hazard", "no_visible_hazard"):
        seen[obj["image_id"]] = seen.get(obj["image_id"], 0) + 1
valid = sum(1 for i in ids if seen.get(i) == 1)
print(f"유효 결과 {valid}/{len(ids)}")
sys.exit(0 if valid else 1)
KIT
    INPUT_NAME="input/bench_fake10"
    {
      printf '{"dest": "kwater-baseline", "src": "%s", "category": "baseline (clean-room stand-in)"}\n' "$GEN/fake_baseline"
      printf '{"dest": "%s", "src": "%s", "category": "input (synthetic)"}\n' "$INPUT_NAME" "$GEN/input"
      printf '{"dest": "code", "tar": "%s", "category": "code (kw/ only)", "drop": ["kw/rt/law_defaults.json", "kw/rt/hazard_defaults.json", "kw/rt/prediction.schema.json"]}\n' "$GEN/code_kw.tar"
      printf '{"dest": "code/BUNDLE_COMMIT", "file": "%s", "category": "code (kw/ only)"}\n' "$GEN/BUNDLE_COMMIT"
      printf '{"dest": "code/kit_local/kit/prediction.schema.json", "file": "%s", "category": "stand-in kit"}\n' "$GEN/standin_schema.json"
      printf '{"dest": "code/kw/rt/prediction.schema.json", "file": "%s", "category": "stand-in kit"}\n' "$GEN/standin_schema.json"
      printf '{"dest": "code/kit_local/kit/check_output.py", "file": "%s", "category": "stand-in kit"}\n' "$GEN/standin_check_output.py"
    } > "$spec"
  else
    local src_b="${KW_BASELINE_SRC:-$REPO/../00_원자료/data/kwater-baseline}"
    local src_in="${KW_D1_INPUT_SRC:-$REPO/data/val/bench200}"
    [ -f "$src_b/main.py" ] || { echo "베이스라인 폴더가 없습니다: $src_b"; exit 2; }
    [ -f "$src_in/manifest.jsonl" ] && [ -f "$src_in/truth.jsonl" ] && [ -d "$src_in/images" ] \
      || { echo "검증 입력이 없습니다: $src_in (manifest.jsonl, truth.jsonl, images/)"; exit 2; }
    local n_manifest n_images
    n_manifest="$(grep -c . "$src_in/manifest.jsonl")"
    n_images="$(find "$src_in/images" -type f -name '*.jpg' | wc -l | tr -d ' ')"
    [ "$n_manifest" = "$n_images" ] || { echo "manifest ${n_manifest}줄과 사진 ${n_images}장이 다릅니다: $src_in"; exit 2; }
    # Code bundle exactly as tools/make_code_bundle.sh makes it (tracked files of HEAD), written under data/hf_stage.
    mkdir -p "$GEN/bundle"
    KW_DIST="$GEN/bundle" bash "$REPO/tools/make_code_bundle.sh" --allow-dirty | sed 's/^/  [bundle] /'
    local bundle="$GEN/bundle/kwater_code_${commit}.tar.gz"
    [ -f "$bundle" ] || { echo "코드 묶음이 만들어지지 않았습니다: $bundle"; exit 2; }
    INPUT_NAME="input/bench200"
    {
      printf '{"dest": "kwater-baseline", "src": "%s", "category": "baseline (provided)", "exclude_top": ["base_model"]}\n' "$src_b"
      printf '{"dest": "%s/manifest.jsonl", "file": "%s", "category": "input (bench200)"}\n' "$INPUT_NAME" "$src_in/manifest.jsonl"
      printf '{"dest": "%s/truth.jsonl", "file": "%s", "category": "input (bench200)"}\n' "$INPUT_NAME" "$src_in/truth.jsonl"
      printf '{"dest": "%s/images", "src": "%s", "category": "input (bench200)"}\n' "$INPUT_NAME" "$src_in/images"
      printf '{"dest": "code", "tar": "%s", "category": "code (bundle)"}\n' "$bundle"
    } > "$spec"
  fi
  cat > "$GEN/stage.env" <<ENV
KW_MODE=$MODE
KW_INPUT=$INPUT_NAME
KW_LABEL=$RUN_LABEL
KW_COMMIT=$commit
ENV
  {
    printf '{"dest": "hf_runner.sh", "file": "%s", "category": "runner"}\n' "$GEN/hf_runner.sh"
    printf '{"dest": "hf_check_no_images.py", "file": "%s", "category": "runner"}\n' "$GEN/hf_check_no_images.py"
    printf '{"dest": "stage.env", "file": "%s", "category": "runner"}\n' "$GEN/stage.env"
  } >> "$spec"
}

cmd_plan() {
  mkdir -p "$SD"
  prepare_sources
  echo "== 올라갈 파일 (mode=$MODE). 전체 목록: $SD/plan.tsv"
  py_stage plan "$SD/spec.jsonl" "$SD/plan.tsv"
  if [ "$MODE" = real ]; then
    echo "  기반 모델(8.3GB)은 올리지 않습니다: 샌드박스가 공개 저장소에서 직접 받습니다."
  fi
}

cmd_stage() {
  mkdir -p "$SD"
  prepare_sources
  echo "== 묶음 만들기 (mode=$MODE)"
  py_stage stage "$SD/spec.jsonl" "$SD/root" "$TARBALL" "$MANIFEST"
  # Nothing under base_model/, and for a dry run no file that came from the provided data.
  if grep -q $'\tkwater-baseline/base_model/' "$MANIFEST"; then echo "base_model 이 묶음에 들어갔습니다. 멈춥니다"; exit 1; fi
  if [ "$MODE" = dry ]; then
    local n_jpg; n_jpg="$(awk -F '\t' 'NR > 1 && $4 ~ /\.jpg$/' "$MANIFEST" | wc -l | tr -d ' ')"
    [ "$n_jpg" = 10 ] || { echo "시험 묶음의 사진이 10장이 아닙니다 (${n_jpg}장)"; exit 1; }
    if awk -F '\t' 'NR > 1 {print $4}' "$MANIFEST" | grep -E '^code/(kit_local/(README|run_local|sample-input|kit/(check_zip|sandbox_exec|zipcheck))|splits/|experiments/|kw/rt/(law|hazard)_defaults\.json)'; then
      echo "시험 묶음에 제공 자료에서 나온 파일이 있습니다. 멈춥니다"; exit 1
    fi
  fi
  rm -rf "$SD/root"            # the tarball and the manifest are what is kept
  echo "목록(크기·sha256): $MANIFEST"
}

# ----------------------------------------------------------------------------- sandbox

cmd_kill() {
  local id; id="$(sandbox_id)"
  if [ -n "$id" ]; then
    echo "샌드박스 끝내기: $id"
    "$HF" sandbox kill --yes "$id" >/dev/null 2>&1 || "$HF" jobs cancel "$id" >/dev/null 2>&1 || true
  fi
  # Any job of ours still running or scheduling (e.g. a create that was interrupted before the id was printed).
  "$HFPY" - "$LABEL_KEY" <<'PY' || true
import sys
from huggingface_hub import HfApi
api = HfApi()
for job in api.list_jobs(status=["RUNNING", "SCHEDULING"]):
    if sys.argv[1] in (job.labels or {}):
        api.cancel_job(job_id=job.id)
        print(f"꼬리표 {sys.argv[1]} 가 붙은 작업도 끝냈습니다: {job.id}")
PY
  if [ -n "$id" ]; then
    local stage="" _try
    for _try in 1 2 3 4 5 6; do
      stage="$(job_stage "$id")"
      case "$stage" in CANCELED|COMPLETED|ERROR|DELETED) break ;; esac
      sleep 5
    done
    "$HFPY" - "$id" "$(info_get flavor)" <<'PY' || true
import datetime, sys
from huggingface_hub import HfApi
job = HfApi().inspect_job(job_id=sys.argv[1])
d = job.durations
rate = {"l4x1": 0.80, "cpu-basic": 0.01, "cpu-upgrade": 0.03}.get(sys.argv[2])
running = getattr(d, "running_secs", None) if d else None
basis = "API"
if running is None and job.started_at is not None:
    # A cancelled job reports no durations: count from its start to its end (or to now).
    end = job.finished_at or datetime.datetime.now(datetime.timezone.utc)
    running, basis = int((end - job.started_at).total_seconds()), "시작 시각부터 지금까지"
queued = int((job.started_at - job.created_at).total_seconds()) if job.started_at else None
cost = f"${running / 3600 * rate:.4f}" if (running is not None and rate is not None) else "알 수 없음"
print(f"작업 {job.id}: {job.status.stage} · 스케줄링 {queued}초 · 실행 {running}초({basis}) · 추정 비용 {cost} ({sys.argv[2]})")
PY
    event "kill $id stage=$stage"
    case "$stage" in
      CANCELED|COMPLETED|ERROR|DELETED) rm -f "$ID_FILE"; echo "끝났습니다 ($stage). $ID_FILE 을 지웠습니다." ;;
      *) echo "아직 끝나지 않았습니다 (상태 $stage). 다시 실행하세요: bash tools/hf_sandbox_d1.sh kill"; return 1 ;;
    esac
  else
    echo "기록된 샌드박스가 없습니다 ($ID_FILE)."
  fi
}

remote_state() {
  # Prints "STATE <running|done N|dead|notstarted>" and the last lines of the runner log.
  "$HF" sandbox exec --timeout 90 "$1" -- bash -c '
    O='"$REMOTE_OUT"'
    if [ -f "$O/EXIT" ]; then s="done $(cat "$O/EXIT")"
    elif [ -f "$O/runner.pid" ] && kill -0 "$(cat "$O/runner.pid")" 2>/dev/null; then s=running
    elif [ -f "$O/runner.pid" ]; then s=dead
    else s=notstarted; fi
    echo "STATE $s"
    tail -n '"${2:-4}"' "$O/runner.log" 2>/dev/null || true'
}

cmd_run() {
  if [ "$MODE" = real ] && [ "$CONFIRM" != 1 ]; then
    echo "실제 자료를 올리는 실행입니다. 사용자 승인을 받은 뒤 --confirm-upload 를 붙여 다시 실행하세요."
    echo "올라갈 목록: bash tools/hf_sandbox_d1.sh plan  (docs/HF_sandbox_D1.md 3절)"
    exit 2
  fi
  [ -f "$TARBALL" ] || { echo "묶음이 없습니다: $TARBALL. 먼저 stage 를 실행하세요."; exit 2; }
  local old; old="$(sandbox_id)"
  if [ -n "$old" ]; then
    case "$(job_stage "$old")" in
      RUNNING|SCHEDULING) echo "이미 샌드박스가 있습니다: $old. 먼저 kill 하세요."; exit 2 ;;
      *) rm -f "$ID_FILE" ;;
    esac
  fi
  echo "== 샌드박스 만들기 ($FLAVOR, idle-timeout $IDLE, 꼬리표 $LABEL_KEY) $(now)"
  printf 'mode=%s\nflavor=%s\nimage=%s\ncreated=%s\n' "$MODE" "$FLAVOR" "$IMAGE" "$(date +%s)" > "$INFO_FILE"
  local id
  id="$("$HFPY" - "$IMAGE" "$FLAVOR" "$IDLE" "$ID_FILE" "$START_TIMEOUT" "$LABEL_KEY" <<'PY'
import sys, time
import huggingface_hub._sandbox as sbx_mod
from huggingface_hub import Sandbox

image, flavor, idle, id_file, start_timeout, label = sys.argv[1:7]
original = sbx_mod.HfApi.run_job

def run_job(self, *args, **kwargs):
    # Record the job id the moment the job exists, so `kill` works even if this process dies while waiting.
    job = original(self, *args, **kwargs)
    with open(id_file, "w") as handle:
        handle.write(job.id + "\n")
    print(f"작업 {job.id} 생성. 스케줄링과 이미지 받기를 기다립니다 (최대 {start_timeout}초)", file=sys.stderr, flush=True)
    return job

sbx_mod.HfApi.run_job = run_job
started = time.time()
sandbox = Sandbox.create(image=image, flavor=flavor, idle_timeout=idle, labels={label: ""},
                         start_timeout=float(start_timeout))
sandbox.close()
print(f"준비됨: {time.time() - started:.0f}초", file=sys.stderr, flush=True)
print(sandbox.id)
PY
)"
  id="$(printf '%s' "$id" | tail -n 1 | tr -d '[:space:]')"
  [ -n "$id" ] || { echo "샌드박스 id 를 받지 못했습니다"; exit 1; }
  printf '%s\n' "$id" > "$ID_FILE"
  event "create $id mode=$MODE flavor=$FLAVOR"
  echo "샌드박스: $id (기록: $ID_FILE)"

  echo "== 묶음 복사 ($(wc -c < "$TARBALL" | tr -d ' ') B) $(now)"
  local t0; t0=$(date +%s)
  "$HF" sandbox cp "$TARBALL" "$id:$REMOTE_TAR" >/dev/null
  echo "복사 $(( $(date +%s) - t0 ))초"
  local want got
  want="$(sha "$TARBALL")"
  got="$("$HF" sandbox exec --timeout 600 "$id" -- bash -c "
    set -e
    sha256sum $REMOTE_TAR | cut -d ' ' -f 1
    mkdir -p $REMOTE_D1 $REMOTE_OUT
    tar -xzf $REMOTE_TAR -C $REMOTE_D1
    rm -f $REMOTE_TAR
    find $REMOTE_D1 -type f | wc -l > $REMOTE_OUT/unpacked_files.txt" | head -n 1 | tr -d '[:space:]')"
  [ "$got" = "$want" ] || { echo "복사한 묶음의 sha256 이 다릅니다 (맥 $want, 샌드박스 $got)"; exit 1; }
  echo "풀기 완료 (sha256 같음: ${want:0:16}…)"

  echo "== 실측 시작 (분리 프로세스) $(now)"
  "$HF" sandbox spawn -e "KW_SANDBOX_ID=$id" -e "KW_FLAVOR=$FLAVOR" -e HF_HUB_DISABLE_TELEMETRY=1 "$id" -- \
    bash -c "exec bash $REMOTE_D1/hf_runner.sh >> $REMOTE_OUT/runner.log 2>&1" >/dev/null
  event "spawn $id"
  sleep 3
  remote_state "$id" 3 || true
  echo "진행 확인: bash tools/hf_sandbox_d1.sh status · 기다리기: bash tools/hf_sandbox_d1.sh wait"
}

cmd_status() {
  local id; id="$(sandbox_id)"
  [ -n "$id" ] || { echo "기록된 샌드박스가 없습니다 ($ID_FILE)."; return 1; }
  echo "샌드박스 $id · 작업 상태 $(job_stage "$id")"
  remote_state "$id" "${1:-12}"
}

cmd_wait() {
  # 0: the runner finished (its exit code is in EXIT), 2: timed out, 3: runner or sandbox gone.
  local id; id="$(sandbox_id)"
  [ -n "$id" ] || { echo "기록된 샌드박스가 없습니다 ($ID_FILE)."; return 3; }
  local limit="${1:-$WAIT_SEC}" start; start=$(date +%s)
  local last="" fails=0 out state
  echo "== 기다리기 (최대 ${limit}초, ${POLL_SEC}초 간격) $(now)"
  while :; do
    if out="$(remote_state "$id" 2 2>/dev/null)"; then
      fails=0
      state="$(printf '%s\n' "$out" | sed -n 's/^STATE //p' | head -n 1)"
      local tail_line; tail_line="$(printf '%s\n' "$out" | grep -v '^STATE ' | tail -n 1)"
      if [ "$tail_line" != "$last" ]; then
        printf '  [%4ds] %s\n' $(( $(date +%s) - start )) "$tail_line"
        last="$tail_line"
      fi
      case "$state" in
        done*) echo "끝: runner EXIT ${state#done }"; return 0 ;;
        dead) echo "runner 프로세스가 EXIT 없이 사라졌습니다"; return 3 ;;
      esac
    else
      fails=$((fails + 1))
      case "$(job_stage "$id")" in
        RUNNING|SCHEDULING|unknown) [ "$fails" -lt 10 ] || { echo "샌드박스에 10번 연속 연결하지 못했습니다"; return 3; } ;;
        *) echo "샌드박스가 끝났습니다 (상태 $(job_stage "$id"))"; return 3 ;;
      esac
    fi
    if [ $(( $(date +%s) - start )) -ge "$limit" ]; then echo "기다리는 상한 ${limit}초가 지났습니다"; return 2; fi
    sleep "$POLL_SEC"
  done
}

cmd_fetch() {
  local id; id="$(sandbox_id)"
  [ -n "$id" ] || { echo "기록된 샌드박스가 없습니다 ($ID_FILE)."; return 1; }
  local mode; mode="$(info_get mode)"; mode="${mode:-$MODE}"
  local ts; ts="$(date +%Y%m%d_%H%M%S)"
  local name="$ts"; [ "$mode" = dry ] && name="${ts}_dry"
  local dest="$REPO/experiments/d1_hf/$name"
  local local_tar="$TOP/result_$name.tar.gz"
  local tmp="$TOP/fetch_$name"
  echo "== 결과 가져오기 $(now)"
  # In the sandbox: refuse when the result folder holds any image, then pack it.
  "$HF" sandbox exec --timeout 300 "$id" -- bash -c "
    set -e
    PYX=\$(command -v python3 || command -v python)
    \"\$PYX\" $REMOTE_D1/hf_check_no_images.py $REMOTE_OUT
    tar -czf /work/result.tar.gz -C $REMOTE_OUT .
    ls -l /work/result.tar.gz" || { echo "샌드박스 쪽 점검에서 멈췄습니다 (사진이 있거나 결과 폴더가 없음). 아무것도 가져오지 않았습니다."; return 1; }
  "$HF" sandbox cp "$id:/work/result.tar.gz" "$local_tar" >/dev/null
  # On the Mac: no absolute or parent paths, then unpack aside, check again, and only then move into experiments/.
  "$PY" - "$local_tar" "$tmp" <<'PY'
import sys, tarfile
from pathlib import Path
src, dest = sys.argv[1], Path(sys.argv[2])
with tarfile.open(src) as tf:
    for m in tf.getmembers():
        if m.name.startswith("/") or ".." in Path(m.name).parts or not (m.isfile() or m.isdir()):
            sys.exit(f"이상한 항목이 있어 풀지 않습니다: {m.name}")
    dest.mkdir(parents=True)
    tf.extractall(dest, filter="data")
PY
  write_image_check "$TOP/hf_check_no_images.py"
  if ! "$PY" "$TOP/hf_check_no_images.py" "$tmp"; then
    rm -rf "$tmp"; echo "가져온 결과에 사진이 있어 지웠습니다."; return 1
  fi
  mkdir -p "$(dirname "$dest")"
  mv "$tmp" "$dest"
  FETCH_DEST="$dest"
  printf 'sandbox=%s\nmode=%s\nflavor=%s\nimage=%s\nfetched=%s\n' "$id" "$mode" "$(info_get flavor)" "$IMAGE" "$ts" > "$dest/SANDBOX_INFO"
  event "fetch $id -> $dest"
  echo "결과: $dest"
  echo "  runner EXIT $(cat "$dest/EXIT" 2>/dev/null || echo 없음) · 시간: $(tr '\t\n' '= ' < "$dest/timings.tsv" 2>/dev/null)"
  if [ -f "$dest/run/report.md" ]; then
    sed -n '1,25p' "$dest/run/report.md"
  else
    echo "report.md 가 없습니다. runner.log 끝:"; tail -n 20 "$dest/runner.log" 2>/dev/null || true
  fi
}

cmd_all() {
  if [ "$MODE" = real ] && [ "$CONFIRM" != 1 ]; then
    echo "실제 자료를 올리는 실행입니다. 사용자 승인을 받은 뒤 --confirm-upload 를 붙여 다시 실행하세요."; exit 2
  fi
  # From here on the sandbox is always terminated, also on an error or Ctrl-C.
  local rc=0
  trap 'rc=$?; trap - EXIT INT TERM; echo; echo "== 정리: 샌드박스 끝내기"; cmd_kill || rc=1; exit $rc' EXIT
  trap 'exit 130' INT TERM
  cmd_stage
  cmd_run
  local wrc=0 frc=0
  cmd_wait || wrc=$?
  cmd_fetch || frc=$?
  local exit_code=1
  if [ -n "$FETCH_DEST" ] && [ -f "$FETCH_DEST/EXIT" ]; then exit_code="$(tr -d '[:space:]' < "$FETCH_DEST/EXIT")"; fi
  if [ "$wrc" != 0 ] || [ "$frc" != 0 ] || [ "$exit_code" != 0 ]; then
    echo "주의: wait=$wrc fetch=$frc runner=$exit_code"
    exit 1
  fi
}

case "$CMD" in
  plan) cmd_plan ;;
  stage) cmd_stage ;;
  run) cmd_run ;;
  status) cmd_status "${ARGS[@]+"${ARGS[@]}"}" ;;
  wait) cmd_wait "${ARGS[@]+"${ARGS[@]}"}" ;;
  fetch) cmd_fetch ;;
  kill) cmd_kill ;;
  all) cmd_all ;;
  *) echo "모르는 명령: $CMD (plan, stage, run, status, wait, fetch, kill, all)"; exit 2 ;;
esac
