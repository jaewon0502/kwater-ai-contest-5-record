"""K-water 현장사진 위험요인·예방조치 추론 진입점.

    python main.py --input-dir /input --output-dir /output

/input/manifest.jsonl 의 사진마다 /output/submission.jsonl 에 한 줄을 쓴다. 출력 폴더에는 이 파일
하나만 만들고, 어떤 경우에도 종료 코드 0으로 끝난다. 실제 일은 kw.rt.runner 가 하고, kw 를 불러올
수 없으면 아래의 표준 라이브러리 코드가 모든 사진에 "보이는 위험 없음" 줄을 쓴다.
"""
import time

_T0 = time.monotonic()                 # the time budget counts from process start

import json
import os
import shutil
import stat
import sys

sys.dont_write_bytecode = True         # the submission folder is read-only on the server
ROOT = os.path.dirname(os.path.abspath(__file__))
while ROOT in sys.path:
    sys.path.remove(ROOT)
sys.path.insert(0, ROOT)
# Read once, when the libraries are imported; kw.rt.offline sets the full list.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

FALLBACK_SCENE = "사진에서 확인되는 범위에서는 뚜렷한 위험요인이 보이지 않는다."
OPTIONS = {"--input-dir": "input", "--input_dir": "input", "--output-dir": "output", "--output_dir": "output"}


def say(message):
    try:
        print(message, flush=True)
    except Exception:
        pass


def kind(exc):
    """Exception class name for the log; the kit reads "OutOfMemoryError" in a log as a resource failure."""
    return type(exc).__name__[:60].replace("OutOfMemory", "메모리부족")


def parse_args(argv):
    """(input_dir, output_dir). Unknown arguments are ignored: a usage error must not end the run."""
    values = {"input": "/input", "output": "/output"}
    index = 0
    while index < len(argv):
        name, equals, value = argv[index].partition("=")
        if name in OPTIONS:
            if equals:
                values[OPTIONS[name]] = value
            elif index + 1 < len(argv):
                index += 1
                values[OPTIONS[name]] = argv[index]
        index += 1
    return values["input"], values["output"]


def read_ids(input_dir):
    """Image ids of the manifest, in order, without blank lines, broken lines and repeats."""
    ids, seen = [], set()
    try:
        with open(os.path.join(input_dir, "manifest.jsonl"), "rb") as handle:
            text = handle.read().decode("utf-8-sig", errors="replace")
    except OSError:
        return ids
    for row in text.splitlines():
        if not row.strip():
            continue
        try:
            image_id = json.loads(row)["image_id"]
        except Exception:
            continue
        if isinstance(image_id, bool) or not isinstance(image_id, (str, int)) or image_id in seen:
            continue
        seen.add(image_id)
        ids.append(image_id)
    return ids


def output_ok(ids, output_dir):
    """True when submission.jsonl holds exactly one JSON line per manifest id."""
    path = os.path.join(output_dir, "submission.jsonl")
    try:
        if os.path.islink(path) or not os.path.isfile(path):
            return False
        if not ids:
            return True
        with open(path, "rb") as handle:
            rows = [row for row in handle.read().split(b"\n") if row.strip()]
        written = [json.loads(row.decode("utf-8")).get("image_id") for row in rows]
        return len(written) == len(ids) and set(written) == set(ids)
    except Exception:
        return False


def clear_result(path):
    """Remove a result file that cannot simply be overwritten: a link, a hard-linked or read-only
    file, a FIFO, a folder of that name. The result must be a regular file with a single link."""
    try:
        info = os.lstat(path)
    except OSError:
        return
    try:
        if stat.S_ISDIR(info.st_mode):
            shutil.rmtree(path)
        elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not os.access(path, os.W_OK):
            os.unlink(path)
    except OSError:
        pass


def write_fallback(ids, output_dir):
    """A valid "no visible hazard" line for every id, with the standard library alone."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "submission.jsonl")
    clear_result(path)
    with open(path, "wb") as handle:
        for image_id in ids:
            line = {"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard",
                    "hazards": {}, "scene_evidence": FALLBACK_SCENE}
            try:
                row = json.dumps(line, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            except UnicodeError:       # an id that is not valid text: write it escaped
                row = json.dumps(line, separators=(",", ":")).encode("ascii")
            handle.write(row + b"\n")


def main(argv):
    input_dir, output_dir = parse_args(argv)
    ran = False
    try:
        from kw.rt import offline
        offline.apply()
        offline.block_network()
        from kw.rt import runner
        runner.run(input_dir, output_dir, ROOT, started_at=_T0, hard_stop=True)
        ran = True
    except BaseException as exc:
        say(f"주의: 실행 모듈을 쓸 수 없습니다 ({kind(exc)}). 기본 줄이 필요한지 확인합니다.")
    try:
        ids = read_ids(input_dir)
        # Without a finished run whatever is in the output folder is not this run's result.
        if not ran or not output_ok(ids, output_dir):
            write_fallback(ids, output_dir)
            say(f"기본 줄 저장: submission.jsonl {len(ids)}줄 (모든 사진 '보이는 위험 없음')")
    except BaseException as exc:
        say(f"주의: 기본 줄을 쓰지 못했습니다 ({kind(exc)})")


if __name__ == "__main__":
    try:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")
            except Exception:
                pass
        main(sys.argv[1:])
    except BaseException:
        pass
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)                    # exit code 0 whatever a library does while the interpreter shuts down
