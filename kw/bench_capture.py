"""Capture the baseline's raw model texts without editing any baseline file (D1, optional second pass).

    python -m kw.bench_capture --baseline-dir DIR --raw-out RUN/raw/raw.jsonl --input-dir IN --output-dir OUT

The organiser's main.py throws the model text away: an output that is not strict JSON in its own
schema becomes a no_visible_hazard line and nothing else is kept. To learn what was lost, this
launcher runs the same main.py inside this process with two names wrapped:

    main.infer_batched     remembers the photo order (rows[i]["sample_id"] is the image_id)
    main.parse_prediction  called once per photo, in that order, with the raw text; the wrapper
                           appends {"seq", "image_id", "raw", "baseline_parse_error",
                           "baseline_schema_errors", "baseline_ok"} to the raw file and returns the
                           original result untouched

Then it calls main.main() with the two baseline arguments. The submission written to --output-dir is
therefore the baseline's own, and kw.bench_baseline feeds the raw file to kw.rt.postprocess.

Guarantees
  * Nothing in DIR is written: bytecode caching is switched off before the first baseline import, and
    --raw-out is refused when it lies inside DIR or inside the output folder (a second file in the
    output folder would also void the run, E06).
  * A failure of the capture itself never changes the run: the wrappers swallow their own errors
    and count them in <raw-out stem>.meta.json.
  * If main.py does not have the wrapped names (the organiser changed the baseline), nothing runs:
    exit code 3 and a message naming what is missing.

Standard library only, and it must stay that way: it runs with DIR first on sys.path and this
repository removed from it, so that no module of ours can shadow a baseline module.
Dev-only (not shipped).
"""

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

WRAPPED = ("infer_batched", "parse_prediction", "schema_errors", "main")
EXIT_USAGE = 2
EXIT_INCOMPATIBLE = 3


def meta_path(raw_out):
    return Path(raw_out).with_suffix(".meta.json")


def _inside(path, folder):
    path, folder = Path(path).resolve(), Path(folder).resolve()
    return path == folder or folder in path.parents


def load_baseline(baseline_dir):
    """Import DIR/main.py as module `main`, exactly as `python main.py` in DIR would see its imports.

    sys.path becomes [DIR] + the interpreter's own entries; this repository and the current folder are
    taken out. No .pyc file is written from here on.
    """
    baseline_dir = Path(baseline_dir).resolve()
    if not (baseline_dir / "main.py").is_file():
        raise FileNotFoundError(f"main.py 가 없습니다: {baseline_dir}")
    sys.dont_write_bytecode = True
    here = Path(__file__).resolve().parent
    ours = {here, here.parent, Path.cwd().resolve(), baseline_dir}
    kept = [p for p in sys.path if p and Path(p).resolve() not in ours]
    sys.path[:] = [str(baseline_dir)] + kept
    if "main" in sys.modules:
        raise RuntimeError("a module named 'main' is already imported")
    return importlib.import_module("main")


class Capture:
    """Appends one JSON line per parsed text. Every method is safe to call from the baseline's loop."""

    def __init__(self, raw_out):
        self.path = Path(raw_out)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # "w": a file left by an earlier attempt would give two lines for one photo.
        self._handle = open(self.path, "w", encoding="utf-8", errors="backslashreplace")
        self.ids = []
        self.seq = 0
        self.n_written = 0
        self.n_ok = 0
        self.n_errors = 0
        self.n_runs = 0
        self.started = time.perf_counter()

    def begin(self, rows):
        self.n_runs += 1
        self.ids = [row.get("sample_id") if isinstance(row, dict) else None for row in rows]
        self.seq = 0

    def record(self, text, result, schema_check):
        seq, self.seq = self.seq, self.seq + 1
        obj, error = result if isinstance(result, tuple) and len(result) == 2 else (None, "unexpected parse result")
        schema = None
        if error is None:
            try:
                schema = [str(item) for item in schema_check(obj)]
            except Exception as exc:        # the check is only a second opinion for the record
                schema = [f"capture: {type(exc).__name__}"]
        ok = error is None and not schema
        line = {
            "seq": seq,
            "image_id": self.ids[seq] if seq < len(self.ids) else None,
            "raw": text,
            "baseline_parse_error": None if error is None else str(error),
            "baseline_schema_errors": schema,
            "baseline_ok": ok,
            "elapsed_sec": round(time.perf_counter() - self.started, 3),
        }
        self._handle.write(json.dumps(line, ensure_ascii=False) + "\n")
        self._handle.flush()
        self.n_written += 1
        self.n_ok += ok

    def close(self, error=""):
        try:
            self._handle.close()
        except OSError:
            pass
        meta = {
            "raw_file": self.path.name,
            "n_rows": len(self.ids),
            "n_captured": self.n_written,
            "n_baseline_ok": self.n_ok,
            "n_capture_errors": self.n_errors,
            "n_infer_calls": self.n_runs,
            # One infer_batched call, one text per photo, no capture error: the raw file is the whole run.
            "complete": bool(self.ids) and self.n_runs == 1 and self.n_errors == 0 and self.n_written == len(self.ids),
            "wrapped": list(WRAPPED[:2]),
            "run_error": error,
            "torch_peak_gib": _torch_peak(),
        }
        try:
            meta_path(self.path).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
        return meta


def _torch_peak():
    """Peak CUDA memory of this process as torch saw it; None when torch or CUDA was not used."""
    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_available():
            return None
        return {"allocated": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                "reserved": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)}
    except Exception:
        return None


def missing_names(module):
    return [name for name in WRAPPED if not callable(getattr(module, name, None))]


def install(module, raw_out):
    """Wrap module.infer_batched and module.parse_prediction. Returns the Capture."""
    absent = missing_names(module)
    if absent:
        raise AttributeError("main.py 에 없는 이름: " + ", ".join(absent))
    capture = Capture(raw_out)
    original_infer = module.infer_batched
    original_parse = module.parse_prediction
    original_schema = module.schema_errors

    def infer_batched(rows, *args, **kwargs):
        try:
            capture.begin(rows)
        except Exception:
            capture.n_errors += 1
        return original_infer(rows, *args, **kwargs)

    def parse_prediction(text, *args, **kwargs):
        result = original_parse(text, *args, **kwargs)
        try:
            capture.record(text, result, original_schema)
        except Exception:
            capture.n_errors += 1
        return result

    module.infer_batched = infer_batched
    module.parse_prediction = parse_prediction
    return capture


def run(module, input_dir, output_dir, capture):
    """Call the baseline's main() with its two arguments. Its exceptions and exit codes pass through."""
    sys.argv = [str(Path(module.__file__).resolve()), "--input-dir", str(input_dir), "--output-dir", str(output_dir)]
    error = ""
    try:
        module.main()
    except BaseException as exc:
        error = type(exc).__name__
        raise
    finally:
        capture.close(error)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kw.bench_capture", description="베이스라인을 고치지 않고 모델 원출력을 받아 적는다")
    parser.add_argument("--baseline-dir", type=Path, required=True, help="kwater-baseline 폴더 (읽기만 한다)")
    parser.add_argument("--raw-out", type=Path, required=True, help="원출력을 쓸 JSONL (베이스라인 폴더와 출력 폴더 밖)")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    baseline_dir = args.baseline_dir.resolve()
    raw_out = args.raw_out.resolve()
    if _inside(raw_out, baseline_dir):
        print(f"오류: --raw-out 이 베이스라인 폴더 안입니다: {raw_out}", file=sys.stderr)
        return EXIT_USAGE
    if _inside(raw_out, args.output_dir):
        print(f"오류: --raw-out 이 출력 폴더 안입니다(출력 폴더에는 submission.jsonl 하나만 있어야 합니다): {raw_out}", file=sys.stderr)
        return EXIT_USAGE
    input_dir, output_dir = args.input_dir.resolve(), args.output_dir.resolve()
    try:
        module = load_baseline(baseline_dir)
    except FileNotFoundError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return EXIT_USAGE
    absent = missing_names(module)
    if absent:
        print("오류: 베이스라인 main.py 가 이 도구가 아는 모양이 아닙니다. 없는 이름: " + ", ".join(absent)
              + ". 아무것도 실행하지 않았습니다.", file=sys.stderr)
        return EXIT_INCOMPATIBLE
    os.chdir(baseline_dir)        # same working directory as `python main.py` run inside DIR
    capture = install(module, raw_out)
    run(module, input_dir, output_dir, capture)
    print(f"capture raw outputs {capture.n_written}/{len(capture.ids)} errors {capture.n_errors}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
