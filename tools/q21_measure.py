"""Run kw.infer_val in this process and record wall time and peak GPU memory next to its results (Q21).

    python tools/q21_measure.py [--abort-on-oom] [--smi-ms 500] -- <kw.infer_val arguments>

kw.infer_val itself is not changed. This wrapper calls kw.infer_val.main(argv) and writes
<infer_val --out>/measure.json:

    rc, wall_seconds, resumed_records (raw.jsonl lines already there at the start)
    load_seconds, generate_seconds, n_batches, ...     copied from summary.json scores.timing
    torch_peak_gib.load       torch.cuda max_memory_allocated / max_memory_reserved up to the end of
                              vlm.load_generator (the peak stats are reset there)
    torch_peak_gib.generate   the same from then to the end (weights included, they stay allocated)
    nvidia_smi_peak_mib       highest memory.used sampled every --smi-ms (includes the CUDA context and
                              anything else on the GPU); null without nvidia-smi
    oom_events                every CUDA out-of-memory that reached VLMGenerator.generate (batch size,
                              seconds into the run). kw.infer_val halves such a batch and retries.
    oom_aborted               with --abort-on-oom the first one ends the run instead (exit code 86), so a
                              timing run never turns silently into a smaller-batch run

Dev-only (not shipped).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OOM_EXIT = 86
MEASURE_FILE = "measure.json"


class OomAbort(BaseException):
    """Raised past kw.infer_val's `except Exception` retry handler on the first out-of-memory."""


def is_oom(exc):
    """CUDA out-of-memory, also when it arrives as a RuntimeError message (seen in other environments)."""
    try:
        import torch
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except ImportError:
        pass
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def out_dir_of(argv):
    """The --out value of the kw.infer_val arguments (also --out=PATH)."""
    for i, arg in enumerate(argv):
        if arg == "--out" and i + 1 < len(argv):
            return Path(argv[i + 1])
        if arg.startswith("--out="):
            return Path(arg.split("=", 1)[1])
    raise SystemExit("kw.infer_val 인자에 --out 이 없습니다")


class SmiSampler:
    """nvidia-smi memory.used sampled in a child process; peak() reads the file it wrote."""

    def __init__(self, interval_ms):
        self.proc = self.handle = None
        self.path = None
        if interval_ms <= 0:
            return
        handle = tempfile.NamedTemporaryFile("w+", prefix="q21_smi_", suffix=".csv", delete=False)
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", str(int(interval_ms))],
                stdout=handle, stderr=subprocess.DEVNULL)
            self.handle, self.path = handle, Path(handle.name)
        except OSError:                      # no nvidia-smi (Mac tests)
            handle.close()
            os.unlink(handle.name)

    def peak(self):
        if self.proc is None:
            return None
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.handle.close()
        values = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                values.append(float(line.strip().split(",")[0]))
            except ValueError:
                continue
        self.path.unlink(missing_ok=True)
        return max(values) if values else None


def _torch_peak(reset=False):
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    peak = {"allocated": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
            "reserved": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)}
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return peak


def _count_lines(path):
    try:
        return sum(1 for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip())
    except OSError:
        return 0


def instrument(state, abort_on_oom):
    """Patch kw.rt.vlm so the load peak is split off and out-of-memory errors are seen (and maybe fatal)."""
    from kw.rt import vlm
    load_generator, generate = vlm.load_generator, vlm.VLMGenerator.generate

    def measured_load_generator(*args, **kwargs):
        generator = load_generator(*args, **kwargs)
        state["torch_peak_gib"]["load"] = _torch_peak(reset=True)
        return generator

    def measured_generate(self, batch, *args, **kwargs):
        try:
            return generate(self, batch, *args, **kwargs)
        except Exception as exc:
            if is_oom(exc):
                event = {"batch_size": len(batch), "seconds": round(time.perf_counter() - state["t0"], 1),
                         "error": f"{type(exc).__name__}: {exc}"[:200]}
                state["oom_events"].append(event)
                print(f"q21_measure: 메모리 부족 (배치 {len(batch)}장)" + (" → 이 실행을 멈춥니다" if abort_on_oom else ""),
                      flush=True)
                if abort_on_oom:
                    raise OomAbort(event["error"]) from None
            raise

    vlm.load_generator = measured_load_generator
    vlm.VLMGenerator.generate = measured_generate
    return lambda: (setattr(vlm, "load_generator", load_generator), setattr(vlm.VLMGenerator, "generate", generate))


def measure(infer_argv, abort_on_oom=False, smi_ms=500, main=None):
    """Run kw.infer_val.main(infer_argv); returns (exit code, the measure.json dict)."""
    if main is None:
        from kw import infer_val
        main = infer_val.main
    out = out_dir_of(infer_argv)
    state = {"t0": time.perf_counter(), "oom_events": [], "torch_peak_gib": {"load": None, "generate": None}}
    resumed = _count_lines(out / "raw.jsonl")
    sampler = SmiSampler(smi_ms)
    restore = instrument(state, abort_on_oom)
    aborted, error = False, ""
    try:
        rc = main(infer_argv)
        rc = 0 if rc is None else int(rc)
    except OomAbort as exc:
        rc, aborted, error = OOM_EXIT, True, str(exc)
    except SystemExit as exc:                # kw.infer_val stops with a message (exit code 1, as Python would)
        if exc.code is None or isinstance(exc.code, int):
            rc = exc.code or 0
        else:
            rc, error = 1, str(exc.code)[:300]
            print(exc.code, file=sys.stderr, flush=True)
    except Exception as exc:     # recorded, then the run counts as failed
        rc, error = 1, f"{type(exc).__name__}: {exc}"[:300]
        if is_oom(exc):
            state["oom_events"].append({"batch_size": None, "seconds": round(time.perf_counter() - state["t0"], 1),
                                        "error": error})
    finally:
        restore()
    wall = time.perf_counter() - state["t0"]
    state["torch_peak_gib"]["generate"] = _torch_peak()
    record = {"rc": rc, "wall_seconds": round(wall, 2), "resumed_records": resumed, "error": error,
              "abort_on_oom": bool(abort_on_oom), "oom_aborted": aborted, "oom_events": state["oom_events"],
              "torch_peak_gib": state["torch_peak_gib"], "nvidia_smi_peak_mib": sampler.peak(),
              "n_records": _count_lines(out / "raw.jsonl"), "argv": list(infer_argv)}
    try:
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        timing = summary["scores"]["timing"]
        record["timing"] = timing
        record["batch_size"] = summary["config"]["batch_size"]
        record["pool_below"] = summary["config"]["pool_below"]
        record["max_new_tokens"] = summary["config"]["max_new_tokens"]
    except (OSError, ValueError, KeyError, TypeError):
        record["timing"] = None
    out.mkdir(parents=True, exist_ok=True)
    (out / MEASURE_FILE).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    peak = state["torch_peak_gib"]["generate"] or {}
    print(f"q21_measure: 종료 코드 {rc} · {wall:.0f}초 · torch 최대 할당 {peak.get('allocated')}GiB / 예약 "
          f"{peak.get('reserved')}GiB · nvidia-smi 최대 {record['nvidia_smi_peak_mib']}MiB · 메모리 부족 "
          f"{len(state['oom_events'])}회{' (중단)' if aborted else ''}", flush=True)
    return rc, record


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("쓰는 법: q21_measure.py [--abort-on-oom] [--smi-ms 500] -- <kw.infer_val 인자>")
    split = argv.index("--")
    p = argparse.ArgumentParser(description="kw.infer_val 을 돌리며 시간과 최대 GPU 메모리를 잰다 (Q21)")
    p.add_argument("--abort-on-oom", action="store_true", help="첫 메모리 부족에서 이 실행을 멈춘다 (종료 코드 86)")
    p.add_argument("--smi-ms", type=int, default=500, help="nvidia-smi 표본 간격 (0 = 쓰지 않음)")
    args = p.parse_args(argv[:split])
    rc, _record = measure(argv[split + 1:], args.abort_on_oom, args.smi_ms)
    return rc


if __name__ == "__main__":
    sys.exit(main())
