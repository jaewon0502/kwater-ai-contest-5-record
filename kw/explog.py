"""One line per experiment run, on the Mac and on Colab alike.

    from kw import explog
    explog.append(experiment="expA_probe", config={...}, seed=42, split="folds_v1_k5_seed42",
                  scores={...}, duration_sec=12.3, compute_units=None, notes="...")

Every record also carries: UTC time, git commit (+dirty flag), hardware, Python and package versions.
The file is experiments/log.jsonl (append-only). `python -m kw.explog` prints it as a table.
Dev-only (not shipped).
"""

import datetime
import fcntl
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys

from kw.paths import ASSETS_INVENTORY, EXPERIMENT_LOG, REPO

PACKAGES = ("torch", "torchvision", "transformers", "peft", "accelerate", "huggingface-hub", "tokenizers",
            "numpy", "pillow", "safetensors", "timm", "scikit-learn", "jsonschema")


def _git(*args):
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def git_state():
    return {"commit": _git("rev-parse", "--short=12", "HEAD") or "none", "dirty": bool(_git("status", "--porcelain"))}


def package_versions():
    out = {}
    for name in PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    return out


def hardware():
    info = {"platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count()}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_mem_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
            info["cuda"] = torch.version.cuda
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info["gpu"] = "Apple MPS"
    except Exception:   # hardware probing must never break a run
        pass
    return info


def _append_line(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    with open(path, "a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle, fcntl.LOCK_UN)


def append(experiment, config=None, seed=None, split=None, scores=None, duration_sec=None,
           compute_units=None, notes="", path=None, **extra):
    """Append one run. `scores` should hold per-code numbers; `compute_units` is None off Colab."""
    record = {
        "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "experiment": experiment,
        "git": git_state(),
        "config": config or {},
        "seed": seed,
        "split": split,
        "scores": scores or {},
        "duration_sec": None if duration_sec is None else round(float(duration_sec), 2),
        "hardware": hardware(),
        "python": sys.version.split()[0],
        "packages": package_versions(),
        "compute_units": compute_units,
        "notes": notes,
    }
    record.update(extra)
    _append_line(path or EXPERIMENT_LOG, record)
    return record


def add_asset(kind, name, source, revision, license, use, path=None, **extra):
    """Record a downloaded model / library / dataset (feeds assets.json and the 데이터 활용 명세)."""
    if kind not in ("model", "data", "library"):
        raise ValueError("kind must be model, data or library")
    record = {"added_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "kind": kind, "name": name, "source": source, "revision": revision, "license": license, "use": use}
    record.update(extra)
    _append_line(path or ASSETS_INVENTORY, record)
    return record


def read(path=None):
    path = path or EXPERIMENT_LOG
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    rows = read()
    print("| time (UTC) | experiment | commit | split | seed | hardware | sec | units | headline |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        scores = r.get("scores") or {}
        headline = scores.get("headline") or scores.get("rule_score") or ""
        hw = (r.get("hardware") or {}).get("gpu") or (r.get("hardware") or {}).get("machine") or ""
        commit = r["git"]["commit"] + ("*" if r["git"]["dirty"] else "")
        print(f"| {r['time_utc']} | {r['experiment']} | {commit} | {r.get('split') or ''} | {r.get('seed')} | {hw} | "
              f"{r.get('duration_sec')} | {r.get('compute_units')} | {headline} |")


if __name__ == "__main__":
    main()
