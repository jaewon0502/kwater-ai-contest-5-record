"""Where things live. Dev-only (not shipped).

Defaults match the Mac layout:
    <project>/00_원자료/data/{kwater-train,kwater-baseline,kwater-local-kit}   provided data (read-only)
    <project>/06_코드/                                                        this repository
On Colab set KW_RAW_DIR (e.g. /content) and KW_DATA_DIR; nothing else changes.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("KW_RAW_DIR") or REPO.parent / "00_원자료" / "data")
TRAIN_DIR = RAW / "kwater-train"
TRAIN_JSONL = TRAIN_DIR / "train.jsonl"
TRAIN_IMAGES = TRAIN_DIR / "images"
BASELINE_DIR = RAW / "kwater-baseline"
LAWS_JSONL = BASELINE_DIR / "assets" / "laws.jsonl"

KIT_DIR = REPO / "kit_local"                      # our copy of the organiser kit (the original stays untouched)
KIT_CHECK_OUTPUT = KIT_DIR / "kit" / "check_output.py"
KIT_SCHEMA = KIT_DIR / "kit" / "prediction.schema.json"
KIT_SAMPLE_INPUT = KIT_DIR / "sample-input"

DATA = Path(os.environ.get("KW_DATA_DIR") or REPO / "data")   # derived data, git-ignored (contains photos)
VAL_DIR = DATA / "val"
MODELS = Path(os.environ.get("KW_MODELS_DIR") or REPO / "models")   # downloaded public weights, git-ignored
SPLITS = REPO / "splits"                          # small, tracked: ids and fold numbers only
EXPERIMENTS = REPO / "experiments"
EXPERIMENT_LOG = EXPERIMENTS / "log.jsonl"
ASSETS_INVENTORY = EXPERIMENTS / "assets_inventory.jsonl"
