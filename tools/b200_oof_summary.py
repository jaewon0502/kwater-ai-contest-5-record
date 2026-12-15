"""B200 bundle: threshold-free OOF summary of one job's validation records (server/vast_cls_v2.sh step oof_fK).

    python tools/b200_oof_summary.py --val OUT/val --json OUT/oof_fK.json

For every OUT/val/<tag>/raw.jsonl (the epoch-3 and epoch-2 adapters of the job's fold): photos, macro AP x70 over the
8 header codes, per-code AP and the mean header probability. Thresholds and every selection are made on the Mac
after the results return (planning 12/02: no selection on the server).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw.rt.codes import MAJOR_CODES  # noqa: E402
from tools import fold0_gate as fg  # noqa: E402
from tools import next27_compare as nc  # noqa: E402


def summarize(val_dir):
    out = {}
    for raw in sorted(Path(val_dir).glob("*/raw.jsonl")):
        probs = fg._probs(raw)
        ids = sorted(probs)
        if not ids:
            out[raw.parent.name] = {"photos": 0}
            continue
        p = np.array([probs[i] for i in ids])
        y = fg._truth(ids)
        aps = nc._ap(y, p)
        out[raw.parent.name] = {"photos": len(ids), "macro_ap70": round(nc._macro(aps), 3),
                                "ap": {c: None if a is None else round(a, 4) for c, a in zip(MAJOR_CODES, aps)},
                                "mean_prob": {c: round(float(p[:, j].mean()), 4) for j, c in enumerate(MAJOR_CODES)}}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="threshold-free OOF summary of a job's validation records")
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args(argv)
    report = summarize(args.val)
    args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v.get("macro_ap70") for k, v in report.items()}))
    return 0 if report else 1


if __name__ == "__main__":
    sys.exit(main())
