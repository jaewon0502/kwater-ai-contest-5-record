"""Record one competition submission in experiments/submissions.csv (one row per upload).

    .venv/bin/python tools/log_submission.py add --name S1_v0 --zip dist/v0.zip --mode normal \
        --variant "v0: public adapter + new runtime" [--local-rule 12.3] [--local-major8 13.1] [--notes ...]
    .venv/bin/python tools/log_submission.py score --name S1_v0 --public 43.21 [--result OK] \
        [--reflected-min 41] [--pending-seen yes|no] [--pending-score 21.0]
    .venv/bin/python tools/log_submission.py show

`add` stores the ZIP's size and sha256 at upload time; `score` fills in what the site showed.
The file is append-and-update; nothing else writes it.
"""

import argparse
import csv
import datetime
import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CSV = REPO / "experiments" / "submissions.csv"
FIELDS = ["name", "uploaded_kst", "zip", "zip_bytes", "zip_sha256", "mode", "variant",
          "local_rule", "local_major8", "result", "public", "reflected_min", "pending_seen",
          "pending_score", "notes"]
KST = datetime.timezone(datetime.timedelta(hours=9))


def read():
    if not CSV.exists():
        return []
    with CSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(rows):
    CSV.parent.mkdir(parents=True, exist_ok=True)
    tmp = CSV.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in FIELDS})
    tmp.replace(CSV)


def sha256(path, buf=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(buf):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--name", required=True)
    a.add_argument("--zip", required=True)
    a.add_argument("--mode", default="normal")
    a.add_argument("--variant", default="")
    a.add_argument("--local-rule", default="")
    a.add_argument("--local-major8", default="")
    a.add_argument("--notes", default="")
    s = sub.add_parser("score")
    s.add_argument("--name", required=True)
    s.add_argument("--public", default="")
    s.add_argument("--result", default="")
    s.add_argument("--reflected-min", default="")
    s.add_argument("--pending-seen", default="")
    s.add_argument("--pending-score", default="")
    s.add_argument("--notes", default=None)
    sub.add_parser("show")
    args = ap.parse_args(argv)
    rows = read()
    if args.cmd == "add":
        if any(r["name"] == args.name for r in rows):
            sys.exit(f"{args.name} 은(는) 이미 기록돼 있습니다")
        z = Path(args.zip)
        rows.append({"name": args.name, "uploaded_kst": datetime.datetime.now(KST).isoformat(timespec="minutes"),
                     "zip": z.name, "zip_bytes": z.stat().st_size, "zip_sha256": sha256(z), "mode": args.mode,
                     "variant": args.variant, "local_rule": args.local_rule, "local_major8": args.local_major8,
                     "notes": args.notes})
        write(rows)
    elif args.cmd == "score":
        hit = [r for r in rows if r["name"] == args.name]
        if not hit:
            sys.exit(f"{args.name} 기록이 없습니다")
        for key in ("public", "result", "reflected_min", "pending_seen", "pending_score"):
            value = getattr(args, key)
            if value != "":
                hit[0][key] = value
        if args.notes is not None:
            hit[0]["notes"] = args.notes
        write(rows)
    print(" | ".join(FIELDS))
    for r in read():
        print(" | ".join(str(r.get(k, "")) for k in FIELDS))


if __name__ == "__main__":
    main()
