#!/usr/bin/env python3
"""Fetch the four public K-water competition endpoints and log leaderboard stats.

Usage (no arguments):
    python3 06_코드/tools/fetch_leaderboard.py

What it does, in order:
1. GETs /kwater/api/leaderboard, /notices, /report, /member/stats once each
   (public, no login, generic User-Agent, no cookies).
2. If any request fails or a body is not the expected JSON, it exits non-zero
   and writes nothing.
3. Duplicate guard: if the leaderboard's generatedAt equals the last CSV row's
   generated_at, or if all four bodies equal the last snapshot apart from
   generatedAt, it prints the history and exits 0 without writing. The second
   test exists because the server stamps generatedAt on every response
   (Cache-Control: no-store; observed 2026-11-27), so generatedAt alone never
   repeats.
4. Otherwise it saves the raw bodies under monitor/snapshots/<UTC timestamp>/
   and appends one row to monitor/leaderboard_history.csv (atomic rewrite).
5. Prints the new row, a Markdown table of the whole history, judgePending
   teams, new teams versus the previous snapshot and any rules/notice change.

If the CSV does not exist yet, the first successful run also writes a seed row
computed from the saved originals in 00_원자료/web/ (source column = "seed:...");
on a failed fetch even the seed is not written.

Standard library only; Python 3.12 or newer.
"""
from __future__ import annotations

import csv
import io
import json
import os
import shutil
import statistics
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://hackathon.imaginationgroup.co.kr/kwater/api/"
ENDPOINTS = {  # snapshot file name -> path under BASE
    "leaderboard.json": "leaderboard",
    "notices.json": "notices",
    "report.json": "report",
    "member_stats.json": "member/stats",
}
USER_AGENT = "kwater-monitor/1.0"
TIMEOUT_S = 20
BASELINE_SCORE = 42.04
KEPT_HEADERS = ("date", "content-type", "content-length", "cache-control", "etag", "last-modified", "age")

COLUMNS = [
    "fetched_at_utc", "generated_at", "teams_ranked", "teams_registered", "members_registered",
    "rank1", "rank5", "rank10", "rank20", "rank30", "median", "count_at_baseline_42_04",
    "total_submissions", "rules_version", "rules_revision", "notices_count",
    "source",  # extra column: "live" or "seed:<path>" so the seeded row stays marked
]

CODE_DIR = Path(__file__).resolve().parents[1]          # 06_코드
PROJECT_DIR = CODE_DIR.parent                          # project root
MONITOR_DIR = CODE_DIR / "monitor"
SNAP_DIR = MONITOR_DIR / "snapshots"
CSV_PATH = MONITOR_DIR / "leaderboard_history.csv"
SEED_DIR = PROJECT_DIR / "00_원자료" / "web"
SEED_FILES = {  # endpoint file name -> saved original
    "leaderboard.json": "api_leaderboard.json",
    "notices.json": "api_notices.json",
    "report.json": "api_report",
    "member_stats.json": "api_member_stats.json",
}


class FetchError(RuntimeError):
    pass


# ---------- fetching ----------
def fetch_all() -> tuple[dict[str, bytes], dict[str, dict]]:
    """One GET per endpoint. Raises FetchError on any failure; nothing is written here."""
    bodies: dict[str, bytes] = {}
    meta: dict[str, dict] = {}
    opener = urllib.request.build_opener()  # no cookie processor, no auth
    for name, path in ENDPOINTS.items():
        url = BASE + path
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with opener.open(req, timeout=TIMEOUT_S) as resp:
                status = resp.status
                body = resp.read()
                headers = {k.lower(): v for k, v in resp.headers.items() if k.lower() in KEPT_HEADERS}
        except urllib.error.HTTPError as e:
            raise FetchError(f"{url}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise FetchError(f"{url}: {e}") from None
        if status != 200:
            raise FetchError(f"{url}: HTTP {status}")
        try:
            json.loads(body)
        except ValueError:
            raise FetchError(f"{url}: body is not JSON ({len(body)} bytes)") from None
        bodies[name] = body
        meta[name] = {"url": url, "status": status, "bytes": len(body), "headers": headers}
    return bodies, meta


# ---------- metrics ----------
def _fmt(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.3f}".rstrip("0").rstrip(".")
    return str(x)


def compute_row(bodies: dict[str, bytes], fetched_at: str, source: str) -> dict[str, str]:
    lb = json.loads(bodies["leaderboard.json"])
    notices = json.loads(bodies["notices.json"])
    report = json.loads(bodies["report.json"])
    stats = json.loads(bodies["member_stats.json"])

    teams = lb.get("teams")
    if not isinstance(teams, list):
        raise FetchError("leaderboard: 'teams' is not a list")
    if not isinstance(report, dict) or "revision" not in report:
        raise FetchError("report: no 'revision' field")
    # Same filter as the official app.js: numeric publicScore and a finite rank, in server order.
    ranked = [t for t in teams if isinstance(t.get("publicScore"), (int, float)) and isinstance(t.get("rank"), int)]
    scores = [float(t["publicScore"]) for t in ranked]

    def at(k: int):
        return scores[k - 1] if len(scores) >= k else None

    rules = (report.get("participant") or {}).get("rules") or {}
    row = {
        "fetched_at_utc": fetched_at,
        "generated_at": lb.get("generatedAt", ""),
        "teams_ranked": len(ranked),
        "teams_registered": stats.get("teams", ""),
        "members_registered": stats.get("people", ""),
        "rank1": at(1), "rank5": at(5), "rank10": at(10), "rank20": at(20), "rank30": at(30),
        "median": statistics.median(scores) if scores else None,
        "count_at_baseline_42_04": sum(1 for s in scores if abs(s - BASELINE_SCORE) < 0.005),
        "total_submissions": sum(int(t.get("submissions") or 0) for t in teams),
        "rules_version": rules.get("version", ""),
        "rules_revision": report.get("revision", ""),
        "notices_count": len(notices.get("notices") or []) if isinstance(notices, dict) else "",
        "source": source,
    }
    return {k: _fmt(row[k]) for k in COLUMNS}


# ---------- CSV ----------
def read_history() -> list[dict[str, str]]:
    if not CSV_PATH.exists():
        return []
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def write_history_atomic(rows: list[dict[str, str]]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in COLUMNS})
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".history-", suffix=".tmp", dir=MONITOR_DIR)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(buf.getvalue())
        os.replace(tmp, CSV_PATH)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def seed_rows() -> list[dict[str, str]]:
    """One row from the saved originals in 00_원자료/web (if present)."""
    paths = {k: SEED_DIR / v for k, v in SEED_FILES.items()}
    if not all(p.exists() for p in paths.values()):
        return []
    bodies = {k: p.read_bytes() for k, p in paths.items()}
    mtime = datetime.fromtimestamp(paths["leaderboard.json"].stat().st_mtime, tz=timezone.utc)
    rel = paths["leaderboard.json"].relative_to(PROJECT_DIR).as_posix()
    return [compute_row(bodies, mtime.strftime("%Y-%m-%dT%H:%M:%SZ"), f"seed:{rel}")]


# ---------- snapshots ----------
def latest_snapshot() -> Path | None:
    if not SNAP_DIR.exists():
        return None
    dirs = sorted(p for p in SNAP_DIR.iterdir() if p.is_dir() and not p.name.startswith("."))
    return dirs[-1] if dirs else None


def _without_generated_at(body: bytes) -> dict:
    d = json.loads(body)
    if isinstance(d, dict):
        d.pop("generatedAt", None)
    return d


def same_content(snap: Path, bodies: dict[str, bytes]) -> bool:
    """True when all four bodies equal the snapshot's, ignoring the leaderboard's generatedAt."""
    try:
        for name, body in bodies.items():
            old = (snap / name).read_bytes()
            if name == "leaderboard.json":
                if _without_generated_at(old) != _without_generated_at(body):
                    return False
            elif json.loads(old) != json.loads(body):
                return False
    except (OSError, ValueError):
        return False
    return True


def save_snapshot(stamp: str, bodies: dict[str, bytes], meta: dict[str, dict]) -> Path:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    final = SNAP_DIR / stamp
    if final.exists():
        raise FetchError(f"snapshot dir already exists: {final.name}")
    tmp = Path(tempfile.mkdtemp(prefix=f".partial-{stamp}-", dir=SNAP_DIR))
    try:
        for name, body in bodies.items():
            (tmp / name).write_bytes(body)
        (tmp / "_fetch_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        os.rename(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


# ---------- printing ----------
def markdown_table(rows: list[dict[str, str]]) -> str:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for r in rows:
        lines.append("| " + " | ".join(r.get(k, "") for k in COLUMNS) + " |")
    return "\n".join(lines)


def print_extras(lb_now: dict, prev_lb: dict | None, prev_label: str, row: dict, prev_row: dict | None) -> None:
    pending = [t for t in lb_now.get("teams", []) if t.get("judgePending")]
    print(f"\njudgePending teams: {len(pending)}")
    for t in pending:
        print(f"  #{t.get('rank')} {t.get('team')} publicScore={t.get('publicScore')} (F1x70 only, LLM 30 not applied)")
    # submissions/lastSubmittedAt move at upload time, scores only when scoring ends (observed 2026-11-27).
    # A lastSubmittedAt later than the board's updatedAt means the board has not changed since that upload:
    # still scoring, scored below the team's best, or failed. updatedAt moves on any team's change, so an
    # upload before it is not proof of a finished run either.
    upd = lb_now.get("updatedAt") or ""
    inflight = [t for t in lb_now.get("teams", []) if upd and (t.get("lastSubmittedAt") or "") > upd]
    print(f"uploads after board updatedAt {upd} (scoring, lower score, or failed): {len(inflight)}")
    for t in sorted(inflight, key=lambda x: x.get("lastSubmittedAt") or "")[:15]:
        print(f"  #{t.get('rank')} {t.get('team')} {t.get('publicScore')} last={t.get('lastSubmittedAt')} subs={t.get('submissions')}")
    if prev_lb is not None:
        before = {t.get("team"): t for t in prev_lb.get("teams", [])}
        new = [t for t in lb_now.get("teams", []) if t.get("team") not in before]
        moved = [
            (t, before[t["team"]]) for t in lb_now.get("teams", [])
            if t.get("team") in before and t.get("publicScore") != before[t["team"]].get("publicScore")
        ]
        print(f"\nvs {prev_label}: new teams {len(new)}, score changed {len(moved)}")
        for t in sorted(new, key=lambda x: x.get("rank", 10**6))[:15]:
            print(f"  new  #{t.get('rank')} {t.get('team')} {t.get('publicScore')} subs={t.get('submissions')}")
        for t, b in sorted(moved, key=lambda x: x[0].get("rank", 10**6))[:15]:
            print(f"  up   #{b.get('rank')}->#{t.get('rank')} {t.get('team')} {b.get('publicScore')}->{t.get('publicScore')} subs={t.get('submissions')}")
    if prev_row:
        for k in ("rules_version", "rules_revision", "notices_count"):
            if prev_row.get(k) != row.get(k):
                print(f"\n!! {k} changed: {prev_row.get(k)} -> {row.get(k)}  (re-read /api/report or /api/notices)")


def main() -> int:
    history = read_history()
    seeded = False
    if not history:
        try:
            history = seed_rows()  # kept in memory; written only together with a good live row
        except (FetchError, ValueError, OSError) as e:
            print(f"warning: seed skipped ({e})", file=sys.stderr)
            history = []
        seeded = bool(history)

    try:
        bodies, meta = fetch_all()
        now = datetime.now(timezone.utc)
        fetched_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        row = compute_row(bodies, fetched_at, "live")
    except FetchError as e:
        print(f"ERROR: {e}. Nothing was written.", file=sys.stderr)
        return 2

    prev_row = history[-1] if history else None
    prev_snap = latest_snapshot()
    reason = ""
    if prev_row and prev_row.get("generated_at") == row["generated_at"]:
        reason = f"generatedAt unchanged ({row['generated_at']})"
    elif prev_row and prev_row.get("source") == "live" and prev_snap is not None and same_content(prev_snap, bodies):
        # Observed 2026-11-27: the server stamps generatedAt per response (Cache-Control: no-store),
        # so an unchanged board still gets a new generatedAt. Compare the content instead.
        reason = "content identical to the last snapshot except generatedAt (board updatedAt " \
                 f"{json.loads(bodies['leaderboard.json']).get('updatedAt')})"
    if reason:
        if seeded:
            write_history_atomic(history)
            print(f"seeded {CSV_PATH.name} with {history[0]['source']}")
        print(f"duplicate: {reason}; no row added, no snapshot saved.")
        print("\n" + markdown_table(history))
        return 0

    if prev_snap is not None:
        prev_lb, prev_label = json.loads((prev_snap / "leaderboard.json").read_bytes()), f"snapshot {prev_snap.name}"
    elif (SEED_DIR / SEED_FILES["leaderboard.json"]).exists():
        prev_lb, prev_label = json.loads((SEED_DIR / SEED_FILES["leaderboard.json"]).read_bytes()), "seed 00_원자료/web"
    else:
        prev_lb, prev_label = None, ""

    snap = save_snapshot(now.strftime("%Y%m%dT%H%M%SZ"), bodies, meta)
    try:
        write_history_atomic(history + [row])
    except BaseException:
        shutil.rmtree(snap, ignore_errors=True)
        raise

    if seeded:
        print(f"seeded {CSV_PATH.name} with {history[0]['source']}")
    print(f"snapshot: {snap.relative_to(CODE_DIR).as_posix() if snap.is_relative_to(CODE_DIR) else snap}")
    print("new row:")
    for k in COLUMNS:
        print(f"  {k}: {row[k]}")
    print("\n" + markdown_table(history + [row]))
    print_extras(json.loads(bodies["leaderboard.json"]), prev_lb, prev_label, row, prev_row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
