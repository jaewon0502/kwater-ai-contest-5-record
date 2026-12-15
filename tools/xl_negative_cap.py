"""XL wide (02_검증/외부라벨_XL_20261202/prereg_xl_wide.md §2): the negative-share rule, computed, not chosen.

    python tools/xl_negative_cap.py --heads HEAD_LABELS.jsonl [--max-share 0.35]

Reads the labeler's head_labels.jsonl (after the photo pass and the Claude pass), counts the negatives per site (its
"site" field, the one the labeler water-fills by; the A.. part of the sample id when absent) and prints JSON:
  {"negatives", "top_site", "top_share", "rule_applies", "cap"}
rule_applies: the top site's share is above --max-share. cap: the largest negative cap C for which the labeler's
water_fill (tools/label71407_style.water_fill, equal shares per site) gives no site more than --max-share of C; the
labeler is then rerun with --cap negative=C. With the rule not applying, cap is null (no rerun).
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.label71407_style import water_fill  # noqa: E402

SITE = re.compile(r"_(A\d+)_")


def site_of(sample_id):
    m = SITE.search(sample_id)
    return m.group(1) if m else "?"


def negative_cap(per_site, max_share=0.35):
    """(top share now, the largest C with max_s water_fill(per_site, C)[s] / C <= max_share, or None if none)."""
    total = sum(per_site.values())
    top_now = max(per_site.values()) / total if total else 0.0
    if top_now <= max_share:
        return top_now, None
    for cap in range(total, 0, -1):
        take = water_fill(per_site, cap)
        if max(take.values()) / sum(take.values()) <= max_share:
            return top_now, cap
    return top_now, None


def main(argv=None):
    ap = argparse.ArgumentParser(description="XL negative-share cap (prereg_xl_wide.md §2)")
    ap.add_argument("--heads", type=Path, required=True)
    ap.add_argument("--max-share", type=float, default=0.35)
    args = ap.parse_args(argv)
    per_site = {}
    for line in args.heads.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h = json.loads(line)
            if h.get("role") == "neg":
                s = str(h.get("site") or site_of(h["sample_id"]))   # the labeler's own site field first
                per_site[s] = per_site.get(s, 0) + 1
    top_now, cap = negative_cap(per_site, args.max_share)
    top = max(per_site, key=per_site.get) if per_site else None
    print(json.dumps({"negatives": sum(per_site.values()), "sites": len(per_site), "top_site": top,
                      "top_share": round(top_now, 4), "rule_applies": top_now > args.max_share, "cap": cap,
                      "per_site": dict(sorted(per_site.items()))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
