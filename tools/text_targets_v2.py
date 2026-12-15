"""Base v2 text targets (02_검증/기반v2_20261201/prereg_base_v2_f0.md, ingredient J): a copy of the provided training
file whose target keeps the v1h header byte for byte and replaces the JSON after it with Claude's text. Rows not in
the Claude file keep their original target. Dev-only; reads text records, prints counts only (never a sentence).

    python tools/text_targets_v2.py --claude claude_text_v1.jsonl --out train_v2.jsonl [--train train.jsonl] [--json summary.json]

Claude lines (02_검증/주최스타일_20261201/claude_text_v1.jsonl): {"image_id", "status", "hazards": [{"code", "evidence",
"prevention", "references"}], "scene_evidence"}. Mapping into the training target's structure and key order
(scene_state, hazards, scene_note; hazard: code, evidence, prevention, likelihood_score, severity_score):
  scene_state <- status; hazards[code].evidence / prevention <- Claude; likelihood_score / severity_score <- the original
  target's values for that code (the organiser's scores; Claude wrote none); references dropped (not part of the
  training target; the runtime adds references itself). Hazards keep the original target's order. Claude items whose
  code is outside the 8 header codes (thermal_weather, confined_space, drowning_inundation) are dropped and counted, as
  the original targets carry none.
  scene_note: no-hazard photos <- scene_evidence (the runtime reads scene_note / scene_evidence as the no-hazard
  sentence, kw/rt/postprocess SCENE_KEYS). Hazard photos get NO scene_note: Claude left scene_evidence empty there (as
  the submission's hazard lines carry none), the runtime never prints it for a hazard photo, and the organiser's note
  would mix sources and cost generation time (decided 12/01, session C).
Checked per line (any failure stops): a provided training row, once; status equal to the header's state; hazard codes
exactly the header's Y codes, each once; evidence 1..240 characters, prevention 1..480 (kw/rt/config EVIDENCE_MAX /
PREVENTION_MAX); scene_evidence 1..240 on no-hazard photos and empty on hazard photos; no other keys. Serialisation as the original targets: json.dumps(..., ensure_ascii=False,
separators=(",", ":")) right after the header.
"""
import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw import paths  # noqa: E402
from kw.rt import header  # noqa: E402
from kw.rt.codes import MAJOR_CODES  # noqa: E402
from kw.rt.config import EVIDENCE_MAX, PREVENTION_MAX  # noqa: E402

TOP_KEYS = {"image_id", "status", "hazards", "scene_evidence"}
HAZARD_KEYS = {"code", "evidence", "prevention", "references"}


def _idmap():
    with open(paths.VAL_DIR / "idmap.csv", encoding="utf-8") as f:
        return {r["image_id"]: r["sample_id"] for r in csv.DictReader(f)}


def _text_ok(v, limit):
    return isinstance(v, str) and 0 < len(v.strip()) and len(v) <= limit


def check(rec, yes):
    """Problems of one Claude line against the row's header Y codes (empty list when fine)."""
    if not isinstance(rec, dict) or set(rec) - {"sample_id"} != TOP_KEYS:
        return [f"top keys {sorted(rec) if isinstance(rec, dict) else type(rec).__name__}"]
    out = []
    want = "hazard" if yes else "no_visible_hazard"
    if rec["status"] != want:
        out.append(f"status {rec['status']!r} (header {want})")
    if yes and rec["scene_evidence"] not in ("", None):
        out.append("scene_evidence on a hazard photo (expected empty)")
    if not yes and not _text_ok(rec["scene_evidence"], EVIDENCE_MAX):
        out.append("scene_evidence empty or too long on a no-hazard photo")
    hz = rec["hazards"]
    if not isinstance(hz, list):
        return out + ["hazards not a list"]
    hz = [h for h in hz if not (isinstance(h, dict) and h.get("code") not in MAJOR_CODES)]
    codes = [h.get("code") if isinstance(h, dict) else None for h in hz]
    if sorted(c for c in codes if c) != sorted(yes) or len(codes) != len(set(codes)):
        out.append(f"hazard codes {codes} vs header {sorted(yes)}")
    for h in hz:
        if not isinstance(h, dict) or set(h) != HAZARD_KEYS:
            out.append(f"hazard keys {sorted(h) if isinstance(h, dict) else h!r}")
            continue
        if not _text_ok(h["evidence"], EVIDENCE_MAX):
            out.append(f"{h['code']}: evidence empty or too long")
        if not _text_ok(h["prevention"], PREVENTION_MAX):
            out.append(f"{h['code']}: prevention empty or too long")
    return out


NEGATION = ("않", "없", "아니", "못하")   # 보이지 않 / 없다 / 아니다 / 하지 못하: p10 review, 117 of 315 no-hazard texts


def strip_negation(text):
    """The sentences of a no-hazard scene text without a negation marker, joined back ("" when none is left).
    Sentence level only (a clause cut would leave broken grammar); the organiser uses negation in about 3% of notes."""
    parts = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x.strip()]
    return " ".join(x for x in parts if not any(m in x for m in NEGATION))


def convert(rec, original):
    """The training-target JSON object for one row: Claude's text, the original's scores, state and order."""
    claude = {h["code"]: h for h in rec["hazards"]}
    hazards = [{"code": h["code"], "evidence": claude[h["code"]]["evidence"], "prevention": claude[h["code"]]["prevention"],
                "likelihood_score": h["likelihood_score"], "severity_score": h["severity_score"]} for h in original["hazards"]]
    out = {"scene_state": rec["status"], "hazards": hazards}
    if not hazards:
        out["scene_note"] = rec["scene_evidence"]
    return out


def build(claude_path, train_path, negfix=False):
    """(rows of the new train file, summary). SystemExit names the first bad Claude line. negfix: no-hazard rows get
    strip_negation(scene_evidence); a row with nothing left keeps its original (organiser) target."""
    from kw.train_lora import load_rows
    rows = load_rows(train_path)
    by_sid = {r["sample_id"]: r for r in rows}
    to_sid = _idmap()
    new, n_refs, outside, dropped = {}, [], 0, 0
    neg = {"none_rows": 0, "with_negation": 0, "stripped": 0, "kept_original": 0, "left_with_negation": 0}
    for n, line in enumerate(Path(claude_path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        sid = rec.get("sample_id") or to_sid.get(rec.get("image_id"))
        if sid not in by_sid:
            if sid is not None and rec.get("image_id") in to_sid:
                outside += 1                        # a provided photo that is not a training row (S18C077): skipped
                continue
            raise SystemExit(f"{claude_path}:{n}: 제공 사진이 아닙니다 ({rec.get('image_id') or rec.get('sample_id')})")
        if sid in new:
            raise SystemExit(f"{claude_path}:{n}: {sid} 가 두 번 나옵니다")
        dec, rest = header.parse_header(by_sid[sid]["target"])
        bad = check(rec, [c for c, v in dec.items() if v])
        if bad:
            raise SystemExit(f"{claude_path}:{n}: {sid}: {bad[:3]}")
        if not rec["hazards"] and not any(dec.values()):
            neg["none_rows"] += 1
            if any(m in rec["scene_evidence"] for m in NEGATION):
                neg["with_negation"] += 1
                if negfix:
                    kept = strip_negation(rec["scene_evidence"])
                    if not kept:
                        neg["kept_original"] += 1
                        continue
                    neg["stripped"] += 1
                    rec = dict(rec, scene_evidence=kept)
            neg["left_with_negation"] += any(m in rec["scene_evidence"] for m in NEGATION)
        dropped += sum(h["code"] not in MAJOR_CODES for h in rec["hazards"])
        new[sid] = json.dumps(convert(rec, json.loads(rest)), ensure_ascii=False, separators=(",", ":"))
        n_refs += [len(h["references"]) for h in rec["hazards"] if h["code"] in MAJOR_CODES]
    out, before, after = [], [], []
    for r in rows:
        if r["sample_id"] not in new:
            out.append(r)
            continue
        _dec, rest = header.parse_header(r["target"])
        head = r["target"][: len(r["target"]) - len(rest)]
        before.append(len(rest))
        after.append(len(new[r["sample_id"]]))
        out.append(dict(r, target=head + new[r["sample_id"]]))
    med = lambda v: statistics.median(v) if v else None  # noqa: E731
    summary = {"rows": len(rows), "replaced": len(new), "kept_original": len(rows) - len(new),
               "claude_lines_not_training_rows": outside,
               "json_chars_median_before": med(before), "json_chars_median_after": med(after),
               "json_chars_mean_before": round(statistics.mean(before), 1) if before else None,
               "json_chars_mean_after": round(statistics.mean(after), 1) if after else None,
               "references_dropped": sum(n_refs), "non_header_code_items_dropped": dropped,
               "negation": dict(neg, fix=bool(negfix))}
    return out, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--claude", type=Path, required=True)
    ap.add_argument("--train", type=Path, default=paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--strip-negation", action="store_true",
                    help="no-hazard rows: drop sentences with a negation marker; a row with nothing left keeps its original target")
    args = ap.parse_args(argv)
    rows, summary = build(args.claude, args.train, args.strip_negation)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
