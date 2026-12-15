"""Casebook v2.3 as shipped: session B's file with its "written" field (and nothing else) made true at assembly.

The file session B handed over (02_검증/사례집_v2_3/넘길묶음/caselib_v2_3.json, sha256 1e99b6b3...) says in "written"
that it is the writer's third draft with 4 narrow cases; it is the fifth draft without FH-OPEN, with 3 narrow cases
(planner, 11/30 23:4x: option (가), fix that one field by script, leave author_note and every case as they are). The
numbers in the new "written" are counted from the file (big.assemble27.casebook_v23_facts), and the field ends by
saying it was corrected at assembly, so it does not read as the writer's words. Writes the fixed file, a copy of the
source (for the record and the tests) and a field-by-field record; prints counts only.

    python big/fix_v23_written27.py --source ../02_검증/사례집_v2_3/넘길묶음/caselib_v2_3.json \
        --out submission_v1t/caselib_v2_3.json --source-copy submission_v1t/caselib_v2_3.source.json \
        --record submission_v1t/caselib_v2_3.written_fix.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SOURCE_SHA256 = "1e99b6b3f0c9dee9ab95baa9d1634a70afccce0a2a4fef1afcdf21a0f67a3716"
FIXED_BY = "이 written 칸은 조립 단계에서 사실에 맞게 고쳤다"


def dump(data):
    """The source file's own layout (it round-trips byte for byte with this)."""
    return (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def written(facts, narrow_ids):
    return (f"2026-11-30 (v2.3: 작성자의 다섯째 판에서 FH-OPEN을 뺀 판. v2 outcome_clean 판 c06f1d83 위에 사례 없는 항목을 "
            f"덮는 새 사례 {facts['at_end']}건, 넓은 사례(FH-EDGE, ST-FLOOR) 바로 앞의 좁은 사례 {facts['narrow']}건"
            f"({', '.join(narrow_ids)}), 결과 문장 {facts['outcome_rewritten']}건 고침(그중 EL-OVER는 바탕에서 비어 있던 칸을 "
            f"새로 채움), EL-OVER 조문·예방수칙 고침. "
            f"{FIXED_BY})")


def fix(source_bytes):
    """(fixed bytes, record). Raises ValueError unless the source is session B's file."""
    from big import assemble27
    if hashlib.sha256(source_bytes).hexdigest() != SOURCE_SHA256:
        raise ValueError("the source is not session B's caselib_v2_3.json (sha256 1e99b6b3...)")
    data = json.loads(source_bytes)
    if dump(data) != source_bytes:
        raise ValueError("the source does not round-trip in its own layout")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "caselib_v2_3.json"
        path.write_bytes(source_bytes)
        facts = assemble27.casebook_v23_facts(path, check_written=False)
    order = [c["id"] for c in data["cases"]]
    narrow = sorted(assemble27.V23_NARROW, key=order.index)
    new = dict(data)
    new["written"] = written(facts, narrow)
    fixed = dump(new)
    after = json.loads(fixed)
    fields = {key: ("changed" if after.get(key) != data.get(key) else "same") for key in sorted(set(data) | set(after))}
    old_lines, new_lines = source_bytes.split(b"\n"), fixed.split(b"\n")
    record = {
        "source": {"path": "02_검증/사례집_v2_3/넘길묶음/caselib_v2_3.json", "sha256": SOURCE_SHA256},
        "fixed": {"path": "submission_v1t/caselib_v2_3.json", "sha256": hashlib.sha256(fixed).hexdigest()},
        "script": "big/fix_v23_written27.py",
        "fields": fields,
        "cases_identical": after["cases"] == data["cases"],
        "lines": {"source": len(old_lines), "fixed": len(new_lines),
                  "differing": sum(1 for a, b in zip(old_lines, new_lines) if a != b)},
        "written": {"before": data["written"], "after": new["written"]},
        "counts_from_the_file": {k: facts[k] for k in ("at_end", "narrow", "outcome_rewritten", "prevention_rewritten")},
    }
    if [k for k, v in fields.items() if v == "changed"] != ["written"] or not record["cases_identical"] \
            or record["lines"]["differing"] != 1 or len(old_lines) != len(new_lines):
        raise ValueError(f"more than the written field changed: {record['fields']}, lines {record['lines']}")
    return fixed, record


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source-copy", type=Path, required=True)
    p.add_argument("--record", type=Path, required=True)
    a = p.parse_args(argv)
    source = a.source.read_bytes()
    fixed, record = fix(source)
    a.source_copy.write_bytes(source)
    a.out.write_bytes(fixed)
    a.record.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"source": SOURCE_SHA256[:12], "fixed": record["fixed"]["sha256"], "fields": record["fields"],
                      "cases_identical": record["cases_identical"], "lines": record["lines"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
