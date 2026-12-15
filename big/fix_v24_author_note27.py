"""Casebook v2.4 as shipped: session B's file with one sentence of its author_note (and nothing else) made true.

The file session B handed over (02_검증/사례집_v2_4/넘길묶음/caselib_v2_4.json, sha256 88a10f55...) says in author_note
that the writer based the choice of articles and the sentences only on the laws.jsonl text and general safety
knowledge. The writer's instruction (02_검증/사례집_v2_4/작성_지시문.md, the planner's) told it to choose articles
by the labels' citation counts, and the tallies it read hold counts taken from the training labels and from the
27B 3-fold outputs (집계_출처.json, 집계_길이.json, 집계_몰림.json, 집계_no_case.json). Planner, 12/01 00:4x:
option (나), fix that one sentence by script, leave the cases and every other field as they are. Writes the fixed
file, a copy of the source and a field-by-field record; prints counts only.

    python big/fix_v24_author_note27.py --source ../02_검증/사례집_v2_4/넘길묶음/caselib_v2_4.json \
        --out submission_v1t/caselib_v2_4.json --source-copy submission_v1t/caselib_v2_4.source.json \
        --record submission_v1t/caselib_v2_4.author_note_fix.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

SOURCE_SHA256 = "88a10f559a700e75a00f4b69130b1af61ba10f55243c962f8da42384f7ba8895"
OLD = "조문을 고르고 문장을 쓸 때 근거로 삼은 것은 laws.jsonl의 조문 본문과 일반적인 안전 상식뿐이다."
FIXED_BY = "이 문장들은 조립 단계에서 사실에 맞게 고쳤다"
NEW = ("문장을 쓸 때 근거로 삼은 것은 laws.jsonl의 조문 본문과 일반적인 안전 상식이다. 어떤 조문을 인용할지와 어느 장면을 "
       "나눌지를 정할 때는 학습 라벨에서 센 근거 조문 번호와 개수(사례별 상위 조문, 일치율)와 27B 3 fold 검증 기록의 판단 근거에서 "
       "센 낱말과 개수를 참고했고, 라벨 예방수칙의 길이·문장 수 분포도 봤다. 라벨 문장과 사진은 보지 않았다. "
       f"({FIXED_BY}.)")


def dump(data):
    """The source file's own layout (it round-trips byte for byte with this)."""
    return (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def fix(source_bytes):
    """(fixed bytes, record). Raises ValueError unless the source is session B's file and only the sentence changes."""
    if hashlib.sha256(source_bytes).hexdigest() != SOURCE_SHA256:
        raise ValueError("the source is not session B's caselib_v2_4.json (sha256 88a10f55...)")
    data = json.loads(source_bytes)
    if dump(data) != source_bytes:
        raise ValueError("the source does not round-trip in its own layout")
    note = data["author_note"]
    if note.count(OLD) != 1:
        raise ValueError("the author_note does not hold the sentence to fix exactly once")
    new = dict(data)
    new["author_note"] = note.replace(OLD, NEW)
    fixed = dump(new)
    after = json.loads(fixed)
    fields = {key: ("changed" if after.get(key) != data.get(key) else "same") for key in sorted(set(data) | set(after))}
    old_lines, new_lines = source_bytes.split(b"\n"), fixed.split(b"\n")
    record = {
        "source": {"path": "02_검증/사례집_v2_4/넘길묶음/caselib_v2_4.json", "sha256": SOURCE_SHA256},
        "fixed": {"path": "submission_v1t/caselib_v2_4.json", "sha256": hashlib.sha256(fixed).hexdigest()},
        "script": "big/fix_v24_author_note27.py",
        "fields": fields,
        "cases_identical": after["cases"] == data["cases"],
        "author_note_rest_identical": after["author_note"].replace(NEW, OLD) == data["author_note"],
        "lines": {"source": len(old_lines), "fixed": len(new_lines),
                  "differing": sum(1 for a, b in zip(old_lines, new_lines) if a != b)},
        "sentence": {"before": OLD, "after": NEW},
    }
    if [k for k, v in fields.items() if v == "changed"] != ["author_note"] or not record["cases_identical"] \
            or not record["author_note_rest_identical"] or record["lines"]["differing"] != 1 \
            or len(old_lines) != len(new_lines):
        raise ValueError(f"more than the one sentence changed: {record['fields']}, lines {record['lines']}")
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
                      "cases_identical": record["cases_identical"],
                      "author_note_rest_identical": record["author_note_rest_identical"], "lines": record["lines"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
