"""Casebook for text mode caselib2_outcome with outcome sentences of the clean lineage only (planner's option (라),
11/30 night, tightened after an independent review): casebook v2 unchanged (cases, match, prevention, articles,
outcome_proposal, ids, order) plus an "outcome" field per case taken from the cleanroom file
(02_검증/토큰개선_20261130/cleanroom/outcomes_cleanroom.json "sentence": rewritten from v2's outcome_proposal under an
isolation brief that forbade the KOSHA white papers, casebook v3, the knowledge cards, outc27/, 통합/ and the web),
except the ids the casebook v2.2 candidate left without an outcome on purpose (EL-OVER: its cleanroom refuter said
not to ship it as is). v2.2's own two edits (FE-FIRE, SL-SOIL) are not used: that session read verifier verdicts that
quote casebook v3 wording, so they are the one weak spot of the lineage (review of 2607a03).

The earlier outcome casebook (submission_v1t/caselib_v2_outcome.json, sha256 22450102...) is not used: its sentences
were first written with a white-paper-derived file open (token audit records), and the team has not yet declared the
white papers as external data. Prints counts only, never a sentence.

    python big/make_outcome_casebook27.py --v2 submission_v1t/caselib_v2.json \
        --v22 ../02_검증/토큰개선_20261130/casebook_v22/사례집_v2_2.json \
        --cleanroom ../02_검증/토큰개선_20261130/cleanroom/outcomes_cleanroom.json \
        --out submission_v1t/caselib_v2_outcome_clean.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

RULE_ADD = (" text_mode caselib2_outcome에서는 고른 사례의 outcome을, 판단 근거에 결과 단서가 없고 문장 끝으로 끝나며 붙인 뒤 "
            "240자 이하일 때 판단 근거 뒤에 덧붙인다. kw_config의 outcome_min_prob가 0보다 크면 그 사진의 머리줄 P(Y)가 그 값 "
            "이상인 항목에만 붙인다(27B 제출물은 0.5). text_mode caselib2는 outcome을 읽지 않는다.")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cleanroom_outcomes(data):
    """{case id: sentence} of outcomes_cleanroom.json (its "cases" list or mapping)."""
    cases = data.get("cases")
    out = {}
    if isinstance(cases, dict):
        items = cases.items()
    else:
        items = ((c.get("id"), c) for c in cases or [])
    for cid, c in items:
        text = c if isinstance(c, str) else (c.get("outcome") or c.get("sentence") or c.get("text") or c.get("revised"))
        if isinstance(cid, str) and isinstance(text, str) and text.strip():
            out[cid] = text
    return out


def build(v2, v22, cleanroom):
    """(new casebook, {case id: source}) where source is "v2.2", "v2.2:none", "cleanroom" or "none"."""
    new = json.loads(json.dumps(v2))
    v22_by_id = {c["id"]: c for c in v22["cases"]}
    clean = cleanroom_outcomes(cleanroom)
    sources = {}
    for case in new["cases"]:
        cid = case["id"]
        if case.get("action") == "keep":
            sources[cid] = "none"
            continue
        v22_case = v22_by_id.get(cid)
        if v22_case is not None and not (isinstance(v22_case.get("outcome"), str) and v22_case["outcome"].strip()):
            sources[cid] = "v2.2:none"            # left out on purpose by the v2.2 candidate (EL-OVER)
        elif cid in clean:
            case["outcome"] = clean[cid]
            sources[cid] = "cleanroom"
        else:
            sources[cid] = "none"
    return new, sources


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--v2", type=Path, required=True)
    p.add_argument("--v22", type=Path, required=True)
    p.add_argument("--cleanroom", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    v2, v22, clean = (json.loads(x.read_text(encoding="utf-8")) for x in (a.v2, a.v22, a.cleanroom))
    new, sources = build(v2, v22, clean)
    counts = {}
    for s in sources.values():
        counts[s] = counts.get(s, 0) + 1
    new["written"] = "2026-11-30 (v2 2026-11-29 + outcome from the cleanroom rewrite)"
    new["author_note"] = (v2["author_note"] + " 결과 구절(outcome)은 생성형 AI(Anthropic Claude Opus, Claude Code)가 썼다. "
                          "사례집 v2의 outcome_proposal을, 사고백서·사례집 v3·지식카드 파일과 웹을 쓰지 못하게 한 조건에서 "
                          "고친 판(02_검증/토큰개선_20261130/cleanroom/outcomes_cleanroom.json)의 문장을 그대로 썼고, 사례집 v2.2 "
                          "후보 작업이 일부러 뺀 사례(EL-OVER)는 비웠다. 고르는 말, 예방수칙, 조문은 v2 그대로다.")
    new["rule"] = v2["rule"] + RULE_ADD
    a.out.write_text(json.dumps(new, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {"counts": dict(sorted(counts.items())), "with_outcome": sum(1 for c in new["cases"] if c.get("outcome")),
              "cases": len(new["cases"]), "out_sha256": sha256(a.out),
              "inputs": {"v2": sha256(a.v2), "v22": sha256(a.v22), "cleanroom": sha256(a.cleanroom)},
              "sources": dict(sorted(sources.items()))}
    print(json.dumps({k: report[k] for k in ("counts", "with_outcome", "cases", "out_sha256")}))
    a.out.with_suffix(".sources.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
