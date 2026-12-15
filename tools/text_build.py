"""Training rows of the text pass (LoRA_text) from session B's bundle: 03_계획/다음학습_설계/학습입력_형식.md section 4.

    python tools/text_build.py --bundle teacher_bundle --oof-codes oof_codes.json --refs refs.jsonl --out DIR \
        [--folds-file splits/folds_v1_k3_seed42.json] [--holdout-fold 0]

Inputs (read only):
  BUNDLE/text_candidates.jsonl  {"cand_id", "sample_id", "image_id", "code", "source", "evidence", "prevention", ...}
                                source is "teacher:<id>", "b0_short" or "bad_planted"
  BUNDLE/judge_scores.jsonl     {"cand_id", "judge", "swap", "scores": {"evidence": 0..3, "prevention": 0..3}}
  BUNDLE/judge_gate.json        {"swap_consistency", "planted_wrong_lower_rate", "pass": true | false}
  --oof-codes                   {sample_id: [codes the model chose out of fold]} (made elsewhere)
  --refs                        one {"sample_id", "code", "citation", "law_text", "requirement"} per line
                                (the runtime's first law article and caselib2 requirement; requirement may be empty)

Rules (fixed before any candidate is seen; RULES is written into the summary):
* photos of the holdout fold (--folds-file "fold_of" == --holdout-fold, default 0) are left out of both outputs;
* only (sample_id, code) pairs whose code is in that photo's OOF codes are used;
* a candidate whose evidence / prevention fails cls_v2_format.text_pass_answer (caps, control characters) is dropped;
* mean of a candidate = mean over its judges of (that judge's mean over its records of evidence and prevention);
  decisions use exact fractions of the scores as written (2.9 is 29/10), so 2.85 means 57/20;
* SFT target of a pair: the teacher:* candidate with the highest mean >= 2.85 (ties: smaller cand_id); when the gate
  failed, the teacher:* candidate with the highest mean, no threshold. No target, no SFT row;
* DPO (gate passed only): chosen = teacher:* candidates with mean >= 2.85 (mean descending, then cand_id);
  rejected = b0_short candidates first (cand_id order), then every other candidate with mean <= 2.0 (mean ascending,
  then cand_id); pairs = zip(chosen[:2], rejected[:2]), always within one (sample_id, code).
  b0_short and bad_planted are never a target or chosen (section 4 names b0_short as rejected; planted answers are
  wrong on purpose), so no candidate is ever both chosen and rejected.

Outputs: OUT/sft.jsonl, OUT/dpo.jsonl (empty when the gate failed) and OUT/text_build_summary.json (counts, rules,
holdout, gate, input and output sha256). Any inconsistency between the inputs (unknown cand_id, a photo missing from
the folds file, a score out of range, a missing ref) stops the build before anything is written. Counts only are
printed, never a sentence. Standard library only (no torch). Dev-only (not shipped).
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw import cls_v2_format as fmt  # noqa: E402

CANDIDATES, SCORES, GATE = "text_candidates.jsonl", "judge_scores.jsonl", "judge_gate.json"
SFT_FILE, DPO_FILE, SUMMARY_FILE = "sft.jsonl", "dpo.jsonl", "text_build_summary.json"
DEFAULT_FOLDS = REPO / "splits" / "folds_v1_k3_seed42.json"
CHOSEN_MIN = Fraction(285, 100)
REJECTED_MAX = Fraction(2)
MAX_PAIRS = 2
SCORE_FIELDS = ("evidence", "prevention")
TEACHER, SHORT, PLANTED = "teacher:", "b0_short", "bad_planted"
CANDIDATE_KEYS = ("cand_id", "sample_id", "code", "source", "evidence", "prevention")
RULES = {
    "holdout": "photos whose fold equals the holdout fold are excluded from sft and dpo",
    "scope": "only (sample_id, code) pairs whose code is in the photo's OOF codes",
    "caps": "evidence / prevention must pass cls_v2_format.text_pass_answer; a failing candidate is dropped",
    "mean": "mean over judges of each judge's mean over its records of evidence and prevention (0..3, exact fractions)",
    "sft_gate_pass": "teacher:* candidate with the highest mean, mean >= 2.85; ties: smaller cand_id",
    "sft_gate_fail": "teacher:* candidate with the highest mean, no threshold; ties: smaller cand_id",
    "dpo": ("gate pass only; chosen = teacher:* with mean >= 2.85 (desc mean, cand_id); rejected = b0_short (cand_id) "
            "then other candidates with mean <= 2.0 (asc mean, cand_id); pairs = zip(chosen[:2], rejected[:2]) "
            "within one (sample_id, code)"),
}


class BuildError(ValueError):
    """The inputs do not fit together; nothing is written."""


# ----------------------------------------------------------------------------- reading

def read_jsonl(path):
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError as exc:
                raise BuildError(f"{path}:{number}: JSON 이 아닙니다 ({exc})") from None
    return rows


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise BuildError(f"{path}: JSON 이 아닙니다 ({exc})") from None


def load_fold_of(path):
    data = read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("fold_of"), dict):
        raise BuildError(f"{path}: \"fold_of\" 가 없습니다")
    return {sid: int(fold) for sid, fold in data["fold_of"].items()}


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _cid_key(cand_id):
    """Order of cand_ids: integers by value, then strings."""
    if isinstance(cand_id, int) and not isinstance(cand_id, bool):
        return (0, cand_id, "")
    return (1, 0, str(cand_id))


# ----------------------------------------------------------------------------- checks

def check_gate(gate):
    if not isinstance(gate, dict) or not isinstance(gate.get("pass"), bool):
        raise BuildError("judge_gate.json 에 참/거짓 \"pass\" 가 없습니다")


def check_oof_codes(oof_codes):
    if not isinstance(oof_codes, dict) or not all(
            isinstance(sid, str) and isinstance(codes, list) and all(isinstance(c, str) for c in codes)
            for sid, codes in oof_codes.items()):
        raise BuildError("OOF 코드 파일은 {sample_id: [코드, ...]} 여야 합니다")


def index_refs(refs):
    """{(sample_id, code): ref}; BuildError on a malformed or repeated line."""
    out = {}
    for number, ref in enumerate(refs, 1):
        if (not isinstance(ref, dict) or not isinstance(ref.get("sample_id"), str) or not isinstance(ref.get("code"), str)
                or not isinstance(ref.get("citation"), str) or not isinstance(ref.get("law_text"), str)
                or not isinstance(ref.get("requirement") or "", str)):
            raise BuildError(f"refs {number}번째 줄: sample_id, code, citation, law_text (문자열), requirement 가 필요합니다")
        key = (ref["sample_id"], ref["code"])
        if key in out:
            raise BuildError(f"refs 에 {key} 가 두 번 있습니다")
        out[key] = ref
    return out


def check_candidates(candidates, fold_of):
    seen = set()
    for number, cand in enumerate(candidates, 1):
        if not isinstance(cand, dict) or any(k not in cand for k in CANDIDATE_KEYS):
            raise BuildError(f"text_candidates {number}번째 줄: {CANDIDATE_KEYS} 가 모두 있어야 합니다")
        cid = cand["cand_id"]
        if not isinstance(cid, (str, int)) or isinstance(cid, bool) or cid in seen:
            raise BuildError(f"text_candidates {number}번째 줄: cand_id {cid!r} 가 문자열·정수가 아니거나 겹칩니다")
        seen.add(cid)
        if cand["sample_id"] not in fold_of:
            raise BuildError(f"cand_id {cid!r}: sample_id {cand['sample_id']!r} 가 fold 파일에 없습니다")
        source = cand["source"]
        if not (isinstance(source, str) and (source.startswith(TEACHER) or source in (SHORT, PLANTED))):
            raise BuildError(f"cand_id {cid!r}: source {source!r} 는 teacher:<id>, {SHORT}, {PLANTED} 중 하나여야 합니다")


def candidate_means(candidates, scores):
    """({cand_id: Fraction mean}, sorted judge ids). Candidates without any score record have no mean."""
    known = {c["cand_id"] for c in candidates}
    values = {}
    for number, record in enumerate(scores, 1):
        cid, judge, given = record.get("cand_id"), record.get("judge"), record.get("scores")
        if cid not in known:
            raise BuildError(f"judge_scores {number}번째 줄: 후보에 없는 cand_id {cid!r}")
        if not isinstance(judge, str) or not judge or not isinstance(given, dict):
            raise BuildError(f"judge_scores {number}번째 줄: judge 나 scores 가 없습니다")
        for field in SCORE_FIELDS:
            v = given.get(field)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 3:
                raise BuildError(f"judge_scores {number}번째 줄: scores.{field} {v!r} 가 0..3 의 수가 아닙니다")
            # a float score counts as the decimal it prints as (2.9 is 29/10), so 2.9 and 2.8 average to 2.85
            values.setdefault(cid, {}).setdefault(judge, []).append(Fraction(v) if isinstance(v, int) else Fraction(repr(v)))
    means = {}
    for cid, per_judge in values.items():
        judge_means = [sum(v) / len(v) for v in per_judge.values()]
        means[cid] = sum(judge_means) / len(judge_means)
    judges = sorted({judge for per_judge in values.values() for judge in per_judge})
    return means, judges


def cap_problem(cand):
    """None when evidence and prevention make a valid text-pass answer, else the first failing field."""
    for field in ("evidence", "prevention"):
        if not isinstance(cand[field], str):
            return field
    try:
        fmt.text_pass_answer(cand["evidence"], cand["prevention"])
    except ValueError as exc:
        return str(exc).split(":", 1)[0]
    return None


# ----------------------------------------------------------------------------- rules

def sft_target(cands, means, gate_pass):
    """The SFT target among one pair's candidates, or None."""
    pool = [c for c in cands if c["source"].startswith(TEACHER) and c["cand_id"] in means
            and (not gate_pass or means[c["cand_id"]] >= CHOSEN_MIN)]
    return min(pool, key=lambda c: (-means[c["cand_id"]], _cid_key(c["cand_id"]))) if pool else None


def dpo_pairs(cands, means):
    """[(chosen, rejected)] of one pair's candidates (at most MAX_PAIRS)."""
    chosen = sorted((c for c in cands if c["source"].startswith(TEACHER) and c["cand_id"] in means
                     and means[c["cand_id"]] >= CHOSEN_MIN),
                    key=lambda c: (-means[c["cand_id"]], _cid_key(c["cand_id"])))
    short = sorted((c for c in cands if c["source"] == SHORT), key=lambda c: _cid_key(c["cand_id"]))
    low = sorted((c for c in cands if c["source"] != SHORT and c["cand_id"] in means
                  and means[c["cand_id"]] <= REJECTED_MAX),
                 key=lambda c: (means[c["cand_id"]], _cid_key(c["cand_id"])))
    rejected = short + low
    return list(zip(chosen[:MAX_PAIRS], rejected[:MAX_PAIRS]))


def _side(cand):
    return {"evidence": cand["evidence"], "prevention": cand["prevention"], "cand_id": cand["cand_id"]}


def build(candidates, scores, gate, oof_codes, refs, fold_of, holdout_fold):
    """(sft rows, dpo rows, summary). BuildError when the inputs do not fit together."""
    check_gate(gate)
    check_oof_codes(oof_codes)
    ref_of = index_refs(refs)
    check_candidates(candidates, fold_of)
    means, judges = candidate_means(candidates, scores)
    gate_pass = gate["pass"]
    held = {sid for sid, fold in fold_of.items() if fold == holdout_fold}
    held_photos, dropped, counts = set(), Counter(), Counter()
    groups = {}
    for cand in candidates:
        sid, code = cand["sample_id"], cand["code"]
        if sid in held:
            held_photos.add(sid)
            counts["holdout_candidates"] += 1
            continue
        if code not in oof_codes.get(sid, ()):
            counts["candidates_outside_oof_codes"] += 1
            continue
        problem = cap_problem(cand)
        if problem is not None:
            dropped[problem] += 1
            continue
        if cand["cand_id"] not in means:
            counts["candidates_unscored"] += 1
        groups.setdefault((sid, code), []).append(cand)

    sft, dpo, missing_refs = [], [], []
    sft_sources, rejected_sources = Counter(), Counter()
    for key in sorted(groups):
        cands = groups[key]
        target = sft_target(cands, means, gate_pass)
        pairs = dpo_pairs(cands, means) if gate_pass else []
        if target is None:
            counts["keys_without_sft_target"] += 1
        if gate_pass and not pairs:
            counts["keys_without_dpo_pair"] += 1
        if target is None and not pairs:
            continue
        ref = ref_of.get(key)
        if ref is None:
            missing_refs.append(key)
            continue
        base = {"sample_id": key[0], "code": key[1], "citation": ref["citation"], "law_text": ref["law_text"],
                "requirement": ref.get("requirement") or ""}
        try:
            fmt.text_pass_user_text(key[1], base["citation"], base["law_text"], base["requirement"])
        except ValueError as exc:
            raise BuildError(f"{key}: 사용자 글을 만들 수 없습니다 ({exc})") from None
        if target is not None:
            sft.append(dict(base, evidence=target["evidence"], prevention=target["prevention"], cand_id=target["cand_id"]))
            sft_sources[target["source"]] += 1
        for chosen, rejected in pairs:
            dpo.append(dict(base, chosen=_side(chosen), rejected=_side(rejected)))
            rejected_sources[SHORT if rejected["source"] == SHORT else PLANTED if rejected["source"] == PLANTED
                             else "teacher"] += 1
    if missing_refs:
        raise BuildError(f"refs 에 없는 (sample_id, code) {len(missing_refs)}개 (예: {missing_refs[0]})")
    oof_keys = {(sid, code) for sid, codes in oof_codes.items() if sid not in held for code in codes}
    summary = {
        "format_version": fmt.FORMAT_VERSION,
        "gate": gate,
        "dpo_built": gate_pass,
        "rules": RULES,
        "thresholds": {"chosen_min": str(CHOSEN_MIN), "rejected_max": str(REJECTED_MAX), "max_pairs": MAX_PAIRS},
        "holdout": {"fold": holdout_fold, "photos_in_fold": len(held), "photos_excluded": len(held_photos),
                    "candidates_excluded": counts["holdout_candidates"]},
        "counts": {
            "candidates": len(candidates), "score_records": len(scores), "judges": judges,
            "candidates_outside_oof_codes": counts["candidates_outside_oof_codes"],
            "dropped_caps": dict(sorted(dropped.items())), "candidates_unscored": counts["candidates_unscored"],
            "keys": len(groups), "oof_keys_without_candidates": len(oof_keys - set(groups)),
            "sft_rows": len(sft), "sft_target_sources": dict(sorted(sft_sources.items())),
            "keys_without_sft_target": counts["keys_without_sft_target"],
            "dpo_rows": len(dpo), "dpo_keys": len({(r["sample_id"], r["code"]) for r in dpo}),
            "dpo_rejected_sources": dict(sorted(rejected_sources.items())),
            "keys_without_dpo_pair": counts["keys_without_dpo_pair"],
            "sft_photos": len({r["sample_id"] for r in sft}), "dpo_photos": len({r["sample_id"] for r in dpo}),
        },
    }
    return sft, dpo, summary


# ----------------------------------------------------------------------------- files

def _write(path, text):
    partial = path.with_name("." + path.name + ".tmp")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def _jsonl_text(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def run(bundle, oof_codes_path, refs_path, out, folds_file=DEFAULT_FOLDS, holdout_fold=0):
    """Read the inputs, build, write the three outputs. Returns the summary."""
    bundle, out = Path(bundle), Path(out)
    inputs = {"candidates": bundle / CANDIDATES, "scores": bundle / SCORES, "gate": bundle / GATE,
              "oof_codes": Path(oof_codes_path), "refs": Path(refs_path), "folds": Path(folds_file)}
    missing = [str(p) for p in inputs.values() if not p.is_file()]
    if missing:
        raise BuildError(f"입력 파일이 없습니다: {missing}")
    sft, dpo, summary = build(read_jsonl(inputs["candidates"]), read_jsonl(inputs["scores"]), read_json(inputs["gate"]),
                              read_json(inputs["oof_codes"]), read_jsonl(inputs["refs"]),
                              load_fold_of(inputs["folds"]), holdout_fold)
    summary["holdout"]["folds_file"] = inputs["folds"].name
    summary["inputs"] = {name: {"file": path.name, "sha256": _sha256_file(path)} for name, path in inputs.items()}
    out.mkdir(parents=True, exist_ok=True)
    texts = {SFT_FILE: _jsonl_text(sft), DPO_FILE: _jsonl_text(dpo)}
    summary["outputs"] = {name: {"lines": text.count("\n"), "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
                          for name, text in texts.items()}
    for name, text in texts.items():
        _write(out / name, text)
    _write(out / SUMMARY_FILE, json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description="문장 패스(LoRA_text) 학습 행 만들기: sft.jsonl, dpo.jsonl")
    p.add_argument("--bundle", type=Path, required=True, help=f"{CANDIDATES}, {SCORES}, {GATE} 가 있는 폴더")
    p.add_argument("--oof-codes", type=Path, required=True, help="{sample_id: [OOF 에서 모델이 고른 코드]} JSON")
    p.add_argument("--refs", type=Path, required=True, help="sample_id, code, citation, law_text, requirement JSONL")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--folds-file", type=Path, default=DEFAULT_FOLDS)
    p.add_argument("--holdout-fold", type=int, default=0)
    args = p.parse_args(argv)
    try:
        summary = run(args.bundle, args.oof_codes, args.refs, args.out, args.folds_file, args.holdout_fold)
    except BuildError as exc:
        raise SystemExit(f"중단: {exc}") from None
    c, h = summary["counts"], summary["holdout"]
    print(f"게이트 pass={summary['gate']['pass']} · 홀드아웃 fold {h['fold']} 사진 {h['photos_excluded']}장 제외 "
          f"(후보 {h['candidates_excluded']}개) · OOF 밖 후보 {c['candidates_outside_oof_codes']}개 · "
          f"길이·문자 위반으로 버린 후보 {sum(c['dropped_caps'].values())}개 {c['dropped_caps']}")
    print(f"SFT {c['sft_rows']}행 (사진 {c['sft_photos']}장) · DPO {c['dpo_rows']}행 (사진 {c['dpo_photos']}장, "
          f"rejected 출처 {c['dpo_rejected_sources']}) · 요약 {Path(args.out) / SUMMARY_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
