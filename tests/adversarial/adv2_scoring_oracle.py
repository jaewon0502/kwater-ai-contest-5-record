"""Independent oracle for the leaderboard formula, written from the rule text only (not from kw/scoring.py).

Rule (00_원자료/대회규정_원문.md, 리더보드 점수): Macro F1 x 70. Per code, over all photos,
F1 = 2TP / (2TP + FP + FN); average only the codes that appear in truth or in a prediction.
Line validity follows kit_local/kit/check_output.py (re-implemented here, not imported from kw.kitcheck):
broken / oversized / unknown-id lines are void, an id with two or more lines is void, a schema or
risk-table error voids the photo, a photo without a usable line is "no prediction".

Dev-only verifier helper. Used by tests/adversarial/test_adv2_scoring_diff.py.
"""

import json
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "kit_local" / "kit" / "prediction.schema.json").read_text(encoding="utf-8"))
VALIDATOR = Draft202012Validator(SCHEMA)
CODES = SCHEMA["properties"]["hazards"]["propertyNames"]["enum"]
MAJOR8 = [c for c in CODES if c not in ("confined_space", "drowning_inundation", "thermal_weather")]
MIB = 1024 ** 2
BANDS = [(3, "매우낮음"), (6, "낮음"), (8, "보통"), (12, "약간높음"), (15, "높음"), (20, "매우높음")]


def _no_dup(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("dup key")
        out[k] = v
    return out


def _risk_ok(obj):
    for h in obj["hazards"].values():
        r = h["risk_level"]
        p = r["likelihood"]["score"] * r["severity"]["score"]
        if r["risk"]["score"] != p:
            return False
        if r["risk"]["grade"] != next(g for top, g in BANDS if p <= top):
            return False
    return True


def lines_of(raw):
    """Kit line splitting for one file's bytes (BOM stripped once, split on LF, trailing CRs dropped)."""
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    return [ln.rstrip(b"\r") for ln in raw.split(b"\n")]


def valid_predictions(ids, raw_lines):
    """Return {image_id: obj} for the usable lines, kit rules, over an already split list of byte lines."""
    wanted = set(ids)
    by_id = {}
    for line in raw_lines:
        if not line.strip():
            continue
        try:
            obj = json.loads(line.decode("utf-8"), object_pairs_hook=_no_dup)
        except (ValueError, RecursionError):
            continue
        if obj is None:
            continue
        iid = obj.get("image_id") if isinstance(obj, dict) else None
        try:
            if iid not in wanted:
                continue
        except TypeError:
            continue
        by_id.setdefault(iid, []).append(None if len(line) > MIB else obj)
    out = {}
    for iid in sorted(set(ids)):
        got = by_id.get(iid) or []
        if len(got) != 1 or got[0] is None:
            continue
        obj = got[0]
        if any(True for _ in VALIDATOR.iter_errors(obj)):
            continue
        if not _risk_ok(obj):
            continue
        out[iid] = obj
    return out


def truth_codes(truth_path):
    out = {}
    for line in Path(truth_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = json.loads(line)
            out[o["image_id"]] = o
    return out


def macro(truth, pred, ids, codes):
    """truth/pred: {id: set(codes)}. Returns (macro_f1, per_code, used_codes)."""
    per = {}
    for c in codes:
        tp = sum(1 for i in ids if c in truth.get(i, ()) and c in pred.get(i, ()))
        fp = sum(1 for i in ids if c not in truth.get(i, ()) and c in pred.get(i, ()))
        fn = sum(1 for i in ids if c in truth.get(i, ()) and c not in pred.get(i, ()))
        per[c] = (tp, fp, fn)
    used = [c for c in codes if sum(per[c]) > 0]
    if not used:
        return None, per, used
    f1s = [2 * per[c][0] / (2 * per[c][0] + per[c][1] + per[c][2]) for c in used]
    return sum(f1s) / len(used), per, used


def score(pred_raws, truth_path, manifest_ids=None):
    """pred_raws: list of bytes (one per file). Lines of all files are pooled, then judged once."""
    truth_objs = truth_codes(truth_path)
    ids = list(manifest_ids) if manifest_ids is not None else list(truth_objs)
    pooled = []
    for raw in pred_raws:
        pooled.extend(lines_of(raw))
    valid = valid_predictions(ids, pooled)
    t = {i: set(truth_objs[i]["hazards"]) for i in ids if i in truth_objs}
    p = {i: set(o["hazards"]) for i, o in valid.items()}
    rule, per, used = macro(t, p, ids, CODES)
    maj, per8, used8 = macro(t, p, ids, MAJOR8)
    lik_ex = lik_w1 = sev_ex = sev_w1 = n = 0
    for i in sorted(valid):
        for c in sorted(t.get(i, set()) & p.get(i, set())):
            tr = truth_objs[i]["hazards"][c]["risk_level"]
            pr = valid[i]["hazards"][c]["risk_level"]
            dl = abs(tr["likelihood"]["score"] - pr["likelihood"]["score"])
            ds = abs(tr["severity"]["score"] - pr["severity"]["score"])
            n += 1
            lik_ex += dl == 0
            lik_w1 += dl <= 1
            sev_ex += ds == 0
            sev_w1 += ds <= 1
    return {
        "rule_macro_f1": rule,
        "rule_score": None if rule is None else rule * 70,
        "rule_codes": used,
        "major8_macro_f1": maj,
        "major8_score": None if maj is None else maj * 70,
        "major8_codes": used8,
        "per_code": per,
        "n_valid": len(valid),
        "risk": {"n": n, "lik_ex": lik_ex, "lik_w1": lik_w1, "sev_ex": sev_ex, "sev_w1": sev_w1},
        "valid_ids": sorted(valid),
    }
