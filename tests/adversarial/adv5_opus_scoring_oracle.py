"""Independent reference scorer for the 70-point part, written from the rule text alone.

Rule (대회규정_원문.md, 리더보드 점수): Macro F1 x 70. Per code, over all photos,
F1 = 2TP/(2TP+FP+FN); only codes that appear in truth or prediction are averaged.

Validity is NOT re-implemented and NOT taken from kw.kitcheck: the organiser's own
kit_local/kit/check_output.py is executed unchanged (exec of its source) and its final loop is
replayed on its own globals (lines_by_id, validator, risk_problem) to get WHICH ids are valid.

Multi-file pooling follows the semantics kw/scoring.py documents in its docstring (each file is one
server run; E06 files of the kinds "not UTF-8" / "kit dies before the count" add no lines; every
other file loses one leading BOM; the pool is judged once against the scored ids).

    .venv/bin/python tests/adversarial/adv5_opus_scoring_oracle.py PRED.jsonl --truth T.jsonl
"""

import contextlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KIT_SCRIPT = REPO / "kit_local" / "kit" / "check_output.py"

# Typed from the rule text (출력 형식 > 위험 유형 코드), not imported from kw.rt.codes.
CODES = ("fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting", "electrical_energy",
         "drowning_inundation", "fire_explosion", "confined_space", "chemical_exposure",
         "thermal_weather", "other")
RARE = ("confined_space", "drowning_inundation", "thermal_weather")
BOM = b"\xef\xbb\xbf"

_SRC = None


def _kit_source():
    global _SRC
    if _SRC is None:
        _SRC = compile(KIT_SCRIPT.read_text(encoding="utf-8"), str(KIT_SCRIPT), "exec")
    return _SRC


def organiser_check(ids, raw):
    """Run the unchanged organiser script on (manifest ids, submission bytes).

    Returns dict: count (int or None when no "유효 결과" line), exit (int or None), crash (repr or None),
    valid {image_id: obj} replayed from the script's own globals.
    """
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp) / "in", Path(tmp) / "out"
        inp.mkdir()
        out.mkdir()
        (inp / "manifest.jsonl").write_text(
            "".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
        (out / "submission.jsonl").write_bytes(raw)
        ns = {"__name__": "__main__", "__file__": str(KIT_SCRIPT)}
        old_argv = sys.argv
        sys.argv = [str(KIT_SCRIPT), str(inp), str(out)]
        buf = io.StringIO()
        exit_code, crash = 0, None
        try:
            with contextlib.redirect_stdout(buf):
                exec(_kit_source(), ns)
        except SystemExit as e:
            exit_code = e.code
        except Exception as e:  # noqa: BLE001 - the organiser script dying is a result here
            exit_code, crash = None, repr(e)
        finally:
            sys.argv = old_argv
    m = re.search(r"유효 결과 (\d+)/(\d+)", buf.getvalue())
    count = int(m.group(1)) if m else None
    valid = {}
    if count is not None:
        for image_id in ns["ids"]:
            got = ns["lines_by_id"].get(image_id)
            if not got or len(got) > 1 or got[0] is None:
                continue
            obj = got[0]
            if next(iter(ns["validator"].iter_errors(obj)), None) is not None:
                continue
            if ns["risk_problem"](obj):
                continue
            valid[image_id] = obj
        assert sum(1 for i in ns["ids"] if i in valid) == count, "replay disagrees with the script count"
    return {"count": count, "exit": exit_code, "crash": crash, "valid": valid, "stdout": buf.getvalue()}


def load_truth_codes(path):
    truth = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            truth[obj["image_id"]] = obj
    return truth


def codes_of(obj):
    return set((obj.get("hazards") or {}).keys())


def f1_table(truth_sets, pred_sets, universe, codes=CODES):
    table = {}
    for c in codes:
        tp = sum(1 for i in universe if c in truth_sets[i] and c in pred_sets.get(i, ()))
        fp = sum(1 for i in universe if c not in truth_sets[i] and c in pred_sets.get(i, ()))
        fn = sum(1 for i in universe if c in truth_sets[i] and c not in pred_sets.get(i, ()))
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None
        table[c] = {"tp": tp, "fp": fp, "fn": fn, "f1": f1}
    used = [c for c in codes if table[c]["f1"] is not None]
    macro = sum(table[c]["f1"] for c in used) / len(used) if used else 0.0
    return table, used, macro


def pool(raws, truth_ids):
    """Per-file E06 + pooled bytes, following kw/scoring.py's documented multi-file semantics."""
    file_errors, parts = {}, []
    for k, raw in enumerate(raws):
        alone = organiser_check(truth_ids, raw)
        if alone["count"] is None:          # not UTF-8, or the script died before the count
            file_errors[k] = alone["crash"] or "E06 before count"
            continue
        if alone["count"] == 0:
            file_errors[k] = "no valid line"
        parts.append(raw[3:] if raw.startswith(BOM) else raw)
    # Leading empty line: the pooled check must not strip a second BOM that the file's own run keeps.
    return file_errors, b"\n" + b"\n".join(parts)


def reference_score(raws, truth, manifest_ids=None):
    """raws: list of submission bytes. truth: {image_id: truth obj}. Returns a dict of reference numbers."""
    truth_ids = list(truth)
    universe = list(dict.fromkeys(manifest_ids)) if manifest_ids is not None else truth_ids
    file_errors, pooled = pool(raws, truth_ids)
    check = organiser_check(universe, pooled)
    valid = check["valid"]
    truth_sets = {i: codes_of(truth[i]) for i in universe}
    pred_sets = {i: codes_of(valid[i]) for i in universe if i in valid}
    table, used, macro = f1_table(truth_sets, pred_sets, universe)
    t8 = {i: s - set(RARE) for i, s in truth_sets.items()}
    p8 = {i: s - set(RARE) for i, s in pred_sets.items()}
    _, used8, macro8 = f1_table(t8, p8, universe, codes=tuple(c for c in CODES if c not in RARE))
    pairs = []
    for i in universe:
        if i not in valid:
            continue
        for c in sorted(truth_sets[i] & pred_sets[i]):
            tr = truth[i]["hazards"][c]["risk_level"]
            pr = valid[i]["hazards"][c]["risk_level"]
            pairs.append((tr["likelihood"]["score"] - pr["likelihood"]["score"],
                          tr["severity"]["score"] - pr["severity"]["score"]))
    n = len(pairs)
    risk = {
        "n": n,
        "likelihood_exact": (sum(1 for a, _ in pairs if a == 0) / n) if n else None,
        "likelihood_within1": (sum(1 for a, _ in pairs if abs(a) <= 1) / n) if n else None,
        "severity_exact": (sum(1 for _, b in pairs if b == 0) / n) if n else None,
        "severity_within1": (sum(1 for _, b in pairs if abs(b) <= 1) / n) if n else None,
    }
    exact = sum(1 for i in universe if i in valid and pred_sets[i] == truth_sets[i])
    return {
        "rule_score": macro * 70,
        "rule_macro_f1": macro,
        "rule_codes": used,
        "major8_score": macro8 * 70,
        "major8_codes": used8,
        "per_code": table,
        "n_images": len(universe),
        "n_valid": sum(1 for i in universe if i in valid),
        "risk_agreement": risk,
        "n_exact_match": exact,
        "file_errors": file_errors,
        "pool_count": check["count"],
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("pred", nargs="+")
    ap.add_argument("--truth", required=True)
    a = ap.parse_args()
    rep = reference_score([Path(p).read_bytes() for p in a.pred], load_truth_codes(a.truth))
    print(json.dumps({k: rep[k] for k in ("rule_score", "major8_score", "n_valid", "rule_codes")},
                     ensure_ascii=False))
