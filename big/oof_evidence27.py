"""oof_evidence.jsonl for session C's text pass: the evidence the classification adapter wrote out of fold.

docs/27B_A4_실행기.md. The 3-fold OOF raws of a full-answer run (big.exl3_val --fold k --max-new-tokens 600, header
forced at the shipped thresholds, adapter of fold k) go through the runtime's own post-processing (kw.rt.postprocess
.to_line with the shipped kw_config), so the evidence per hazard code is exactly what the runner would hand the text
pass, generic sentences included (flagged). Dev machine only; reads model outputs and the id map, prints counts only.

    python big/oof_evidence27.py --raw 0=R0/raw.jsonl --raw 1=R1/raw.jsonl --raw 2=R2/raw.jsonl \
        --idmap ../06_코드/data/val/idmap.csv --folds splits/folds_v1_k3_seed42.json \
        --config dist/v2pre/caselib2/kw_config.json --out dist/ev27 [--header-raw 0=dist/oof27/oof_raw/f0/hdr/raw.jsonl ...]

Writes OUT/oof_evidence.jsonl ({"sample_id", "image_id", "fold", "code", "evidence", "generic"}, one per decided
hazard code), OUT/oof_codes.json ({sample_id: [codes]}, tools/text_build.py --oof-codes) and OUT/oof_evidence.json
(counts, input sha256, and with --header-raw how many header P(Y) equal the header-only OOF of the same adapter).
A photo of the wrong fold, a photo missing from the id map, or a repeated photo stops it before anything is written.
Re-make all of it when the shipped classification adapter changes (cls_v2): the evidence belongs to the adapter.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


class EvidenceError(ValueError):
    pass


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]


def read_idmap(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return {row["image_id"]: row["sample_id"] for row in csv.DictReader(handle)}


def fold_pairs(values, what):
    out = {}
    for value in values or ():
        fold, _, path = value.partition("=")
        if not fold.isdigit() or not path:
            raise EvidenceError(f"{what}: expected FOLD=PATH, got {value!r}")
        out[int(fold)] = Path(path)
    return out


def build(raws, idmap, fold_of, cfg, header_raws=None):
    """(evidence rows, codes by sample, counts). raws / header_raws: {fold: [raw rows]}. The codes of a photo are the
    runner's: header.threshold_codes(header_probs, effective thresholds, max_hazards), as kw/infer_val.py and the
    runner pass them to postprocess (codes_override); without header P(Y) the line decides from its own text."""
    from kw.rt import header, postprocess
    generic = postprocess.GENERIC_EVIDENCE
    effective = header.effective_thresholds(cfg)
    limit = postprocess._settings(cfg)[1]          # max_hazards clamped to [1, 3], as the runner
    rows, codes, seen = [], {}, set()
    counts = {"photos": 0, "items": 0, "generic": 0, "no_text": 0, "errors": 0, "by_fold": {}}
    for fold in sorted(raws):
        n = 0
        for raw in raws[fold]:
            image_id = raw.get("image_id")
            sample_id = idmap.get(image_id)
            if sample_id is None:
                raise EvidenceError(f"fold {fold}: a photo is not in the id map")
            if fold_of.get(sample_id) != fold:
                raise EvidenceError(f"fold {fold}: a photo of fold {fold_of.get(sample_id)} (not out of fold)")
            if image_id in seen:
                raise EvidenceError(f"fold {fold}: a repeated photo")
            seen.add(image_id)
            n += 1
            counts["errors"] += bool(raw.get("error"))
            counts["no_text"] += raw.get("text") is None
            probs = raw.get("header_probs")
            override = header.threshold_codes(probs, effective, limit) if effective and isinstance(probs, dict) and probs else None
            line, _info = postprocess.to_line(image_id, raw.get("text"), cfg, codes_override=override)
            hazards = line.get("hazards") if isinstance(line.get("hazards"), dict) else {}
            codes[sample_id] = list(hazards)
            for code, item in hazards.items():
                evidence = item.get("evidence") if isinstance(item, dict) else None
                is_generic = evidence == generic.get(code)
                rows.append({"sample_id": sample_id, "image_id": image_id, "fold": fold, "code": code,
                             "evidence": evidence, "generic": is_generic})
                counts["items"] += 1
                counts["generic"] += is_generic
        counts["by_fold"][str(fold)] = n
        counts["photos"] += n
    if header_raws:
        same = differ = missing = 0
        for fold, hdr in header_raws.items():
            ref = {r.get("image_id"): r.get("header_probs") for r in hdr}
            for raw in raws.get(fold, ()):
                probs = ref.get(raw.get("image_id"))
                if probs is None or raw.get("header_probs") is None:
                    missing += 1
                elif probs == raw.get("header_probs"):
                    same += 1
                else:
                    differ += 1
        counts["header_vs_header_only"] = {"identical": same, "different": differ, "missing": missing}
    return rows, codes, counts


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--raw", action="append", required=True, help="FOLD=raw.jsonl of the full-answer OOF run")
    p.add_argument("--header-raw", action="append", help="FOLD=raw.jsonl of the header-only OOF (same adapter)")
    p.add_argument("--idmap", type=Path, required=True)
    p.add_argument("--folds", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True, help="the shipped kw_config.json")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    from kw.rt.config import RuntimeConfig
    try:
        raw_paths, hdr_paths = fold_pairs(a.raw, "--raw"), fold_pairs(a.header_raw, "--header-raw")
        fold_of = {sid: int(f) for sid, f in json.loads(a.folds.read_text(encoding="utf-8"))["fold_of"].items()}
        rows, codes, counts = build({k: read_jsonl(v) for k, v in raw_paths.items()}, read_idmap(a.idmap), fold_of,
                                    RuntimeConfig.load(a.config),
                                    {k: read_jsonl(v) for k, v in hdr_paths.items()} or None)
    except EvidenceError as exc:
        print(f"멈춤: {exc}", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "oof_evidence.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    (a.out / "oof_codes.json").write_text(json.dumps(codes, ensure_ascii=False, sort_keys=True, indent=0) + "\n",
                                          encoding="utf-8")
    counts["inputs"] = {"raw": {str(k): sha256(v) for k, v in raw_paths.items()}, "config": sha256(a.config),
                        "idmap": sha256(a.idmap), "folds": sha256(a.folds)}
    counts["outputs"] = {name: sha256(a.out / name) for name in ("oof_evidence.jsonl", "oof_codes.json")}
    (a.out / "oof_evidence.json").write_text(json.dumps(counts, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: counts[k] for k in ("photos", "items", "generic", "no_text", "errors")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
