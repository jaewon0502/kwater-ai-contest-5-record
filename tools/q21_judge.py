"""Q21 (03_계획/모델개선_운영계획.md 5절, 6절 "기반 모델" 줄): fold-0 header-probability AP and output text checks.

    .venv/bin/python tools/q21_judge.py ap                       # every data/expb/runs/expB_v1h_v1c_f0*/val_e*/raw.jsonl
    .venv/bin/python tools/q21_judge.py ap --run 4B_e3=data/expb/runs/expB_v1h_v1c_f0/val_e3/raw.jsonl \
        --run 8B_e3=data/expb/runs/expB_v1h_v1c_f0_q21a8b/val_e3_hdr47/raw.jsonl --baseline 4B_e3 [--json out.json]
    .venv/bin/python tools/q21_judge.py texts --raw RUN/bench200_e3_q21_b4p0/raw.jsonl --out korean25.txt [--json checks.json]

ap: for each raw.jsonl (kw.infer_val records of the photos of one k3 fold), the per-code average precision of
header_probs (P(Y) read at the Y/N header) against data/val/all/truth.jsonl, with sklearn
average_precision_score exactly as kw.expa.run.ranking_metrics computes it, on the 8 major codes.
  macro AP×70   mean of the 8 per-code APs times 70 (the plan's fold-0 stop/go number)
  five AP×70    the same over the five codes left when fire, chemical and electrical are removed
                (kw.expb_judge.B_ONLY_CODES; plan Q21: the other team's 8B gain was mostly chemical)
A photo whose record has no header_probs counts as P(Y) = 0 for every code and is counted in n_missing.
A code without a positive photo in the fold has no AP and is left out of the means (noted).
The photo set must be exactly the fold's photos (data/val/idmap.csv + the folds file), or the run is refused.
Runs are compared by point difference with --baseline (default: the 4B epoch-3 free-generation record,
expB_v1h_v1c_f0/val_e3; its header was written by the model, as in the unforced 47-token runs of Q21).

texts: from kw.infer_val raw.jsonl, the Korean sentences of --n photos (photos with hazards first, by image_id)
into a text file, and counts over every record: CJK ideographs (Hanja) in any sentence, sentences with a
looping repeat (a character 8-gram, spaces removed, seen 3 or more times in one sentence), records that hit
the token cap, records holding a thinking trace (<think>, </think>), and records whose JSON did not parse.

Dev-only (not shipped). Reads text records only, never photos.
"""

import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kw import paths  # noqa: E402
from kw.rt.codes import MAJOR_CODES  # noqa: E402

EXCLUDED_FOR_FIVE = ("fire_explosion", "chemical_exposure", "electrical_energy")   # = kw.expb_judge.B_ONLY_CODES
FIVE_CODES = tuple(c for c in MAJOR_CODES if c not in EXCLUDED_FOR_FIVE)
SCALE = 70.0
DEFAULT_BASELINE = "expB_v1h_v1c_f0/val_e3"
DEFAULT_GLOB = "expb/runs/expB_v1h_v1c_f0*/val_e*/raw.jsonl"
HANJA = re.compile(r"[㐀-䶿一-鿿豈-﫿\U00020000-\U0002ebef]")
THINK = re.compile(r"</?think>", re.IGNORECASE)
LOOP_N, LOOP_MIN = 8, 3
TEXT_FIELDS = ("evidence", "prevention")


def _jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# ----------------------------------------------------------------------------- ap

def fold_photos(fold, folds_file, idmap_path):
    """Sorted image_ids of k-fold `fold` of the folds file, through idmap.csv."""
    fold_of = json.loads(Path(folds_file).read_text(encoding="utf-8"))["fold_of"]
    with open(idmap_path, encoding="utf-8", newline="") as handle:
        return sorted(r["image_id"] for r in csv.DictReader(handle) if fold_of.get(r["sample_id"]) == fold)


def truth_matrix(image_ids, truth_path):
    """(n, 8) 0/1 rows over MAJOR_CODES from a C1 truth file (hazards keyed by code)."""
    gold = {}
    for row in _jsonl(truth_path):
        gold[row["image_id"]] = set(row.get("hazards") or {})
    missing = [i for i in image_ids if i not in gold]
    if missing:
        raise SystemExit(f"정답 파일에 없는 사진 {len(missing)}장 (예: {missing[0]})")
    return [[int(code in gold[i]) for code in MAJOR_CODES] for i in image_ids]


def probability_matrix(raw_path, image_ids):
    """((n, 8) P(Y) rows in image_ids order, n_missing). The record set must equal image_ids."""
    records = {r["image_id"]: r for r in _jsonl(raw_path)}
    if set(records) != set(image_ids):
        extra, lack = len(set(records) - set(image_ids)), len(set(image_ids) - set(records))
        raise SystemExit(f"{raw_path}: 사진이 fold 와 다릅니다 (fold 에 없는 것 {extra}장, 빠진 것 {lack}장)")
    rows, missing = [], 0
    for image_id in image_ids:
        probs = records[image_id].get("header_probs")
        if isinstance(probs, dict) and all(isinstance(probs.get(c), (int, float)) for c in MAJOR_CODES):
            rows.append([float(probs[c]) for c in MAJOR_CODES])
        else:
            rows.append([0.0] * len(MAJOR_CODES))
            missing += 1
    return rows, missing


def ap_scores(y_rows, p_rows):
    """{code: AP or None} with sklearn's average_precision_score, as kw.expa.run.ranking_metrics."""
    from sklearn.metrics import average_precision_score
    out = {}
    for j, code in enumerate(MAJOR_CODES):
        y = [row[j] for row in y_rows]
        if not any(y):
            out[code] = None
            continue
        out[code] = float(average_precision_score(y, [row[j] for row in p_rows]))
    return out


def summarise(per_code):
    def mean(codes):
        values = [per_code[c] for c in codes if per_code[c] is not None]
        return SCALE * sum(values) / len(values) if values else None
    return {"macro_ap70": mean(MAJOR_CODES), "five_ap70": mean(FIVE_CODES),
            "codes_without_positives": [c for c in MAJOR_CODES if per_code[c] is None]}


def default_runs(data_dir):
    found = {}
    for raw in sorted(glob.glob(str(Path(data_dir) / DEFAULT_GLOB))):
        raw = Path(raw)
        found[f"{raw.parent.parent.name}/{raw.parent.name}"] = raw
    return found


def judge_ap(runs, fold=0, folds_file=None, idmap_path=None, truth_path=None, baseline=None):
    folds_file = Path(folds_file or paths.SPLITS / "folds_v1_k3_seed42.json")
    idmap_path = Path(idmap_path or paths.VAL_DIR / "idmap.csv")
    truth_path = Path(truth_path or paths.VAL_DIR / "all" / "truth.jsonl")
    image_ids = fold_photos(fold, folds_file, idmap_path)
    y = truth_matrix(image_ids, truth_path)
    result = {"fold": fold, "folds_file": folds_file.name, "n_photos": len(image_ids),
              "positives": {c: sum(row[j] for row in y) for j, c in enumerate(MAJOR_CODES)},
              "codes": list(MAJOR_CODES), "five_codes": list(FIVE_CODES), "runs": {}, "baseline": None}
    for label, raw in runs.items():
        p, missing = probability_matrix(raw, image_ids)
        per_code = ap_scores(y, p)
        result["runs"][label] = {"raw": str(raw), "n_missing_header_probs": missing, "per_code_ap": per_code,
                                 **summarise(per_code)}
    if baseline is None and DEFAULT_BASELINE in result["runs"]:
        baseline = DEFAULT_BASELINE
    if baseline is not None:
        if baseline not in result["runs"]:
            raise SystemExit(f"--baseline {baseline} 가 비교할 실행에 없습니다 ({', '.join(result['runs'])})")
        result["baseline"] = baseline
        base = result["runs"][baseline]
        for run in result["runs"].values():
            for key in ("macro_ap70", "five_ap70"):
                both = run[key] is not None and base[key] is not None
                run[f"delta_{key}"] = run[key] - base[key] if both else None
    return result


def _f(value, digits=2, sign=False):
    if value is None:
        return "-"
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def render_ap(result):
    lines = [f"fold {result['fold']} ({result['folds_file']}), 사진 {result['n_photos']}장 · 기준 {result['baseline'] or '없음'}",
             "",
             "| 실행 | 머리줄 확률 없음 | 매크로 AP×70 (8) | 기준 대비 | 다섯 코드 AP×70 | 기준 대비 |",
             "|---|---|---|---|---|---|"]
    for label, run in result["runs"].items():
        lines.append(f"| {label} | {run['n_missing_header_probs']} | {_f(run['macro_ap70'])} | "
                     f"{_f(run.get('delta_macro_ap70'), sign=True)} | {_f(run['five_ap70'])} | "
                     f"{_f(run.get('delta_five_ap70'), sign=True)} |")
    lines += ["", "| 코드 (양성 수) | " + " | ".join(result["runs"]) + " |", "|---|" + "---|" * len(result["runs"])]
    for code in MAJOR_CODES:
        lines.append(f"| {code} ({result['positives'][code]}) | "
                     + " | ".join(_f(run["per_code_ap"][code], 3) for run in result["runs"].values()) + " |")
    lacking = sorted({c for run in result["runs"].values() for c in run["codes_without_positives"]})
    if lacking:
        lines.append(f"\n양성이 없어 평균에서 뺀 코드: {', '.join(lacking)}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- texts

def parse_body(text):
    """(header text, JSON object or None) of one generated text: Y/N header lines, then one JSON object."""
    if not isinstance(text, str):
        return "", None
    start = text.find("{")
    if start < 0:
        return text, None
    try:
        body, _end = json.JSONDecoder().raw_decode(text[start:])
    except ValueError:
        return text[:start], None
    return text[:start], body if isinstance(body, dict) else None


def sentences(body):
    """[(label, sentence)] of a parsed answer: each hazard's evidence and prevention, then scene_note."""
    out = []
    hazards = body.get("hazards") if isinstance(body, dict) else None
    if isinstance(hazards, list):
        for hazard in hazards:
            if isinstance(hazard, dict):
                for field in TEXT_FIELDS:
                    if isinstance(hazard.get(field), str):
                        out.append((f"{hazard.get('code')}.{field}", hazard[field]))
    if isinstance(body, dict) and isinstance(body.get("scene_note"), str):
        out.append(("scene_note", body["scene_note"]))
    return out


def max_repeat(sentence, n=LOOP_N):
    """Highest count of one character n-gram (spaces removed) in the sentence."""
    s = re.sub(r"\s+", "", sentence)
    counts = {}
    for i in range(len(s) - n + 1):
        gram = s[i:i + n]
        counts[gram] = counts.get(gram, 0) + 1
    return max(counts.values(), default=0)


def text_checks(records, n_sample=25):
    """(checks dict, sampled [(image_id, [(label, sentence)])])."""
    checks = {"n_records": len(records), "n_no_text": 0, "n_json_failed": 0, "n_hit_cap": 0, "n_think": 0,
              "n_sentences": 0, "n_hanja_sentences": 0, "n_hanja_records": 0, "n_hanja_chars": 0,
              "n_loop_sentences": 0, "n_loop_records": 0, "loop_rule": f"char {LOOP_N}-gram x{LOOP_MIN}+ in one sentence",
              "examples": {"hanja": [], "loop": [], "think": [], "json_failed": []}}
    parsed = []
    for record in sorted(records, key=lambda r: r["image_id"]):
        text = record.get("text")
        image_id = record["image_id"]
        if record.get("hit_cap"):
            checks["n_hit_cap"] += 1
        if not isinstance(text, str):
            checks["n_no_text"] += 1
            continue
        if THINK.search(text):
            checks["n_think"] += 1
            checks["examples"]["think"].append(image_id)
        _header, body = parse_body(text)
        if body is None:
            checks["n_json_failed"] += 1
            checks["examples"]["json_failed"].append(image_id)
            body = {}
        found = sentences(body)
        checked = found
        if not found and isinstance(text, str):
            # Unparsed body (typically a loop that ran to the token cap and never closed the JSON): check the raw
            # text after the header as one piece, so looping and Hanja there are counted too. It is not a sentence
            # (n_sentences) and stays out of the sample.
            start = text.find("{")
            raw_body = text[start:] if start >= 0 else text
            checked = [("unparsed", raw_body)] if raw_body.strip() else []
        hanja_here = loop_here = False
        for label, sentence in checked:
            checks["n_sentences"] += label != "unparsed"
            hanja = HANJA.findall(sentence)
            if hanja:
                checks["n_hanja_sentences"] += 1
                checks["n_hanja_chars"] += len(hanja)
                hanja_here = True
                if len(checks["examples"]["hanja"]) < 10:
                    checks["examples"]["hanja"].append({"image_id": image_id, "field": label, "text": sentence})
            if max_repeat(sentence) >= LOOP_MIN:
                checks["n_loop_sentences"] += 1
                loop_here = True
                if len(checks["examples"]["loop"]) < 10:
                    checks["examples"]["loop"].append({"image_id": image_id, "field": label, "text": sentence[:300]})
        checks["n_hanja_records"] += hanja_here
        checks["n_loop_records"] += loop_here
        has_hazard = any(label != "scene_note" for label, _s in found)
        parsed.append((not has_hazard, image_id, found))
    for key in ("think", "json_failed"):
        checks["examples"][key] = checks["examples"][key][:10]
    sample = [(image_id, found) for _rank, image_id, found in sorted(parsed, key=lambda t: (t[0], t[1]))[:n_sample]]
    return checks, sample


def render_texts(checks, sample, source):
    lines = [f"# Q21 한국어 문장 표본 ({len(sample)}장, 출처 {source})",
             f"# 전체 {checks['n_records']}장: 한자 든 문장 {checks['n_hanja_sentences']}개 ({checks['n_hanja_records']}장, "
             f"{checks['n_hanja_chars']}자) · 되풀이 문장 {checks['n_loop_sentences']}개 ({checks['n_loop_records']}장, "
             f"{checks['loop_rule']}) · 생각 흔적 {checks['n_think']}장 · 토큰 상한 {checks['n_hit_cap']}장 · "
             f"JSON 실패 {checks['n_json_failed']}장 · 출력 없음 {checks['n_no_text']}장", ""]
    for image_id, found in sample:
        lines.append(f"## {image_id}")
        for label, sentence in found or [("-", "(문장 없음)")]:
            flags = (" [한자]" if HANJA.search(sentence) else "") + (" [되풀이]" if max_repeat(sentence) >= LOOP_MIN else "")
            lines.append(f"- {label}{flags}: {sentence}")
        lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- command line

def build_parser():
    p = argparse.ArgumentParser(description="Q21: fold 0 머리줄 확률 AP와 출력 문장 점검")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("ap", help="머리줄 확률의 코드별 AP, 매크로 AP×70, 다섯 코드 AP×70")
    a.add_argument("--run", action="append", default=[], metavar="LABEL=RAW_JSONL",
                   help=f"비교할 raw.jsonl (여러 번). 없으면 data/{DEFAULT_GLOB} 전부")
    a.add_argument("--baseline", help=f"기준 실행 이름 (기본: {DEFAULT_BASELINE} 이 있으면 그것)")
    a.add_argument("--fold", type=int, default=0)
    a.add_argument("--folds-file", type=Path)
    a.add_argument("--idmap", type=Path)
    a.add_argument("--truth", type=Path)
    a.add_argument("--json", type=Path, help="결과를 JSON 으로도 쓴다")
    t = sub.add_parser("texts", help="한국어 문장 표본과 한자·되풀이·생각 흔적 집계")
    t.add_argument("--raw", type=Path, required=True)
    t.add_argument("--n", type=int, default=25)
    t.add_argument("--out", type=Path, required=True, help="문장 표본 텍스트 파일")
    t.add_argument("--json", type=Path, help="집계를 JSON 으로도 쓴다")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "ap":
        runs = {}
        for item in args.run:
            label, sep, raw = item.partition("=")
            if not sep or not label or not raw:
                raise SystemExit(f"--run 은 LABEL=RAW_JSONL 형식입니다: {item}")
            runs[label] = Path(raw)
        if not runs:
            runs = default_runs(paths.DATA)
        if not runs:
            raise SystemExit(f"비교할 raw.jsonl 이 없습니다 ({paths.DATA / DEFAULT_GLOB})")
        result = judge_ap(runs, args.fold, args.folds_file, args.idmap, args.truth, args.baseline)
        print(render_ap(result))
        if args.json:
            args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0
    records = _jsonl(args.raw)
    checks, sample = text_checks(records, args.n)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_texts(checks, sample, args.raw) + "\n", encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(render_texts(checks, [], args.raw).splitlines()[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
