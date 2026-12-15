"""How far a header-forced run can drift from offline thresholds on the same photos (Q3, contract C9).

    .venv/bin/python tools/forced_exactness.py --raw RUN/val_e3/raw.jsonl --thresholds thresholds.json \
        [--margin 0.15] [--include-rare-codes] [--forced RUN/val_e3_forced/raw.jsonl] [--json OUT.json]

Dev-only (not shipped). --raw is the raw.jsonl of an unforced kw.infer_val run (header_probs per
photo); --thresholds is a JSON object {code: threshold}, or a kw_config.json that holds
header_thresholds (validated by kw.rt.header.effective_thresholds; missing codes get 0.5).

With RuntimeConfig.header_thresholds the runtime writes " Y" iff P(Y) >= threshold. The P(Y) of a
later line equals the unforced number only while the header written so far is the model's own: up to
and including the first line whose decision a threshold flipped. After it the context differs, so
the forced P(Y) of the later lines can move. Per code (photos with header_probs only):

    photos        photos counted
    flipped       the threshold flips the model's own Y/N on this line
    earlier_flip  some earlier line was flipped: P(Y) here is no longer guaranteed to be the unforced one
    near          |P(Y) - threshold| <= --margin
    at_risk       earlier_flip and near: the photos whose forced decision could differ from the offline one

With --forced (raw.jsonl of a forced run on the same photos; a header-only run with --max-new-tokens 47
is enough, see docs/실험B_실행.md section 5) the forced header is compared with the offline decision
P(Y) >= threshold: `mismatch` counts the photos where they differ, `mismatch_exact` those among them
without an earlier flip, and `max_diff_exact` the largest |forced P(Y) - unforced P(Y)| there. Both
exact columns should be 0: on those lines the forced run saw the unforced context. Anything else
means the two runs did not see the same logits (other batches, other hardware) or forcing is wrong.
Exit code 0, or 1 when --forced finds a mismatch_exact.

--fused (A·B fusion, cfg.fusion_probe; GPU 미검증): the offline decision is the fused value of the UNFORCED
raw, kw.rt.fusion.fuse(probe_probs[code], header_probs[code], w) >= threshold (header_probs alone for a
code outside the probe), with w from --weight, else fusion_weight_a of the --thresholds file when it is a
kw_config.json, else 0.5. The unforced raw must come from a run with fusion_probe set and no
header_thresholds (it records probe_probs); photos without probe_probs are skipped. `near` and the
offline flips use the fused value, and max_diff_exact is the largest |forced fused - offline fused| on
the lines without an earlier flip (the forced value is its fused_probs, or fuse() of its own
probe_probs and header_probs). The other columns mean what they mean above.
The Q15 per-code rule (cfg.fusion_mode / fusion_codes) comes from --mode and --codes, else from the
kw_config.json given as --thresholds, else "prob" and every probe code; the number is
kw.rt.fusion.fused_value, the function the runtime decides with.
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw.rt import fusion, header, postprocess  # noqa: E402
from kw.rt.config import RuntimeConfig  # noqa: E402

COLUMNS = ("photos", "flipped", "earlier_flip", "near", "at_risk")
FORCED_COLUMNS = ("compared", "mismatch", "mismatch_exact", "max_diff_exact")


def read_raw(path):
    """{image_id: record} of a kw.infer_val raw.jsonl (a half-written last line is skipped)."""
    records = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and isinstance(record.get("image_id"), str):
            records[record["image_id"]] = record
    return records


def file_setting(path, name):
    """`name` (fusion_weight_a, fusion_mode, fusion_codes) of a kw_config.json given as --thresholds, or
    None (a plain thresholds file, or a config without it)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("header_thresholds"), dict) and name in data:
        return data[name]
    return None


def file_weight(path):
    """fusion_weight_a of a kw_config.json given as --thresholds, or None (a plain thresholds file)."""
    return file_setting(path, "fusion_weight_a")


def load_thresholds(path, include_rare_codes=False):
    """(cfg, {code: threshold}, notes) from a thresholds file or a kw_config.json."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("header_thresholds"), dict):
        data = data["header_thresholds"]
    cfg = RuntimeConfig(include_rare_codes=include_rare_codes, header_thresholds=data)
    notes = []
    thresholds = header.effective_thresholds(cfg, notes)
    if not thresholds:
        raise SystemExit(f"임계값이 없습니다: {path} ({'; '.join(notes) or '빈 설정'})")
    return cfg, thresholds, notes


def own_decisions(record, codes):
    """The Y/N the model itself wrote ({code: bool}), or None when the text has no complete header."""
    text = record.get("text")
    if not isinstance(text, str):
        return None
    decided, _rest = postprocess.split_header(text, codes)
    return decided


def decision_values(record, codes, weight=None, mode=fusion.DEFAULT_MODE, fused_codes=()):
    """{code: the number the offline decision compares with its threshold} of one record, or None when
    the record cannot be used: header_probs, or with a weight (--fused) kw.rt.fusion.fused_probs of its
    header_probs and probe_probs under (weight, mode, fused_codes) (None without probe_probs)."""
    probs = record.get("header_probs") if isinstance(record, dict) else None
    if not isinstance(probs, dict) or any(code not in probs for code in codes):
        return None
    if weight is None:
        return {code: float(probs[code]) for code in codes}
    row = record.get("probe_probs")
    if not isinstance(row, dict) or not row:
        return None
    return fusion.fused_probs({code: probs[code] for code in codes}, row, weight, mode, fused_codes)


def analyse(raw, thresholds, margin=0.15, forced=None, weight=None, mode=fusion.DEFAULT_MODE, fused_codes=()):
    """{"codes": {code: {column: value}}, "photos": n, "skipped": n} for the unforced records `raw`.
    With a weight the decisions are the fused ones (--fused), under mode and fused_codes (() = every
    probe code)."""
    codes = tuple(thresholds)
    table = {code: dict.fromkeys(COLUMNS + (FORCED_COLUMNS if forced is not None else ()), 0) for code in codes}
    counted = skipped = 0
    for image_id, record in raw.items():
        values, own = decision_values(record, codes, weight, mode, fused_codes), own_decisions(record, codes)
        if values is None or own is None:
            skipped += 1
            continue
        counted += 1
        other = forced.get(image_id) if forced is not None else None
        forced_own = own_decisions(other, codes) if other is not None else None
        forced_probs = other.get("header_probs") if other is not None else None
        if other is not None and weight is not None:
            forced_probs = other.get("fused_probs")
            if not isinstance(forced_probs, dict):
                forced_probs = decision_values(other, codes, weight, mode, fused_codes)
        earlier = False
        for code in codes:
            p, t = values[code], thresholds[code]
            offline = p >= t
            row = table[code]
            row["photos"] += 1
            near = abs(p - t) <= margin
            row["near"] += near
            row["earlier_flip"] += earlier
            row["at_risk"] += earlier and near
            if forced_own is not None:
                row["compared"] += 1
                if forced_own[code] != offline:
                    row["mismatch"] += 1
                    row["mismatch_exact"] += not earlier
                if not earlier and isinstance(forced_probs, dict) and code in forced_probs:
                    row["max_diff_exact"] = max(row["max_diff_exact"], abs(float(forced_probs[code]) - p))
            if offline != own[code]:
                row["flipped"] += 1
                earlier = True
    return {"codes": table, "photos": counted, "skipped": skipped}


def render(result, thresholds, margin, notes=()):
    weight = result.get("weight")
    lines = [f"사진 {result['photos']}장 (머리줄 확률{'·프로브 확률' if weight is not None else ''}이 없거나 머리줄이 깨진 사진 "
             f"{result['skipped']}장 제외) · 경계 폭 {margin:g}"]
    if weight is not None:
        fused_codes = result.get("fusion_codes") or []
        lines.append(f"A·B 결합 판정: {fusion.formula(weight, result.get('fusion_mode', fusion.DEFAULT_MODE))} ≥ 임계값 "
                     + (f"(결합 코드 {', '.join(fused_codes)}, 나머지는 P(Y)만; " if fused_codes else "(")
                     + "아래 P(Y) 는 이 결합값으로 읽습니다)")
    lines += [f"주의: {note}" for note in notes]
    columns = list(next(iter(result["codes"].values())))
    lines.append("| code | threshold | " + " | ".join(columns) + " |")
    lines.append("|---" * (len(columns) + 2) + "|")
    for code, row in result["codes"].items():
        cells = [f"{row[c]:.2e}" if c == "max_diff_exact" else str(row[c]) for c in columns]
        lines.append(f"| {code} | {thresholds[code]:g} | " + " | ".join(cells) + " |")
    lines.append("flipped: 임계값이 모델 자신의 Y/N 을 뒤집은 줄 · earlier_flip: 앞 줄이 뒤집혀 이 줄의 확률이 달라질 수 있는 사진 · "
                 "near: 임계값과의 차이가 경계 폭 이하 · at_risk: 둘 다 (강제 결과가 오프라인 판정과 다를 수 있는 사진)")
    if "mismatch" in columns:
        lines.append("mismatch: 강제 실행의 머리줄이 오프라인 판정(P(Y) ≥ 임계값)과 다른 사진 · mismatch_exact·max_diff_exact: "
                     "앞 줄이 뒤집히지 않은 줄에서의 값 (둘 다 0 이어야 합니다)")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="머리줄 강제가 오프라인 임계값 판정과 달라질 수 있는 사진을 센다")
    parser.add_argument("--raw", type=Path, required=True, help="강제하지 않은 kw.infer_val 실행의 raw.jsonl")
    parser.add_argument("--thresholds", type=Path, required=True, help="{code: 임계값} JSON 또는 header_thresholds 가 든 kw_config.json")
    parser.add_argument("--margin", type=float, default=0.15, help="임계값 가까이로 보는 폭 (기본 0.15)")
    parser.add_argument("--include-rare-codes", action="store_true", help="11줄 머리줄 (희귀 코드 포함)")
    parser.add_argument("--forced", type=Path, help="같은 사진을 강제해서 돌린 실행의 raw.jsonl (비교용)")
    parser.add_argument("--json", type=Path, help="결과를 이 파일에 JSON 으로도 쓴다")
    parser.add_argument("--fused", action="store_true",
                        help="A·B 결합 판정으로 본다: w·probe_probs + (1-w)·header_probs ≥ 임계값 (fusion_probe 를 켜고 강제하지 않은 raw.jsonl)")
    parser.add_argument("--weight", type=float, help="--fused 의 w (기본: --thresholds 가 kw_config.json 이면 그 fusion_weight_a, 없으면 0.5)")
    parser.add_argument("--mode", choices=fusion.MODES,
                        help="--fused 의 결합 방식 (기본: --thresholds 가 kw_config.json 이면 그 fusion_mode, 없으면 prob)")
    parser.add_argument("--codes", help="--fused 에서 결합할 코드 JSON 목록 (기본: kw_config.json 의 fusion_codes, 없으면 프로브 코드 전부)")
    args = parser.parse_args(argv)
    _cfg, thresholds, notes = load_thresholds(args.thresholds, args.include_rare_codes)
    weight, mode, fused_codes = None, fusion.DEFAULT_MODE, ()
    if args.fused:
        given = args.weight if args.weight is not None else file_weight(args.thresholds)
        weight = fusion.weight_value(fusion.DEFAULT_WEIGHT if given is None else given)
        if weight is None:
            raise SystemExit(f"--fused 의 가중치가 0 이상 1 이하의 숫자가 아닙니다: {given!r}")
        given = args.mode if args.mode is not None else file_setting(args.thresholds, "fusion_mode")
        mode = fusion.mode_value(fusion.DEFAULT_MODE if given is None else given)
        if mode is None:
            raise SystemExit(f"--fused 의 결합 방식은 {' 또는 '.join(fusion.MODES)} 입니다: {given!r}")
        try:
            given = json.loads(args.codes) if args.codes is not None else file_setting(args.thresholds, "fusion_codes")
        except ValueError as exc:
            raise SystemExit(f"--codes 가 JSON 이 아닙니다 ({exc})") from None
        fused_codes = fusion.codes_value([] if given is None else given)
        if fused_codes is None:
            raise SystemExit(f"--fused 의 결합 코드는 서로 다른 코드 이름의 목록이어야 합니다: {given!r}")
        unknown = [code for code in fused_codes if code not in thresholds]
        if unknown:
            raise SystemExit(f"--fused 의 결합 코드 {unknown} 는 머리줄 코드가 아닙니다 (가능: {', '.join(thresholds)})")
    elif args.weight is not None or args.mode is not None or args.codes is not None:
        raise SystemExit("--weight, --mode, --codes 는 --fused 와 함께만 씁니다")
    forced = read_raw(args.forced) if args.forced else None
    result = analyse(read_raw(args.raw), thresholds, args.margin, forced, weight, mode, fused_codes)
    result.update(thresholds=thresholds, margin=args.margin, notes=notes)
    if weight is not None:
        result["weight"] = weight
        if mode != fusion.DEFAULT_MODE or fused_codes:     # only when set: the default report keeps its keys
            result.update(fusion_mode=mode, fusion_codes=list(fused_codes))
    print(render(result, thresholds, args.margin, notes))
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    exact = sum(row.get("mismatch_exact", 0) for row in result["codes"].values())
    return 1 if forced is not None and exact else 0


if __name__ == "__main__":
    sys.exit(main())
