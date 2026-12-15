"""Soft targets for the fall_height distillation (02_검증/증류_추락_20261201/prereg_distill_fall.md): per provided
training row t = (1 − λ)·y + λ·p_fall, λ = 0.3, y the row's label (its v1h header), p_fall Claude's fall probability of
the photo (Claude saw the photo, not the label). Rows in --hard-ids (the guide's few-shot photos) and rows without a
p_fall get no line (they keep the hard label). Output: kw.soft_targets JSONL for kw.train_lora --soft-targets with
--soft-allow-positive. Dev-only; text records only.

    python tools/distill_targets.py --claude p_fall.jsonl --hard-ids fewshot_ids.txt --out soft_targets.jsonl \
        [--train train.jsonl] [--lam 0.3] [--json summary.json]

--claude lines: {"image_id": ..., "p_fall": 0..1} (image_id of data/val/idmap.csv; a "sample_id" key is also taken).
--hard-ids: one image_id or sample_id per line (blank lines and lines starting with # ignored).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw import paths  # noqa: E402
from kw.rt import header  # noqa: E402

LAM, CODE = 0.3, "fall_height"
SOURCE = "claude p_fall (photo only), t = (1 - lam) y + lam p, prereg_distill_fall.md"


def _idmap():
    out = {}
    with open(paths.VAL_DIR / "idmap.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["image_id"]] = r["sample_id"]
    return out


def build(claude_path, train_path, hard_path=None, lam=LAM):
    """(lines, summary). Refuses a p outside [0, 1], a duplicate photo, or a photo that is not a provided row."""
    from kw.train_lora import decision_answers, load_rows
    rows = load_rows(train_path)
    fall = list(header.header_codes()).index(CODE)
    label = {r["sample_id"]: a[fall] for r, a in zip(rows, decision_answers(rows))}
    to_sid = _idmap()
    p = {}
    for n, line in enumerate(Path(claude_path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        sid = r.get("sample_id") or to_sid.get(r.get("image_id"))
        v = r.get("p_fall")
        if sid is None or sid not in label:
            raise SystemExit(f"{claude_path}:{n}: 제공 학습 행이 아닌 사진입니다 ({r.get('image_id') or r.get('sample_id')})")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
            raise SystemExit(f"{claude_path}:{n}: p_fall {v!r} 는 0~1 사이 수여야 합니다")
        if sid in p:
            raise SystemExit(f"{claude_path}:{n}: {sid} 가 두 번 나옵니다")
        p[sid] = float(v)
    hard = set()
    if hard_path:
        for line in Path(hard_path).read_text(encoding="utf-8").splitlines():
            x = line.strip()
            if x and not x.startswith("#"):
                sid = to_sid.get(x, x)
                if sid not in label:
                    raise SystemExit(f"{hard_path}: 제공 학습 행이 아닙니다 ({x})")
                hard.add(sid)
    lines, t_pos, t_neg = [], [], []
    for sid in sorted(p):
        if sid in hard:
            continue
        y = 1.0 if label[sid] else 0.0
        t = round((1 - lam) * y + lam * p[sid], 6)
        (t_pos if y else t_neg).append(t)
        lines.append({"sample_id": sid, "targets": {CODE: t}, "source": f"{SOURCE}, lam {lam}"})
    mean = lambda v: round(sum(v) / len(v), 4) if v else None  # noqa: E731
    summary = {"lam": lam, "code": CODE, "rows_with_p": len(p), "hard_ids": len(hard), "hard_with_p": len(hard & set(p)),
               "lines": len(lines), "label_positive": len(t_pos), "label_negative": len(t_neg),
               "mean_t_positive": mean(t_pos), "mean_t_negative": mean(t_neg),
               "negatives_t_ge_0.15": sum(t >= 0.15 for t in t_neg), "positives_t_le_0.73": sum(t <= 0.73 for t in t_pos),
               "provided_rows": len(label), "rows_without_p": len(label) - len(p)}
    return lines, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--claude", type=Path, required=True)
    ap.add_argument("--hard-ids", type=Path)
    ap.add_argument("--train", type=Path, default=paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl")
    ap.add_argument("--lam", type=float, default=LAM)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    if args.lam != LAM:
        print(f"주의: 사전등록 λ 는 {LAM} 입니다 (지금 {args.lam})", file=sys.stderr)
    lines, summary = build(args.claude, args.train, args.hard_ids, args.lam)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
