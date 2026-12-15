"""Check the external-photo inputs of the 27B run before anything is moved or trained (외부데이터_실행절차.md 2절).

    KW_DATA_DIR=<data> python tools/ext27_check.py --heads OUT/head_labels.jsonl --train OUT/train_ext.jsonl \
        --images OUT/crops [--image-mode crop] [--json manifest.json]

Runs kw.train_lora.load_external (the same checks as the training run: ids, head_mask, labels, agreement with
train_ext.jsonl, no id shared with the provided training file), confirms every photo exists and can be sized from its
header (PIL, no decoding of pixels), and writes a manifest: counts per supervised code and answer, per source, sites
(group), visual tokens at the B0 pixel range, the sha256 of both files and of the photo set. Prints the estimated
A100 80GB training time per fold (B0-measured rate scaled by token length; an estimate, not a measurement).
No photo is shown to anyone or anything. Dev-only (not shipped).
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw import paths, train_lora  # noqa: E402
from kw.rt import header, vlm  # noqa: E402

B0_SECONDS_PER_ROW = 3618 / (697 * 3)       # 06_코드_big/dist/big27/out/training_summary.json (A100 80GB, fold 0)
B0_PROVIDED_SECONDS = 3618
PROVIDED_ROW_TOKENS = 1056.6                # 03_계획/다음학습_설계/signals/ext_cost.json
PROMPT_TOKENS, HEADER_SUPERVISED = 619, 48  # same file: prefix text tokens without the image placeholder, header-only answer
MAX_PIXELS, MIN_PIXELS = 393216, 131072


def visual_tokens(h, w, factor=32):
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > MAX_PIXELS:
        beta = math.sqrt(h * w / MAX_PIXELS)
        hb, wb = math.floor(h / beta / factor) * factor, math.floor(w / beta / factor) * factor
    elif hb * wb < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return (hb // factor) * (wb // factor)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(heads, train, images, image_mode, provided_file):
    provided = train_lora.load_rows(provided_file)
    rows = train_lora.load_external(heads, train, images, image_mode, header.header_codes(),
                                    {r["sample_id"] for r in provided})
    missing = [str(r["image_path"]) for r in rows if not Path(r["image_path"]).is_file()]
    if missing:
        raise ValueError(f"사진 {len(missing)}장이 없습니다 (예: {missing[0]})")
    tally, sources, sites, tokens, photo_sums = {}, {}, set(), [], []
    for r in rows:
        for code in r["mask"]:
            key = f"{code}:{'Y' if code in r['yes'] else 'N'}"
            tally[key] = tally.get(key, 0) + 1
        sources[str(r["source"])] = sources.get(str(r["source"]), 0) + 1
        sites.add(r["group"])
        h, w = vlm.image_size(r["image_path"])
        tokens.append(visual_tokens(h, w))
        photo_sums.append([r["sample_id"], sha256_file(r["image_path"])])
    mean_tokens = PROMPT_TOKENS + sum(tokens) / len(tokens) + HEADER_SUPERVISED
    ext_seconds = len(rows) * 3 * B0_SECONDS_PER_ROW * mean_tokens / PROVIDED_ROW_TOKENS
    return {
        "n_rows": len(rows), "image_mode": image_mode, "supervised_code_answer": dict(sorted(tally.items())),
        "sources": sources, "n_sites": len(sites),
        "visual_tokens": {"mean": round(sum(tokens) / len(tokens), 1), "min": min(tokens), "max": max(tokens)},
        "sha256": {"head_labels": sha256_file(heads), "train_ext": sha256_file(train),
                   "photos": hashlib.sha256(json.dumps(photo_sums).encode()).hexdigest()},
        "estimate_a100_80gb_per_fold": {
            "provided_hours": round(B0_PROVIDED_SECONDS / 3600, 2), "external_hours": round(ext_seconds / 3600, 2),
            "training_hours": round((B0_PROVIDED_SECONDS + ext_seconds) / 3600, 2),
            "basis": "B0 fold 0 measured 3618 s for 697 rows x 3 epochs; external rows scaled by token length "
                     f"({mean_tokens:.0f} vs {PROVIDED_ROW_TOKENS} tokens); not measured"},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--heads", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--image-mode", choices=("crop", "full"), default="crop")
    p.add_argument("--provided", type=Path, default=paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl")
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    try:
        report = check(args.heads, args.train, args.images, args.image_mode, args.provided)
    except (ValueError, KeyError) as exc:
        print(f"EXT_CHECK_FAILED {exc}", file=sys.stderr)
        return 1
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    print("EXT_CHECK_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
