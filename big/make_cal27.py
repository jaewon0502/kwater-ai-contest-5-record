"""Calibration rows for the ExLlamaV3 converter's -cd flag, from our own prompt and answers (CPU only).

Step 4 of the merge-then-quantize path (docs/27B_합친판_양자화.md). The file is what ExLlamaV3 1.6.7 reads in
exllamav3/conversion/calibration_data.py get_file_calibration (102-130): safetensors {"input_ids": int (rows, cols),
right-padded with 0, "lengths": int (rows,)}; each row is one sequence from position 0 and is cropped to its length,
so an example is never continued into the padding. -cd replaces the bundled corpus mix entirely, so this script
packs both kinds of rows into one file:

* in-domain rows: one training photo per row, written exactly as big/exl3gen.py (533-536, 559-563) writes the
  prompt at run time - "<|im_start|>system\\n{prompt}<|im_end|>\\n<|im_start|>user\\n" + image + "{user text}
  <|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n" - followed by the training answer and
  "<|im_end|>\\n". No BOS (the runtime adds none). The photo itself cannot enter: the converter's calibration
  forward never passes image embeddings (convert_model.py 1042-1051), and the <|image_pad|> id would put a nearly
  untrained embedding row into every Hessian. The image span is therefore left out; by default the two marker
  tokens <|vision_start|><|vision_end|> stay, adjacent.
* general rows: the converter's own bundled mix (get_default_calibration), so the quantizer still sees ordinary
  text and code. Needs exllamav3 (run on the conversion host).

Only the training side of the fold goes in (--folds-file/--holdout k leaves fold k out, as kw.train_lora does):
a fold-k model measured on fold k must not have been calibrated on fold k.

The answers are training labels. Nothing here prints or writes their text: the manifest holds counts, lengths,
hashes and the settings only.

    python big/make_cal27.py --model-dir /srv/merged_f0 --train-file DATA/train_fmt/v1h_v1c/train.jsonl \
        --folds-file splits/folds_v1_k3_seed42.json --holdout 0 --prompt-file prompts/system_prompt_v1c_h.txt \
        --rows-ours 200 --rows-general 50 --out /srv/cal_f0.safetensors --manifest /srv/cal_f0.json
    # then: convert ... -cd /srv/cal_f0.safetensors -cr 250 -cc 2048   (-cr = rows-ours + rows-general)
"""
import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kw.train_lora import load_fold_of, load_rows, select_rows  # noqa: E402

VISION_MARKS = "<|vision_start|><|vision_end|>"
USER_TEXT = "이 현장사진을 평가하고 지정된 JSON 하나만 출력한다."    # kw/rt/vlm.py USER_TEXT (exl3gen's default)


class CalError(Exception):
    pass


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class EXL3Tokenizer:
    """The converter's own tokenizer (exllamav3 Tokenizer on the model folder): ids match the conversion and the
    runtime exactly. actual_vocab_size is the bound get_file_calibration checks."""

    kind = "exllamav3"

    def __init__(self, model_dir):
        from exllamav3 import Config, Tokenizer
        self.tok = Tokenizer.from_config(Config.from_directory(str(model_dir)))
        self.limit = int(self.tok.actual_vocab_size)

    def encode(self, text):
        return self.tok.encode(text, add_bos=False, encode_special_tokens=True)[0].tolist()

    def general_rows(self, rows, cols):
        from exllamav3.conversion.calibration_data import get_default_calibration
        return [r[0].tolist() for r in get_default_calibration({"cal_rows": rows, "cal_cols": cols}, self.tok)]


class HFTokenizer:
    """tokenizers.Tokenizer on tokenizer.json: for checks off the conversion host (no general rows). Special tokens in
    the text map to their single ids, as with encode_special_tokens=True."""

    kind = "tokenizers"

    def __init__(self, tokenizer_json):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(tokenizer_json))
        self.limit = int(self.tok.get_vocab_size(with_added_tokens=True))

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def general_rows(self, rows, cols):
        raise CalError("general rows need exllamav3 (--tokenizer exl3 on the conversion host)")


def runtime_prefix(system_prompt, user_text, vision_marks=True):
    """The prompt as big/exl3gen.py writes it, with the image span reduced to its two marker tokens (or nothing)."""
    head = f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n<|im_start|>user\n"
    tail = f"{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return head + (VISION_MARKS if vision_marks else "") + tail


def in_domain_rows(tok, rows, system_prompt, user_text, cols, vision_marks=True):
    """(token rows, number cut to cols). One training row per calibration row: prompt + answer + <|im_end|>."""
    prefix = tok.encode(runtime_prefix(system_prompt, user_text, vision_marks))
    out, cut = [], 0
    for row in rows:
        ids = prefix + tok.encode(row["target"].strip() + "<|im_end|>\n")
        if len(ids) > cols:
            ids, cut = ids[:cols], cut + 1
        out.append(ids)
    return out, cut, len(prefix)


def check_against_meta(model_dir, rows, prompt_file, user_text, holdout, folds_file):
    """The adapter's kw_train_meta.json (copied into the merged folder) names the prompt, the user text, the split and
    the training rows (rows_hash = sha256 of their sample_ids in file order, kw.train_lora run_identity). The
    calibration answers and prompt must be the ones the model was trained with. Returns what was checked."""
    path = Path(model_dir) / "kw_train_meta.json"
    if not path.is_file():
        return {"checked": False}
    meta = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    want_split = "all" if holdout is None else f"{Path(folds_file).stem}:holdout{holdout}"
    if meta.get("split") and meta["split"] != want_split:
        problems.append(f"split {meta['split']!r}, this file is for {want_split!r}")
    if meta.get("prompt_sha256") and sha256_bytes(Path(prompt_file).read_text(encoding="utf-8").encode("utf-8")) != meta["prompt_sha256"]:
        problems.append(f"--prompt-file is not the training prompt ({meta.get('prompt_file')})")
    if meta.get("user_text") and meta["user_text"] != user_text:
        problems.append("the user text differs from the training one")
    ids_hash = sha256_bytes(json.dumps([r["sample_id"] for r in rows], ensure_ascii=False, sort_keys=True).encode("utf-8"))
    if meta.get("rows_hash") and ids_hash != meta["rows_hash"]:
        problems.append(f"the training-side rows ({len(rows)}) are not the adapter's training rows (n_rows {meta.get('n_rows')})")
    if problems:
        raise CalError("kw_train_meta.json: " + "; ".join(problems))
    return {"checked": True, "split": meta.get("split"), "rows_hash": meta.get("rows_hash")}


def pack(rows, cols, limit):
    """(input_ids, lengths) as numpy int64; refuses empty rows and ids the converter would reject."""
    import numpy as np
    input_ids = np.zeros((len(rows), cols), dtype=np.int64)
    lengths = np.zeros((len(rows),), dtype=np.int64)
    for i, ids in enumerate(rows):
        if not 1 <= len(ids) <= cols:
            raise CalError(f"row {i}: length {len(ids)} outside 1..{cols}")
        if min(ids) < 0 or max(ids) >= limit:
            raise CalError(f"row {i}: token id outside 0..{limit - 1}")
        input_ids[i, :len(ids)] = ids
        lengths[i] = len(ids)
    return input_ids, lengths


def build(args, tok=None):
    """(input_ids, lengths, manifest). The manifest holds no label text."""
    tok = tok or (EXL3Tokenizer(args.model_dir) if args.tokenizer == "exl3"
                  else HFTokenizer(args.tokenizer_json or Path(args.model_dir) / "tokenizer.json"))
    all_rows = load_rows(args.train_file)
    if args.holdout == "none":
        holdout, fold_of = None, None
    else:
        if args.folds_file is None:
            raise CalError("--holdout k needs --folds-file")
        fold_of, _ = load_fold_of(args.folds_file)
        holdout = int(args.holdout)
    rows = select_rows(all_rows, fold_of, holdout)
    if holdout is not None and any(fold_of.get(r["sample_id"]) == holdout for r in rows):
        raise CalError("a held-out row survived the selection")
    user_texts = sorted({r["user_text"] for r in rows})
    if args.user_text is None and len(user_texts) != 1:
        raise CalError(f"the training rows carry {len(user_texts)} user texts; pass --user-text")
    user_text = args.user_text if args.user_text is not None else user_texts[0]
    meta_check = check_against_meta(args.model_dir, rows, args.prompt_file, user_text, holdout, args.folds_file)
    if args.rows_ours > len(rows):
        raise CalError(f"--rows-ours {args.rows_ours} > {len(rows)} training-side rows")
    rng = random.Random(args.seed)
    chosen = rng.sample(rows, args.rows_ours) if args.rows_ours < len(rows) else list(rows)
    system_prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    ours, cut, n_prefix = in_domain_rows(tok, chosen, system_prompt, user_text, args.cols, not args.no_vision_marks)
    general = tok.general_rows(args.rows_general, args.cols) if args.rows_general else []
    if len(general) != args.rows_general:      # the bundled mix gives every source at least one row
        raise CalError(f"--rows-general {args.rows_general} gives {len(general)} rows from the bundled mix; use 0 or 8+")
    tagged = [("ours", r) for r in ours] + [("general", r) for r in general]
    rng.shuffle(tagged)                        # rows 0-4 are the converter's reference rows for its error printout
    input_ids, lengths = pack([r for _, r in tagged], args.cols, tok.limit)
    ours_len = [len(r) for r in ours]
    manifest = {
        "format": "exllamav3 1.6.7 -cd (input_ids + lengths)", "tokenizer": tok.kind, "vocab_limit": tok.limit,
        "rows": len(tagged), "cols": args.cols, "rows_ours": len(ours), "rows_general": len(general),
        "first5_kinds": [k for k, _ in tagged[:5]], "seed": args.seed,
        "train_file_sha256": sha256_file(args.train_file), "train_rows": len(all_rows),
        "folds_file": str(args.folds_file) if args.folds_file else None, "holdout": args.holdout,
        "training_side_rows": len(rows),
        "chosen_ids_sha256": sha256_bytes(json.dumps(sorted(r["sample_id"] for r in chosen)).encode()),
        "prompt_file": Path(args.prompt_file).name, "prompt_sha256": sha256_bytes(Path(args.prompt_file).read_bytes()),
        "user_text_sha256": sha256_bytes(user_text.encode("utf-8")), "vision_marks": not args.no_vision_marks,
        "prefix_tokens": n_prefix, "ours_cut_to_cols": cut, "train_meta": meta_check,
        "ours_tokens": {"sum": sum(ours_len), "min": min(ours_len, default=0), "median": statistics.median(ours_len) if ours_len else 0,
                        "max": max(ours_len, default=0)},
        "general_tokens": sum(len(r) for r in general),
    }
    # The converter accumulates H per token (exllamav3/modules/linear.py 704-720), so the mix is a token mix: the
    # identical prompt prefix counts once per in-domain row, the answers vary, the bundled rows are 2048 wide.
    total = manifest["ours_tokens"]["sum"] + manifest["general_tokens"]
    manifest["token_mix"] = {
        "prefix_repeated": n_prefix * len(ours), "answers": manifest["ours_tokens"]["sum"] - n_prefix * len(ours),
        "general": manifest["general_tokens"], "share_ours": round(manifest["ours_tokens"]["sum"] / total, 4) if total else 0.0}
    return input_ids, lengths, manifest


def parser():
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--model-dir", type=Path, required=True, help="merged bf16 folder (its tokenizer)")
    p.add_argument("--tokenizer", choices=("exl3", "hf"), default="exl3",
                   help="exl3: exllamav3's Tokenizer (conversion host, needed for general rows); hf: tokenizer.json")
    p.add_argument("--tokenizer-json", type=Path, help="with --tokenizer hf (default <model-dir>/tokenizer.json)")
    p.add_argument("--train-file", type=Path, required=True, help="kw.train_lora rows (sample_id, user_text, target)")
    p.add_argument("--folds-file", type=Path)
    p.add_argument("--holdout", default="none", help="fold left out (as in kw.train_lora), or none for the all model")
    p.add_argument("--prompt-file", type=Path, required=True, help="the system prompt the model was trained with")
    p.add_argument("--user-text", help="default: the one user_text of the training rows")
    p.add_argument("--rows-ours", type=int, default=200)
    p.add_argument("--rows-general", type=int, default=50)
    p.add_argument("--cols", type=int, default=2048, help="= the converter's -cc")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-vision-marks", action="store_true", help="drop <|vision_start|><|vision_end|> as well")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True, help="JSON: counts, lengths, hashes (no label text)")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    from safetensors.numpy import save_file
    try:
        input_ids, lengths, manifest = build(args)
    except CalError as e:
        raise SystemExit(f"calibration file not written: {e}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file({"input_ids": input_ids, "lengths": lengths}, str(args.out))
    manifest["out"] = str(args.out)
    manifest["out_sha256"] = sha256_file(args.out)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("rows", "rows_ours", "rows_general", "prefix_tokens", "ours_cut_to_cols",
                                               "token_mix", "out_sha256")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
