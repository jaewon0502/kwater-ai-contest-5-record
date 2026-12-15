"""bf16 header-probability validation for LoRA_cls_v2 adapters (analysis lines first) and, with --no-prefix, for v1h
adapters, so b0 / c0 / candidates of one fold are measured by the same code (prereg_C5.md).

    python -m kw.infer_cls_v2 --model DIR --adapter RUN/epoch-3 --train-file data/train_fmt/v1h_v1c/train.jsonl \
        --folds-file splits/folds_v1_k3_seed42.json --fold 0 --out OUT [--no-prefix] [--batch-size 8] [--images jpeg]

As the runtime does (kw.cls_v2_format, cls_v2-2): phase 1 generates the analysis and region lines greedily, at most
PREFIX_TOKEN_CAP tokens, stopping at the second newline; when they are not closed, close_prefix's text is forced.
Phase 2 continues from exactly those tokens (prompt + generated + forced, no re-tokenisation) and generates the 8
header lines greedily. With --no-prefix phase 1 is skipped (v1h adapters: header from the first token). P(Y) of each code is kw.rt.vlm.p_yes(logit " Y", logit " N") at header start + decision step, the same
number kw.infer_val records. A photo whose generated header does not parse gets header_probs null (counted).
OUT/raw.jsonl lines {"image_id", "sample_id", "header_probs", "prefix", "header_text"} read by tools/next27_compare.py
and tools/cls_v2_gate.py; OUT/summary.json has counts and seconds. The prompt, user text and pixels come from the
adapter's kw_train_meta.json (prompt sha256 checked). Dev-only (not shipped).

Decision-step dump (B200 return outputs C3; KW_HIDDEN_DUMP=0 turns it off, any other value or unset = on). Every
raw.jsonl line also gets "yn_logits" {code: [logit " Y", logit " N"]} (the scores at each code's decision step; codes
past the generated length left out; the last key, so the other keys keep their place) whether the dump is on or off.
On a line whose header did not parse (header_probs null) the steps need not be Y/N tokens: readers drop those rows.
With the dump on, a forward pre-hook on the output head (lm_head) keeps the head's input at the last position of every
phase-2 step: the final-norm hidden state on the greedy path. After raw.jsonl, summary.json and the stdout line are
written, and without touching any of them:
    OUT/hidden_dec.npy       float16 [n, 9, H], raw.jsonl order. Row 0 = step 0 of phase 2 (end of the prompt and
                             prefix, before any header token), row 1 + j = the step that emits code j's Y/N token; NaN
                             where that step is past the generated tokens. Photos whose header did not parse stay
                             (parsed false); a photo that ended its turn before its header was complete is one of
                             them, and its later rows are states computed on padding.
    OUT/hidden_dec_ids.json  sample_id and parsed per row, row names, step of each row, y_id / n_id, adapter, fold.
                             Written last: no ids file = an incomplete dump (ignore the others).
    OUT/hidden_meta.json     shape, the self-check (stored float16 rows @ lm_head.weight[[y, n]].T against the scores
                             of the same steps: max abs diff), non-finite count, transformers version.
All or nothing per run: any failure (head not found, hook error, a batch whose captured steps do not match its scores,
a write error) drops the whole dump: none of the three files is left (nor a .part) and OUT/hidden_error.json says why.
The dump never changes the return code, raw.jsonl (apart from yn_logits), summary.json or stdout; an exception from
model.generate itself propagates as before (the hook is removed first).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from kw import cls_v2_format as clsfmt
from kw import paths
from kw.rt import header, vlm
from kw.train_lora import ID_PREFIX, ImageLocator, load_fold_of, load_rows, sdp_from_env

HEADER_LINES = len(header.header_codes())


def image_id(sample_id):
    return hashlib.md5((ID_PREFIX + sample_id).encode("utf-8")).hexdigest()


def read_meta(adapter):
    meta = json.loads((Path(adapter) / "kw_train_meta.json").read_text(encoding="utf-8"))
    prompt = paths.REPO / "prompts" / meta["prompt_file"]
    text = prompt.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != meta["prompt_sha256"]:
        raise SystemExit(f"{prompt}: 어댑터 메타의 프롬프트 sha256 과 다릅니다")
    return meta, text


def cut_prefix(pieces, special):
    """(tokens to keep, their text) of phase 1: up to and including the token that brings the second newline, or up
    to the first special token (end of turn), whichever comes first."""
    text, newlines = "", 0
    for i, piece in enumerate(pieces):
        if piece in special:
            return i, text
        text += piece
        newlines += piece.count("\n")
        if newlines >= 2:
            return i + 1, text
    return len(pieces), text


def split_generated(pieces, no_prefix):
    """(header start index in the generated tokens, prefix text) from the decoded pieces, or (None, text) when the
    two prefix lines never closed. pieces: the decoded text of each generated token."""
    if no_prefix:
        return 0, ""
    text, newlines = "", 0
    for i, piece in enumerate(pieces):
        text += piece
        newlines += piece.count("\n")
        if newlines >= 2:
            if not text.endswith("\n") or newlines > 2:
                return None, text
            return i + 1, text
    return None, text


def probs_from(pieces, scores_yn, start, steps):
    """({code: P(Y)} or None, header text) from the generated pieces and the (y, n) logits of every generated token."""
    if start is None or start + steps[-1] >= len(pieces):
        return None, None
    head_text = "".join(pieces[start:])
    decided, _rest = header.parse_header(head_text)
    if decided is None:
        return None, head_text
    return {code: vlm.p_yes(*scores_yn[start + s]) for code, s in zip(header.header_codes(), steps)}, head_text


def _logit_fields(probs):
    """B200 Gemini plan 6: header_logits (log-odds of each header probability, the Y-vs-N logit gap, clipped at +-30)
    and p_none_indep (product of 1 - p over the codes: no hazard if the codes were independent). Extra keys; readers of
    header_probs are unchanged. Nothing when the header did not parse."""
    import math
    if not probs:
        return {}
    eps = math.exp(-30)
    logits = {c: round(math.log(min(max(p, eps), 1 - eps) / (1 - min(max(p, eps), 1 - eps))), 5) for c, p in probs.items()}
    none = 1.0
    for p in probs.values():
        none *= 1.0 - p
    return {"header_logits": logits, "p_none_indep": round(none, 6)}


def _yn_logits(yn, steps):
    """raw.jsonl "yn_logits": {code: [y, n]} at each code's decision step (header start 0 in phase 2), the plain floats
    of the scores (null if not finite); codes whose step is past the generated tokens are left out. {} on any error."""
    try:
        return {code: [v if math.isfinite(v) else None for v in (float(yn[s][0]), float(yn[s][1]))]
                for code, s in zip(header.header_codes(), steps) if s < len(yn)}
    except Exception:  # noqa: BLE001 - an extra key must never stop the pass
        return {}


# ---- decision-step hidden-state dump (C3) ---------------------------------------------------------------------------
HIDDEN_ENV = "KW_HIDDEN_DUMP"           # "0" = off; unset or anything else = on
HIDDEN_FILES = ("hidden_dec.npy", "hidden_meta.json", "hidden_dec_ids.json")    # written in this order: ids last = complete
HIDDEN_ERROR = "hidden_error.json"
HIDDEN_WHAT = "lm_head input (final-norm hidden), last position, greedy phase-2 path"
PART = ".part"


def hidden_dump_requested(environ=None):
    return (os.environ if environ is None else environ).get(HIDDEN_ENV, "1").strip() != "0"


def _output_head(model):
    """The module that turns the final-norm hidden state into vocabulary logits: model.get_output_embeddings() (a PEFT
    wrapper passes it through) or, when that raises or gives None, the module named lm_head nearest the top of
    model.named_modules(). LookupError when there is none."""
    try:
        head = model.get_output_embeddings()
    except Exception:  # noqa: BLE001
        head = None
    if head is not None:
        return head
    named = [(name.count("."), name, module) for name, module in model.named_modules()
             if name.rsplit(".", 1)[-1] == "lm_head"]
    if not named:
        raise LookupError("no output head: get_output_embeddings() gave nothing and no module is named lm_head")
    return min(named, key=lambda t: t[:2])[2]


def hidden_rows(H_batch, b, steps):
    """float16 [1 + len(steps), H] of photo b from the captured states H_batch [B, T, H] (one per generated step):
    row 0 = step 0 (end of the prompt and prefix, before any header token), row 1 + j = steps[j]; NaN where the step
    is not below T."""
    import numpy as np
    H_batch = np.asarray(H_batch)
    rows = np.full((1 + len(steps), H_batch.shape[2]), np.nan, dtype=np.float16)
    for i, s in enumerate([0, *steps]):
        if 0 <= s < H_batch.shape[1]:
            rows[i] = H_batch[b, s]
    return rows


def _last_state(x):
    """Last position of the head's input, float16, a copy on the same device (no host sync)."""
    import torch
    return x[:, -1, :].detach().to(dtype=torch.float16, copy=True)


def _short(exc):
    return f"{type(exc).__name__}: {exc}"[:300]


class _Capture:
    """Forward pre-hook (with_kwargs=True) on the output head: while active, keeps _last_state of the head's input at
    every call (one call per generated step). Never changes the input (returns None) and never raises: the first
    error is kept in .failed."""
    def __init__(self):
        self.buf, self.failed, self.active = [], None, False

    def __call__(self, module, args_, kwargs_):
        try:
            if self.active:
                self.buf.append(_last_state(args_[0] if args_ else kwargs_["input"]))
        except Exception as exc:  # noqa: BLE001
            if self.failed is None:
                self.failed = _short(exc)
        return None


class _HiddenDump:
    """State of one run's dump. Every method catches its own errors; the first error turns the dump off for the rest
    of the run (no hook in later batches) and finish() then writes hidden_error.json instead of the files."""
    def __init__(self, requested):
        self.requested = self.on = requested
        self.errors, self.rows, self.head, self.wyn, self.cap = [], [], None, None, _Capture()
        self.recon_max, self.n_compared, self.n_nonfinite, self.n_past_end, self.n_misaligned = None, 0, 0, 0, 0

    def fail(self, where, why):
        self.errors.append(f"{where}: {why}")
        self.on, self.rows = False, []

    def setup(self, model, y_id, n_id):
        if not self.on:
            return
        try:
            self.head = _output_head(model)
            self.wyn = self.head.weight[[y_id, n_id]].detach().float().cpu().numpy()       # [2, H]
        except Exception as exc:  # noqa: BLE001
            self.fail("output head", _short(exc))

    def hook(self):
        """Hook handle for one phase-2 generate, or None (dump off)."""
        if not self.on:
            return None
        try:
            self.cap.buf, self.cap.failed, self.cap.active = [], None, True
            return self.head.register_forward_pre_hook(self.cap, with_kwargs=True)
        except Exception as exc:  # noqa: BLE001
            self.cap.active = False
            self.fail("hook", _short(exc))
            return None

    def unhook(self, handle):
        self.cap.active = False                    # a hook that could not be removed stays inert
        try:
            handle.remove()
        except Exception as exc:  # noqa: BLE001
            self.fail("hook removal", _short(exc))

    def take(self, out, steps, y_id, n_id, n_photos, batch):
        """After a phase-2 generate: one hidden_rows per photo of the batch (raw.jsonl order) and the self-check of
        those rows against out.scores. A batch whose captured steps do not match its scores ends the dump."""
        try:
            if not self.on:
                return
            import numpy as np
            import torch
            T = len(out.scores)
            if self.cap.failed is not None or len(self.cap.buf) != T:
                self.n_misaligned += 1
                self.fail(f"batch {batch}", f"{len(self.cap.buf)} captured steps for {T} scores"
                          + (f", hook error {self.cap.failed}" if self.cap.failed else ""))
                return
            Hb = torch.stack(self.cap.buf, 1).cpu().numpy()                                  # [B, T, H] float16
            if Hb.shape[0] != n_photos or Hb.shape[2] != self.wyn.shape[1]:
                raise ValueError(f"captured {tuple(Hb.shape)} for {n_photos} photos, head width {self.wyn.shape[1]}")
            kept = [i for i, s in enumerate([0, *steps]) if s < T]
            scores = np.stack([out.scores[([0, *steps])[i]][:, [y_id, n_id]].float().cpu().numpy() for i in kept], 1)
            rows = [hidden_rows(Hb, b, steps) for b in range(n_photos)]
            with np.errstate(all="ignore"):
                for b in range(n_photos):
                    stored = rows[b][kept].astype(np.float32)
                    self.n_nonfinite += int(stored.size - np.isfinite(stored).sum())
                    diff = np.abs(stored @ self.wyn.T - scores[b])
                    diff = diff[np.isfinite(diff)]
                    if diff.size:
                        top = float(diff.max())
                        self.recon_max = top if self.recon_max is None else max(self.recon_max, top)
                        self.n_compared += int(diff.size)
            self.n_past_end += n_photos * (len(steps) + 1 - len(kept))
            self.rows.extend(rows)
        except Exception as exc:  # noqa: BLE001
            self.fail(f"batch {batch}", _short(exc))
        finally:
            self.cap.buf = []

    def _counts(self):
        return {"recon_max_abs_diff_vs_scores": self.recon_max, "recon_n_compared": self.n_compared,
                "n_nonfinite": self.n_nonfinite, "n_rows_past_end": self.n_past_end,
                "n_batches_misaligned": self.n_misaligned, "transformers": _version("transformers"),
                "torch": _version("torch")}

    def finish(self, out_dir, records, steps, y_id, n_id, args):
        """After raw.jsonl, summary.json and the stdout line: the three files, or hidden_error.json. Never raises."""
        if not self.requested:
            return
        try:
            import warnings
            with warnings.catch_warnings():        # nothing new on stderr either (the caller keeps 2>&1 | tail -n 3)
                warnings.simplefilter("ignore")
                self._write(Path(out_dir), records, steps, y_id, n_id, args)
        except Exception:  # noqa: BLE001
            pass

    def _write(self, out_dir, records, steps, y_id, n_id, args):
        try:
            if self.errors or not self.on:
                raise RuntimeError("; ".join(self.errors[:5]) or "dump turned off")
            if len(self.rows) != len(records) or not records:
                raise RuntimeError(f"{len(self.rows)} hidden rows for {len(records)} records")
            import numpy as np
            arr = np.stack(self.rows)
            ids = {"sample_id": [r["sample_id"] for r in records],
                   "parsed": [r.get("header_probs") is not None for r in records],
                   "rows": ["pre_header", *header.header_codes()], "steps": [0, *steps], "y_id": y_id, "n_id": n_id,
                   "dtype": str(arr.dtype), "adapter": str(args.adapter), "fold": args.fold,
                   "no_prefix": bool(args.no_prefix)}
            meta = {"shape": list(arr.shape), "what": HIDDEN_WHAT, **self._counts()}
            (out_dir / HIDDEN_FILES[2]).unlink(missing_ok=True)       # an earlier run's ids never vouch for new rows
            part = out_dir / (HIDDEN_FILES[0] + PART)
            with part.open("wb") as handle:
                np.save(handle, arr)
            os.replace(part, out_dir / HIDDEN_FILES[0])
            for name, obj in zip(HIDDEN_FILES[1:], (meta, ids)):
                part = out_dir / (name + PART)
                part.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
                os.replace(part, out_dir / name)
            (out_dir / HIDDEN_ERROR).unlink(missing_ok=True)          # left by an earlier run in this folder
        except Exception as exc:  # noqa: BLE001
            for name in HIDDEN_FILES:
                for path in (out_dir / name, out_dir / (name + PART)):
                    try:
                        path.unlink(missing_ok=True)
                    except Exception:  # noqa: BLE001
                        pass
            try:
                err = {"error": _short(exc), "errors": self.errors[:20], **self._counts()}
                (out_dir / HIDDEN_ERROR).write_text(json.dumps(err, ensure_ascii=False, indent=1) + "\n",
                                                    encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass


def _version(module):
    try:
        return __import__(module).__version__
    except Exception:  # noqa: BLE001
        return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--train-file", type=Path, default=paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl")
    p.add_argument("--folds-file", type=Path, required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--images", choices=("jpeg", "png"), default="jpeg")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-prefix", action="store_true", help="v1h 어댑터: 머리줄이 첫 토큰부터")
    p.add_argument("--max-prefix-tokens", type=int, default=clsfmt.PREFIX_TOKEN_CAP)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    meta, system_prompt = read_meta(args.adapter)
    fold_of, _n = load_fold_of(args.folds_file)
    rows = [r for r in load_rows(args.train_file) if fold_of.get(r["sample_id"]) == args.fold]
    if args.limit:
        rows = rows[:args.limit]
    locator = ImageLocator(args.images)
    sdp_from_env()
    model, processor = vlm.load_model(args.model, args.adapter, meta["min_pixels"], meta["max_pixels"],
                                      allow_cpu=args.allow_cpu, device=args.device)
    model.eval()
    tok = processor.tokenizer
    tok.padding_side = "left"
    model_type = vlm.model_type_of(model)
    steps, (y_id, n_id) = header.decision_steps(tok), header.yn_token_ids(tok)
    device = next(model.parameters()).device
    extra = vlm.chat_template_kwargs(model_type)

    class Newlines(StoppingCriteria):
        """Stops a sequence once its generated text holds `need` newlines (or ends its turn)."""
        def __init__(self, prompt_len, need):
            self.prompt_len, self.need = prompt_len, need

        def __call__(self, input_ids, scores, **kwargs):
            done = []
            for seq in input_ids:
                text = tok.decode(seq[self.prompt_len:], skip_special_tokens=False)
                done.append(text.count("\n") >= self.need or any(t in text for t in special))
            return torch.tensor(done, device=input_ids.device)

    special = {t for t in (tok.eos_token, tok.pad_token, "<|im_end|>") if t}
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    header_len = header.header_token_count(tok)
    hid = _HiddenDump(hidden_dump_requested())                  # C3 dump; guarded throughout, see the module notes
    hid.setup(model, y_id, n_id)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    records, missing, forced_n = [], 0, 0
    for start in range(0, len(rows), args.batch_size):
        batch_rows = rows[start:start + args.batch_size]
        texts, images = [], []
        for r in batch_rows:
            messages = [{"role": "system", "content": system_prompt},
                        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": meta["user_text"]}]}]
            texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **extra))
            images.append(vlm.load_image(locator.path(r)))
        inputs = processor(text=texts, images=images, return_tensors="pt", padding=True).to(device)
        prompt_len = inputs["input_ids"].shape[1]
        prompts = [inputs["input_ids"][b][inputs["attention_mask"][b].bool()].tolist() for b in range(len(batch_rows))]
        conts, prefixes = [[] for _ in batch_rows], [None for _ in batch_rows]
        if not args.no_prefix:                                   # phase 1: the two prefix lines
            with torch.no_grad():
                out1 = model.generate(**inputs, max_new_tokens=args.max_prefix_tokens, do_sample=False,
                                      stopping_criteria=StoppingCriteriaList([Newlines(prompt_len, 2)]))
            for b in range(len(batch_rows)):
                ids = [int(t) for t in out1[b, prompt_len:]]
                keep, text = cut_prefix([tok.decode([t], skip_special_tokens=False) for t in ids], special)
                forced = clsfmt.close_prefix(text)
                forced_n += bool(forced)
                conts[b] = ids[:keep] + (tok.encode(forced, add_special_tokens=False) if forced else [])
                prefixes[b] = text + forced
        seqs = [prompts[b] + conts[b] for b in range(len(batch_rows))]
        width = max(len(x) for x in seqs)
        ids2 = torch.tensor([[pad_id] * (width - len(x)) + x for x in seqs], device=device)
        mask2 = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in seqs], device=device)
        inputs2 = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
        hook_handle = hid.hook()
        try:
            with torch.no_grad():                                # phase 2: the header, read at the decision steps
                out = model.generate(input_ids=ids2, attention_mask=mask2, **inputs2, max_new_tokens=header_len + 2,
                                     do_sample=False, output_scores=True, return_dict_in_generate=True)
        finally:
            if hook_handle is not None:
                hid.unhook(hook_handle)
        gen = out.sequences[:, width:]
        for b, r in enumerate(batch_rows):
            ids = [int(t) for t in gen[b]]
            pieces = [tok.decode([t], skip_special_tokens=False) for t in ids]
            yn = [(float(out.scores[k][b, y_id]), float(out.scores[k][b, n_id])) for k in range(len(ids))]
            probs, head_text = probs_from(pieces, yn, 0, steps)
            missing += probs is None
            rec = {"image_id": image_id(r["sample_id"]), "sample_id": r["sample_id"], "header_probs": probs,
                   "prefix": prefixes[b], "header_text": head_text, **_logit_fields(probs)}
            rec["yn_logits"] = _yn_logits(yn, steps)            # the last key: the others keep their place
            records.append(rec)
        hid.take(out, steps, y_id, n_id, len(batch_rows), start // args.batch_size)
    with (args.out / "raw.jsonl").open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {"n": len(records), "n_missing_header_probs": missing, "n_prefix_forced": forced_n,
               "no_prefix": args.no_prefix, "fold": args.fold, "adapter": str(args.adapter),
               "seconds": round(time.perf_counter() - started, 1), "batch_size": args.batch_size}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)
    hid.finish(args.out, records, steps, y_id, n_id, args)    # after every existing output; never raises
    return 0


if __name__ == "__main__":
    sys.exit(main())
