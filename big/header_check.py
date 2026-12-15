"""Check the Y/N header rule on the ExLlamaV3 generator (branch big-exl3). GPU, a few photos.

    python big/header_check.py --root SUBMISSION_DIR --input BENCH_DIR --n 8 --out RESULT.json [--adapter DIR] [--safe]

Without --adapter (mode "header"):
  A. one pass: the runner's own path, generate() with the thresholds of kw_config.json. P(Y) of the
     8 codes is read at the decision steps inside the generation job and the header is forced from it.
  B. two passes: for every photo and every code k, a separate 1-token job whose prompt is the photo's
     prompt + the header that pass A wrote, up to code k's Y/N slot. Its logits give P(Y) of code k
     under the same earlier decisions. A and B must agree up to kernel noise (decode vs prefill).
  Also: the forced header equals the threshold rule applied to the recorded P(Y) (exact), and the
  answer text starts with that header.
With --adapter (mode "lora"): P(Y) of the same photos without the adapter, then with it (loaded at run
  time). Run once with default exllamav3 settings and once with --safe (EXL3_BC_ATTN=0, EXL3_BC_GDN=0,
  MLP fused decode cleared) to see whether the fused decode paths skip the adapter.
Writes RESULT.json and prints a summary line.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path


def logit(p):
    p = min(max(p, 1e-12), 1 - 1e-12)
    return math.log(p / (1 - p))


def items_of(input_dir, n):
    rows = [json.loads(line) for line in (Path(input_dir) / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    out = []
    for row in rows[:n]:
        out.append((row["image_id"], Path(input_dir) / "images" / f"{row['image_id']}.jpg"))
    return out


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--out", required=True)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--safe", action="store_true")
    parser.add_argument("--max-new", type=int, default=120)
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    sys.path.insert(0, str(root))
    if args.safe:
        os.environ["EXL3_BC_ATTN"] = "0"
        os.environ["EXL3_BC_GDN"] = "0"
    os.environ.setdefault("TMPDIR", "/tmp")
    from kw.rt.config import RuntimeConfig
    from kw.rt import header as kheader
    from kw.rt import vlm as kvlm
    from big import exl3gen

    cfg = RuntimeConfig.load(root / "kw_config.json")
    settings = exl3gen.read_settings(root)
    settings["adapter_dir"] = ""
    t0 = time.time()
    gen = exl3gen.EXL3Generator(cfg, root, settings)
    result = {"mode": "lora" if args.adapter else "header", "safe": args.safe, "load_sec": round(time.time() - t0, 1),
              "n": args.n, "concurrency": gen.concurrency, "notes": gen.notes, "header_plan": exl3gen.STATS.get("header")}
    items = items_of(args.input, args.n)
    plan, thresholds = gen.header, gen.thresholds
    if plan is None or thresholds is None:
        result["ok"] = False
        result["error"] = "header plan or thresholds unavailable: " + "; ".join(gen.notes)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({"ok": False, "error": result["error"]}, ensure_ascii=False))
        return

    t0 = time.time()
    outs = gen.generate(items, args.max_new, None)
    result["pass_a_sec"] = round(time.time() - t0, 2)
    photos = []
    for (image_id, _path), out in zip(items, outs):
        decided = None
        probs = out.header_probs
        if probs is not None:
            decided = {code: probs[code] >= thr for code, thr in zip(plan.codes, thresholds)}
        parsed, _rest = kheader.parse_header(out.text or "", cfg)
        photos.append({"image_id": image_id, "probs_a": probs, "decided_by_rule": decided,
                       "header_in_text": parsed, "text_head": (out.text or "")[:400], "n_new": out.n_new_tokens,
                       "error": out.error})
    result["forced_matches_rule"] = all(p["decided_by_rule"] is not None and p["decided_by_rule"] == p["header_in_text"]
                                        for p in photos)

    if args.adapter:
        from exllamav3.model.lora import LoRA
        lora = LoRA.from_directory(gen.model, str(Path(args.adapter).resolve()))
        result["lora_target_modules"] = len(lora.target_modules)
        if args.safe:
            result["unfused"] = exl3gen.unfuse_for_lora(gen.model)
        outs_l = gen.generate(items, args.max_new, None)
        diffs = []
        for photo, out in zip(photos, outs_l):
            photo["probs_lora"] = out.header_probs
            photo["text_head_lora"] = (out.text or "")[:400]
            if photo["probs_a"] and out.header_probs:
                diffs += [abs(logit(out.header_probs[c]) - logit(photo["probs_a"][c])) for c in plan.codes]
        result["lora_vs_base_logit_diff_max"] = max(diffs) if diffs else None
        result["lora_vs_base_logit_diff_mean"] = sum(diffs) / len(diffs) if diffs else None
    else:
        import torch
        from exllamav3 import Job
        from exllamav3.generator.sampler import ArgmaxSampler
        template = list(plan.template)
        t0 = time.time()
        jobs = []
        for index, ((image_id, path), photo) in enumerate(zip(items, photos)):
            if photo["header_in_text"] is None:
                continue
            tokens = list(template)
            for k, code in enumerate(plan.codes):
                if photo["header_in_text"][code]:
                    tokens[plan.steps[k]] = plan.y_id
            ids, mme = gen.prompt_ids(kvlm.load_image(path))
            for k, step in enumerate(plan.steps):
                prefix = torch.cat([ids, torch.tensor([tokens[:step]], dtype=torch.long)], dim=-1) if step else ids
                jobs.append(Job(input_ids=prefix, max_new_tokens=1, sampler=ArgmaxSampler(), embeddings=[mme],
                                identifier=(index, k), return_logits=True, stop_conditions=[]))
        gen.generator.enqueue(jobs)
        got = {}
        while gen.generator.num_remaining_jobs():
            for r in gen.generator.iterate():
                source = r if "logits" in r else (r.get("held") or {})
                if "logits" in source and r.get("identifier") is not None:
                    lg = source["logits"].float().view(-1, source["logits"].shape[-1])[0]
                    got[r["identifier"]] = (float(lg[plan.y_id]), float(lg[plan.n_id]))
        result["pass_b_sec"] = round(time.time() - t0, 2)
        diffs, flips = [], 0
        for index, photo in enumerate(photos):
            if photo["probs_a"] is None:
                continue
            probs_b = {}
            for k, code in enumerate(plan.codes):
                pair = got.get((index, k))
                if pair is None:
                    continue
                probs_b[code] = kvlm.p_yes(*pair)
                diffs.append(abs(logit(probs_b[code]) - logit(photo["probs_a"][code])))
                flips += (probs_b[code] >= thresholds[k]) != photo["decided_by_rule"][code]
            photo["probs_b"] = probs_b
        result["two_pass_logit_diff_max"] = max(diffs) if diffs else None
        result["two_pass_logit_diff_mean"] = sum(diffs) / len(diffs) if diffs else None
        result["two_pass_decision_flips"] = flips
        result["two_pass_compared"] = len(diffs)
    result["photos"] = photos
    result["ok"] = True
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("photos", "header_plan", "notes")}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
