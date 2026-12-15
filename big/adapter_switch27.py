"""Phase 0-4: can one process run adapter X, unload it, and run adapter Y with exactly the bytes of a fresh Y process?

03_계획/세션_프롬프트_20261130/1_큰모델_안전판_런타임.md 0-4. A text pass after the classification pass (LoRA_cls ->
LoRA_text) has to happen in the same process within the 22-minute gate. ExLlamaV3 1.6.7 applies every loaded
adapter (Linear.forward adds input @ A @ B for each, exllamav3/model/lora.py 35-42), so the runner unloads X
(LoRA.unload, lora.py 215-221) and loads Y. The risk: the generator reuses KV pages by a blake2b hash of their tokens
(generator/pagetable.py 23-28), and the first 512 tokens of every prompt (two 256-token pages of the system prompt)
are the same for every photo. For this hybrid model a cached prefix resumes only where a gated-delta-net checkpoint
was stashed; a prompt shorter than 768 tokens (a photo under about 150 vision tokens) stashes one at token 512, under
the shared hash, so a Y job can resume from X's recurrent state. --reset 1 gives every page a fresh hash
(PageTable.reset_page_table, pagetable.py 374-404) but leaves the checkpoints; --reset 2 also drops them.

GPU (L4), inside an assembled submission folder R (model/, big/, kw/, kw_config.json, exl3_config.json; the
assemble27 output), with the folder's fixed GEMM picks and hgemm pin so kernel choice cannot explain a difference:

    cd R && python -I <repo>/big/adapter_switch27.py run --root R --adapter-y Y --n 32 --images B --out O/fresh1
    cd R && python -I <repo>/big/adapter_switch27.py run --root R --adapter-y Y --n 32 --images B --out O/fresh2
    cd R && python -I <repo>/big/adapter_switch27.py run --root R --adapter-x X --adapter-y Y --reset 0 --n 32 --images B --out O/sw0
    cd R && python -I <repo>/big/adapter_switch27.py run --root R --adapter-x X --adapter-y Y --reset 1 --n 32 --images B --out O/sw1
    cd R && python -I <repo>/big/adapter_switch27.py run --root R --adapter-x X --adapter-y Y --reset 2 --n 32 --images B --out O/sw2
    python <repo>/big/adapter_switch27.py compare O/fresh1/y.jsonl O/fresh2/y.jsonl O/sw0/y.jsonl O/sw1/y.jsonl O/sw2/y.jsonl --out O/compare.json
    # second-pass time for 200 photos (the gate's budget): --n 200 with the switch setting that matched

B is an input folder like bench200 (manifest.jsonl, images/<id>.jpg). Each run writes x.jsonl / y.jsonl (image_id,
text, header_probs per photo: model output, never printed), and run.json (seconds of each pass and of the switch,
prompt and new tokens per pass, recurrent checkpoints before and after the switch, the tune file's new records, the
adapters' sha256). Decision (written before the run): a switch setting is usable only if its y.jsonl equals a fresh Y
process byte for byte, fresh1 == fresh2, and no run recorded new tune records.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def items_from(images, n):
    images = Path(images)
    ids = [json.loads(x)["image_id"] for x in (images / "manifest.jsonl").read_text().splitlines() if x.strip()]
    return [(i, images / "images" / f"{i}.jpg") for i in ids[:n]]


def run_pass(gen, items, max_new, batch_size):
    """The runner's way: plain batches of the config's batch_size (exl3gen plan_batches), each one generate() call."""
    outs = []
    for batch in gen.plan_batches(items, batch_size):
        outs.extend(gen.generate(batch, max_new, None))
    return outs


def rows_of(items, outs):
    return [{"image_id": i, "text": o.text, "header_probs": o.header_probs, "error": getattr(o, "error", None)}
            for (i, _), o in zip(items, outs)]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def sha256_dir(folder):
    h = hashlib.sha256()
    for f in sorted(Path(folder).rglob("*")):
        if f.is_file():
            h.update(f.relative_to(folder).as_posix().encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def recurrent_entries(gen):
    cache = getattr(gen.generator, "recurrent_cache", None)
    return None if cache is None else len(cache)


def switch_adapter(gen, adapter_dir, reset):
    """Unload the generator's adapter, clear shared state as `reset` says, load another one. Returns (seconds, info).

    reset 0: nothing; 1: PageTable.reset_page_table (KV pages get fresh hashes); 2: that, then
    RecurrentCache.prune_stranded, which after the reset drops every gated-delta-net checkpoint (no page is resumable
    any more, cache/recurrent.py 342-358). Without 2, a prompt shorter than 768 tokens stashes its recurrent state at
    token 512, under the hash of the second system-prompt page, which every photo and both adapters share
    (generator/job.py 1508-1516, 1658-1659; RecurrentCache.put never replaces a key, recurrent.py 240-248)."""
    from exllamav3.model.lora import LoRA
    t0 = time.time()
    info = {"recurrent_before": recurrent_entries(gen)}
    gen.lora.unload()
    if reset >= 1:
        gen.generator.pagetable.reset_page_table()
    if reset >= 2 and getattr(gen.generator, "recurrent_cache", None) is not None:
        info["recurrent_pruned"] = gen.generator.recurrent_cache.prune_stranded()
    info["recurrent_after"] = recurrent_entries(gen)
    gen.lora = LoRA.from_directory(gen.model, str(adapter_dir), lora_scaling=float(gen.settings["lora_scaling"]))
    return time.time() - t0, info


def token_counts(stats_calls):
    """Prompt and new tokens of the calls a pass made (exl3gen STATS["calls"]), for a time budget per token."""
    calls = list(stats_calls or [])
    n = sum(c.get("n", 0) for c in calls)
    return {"calls": len(calls), "photos": n,
            "prompt_tokens_mean": round(sum(c.get("prompt_tokens_mean", 0) * c.get("n", 0) for c in calls) / n, 1) if n else None,
            "new_tokens": sum(c.get("new_tokens", 0) for c in calls),
            "seconds": round(sum(c.get("seconds", 0.0) for c in calls), 2)}


def cmd_run(a):
    root = Path(a.root).resolve()
    sys.path.insert(0, str(root))
    first = a.adapter_x or a.adapter_y
    os.environ["KW_EXL3_ADAPTER_DIR"] = str(Path(first).resolve())
    os.environ.setdefault("KW_EXL3_STATS_FILE", str((Path(a.out) / "exl3_stats.json").resolve()))
    from big import exl3gen
    from kw.rt import runner
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = runner.load_config(str(root))
    max_new = int(a.max_new_tokens or cfg.max_new_tokens)
    t0 = time.time()
    gen = exl3gen.load_generator(cfg, str(root))
    report = {"load_sec": round(time.time() - t0, 2), "n": a.n, "reset": a.reset, "max_new_tokens": max_new,
              "adapter_x": a.adapter_x and sha256_dir(a.adapter_x), "adapter_y": sha256_dir(a.adapter_y),
              "concurrency": gen.concurrency, "lora_safe": gen.lora_safe}
    items = items_from(a.images, a.n)
    if a.adapter_x:
        t = time.time()
        rows = rows_of(items, run_pass(gen, items, max_new, int(cfg.batch_size)))
        report["x_sec"] = round(time.time() - t, 2)
        write_rows(out / "x.jsonl", rows)
        report["x_tokens"] = token_counts(exl3gen.STATS.get("calls"))
        seconds, report["switch"] = switch_adapter(gen, a.adapter_y, a.reset)
        report["switch_sec"] = round(seconds, 2)
    calls_before = len(exl3gen.STATS.get("calls", []))
    t = time.time()
    rows = rows_of(items, run_pass(gen, items, max_new, int(cfg.batch_size)))
    report["y_sec"] = round(time.time() - t, 2)
    write_rows(out / "y.jsonl", rows)
    report["y_errors"] = sum(1 for r in rows if r["error"] or r["text"] is None)
    report["y_tokens"] = token_counts(exl3gen.STATS.get("calls", [])[calls_before:])
    report["recurrent_after_y"] = recurrent_entries(gen)
    report["tune_cache"] = exl3gen.STATS.get("tune_cache")
    report["triton_launcher_builds"] = len(exl3gen.STATS.get("triton_launcher_builds", []))
    (out / "run.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("load_sec", "y_sec", "y_errors") if k in report}))
    return 0


def compare(paths):
    """Pairwise: identical bytes, and lines whose text / header_probs differ (counts only)."""
    rows = {p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()] for p in paths}
    out = {}
    for i, a in enumerate(paths):
        for b in paths[i + 1:]:
            ra, rb = rows[a], rows[b]
            out[f"{Path(a).parent.name}~{Path(b).parent.name}"] = {
                "bytes_identical": Path(a).read_bytes() == Path(b).read_bytes(),
                "same_photos": [r["image_id"] for r in ra] == [r["image_id"] for r in rb],
                "text_differs": sum(x["text"] != y["text"] for x, y in zip(ra, rb)),
                "header_probs_differ": sum(x["header_probs"] != y["header_probs"] for x, y in zip(ra, rb))}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True, help="assembled submission folder")
    r.add_argument("--adapter-x", help="adapter of the first pass (omit for a fresh Y process)")
    r.add_argument("--adapter-y", required=True)
    r.add_argument("--reset", type=int, choices=(0, 1, 2), default=0,
                   help="between the passes: 0 nothing, 1 reset the page table, 2 also drop the recurrent checkpoints")
    r.add_argument("--n", type=int, default=32)
    r.add_argument("--images", required=True, help="folder with manifest.jsonl and images/")
    r.add_argument("--max-new-tokens", type=int, help="default: kw_config max_new_tokens")
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("paths", nargs="+")
    c.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a)
    res = compare(a.paths)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
