"""Which Triton launcher does ExLlamaV3 build again in a process that already has a warm cache? (big-exl3)

Runs inside the organiser's scoring image on a GPU (big/hf_triton_diag.sh), with NO competition data:
synthetic drawn pictures and our own system prompt. One phase per process:

    python triton_diag.py --phase NAME --model DIR --cache DIR --concurrency 8 --images 16 [--lora DIR]

Each phase loads the vision tower and the EXL3 model the way big/exl3gen.py does, runs `--images` pictures
through the dynamic generator (prefill about 1,000 tokens, 48 new tokens, up to `--concurrency` at once) and
prints one line   DIAG {json}   with:
  builds      every call of triton.runtime.build._build (a C launcher compiled because the cache had no
              module for it): name, sha256 of the C source, the _launch signature, the Python call stack
  launchers   every CudaLauncher created (cache hit or not): kernel name, argument types, constexpr names
  cache files before / after, seconds, ok / error
Run it twice with a compiler on the same --cache: the second run's `builds` are the launchers that a shipped
cache cannot cover. Then hide the compiler and run again: `ok` says whether the warm cache is enough.
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import traceback

PROMPT = ("너는 수자원 현장 안전 점검관이다. 사진에서 보이는 위험요인을 코드별로 판단하고, 각 위험에 대해 근거와 예방수칙, "
          "관련 법령 조문을 정해진 JSON 형식으로만 답한다. ") * 24          # about 600 tokens, like system_prompt_v1c_h
USER = "이 현장사진을 평가하고 지정된 JSON 하나만 출력한다."
SIZES = [(640, 480), (480, 640), (1280, 960), (800, 600), (1024, 1024), (1600, 900), (720, 1280), (512, 384)]


def count_files(folder):
    n = 0
    for root, _dirs, files in os.walk(folder):
        n += len(files)
    return n


def draw(index):
    from PIL import Image, ImageDraw
    rng = random.Random(index)
    w, h = SIZES[index % len(SIZES)]
    im = Image.new("RGB", (w, h), tuple(rng.randrange(256) for _ in range(3)))
    d = ImageDraw.Draw(im)
    for _ in range(40):
        x0, y0 = rng.randrange(w), rng.randrange(h)
        d.rectangle([x0, y0, x0 + rng.randrange(20, 200), y0 + rng.randrange(20, 200)],
                    fill=tuple(rng.randrange(256) for _ in range(3)))
    return im


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--phase", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--images", type=int, default=16)
    p.add_argument("--lora", default="")
    p.add_argument("--max-new", type=int, default=48)
    a = p.parse_args(argv)
    os.environ["TRITON_CACHE_DIR"] = a.cache
    os.makedirs(a.cache, exist_ok=True)
    for folder in ("/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/nvidia/lib64", "/usr/lib64-nvidia"):
        if os.path.exists(os.path.join(folder, "libcuda.so.1")):
            os.environ.setdefault("TRITON_LIBCUDA_PATH", folder)
            break
    if a.lora:
        os.environ["EXL3_BC_ATTN"] = "0"
        os.environ["EXL3_BC_GDN"] = "0"
    out = {"phase": a.phase, "concurrency": a.concurrency, "images": a.images, "lora": bool(a.lora),
           "cache_files_before": count_files(a.cache), "builds": [], "launchers": [],
           "cc_on_path": [c for c in ("gcc", "cc", "clang") if any(os.path.exists(os.path.join(d, c))
                                                                    for d in os.environ.get("PATH", "").split(":"))]}
    t0 = time.time()

    import triton.runtime.build as tb
    original_build = tb._build

    def logged_build(name, src, srcdir, *args, **kwargs):
        try:
            text = open(src, encoding="utf-8").read()
        except OSError:
            text = ""
        launch = re.search(r"static void _launch\(([^)]*)\)", text)
        out["builds"].append({
            "name": name, "src_sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
            "launch_args": launch.group(1)[-400:] if launch else None,
            "stack": [f"{f.filename.split('site-packages/')[-1]}:{f.lineno}:{f.name}"
                      for f in traceback.extract_stack()[-16:-1]],
        })
        return original_build(name, src, srcdir, *args, **kwargs)

    tb._build = logged_build
    from triton.backends.nvidia import driver as nvd
    original_launcher = nvd.CudaLauncher.__init__

    def logged_launcher(self, src, metadata):
        fn = getattr(src, "fn", None)
        name = getattr(fn, "__name__", None) or getattr(getattr(fn, "fn", None), "__name__", None)
        sig = {str(k): str(v) for k, v in getattr(src, "signature", {}).items()}
        out["launchers"].append({"kernel": name, "types": [v for v in sig.values() if v != "constexpr"],
                                 "constexpr": [k for k, v in sig.items() if v == "constexpr"]})
        return original_launcher(self, src, metadata)

    nvd.CudaLauncher.__init__ = logged_launcher

    stage = "import"
    try:
        import torch
        from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
        from exllamav3.generator.sampler import ArgmaxSampler
        stage = "vision_load"
        config = Config.from_directory(a.model)
        config.vision_pp.min_pixels, config.vision_pp.max_pixels = 128 * 32 * 32, 384 * 32 * 32
        vision = Model.from_config(config, component="vision")
        vision.load()
        stage = "model_load"
        model = Model.from_config(config)
        cache = Cache(model, max_num_tokens=(a.concurrency * 1900 + 255) // 256 * 256, max_batch_size=a.concurrency)
        model.load()
        tok = Tokenizer.from_config(config)
        if a.lora:
            from exllamav3.model.lora import LoRA
            LoRA.from_directory(model, a.lora)
            for m in model:
                if getattr(m, "bc", None) is not None and hasattr(m, "downs"):
                    m.bc = None
                if isinstance(getattr(m, "multi_gu", None), list):
                    m.multi_gu = [None] * len(m.multi_gu)
        gen = Generator(model=model, cache=cache, tokenizer=tok, max_batch_size=a.concurrency)
        out["load_sec"] = round(time.time() - t0, 1)
        stage = "generate"
        jobs = []
        for i in range(a.images):
            mme = vision.get_image_embeddings(tokenizer=tok, image=draw(i))
            text = (f"<|im_start|>system\n{PROMPT}<|im_end|>\n<|im_start|>user\n{mme.text_alias}{USER}<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n")
            ids = tok.encode(text, encode_special_tokens=True, embeddings=[mme])
            jobs.append(Job(input_ids=ids, max_new_tokens=a.max_new, sampler=ArgmaxSampler(), embeddings=[mme],
                            identifier=i, stop_conditions=[]))
        gen.enqueue(jobs)
        n_tok = 0
        while gen.num_remaining_jobs():
            for r in gen.iterate():
                if r.get("eos"):
                    n_tok += int(r.get("new_tokens", 0))
        out["new_tokens"] = n_tok
        out["ok"] = True
        out["peak_gib"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
    except BaseException as exc:          # the point is to see where it stops
        out["ok"] = False
        out["stage"] = stage
        out["error"] = f"{type(exc).__name__}: {exc}"[:400]
    out["seconds"] = round(time.time() - t0, 1)
    out["cache_files_after"] = count_files(a.cache)
    print("DIAG " + json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
