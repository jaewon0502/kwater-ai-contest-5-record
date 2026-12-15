"""Probe the organiser's scoring image on a Hugging Face Jobs L4 with NO competition data.

Runs inside ghcr.io/jiwoochris/kwater-runtime (the image the scoring server uses) and measures:
  1. GPU, driver, Python, torch, CUDA, whether SDPA flash / mem-efficient kernels exist on this GPU
  2. download + offline install time of the five packages the baseline ships as wheels
     (transformers 4.57.1, peft 0.17.1, accelerate 1.10.1, huggingface-hub 0.36.0, tokenizers 0.22.1),
     installed exactly the way the server does: --no-index --find-links --only-binary=:all:
  3. load time of the PUBLIC base model Qwen/Qwen3-VL-4B-Instruct (pinned revision, Apache-2.0)
  4. generation speed on SYNTHETIC images (deterministic noise, no photos): prefill seconds and
     seconds per decode step for batch 8 / 16, one image size (no padding) versus mixed sizes
     (left padding), at the baseline pixel budget and at 1024 visual tokens.

Nothing from the competition (photos, labels, prompts, adapter, statute file) is used.
The last line printed is  PROBE_RESULT {json}.

Launched by tools/hf_jobs_probe.sh, which passes this file base64-encoded in an env variable.
"""

import json
import os
import platform
import subprocess
import sys
import time

REPO_ID = "Qwen/Qwen3-VL-4B-Instruct"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"   # same revision as the organiser baseline
PACKAGES = ["transformers==4.57.1", "peft==0.17.1", "accelerate==1.10.1", "huggingface-hub==0.36.0",
            "tokenizers==0.22.1"]
WORK = os.environ.get("PROBE_WORK", "/tmp/probe")
RESULT = {}


def sh(cmd):
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def section(name):
    print(f"\n===== {name} =====", flush=True)


def step_env():
    section("environment")
    import torch
    _, smi = sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
    env = {
        "nvidia_smi": smi,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        env["device"] = torch.cuda.get_device_name(0)
        env["capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
        env["bf16"] = torch.cuda.is_bf16_supported()
        for name in ("is_flash_attention_available",):
            fn = getattr(torch.backends.cuda, name, None)
            env[name] = bool(fn()) if fn else None
        env["flash_sdp_enabled"] = torch.backends.cuda.flash_sdp_enabled()
        env["mem_efficient_sdp_enabled"] = torch.backends.cuda.mem_efficient_sdp_enabled()
    _, mem = sh("free -g | head -2")
    env["free_g"] = mem
    _, pre = sh(f"{sys.executable} -m pip list 2>/dev/null | grep -iE '^(torch|transformers|accelerate|tokenizers|huggingface)'")
    env["preinstalled"] = pre
    print(json.dumps(env, ensure_ascii=False, indent=1), flush=True)
    RESULT["env"] = env


def step_install():
    section("wheel download + offline install (server style)")
    wheels = f"{WORK}/wheelhouse"
    venv = f"{WORK}/venv"
    os.makedirs(wheels, exist_ok=True)
    t = time.time()
    rc, out = sh(f"{sys.executable} -m pip download --only-binary=:all: --no-deps -d {wheels} " + " ".join(PACKAGES))
    t_download = time.time() - t
    print(out[-1500:], flush=True)
    t = time.time()
    rc_venv, out_venv = sh(f"{sys.executable} -m venv --system-site-packages --without-pip {venv}")
    rc2, out2 = sh(f"{sys.executable} -m pip --python {venv}/bin/python install --no-index --find-links {wheels} "
                   f"--only-binary=:all: --no-deps --no-cache-dir " + " ".join(PACKAGES))
    t_install = time.time() - t
    print(out_venv[-500:], out2[-1500:], flush=True)
    RESULT["install"] = {"download_rc": rc, "download_sec": round(t_download, 1), "install_rc": rc2,
                         "install_sec": round(t_install, 1), "venv_rc": rc_venv}
    return f"{venv}/bin/python"


INNER = r'''
import json, os, sys, time
import numpy as np
import torch
from PIL import Image
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
import transformers, peft, accelerate, tokenizers, huggingface_hub

repo, rev, work = sys.argv[1], sys.argv[2], sys.argv[3]
out = {"versions": {"transformers": transformers.__version__, "peft": peft.__version__,
                    "accelerate": accelerate.__version__, "tokenizers": tokenizers.__version__,
                    "huggingface_hub": huggingface_hub.__version__, "torch": torch.__version__}}
t = time.time()
path = snapshot_download(repo, revision=rev, local_dir=f"{work}/base_model")
out["download_sec"] = round(time.time() - t, 1)
os.environ["HF_HUB_OFFLINE"] = "1"

torch.cuda.synchronize(); t = time.time()
model = Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0},
                                                        attn_implementation="sdpa")
model.eval(); torch.cuda.synchronize()
out["load_sec"] = round(time.time() - t, 1)
out["weights_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)

def synthetic(h, w, seed):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size=(h // 8 + 1, w // 8 + 1, 3), dtype=np.uint8)
    return Image.fromarray(base).resize((w, h), Image.BILINEAR)

PROMPT = "사진에 보이는 물체를 한 문장으로 설명하라."
SIZES_MIXED = [(666, 888), (480, 640), (768, 1024), (600, 800), (1080, 1440), (720, 960), (900, 1200), (540, 720)]

def run(max_pixels, batch, mixed, new_tokens):
    proc = AutoProcessor.from_pretrained(path, min_pixels=128*32*32, max_pixels=max_pixels)
    proc.image_processor.size = {"shortest_edge": 128*32*32, "longest_edge": max_pixels}
    proc.tokenizer.padding_side = "left"
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prefix = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    sizes = [SIZES_MIXED[i % len(SIZES_MIXED)] if mixed else (666, 888) for i in range(batch)]
    imgs = [synthetic(h, w, i) for i, (h, w) in enumerate(sizes)]
    enc = proc(text=[prefix] * batch, images=imgs, padding=True, return_tensors="pt").to("cuda")
    lens = enc["attention_mask"].sum(1).tolist()
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    with torch.inference_mode():
        t = time.time()
        model.generate(**enc, do_sample=False, max_new_tokens=1, min_new_tokens=1)
        torch.cuda.synchronize(); prefill = time.time() - t
        t = time.time()
        model.generate(**enc, do_sample=False, max_new_tokens=new_tokens, min_new_tokens=new_tokens)
        torch.cuda.synchronize(); total = time.time() - t
    step = (total - prefill) / max(1, new_tokens - 1)
    return {"max_pixels": max_pixels, "batch": batch, "mixed_sizes": mixed, "new_tokens": new_tokens,
            "input_len_min": min(lens), "input_len_max": max(lens), "padded": min(lens) != max(lens),
            "prefill_sec": round(prefill, 3), "total_sec": round(total, 2), "sec_per_step": round(step, 4),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}

run(384*32*32, 2, False, 8)   # warm-up, not recorded
cases = []
for max_pixels in (384*32*32, 1024*32*32):
    for batch in (8, 16):
        for mixed in (False, True):
            try:
                cases.append(run(max_pixels, batch, mixed, 128))
            except torch.cuda.OutOfMemoryError as e:
                cases.append({"max_pixels": max_pixels, "batch": batch, "mixed_sizes": mixed, "error": "OOM"})
                torch.cuda.empty_cache()
            print(json.dumps(cases[-1]), flush=True)
out["generation"] = cases
print("INNER_RESULT " + json.dumps(out), flush=True)
'''


def step_model(python):
    section("public base model: download, load, synthetic generation")
    script = f"{WORK}/inner.py"
    with open(script, "w", encoding="utf-8") as handle:
        handle.write(INNER)
    proc = subprocess.run([python, script, REPO_ID, REVISION, WORK], capture_output=True, text=True,
                          env={**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"})
    print(proc.stdout[-6000:], proc.stderr[-4000:], flush=True)
    for line in proc.stdout.splitlines():
        if line.startswith("INNER_RESULT "):
            RESULT["model"] = json.loads(line[len("INNER_RESULT "):])
    RESULT["model_rc"] = proc.returncode


def main():
    t0 = time.time()
    os.makedirs(WORK, exist_ok=True)
    for step in (step_env,):
        try:
            step()
        except Exception as exc:  # keep going: every number we get is useful
            RESULT.setdefault("errors", []).append(f"{step.__name__}: {exc!r}")
    try:
        python = step_install()
        step_model(python)
    except Exception as exc:
        RESULT.setdefault("errors", []).append(f"install/model: {exc!r}")
    RESULT["wall_sec"] = round(time.time() - t0, 1)
    print("PROBE_RESULT " + json.dumps(RESULT, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
