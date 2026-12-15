"""ExLlamaV3 generator for the large-model feasibility test (branch big-exl3).

Question it answers (02_검증/큰모델_실행가능성.md): can a 27B model quantised to ~4 bits run under the
scoring limits, with our header rule on top? Not shipped in any submission yet.

Same Generator protocol as kw.rt.vlm (contract C10), so kw.rt.runner, post-processing and the format
checks run unchanged:
    plan_batches(items, batch_size) -> [[item, ...], ...]
    generate(batch, max_new_tokens, max_time) -> [GenOut, ...]

Header rule (contract C9), the same arithmetic as kw.rt.vlm's ProbeHook + ForceHook:
    at the decision step of each header code, P(Y) = p_yes(logit " Y", logit " N") (float64),
    " Y" is written when P(Y) >= the code's threshold, " N" otherwise; every other header token is the
    template token (kw.rt.header.header_template_ids). The model then writes the JSON body after that
    fixed header. Here the hook is HeaderJob.receive_logits, which exllamav3's dynamic generator calls
    once per token of the job, with that job's logits, before sampling ("one pass": the decision is read
    and forced inside the same generation job).

Everything else
* Photos: kw.rt.vlm.load_image (EXIF orientation, RGB), resized by exllamav3's Qwen smart-resize with the
  configured min/max pixels (cfg.min_pixels / cfg.max_pixels, 384 x 32 x 32 by default = at most 384 tokens).
* Prompt: the Qwen3.5/3.8 chat template with thinking off, written out (no transformers):
  <|im_start|>system\\n{prompt}<|im_end|>\\n<|im_start|>user\\n{image}{user text}<|im_end|>\\n
  <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n
* Decoding: greedy. A job ends at end-of-turn, or is cancelled as soon as its JSON object closes
  (kw.rt.vlm.JsonCloseTracker), or at max_new_tokens, or when max_time runs out (hit_cap).
* Concurrency: one generate() call enqueues all its photos; the dynamic generator decodes up to
  `concurrency` of them at a time (continuous batching inside the call).
* Triton: exllamav3 runs its prefill attention and the gated-delta-net kernels through Triton, and Triton
  builds a small C launcher per kernel with a C compiler on first use. The scoring image has no compiler,
  so a kernel cache filled beforehand in the same software stack is shipped as one tar file and unpacked
  into TRITON_CACHE_DIR before exllamav3 is imported; TRITON_LIBCUDA_PATH is set so Triton does not run
  /sbin/ldconfig. Launcher builds that still happen are counted (stats "triton_launcher_builds").

Settings: exl3_config.json next to main.py (kw_config.json refuses unknown keys), KW_EXL3_<KEY> overrides.
"""

import json
import math
import os
import shutil
import tarfile
import time
from pathlib import Path

from kw.rt.generator import GenOut, chunk
from kw.rt import vlm as kvlm

CONFIG_NAME = "exl3_config.json"
DEFAULTS = {
    "model_dir": "model",          # EXL3 folder (config.json, *.safetensors, tokenizer.json, preprocessor_config.json)
    "adapter_dir": "",             # PEFT LoRA folder; "" = none
    "lora_scaling": 1.0,
    "concurrency": 8,              # jobs decoded at once (exllamav3 Generator max_batch_size)
    "cache_tokens": 0,             # 0 = concurrency * (prompt + max_new_tokens) rounded up to 256
    "prompt_tokens_estimate": 1200,
    "max_chunk_size": 2048,
    "triton_cache_tar": "triton_cache.tar",   # "" = none
    "stats_file": "",              # where to write the run statistics (JSON); "" = $TMPDIR/exl3_stats.json
    # exllamav3 1.6.7 adds LoRA in Linear.forward only. Its fused decode paths (graph-captured attention
    # BC_ATTN, gated-delta-net BC_GDN, the MLP's BC_GatedMLP and fused gate/up MultiLinear) skip that, so
    # with an adapter the decode steps (the header Y/N tokens among them) would run on the base weights.
    # lora_safe turns those paths off: EXL3_BC_ATTN=0, EXL3_BC_GDN=0 and EXL3_QKV_SLICE=0 before import;
    # after load the MLP bc / multi_gu and the attention q/k/v(/g) bundles (multi_qkv, multi_qg, multi_kv:
    # used at decode, bsz * len <= 32, whatever BC_ATTN says) are cleared. Only acts when adapter_dir is set.
    "lora_safe": True,
    "lora_count": False,           # count Linear.apply_lora calls per module (decode-sized vs larger): coverage check
    # Header decisions read only the " Y" / " N" rows of lm_head. With a file here (safetensors holding "rows",
    # shape (2, hidden), the original bf16 rows of those two tokens, and "ids" = [y_id, n_id]), the two logits are
    # recomputed exactly from the final hidden state, so the quantized head's error leaves the decision. "" = off.
    "exact_yn_head": "",
    # ExLlamaV3 picks each EXL3 GEMM kernel (tile shape, grid) per process by timing candidates, and saves the
    # picks to coop_autotune_v1.bin (exllamav3_ext/quant/coop_autotune.cu:83-127). Without a saved file every run
    # re-times and the fp16 rounding of the outputs differs run to run (11/29 rehearsal: 15 of 200 lines). With a
    # shipped file here (in the folder), it is copied to $TMPDIR and EXLLAMAV3_TUNE_CACHE points at the copy, so
    # every key it holds is reused; keys tuned anyway during the run are counted and reported. "" = no file.
    "tune_cache": "",
    # Cache warm-up only: no JSON-close cancel and no stop tokens, so every job runs to max_new_tokens and the
    # long-sequence kernel shapes reach the Triton cache. Never for a scored run.
    "warm_no_stop": False,
}
PAGE = 256
LIBCUDA_DIRS = ("/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/nvidia/lib64", "/usr/local/nvidia/lib",
                "/usr/lib64-nvidia", "/usr/local/cuda/compat", "/usr/lib/wsl/lib")

STATS = {"triton_launcher_builds": [], "triton_cache_files_shipped": 0, "calls": []}


def read_settings(root):
    values = dict(DEFAULTS)
    path = Path(root) / CONFIG_NAME
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        unknown = sorted(set(data) - set(DEFAULTS))
        if unknown:
            raise ValueError(f"unknown {CONFIG_NAME} keys: {unknown}")
        values.update(data)
    for key, default in DEFAULTS.items():
        raw = os.environ.get("KW_EXL3_" + key.upper())
        if raw is None:
            continue
        if isinstance(default, bool):
            values[key] = raw.strip().lower() in ("1", "true", "yes", "on")
        elif isinstance(default, int):
            values[key] = int(raw)
        elif isinstance(default, float):
            values[key] = float(raw)
        else:
            values[key] = raw
    return values


def _under(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def _stats_path(settings):
    return settings["stats_file"] or os.path.join(os.environ.get("TMPDIR") or "/tmp", "exl3_stats.json")


def write_stats(settings):
    try:
        import torch
        if torch.cuda.is_available():
            STATS["torch_max_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
            STATS["torch_max_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)
            free, total = torch.cuda.mem_get_info()
            STATS["device_used_now_gib"] = round((total - free) / 2 ** 30, 3)
    except Exception:
        pass
    try:
        path = _stats_path(settings)
        with open(path + ".tmp", "w", encoding="utf-8") as handle:
            json.dump(STATS, handle, ensure_ascii=False, indent=1)
        os.replace(path + ".tmp", path)
    except Exception:
        pass


def _count_files(folder):
    count = 0
    try:
        for entry in os.scandir(folder):
            if entry.is_dir(follow_symlinks=False):
                count += _count_files(entry.path)
            else:
                count += 1
    except OSError:
        pass
    return count


def prepare_triton(root, settings, notes):
    """TRITON_CACHE_DIR filled from the shipped tar, TRITON_LIBCUDA_PATH set, launcher builds counted.
    Must run before exllamav3 (and with it triton) is imported."""
    target = os.environ.get("TRITON_CACHE_DIR") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "kw_cache", "triton")
    os.environ["TRITON_CACHE_DIR"] = target
    os.makedirs(target, exist_ok=True)
    name = settings["triton_cache_tar"]
    shipped = _under(root, name) if name else None
    if shipped is not None and shipped.is_file():
        started = time.time()
        with tarfile.open(shipped) as archive:
            members = [m for m in archive.getmembers() if m.isfile() or m.isdir()]
            archive.extractall(target, members=members, filter="data")
        STATS["triton_cache_files_shipped"] = sum(m.isfile() for m in members)
        STATS["triton_cache_unpack_sec"] = round(time.time() - started, 2)
    elif name:
        notes.append(f"triton cache {name} not found; kernels are compiled on first use")
    STATS["triton_cache_files_at_start"] = _count_files(target)
    os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")
    if not os.environ.get("TRITON_LIBCUDA_PATH"):
        for folder in LIBCUDA_DIRS:
            if os.path.exists(os.path.join(folder, "libcuda.so.1")):
                os.environ["TRITON_LIBCUDA_PATH"] = folder
                break
    STATS["triton_libcuda_path"] = os.environ.get("TRITON_LIBCUDA_PATH", "")
    try:
        import triton.runtime.build as build
        original = build._build

        def counted(name, *args, **kwargs):
            import shutil
            STATS["triton_launcher_builds"].append(str(name))
            entry = {"name": str(name), "cc_env": os.environ.get("CC"), "gcc": shutil.which("gcc"),
                     "clang": shutil.which("clang"), "ok": False}
            STATS.setdefault("triton_launcher_build_log", []).append(entry)
            try:
                result = original(name, *args, **kwargs)
            except BaseException as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
                write_stats(settings)
                raise
            entry["ok"] = True
            return result

        build._build = counted
    except Exception as exc:          # triton missing or changed: the run itself will say more
        notes.append(f"triton build hook not installed: {type(exc).__name__}: {exc}"[:200])
    return target


TUNE_HEADER = 16          # magic 'EX3ATUNE', u32 format, u32 record_size (coop_autotune.cu:28-58)


def tune_cache_path():
    """Where exllamav3 reads and appends its GEMM picks (coop_autotune.cu disk_cache_path)."""
    override = os.environ.get("EXLLAMAV3_TUNE_CACHE")
    if override:
        return os.path.join(override, "coop_autotune_v1.bin") if os.path.isdir(override) else override
    base = os.environ.get("XDG_CACHE_HOME") or (os.path.join(os.environ["HOME"], ".cache") if os.environ.get("HOME") else "")
    return os.path.join(base, "exllamav3", "autotune", "coop_autotune_v1.bin") if base else ""


def tune_records(path):
    """Distinct keys in a coop_autotune_v1.bin (0 if absent or unreadable); embedded second headers skipped."""
    try:
        data = Path(path).read_bytes()
    except (OSError, TypeError):
        return 0
    if len(data) < TUNE_HEADER or data[:8] != b"EX3ATUNE":
        return 0
    size = int.from_bytes(data[12:16], "little") or 32
    keys = set()
    for offset in range(TUNE_HEADER, len(data) - size + 1, size):
        chunk = data[offset:offset + size]
        if chunk[:8] == b"EX3ATUNE":
            continue
        keys.add(chunk[:8])
    return len(keys)


def prepare_tune_cache(root, settings, notes):
    """Ship the GEMM picks: copy the folder's file to a writable place and point exllamav3 at it (before import)."""
    name = settings["tune_cache"]
    if name:
        shipped = _under(root, name)
        if shipped.is_file():
            target = os.path.join(os.environ.get("TMPDIR") or "/tmp", "kw_cache", "exl3_tune", "coop_autotune_v1.bin")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copyfile(shipped, target)
            os.environ["EXLLAMAV3_TUNE_CACHE"] = target
        else:
            notes.append(f"tune cache {name} not found; GEMM kernels are timed in this process")
    elif not os.environ.get("EXLLAMAV3_TUNE_CACHE"):
        notes.append("no tune cache: GEMM kernels are timed in this process (outputs may differ run to run)")
    path = tune_cache_path()
    STATS["tune_cache"] = {"path": path, "records_at_start": tune_records(path), "new_records": 0}
    return path


BUNDLES = ("multi_qkv", "multi_qg", "multi_kv", "multi_qkvz")    # attention / gated-delta-net projection bundles


def unfuse_for_lora(model):
    """Clear every decode path that computes LoRA-target projections without Linear.forward (where LoRA is
    added): the MLP bc / multi_gu, and the q/k/v(/g) bundles of attention and gated delta net.
    Returns {"mlp": modules changed, "bundles": bundles cleared}."""
    changed = {"mlp": 0, "bundles": 0}
    for module in model:
        touched = False
        if getattr(module, "bc", None) is not None and hasattr(module, "downs"):
            module.bc = None
            touched = True
        multi = getattr(module, "multi_gu", None)
        if isinstance(multi, list) and any(m is not None for m in multi):
            module.multi_gu = [None] * len(multi)
            touched = True
        changed["mlp"] += touched
        for name in BUNDLES:
            if getattr(module, name, None) is not None:
                setattr(module, name, None)
                changed["bundles"] += 1
    return changed


def count_lora_calls(lora):
    """Wrap apply_lora of every module the adapter reached; returns the counter {key: [small, large]}
    (small = at most 32 rows, the decode steps)."""
    counts = {}
    for key, module in lora.target_modules.items():
        counts[key] = [0, 0]
        original = module.apply_lora

        def wrapped(lora_input, x, _orig=original, _slot=counts[key]):
            rows = lora_input.numel() // max(1, lora_input.shape[-1])
            _slot[0 if rows <= 32 else 1] += 1
            return _orig(lora_input, x)

        module.apply_lora = wrapped
    return counts


def lora_coverage(counts):
    small = [v[0] for v in counts.values()]
    return {"modules": len(counts), "decode_calls_min": min(small) if small else None,
            "decode_calls_max": max(small) if small else None,
            "modules_without_decode_calls": sorted(k for k, v in counts.items() if v[0] == 0)[:20]}


def patch_exact_yn_head(model, path, torch):
    """lm_head.forward: after the quantized head, overwrite the y/n columns with the exact products of the
    final hidden state and the original rows. Returns a description for the stats."""
    from safetensors.torch import load_file
    data = load_file(str(path))
    rows, ids = data["rows"], [int(i) for i in data["ids"].tolist()]
    head = next((m for m in model if getattr(m, "key", None) == "lm_head"), None)
    if head is None:
        raise RuntimeError("lm_head module not found")
    if rows.dim() != 2 or rows.shape[0] != len(ids):
        raise ValueError(f"exact_yn_head: rows {tuple(rows.shape)} for ids {ids}")
    weight = rows.to(device=head.device, dtype=torch.float32).contiguous()       # (2, hidden)
    index = torch.tensor(ids, dtype=torch.long, device=head.device)
    original = head.forward

    def forward(x, params, out_dtype=None, _orig=original):
        out = _orig(x, params, out_dtype)
        hidden = x[..., :weight.shape[1]].float()
        exact = hidden @ weight.T                                               # (..., 2)
        out[..., index] = exact.to(out.dtype)
        return out

    head.forward = forward
    return {"file": str(path), "ids": ids, "hidden": int(weight.shape[1])}


class _HFTokenizer:
    """tokenizer.encode(text, add_special_tokens=False).ids, as kw.rt.header expects, from tokenizer.json."""

    def __init__(self, path):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(path))

    def encode(self, text, add_special_tokens=False):
        return self.tok.encode(text, add_special_tokens=add_special_tokens)

    def token_to_id(self, text):
        return self.tok.token_to_id(text)


def _job_class():
    import torch
    from exllamav3 import Job

    class HeaderJob(Job):
        """A job that writes the C9 header itself (thresholds) or only records the Y/N logits (no thresholds)."""

        def __init__(self, *args, kw_plan=None, kw_thresholds=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.kw_steps = {} if kw_plan is None else {s: k for k, s in enumerate(kw_plan.steps)}
            self.kw_template = list(kw_plan.template) if kw_plan is not None and kw_thresholds is not None else []
            self.kw_y = kw_plan.y_id if kw_plan is not None else None
            self.kw_n = kw_plan.n_id if kw_plan is not None else None
            self.kw_thresholds = kw_thresholds
            self.kw_pairs = [None] * len(self.kw_steps)
            self.kw_decided = [None] * len(self.kw_steps)

        def receive_logits(self, logits):
            t = self.new_tokens
            k = self.kw_steps.get(t)
            if k is not None:
                pair = logits[0, -1, [self.kw_y, self.kw_n]].float().tolist()      # one small read per decision
                self.kw_pairs[k] = (float(pair[0]), float(pair[1]))
            if self.kw_template and 0 <= t < len(self.kw_template) and self.forced_ids is None:
                if k is None:
                    token = self.kw_template[t]
                else:
                    yes = kvlm.p_yes(*self.kw_pairs[k]) >= self.kw_thresholds[k]
                    self.kw_decided[k] = yes
                    token = self.kw_y if yes else self.kw_n
                return torch.tensor([[token]], dtype=torch.long, device=logits.device), None, None, None
            return super().receive_logits(logits)

    return HeaderJob


class EXL3Generator:
    """Generator protocol of contract C10 on an ExLlamaV3 model."""

    def __init__(self, cfg, root, settings):
        self.cfg = cfg
        self.root = Path(root)
        self.settings = settings
        self.notes = []
        self.fusion = None
        self.last_stats = {}
        self.last_batch_info = {}
        self.train_meta = {}
        self.triton_dir = prepare_triton(root, settings, self.notes)
        self.tune_path = prepare_tune_cache(root, settings, self.notes)
        self.lora_safe = bool(settings["adapter_dir"]) and bool(settings["lora_safe"])
        if self.lora_safe:
            os.environ["EXL3_BC_ATTN"] = "0"
            os.environ["EXL3_BC_GDN"] = "0"
            os.environ["EXL3_QKV_SLICE"] = "0"
        STATS["lora_safe"] = self.lora_safe

        started = time.time()
        import torch
        from exllamav3 import Cache, Config, Generator, Model, Tokenizer
        from exllamav3.generator.sampler import ArgmaxSampler
        STATS["import_sec"] = round(time.time() - started, 2)
        self.torch = torch
        self.ArgmaxSampler = ArgmaxSampler
        self.HeaderJob = _job_class()

        model_dir = _under(root, settings["model_dir"])
        self.config = Config.from_directory(str(model_dir))
        pp = getattr(self.config, "vision_pp", None)
        if pp is None:
            raise RuntimeError("the EXL3 model has no vision preprocessor config")
        pp.min_pixels, pp.max_pixels = int(cfg.min_pixels), int(cfg.max_pixels)

        t0 = time.time()
        self.vision = Model.from_config(self.config, component="vision")
        self.vision.load()
        STATS["vision_load_sec"] = round(time.time() - t0, 2)

        self.concurrency = max(1, int(settings["concurrency"]))
        cache_tokens = int(settings["cache_tokens"]) or self.concurrency * (
            int(settings["prompt_tokens_estimate"]) + int(cfg.max_new_tokens) + 64)
        cache_tokens = (cache_tokens + PAGE - 1) // PAGE * PAGE
        t0 = time.time()
        self.model = Model.from_config(self.config)
        self.cache = Cache(self.model, max_num_tokens=cache_tokens, max_batch_size=self.concurrency)
        self.model.load()
        STATS["model_load_sec"] = round(time.time() - t0, 2)
        STATS["cache_tokens"] = cache_tokens
        STATS["concurrency"] = self.concurrency
        self.tokenizer = Tokenizer.from_config(self.config)

        self.lora = None
        if settings["adapter_dir"]:
            from exllamav3.model.lora import LoRA
            t0 = time.time()
            self.lora = LoRA.from_directory(self.model, str(_under(root, settings["adapter_dir"])),
                                            lora_scaling=float(settings["lora_scaling"]))
            STATS["lora_load_sec"] = round(time.time() - t0, 2)
            STATS["lora_target_modules"] = len(self.lora.target_modules)
            if self.lora_safe:
                STATS["lora_safe_unfused"] = unfuse_for_lora(self.model)
            self.lora_counts = count_lora_calls(self.lora) if settings["lora_count"] else None
        else:
            self.lora_counts = None
        STATS["exact_yn_head"] = None
        if settings["exact_yn_head"]:
            STATS["exact_yn_head"] = patch_exact_yn_head(self.model, _under(root, settings["exact_yn_head"]), torch)

        self.generator = Generator(model=self.model, cache=self.cache, tokenizer=self.tokenizer,
                                   max_batch_size=self.concurrency, max_chunk_size=int(settings["max_chunk_size"]))

        hf = _HFTokenizer(model_dir / "tokenizer.json")
        self.header = kvlm.header_plan(hf, cfg, self.notes)
        self.thresholds = kvlm.header_thresholds(self.header, cfg, self.notes)
        stop = {hf.token_to_id("<|im_end|>"), hf.token_to_id("<|endoftext|>"), getattr(self.tokenizer, "eos_token_id", None)}
        self.stop_ids = sorted(int(t) for t in stop if isinstance(t, int) and t >= 0)

        system_prompt = _under(root, cfg.prompt_file).read_text(encoding="utf-8").strip()
        user_text = getattr(cfg, "user_text", "") or kvlm.USER_TEXT
        self.prompt_head = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n"
        self.prompt_tail = f"{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        STATS["header"] = None if self.header is None else {
            "codes": list(self.header.codes), "steps": list(self.header.steps), "y_id": self.header.y_id,
            "n_id": self.header.n_id, "template_len": len(self.header.template), "forced": self.thresholds is not None}
        STATS["stop_ids"] = self.stop_ids
        STATS["notes"] = list(self.notes)
        STATS["ready_sec"] = round(time.time() - started, 2)
        write_stats(settings)

    # -- planning ----------------------------------------------------------------------------

    def plan_batches(self, items, batch_size):
        """Plain batches in input order: paged attention needs no grid grouping."""
        return chunk(items, batch_size)

    device = "cuda:0"

    def grid_of(self, path):
        """kw.infer_val records a visual-token grid per photo; paged attention does not group by it."""
        return None

    # -- generation --------------------------------------------------------------------------

    def prompt_ids(self, image):
        """(input ids (1, n) on the CPU, MMEmbedding) of one photo's prompt."""
        mme = self.vision.get_image_embeddings(tokenizer=self.tokenizer, image=image)
        ids = self.tokenizer.encode(self.prompt_head + mme.text_alias + self.prompt_tail,
                                    encode_special_tokens=True, embeddings=[mme])
        return ids, mme

    def _job(self, index, image):
        ids, mme = self.prompt_ids(image)
        stop = [] if self.settings["warm_no_stop"] else self.stop_ids
        return self.HeaderJob(input_ids=ids, max_new_tokens=self._max_new, stop_conditions=stop,
                              sampler=self.ArgmaxSampler(), embeddings=[mme], identifier=index,
                              decode_special_tokens=False,
                              kw_plan=self.header, kw_thresholds=self.thresholds), ids.shape[-1], mme.mm_length

    def generate(self, batch, max_new_tokens, max_time=None):
        started = time.time()
        outs = [GenOut(text=None, header_probs=None) for _ in batch]
        self.last_stats = {"n": len(batch), "seconds": 0.0}
        if max_time is not None and max_time <= 0:
            for out in outs:
                out.hit_cap, out.error = True, "no time left for this batch"
            return outs
        self._max_new = max(1, int(max_new_tokens))
        jobs, texts, trackers, prompt_lens, vis_tokens = {}, {}, {}, [], []
        t_vision = 0.0
        for index, item in enumerate(batch):
            try:
                image = kvlm.load_image(item[1])
                t0 = time.time()
                job, n_prompt, n_vis = self._job(index, image)
                t_vision += time.time() - t0
            except Exception as exc:
                outs[index].error = f"image: {type(exc).__name__}: {exc}"[:300]
                continue
            jobs[index], texts[index], trackers[index] = job, [], kvlm.JsonCloseTracker()
            prompt_lens.append(n_prompt)
            vis_tokens.append(n_vis)
        if not jobs:
            return outs
        self.generator.enqueue(list(jobs.values()))
        done, reason, n_new = {}, {}, {}
        header_len = len(self.header.template) if self.header is not None and self.header.template else 0
        t_loop = time.time()
        iterations = 0
        timed_out = False
        while self.generator.num_remaining_jobs():
            if max_time is not None and time.time() - started > max_time:
                timed_out = True
                break
            results = self.generator.iterate()
            iterations += 1
            for r in results:
                index = r.get("identifier")
                if index not in jobs or index in done:
                    continue
                piece = r.get("text", "")
                if piece:
                    texts[index].append(piece)
                    job = jobs[index]
                    if (not self.settings["warm_no_stop"] and job.new_tokens >= header_len
                            and trackers[index].feed(piece) and not r.get("eos")):
                        self.generator.cancel(job)
                        done[index], reason[index], n_new[index] = True, "json", job.new_tokens
                        continue
                if r.get("eos"):
                    done[index] = True
                    reason[index] = r.get("eos_reason", "eos")
                    n_new[index] = int(r.get("new_tokens", jobs[index].new_tokens))
        for index, job in jobs.items():
            if index not in done:
                try:
                    self.generator.cancel(job)
                except Exception:
                    pass
                reason[index], n_new[index] = ("time" if timed_out else "cap"), job.new_tokens
        seconds = time.time() - started
        for index, job in jobs.items():
            text = "".join(texts[index])
            probs = None
            if self.header is not None and all(p is not None for p in job.kw_pairs):
                probs = kvlm.header_probs(self.header, self.cfg, text, job.kw_pairs)
            outs[index] = GenOut(text=text, header_probs=probs, n_new_tokens=int(n_new[index]),
                                 hit_cap=reason[index] in ("time", "cap", "max_new_tokens"))
        reasons = {}
        for value in reason.values():
            reasons[value] = reasons.get(value, 0) + 1
        call = {"n": len(batch), "seconds": round(seconds, 2), "vision_sec": round(t_vision, 2),
                "loop_sec": round(time.time() - t_loop, 2), "iterations": iterations,
                "new_tokens": int(sum(n_new.values())), "prompt_tokens_mean": round(sum(prompt_lens) / len(prompt_lens), 1),
                "prompt_tokens_max": max(prompt_lens), "vision_tokens_max": max(vis_tokens),
                "stop_reasons": reasons, "max_new_tokens": self._max_new, "timed_out": timed_out,
                "time_prefill_sum": round(sum(getattr(j, "time_prefill", 0.0) or 0.0 for j in jobs.values()), 2),
                "time_generate_sum": round(sum(getattr(j, "time_generate", 0.0) or 0.0 for j in jobs.values()), 2)}
        STATS["calls"].append(call)
        STATS["triton_cache_files_now"] = _count_files(self.triton_dir)
        if self.lora_counts is not None:
            STATS["lora_coverage"] = lora_coverage(self.lora_counts)
        tc = STATS.get("tune_cache")
        if tc is not None:
            new = tune_records(self.tune_path) - tc["records_at_start"]
            if new > tc["new_records"]:
                print(f"주의: GEMM 커널 선택 {new}건을 실행 중에 새로 측정했습니다 (실린 파일에 없던 키, 실행마다 출력이 "
                      f"조금 달라질 수 있음)", flush=True)
            tc["new_records"] = max(new, 0)
        self.last_stats = dict(call)
        self.last_batch_info = {"padding_free": True, "grid": None, "prompt_tokens": max(prompt_lens)}
        write_stats(self.settings)
        return outs


def load_generator(cfg, root):
    settings = read_settings(root)
    return EXL3Generator(cfg, root, settings)
