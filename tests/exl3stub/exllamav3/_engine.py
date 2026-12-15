"""CPU stand-in for the parts of exllamav3 1.6.7 that big/exl3gen.py touches.

Written from the 1.6.7 wheel's own source (exllamav3-1.6.7-cp312-cp312-linux_x86_64.whl in the shipped
wheelhouse); every behaviour below names the line it copies. Nothing here runs a model: each photo has a
script (its header P(Y) logits and its JSON body), and the stub turns the script into logits one token at a
time, through the same queue, the same result dictionaries and the same per-process kernel choices as the
real engine.

Queue (generator/generator.py, generator/job.py)
  * enqueue appends to pending_jobs and assigns serials (generator.py:646-680).
  * iterate(): start pending jobs up to max_batch_size, allocation failure -> reap_failed_job
    (generator.py:2280-2335); then job.prefill() for EVERY active job, a per-job exception -> reap_failed_job
    (generator.py:815-821; prefill() is a no-op once the prompt is in, job.py:1397-1416); then the decode step
    with no try/except around it (iterate_gen, generator.py:1703-): an exception there leaves iterate() and
    leaves every job where it was (active, pending, half-advanced).
  * reap_failed_job: the job leaves active_jobs and an error result is appended that has "job", "serial",
    "stage": "error", "eos": True, "error" and NO "identifier" (generator.py:2250-2277).
  * Streaming results carry "job", "stage": "streaming", "eos", "serial", "identifier" when set, "text";
    at eos "eos_reason" and "new_tokens" (job.py:842-967). A stop token ends the job without text.
  * cancel(job) removes a pending job or deallocates an active one (generator.py:682-705);
    clear_queue() deallocates every job and then clears both lists (generator.py:632-643), so a raise in the
    deallocation loop leaves both lists as they were.
  * One GPU: PrefillPipeline.plan returns None below two CUDA stages (model/prefill_pipeline.py:77-78), so the
    pipeline failure path (reap_pipeline_failures) never runs. A job never requeues (max_rq_tokens unset ->
    max_new_tokens + 1, job.py:1300-1322).

Per-process numerics (exllamav3_ext/quant/coop_autotune.cu, exl3_gemm.cu, hgemm_f16acc.cu)
  * Every decode GEMM looks up its key (gemm_autotune_hash: half_k, row bucket, k, n, K, c_fp32, device,
    cc class, device SM count, codebook; salted with COOP_AUTOTUNE_VERSION 4; exl3_gemm.cu:57-89,
    coop_autotune.cu:27,76-81) in the in-process launch cache, then in the disk file (loaded once, at the
    first lookup, from EXLLAMAV3_TUNE_CACHE / XDG_CACHE_HOME / HOME; coop_autotune.cu:83-180). A disk record
    is used only when its tag and block_dim match a compatible candidate, 1 <= num_sms <= that candidate's
    max_num_sms and its concurrency is the expected one (coop_autotune.cu:213-280). Otherwise the key is
    timed: here a draw from the process's timing-noise generator over the same candidate expansion
    (coop_autotune.cu:534-560), stored in the launch cache and appended to the disk file (182-211, 290-315).
  * The prefill reconstruct GEMM (> 144 rows, and >= 384 rows for the question to be asked) asks
    hgemm_f16acc::enabled once per process: the
    EXL3_HGEMM_F16ACC environment variable ("0"/"1") read at that first call, else a timed rate probe
    (hgemm_f16acc.cu:388-423). hgemm_f16acc_status(device) calls the same function (hgemm_f16acc.cu:573-576),
    so reading the status before any prefill runs the probe.
  * The chosen kernels change the last bits of the logits: here every decode step adds
    ((sum of the step's picks) % 5 - 2) / 128 to the Y-minus-N logit, and the prefill choice adds 1/128.
    The real engine's differences are multiples of 1/128 too (02_검증/토큰개선_20261130/repro27, D1).

Recurrent state slots (cache/cache.py:171, 337-352, 394-398; generator/generator.py:425, 1515-1527)
  * The cache holds max_batch_size recurrent slots (Qwen3.8 has gated-delta-net layers). A job takes one in
    allocate_pages() when it starts; with none free, get_new_state() asserts "Cannot create new state: no
    available slots", which iterate_start_jobs contains with reap_failed_job (the job is dropped). Starting
    only checks the number of active jobs (and free pages), not free slots, so a leaked slot makes every job
    started beyond the free slots fail in the same iteration. deallocate_pages() gives the slot back
    (free_recurrent_state sets it None, so a second call is harmless); a deallocation that raises before that
    point (drop_rolling_checkpoint comes first, job.py:1768-1775) keeps the slot.
  * The Generator caps max_batch_size at the cache's slot count at construction (generator.py:425).

Scheduler arguments and the prompt cache (big-tiles addition, 12/01; generator.py:43-51, 315-325, 430-436;
pagetable.py:265-319; job.py:1508-1516, 1735-1751, 1809-1874)
  * shared_chunk_size (default max_chunk_size / 2 rounded up to 256), prefill_cooldown (default 4) and
    recurrent_checkpoint_interval (default: the model's 2048, qwen3_5.py:486-487) are checked as the constructor
    checks them and kept as attributes. They do not change the stub's schedule (it does not model admission).
  * Recurrent checkpoints: a job's first prefill pass ends at its prompt's last page boundary (job.py:1508-1516) and
    the state there is always stashed (maybe_stash_recurrent with interval PAGE_SIZE, job.py:1658-1659, 1821-1825)
    when that boundary lies past the job's cached prefix. A later job whose prompt starts with a stashed prefix (and
    is longer) takes it: cached_pages on the job (cached_tokens stays 0: it counts partial-page matches, which a
    recurrent model never makes, job.py:1470, 1506), pagetable.metrics counts. Interval checkpoints in decode and
    the LRU eviction of the 4 GB recurrent cache are not modelled.
  * A job without embeddings (prefix_prime's primer) writes " " until max_new_tokens.

Simplifications (not modelled): page allocation limits, the shared-memory check of shape compatibility,
CUDA graphs, LoRA numerics, vision features. Photos are told apart by the colour of their first pixel.
"""

import itertools
import json
import os
import random
import re
import struct
from pathlib import Path
from types import SimpleNamespace

import torch

PAGE_SIZE = 256
PATTERN = r"<\|[a-z_]+\|>|<img[0-9]+>| ?[A-Za-z_]+| ?[0-9]+|\n| |."
_PIECES = re.compile(PATTERN, re.S)

# ----------------------------------------------------------------------------------------------
# The test's world: scripts, faults, clock. Reset by the test fixtures.


class Script:
    """One photo's answer: z[k] = logit of P(Y) for header code k (header order), and the JSON body."""

    def __init__(self, z, body, stop=True, prefix=""):
        self.z = [float(v) for v in z]
        self.body = body
        self.stop = stop             # end with <|im_end|> after the body (else run on to max_new_tokens)
        self.prefix = prefix         # (big-exl3 addition) text the model writes before the header: cls_v2-1 analysis lines


class World:
    def __init__(self):
        self.scripts = {}            # photo number -> Script
        self.default_script = None
        self.faults = []             # dicts, see Generator._fault
        self.clock = None            # FakeClock or None
        self.dt = 0.0                # seconds the clock moves per iterate()
        self.iterations = 0
        self.enqueued = {}           # photo number -> how many jobs were enqueued for it
        self.events = []             # (kind, detail) in order
        self.sms = 58                # what the stub "device" reports (tests patch torch.cuda too)
        self.major, self.minor = 8, 9

    def script(self, photo):
        return self.scripts.get(photo, self.default_script)


class FakeClock:
    def __init__(self, start=1000.0):
        self.now = float(start)

    def time(self):
        return self.now

    def monotonic(self):
        return self.now

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.now += float(seconds)

    def advance(self, seconds):
        self.now += float(seconds)


WORLD = World()


class _Process:
    """What lives in the C++ statics of one process: launch cache, the disk cache once loaded, the f16acc
    decision, and the timing noise that decides every timed choice."""

    def __init__(self, seed):
        self.launch_cache = {}
        self.disk_loaded = False
        self.disk_cache = {}
        self.disk_path = None
        self.f16acc = None
        self.probes = 0
        self.tuned = []              # salted keys timed in this process, in order
        self.rng = random.Random(seed)


PROCESS = _Process(0)


def reset(seed=0):
    """A new world and a new process (seed = this process's timing noise)."""
    global WORLD, PROCESS
    WORLD = World()
    PROCESS = _Process(seed)
    return WORLD


def new_process(seed):
    """Keep the world (scripts, faults), start a new process (fresh C++ statics, new timing noise)."""
    global PROCESS
    PROCESS = _Process(seed)
    WORLD.iterations = 0
    WORLD.enqueued = {}
    return PROCESS


# ----------------------------------------------------------------------------------------------
# Tokenizer (a word-level tokenizers file, so big/exl3gen._HFTokenizer reads it unchanged)

SPECIALS = ["[UNK]", "<|im_start|>", "<|im_end|>", "<|endoftext|>"]


def pieces(text):
    return _PIECES.findall(text)


# (big-tiles) closing punctuation merged as the 27B tokenizer merges it (`],"`, `}],`, `]}`): pieces that run past
# a "]" (tests of the hazards-close stop)
PATTERN_MERGED = r'\],"|\}\],|\]\}|' + PATTERN


def write_tokenizer(path, texts, n_images=1000, pattern=None):
    """tokenizer.json with every piece of `texts`, every printable ASCII character and <img0..n> (pattern: the
    pre-tokenizer regex, PATTERN by default)."""
    pattern = pattern or PATTERN
    from tokenizers import Regex, Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Split
    vocab = {}
    for piece in itertools.chain(SPECIALS, [f"<img{i}>" for i in range(n_images)], [chr(c) for c in range(32, 127)],
                                 ["\n"], *(re.findall(pattern, t, re.S) for t in texts)):
        vocab.setdefault(piece, len(vocab))
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Split(Regex(pattern), behavior="isolated")
    tok.save(str(path))
    return vocab


class Tokenizer:
    """exllamav3.Tokenizer: encode(text, encode_special_tokens, embeddings) -> (1, n) tensor, decode."""

    def __init__(self, path):
        from tokenizers import Tokenizer as HF
        self.hf = HF.from_file(str(path))
        self.vocab = self.hf.get_vocab()
        self.inverse = {v: k for k, v in self.vocab.items()}
        self.eos_token_id = self.vocab["<|im_end|>"]
        self.vocab_size = len(self.vocab)

    @classmethod
    def from_config(cls, config):
        return cls(Path(config.model_dir) / "tokenizer.json")

    def encode(self, text, encode_special_tokens=True, embeddings=None, **kwargs):
        ids = self.hf.encode(text, add_special_tokens=False).ids
        return torch.tensor([ids], dtype=torch.long)

    def ids(self, text):
        return self.hf.encode(text, add_special_tokens=False).ids

    def decode_one(self, token):
        piece = self.inverse.get(int(token), "")
        return "" if piece in SPECIALS else piece

    def decode(self, ids, decode_special_tokens=False):
        """(big-exl3 addition) exllamav3 Tokenizer.decode: a (1, n) tensor -> str (special tokens dropped unless
        decode_special_tokens, as tokenizer.py 586-603)."""
        if decode_special_tokens:
            return "".join(self.inverse.get(int(t), "") for t in ids.view(-1).tolist())
        return "".join(self.decode_one(t) for t in ids.view(-1).tolist())


# ----------------------------------------------------------------------------------------------
# Config, models, cache


class Config:
    def __init__(self, model_dir):
        self.model_dir = str(model_dir)
        self.vision_pp = SimpleNamespace(min_pixels=None, max_pixels=None)
        q = Path(model_dir) / "quantization_config.json"
        self.quant = json.loads(q.read_text(encoding="utf-8")) if q.is_file() else {}

    @classmethod
    def from_directory(cls, path):
        if not (Path(path) / "config.json").is_file():
            raise FileNotFoundError(f"no config.json in {path}")
        return cls(path)


class MMEmbedding:
    def __init__(self, photo, mm_length, vshift=None):
        self.photo = photo
        self.text_alias = f"<img{photo}>"
        self.mm_length = mm_length
        self.vshift = vshift            # (big-p10) header-logit shift of the vision LoRAs the tower ran with


class VisionModel:
    def __init__(self, config):
        self.config = config
        # (big-p10, 12/03) vision Linear targets: a LoRA from_directory'd onto this model attaches here
        self.linears = [StubLinear("model.visual.blocks.0.attn.q_proj"), StubLinear("model.visual.merger.linear_fc1")]

    def load(self, *args, **kwargs):
        pass

    def __iter__(self):
        return iter(self.linears)

    def get_image_embeddings(self, tokenizer=None, image=None, **kwargs):
        r, g, b = image.convert("RGB").getpixel((0, 0))
        photo = r + 256 * g
        for fault in WORLD.faults:
            if fault.get("kind") == "vision" and fault.get("photo") == photo:
                raise RuntimeError(fault.get("error", "vision tower failed"))
        pp = getattr(self.config, "vision_pp", None)                # (big-p10) the pixel budget this photo was read at
        WORLD.events.append(("vision", photo, getattr(pp, "max_pixels", None)))
        vshift = [adapter_shift(self, k) for k in range(8)] if self.linears[0].lora_a_tensors else None
        if vshift is not None:
            WORLD.events.append(("vision_lora", photo, adapter_key(self)))
        return MMEmbedding(photo, 384, vshift)  # max_pixels 384 x 32 x 32 -> up to 384 vision tokens


class StubLinear:
    """(big-merge, ported to big-p10) a LoRA target. modules/linear.py 105-106: adapters attach their tensors here,
    keyed by the LoRA object (lora.py 114-179 registers them one module at a time); apply_lora (linear.py 794-801)
    adds every attached one."""

    def __init__(self, key):
        self.key = key
        self.lora_a_tensors = {}
        self.lora_b_tensors = {}

    def apply_lora(self, lora_input, x):
        """linear.py 794-802 (the stub's numerics come from adapter_shift; exl3gen's lora_count wraps this)."""
        return x


def adapter_shift(model, k):
    """Header-logit shift of every adapter attached to the model's first target, summed as apply_lora sums them."""
    linears = getattr(model, "linears", None) or []
    if not linears:
        return 0.0
    return sum(lora.shift[k] for lora in linears[0].lora_a_tensors
               if getattr(lora, "shift", None) is not None and k < len(lora.shift))


def adapter_key(model):
    """Which adapters the model computes with now (their folders), for the stale-state check of a prefill."""
    linears = getattr(model, "linears", None) or []
    return tuple(sorted(str(getattr(lora, "path", "")) for lora in linears[0].lora_a_tensors)) if linears else ()


STALE_EPS = 0.25    # a prefill that reuses KV pages or a recurrent checkpoint made under another adapter (0-4: sw0, sw1)


class TextModel:
    def __init__(self, config):
        self.config = config
        self.linears = [StubLinear(f"model.language_model.layers.{i}.mlp.up_proj") for i in range(3)]
        self.shapes = []                 # (k, n, K, half_k) of every EXL3 tensor, as tune files key them
        for entry in config.quant.get("tensor_storage", {}).values():
            for name, meta in (entry.get("stored_tensors", {}) if isinstance(entry, dict) else {}).items():
                if name.endswith(".trellis"):
                    a, b, c = meta["shape"]
                    self.shapes.append((a * 16, b * 16, c // 16, int(c % 16 != 0)))
        self.shapes = sorted(set(self.shapes))
        self.cb = {"mcg": 1, "mul1": 2}.get(str(config.quant.get("codebook", "")).lower(), 0)
        self.loaded = False

    def load(self, *args, **kwargs):
        self.loaded = True

    def __iter__(self):
        return iter(self.linears)


class Model:
    @staticmethod
    def from_config(config, component=None, **kwargs):
        return VisionModel(config) if component == "vision" else TextModel(config)


class Cache:
    def __init__(self, model, max_num_tokens=0, max_batch_size=1, **kwargs):
        from collections import deque
        self.model = model
        self.max_num_tokens = max_num_tokens
        self.max_batch_size = max_batch_size
        self.num_slots = max_batch_size
        self.free_list = deque(range(self.num_slots))
        self.initialized = True

    def get_new_state(self):
        assert len(self.free_list) > 0, "Cannot create new state: no available slots"
        return self.free_list.popleft()

    def release_state(self, slot):
        self.free_list.appendleft(slot)


# ----------------------------------------------------------------------------------------------
# Kernel choices (coop autotune file, f16acc probe)

MAGIC = b"EX3ATUNE"
FNV_OFFSET, FNV_PRIME, MASK = 1469598103934665603, 1099511628211, (1 << 64) - 1
# exl3_kernel_map.cuh: shape index -> (TILESIZE_M, TILESIZE_K, TILESIZE_N, SH_STAGES, BLOCKDIM)
SHAPES = {1: (16, 16, 128, 6, 256), 2: (16, 32, 128, 4, 512), 3: (16, 32, 256, 4, 512), 4: (16, 16, 512, 4, 256),
          5: (32, 32, 128, 3, 512), 6: (48, 32, 128, 3, 512), 7: (64, 32, 128, 3, 512)}


def device_props():
    """What the patched torch.cuda.get_device_properties(0) says (the tests patch it); falls back to WORLD."""
    try:
        p = torch.cuda.get_device_properties(0)
        return int(p.multi_processor_count), int(p.major), int(p.minor)
    except Exception:
        return WORLD.sms, WORLD.major, WORLD.minor


def device_class(major, minor):
    """DevCtx::get_cc (exl3_devctx.cu:44-50)."""
    if major >= 10:
        return 5
    if major >= 9:
        return 4
    if major >= 8 and minor >= 9:
        return 3
    if major >= 8:
        return 2
    return 1


def row_bucket(m):
    """exl3_gemm.cu:79: <= 16 rows -> next power of two, else 16-row multiples up to 64."""
    m = max(m, 2)
    if m <= 16:
        return 1 << (m - 1).bit_length()
    return min(-(-m // 16) * 16, 64)


def gemm_key(m, k, n, K, c_fp32, device, cc, sms, cb, half_k):
    h = FNV_OFFSET
    for v in (half_k, row_bucket(m), k, n, K, int(c_fp32), device, cc, sms, cb):
        h = ((h ^ (int(v) & MASK)) * FNV_PRIME) & MASK
    return ((h ^ 4) * FNV_PRIME) & MASK                      # salt_hash, COOP_AUTOTUNE_VERSION 4


def disk_cache_path():
    """coop_autotune.cu:83-127 (non-Windows branch)."""
    override = os.environ.get("EXLLAMAV3_TUNE_CACHE")
    if override:
        return os.path.join(override, "coop_autotune_v1.bin") if os.path.isdir(override) else override
    base = os.environ.get("XDG_CACHE_HOME") or (os.path.join(os.environ["HOME"], ".cache") if os.environ.get("HOME") else "")
    return os.path.join(base, "exllamav3", "autotune", "coop_autotune_v1.bin") if base else ""


def _load_disk():
    """load_disk_cache_locked: once per process, at the first lookup; embedded headers skipped."""
    if PROCESS.disk_loaded:
        return
    PROCESS.disk_loaded = True
    path = disk_cache_path()
    PROCESS.disk_path = path
    if not path or not os.path.exists(path):
        return
    data = Path(path).read_bytes()
    if len(data) < 16 or data[:8] != MAGIC or struct.unpack("<I", data[8:12])[0] != 1:
        return
    size = struct.unpack("<I", data[12:16])[0]
    if size < 32:
        return
    for offset in range(16, len(data) - size + 1, size):
        chunk = data[offset:offset + size]
        if chunk[:8] == MAGIC:
            continue                 # (the real reader rewinds; with 32-byte records the effect is the same)
        key, tag, block, num_sms, conc = struct.unpack("<Qiiii", chunk[:24])
        PROCESS.disk_cache[key] = (tag, block, num_sms, conc)


def _append_disk(key, pick):
    """append_disk_cache_locked: header with the first record, then 32-byte records."""
    path = disk_cache_path()
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    except OSError:
        return
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    record = struct.pack("<QiiiiII", key, pick[0], pick[1], pick[2], pick[3], 0, 0)
    try:
        with open(path, "ab") as handle:
            if write_header:
                handle.write(MAGIC + struct.pack("<II", 1, 32))
            handle.write(record)
    except OSError:
        return


def _candidates(m, k, n, K, half_k, sms):
    """Dense candidates (exl3_gemm.cu:320-372: compat shapes, max_num_sms = min(slices, SMs), concurrency 1)
    and their expansion (coop_autotune.cu:539-560). Returns [(tag, block_dim, max_sms, [num_sms, ...])]."""
    out = []
    for shape, (tm, tk, tn, _, block) in SHAPES.items():
        if k % tk or n % tn or (tm > 16 and m <= tm // 2):
            continue
        max_sms = max(min(k // tk * n // tn, sms), 1)
        total_tiles = k * n // block // 16
        lo = max(2, min(total_tiles // 32, max_sms) // 1 // 2 * 2)
        options = list(range(lo, max_sms * 85 // 100 + 1, 2)) + ([max_sms] if max_sms > 1 else [1])
        out.append((shape, block, max_sms, options))
    return out


def gemm(m, k, n, K, half_k, c_fp32, model):
    """One dense EXL3 GEMM: returns the launch (tag, block_dim, num_sms, concurrency) it used."""
    sms, major, minor = device_props()
    cc = device_class(major, minor)
    key = gemm_key(m, k, n, K, c_fp32, 0, cc, sms, model.cb, half_k)
    if key in PROCESS.launch_cache:
        return PROCESS.launch_cache[key]
    _load_disk()
    candidates = _candidates(m, k, n, K, half_k, sms)
    record = PROCESS.disk_cache.get(key)
    if record is not None:
        tag, block, num_sms, conc = record
        for c_tag, c_block, max_sms, _ in candidates:
            if c_tag == tag and c_block == block and 1 <= num_sms <= max_sms and conc == 1:
                PROCESS.launch_cache[key] = record
                return record
        WORLD.events.append(("tune_record_rejected", key))
    tag, block, max_sms, options = PROCESS.rng.choice(candidates)          # "timing"
    pick = (tag, block, PROCESS.rng.choice(options), 1)
    PROCESS.launch_cache[key] = pick
    PROCESS.tuned.append(key)
    PROCESS.disk_cache[key] = pick
    _append_disk(key, pick)
    return pick


def f16acc_enabled():
    """hgemm_f16acc::enabled(device): env read at the first call, else a timed probe; cached per process."""
    if PROCESS.f16acc is not None:
        return PROCESS.f16acc
    env = os.environ.get("EXL3_HGEMM_F16ACC")
    if env == "0":
        on = False
    elif env == "1":
        on = True
    else:
        PROCESS.probes += 1
        on = PROCESS.rng.random() < 0.5          # the rate probe (t32 / t16 >= 1.5), as noisy as it can be
    PROCESS.f16acc = on
    return on


def hgemm_f16acc_status(device=0):
    return 1 if f16acc_enabled() else 0


# ----------------------------------------------------------------------------------------------
# Jobs and the generator


class ArgmaxSampler:
    def forward(self, logits, *args, **kwargs):
        return torch.argmax(logits[0, -1]).view(1, 1)


class Job:
    """exllamav3.Job, the fields and methods exl3gen and the generator use (job.py:55-330)."""

    def __init__(self, input_ids=None, max_new_tokens=None, stop_conditions=None, sampler=None, seed=None,
                 embeddings=None, identifier=None, decode_special_tokens=False, max_rq_tokens=None, **kwargs):
        self.input_ids = input_ids
        self.max_new_tokens = int(max_new_tokens or 0)
        self.stop_tokens = {int(t) for t in (stop_conditions or []) if isinstance(t, int)}
        self.sampler = sampler or ArgmaxSampler()
        self.seed = seed
        self.rng = random.Random() if seed is None else random.Random(seed)       # job.py:229-231
        self.embeddings = embeddings or []
        self.identifier = identifier
        self.decode_special_tokens = decode_special_tokens
        self.forced_ids = None
        self.new_tokens = 0
        self.serial_number = None
        self.prefill_done = False
        self.prefill_eps = 0.0
        self.time_prefill = 0.0
        self.time_generate = 0.0
        self.generator = None
        self.photo = self.embeddings[0].photo if self.embeddings else None
        self.tokens = []
        self.slot = None
        self.cached_pages = 0        # (big-tiles) prompt-cache hit (job.py:284-288)
        self.cached_tokens = 0

    def prepare_for_queue(self, generator, serial):
        self.generator = generator
        self.serial_number = serial

    def is_prefill_done(self):
        return self.prefill_done

    def prefill(self, results, chunk_size=None):
        """job.py:1397-1416: a job whose prompt is in returns at once (no result, nothing that can raise)."""
        if self.prefill_done:
            return
        self.generator._fault("prefill", self)
        rows = int(self.input_ids.shape[-1]) - 1 + (self.embeddings[0].mm_length - 1 if self.embeddings else 0)
        # > 144 rows: reconstruct path (modules/quant/exl3.py:10, 137-144, 203); hgemm_f16acc_try asks the
        # f16acc question only when worthwhile(): M >= MIN_ROWS 384 off Blackwell (hgemm_f16acc.cu:36, 487-504, 546)
        if rows >= 384:
            self.prefill_eps = 1.0 / 128 if f16acc_enabled() else 0.0
        gen = self.generator
        pages, recurrent = getattr(gen, "pagetable", None), getattr(gen, "recurrent_cache", None)
        if pages is not None and self.photo is not None:          # big-merge: state left by another adapter
            now = adapter_key(gen.model)
            stale = {pages.owner.get(self.photo, now), now} != {now}
            if recurrent is not None:
                stale = stale or {recurrent.owner.get(self.photo, now), now} != {now}
            if stale:
                self.prefill_eps += STALE_EPS
                WORLD.events.append(("stale_prefill", self.photo))
            pages.owner[self.photo] = now
            if recurrent is not None and self.photo % 3 == 0:
                recurrent.owner[self.photo] = now
        self.generator._stash_after_prefill(self)
        self.prefill_done = True
        r = {"job": self, "stage": "prefill", "eos": False, "curr_progress": rows, "max_progress": rows,
             "serial": self.serial_number}
        if self.identifier is not None:
            r["identifier"] = self.identifier
        results.append(r)

    def receive_logits(self, logits):
        """job.py:731-781 (the NaN check is the real one's: first token only)."""
        if self.new_tokens < 1 and not bool(torch.isfinite(logits).all()):
            raise RuntimeError(f"Job {self.identifier!r} produced non-finite logits")
        return self.sampler.forward(logits), None, None, None

    def allocate_pages(self):
        self.slot = self.generator.cache.get_new_state()
        self.generator._restore_prefix(self)

    def commit_recurrent_checkpoint(self):
        """job.py:1927-1959: a job that ends (eos in iterate, generator.py:2227, or cancel, generator.py:700) leaves a
        checkpoint: cache.put -> state.stash() copies the state into a pooled buffer (recurrent.py:39-47, 293-333).
        The real one does it only at a page boundary; the stub does it every time."""
        pool = self.generator.host_pool
        buf = pool.take()
        buf.copy_(torch.full((4,), float(self.new_tokens)))
        pool.give(buf)

    def deallocate_pages(self):
        self.generator._fault("deallocate", self)       # raises before the slot goes back (rolling checkpoint first)
        if self.slot is not None:
            self.generator.cache.release_state(self.slot)
            self.slot = None


class _HostPool:
    """cache/recurrent.py:20-60 (host_pool): checkpoint buffers handed out by shape, returned on eviction and never
    freed. A buffer made inside iterate() (inference mode) is an inference tensor, and so is every later reuse of it:
    copying a checkpoint into it outside inference mode raises "Inplace update to inference tensor outside
    InferenceMode" (L4 rehearsal p10j, 12/6). The stub stashes and evicts at once, so the buffer is free again."""

    def __init__(self):
        self.free = []
        self.allocated = 0

    def take(self):
        if self.free:
            return self.free.pop()
        self.allocated += 1
        return torch.empty(4)

    def give(self, buf):
        self.free.append(buf)


class _PageTable:
    """generator/pagetable.py (big-merge, ported): which adapters made each photo's cached prompt pages. A prompt
    prefilled again reuses them (page hashes of its tokens); reset_page_table (pagetable.py 374-404) gives every page a
    fresh hash, so nothing is reused after it: here the owners and the generator's prompt-cache stash are cleared.
    metrics: the prompt-cache counters (big-tiles)."""

    def __init__(self, generator):
        self.generator = generator
        self.owner = {}
        self.metrics = {"alloc_prompt_pages": 0, "alloc_cached_pages": 0, "alloc_kv_only_pages": 0, "evictions": 0}

    def reset_page_table(self):
        WORLD.events.append(("reset_page_table", None))
        self.owner.clear()
        self.generator.stash.clear()


class _RecurrentCache:
    """cache/recurrent.py (big-merge, ported): checkpoints of prompts short enough to leave one (the stub: every third
    photo). One made under another adapter is still restored after a page reset (0-4 sw1 differed); prune_stranded
    (recurrent.py 342-358) drops every checkpoint whose pages are gone."""

    def __init__(self, pagetable):
        self.pagetable = pagetable
        self.owner = {}

    def __len__(self):
        return len(self.owner)

    def prune_stranded(self):
        stranded = [photo for photo in self.owner if photo not in self.pagetable.owner]
        for photo in stranded:
            del self.owner[photo]
        WORLD.events.append(("prune_stranded", len(stranded)))
        return len(stranded)


class Generator:
    def __init__(self, model=None, cache=None, tokenizer=None, max_batch_size=8, max_chunk_size=2048,
                 shared_chunk_size=None, prefill_cooldown=4, recurrent_checkpoint_interval=None, **kwargs):
        self.model = model
        self.cache = cache
        self.tokenizer = tokenizer
        self.max_batch_size = int(max_batch_size)
        if cache is not None:
            self.max_batch_size = min(self.max_batch_size, cache.num_slots)       # generator.py:425
        self.max_chunk_size = int(max_chunk_size)
        # (big-tiles) generator.py:315-325, 430-436
        if shared_chunk_size is None:
            shared_chunk_size = (self.max_chunk_size // 2 + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE
        assert 0 < shared_chunk_size <= self.max_chunk_size and shared_chunk_size % PAGE_SIZE == 0, \
            "shared_chunk_size must be a multiple of the page size (256) and no larger than max_chunk_size"
        if prefill_cooldown is None:
            prefill_cooldown = 4
        assert prefill_cooldown >= 0, "prefill_cooldown must not be negative"
        if recurrent_checkpoint_interval is None:
            recurrent_checkpoint_interval = 2048
        assert recurrent_checkpoint_interval % PAGE_SIZE == 0, "checkpoint interval must be a multiple of the page size (256)"
        self.shared_chunk_size = shared_chunk_size
        self.prefill_cooldown = prefill_cooldown
        self.recurrent_checkpoint_interval = recurrent_checkpoint_interval
        self.extra_kwargs = dict(kwargs)
        self.stash = set()           # stashed recurrent checkpoints, by the prompt prefix they end
        self.pagetable = _PageTable(self)        # big-merge: the two calls an adapter switch makes (sw2)
        self.recurrent_cache = _RecurrentCache(self.pagetable)
        self.calls = {"clear_queue": 0, "cancel": 0, "drained": 0}
        self.host_pool = _HostPool()
        self.pending_jobs = []
        self.active_jobs = []
        self.job_serial = 0
        self.pipeline = None         # one GPU: PrefillPipeline.plan -> None
        self._script_ids = {}

    # -- faults -------------------------------------------------------------------------------------------

    def _fault(self, where, job=None):
        """Raise when a registered fault matches. Fault dict keys:
        kind      "iterate" (decode step raises), "allocate" / "prefill" (per-job, contained by reap_failed_job),
                  "logits" (receive_logits raises for a photo: leaves iterate()), "cancel", "deallocate"
        photo     photo number (per-job kinds)
        iteration global iterate() count at which "iterate" raises
        attempts  set of attempt numbers (1 = first job enqueued for that photo) or None for every attempt
        at_token  for "logits": the new_tokens value at which it raises
        error     message (put "CUDA out of memory" in it for a memory error)
        times     how many times it may fire (None = unlimited)"""
        for fault in WORLD.faults:
            if fault.get("kind") != where:
                continue
            if fault.get("times") is not None and fault.get("fired", 0) >= fault["times"]:
                continue
            if job is not None and "photo" in fault and fault["photo"] != job.photo:
                continue
            if where == "iterate" and fault.get("iteration") not in (None, WORLD.iterations):
                continue
            if job is not None and fault.get("attempts") is not None and \
                    WORLD.enqueued.get(job.photo, 0) not in fault["attempts"]:
                continue
            if where == "logits" and fault.get("at_token", 0) != job.new_tokens:
                continue
            fault["fired"] = fault.get("fired", 0) + 1
            WORLD.events.append((where, None if job is None else job.photo))
            raise RuntimeError(fault.get("error", f"injected {where} failure"))

    # -- queue -------------------------------------------------------------------------------------------

    def num_remaining_jobs(self):
        return len(self.active_jobs) + len(self.pending_jobs)

    def enqueue(self, job):
        if isinstance(job, list):
            return [self.enqueue(j) for j in job]
        job.prepare_for_queue(self, self.job_serial)
        self.job_serial += 1
        self.pending_jobs.append(job)
        WORLD.enqueued[job.photo] = WORLD.enqueued.get(job.photo, 0) + 1
        return job.serial_number

    def cancel(self, job):
        self.calls["cancel"] += 1
        self._fault("cancel", job)
        if job in self.pending_jobs:
            self.pending_jobs.remove(job)
        elif job in self.active_jobs:
            job.commit_recurrent_checkpoint()          # generator.py:700
            job.deallocate_pages()
            self.active_jobs.remove(job)

    def clear_queue(self):
        self.calls["clear_queue"] += 1
        for job in self.active_jobs + self.pending_jobs:
            job.deallocate_pages()
        self.active_jobs.clear()
        self.pending_jobs.clear()

    def reap_failed_job(self, job, error, results):
        try:
            job.deallocate_pages()
        except Exception:
            pass
        if job in self.active_jobs:
            self.active_jobs.remove(job)
        results.append({"job": job, "serial": job.serial_number, "stage": "error", "eos": True, "error": error})

    # -- prompt cache (big-tiles) ---------------------------------------------------------------------------

    def _restore_prefix(self, job):
        """allocate_pages: the longest stashed prefix the prompt starts with (and runs past) is taken."""
        ids = tuple(job.input_ids.view(-1).tolist()) if job.input_ids is not None else ()
        best = max((len(k) for k in self.stash if len(k) < len(ids) and ids[:len(k)] == k), default=0)
        job.cached_pages, job.cached_tokens = best // PAGE_SIZE, 0
        self.pagetable.metrics["alloc_prompt_pages"] += max(0, (len(ids) - 1) // PAGE_SIZE)
        self.pagetable.metrics["alloc_cached_pages"] += job.cached_pages

    def _stash_after_prefill(self, job):
        """The first pass ends at the last page boundary (recurrent split), where the state is always stashed."""
        ids = tuple(job.input_ids.view(-1).tolist()) if job.input_ids is not None else ()
        boundary = (len(ids) - 1) // PAGE_SIZE * PAGE_SIZE
        if job.cached_pages * PAGE_SIZE < boundary:
            self.stash.add(ids[:boundary])

    # -- iteration ---------------------------------------------------------------------------------------

    def iterate(self):
        with torch.inference_mode():                   # generator.py:707 @torch.inference_mode
            return self._iterate()

    def _iterate(self):
        WORLD.iterations += 1
        if WORLD.clock is not None and WORLD.dt:
            WORLD.clock.advance(WORLD.dt)
        results = []
        # start jobs (generator.py:2280-2335)
        for job in list(self.pending_jobs):
            if len(self.active_jobs) >= self.max_batch_size:
                break
            self.pending_jobs.remove(job)
            self.active_jobs.append(job)
            try:
                self._fault("allocate", job)
                job.allocate_pages()
            except Exception as exc:
                self.reap_failed_job(job, exc, results)
                continue
            r = {"job": job, "stage": "started", "eos": False, "serial": job.serial_number}
            if job.identifier is not None:
                r["identifier"] = job.identifier
            results.append(r)
        # prefill every active job (generator.py:815-821)
        for job in list(self.active_jobs):
            try:
                job.prefill(results)
            except Exception as exc:
                self.reap_failed_job(job, exc, results)
        # decode step: nothing below is caught (iterate_gen)
        self._fault("iterate")
        decoding = [job for job in self.active_jobs if job.is_prefill_done()]
        if not decoding:
            return results
        eps = self._decode_eps(len(decoding))
        for job in decoding:
            self._decode_one(job, eps, results)
        return results

    def _decode_eps(self, bsz):
        total = 0
        for (k, n, K, half_k) in self.model.shapes:
            for c_fp32 in (0, 1):
                tag, block, num_sms, conc = gemm(bsz, k, n, K, half_k, c_fp32, self.model)
                total += tag * 7 + num_sms
        return ((total % 5) - 2) / 128.0

    def _script_tokens(self, job):
        if job.photo in self._script_ids:
            return self._script_ids[job.photo]
        script = WORLD.script(job.photo)
        if script is None:
            raise RuntimeError(f"stub: no script for photo {job.photo}")
        from kw.rt import header as kh
        codes = kh.header_codes(None)
        text = script.prefix + kh.build_header([c for c, z in zip(codes, script.z) if z > 0]) + script.body
        ids = self.tokenizer.ids(text) + ([self.tokenizer.eos_token_id] if script.stop else [])
        self._script_ids[job.photo] = (ids, script)
        return ids, script

    def _decode_one(self, job, eps, results):
        if job.photo is None and not job.embeddings:      # (big-tiles) text-only job: prefix_prime's primer
            ids, script = [], None
        else:
            ids, script = self._script_tokens(job)
        t = job.new_tokens
        vocab = self.tokenizer.vocab_size
        logits = torch.zeros((1, 1, vocab), dtype=torch.float16)
        target = ids[t] if t < len(ids) else self.tokenizer.vocab[" "]
        logits[0, 0, target] = 8.0
        steps = getattr(job, "kw_steps", None) or {}
        k = steps.get(t)
        if k is not None and script is not None and k < len(script.z):
            z = script.z[k] + eps + job.prefill_eps + adapter_shift(self.model, k)
            vshift = job.embeddings[0].vshift if job.embeddings else None
            if vshift is not None and k < len(vshift):
                z = z + vshift[k]
            logits[0, 0, job.kw_y] = z / 2
            logits[0, 0, job.kw_n] = -z / 2
        if any(f.get("kind") == "nan" and f.get("photo") == job.photo for f in WORLD.faults) and t == 0:
            logits[0, 0, 0] = float("nan")
        self._fault("logits", job)
        token, _, _, _ = job.receive_logits(logits)
        token = int(token.view(-1)[0])
        job.new_tokens += 1
        job.tokens.append(token)
        r = {"job": job, "stage": "streaming", "eos": False, "serial": job.serial_number}
        if job.identifier is not None:
            r["identifier"] = job.identifier
        if token in job.stop_tokens:
            r.update(eos=True, eos_reason="stop_token", new_tokens=job.new_tokens)
        else:
            piece = self.tokenizer.decode_one(token)
            if piece:
                r["text"] = piece
            if job.new_tokens >= job.max_new_tokens:
                r.update(eos=True, eos_reason="max_new_tokens", new_tokens=job.new_tokens)
        if r["eos"]:
            job.commit_recurrent_checkpoint()          # generator.py:2227
            job.deallocate_pages()
            self.active_jobs.remove(job)
        results.append(r)
