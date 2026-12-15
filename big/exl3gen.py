"""ExLlamaV3 generator of the 27B submission (branch big-exl3; first shipped in kwater_27b_v1.zip, 2026-11-30).

It runs Qwen3.8-27B EXL3 4.00bpw with the LoRA adapter under the scoring limits, with our header rule on top
(feasibility record: 02_검증/큰모델_실행가능성.md).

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

import hashlib
import json
import math
import os
import re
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
    # (big-p10, 12/03) An adapter folder may hold vision/: a LoRA for the vision tower's Linear modules as
    # tools/vision_lora27.py writes it (fused qkv split into q/k/v_proj). On, it is attached to the vision component
    # with the adapter's text part (at start for adapter_dir, at every sw2 switch for blend members), so the photo
    # embeddings of that adapter's passes come from its own tower. Off (default) or no vision/: the tower is the base.
    "vision_lora": False,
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
    "tune_cache_sha256": "",       # sha256 of the shipped tune file (assemble27); a mismatch is noted, not fatal
    # The reconstruct (> 144-row) GEMM may use an fp16-accumulator kernel instead of cuBLAS. On Ada (L4) that is
    # considered only for M >= 384 rows with ceil(M/128)*(N/128) >= the SM count (hgemm_f16acc.cu:36, 501-503),
    # and then a rate probe timed once per process decides (hgemm_f16acc.cu:388-423, on if t32/t16 >= 1.5).
    # "0" / "1" (string or number) sets EXL3_HGEMM_F16ACC before import so no timing decides it; "" leaves the
    # probe in charge. On the L4 (det27, 4 fresh processes) the probe chose 0 every time.
    "hgemm_f16acc": "",
    # Cache warm-up only: no JSON-close cancel and no stop tokens, so every job runs to max_new_tokens and the
    # long-sequence kernel shapes reach the Triton cache. Never for a scored run.
    "warm_no_stop": False,
    # Analysis before the decision (LoRA_cls_v2, 03_계획/다음학습_설계/학습입력_형식.md, format cls_v2-2): the answer
    # starts "분석: <observation>\n영역: <boxes>\n", then the header. With N > 0 (PREFIX_TOKEN_CAP, 192) the first new
    # tokens are the model's, cut as kw/infer_cls_v2.py cuts them: at the token that brings the second newline, before
    # an end-of-turn token (dropped), or at N tokens; lines that end incomplete get close_prefix's text forced (their
    # boxes are none). The header template is forced from the next token (t0) and the Y/N logits are read at
    # t0 + decision_steps, as kw/cls_v2_format.header_start computes for training. The call's max_new_tokens counts
    # from t0. The lines never reach the output: the runner gets the text from the header on, and the observation and
    # the boxes stay in EXL3Generator.prefix_by_id for later passes. 0 = off: every job is exactly as before.
    "analysis_tokens": 0,
    # Time levers (big-tiles, 12/01; 02_검증/다음개선_조사_20261201/time_measure.md, time_verify.md, hq_review.md D2/D3).
    # All off by default: off, the Generator gets exactly the arguments it had before and every job runs as before.
    # prefill_cooldown: exllamav3's Generator argument (1.6.7 generator.py:51, 319-325). While other jobs decode, a
    # waiting prompt is fed one chunk every prefill_cooldown + 1 iterations. -1 = the engine's default (4).
    "prefill_cooldown": -1,
    # shared_chunk_size: the chunk a prompt is fed in while other jobs decode (generator.py:315-318; default
    # max_chunk_size / 2 = 1024). With max_chunk_size and cooldown 0 there is no admission throttle (generator.py
    # 798-813). 0 = the engine's default; else a multiple of 256, at most max_chunk_size.
    "shared_chunk_size": 0,
    # recurrent_checkpoint_interval: the gated-delta-net state is stashed at a page boundary of the prefill or decode
    # at least this far past the last checkpoint (job.py:1809-1874). 0 = the engine's default (2048); else a multiple
    # of 256. prefix_prime does not need it (the split's stash below is unconditional).
    "recurrent_checkpoint_interval": 0,
    # prefix_prime: before each call one job whose prompt is the shared head (chat template and system prompt up to
    # the photo) runs alone. Its first pass stops at the head's last page boundary (the recurrent split, job.py:
    # 1508-1516), where the recurrent state is always stashed (maybe_stash_recurrent with interval PAGE_SIZE, job.py:
    # 1658-1659, 1821-1825); every photo's job then takes the head's K/V pages and that state instead of feeding them
    # again (pagetable.py:265-319, job.py:1735-1751). The primer's token is dropped.
    "prefix_prime": False,
    # hazards_close_stop: a job whose header forced at least one Y is cancelled once the "hazards" array of its JSON
    # closes and is followed by what valid JSON allows ("}" or "," and a key), and its text is closed with "}" right
    # after the "]" (no scene_note). Post-processing reads scene_note only when no code is decided (kw/rt/postprocess
    # ._to_line), so that photo's line is the same. Ending jobs earlier changes the decode batches, so the other
    # photos' logits can move in the last bits (as with any schedule change): the time arms compare the lines.
    "hazards_close_stop": False,
}
SCHEDULER_KEYS = ("prefill_cooldown", "shared_chunk_size", "recurrent_checkpoint_interval")
_SAME = object()             # _job: "the generator's own thresholds"


def _is_memory_error(exc):
    """The runner's own test (CUDA / cuBLAS allocation failures included): such an error goes back to the runner,
    which halves the batch, instead of being swallowed by a member pass."""
    try:
        from kw.rt.runner import is_memory_error
        return bool(is_memory_error(exc))
    except Exception:
        return isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()
# cls_v2-2: constants and three functions of kw/cls_v2_format.py (next-train 56b46d7; not shipped, so mirrored here;
# tests/test_exl3gen_analysis.py checks the constants and runs both copies of each function on the same inputs)
ANALYSIS_PREFIX, BOXES_PREFIX, NONE_TEXT, MAX_BOXES, PREFIX_TOKEN_CAP = "분석: ", "영역: ", "없음", 3, 192
PREFIX_DONE = re.compile(r"\A분석: [^\n]*\n영역: [^\n]*\n\Z")


def prefix_complete(generated):
    """Are the prefix lines done (cls_v2_format.close_prefix returns "")? Two newlines and ending with one."""
    return generated.count("\n") >= 2 and generated.endswith("\n")


def close_prefix(generated):
    """cls_v2_format.close_prefix: the text forced after PREFIX_TOKEN_CAP tokens when the lines are not complete."""
    if prefix_complete(generated):
        return ""
    lines = generated.split("\n")
    if len(lines) >= 2 and lines[1].startswith(BOXES_PREFIX.rstrip()):
        return "\n"
    if generated.endswith("\n"):
        return f"{BOXES_PREFIX}{NONE_TEXT}\n"
    return f"\n{BOXES_PREFIX}{NONE_TEXT}\n"


def _box_ok(box):
    """cls_v2_format.format_box would accept it: four integers 0..1000, x1 < x2 and y1 < y2."""
    return len(box) == 4 and all(0 <= v <= 1000 for v in box) and box[0] < box[2] and box[1] < box[3]


def parse_boxes(line):
    """cls_v2_format.parse_boxes: the boxes of a region line, [] for "없음" or anything malformed (one bad box, more
    than MAX_BOXES, another separator or a line that is not a region line drops them all)."""
    body = line[len(BOXES_PREFIX):] if isinstance(line, str) and line.startswith(BOXES_PREFIX) else ""
    if body.strip() == NONE_TEXT:
        return []
    if not re.fullmatch(r"\[\d+,\d+,\d+,\d+\](, \[\d+,\d+,\d+,\d+\])*", body.strip()):
        return []
    boxes = [[int(v) for v in m.split(",")] for m in re.findall(r"\[([0-9,]+)\]", body)]
    if len(boxes) > MAX_BOXES or not all(_box_ok(b) for b in boxes):
        return []
    return boxes


def read_prefix(prefix, cut=None):
    """{"analysis", "boxes", "state"} of the decoded prefix lines (everything before the header). state: "ok" (the two
    lines of the format), the job's cut ("overflow", "stopped", "closed": close_prefix text was forced, so the boxes
    are none, as the format says), "malformed" (anything else). analysis: the first line after "분석: " ("" for
    "없음"; a line cut inside a character loses the replacement character), None when it does not start with it."""
    lines = prefix.split("\n")
    first = lines[0]
    analysis = first[len(ANALYSIS_PREFIX):] if first.startswith(ANALYSIS_PREFIX) else None
    if analysis == NONE_TEXT:
        analysis = ""
    if cut:
        return {"analysis": analysis.rstrip("\ufffd") if analysis else analysis, "boxes": [], "state": cut}
    state = "ok" if PREFIX_DONE.match(prefix) else "malformed"
    return {"analysis": analysis, "boxes": parse_boxes(lines[1]) if len(lines) > 1 else [], "state": state}
PAGE = 256
LIBCUDA_DIRS = ("/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/nvidia/lib64", "/usr/local/nvidia/lib",
                "/usr/lib64-nvidia", "/usr/local/cuda/compat", "/usr/lib/wsl/lib")

STATS = {"triton_launcher_builds": [], "triton_cache_files_shipped": 0, "calls": []}


def scheduler_args(settings, max_chunk_size, notes):
    """The Generator arguments the time levers ask for ({} when they are off). A value exllamav3 1.6.7 would refuse
    (generator.py:315-325, 430-431) is left out with a note instead of failing the generator's build."""
    args = {}

    def number(key):
        try:
            return int(settings.get(key, DEFAULTS[key]))
        except (TypeError, ValueError):
            notes.append(f"{key} {settings.get(key)!r} is not a number: the engine's default is used")
            return None

    cooldown = number("prefill_cooldown")
    if cooldown is not None and cooldown >= 0:
        args["prefill_cooldown"] = cooldown
    shared = number("shared_chunk_size")
    if shared:
        if 0 < shared <= max_chunk_size and shared % PAGE == 0:
            args["shared_chunk_size"] = shared
        else:
            notes.append(f"shared_chunk_size {shared} is not a multiple of {PAGE} in (0, {max_chunk_size}]: ignored")
    interval = number("recurrent_checkpoint_interval")
    if interval:
        if interval > 0 and interval % PAGE == 0:
            args["recurrent_checkpoint_interval"] = interval
        else:
            notes.append(f"recurrent_checkpoint_interval {interval} is not a positive multiple of {PAGE}: ignored")
    return args


class HazardsCloseTracker:
    """Where the "hazards" array of the first top-level JSON object closes, in a stream of decoded token pieces.

    feed(piece) returns None, or (once) the offset in the whole fed stream just after that array's "]" when it is
    confirmed: blanks, then "}" or "," blanks and '"' (a key) must follow, as in valid JSON. Anything else after the
    "]" (a stray "]" between items, then more items), or a closer that does not match the open container, gives up:
    the job then runs as it would without the stop. Text before the first "{" is skipped (the C9 header holds no
    brace); strings are skipped with their escapes (as JsonCloseTracker does); a key is a string at the object's top
    level followed by ":"; only an array value of "hazards" counts."""

    __slots__ = ("started", "stack", "in_string", "escape", "chars", "string", "key", "target", "after", "close_at",
                 "fed", "done")

    def __init__(self):
        self.started = False
        self.stack = []          # "{" / "[" of the open containers, outermost first
        self.in_string = False
        self.escape = False
        self.chars = None        # characters of a string at the object's top level (a key, or a value), else None
        self.string = None       # the last such string, until the next structural character
        self.key = None          # the key whose value comes next
        self.target = None       # stack depth of the open "hazards" array
        self.after = None        # after its "]": "close" (blanks, then "}" or ","), "comma" (blanks, then '"')
        self.close_at = None     # stream offset just after the "]"
        self.fed = 0             # characters fed so far
        self.done = False

    def feed(self, text):
        if self.done:
            return None
        base = self.fed
        self.fed += len(text)
        for i, ch in enumerate(text):
            if self.after is not None:
                if ch in " \t\r\n":
                    continue
                if (self.after == "close" and ch == "}") or (self.after == "comma" and ch == '"'):
                    self.done = True
                    return self.close_at
                if self.after == "close" and ch == ",":
                    self.after = "comma"
                    continue
                self.done = True             # not valid JSON after the "]": no stop
                return None
            if not self.started:
                if ch == "{":
                    self.started = True
                    self.stack.append("{")
                continue
            if self.in_string:
                if self.escape:
                    self.escape = False
                elif ch == "\\":
                    self.escape = True
                elif ch == '"':
                    self.in_string = False
                    if self.chars is not None:
                        self.string, self.chars = "".join(self.chars), None
                    continue
                if self.chars is not None:
                    self.chars.append(ch)
                continue
            top = len(self.stack) == 1
            if ch == '"':
                self.in_string = True
                self.chars = [] if top else None
            elif ch == ":":
                if top:
                    self.key = self.string
                self.string = None
            elif ch in "{[":
                if ch == "[" and top and self.key == "hazards" and self.target is None:
                    self.target = len(self.stack) + 1
                self.stack.append(ch)
                if top:
                    self.key, self.string = None, None
            elif ch in "}]":
                depth = len(self.stack)
                opener = self.stack.pop() if depth else None
                if opener != ("[" if ch == "]" else "{"):
                    self.done = True         # a closer that does not match: no stop
                    return None
                if ch == "]" and self.target is not None and depth == self.target:
                    self.after, self.close_at = "close", base + i + 1
                elif depth <= 1:
                    self.done = True         # the object closed without a hazards array
                    return None
            elif ch == "," and top:
                self.key, self.string = None, None
        return None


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


_TRITON = {}                    # (big-p10) prepare_triton's result, once per process: {"target", "notes"}


def prepare_triton(root, settings, notes):
    """TRITON_CACHE_DIR filled from the shipped tar, TRITON_LIBCUDA_PATH set, launcher builds counted.
    Must run before exllamav3 (and with it triton) is imported. Once per process: a second call (the generator after
    early_terms) returns the first call's folder and repeats its notes, without unpacking or hooking again."""
    if _TRITON:
        notes.extend(_TRITON["notes"])
        return _TRITON["target"]
    first = len(notes)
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
    _TRITON.update(target=target, notes=list(notes[first:]))
    return target


TUNE_HEADER = 16          # magic 'EX3ATUNE', u32 format, u32 record_size (coop_autotune.cu:28-58)


def tune_cache_path():
    """Where exllamav3 reads and appends its GEMM picks (coop_autotune.cu disk_cache_path)."""
    override = os.environ.get("EXLLAMAV3_TUNE_CACHE")
    if override:
        return os.path.join(override, "coop_autotune_v1.bin") if os.path.isdir(override) else override
    base = os.environ.get("XDG_CACHE_HOME") or (os.path.join(os.environ["HOME"], ".cache") if os.environ.get("HOME") else "")
    return os.path.join(base, "exllamav3", "autotune", "coop_autotune_v1.bin") if base else ""


def tune_file_records(data):
    """Records of a coop_autotune_v1.bin as the library reads them (coop_autotune.cu:129-170): header magic
    'EX3ATUNE', u32 format 1, u32 record size >= 32; then records; a chunk starting with the magic is an
    embedded second header (two processes appended their first record at once): only its 16 bytes are skipped.
    Returns {hash: (tag, block_dim, grid_sms, concurrency)} (last record per hash wins), or None if the
    library would ignore the whole file."""
    if len(data) < TUNE_HEADER or data[:8] != b"EX3ATUNE":
        return None
    fmt, size = int.from_bytes(data[8:12], "little"), int.from_bytes(data[12:16], "little")
    if fmt != 1 or size < 32:
        return None
    records, offset = {}, TUNE_HEADER
    while offset + size <= len(data):
        chunk = data[offset:offset + size]
        if size >= TUNE_HEADER and chunk[:8] == b"EX3ATUNE":
            offset += TUNE_HEADER
            continue
        fields = [int.from_bytes(chunk[i:i + 4], "little", signed=True) for i in (8, 12, 16, 20)]
        records[chunk[:8]] = tuple(fields)
        offset += size
    return records


def _read_tune(path):
    try:
        return tune_file_records(Path(path).read_bytes())
    except (OSError, TypeError):
        return None


def tune_records(path):
    """Distinct keys in a coop_autotune_v1.bin (0 if absent, unreadable or a format the library ignores)."""
    return len(_read_tune(path) or {})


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
    STATS["tune_cache"] = {"path": path, "records_at_start": tune_records(path), "new_records": 0,
                           "grid_sms_max": tune_grid_max(path), "device_sms": None}
    if name and _under(root, name).is_file():
        digest = hashlib.sha256(_under(root, name).read_bytes()).hexdigest()
        STATS["tune_cache"]["sha256"] = digest
        expected = settings.get("tune_cache_sha256") or ""
        if expected and expected != digest:
            notes.append(f"tune cache sha256 {digest[:12]} differs from exl3_config {expected[:12]}")
        if _read_tune(_under(root, name)) is None:
            notes.append(f"tune cache {name} is not a file the library loads (magic, format 1, record size); "
                         "GEMM kernels are timed in this process")
    STATS["tune_cache"]["bytes_at_start"] = _file_size(path)
    return path


def _file_size(path):
    try:
        return os.path.getsize(path)
    except (OSError, TypeError):
        return 0


def tune_grid_max(path):
    """Largest launch grid width (the record's num_sms: the number of SMs the picked kernel runs on, chosen by
    the tuner, coop_autotune.cu:547-610) in a tune file; 0 if none. The device's own SM count is only hashed
    into each key (exl3_gemm.cu:86, 313), so a file from another GPU simply matches no key (new_records grows);
    a width above this GPU's SM count is rejected by the library (coop_autotune.cu:240)."""
    records = _read_tune(path) or {}
    return max((r[2] for r in records.values()), default=0)


def hgemm_pin(raw):
    """exl3_config hgemm_f16acc -> (value for EXL3_HGEMM_F16ACC or "", note or ""). "0"/"1" or 0/1 pin it;
    None / "" leave the probe in charge; anything else (true/false, "yes", 2) is ignored with a note."""
    if raw is None or raw == "":
        return "", ""
    if not isinstance(raw, bool) and str(raw) in ("0", "1"):
        return str(raw), ""
    return "", f"hgemm_f16acc {raw!r} ignored (\"0\", \"1\" or \"\")"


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

        def __init__(self, *args, kw_plan=None, kw_thresholds=None, kw_analysis=0, kw_decode=None, kw_encode=None,
                     kw_answer_cap=None, kw_decide=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.kw_decide = kw_decide        # p10 blend: (step k, (y, n)) -> the P(Y) compared; None = p_yes(y, n)
            steps = {} if kw_plan is None else {s: k for k, s in enumerate(kw_plan.steps)}
            # analysis_tokens (cls_v2-2): kw_t0 is the header's first token, unknown until the two lines end; without
            # it the header starts at token 0 and the steps are the plan's, exactly as before
            self.kw_analysis = max(0, int(kw_analysis or 0))
            self.kw_rel_steps = steps
            self.kw_t0 = None if self.kw_analysis else 0
            self.kw_steps = {} if self.kw_analysis else steps
            self.kw_template = list(kw_plan.template) if kw_plan is not None and kw_thresholds is not None else []
            self.kw_y = kw_plan.y_id if kw_plan is not None else None
            self.kw_n = kw_plan.n_id if kw_plan is not None else None
            self.kw_thresholds = kw_thresholds
            self.kw_pairs = [None] * len(steps)
            self.kw_decided = [None] * len(steps)
            self.kw_decode, self.kw_encode, self.kw_answer_cap = kw_decode, kw_encode, kw_answer_cap
            self.kw_stops = frozenset(s for s in (getattr(self, "stop_tokens", None) or ()) if isinstance(s, int))
            # kw_cut: how the prefix lines ended when they were not complete: "overflow" (the cap), "stopped" (an
            # end-of-turn token, dropped) or "closed" (two newlines but not ending with one); None when complete
            self.kw_prefix_ids, self.kw_forced, self.kw_cut = [], [], None

        def _kw_begin_header(self, t0):
            self.kw_t0 = t0
            self.kw_steps = {t0 + s: k for s, k in self.kw_rel_steps.items()}
            if self.kw_answer_cap:      # the call's cap counts from the header; the engine ends the job there itself
                self.max_new_tokens = min(self.max_new_tokens, t0 + self.kw_answer_cap)   # (eos, held text emitted)

        def _kw_force(self, logits, t):
            """Emit the next forced token (close_prefix text); the header starts right after the last one."""
            token = self.kw_forced.pop(0)
            self.kw_prefix_ids.append(token)
            if not self.kw_forced:
                self._kw_begin_header(t + 1)
            return torch.tensor([[token]], dtype=torch.long, device=logits.device), None, None, None

        def _kw_cut(self, state, text):
            self.kw_cut = state
            self.kw_forced = list(self.kw_encode(close_prefix(text))) if self.kw_encode else []

        def _kw_analysis_token(self, logits, t):
            """One token before the header, as kw/infer_cls_v2.py (the bf16 validation of LoRA_cls_v2) makes the
            prefix: the model's tokens up to the one that brings the second newline; an end-of-turn token ends the
            lines early and is dropped; PREFIX_TOKEN_CAP tokens end them too. Lines that end incomplete get
            close_prefix's text forced, then the header."""
            if self.kw_forced:
                return self._kw_force(logits, t)
            out = super().receive_logits(logits)
            token = int(out[0].view(-1)[0])
            if token in self.kw_stops:                 # dropped: this step emits the first forced token instead
                self._kw_cut("stopped", self.kw_decode(self.kw_prefix_ids))
                if self.kw_forced:
                    return self._kw_force(logits, t)
                self._kw_begin_header(t)               # complete already (cannot happen: it would have begun)
                return self.receive_logits(logits)
            self.kw_prefix_ids.append(token)
            text = self.kw_decode(self.kw_prefix_ids)
            if text.count("\n") >= 2:
                if not prefix_complete(text):
                    self._kw_cut("closed", text)
                if not self.kw_forced:
                    self._kw_begin_header(t + 1)
            elif len(self.kw_prefix_ids) >= self.kw_analysis:
                self._kw_cut("overflow", text)
                if not self.kw_forced:
                    self._kw_begin_header(t + 1)
            return out

        def receive_logits(self, logits):
            t = self.new_tokens
            if self.kw_t0 is None:
                return self._kw_analysis_token(logits, t)
            k = self.kw_steps.get(t)
            if k is not None:
                pair = logits[0, -1, [self.kw_y, self.kw_n]].float().tolist()      # one small read per decision
                self.kw_pairs[k] = (float(pair[0]), float(pair[1]))
            r = t - self.kw_t0
            if self.kw_template and 0 <= r < len(self.kw_template) and self.forced_ids is None:
                if k is None:
                    token = self.kw_template[r]
                else:
                    value = kvlm.p_yes(*self.kw_pairs[k]) if self.kw_decide is None else self.kw_decide(k, self.kw_pairs[k])
                    yes = value >= self.kw_thresholds[k]
                    self.kw_decided[k] = yes
                    token = self.kw_y if yes else self.kw_n
                return torch.tensor([[token]], dtype=torch.long, device=logits.device), None, None, None
            return super().receive_logits(logits)

    return HeaderJob


class EXL3Generator:
    """Generator protocol of contract C10 on an ExLlamaV3 model."""

    def __init__(self, cfg, root, settings, knobs=None):
        self.cfg = cfg
        self.blend = None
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
        pin, note = hgemm_pin(settings.get("hgemm_f16acc"))
        if pin:
            os.environ["EXL3_HGEMM_F16ACC"] = pin
        if note:
            self.notes.append(note)
        STATS["hgemm_f16acc"] = {"env": os.environ.get("EXL3_HGEMM_F16ACC", ""), "status": None}

        started = time.time()
        import torch
        from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
        from exllamav3.generator.sampler import ArgmaxSampler
        STATS["import_sec"] = round(time.time() - started, 2)
        self.torch = torch
        self.Job = Job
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
        self.analysis_cap = max(0, int(settings["analysis_tokens"] or 0))
        self.analysis_tail_max = 16 if self.analysis_cap else 0   # cache estimate; the measured length replaces it
        self.prefix_by_id = {}         # analysis_tokens: image_id -> {"analysis", "boxes", "state", "tokens"}
        cache_tokens = int(settings["cache_tokens"]) or self.concurrency * (
            int(settings["prompt_tokens_estimate"]) + int(cfg.max_new_tokens) + self.analysis_cap
            + self.analysis_tail_max + 64)
        cache_tokens = (cache_tokens + PAGE - 1) // PAGE * PAGE
        t0 = time.time()
        self.model = Model.from_config(self.config)
        self.cache = Cache(self.model, max_num_tokens=cache_tokens, max_batch_size=self.concurrency)
        self.model.load()
        STATS["model_load_sec"] = round(time.time() - t0, 2)
        tc = STATS.get("tune_cache")
        if tc is not None:
            tc["device_sms"] = int(torch.cuda.get_device_properties(0).multi_processor_count)
            if tc["grid_sms_max"] > tc["device_sms"]:
                self.notes.append(f"tune cache grid width {tc['grid_sms_max']} exceeds this GPU's {tc['device_sms']} "
                                  "SMs: it was made on another GPU and those keys are timed in this process")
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
        self.vision_lora = None
        self.vision_skip = set()       # adapters whose vision/ part was refused: their passes use the base tower
        if settings["vision_lora"]:
            STATS["vision_lora"] = {"gen_modules": None, "loads": 0, "load_sec": 0.0, "errors": []}
            gen_dir = _under(root, settings["adapter_dir"]) if settings["adapter_dir"] else None
            vdir = _vision_dir(gen_dir) if gen_dir is not None else None
            if vdir is not None:
                problem = _vision_problem(gen_dir)
                try:
                    if problem:
                        raise RuntimeError(problem)
                    self.vision_lora = self._load_vision_lora(vdir)
                    STATS["vision_lora"]["gen_modules"] = len(self.vision_lora.target_modules)
                except Exception as exc:          # the generation adapter's text part still runs, on the base tower
                    self.vision_lora = None
                    self.vision_skip.add("gen")       # and every switch back to it does the same (no retry)
                    self._clear_lora_tensors(models=(self.vision,))
                    STATS["vision_lora"]["errors"].append(f"gen: {type(exc).__name__}: {exc}"[:300])
                    self.notes.append(f"vision LoRA of adapter_dir not loaded ({type(exc).__name__}): base vision tower")
                    print(f"주의: 생성 어댑터의 비전 LoRA를 올리지 못했습니다({type(exc).__name__}). 기본 비전 탑으로 합니다",
                          flush=True)
        STATS["exact_yn_head"] = None
        if settings["exact_yn_head"]:
            STATS["exact_yn_head"] = patch_exact_yn_head(self.model, _under(root, settings["exact_yn_head"]), torch)

        levers = scheduler_args(settings, int(settings["max_chunk_size"]), self.notes)
        self.generator = Generator(model=self.model, cache=self.cache, tokenizer=self.tokenizer,
                                   max_batch_size=self.concurrency, max_chunk_size=int(settings["max_chunk_size"]),
                                   **levers)
        STATS["scheduler"] = {"set": levers, **{key: getattr(self.generator, key, None) for key in SCHEDULER_KEYS},
                              "max_chunk_size": getattr(self.generator, "max_chunk_size", None)}
        self.hazards_stop = bool(settings["hazards_close_stop"]) and not settings["warm_no_stop"]
        STATS["hazards_close_stop"] = {"on": self.hazards_stop, "stops": 0}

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
        if self.hazards_stop and self.thresholds is None:
            self.hazards_stop = False          # without forced decisions there is no "header said Y" to stop on
            STATS["hazards_close_stop"]["on"] = False
            self.notes.append("hazards_close_stop needs header_thresholds (forced decisions): off")
        self.prime_ids, self.prime_boundary = None, 0
        if settings["prefix_prime"]:
            self._setup_prime()
        if self.analysis_cap:
            # max_new_tokens allows the longest close_prefix text on top of the cap (never a load failure)
            tails = [f"\n{BOXES_PREFIX}{NONE_TEXT}\n", f"{BOXES_PREFIX}{NONE_TEXT}\n", "\n"]
            longest = max(len(self._encode_text(text)) for text in tails)
            self.analysis_tail_max = longest
            STATS["analysis"] = {"cap_tokens": self.analysis_cap, "tail_tokens_max": longest, "photos": 0, "ok": 0,
                                 "malformed": 0, "overflow": 0, "stopped": 0, "closed": 0, "no_header": 0,
                                 "with_boxes": 0, "prefix_tokens_max": 0}
            if self.analysis_cap != PREFIX_TOKEN_CAP:
                self.notes.append(f"analysis_tokens {self.analysis_cap} is not the format's PREFIX_TOKEN_CAP "
                                  f"{PREFIX_TOKEN_CAP}: the bf16 validation (kw/infer_cls_v2.py) used {PREFIX_TOKEN_CAP}")
        if knobs:
            self.blend = self._blend_setup(knobs)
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

    def _setup_prime(self):
        """prefix_prime: the head's token ids and the page boundary the primer stashes at, or a note and off."""
        info = {"on": False, "head_tokens": None, "boundary": None, "primes": 0, "failed": 0, "seconds": 0.0,
                "head_mismatch": 0, "primer_cached_pages": []}
        STATS["prefix_prime"] = info
        try:
            ids = self.tokenizer.encode(self.prompt_head, encode_special_tokens=True)
            n = int(ids.shape[-1])
        except Exception as exc:
            self.notes.append(f"prefix_prime: the head could not be encoded ({type(exc).__name__}): off")
            return
        boundary = (n - 1) // PAGE * PAGE        # the recurrent split of a prompt of n tokens (job.py:1508-1516)
        interval = getattr(self.generator, "recurrent_checkpoint_interval", None)
        info.update(head_tokens=n, boundary=boundary, interval=interval)
        if boundary <= 0:
            self.notes.append(f"prefix_prime: the head has {n} tokens, no full page to share: off")
        else:
            self.prime_ids, self.prime_boundary = ids, boundary
            info["on"] = True

    def _engine(self):
        """Inference mode for the engine calls made outside iterate(): enqueue, cancel, clear_queue, the queue's fault
        path and the adapter switch. The engine makes its checkpoint buffers inside iterate() (@torch.inference_mode,
        generator.py:707) and reuses them (host_pool, recurrent.py:39-47); a cancel that ends a job at a page boundary
        copies its checkpoint into one (job.py:1927-1959), which outside inference mode raises "Inplace update to
        inference tensor outside InferenceMode" (L4 rehearsal p10j strict1, 12/6: the 200- and 100-photo calls were
        lost). Only autograd bookkeeping differs: the numbers are the same."""
        return self.torch.inference_mode()

    def _prime(self, started, max_time):
        """Run the primer job alone (nothing else is queued). Never raises: a primer that fails costs its time only."""
        info = STATS["prefix_prime"]
        t0 = time.time()
        try:
            job = self.Job(input_ids=self.prime_ids, max_new_tokens=1, stop_conditions=[], sampler=self.ArgmaxSampler(),
                           identifier="kw_prefix_prime", decode_special_tokens=False)
            with self._engine():
                self.generator.enqueue(job)
            steps = 0
            while self.generator.num_remaining_jobs() and steps < 64:
                if max_time is not None and time.time() - started > max_time:
                    break
                self.generator.iterate()
                steps += 1
            if self.generator.num_remaining_jobs():
                info["failed"] += 1
                self._drop_queue("after the primer")
            info["primer_cached_pages"].append(int(getattr(job, "cached_pages", 0) or 0))
        except Exception as exc:
            info["failed"] += 1
            self.notes.append(f"prefix_prime: {type(exc).__name__}"[:120])
            if self.generator.num_remaining_jobs():
                self._drop_queue("after a failed primer")
        info["primes"] += 1
        info["seconds"] = round(info["seconds"] + time.time() - t0, 3)

    def _encode_text(self, text):
        """Token ids of a forced text (close_prefix), encoded as the prompt is."""
        return [int(t) for t in self.tokenizer.encode(text, encode_special_tokens=True).view(-1).tolist()]

    def _decode_ids(self, ids):
        """Text of token ids (the prefix lines, checked for their newlines), special tokens as text, as
        kw/infer_cls_v2.py decodes them. A decoding error is not hidden: it fails the call (the runner then halves or
        falls back, and says so) instead of leaving every prefix open."""
        text = self.tokenizer.decode(self.torch.tensor([list(ids)], dtype=self.torch.long), decode_special_tokens=True)
        return text if isinstance(text, str) else (text[0] if text else "")

    def _job(self, index, image, thresholds=_SAME, decide=None):
        ids, mme = self.prompt_ids(image)
        stop = [] if self.settings["warm_no_stop"] else self.stop_ids
        extra = {}
        if self.analysis_cap:
            extra = {"kw_analysis": self.analysis_cap, "kw_decode": self._decode_ids, "kw_encode": self._encode_text,
                     "kw_answer_cap": self._answer_cap}
        job = self.HeaderJob(input_ids=ids, max_new_tokens=self._max_new, stop_conditions=stop,
                             sampler=self.ArgmaxSampler(), embeddings=[mme], identifier=index,
                             decode_special_tokens=False,
                             kw_plan=self.header, kw_thresholds=self.thresholds if thresholds is _SAME else thresholds,
                             **(dict(extra, kw_decide=decide) if decide is not None else extra))
        if self.prime_ids is not None:
            job.kw_head = ids.view(-1)[:self.prime_boundary].tolist()    # prefix_prime: checked against the primer's
        return job, ids.shape[-1], mme.mm_length

    def _take_prefix(self, image_id, job, text):
        """analysis_tokens: the text from the header on; the prefix lines go to prefix_by_id (never to the output).
        The header starts after the prefix's last newline: the decoded prefix ends with a newline and holds n of them,
        so the text is cut after its n-th newline (no reliance on the streamed pieces matching a re-decode). A job that
        ended before its header (time, cancel) gives "" and state "no_header"."""
        prefix = self._decode_ids(job.kw_prefix_ids)
        if job.kw_t0 is None or not prefix.endswith("\n"):
            info, rest = {"analysis": None, "boxes": [], "state": "no_header"}, ""
        else:
            info = read_prefix(prefix, job.kw_cut)
            parts = text.split("\n", prefix.count("\n"))
            rest = parts[-1] if len(parts) > prefix.count("\n") else ""
        self.prefix_by_id[image_id] = dict(info, tokens=len(job.kw_prefix_ids))
        a = STATS["analysis"]
        a["photos"] += 1
        a[info["state"]] += 1
        a["with_boxes"] += bool(info["boxes"])
        return rest

    def generate(self, batch, max_new_tokens, max_time=None):
        try:
            if self.blend is not None:
                return self._blend_generate(batch, max_new_tokens, max_time)
            return self._generate(batch, max_new_tokens, max_time)
        except BaseException:
            # A call that raises leaves its jobs in the engine's queue. The runner then retries the photos
            # (halved) with the same identifiers 0..n-1, and a stale job would write into a new job's text.
            self._drop_queue("after an exception")
            raise

    def _drop_queue(self, when):
        """Empty the engine's queue (never raises). clear_queue frees every job's pages before it empties the
        lists, so if a free fails the lists are emptied directly. Without faults the queue is already empty
        between calls and this is not reached."""
        try:
            with self._engine():
                self.generator.clear_queue()
        except Exception as exc:
            # clear_queue stopped at the first job whose deallocation raised: free the rest one by one
            # (deallocate_pages is a no-op for a job already freed), then empty the lists
            gen = self.generator
            for job in list(gen.active_jobs) + list(gen.pending_jobs):
                try:
                    with self._engine():
                        job.deallocate_pages()
                except Exception:
                    pass
            for name in ("active_jobs", "pending_jobs"):
                try:
                    getattr(gen, name).clear()
                except Exception:
                    pass
            # A job that kept its recurrent slot leaves fewer slots than max_batch_size; a job started past the
            # free slots is dropped at allocation (cache.py:341, generator.py:2321-2326), so start fewer at once
            try:
                free = len(self.cache.free_list)
                if 0 < free < gen.max_batch_size:
                    gen.max_batch_size = free
            except Exception:
                pass
            try:
                self.notes.append(f"clear_queue {when}: {type(exc).__name__}"[:120])
            except Exception:
                pass
            print(f"주의: 엔진 큐를 비우다 오류({type(exc).__name__}, {when}); 동시 생성 "
                  f"{getattr(gen, 'max_batch_size', '?')}장으로 계속합니다", flush=True)
        STATS["queue_cleared"] = STATS.get("queue_cleared", 0) + 1

    def _generate(self, batch, max_new_tokens, max_time=None, header_only=False, blend_inputs=None):
        """header_only (p10 member pass): the header is not forced (the model's own Y/N, as its out-of-fold run read
        it) and each GenOut gets kw_z = [logit Y - logit N per decision step] when every step was read. blend_inputs
        (p10 generation pass): per batch index, a dict of the photo's other terms (header forced with the blend) or
        a ("single", why) pair (decided by this adapter alone against knobs thresholds_single)."""
        started = time.time()
        outs = [GenOut(text=None, header_probs=None) for _ in batch]
        self.last_stats = {"n": len(batch), "seconds": 0.0}
        if max_time is not None and max_time <= 0:
            for out in outs:
                out.hit_cap, out.error = True, "no time left for this batch"
            return outs
        self._answer_cap = max(1, int(max_new_tokens))
        self._max_new = self._answer_cap + self.analysis_cap + self.analysis_tail_max
        jobs, texts, trackers, prompt_lens, vis_tokens = {}, {}, {}, [], []
        hazard_trackers = {}
        t_vision = 0.0
        for index, item in enumerate(batch):
            try:
                image = kvlm.load_image(item[1])
                t0 = time.time()
                if header_only:
                    job, n_prompt, n_vis = self._job(index, image, thresholds=None)
                elif blend_inputs is not None:
                    job, n_prompt, n_vis = self._job(index, image, **self._blend_job_args(blend_inputs[index]))
                else:
                    job, n_prompt, n_vis = self._job(index, image)
                t_vision += time.time() - t0
            except Exception as exc:
                outs[index].error = f"image: {type(exc).__name__}: {exc}"[:300]
                continue
            jobs[index], texts[index], trackers[index] = job, [], kvlm.JsonCloseTracker()
            if self.hazards_stop:
                hazard_trackers[index] = [HazardsCloseTracker(), None]    # tracker, text length when first fed
            prompt_lens.append(n_prompt)
            vis_tokens.append(n_vis)
        if not jobs:
            return outs
        if self.generator.num_remaining_jobs():         # left by an earlier call (fault path only)
            self._drop_queue("before a call")
        if self.prime_ids is not None:
            b = self.prime_boundary
            head = self.prime_ids.view(-1)[:b].tolist()
            STATS["prefix_prime"]["head_mismatch"] += sum(getattr(j, "kw_head", None) != head for j in jobs.values())
            self._prime(started, max_time)
        with self._engine():
            self.generator.enqueue(list(jobs.values()))
        done, reason, n_new, failed = {}, {}, {}, {}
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
                if r.get("stage") == "error":      # a job the engine dropped (reap_failed_job): it has no identifier
                    index = next((i for i, j in jobs.items() if j is r.get("job")), None)
                    if index is not None and index not in done:
                        done[index], reason[index], n_new[index] = True, "error", jobs[index].new_tokens
                        failed[index] = f"engine: {type(r.get('error')).__name__}: {r.get('error')}"[:300]
                    continue
                index = r.get("identifier")
                if index not in jobs or index in done:
                    continue
                piece = r.get("text", "")
                if piece:
                    job = jobs[index]
                    in_body = (not self.settings["warm_no_stop"] and job.kw_t0 is not None
                               and job.new_tokens >= job.kw_t0 + header_len)
                    if self.hazards_stop and in_body and not r.get("eos") and any(job.kw_decided):
                        held = hazard_trackers[index]
                        if held[1] is None:
                            held[1] = sum(len(t) for t in texts[index])
                        close_at = held[0].feed(piece)
                        if close_at is not None:       # the hazards array closed: end the object right after it
                            text = "".join(texts[index]) + piece
                            texts[index] = [text[:held[1] + close_at] + "}"]
                            with self._engine():
                                self.generator.cancel(job)
                            done[index], reason[index], n_new[index] = True, "hazards", job.new_tokens
                            STATS["hazards_close_stop"]["stops"] += 1
                            continue
                    texts[index].append(piece)
                    if in_body and trackers[index].feed(piece) and not r.get("eos"):
                        with self._engine():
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
                    with self._engine():
                        self.generator.cancel(job)
                except Exception:
                    pass
                reason[index], n_new[index] = ("time" if timed_out else "cap"), job.new_tokens
        if self.generator.num_remaining_jobs():         # a cancel above failed: do not let it run into the next call
            self._drop_queue("after a call")
        seconds = time.time() - started
        for index, job in jobs.items():
            text = None if index in failed else "".join(texts[index])     # None: the runner logs it as no output
            if self.analysis_cap and text is not None:
                text = self._take_prefix(batch[index][0], job, text)
            probs = None
            if self.header is not None and all(p is not None for p in job.kw_pairs):
                probs = kvlm.header_probs(self.header, self.cfg, text, job.kw_pairs)
            n_out = int(n_new[index])
            if self.analysis_cap:          # tokens from the header on: what max_new_tokens and the pacer count
                n_out = max(0, n_out - job.kw_t0) if job.kw_t0 is not None else 0
            extra = self._blend_record(blend_inputs[index], job, probs) if blend_inputs is not None else {}
            if "header_probs" in extra:
                probs = extra.pop("header_probs")
            outs[index] = GenOut(text=text, header_probs=probs, n_new_tokens=n_out,
                                 hit_cap=reason[index] in ("time", "cap", "max_new_tokens"), error=failed.get(index, ""),
                                 **extra)
            if header_only:
                pairs = job.kw_pairs
                # the steps are aligned with the codes only when the member's free-running text parsed as a complete
                # header (kvlm.header_probs); a non-finite step is no answer either: that photo is single:no_member
                ok = probs is not None and bool(pairs) and all(q is not None and math.isfinite(q[0] - q[1]) for q in pairs)
                outs[index].kw_z = [q[0] - q[1] for q in pairs] if ok else None
        reasons = {}
        for value in reason.values():
            reasons[value] = reasons.get(value, 0) + 1
        if self.analysis_cap:
            STATS["analysis"]["prefix_tokens_max"] = max([STATS["analysis"]["prefix_tokens_max"]]
                                                         + [len(j.kw_prefix_ids) for j in jobs.values()])
            states = [self.prefix_by_id.get(item[0], {}).get("state") for item in batch]
            if sum(st in ("malformed", "no_header") for st in states) * 2 > len(states) and not STATS["analysis"].get("warned"):
                STATS["analysis"]["warned"] = True       # an adapter without the cls_v2 prefix lines, most likely
                note = (f"analysis_tokens on but {sum(st == 'malformed' for st in states)} of {len(states)} prefixes "
                        f"malformed and {sum(st == 'no_header' for st in states)} without a header: is the adapter cls_v2?")
                self.notes.append(note)
                STATS.setdefault("notes", []).append(note)
        call = {"n": len(batch), "seconds": round(seconds, 2), "vision_sec": round(t_vision, 2),
                "loop_sec": round(time.time() - t_loop, 2), "iterations": iterations,
                "new_tokens": int(sum(n_new.values())), "prompt_tokens_mean": round(sum(prompt_lens) / len(prompt_lens), 1),
                "prompt_tokens_max": max(prompt_lens), "vision_tokens_max": max(vis_tokens),
                "stop_reasons": reasons, "max_new_tokens": self._max_new, "timed_out": timed_out,
                "time_prefill_sum": round(sum(getattr(j, "time_prefill", 0.0) or 0.0 for j in jobs.values()), 2),
                "time_generate_sum": round(sum(getattr(j, "time_generate", 0.0) or 0.0 for j in jobs.values()), 2),
                # prompt-cache hits (job.py:284-288): pages and tokens a job took from the cache instead of feeding
                "cached_pages_sum": sum(int(getattr(j, "cached_pages", 0) or 0) for j in jobs.values()),
                "cached_tokens_sum": sum(int(getattr(j, "cached_tokens", 0) or 0) for j in jobs.values()),
                "jobs_with_cached_pages": sum(int(getattr(j, "cached_pages", 0) or 0) > 0 for j in jobs.values())}
        STATS["calls"].append(call)
        metrics = getattr(getattr(self.generator, "pagetable", None), "metrics", None)
        if isinstance(metrics, dict):                  # page-table counters since the generator was built
            STATS["page_metrics"] = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        STATS["triton_cache_files_now"] = _count_files(self.triton_dir)
        if self.lora_counts is not None:
            STATS["lora_coverage"] = lora_coverage(self.lora_counts)
        hf = STATS.get("hgemm_f16acc")
        # Read once, after the first call. Its first job's prefill (vision + prompt, > 384 rows) has already made
        # the decision; if it had not, this read would run the probe now (hgemm_f16acc_status is enabled(0)).
        if hf is not None and hf["status"] is None:
            try:
                from exllamav3.ext import exllamav3_ext
                hf["status"] = int(exllamav3_ext.hgemm_f16acc_status(0))
            except Exception as exc:
                hf["status"] = f"n/a: {type(exc).__name__}"
        tc = STATS.get("tune_cache")
        if tc is not None:
            new = max(tune_records(self.tune_path) - tc["records_at_start"],
                      (_file_size(self.tune_path) - tc.get("bytes_at_start", 0)) // 32)
            if new > tc["new_records"]:
                print(f"주의: GEMM 커널 선택 {new}건을 실행 중에 새로 측정했습니다 (실린 파일에 없던 키, 실행마다 출력이 "
                      f"조금 달라질 수 있음)", flush=True)
            tc["new_records"] = max(new, 0)
        self.last_stats = dict(call)
        self.last_batch_info = {"padding_free": True, "grid": None, "prompt_tokens": max(prompt_lens)}
        write_stats(self.settings)
        return outs

    # -- p10 blend (knobs.json members / knn / classifier; big/knobs.py has the contract) ----------------------------

    def _blend_setup(self, knobs):
        """The blend state, or None when knobs.json only overlays settings. A blend that cannot run as written (header
        not forced, thresholds that do not cover the header codes, a member folder that is not an adapter of the
        generation adapter's modules, an engine without the sw2 switch) decides every photo by the generation adapter
        alone against thresholds_single ("single:setup"), never with the blend's thresholds on one adapter's numbers."""
        from big import knobs as kb
        if "blend" not in knobs:
            return None
        codes = list(self.header.codes) if self.header is not None else []
        single = dict(knobs.get("thresholds_single", {}))
        members = list(knobs.get("members", []))
        bl = {"knobs": knobs, "members": members, "plan_members": list(members), "on": True, "why": "", "stop": None,
              "dead": None, "gen_failures": 0, "terms": {}, "active": "gen", "dirs": {}, "targets": None,
              "cascade": (knobs.get("cascade") or {}).get("fraction"), "rank": knobs.get("max3_rank", "ratio"),
              "codes": codes, "single": {c: float(single[c]) for c in codes if c in single}}
        bl["single_list"] = [bl["single"].get(c, 0.5) for c in codes]
        STATS["blend"] = {"members": [m["name"] for m in members], "knn": "knn" in knobs, "classifier": "classifier" in knobs,
                          "plan": None, "terms": None, "stopped": None, "calls": 0, "photos_blend": 0, "photos_single": 0,
                          "switches": 0, "switch_sec": 0.0, "member_sec": {}, "member_photos": {}, "member_errors": {}}
        problems = []
        if self.header is None or self.thresholds is None:
            problems.append("the header is not forced (kw_config header_thresholds)")
        if set(single) != set(codes):
            problems.append("thresholds_single does not hold exactly the header codes")
        if set(self.cfg.header_thresholds or {}) != set(codes):
            problems.append("the blend's header_thresholds do not hold exactly the header codes")
        if "knn" in knobs or "classifier" in knobs:
            from kw.rt.codes import MAJOR_CODES   # the kNN / classifier vectors' order (big/vision_terms27.py)
            if not set(codes) <= set(MAJOR_CODES):
                problems.append("header codes outside the kNN / classifier codes")
            else:
                bl["term_index"] = [list(MAJOR_CODES).index(c) for c in codes]
        gen_dir = _under(self.root, self.settings["adapter_dir"]) if self.settings["adapter_dir"] else None
        if gen_dir is None or self.lora is None:
            problems.append("no generation adapter (adapter_dir)")
        bl["dirs"]["gen"] = gen_dir
        if members:
            if self.lora is not None:
                bl["targets"] = len(self.lora.target_modules)
            gen_targets = _adapter_targets(gen_dir) if gen_dir is not None else None
            for m in members:
                path = _under(self.root, m["adapter_dir"])
                bl["dirs"][m["name"]] = path
                why = _adapter_problem(path, gen_targets)
                if not why and self.settings["vision_lora"] and _vision_dir(path) is not None:
                    why = _vision_problem(path)
                if why:
                    problems.append(f"member {m['name']}: {why}")
            pt, rc = getattr(self.generator, "pagetable", None), getattr(self.generator, "recurrent_cache", None)
            if not callable(getattr(pt, "reset_page_table", None)) or not callable(getattr(rc, "prune_stranded", None)):
                problems.append("the engine has no pagetable.reset_page_table / recurrent_cache.prune_stranded (sw2)")
            if self.lora_counts is not None:
                self.lora_counts = None
                self.notes.append("lora_count off: the blend switches adapters")
        for m in members:
            STATS["blend"]["member_sec"][m["name"]] = 0.0
            STATS["blend"]["member_photos"][m["name"]] = 0
            STATS["blend"]["member_errors"][m["name"]] = 0
        if problems:
            self._blend_stop("setup", RuntimeError("; ".join(problems)), state=bl)
            self.notes.append(("blend off, every photo by the generation adapter alone: " + "; ".join(problems))[:300])
        return bl

    def _blend_stop(self, why, exc=None, state=None):
        """One way: from now on every photo is decided by the generation adapter alone (thresholds_single)."""
        bl = state if state is not None else self.blend
        if not bl["on"]:
            return
        bl["on"], bl["why"], bl["plan_members"] = False, why, []
        calls = STATS.get("blend", {}).get("calls", 0)
        bl["stop"] = {"why": why, "at_call": calls, "error": "" if exc is None else f"{type(exc).__name__}: {exc}"[:300]}
        STATS.setdefault("blend", {})["stopped"] = dict(bl["stop"])
        if why not in ("setup", "run_plan"):
            print(f"주의: 여러 어댑터 합산을 멈추고 생성 어댑터 하나로 정합니다 ({why})", flush=True)

    def prepare_run(self, items, available_sec):
        """Once per run, before the first call (kw.rt.runner._prepare_generator): every photo's kNN / classifier terms
        (big/vision_terms27.py), then the plan: all members, or none (every photo single:run_plan), decided from the
        photo count with fixed constants (knobs plan) against the runner's budget for that count, so a re-run makes the
        same choice; the time left is used only to step down when the start was abnormally slow. A line to print."""
        if self.blend is None:
            return None
        bl, kn = self.blend, self.blend["knobs"]
        t0 = time.time()
        if bl["on"] and ("knn" in kn or "classifier" in kn):
            if EARLY_TERMS is not None:                 # computed before the 27B loaded (big/main.py, early_terms)
                terms, stats = EARLY_TERMS
                stats = dict(stats)
            else:
                terms, stats = _compute_terms(kn, items, self.root)
                stats = dict(stats, wall_sec=round(time.time() - t0, 2))      # stats["seconds"]: per stage
            bl["terms"] = terms if isinstance(terms, dict) else {}
            STATS["blend"]["terms"] = dict(stats, photos=len(bl["terms"]))
            need = [t for t in ("knn", "classifier") if t in kn]
            if bl["on"] and not any(all((bl["terms"].get(item[0]) or {}).get(t) for t in need) for item in items):
                self._blend_stop("no_terms")              # every photo decides alone: no member pass is worth its time
        line = self._blend_plan(len(items), float(available_sec) - (time.time() - t0))
        write_stats(self.settings)
        return line

    def _blend_plan(self, n, available_sec):
        from big import knobs as kb
        from kw.rt import timebudget
        bl, kn = self.blend, self.blend["knobs"]
        plan = kn.get("plan") or kb.PLAN_DEFAULTS
        members = list(bl["members"]) if bl["on"] else []
        batch = max(1, int(self.cfg.batch_size or 50))
        calls = -(-max(n, 1) // batch)
        margin = float(plan.get("gen_margin", 1.25))
        sec = plan["sec_gen"] * margin * n
        for j, m in enumerate(members):
            share = bl["cascade"] if (bl["cascade"] and j == len(members) - 1) else 1.0
            per = _sec_hdr(plan, m["max_pixels"])
            sec += math.ceil(share * n) * per
        if members:
            sec += calls * (len(members) + 1) * plan["sec_switch"]
        terms = plan["terms"] * n / 200.0 if ("knn" in kn or "classifier" in kn) else 0.0
        budget = timebudget.TimeBudget(self.cfg, n).total
        fits = plan["fixed"] + terms + sec <= budget
        live = sec <= available_sec
        record = {"n_photos": int(n), "members": [m["name"] for m in members], "generation_estimate_sec": round(sec, 1),
                  "fixed_sec": plan["fixed"], "terms_sec": round(terms, 1), "budget_sec": round(budget, 1),
                  "available_sec": round(available_sec, 1), "fits_budget": fits, "fits_live": live}
        STATS["blend"]["plan"] = record
        if members and not (fits and live):
            self._blend_stop("run_plan")
            record["members"] = []
            return (f"여러 어댑터 합산: 하지 않음 (사진 {n}장, 생성 예상 {sec:.0f}초, 예산 {budget:.0f}초, "
                    f"남은 시간 {available_sec:.0f}초) → 생성 어댑터 하나로 정함")
        if not bl["on"]:
            return f"여러 어댑터 합산: 하지 않음 ({bl['why']}) → 생성 어댑터 하나로 정함"
        names = "+".join(["gen"] + record["members"] + (["knn"] if "knn" in kn else []) + (["classifier"] if "classifier" in kn else []))
        return f"여러 어댑터 합산: {names} (사진 {n}장, 생성 예상 {sec:.0f}초, 예산 {budget:.0f}초)"

    def _use_adapter(self, name):
        """Swap the loaded LoRA to `name` ("gen" or a member) the sw2 way (0-4, 11/30: the only setting whose outputs
        equal a fresh process of the new adapter): unload, fresh page hashes, every gated-delta-net checkpoint dropped."""
        bl = self.blend
        if bl["active"] == name:
            return
        from exllamav3.model.lora import LoRA
        t0 = time.time()
        bl["active"] = None            # until an adapter is loaded again: a failure below leaves "unknown"
        if self.lora is not None:
            self.lora.unload()
        if self.vision_lora is not None:
            self.vision_lora.unload()
            self.vision_lora = None
        with self._engine():
            self.generator.pagetable.reset_page_table()
            self.generator.recurrent_cache.prune_stranded()
        try:
            self.lora = LoRA.from_directory(self.model, str(bl["dirs"][name]), lora_scaling=float(self.settings["lora_scaling"]))
            vdir = (_vision_dir(bl["dirs"][name]) if self.settings["vision_lora"] and name not in self.vision_skip
                    else None)
            if vdir is not None:
                self.vision_lora = self._load_vision_lora(vdir)
        except BaseException:
            self.lora = None
            self.vision_lora = None
            self._clear_lora_tensors(models=(self.model, self.vision))
            raise
        reached = len(self.lora.target_modules)
        if bl["targets"] is not None and reached != bl["targets"]:
            self.lora.unload()
            self.lora = None
            if self.vision_lora is not None:
                self.vision_lora.unload()
                self.vision_lora = None
            self._clear_lora_tensors(models=(self.model, self.vision))
            raise RuntimeError(f"adapter {name} reached {reached} modules, the generation adapter {bl['targets']}")
        bl["active"] = name
        STATS["blend"]["switches"] += 1
        STATS["blend"]["switch_sec"] = round(STATS["blend"]["switch_sec"] + time.time() - t0, 3)

    def _clear_lora_tensors(self, models=None):
        """Detach every adapter tensor from every module (a load that raised halfway leaves tensors nothing points at,
        and apply_lora would add them to the next adapter's, linear.py 794-801)."""
        n = 0
        for model in (self.model,) if models is None else models:
            for module in model:
                for attr in ("lora_a_tensors", "lora_b_tensors"):
                    attached = getattr(module, attr, None)
                    if isinstance(attached, dict) and attached:
                        n += len(attached)
                        attached.clear()
        if "blend" in STATS:
            STATS["blend"]["cleared_tensors"] = STATS["blend"].get("cleared_tensors", 0) + n
        return n

    def _load_vision_lora(self, vdir):
        """The adapter's vision/ part on the vision component; every module its file names must be reached (an
        unmatched key is only printed by lora.py 186-190, so a partial match would pass silently)."""
        from exllamav3.model.lora import LoRA
        t0 = time.time()
        lora = LoRA.from_directory(self.vision, str(vdir), lora_scaling=float(self.settings["lora_scaling"]))
        want = _vision_modules(vdir)
        if len(lora.target_modules) != want:
            got = len(lora.target_modules)
            lora.unload()
            self._clear_lora_tensors(models=(self.vision,))
            raise RuntimeError(f"vision LoRA {Path(vdir).parent.name}: reached {got} of {want} modules")
        st = STATS.get("vision_lora")
        if isinstance(st, dict):
            st["loads"] += 1
            st["load_sec"] = round(st["load_sec"] + time.time() - t0, 3)
        return lora

    def _vision_pixels(self, max_pixels):
        """Context: the vision preprocessor's max_pixels for one member pass (qwen3_vl.py preprocess reads it per
        photo), restored afterwards."""
        gen = self

        class _Pixels:
            def __enter__(self):
                self.pp = gen.config.vision_pp
                self.old = self.pp.max_pixels
                self.pp.max_pixels = int(max_pixels)

            def __exit__(self, *exc):
                self.pp.max_pixels = self.old
        return _Pixels()

    def _partial_margin(self, image_id, mz):
        """How close a photo is to a threshold without the generation adapter (the cascade's ordering): min over codes
        of |z - logit(t)| with z from the members already read and the photo's terms."""
        from big import knobs as kb
        kn = self.blend["knobs"]
        b = kn["blend"]
        terms = self.blend["terms"].get(image_id, {})
        best = None
        for k, code in enumerate(self.blend["codes"]):
            num = den = 0.0
            for m in kn.get("members", []):
                if m["name"] in mz:
                    num += m["weight"] * kb._clip(mz[m["name"]][k])
                    den += m["weight"]
            z = b["members"] * (num / den) if den else 0.0
            j = self.blend["term_index"][k] if "term_index" in self.blend else k     # MAJOR_CODES order -> header order
            if b["knn"] > 0 and terms.get("knn"):
                z += b["knn"] * terms["knn"][j]
            if b["classifier"] > 0 and terms.get("classifier"):
                z += b["classifier"] * terms["classifier"][j]
            t = float(self.cfg.header_thresholds[code])
            gap = abs(z - (math.log(t) - math.log1p(-t)))
            best = gap if best is None else min(best, gap)
        return best if best is not None else 0.0

    def _blend_input(self, image_id, mz, ran, members):
        """The photo's blend input, or ("single", why)."""
        bl, kn = self.blend, self.blend["knobs"]
        if not bl["on"]:
            return ("single", bl["why"] or "off")
        terms = bl["terms"].get(image_id, {})
        knn = terms.get("knn") if "knn" in kn else None
        cls = terms.get("classifier") if "classifier" in kn else None
        if "knn" in kn and not knn:
            return ("single", "no_knn")
        if "classifier" in kn and not cls:
            return ("single", "no_classifier")
        last = members[-1]["name"] if members else None
        for m in members:
            name = m["name"]
            if name in ran and name not in mz:
                return ("single", "no_member")
            if name not in ran and not (bl["cascade"] and name == last):
                return ("single", "no_member")
        index = bl.get("term_index")          # MAJOR_CODES order -> header order, by code name
        return {"members": {name: mz[name] for name in mz}, "knn": [knn[i] for i in index] if knn else None,
                "cls": [cls[i] for i in index] if cls else None, "cls_none": terms.get("classifier_none")}

    def _blend_z(self, k, pair, inp):
        from big import knobs as kb
        return kb.blend_logit(pair[0] - pair[1], {name: z[k] for name, z in inp["members"].items()},
                              inp["knn"][k] if inp["knn"] else None, inp["cls"][k] if inp["cls"] else None,
                              self.blend["knobs"])

    def _blend_job_args(self, inp):
        if isinstance(inp, tuple):
            return {"thresholds": self.blend["single_list"]}
        from big import knobs as kb
        return {"decide": lambda k, pair, _inp=inp: kb.sigmoid(self._blend_z(k, pair, _inp))}

    def _blend_record(self, inp, job, probs):
        """GenOut fields of one generation-pass photo; "header_probs" replaces the parsed ones for a blended photo
        (sigmoid of the same z the header was forced with: the same function on the same pairs)."""
        from big import knobs as kb
        bl = self.blend
        if isinstance(inp, tuple):
            out = {"decision_mode": f"single:{inp[1]}"[:40], "decision_thresholds": dict(bl["single"])}
            if bl["stop"] is not None:
                out["ensemble_stop"] = dict(bl["stop"])
            STATS["blend"]["photos_single"] += 1
            return out
        STATS["blend"]["photos_blend"] += 1
        codes, pairs = bl["codes"], job.kw_pairs
        out = {"decision_mode": "blend"}
        if bl["rank"] == "margin":
            out["decision_rank"] = "margin"
        if pairs and all(q is not None for q in pairs):
            z = [self._blend_z(k, pairs[k], inp) for k in range(len(codes))]
            out["header_probs"] = {code: kb.sigmoid(z[k]) for k, code in enumerate(codes)}
            terms = {"gen": {code: pairs[k][0] - pairs[k][1] for k, code in enumerate(codes)}}
            for name, zs in inp["members"].items():
                terms[name] = {code: zs[k] for k, code in enumerate(codes)}
            if inp["knn"]:
                terms["knn"] = {code: inp["knn"][k] for k, code in enumerate(codes)}
            if inp["cls"]:
                terms["classifier"] = {code: inp["cls"][k] for k, code in enumerate(codes)}
            if inp.get("cls_none") is not None:          # kw_cls_v2 none head: kept for offline fitting only
                terms["classifier_none"] = inp["cls_none"]
            out["ensemble_probs"] = terms
        else:
            out["header_probs"] = probs
        return out

    def _blend_generate(self, batch, max_new_tokens, max_time=None):
        """Header-only passes of the planned members (each on its own adapter and pixels), then the generation pass with
        the header forced from the blend; the generation adapter is loaded again before that pass."""
        from big import knobs as kb
        bl, st = self.blend, STATS["blend"]
        st["calls"] += 1
        started = time.time()
        if bl["dead"]:
            return [GenOut(text=None, header_probs=None, error=bl["dead"]) for _ in batch]
        if bl["plan_members"] and int(max_new_tokens) < int(self.cfg.max_new_tokens):
            self._blend_stop("behind_schedule")       # the Pacer lowered the cap: the run is late, keep one pass
        members = list(bl["plan_members"]) if bl["on"] else []
        plan = bl["knobs"].get("plan") or kb.PLAN_DEFAULTS
        header_len = len(self.header.template) if self.header is not None and self.header.template else 47
        mz = [{} for _ in batch]
        ran = [set() for _ in batch]
        need = [t for t in ("knn", "classifier") if t in bl["knobs"]]
        sel_ok = [i for i, item in enumerate(batch)            # a photo missing a term is decided alone anyway
                  if all((bl["terms"].get(item[0]) or {}).get(t) for t in need)]
        for j, m in enumerate(members):
            if not bl["on"] or not sel_ok:
                break
            sel = list(sel_ok)
            if bl["cascade"] and j == len(members) - 1:
                earlier = [o["name"] for o in members[:j]]      # a photo missing an earlier member's z is single anyway
                order = sorted(sel, key=lambda i: (any(n not in mz[i] for n in earlier),
                                                   self._partial_margin(batch[i][0], mz[i]), batch[i][0]))
                sel = sorted(order[:math.ceil(bl["cascade"] * len(sel_ok))])
            try:
                self._use_adapter(m["name"])
            except Exception as exc:          # any load failure (memory included) ends the blend; gen is reloaded below
                self._blend_stop("member_failed", exc)
                break
            left = None if max_time is None else max_time - (time.time() - started)
            last = len(members) - 1
            later = sum(_sec_hdr(plan, o["max_pixels"])
                        * math.ceil((bl["cascade"] if bl["cascade"] and j + 1 + n == last else 1.0) * len(sel_ok))
                        for n, o in enumerate(members[j + 1:]))
            # the plan's own estimate (_blend_plan, generation x gen_margin): a member pass at the planned speed is
            # never cut; a slower one loses its own photos before the generation pass loses any time
            reserve = (plan["sec_gen"] * float(plan.get("gen_margin", 1.25)) * len(batch) + later
                       + (len(members) - j) * plan["sec_switch"])
            pass_time = None if left is None else max(1.0, left - reserve)
            t0 = time.time()
            try:
                with self._vision_pixels(m["max_pixels"]):
                    outs = self._generate([batch[i] for i in sel], header_len, pass_time, header_only=True)
            except Exception as exc:
                if _is_memory_error(exc):
                    raise
                self._drop_queue("after a member pass")
                st["member_errors"][m["name"]] += 1
                outs = [GenOut(text=None, header_probs=None, error="member pass failed") for _ in sel]
            dropped = 0
            for i, o in zip(sel, outs):
                ran[i].add(m["name"])
                z = getattr(o, "kw_z", None)
                if z is not None and not o.error:
                    mz[i][m["name"]] = z
                else:
                    dropped += 1
            if dropped:
                st.setdefault("member_dropped", {})[m["name"]] = st.get("member_dropped", {}).get(m["name"], 0) + dropped
                print(f"주의: 멤버 {m['name']} 머리줄을 사진 {dropped}장에서 얻지 못했습니다(시간 또는 오류) → 그 사진은 생성 "
                      "어댑터 하나로 정합니다", flush=True)
            st["member_sec"][m["name"]] = round(st["member_sec"][m["name"]] + time.time() - t0, 2)
            st["member_photos"][m["name"]] += len(sel)
        if bl["active"] != "gen":
            try:
                self._use_adapter("gen")
                bl["gen_failures"] = 0
            except Exception as exc:
                bl["gen_failures"] += 1
                if bl["gen_failures"] >= 2:
                    bl["dead"] = f"generation adapter could not be loaded again: {type(exc).__name__}"[:300]
                    print(f"주의: 생성 어댑터를 다시 올리지 못했습니다. 남은 사진은 기본 줄로 씁니다", flush=True)
                    return [GenOut(text=None, header_probs=None, error=bl["dead"]) for _ in batch]
                self._blend_stop("gen_reload_failed", exc)    # the runner's retry goes straight to the reload
                raise
        inputs = [self._blend_input(item[0], mz[i], ran[i], members) for i, item in enumerate(batch)]
        left = None if max_time is None else max_time - (time.time() - started)
        return self._generate(batch, max_new_tokens, left, blend_inputs=inputs)


def _adapter_targets(folder):
    try:
        return json.loads((Path(folder) / "adapter_config.json").read_text(encoding="utf-8")).get("target_modules")
    except Exception:
        return None


def _adapter_problem(folder, gen_targets):
    """Why a member folder is not usable (None when it is)."""
    folder = Path(folder)
    if not (folder / "adapter_config.json").is_file():
        return "no adapter_config.json"
    if not any((folder / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        return "no adapter_model.safetensors"
    targets = _adapter_targets(folder)
    if gen_targets is not None and targets != gen_targets:
        return "target_modules differ from the generation adapter's"
    if any(word in json.dumps(targets) for word in ("visual", "vision")):
        return "target_modules reach the vision tower"
    return None



VISION_SUBDIR = "vision"
VISION_LEAVES = ("q_proj", "k_proj", "v_proj", "proj", "linear_fc1", "linear_fc2")


def _vision_dir(folder):
    """folder/vision when that folder exists (a vision/ without its config is a problem, not "no vision part")."""
    d = Path(folder) / VISION_SUBDIR
    return d if d.is_dir() else None


def _safetensors_keys(path):
    import struct
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return [k for k in json.loads(fh.read(n)) if k != "__metadata__"]


def _vision_modules(vdir):
    """Distinct module paths of a vision/ part's weights file."""
    return len({k.rsplit(".lora_", 1)[0] for k in _safetensors_keys(Path(vdir) / "adapter_model.safetensors")})


def _vision_problem(folder):
    """Why folder/vision is not a vision LoRA this runtime attaches (tools/vision_lora27.py's form), or None."""
    d = Path(folder) / VISION_SUBDIR
    try:
        cfg = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
        keys = _safetensors_keys(d / "adapter_model.safetensors")
    except Exception as exc:
        return f"vision/ unreadable ({type(exc).__name__})"
    if not isinstance(cfg, dict) or cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern") \
            or cfg.get("modules_to_save") or str(cfg.get("bias", "none")) != "none":
        return "vision/: DoRA, rank/alpha patterns, modules_to_save or a trained bias (exllamav3 drops them)"
    if not keys:
        return "vision/: no tensors"
    halves = {}
    for key in keys:
        module, _, half = key.rpartition(".lora_")
        if ".visual." not in f".{module}" or module.rsplit(".", 1)[-1] not in VISION_LEAVES \
                or not half.startswith(("A.", "B.")) or "patch_embed" in module:
            return f"vision/: {key} is not a converted vision Linear key (tools/vision_lora27.py)"
        halves.setdefault(module, set()).add(half[0])
    lone = sorted(m for m, h in halves.items() if h != {"A", "B"})
    if lone:          # lora.py registers a module with one half, and apply_lora then skips it: a silent no-op
        return f"vision/: {lone[0]} lacks lora_A or lora_B"
    return None


def _sec_hdr(plan, max_pixels):
    """Header-pass seconds per photo at max_pixels from plan.sec_hdr ({pixels: sec}): the table value, else linear in
    pixels through the two nearest measured points (extrapolated past the ends, never below the smallest value)."""
    table = sorted((int(k), float(v)) for k, v in plan["sec_hdr"].items())
    px = int(max_pixels)
    for k, v in table:
        if k == px:
            return v
    if len(table) == 1:
        return table[0][1]
    lo = [t for t in table if t[0] < px]
    hi = [t for t in table if t[0] > px]
    (x0, y0), (x1, y1) = (lo[-1], hi[0]) if lo and hi else (table[:2] if not lo else table[-2:])
    return max(table[0][1], y0 + (y1 - y0) * (px - x0) / (x1 - x0))


def _compute_terms(kn, items, root):
    """(terms, stats) of big/vision_terms27.compute_terms with the knobs' dtype and a deadline of max(60 s,
    2 x plan terms per 200 photos); never raises."""
    from big import knobs as kb
    plan = kn.get("plan") or kb.PLAN_DEFAULTS
    cap = max(60.0, 2.0 * plan["terms"] * len(items) / 200.0)   # photos left at the cap get no term: single
    try:
        from big import vision_terms27
        dtype = next((kn[sec]["dtype"] for sec in ("knn", "classifier") if "dtype" in kn.get(sec, {})), None)
        terms, stats = vision_terms27.compute_terms([(item[0], item[1]) for item in items], kn, root,
                                                    dtype=dtype, deadline=time.monotonic() + cap)
    except Exception as exc:
        terms, stats = {}, {"error": f"{type(exc).__name__}: {exc}"[:300]}
    return terms, dict(stats if isinstance(stats, dict) else {}, cap_sec=round(cap, 1))


EARLY_TERMS = None      # (terms, stats) from early_terms, read once by prepare_run


def early_terms(root, knobs, items, seed=None):
    """(big-p10, 12/03) In the generation process, before the 27B loads (big/main.py wraps runner._model): Triton's
    cache set up first (transformers / torchvision import triton), then every photo's kNN / classifier terms with the
    GPU to themselves, freed afterwards; prepare_run uses the result. Without CUDA nothing runs (the generator is not
    built either). seed: called after torch is imported (runner.seed_everything sets torch's switches only then).
    Returns a line to print, or None. Never raises an Exception."""
    global EARLY_TERMS
    if not knobs or "blend" not in knobs or not ("knn" in knobs or "classifier" in knobs):
        return None
    t0 = time.time()
    try:
        settings = read_settings(root)
        settings.update(knobs.get("exl3", {}))
        prepare_triton(root, settings, [])
        import torch
        if not torch.cuda.is_available():
            return None
        if seed is not None:
            seed()
        terms, stats = _compute_terms(knobs, items, root)
        torch.cuda.empty_cache()
    except Exception as exc:
        terms, stats = {}, {"error": f"{type(exc).__name__}: {exc}"[:300]}
    EARLY_TERMS = (terms, dict(stats, wall_sec=round(time.time() - t0, 2), early=True))     # stats["seconds"] kept
    return f"분류기·kNN(27B 적재 전): 사진 {len(terms)}/{len(items)}장, {time.time() - t0:.1f}초"


def load_generator(cfg, root, knobs=None):
    """knobs (big/knobs.py, main.py's knobs.json): None or {} = exactly the generator of today."""
    settings = read_settings(root)
    if knobs:
        settings.update(knobs.get("exl3", {}))
        return EXL3Generator(cfg, root, settings, knobs=knobs)
    return EXL3Generator(cfg, root, settings)
