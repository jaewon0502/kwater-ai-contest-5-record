"""The real generator behind the runner (contract C10): Qwen3-VL through transformers, batched.

Runtime module, shipped in the submission ZIP: standard library, torch, PIL, transformers and (only
when an adapter folder is configured) peft. It never touches the network, reads only the model,
adapter and prompt files named by the configuration plus the photos it is handed, and writes nothing.

    generator = load_generator(cfg, root)                     # cfg: kw.rt.config.RuntimeConfig
    for batch in generator.plan_batches(items, cfg.batch_size):
        outs = generator.generate(batch, cfg.max_new_tokens, max_time=60.0)   # one GenOut per photo

There is no command of its own; the same batched path is driven by
    .venv/bin/python -m kw.infer_val --folds-file splits/folds_v1_k3_seed42.json --fold 0 --adapter RUN/epoch-3 \
        --out RUN/val_fold0_e3

What it does, and why:
* load_generator   base model from cfg.model_dir (local files only), the adapter in cfg.adapter_dir when
                   that is set (leave it "" for an already merged model), min/max pixels, left padding
                   and greedy decoding exactly as the organiser baseline sets them. CUDA runs bf16;
                   without CUDA it refuses unless cfg.allow_cpu is true (fp32, tiny test model only).
* plan_batches     groups photos by the visual-token grid the image processor will produce, computed
                   from the pixel size in the file header with the processor's own resize rule. A batch
                   of identical grids has identical prompt lengths, so nothing is padded and transformers
                   drops the attention mask (the padded path copies the key/value cache every step).
* generate         greedy decoding. A sequence stops when the first top-level JSON object closes (the
                   C9 header lines in front of it contain no brace) or at end-of-turn, so one long
                   answer no longer keeps a finished one decoding. With kw.rt.header present, P(Y) of
                   every header code is read from the raw logits at the header's decision steps.
                   With cfg.header_thresholds set, the header is written here instead (ForceHook:
                   " Y" iff P(Y) >= the code's threshold) and the model writes the JSON after it.
                   With cfg.fusion_probe set (A·B fusion, GPU 미검증), forward hooks on the vision
                   tower of this same forward give the 실험 A features of each photo, kw.rt.fusion
                   turns them into pA, and ForceHook decides each probe code with
                   w * pA + (1 - w) * P(Y) >= threshold (GenOut.probe_probs / fused_probs record both);
                   cfg.fusion_mode "logit" fuses the log-odds instead and cfg.fusion_codes limits the
                   fused codes (the others use P(Y)), both through kw.rt.fusion.fused_value.
                   A photo that cannot be read, or that fails on its own, gets GenOut.error. CUDA
                   out-of-memory, and any failure of a batch of several photos, is raised so the
                   runner can halve the batch and retry.
Qwen3.5 (Q21 ②, dev only, transformers >= 5.2): the same code; the only difference is the prompt,
which closes the thinking block (chat_template_kwargs). The model type is read from the model's config,
so a Qwen3-VL prompt is built by exactly the same call as before.
"""

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

# Offline before transformers / huggingface_hub are imported anywhere below.
for _name, _value in (
    ("HF_HUB_OFFLINE", "1"),
    ("TRANSFORMERS_OFFLINE", "1"),
    ("HF_DATASETS_OFFLINE", "1"),
    ("HF_HUB_DISABLE_TELEMETRY", "1"),
    ("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1"),
    ("HF_HUB_DISABLE_PROGRESS_BARS", "1"),
    ("DO_NOT_TRACK", "1"),
    ("TOKENIZERS_PARALLELISM", "false"),
):
    os.environ[_name] = _value

try:
    from kw.rt.generator import GenOut
except ImportError:      # the same fields (contract C10); the runner reads them by name
    @dataclass
    class GenOut:
        text: str | None
        header_probs: dict | None
        n_new_tokens: int = 0
        hit_cap: bool = False
        error: str = ""
        probe_probs: dict | None = None
        fused_probs: dict | None = None

USER_TEXT = "이 현장사진을 평가하고 지정된 JSON 하나만 출력한다."    # baseline scripts/common.py encode_sample
MIN_PIXELS = 128 * 32 * 32                                          # baseline load_model
MAX_PIXELS = 384 * 32 * 32
CPU_MAX_WEIGHT_BYTES = 2 * 2 ** 30                                  # CPU / MPS is for the tiny test model only
TRAIN_META = "kw_train_meta.json"                                   # written into every adapter folder by kw.train_lora
_SWAPPED_ORIENTATIONS = (5, 6, 7, 8)                                # EXIF orientations that exchange width and height


# ----------------------------------------------------------------------------------------------
# Photos and visual-token grids.

def _orientation(im):
    """The EXIF Orientation value of an open image, read as ImageOps.exif_transpose reads it; 1 when
    the EXIF block cannot be parsed."""
    try:
        return im.getexif().get(0x0112, 1)
    except Exception:
        return 1


def orient(im):
    """The image turned the way its EXIF Orientation says, pixel for pixel what ImageOps.exif_transpose
    gives. exif_transpose also re-serialises the EXIF block without the tag, which raises on a tag
    stored with an unexpected type (an ASCII tag holding a RATIONAL); that metadata is never used here,
    so the transpose is applied directly. Returns `im` itself when nothing is to be turned."""
    from PIL import Image
    im.load()
    methods = {
        2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }
    try:
        method = methods.get(_orientation(im))
    except TypeError:                    # a value that cannot be a key: no orientation
        method = None
    return im.transpose(method) if method is not None else im


def load_image(path):
    """The photo as the baseline feeds it: EXIF orientation applied, RGB."""
    from PIL import Image
    with Image.open(path) as im:
        return orient(im).convert("RGB")


def image_size(path):
    """(height, width) after EXIF orientation, read from the file header without decoding pixels."""
    from PIL import Image
    with Image.open(path) as im:
        width, height = im.size
        orientation = None
        # PngImageFile.getexif() decodes the whole image unless an eXIf chunk precedes the pixel data.
        if im.format != "PNG" or "exif" in im.info:
            orientation = _orientation(im)
    if orientation in _SWAPPED_ORIENTATIONS:
        height, width = width, height
    return height, width


def resize_rule(image_processor):
    """The smart_resize function the given image processor itself calls, or None if it has none."""
    import sys
    module = sys.modules.get(type(image_processor).__module__)
    rule = getattr(module, "smart_resize", None)
    return rule if callable(rule) else None


def default_resize_rule():
    """smart_resize of the Qwen2-VL / Qwen3-VL image processor (transformers 4.57.1)."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    return smart_resize


def grid_for_size(height, width, patch_size, merge_size, min_pixels, max_pixels, rule=None):
    """(rows, cols) of visual tokens for an image of this pixel size; rows * cols tokens reach the LLM."""
    factor = patch_size * merge_size
    resized_h, resized_w = (rule or default_resize_rule())(
        height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
    return resized_h // factor, resized_w // factor


def plan_grid_batches(items, grids, batch_size, pool_below=0):
    """Batches of at most batch_size items that share one grid. Deterministic.

    grids[i] is the (rows, cols) grid of items[i], or None when it could not be read.
    Groups are taken largest first (ties: larger grid, then grid value) and cut in input order;
    the batches are then ordered largest first, so full batches run before the leftovers.
    With pool_below > 0, a remainder smaller than that is not run alone: such remainders are pooled,
    sorted by token count, into mixed batches (these need padding) placed after the pure ones.
    Items with an unknown grid go last, one per batch.
    """
    batch_size = max(1, int(batch_size))
    groups, unknown = {}, []
    for item, grid in zip(items, grids):
        if grid is None:
            unknown.append(item)
        else:
            groups.setdefault(tuple(grid), []).append(item)
    ordered = sorted(groups, key=lambda g: (-len(groups[g]), -g[0] * g[1], g))
    batches, pooled = [], []
    for grid in ordered:
        members = groups[grid]
        for start in range(0, len(members), batch_size):
            chunk = members[start:start + batch_size]
            if len(chunk) < pool_below:
                pooled.extend((grid, item) for item in chunk)
            else:
                batches.append(chunk)
    batches.sort(key=len, reverse=True)                       # stable: group order is kept among equals
    pooled.sort(key=lambda entry: (-entry[0][0] * entry[0][1], entry[0]))   # stable; similar lengths together
    for start in range(0, len(pooled), batch_size):
        batches.append([item for _grid, item in pooled[start:start + batch_size]])
    batches.extend([item] for item in unknown)
    return batches


# ----------------------------------------------------------------------------------------------
# Stopping rule (plain Python, unit-tested on token sequences).

class JsonCloseTracker:
    """Has the first top-level JSON object of a text stream closed?

    Everything before the first "{" is skipped, which covers the C9 header (its lines hold no brace).
    Braces inside strings do not count; escapes inside strings are honoured. Fed with the decoded
    text of single tokens: a token that splits a multi-byte character decodes to U+FFFD, which is
    harmless because every structural character is ASCII.
    """

    __slots__ = ("started", "depth", "in_string", "escape", "closed")

    def __init__(self):
        self.started = False
        self.depth = 0
        self.in_string = False
        self.escape = False
        self.closed = False

    def feed(self, text):
        for ch in text:
            if self.closed:
                break
            if not self.started:
                if ch == "{":
                    self.started, self.depth = True, 1
                continue
            if self.in_string:
                if self.escape:
                    self.escape = False
                elif ch == "\\":
                    self.escape = True
                elif ch == '"':
                    self.in_string = False
                continue
            if ch == '"':
                self.in_string = True
            elif ch == "{":
                self.depth += 1
            elif ch == "}":
                self.depth -= 1
                if self.depth == 0:
                    self.closed = True
        return self.closed


class BatchStop:
    """Per-sequence stop decisions for one generate call.

    piece(token_id) -> decoded text of that single token. A sequence is done at an end-of-turn token
    or at the token that closes its JSON object; n_tokens counts up to and including that token.
    """

    def __init__(self, n, piece, eos_ids):
        self.piece = piece
        self.eos_ids = frozenset(eos_ids)
        self.trackers = [JsonCloseTracker() for _ in range(n)]
        self.done = [False] * n
        self.reason = [""] * n              # "eos" | "json" | "" (still running)
        self.n_tokens = [0] * n

    def push(self, rows):
        """rows[i] = the tokens sequence i produced since the last call. Returns the done flags."""
        for i, tokens in enumerate(rows):
            for token in tokens:
                if self.done[i]:
                    break                   # what generate() appends after the stop is padding
                self.n_tokens[i] += 1
                if token in self.eos_ids:
                    self.done[i], self.reason[i] = True, "eos"
                elif self.trackers[i].feed(self.piece(token)):
                    self.done[i], self.reason[i] = True, "json"
        return list(self.done)


def stop_lengths(token_rows, piece, eos_ids):
    """For whole generated sequences: [(n_tokens, reason)] where the stopping rule would have cut them."""
    stop = BatchStop(len(token_rows), piece, eos_ids)
    stop.push(token_rows)
    return list(zip(stop.n_tokens, stop.reason))


# ----------------------------------------------------------------------------------------------
# Header probabilities (contract C9). kw.rt.header belongs to another module; without it, or when it
# cannot describe this tokenizer, header_probs stays None.

@dataclass
class HeaderPlan:
    codes: tuple
    steps: tuple          # index within the generated tokens of each code's Y/N token
    y_id: int
    n_id: int
    parse: object         # kw.rt.header.parse_header
    template: tuple = ()  # token ids of the all-N header (kw.rt.header.header_template_ids); () = cannot force


def header_plan(tokenizer, cfg, notes=None):
    """HeaderPlan for this tokenizer and configuration, or None. The reason for None is appended to notes."""
    notes = notes if notes is not None else []
    try:
        from kw.rt import header
    except ImportError:
        notes.append("kw.rt.header is not available")
        return None
    try:
        codes = tuple(header.header_codes(cfg))
        steps = tuple(int(s) for s in header.decision_steps(tokenizer, cfg))
        y_id, n_id = (int(t) for t in header.yn_token_ids(tokenizer))
    except Exception as exc:     # a tokenizer the header cannot be laid out on
        notes.append(f"kw.rt.header failed: {type(exc).__name__}: {exc}"[:300])
        return None
    if len(steps) != len(codes) or list(steps) != sorted(set(steps)) or (steps and steps[0] < 0) or y_id == n_id:
        notes.append("kw.rt.header returned decision steps that do not match its codes")
        return None
    template = ()
    try:
        template = tuple(int(t) for t in header.header_template_ids(tokenizer, cfg))
    except Exception as exc:     # an older header module, or a layout it cannot write: no forcing
        notes.append(f"kw.rt.header template failed: {type(exc).__name__}: {exc}"[:300])
    if template and (not steps or steps[-1] >= len(template) or any(template[s] != n_id for s in steps)):
        notes.append("kw.rt.header template does not hold ' N' at the decision steps; header forcing is off")
        template = ()
    return HeaderPlan(codes, steps, y_id, n_id, header.parse_header, template)


def header_thresholds(plan, cfg, notes=None):
    """[threshold per header code, in header order] when cfg.header_thresholds asks for forced
    decisions, else None. The values are kw.rt.header.effective_thresholds(cfg): a code missing from
    the mapping gets 0.5 (the larger of the two logits, except on an exact tie: see ForceHook);
    unknown codes and values that are not numbers in [0, 1] are ignored with a note. The run never
    stops over this setting."""
    notes = notes if notes is not None else []
    if not getattr(cfg, "header_thresholds", None):
        return None
    if plan is None or not plan.template:
        notes.append("header_thresholds is set but the header cannot be written by the runner; the model decides")
        return None
    from kw.rt import header
    wanted = header.effective_thresholds(cfg, notes)
    if wanted is None:
        return None
    return [wanted.get(code, header.DEFAULT_THRESHOLD) for code in plan.codes]


def p_yes(y, n):
    """P(Y) from the two logits, normalised over " Y" and " N": exp(y) / (exp(y) + exp(n)), in Python
    float64 and in the form that cannot overflow. header_probs records this number and ForceHook
    decides with it, so a threshold compared with recorded probabilities means the same online."""
    diff = float(y) - float(n)
    return 1.0 / (1.0 + math.exp(-diff)) if diff >= 0 else math.exp(diff) / (1.0 + math.exp(diff))


def header_probs(plan, cfg, text, yn_logits):
    """{code: P(Y)} for one photo, or None.

    yn_logits[k] = (logit of " Y", logit of " N") at the k-th decision step; P(Y) is p_yes(y, n).
    The steps are only aligned with the codes when the generated text really starts with a complete
    header, so anything else gives None.
    """
    if plan is None or text is None or len(yn_logits) != len(plan.codes):
        return None
    try:
        decided, _rest = plan.parse(text, cfg)
    except Exception:
        return None
    if decided is None:
        return None
    return {code: p_yes(y, n) for code, (y, n) in zip(plan.codes, yn_logits)}


def _hf_hooks():
    """The transformers-side adapters, built on first use so importing this module stays light."""
    import torch
    from transformers import LogitsProcessor, StoppingCriteria

    class StopHook(StoppingCriteria):
        def __init__(self, stop, prompt_len):
            self.stop, self.prompt_len, self.seen = stop, prompt_len, 0

        def __call__(self, input_ids, scores, **kwargs):
            start = self.prompt_len + self.seen
            self.seen = input_ids.shape[1] - self.prompt_len
            done = self.stop.push(input_ids[:, start:].tolist())
            return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

    class ProbeHook(LogitsProcessor):
        """Copies the two header logits at the decision steps; the scores pass through unchanged."""

        def __init__(self, plan, prompt_len):
            self.at = {step: k for k, step in enumerate(plan.steps)}
            self.columns = [plan.y_id, plan.n_id]
            self.prompt_len = prompt_len
            self.captured = {}

        def __call__(self, input_ids, scores):
            k = self.at.get(input_ids.shape[1] - self.prompt_len)
            if k is not None:
                self.captured[k] = scores[:, self.columns].detach().float().cpu().tolist()
            return scores

    class ForceHook(LogitsProcessor):
        """Writes the header itself (contract C9 with thresholds). Over the header's tokens it allows one
        token per row: the template token, or at a decision step " Y" when p_yes(y, n) >= that code's
        threshold and " N" otherwise. y and n are the two logits the ProbeHook of the same generate
        call captured at this very step (it runs first), and the comparison is done per row in Python
        float64, so the decision is exactly (header_probs[code] >= threshold) for the recorded number.
        On an exact logit tie P(Y) is 0.5, so a 0.5 threshold writes " Y" where free greedy decoding
        (argmax, the lower token id " N" = 451 wins over " Y" = 809) writes " N".

        With `fusion` (a _FusionBatch of this generate call) the number compared is the fused value of
        each row, fusion.values(code, [p_yes(y, n) per row]): kw.rt.fusion.fused_value, i.e. the fused
        number (cfg.fusion_mode) for a fused code (cfg.fusion_codes, [] = every probe code) of a row whose
        pA exists, P(Y) itself otherwise."""

        def __init__(self, plan, prompt_len, thresholds, probe, fusion=None):
            self.at = {step: k for k, step in enumerate(plan.steps)}
            self.codes = tuple(plan.codes)
            self.template = list(plan.template)
            self.y_id, self.n_id = plan.y_id, plan.n_id
            self.thresholds = [float(t) for t in thresholds]
            self.prompt_len = prompt_len
            self.probe = probe
            self.fusion = fusion
            self.decided = {}

        def __call__(self, input_ids, scores):
            t = input_ids.shape[1] - self.prompt_len
            if t < 0 or t >= len(self.template):
                return scores
            rows = scores.shape[0]
            k = self.at.get(t)
            if k is None:
                chosen = [self.template[t]] * rows
            else:
                pairs = self.probe.captured.get(k)
                if pairs is None or len(pairs) != rows:
                    raise RuntimeError(f"header forcing: no probe logits for decision step {t}")
                values = [p_yes(y, n) for y, n in pairs]
                if self.fusion is not None:
                    values = self.fusion.values(self.codes[k], values)
                yes = [value >= self.thresholds[k] for value in values]
                chosen = [self.y_id if flag else self.n_id for flag in yes]
                self.decided[k] = yes
            index = torch.tensor(chosen, dtype=torch.long, device=scores.device)
            forced = torch.full_like(scores, float("-inf"))
            forced.scatter_(1, index.unsqueeze(1), 0.0)
            return forced

    return StopHook, ProbeHook, ForceHook


# ----------------------------------------------------------------------------------------------
# A·B fusion (cfg.fusion_probe; contract C9 paragraph "A·B fusion"; GPU 미검증). The LoRA adapter
# targets language_model layers only, so the vision tower inside the generation model is the base
# tower 실험 A was fitted on, and the prefill of generate() already runs it: two forward hooks read
# its last block and its merger there, and no second vision pass is made.

VISION_CLASS = "Qwen3VLVisionModel"


def find_vision_tower(model):
    """The one module of class Qwen3VLVisionModel inside `model` (a PEFT wrapper included), with its
    blocks and merger. Raises ValueError otherwise."""
    found = [module for module in model.modules() if type(module).__name__ == VISION_CLASS]
    if len(found) != 1:
        raise ValueError(f"{len(found)} modules of class {VISION_CLASS} in the model (need exactly one)")
    visual = found[0]
    blocks = getattr(visual, "blocks", None)
    if blocks is None or len(blocks) == 0 or getattr(visual, "merger", None) is None:
        raise ValueError(f"{VISION_CLASS} without blocks or merger")
    return visual


def vision_dims(visual):
    """(last block width, merger output width, spatial merge size) from the tower's config."""
    config = visual.config
    merge = int(getattr(visual, "spatial_merge_size", 0) or config.spatial_merge_size)
    return int(config.hidden_size), int(config.out_hidden_size), merge


class VisionCapture:
    """Forward hooks on the vision tower: per photo, the float32 mean over its tokens of the last block
    output and over its merged tokens of the merger output, as kw.expa.embed._Qwen computes them
    (torch.split by image_grid_thw, t.float().mean(0), stacked, to numpy float32). Only the first
    forward after begin() is kept (generate() runs the tower once, in the prefill). A hook never raises:
    a problem is kept in `error` and the batch falls back to header probabilities."""

    def __init__(self, visual, merge_size):
        self.unit = int(merge_size) ** 2
        self.active = False
        self.sizes = None
        self.last = self.merged = None
        self.error = ""
        self.handles = [visual.blocks[-1].register_forward_hook(self._on_last),
                        visual.merger.register_forward_hook(self._on_merged)]

    def begin(self, grid_thw):
        self.sizes = [int(t) * int(h) * int(w) for t, h, w in grid_thw.tolist()]
        self.last = self.merged = None
        self.error = ""
        self.active = True

    def end(self):
        self.active = False

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    @staticmethod
    def means(output, sizes):
        import torch
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        if not torch.is_tensor(tensor) or tensor.dim() != 2 or int(tensor.shape[0]) != sum(sizes):
            shape = tuple(tensor.shape) if torch.is_tensor(tensor) else type(tensor).__name__
            raise ValueError(f"vision output {shape} does not hold {sum(sizes)} tokens of {len(sizes)} images")
        return torch.stack([part.float().mean(0) for part in torch.split(tensor, sizes)]).cpu().numpy()

    def _take(self, name, output, sizes):
        if not self.active or getattr(self, name) is not None or self.error:
            return
        try:
            setattr(self, name, self.means(output, sizes))
        except Exception as exc:
            self.error = f"{name}: {type(exc).__name__}: {exc}"[:300]

    def _on_last(self, _module, _inputs, output):
        self._take("last", output, self.sizes or [])

    def _on_merged(self, _module, _inputs, output):
        self._take("merged", output, [n // self.unit for n in (self.sizes or [])])


class Fusion:
    """The loaded probe, the fusion rule (weight, mode, fused codes; () = every probe code) and the
    capture of one generator."""

    def __init__(self, probe, weight, capture, mode="prob", codes=()):
        self.probe, self.weight, self.capture = probe, float(weight), capture
        self.mode, self.codes = mode, tuple(codes)

    def fused_probs(self, header_probs, row):
        """kw.rt.fusion.fused_probs under this rule (the numbers the header of that row was forced with)."""
        from kw.rt import fusion
        return fusion.fused_probs(header_probs, row, self.weight, self.mode, self.codes)

    def formula(self):
        """The rule as one line for the run's messages (kw.rt.fusion.formula)."""
        from kw.rt import fusion
        return fusion.formula(self.weight, self.mode)

    def begin(self, grid_thw, n_rows):
        self.capture.begin(grid_thw)
        return _FusionBatch(self, n_rows)

    def end(self):
        self.capture.end()

    def compute(self, n_rows):
        """([{code: pA} | None] for the n_rows photos of the call, reason or "")."""
        import numpy as np
        from kw.rt import fusion
        capture = self.capture
        try:
            if capture.error:
                return [None] * n_rows, capture.error
            if capture.last is None or capture.merged is None:
                return [None] * n_rows, "the vision hooks saw no forward pass in this generate call"
            if capture.last.shape[0] != n_rows or capture.merged.shape[0] != n_rows:
                return [None] * n_rows, f"vision features for {capture.last.shape[0]} images, {n_rows} rows"
            rows, reason = fusion.probe_rows(self.probe, np.concatenate([capture.last, capture.merged], axis=1))
            return (rows, reason) if len(rows) == n_rows else ([None] * n_rows, "probe returned a wrong row count")
        except Exception as exc:
            return [None] * n_rows, f"{type(exc).__name__}: {exc}"[:300]


class _FusionBatch:
    """pA of the photos of one generate() call, computed once (at the first decision step, or after
    the call) from what the capture holds, so the forced header and the record use the same numbers."""

    def __init__(self, owner, n_rows):
        self.owner, self.n_rows = owner, n_rows
        self._rows = None
        self.reason = ""

    def rows(self):
        if self._rows is None:
            self._rows, self.reason = self.owner.compute(self.n_rows)
        return self._rows

    def values(self, code, pbs):
        """The value each row's `code` is decided with: kw.rt.fusion.fused_value under the owner's rule
        (pB without pA, or for a code the rule does not fuse)."""
        from kw.rt import fusion
        rows = self.rows()
        if len(rows) != len(pbs):
            return list(pbs)
        owner = self.owner
        return [fusion.fused_value(code, row.get(code) if row is not None else None, pb,
                                   owner.weight, owner.mode, owner.codes)
                for row, pb in zip(rows, pbs)]


def setup_fusion(model, cfg, root, plan, notes=None):
    """Fusion for cfg.fusion_probe, or None (off). Every reason for None is appended to notes; the run
    never stops over this setting: whatever _setup_fusion raises turns fusion off with a note."""
    notes = notes if notes is not None else []
    try:
        return _setup_fusion(model, cfg, root, plan, notes)
    except Exception as exc:
        notes.append(f"fusion_probe: setup failed ({type(exc).__name__}: {exc})"[:300] + "; A·B fusion is off")
        return None


def _setup_fusion(model, cfg, root, plan, notes):
    wanted = str(getattr(cfg, "fusion_probe", "") or "").strip()
    if not wanted:
        return None
    if plan is None:
        notes.append("fusion_probe is set but the header probabilities cannot be read; A·B fusion is off")
        return None
    try:
        from kw.rt import fusion
    except ImportError as exc:
        notes.append(f"fusion_probe is set but kw.rt.fusion cannot be imported ({exc}); A·B fusion is off")
        return None
    weight = fusion.weight_value(getattr(cfg, "fusion_weight_a", fusion.DEFAULT_WEIGHT))
    if weight is None:
        notes.append(f"fusion_weight_a = {getattr(cfg, 'fusion_weight_a', None)!r} is not a number in [0, 1]; A·B fusion is off")
        return None
    mode = fusion.mode_value(getattr(cfg, "fusion_mode", fusion.DEFAULT_MODE))
    if mode is None:
        notes.append(f"fusion_mode = {getattr(cfg, 'fusion_mode', None)!r}"[:200]
                     + f" is not one of {', '.join(fusion.MODES)}; A·B fusion is off")
        return None
    codes = fusion.codes_value(getattr(cfg, "fusion_codes", []))
    if codes is None:
        notes.append(f"fusion_codes = {getattr(cfg, 'fusion_codes', None)!r}"[:200]
                     + " is not a list of distinct code names; A·B fusion is off")
        return None
    try:
        probe = fusion.load_probe(_under(root, wanted), known_codes=plan.codes)
    except (fusion.ProbeError, OSError) as exc:
        notes.append(f"fusion_probe {Path(wanted).name}: {exc}"[:300] + "; A·B fusion is off")
        return None
    outside = [code for code in codes if code not in probe.codes]
    if outside:          # the probe's codes are header codes (load_probe), so this covers both
        notes.append(f"fusion_codes outside the probe's codes: {outside}"[:300] + "; A·B fusion is off")
        return None
    try:
        visual = find_vision_tower(model)
        last_width, merged_width, merge = vision_dims(visual)
    except Exception as exc:
        notes.append(f"fusion_probe: the vision tower cannot be hooked ({type(exc).__name__}: {exc})"[:300] + "; A·B fusion is off")
        return None
    if last_width + merged_width != probe.dim:
        notes.append(f"fusion_probe has {probe.dim} feature columns, the vision tower gives {last_width} + {merged_width}; "
                     "A·B fusion is off")
        return None
    pixels = fusion.probe_pixels(probe)
    if pixels is None:
        notes.append("fusion_probe info does not record the min/max pixels its features were computed with; "
                     "the pixel range is not checked")
    elif pixels != (int(cfg.min_pixels), int(cfg.max_pixels)):
        notes.append(f"fusion_probe features were computed with min/max pixels {pixels}, this run uses "
                     f"{(int(cfg.min_pixels), int(cfg.max_pixels))}; pA may be off scale")
    return Fusion(probe, weight, VisionCapture(visual, merge), mode, codes)


# ----------------------------------------------------------------------------------------------
# Loading. The same function serves the runner, kw.train_lora, kw.infer_val and tools/merge_lora.py.

def pick_device(allow_cpu=False, device="auto"):
    """(torch.device, dtype): CUDA -> bf16; CPU / MPS -> fp32, allowed only on request."""
    import torch
    if device in ("auto", "cuda") and torch.cuda.is_available():
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("이 GPU는 bf16을 지원하지 않습니다")
        return torch.device("cuda:0"), torch.bfloat16
    if device == "cuda":
        raise RuntimeError("CUDA GPU가 없습니다")
    if not allow_cpu:
        raise RuntimeError("CUDA GPU가 없습니다. CPU 실행은 allow_cpu 를 켰을 때만 됩니다(초소형 모델 테스트용).")
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS를 쓸 수 없습니다")
        return torch.device("mps"), torch.float32
    return torch.device("cpu"), torch.float32


def load_processor(model_dir, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(str(model_dir), min_pixels=min_pixels, max_pixels=max_pixels,
                                              local_files_only=True)
    processor.image_processor.size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}
    processor.tokenizer.padding_side = "left"
    return processor


def load_model(model_dir, adapter_dir=None, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
               allow_cpu=False, device="auto"):
    """(model, processor) as the baseline's load_model builds them, on whatever device is there."""
    from transformers import AutoModelForImageTextToText
    target, dtype = pick_device(allow_cpu, device)
    if target.type != "cuda":
        weight_bytes = sum(f.stat().st_size for f in Path(model_dir).glob("*.safetensors"))
        if weight_bytes > CPU_MAX_WEIGHT_BYTES:
            raise RuntimeError(f"CUDA 없이 올리기에는 모델이 너무 큽니다 ({weight_bytes / 2 ** 30:.1f}GiB). "
                               "CPU 실행은 초소형 테스트 모델만 됩니다.")
    processor = load_processor(model_dir, min_pixels, max_pixels)
    placement = {"device_map": {"": 0}} if target.type == "cuda" else {}
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_dir), dtype=dtype, attn_implementation="sdpa", local_files_only=True, **placement)
    if target.type != "cuda":
        model = model.to(target)
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    config = model.generation_config
    config.do_sample = False
    config.temperature = config.top_p = config.top_k = None
    return model, processor


# Model families whose chat template opens a thinking block unless enable_thinking is false (Q21 ②,
# Qwen3.5: transformers >= 5.2). With it false the generation prompt ends with an empty, closed block,
# and the answer (header first) is the first thing the model writes. Every other model type gets no
# extra template argument, so its prompt text is exactly what it always was.
THINKING_OFF_MODEL_TYPES = ("qwen3_5", "qwen3_5_moe")
THINK_OFF_SUFFIX = "<think>\n\n</think>\n\n"


def chat_template_kwargs(model_type):
    """Extra apply_chat_template arguments for this model type ({} for Qwen3-VL)."""
    return {"enable_thinking": False} if model_type in THINKING_OFF_MODEL_TYPES else {}


def model_type_of(model):
    """config.model_type of a loaded model (a PEFT wrapper included) or of a model folder; None if unknown."""
    if isinstance(model, (str, Path)):
        try:
            return json.loads((Path(model) / "config.json").read_text(encoding="utf-8")).get("model_type")
        except (OSError, ValueError, AttributeError):
            return None
    return getattr(getattr(model, "config", None), "model_type", None)


def build_prefix(processor, system_prompt, user_text=USER_TEXT, model_type=None):
    """The chat-template text up to the start of the assistant turn (one image placeholder inside).
    For a thinking model (THINKING_OFF_MODEL_TYPES) it ends with the empty thinking block."""
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]}]
    extra = chat_template_kwargs(model_type)
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **extra)
    if extra and not prefix.endswith(THINK_OFF_SUFFIX):
        raise RuntimeError(f"{model_type}: the generation prompt does not end with an empty thinking block")
    return prefix


def read_train_meta(adapter_dir):
    """What kw.train_lora recorded next to the adapter (prompt hash, user text, pixel range), or {}."""
    try:
        meta = json.loads((Path(adapter_dir) / TRAIN_META).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _under(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def load_generator(cfg, root):
    """The Generator of contract C10 for the model described by cfg; paths are relative to root."""
    model_dir = _under(root, cfg.model_dir)
    adapter_dir = _under(root, cfg.adapter_dir) if getattr(cfg, "adapter_dir", "") else None
    if adapter_dir is not None and not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"어댑터 폴더에 adapter_config.json 이 없습니다: {adapter_dir.name}")
    system_prompt = _under(root, cfg.prompt_file).read_text(encoding="utf-8")
    meta = read_train_meta(adapter_dir if adapter_dir is not None else model_dir)   # a merged model carries a copy
    user_text = getattr(cfg, "user_text", "") or meta.get("user_text") or USER_TEXT
    model, processor = load_model(model_dir, adapter_dir, cfg.min_pixels, cfg.max_pixels,
                                  allow_cpu=bool(getattr(cfg, "allow_cpu", False)))
    generator = VLMGenerator(model, processor, system_prompt, cfg, user_text)
    generator.train_meta = meta
    generator.fusion = setup_fusion(generator.model, cfg, root, generator.header, generator.notes)
    return generator


# ----------------------------------------------------------------------------------------------

class VLMGenerator:
    """Generator protocol of contract C10 on a loaded model."""

    def __init__(self, model, processor, system_prompt, cfg=None, user_text=USER_TEXT):
        self.model = model.eval()
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.cfg = cfg
        self.device = next(model.parameters()).device
        self.system_prompt = system_prompt
        self.user_text = user_text
        self.model_type = model_type_of(model)
        self.prefix = build_prefix(processor, system_prompt, user_text, self.model_type)
        self.notes = []                      # why something optional is off (read by kw.infer_val)
        self.header = header_plan(self.tokenizer, cfg, self.notes)
        self.thresholds = header_thresholds(self.header, cfg, self.notes)   # None = the model writes its header
        self.fusion = None                   # Fusion when cfg.fusion_probe is usable (set by load_generator)
        self._fusion_reasons = set()         # fallback reasons already put in notes
        self.train_meta = {}
        self.last_stats = {}                 # filled by generate(); read by kw.infer_val
        self.last_batch_info = {}            # subset of last_stats in the shape kw.rt.generator documents
        # Remainders smaller than this are pooled into mixed (padded) batches instead of running
        # alone. 0 keeps every batch padding-free, which is what contract C10 describes.
        self.pool_below = int(getattr(cfg, "pool_below", 0) or 0)
        self._rule = resize_rule(processor.image_processor)
        self._pieces = {}
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        self.eos_ids = frozenset(int(t) for t in eos + [self.tokenizer.convert_tokens_to_ids("<|im_end|>")]
                                 if isinstance(t, int) and t >= 0)

    # -- planning --------------------------------------------------------------------------

    def grid_of(self, path):
        """(rows, cols) of visual tokens for the photo at path, from its header; None when unknown."""
        if self._rule is None:
            return None
        ip = self.processor.image_processor
        try:
            height, width = image_size(path)
            return grid_for_size(height, width, ip.patch_size, ip.merge_size,
                                 ip.size["shortest_edge"], ip.size["longest_edge"], self._rule)
        except Exception:                    # unreadable header, extreme aspect ratio: batched alone
            return None

    def plan_batches(self, items, batch_size):
        """Batches of at most batch_size photos that share one grid (see plan_grid_batches)."""
        return plan_grid_batches(items, [self.grid_of(item[1]) for item in items], batch_size, self.pool_below)

    # -- generation ------------------------------------------------------------------------

    def _piece(self, token_id):
        text = self._pieces.get(token_id)
        if text is None:
            text = self.tokenizer.decode([token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            self._pieces[token_id] = text
        return text

    def encode(self, images):
        """Processor output for a list of loaded photos, moved to the model's device."""
        return self.processor(text=[self.prefix] * len(images), images=images, padding=True,
                              return_tensors="pt").to(self.device)

    def generate(self, batch, max_new_tokens, max_time=None):
        """One GenOut per photo of batch, in order; whenever it returns, it returns len(batch) items.

        max_time (seconds) covers photo loading and decoding; it is checked between decode steps, so
        the first forward pass over the prompt always completes.
        """
        import torch
        started = time.time()
        outs = [GenOut(text=None, header_probs=None) for _ in batch]
        self.last_stats = {"n": len(batch), "seconds": 0.0}
        self.last_batch_info = {}
        if max_time is not None and max_time <= 0:
            for out in outs:
                out.hit_cap, out.error = True, "no time left for this batch"
            return outs
        images, kept = [], []
        for index, item in enumerate(batch):
            try:
                images.append(load_image(item[1]))
                kept.append(index)
            except Exception as exc:
                outs[index].error = f"image: {type(exc).__name__}: {exc}"[:300]
        if not kept:
            return outs
        remaining = None if max_time is None else max(max_time - (time.time() - started), 0.01)
        failure = None
        try:
            results = self._generate(images, max(1, int(max_new_tokens)), remaining)
        except Exception as exc:
            where = exc.__traceback__
            while where.tb_next is not None:
                where = where.tb_next
            failure = (isinstance(exc, torch.cuda.OutOfMemoryError),
                       f"{type(exc).__name__}: {exc} (at {Path(where.tb_frame.f_code.co_filename).name}:{where.tb_lineno})"[:400])
        if failure is not None:
            # Raised from here, outside the handler, so the new exception does not keep the failed
            # call's frames (inputs and key/value cache on the GPU) alive while the caller retries.
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.last_stats["seconds"] = time.time() - started
            is_memory, message = failure
            if is_memory:
                raise torch.cuda.OutOfMemoryError(message)
            if len(kept) > 1:                # not attributable to one photo: let the caller halve the batch
                raise RuntimeError("generate: " + message)
            outs[kept[0]].error = "generate: " + message
            return outs
        for index, result in zip(kept, results):
            outs[index] = result
        self.last_stats["seconds"] = time.time() - started
        return outs

    def _generate(self, images, max_new_tokens, max_time):
        import torch
        from transformers import LogitsProcessorList, StoppingCriteriaList
        StopHook, ProbeHook, ForceHook = _hf_hooks()
        inputs = self.encode(images)
        prompt_len = inputs["input_ids"].shape[1]
        stop = BatchStop(len(images), self._piece, self.eos_ids)
        hooks = {"stopping_criteria": StoppingCriteriaList([StopHook(stop, prompt_len)])}
        probe = None
        batch_fusion = None
        if self.fusion is not None and self.header is not None:
            batch_fusion = self.fusion.begin(inputs["image_grid_thw"], len(images))
        if self.header is not None:
            probe = ProbeHook(self.header, prompt_len)
            processors = [probe]
            if self.thresholds is not None:      # order matters: the probe reads the logits before forcing
                processors.append(ForceHook(self.header, prompt_len, self.thresholds, probe, batch_fusion))
            hooks["logits_processor"] = LogitsProcessorList(processors)
        if max_time is not None:
            hooks["max_time"] = float(max_time)
        merge = self.processor.image_processor.merge_size
        grids = [[int(h) // merge, int(w) // merge] for _t, h, w in inputs["image_grid_thw"].tolist()]
        padded = bool((inputs["attention_mask"] == 0).any())
        self.last_stats.update(prompt_tokens=int(prompt_len), padded=padded, grids=grids)
        self.last_batch_info = {"padding_free": not padded, "grid": grids[0] if len({tuple(g) for g in grids}) == 1 else None,
                                "prompt_tokens": int(prompt_len)}
        try:
            with torch.inference_mode():
                ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True, **hooks)
        finally:
            if batch_fusion is not None:
                self.fusion.end()
        new_ids = ids[:, prompt_len:].tolist()
        del ids, inputs
        self.last_stats.update(steps=len(new_ids[0]) if new_ids else 0, stop=list(stop.reason))
        fusion_rows = self._fusion_rows(batch_fusion)
        outs = []
        for i, tokens in enumerate(new_ids):
            n_new = stop.n_tokens[i] if stop.done[i] else len(tokens)
            text = self.tokenizer.decode(tokens[:n_new], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            probs = None
            if probe is not None and len(probe.captured) == len(self.header.steps):
                probs = header_probs(self.header, self.cfg, text,
                                     [probe.captured[k][i] for k in range(len(self.header.steps))])
            out = GenOut(text=text, header_probs=probs, n_new_tokens=int(n_new), hit_cap=not stop.done[i])
            if fusion_rows is not None and fusion_rows[i] is not None:
                out.probe_probs = dict(fusion_rows[i])
                out.fused_probs = self.fusion.fused_probs(probs, fusion_rows[i])
            outs.append(out)
        return outs

    def _fusion_rows(self, batch_fusion):
        """pA per row of the call just made (None without fusion). A fallback reason goes to
        last_stats["fusion_fallback"] ("" when every row has pA) and, the first time, to notes."""
        if batch_fusion is None:
            return None
        rows = batch_fusion.rows()
        reason = batch_fusion.reason
        self.last_stats["fusion_fallback"] = reason
        if reason and reason not in self._fusion_reasons and len(self._fusion_reasons) < 20:
            self._fusion_reasons.add(reason)
            self.notes.append(f"A·B fusion fell back to header probabilities: {reason}"[:300])
        return rows
