"""A·B fusion (contract C9, paragraph "A·B fusion"): the 실험 A probe on the generation model's own
vision features (pA), averaged with the header P(Y) of 실험 B (pB). GPU 미검증.

Runtime module, shipped in the submission ZIP: standard library and numpy only. Nothing from torch or
transformers is imported, and no file is read except the .npz handed to load_probe(). kw.rt.vlm uses it
at run time and tools/forced_exactness.py offline, so both decide with the same float64 arithmetic:

    probe = load_probe(path, known_codes=header codes)  # ProbeError when the file is not a usable probe
    rows, reason = probe_rows(probe, features)          # [{code: pA} | None] per photo; features (n, dim)
    value = fuse(pa, pb, weight, mode)                  # the fused number, Python float64 (modes below)
    value = fused_value(code, pa, pb, weight, mode, codes)   # what `code` is decided with (pB when not fused)
    fused = fused_probs(header_probs, row, weight, mode, codes)  # {header code: fused_value(...)}
    yes = decide(value, threshold)                      # value >= threshold

Modes (RuntimeConfig.fusion_mode): "prob" (default) weight * pA + (1 - weight) * pB; "logit" (Q15)
sigmoid(weight * logit(pA) + (1 - weight) * logit(pB)) with p clipped to [1e-9, 1 - 1e-9] first, the
operations of kw.expb_judge.percode_logit. codes (RuntimeConfig.fusion_codes): () = every probe code;
otherwise only those codes are fused and every other header code is decided by pB alone. fused_value() is
the one place the runtime (ForceHook, the recorded fused_probs, the runner's ranking) and the offline tools
(tools/forced_exactness.py --fused) compute the number, so they cannot drift.

Features are what kw.expa.embed._Qwen saves as "lastmean+mergermean": per photo, the float32 mean over its
tokens of the last vision block output, then the float32 mean over its merged tokens of the merger output,
concatenated in that order (1024 + 2560 = 3584 for Qwen3-VL-4B). probe_probs() is
kw.expa.probe.apply_probe() written out with the same numpy operations in the same order.
"""

import json
import math
from dataclasses import dataclass

import numpy as np

FEATURE = "lastmean+mergermean"      # the only feature layout the runtime computes
ENCODER = "qwen3vl4b-tower"          # kw.expa.embed name of the base model's vision tower (4B, the default)
ENCODERS = (ENCODER, "qwen3vl8b-tower")   # Q21: an 8B base model hooks its own tower; the probe width must
                                     # still equal the hooked tower's (kw.rt.vlm._setup_fusion checks it)
ARRAYS = ("W", "b", "mean", "std", "thresholds")
DEFAULT_WEIGHT = 0.5
MODES = ("prob", "logit")            # RuntimeConfig.fusion_mode
DEFAULT_MODE = "prob"
LOGIT_CLIP = 1e-9                    # "logit": p clipped to [1e-9, 1 - 1e-9] (kw.expb_judge._logit)


class ProbeError(ValueError):
    """The probe file cannot be used; the message says why (English, for the generator notes)."""


@dataclass(frozen=True)
class Probe:
    W: np.ndarray            # (k, dim) float64
    b: np.ndarray            # (k,)
    mean: np.ndarray         # (dim,)
    std: np.ndarray          # (dim,), > 0
    thresholds: np.ndarray   # (k,) the probe's own thresholds (not used by the fusion rule)
    codes: tuple             # k code names, column order of W
    info: dict               # the JSON `info` of the file ({} when absent)

    @property
    def dim(self):
        return int(self.W.shape[1])


def weight_value(value):
    """value as a fusion weight (float in [0, 1]), or None: a bool, anything that is not a real number,
    NaN, or a value outside [0, 1]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if 0.0 <= value <= 1.0 else None


def mode_value(value):
    """value as a fusion mode ("prob" or "logit"), or None for anything else."""
    return value if type(value) is str and value in MODES else None


def codes_value(value):
    """value as the fused codes, a tuple (() = every probe code), or None: only a list or tuple of distinct
    strings is accepted. Whether the names are header and probe codes is checked where those are known."""
    if not isinstance(value, (list, tuple)) or not all(type(code) is str for code in value):
        return None
    return tuple(value) if len(set(value)) == len(value) else None


def formula(weight, mode=DEFAULT_MODE):
    """The rule as one line for the run's messages, e.g. "0.5·P_A + 0.5·P(Y)"."""
    weight = float(weight)
    if mode == "logit":
        return f"σ({weight:g}·logit P_A + {1 - weight:g}·logit P(Y))"
    return f"{weight:g}·P_A + {1 - weight:g}·P(Y)"


def load_probe(source, known_codes=None):
    """The Probe stored in `source` (a path or a binary file object) by kw.expa.probe.save_model.

    Loaded with allow_pickle=False. Refused (ProbeError): a missing key, arrays whose shapes disagree
    (W (k, dim), b and thresholds (k,), mean and std (dim,), codes k strings), values that are not finite,
    a std that is not > 0, repeated codes, codes outside `known_codes` when given, an `info` that is not
    a JSON object, and an `info` whose "feature" is not lastmean+mergermean (or whose "encoder" is not the
    Qwen3-VL tower): the runtime computes that layout only, and another one of the same width would pass
    every shape check while meaning something else.
    """
    try:
        with np.load(source, allow_pickle=False) as data:
            names = set(data.files)
            missing = [name for name in ARRAYS + ("codes", "info") if name not in names]
            if missing:
                raise ProbeError(f"probe file lacks {missing}")
            arrays = {name: np.asarray(data[name], dtype=np.float64) for name in ARRAYS}
            raw_codes = data["codes"]
            raw_info = data["info"]
    except ProbeError:
        raise
    except Exception as exc:          # not an .npz, an object array (pickle refused), strings as numbers, ...
        raise ProbeError(f"probe file cannot be read: {type(exc).__name__}: {exc}"[:300]) from None
    if raw_codes.ndim != 1 or raw_codes.dtype.kind != "U":
        raise ProbeError(f"probe codes must be a 1-D string array, got {raw_codes.dtype} {raw_codes.shape}")
    codes = tuple(str(code) for code in raw_codes.tolist())
    try:
        info = json.loads(str(raw_info)) if raw_info.shape == () else None
    except (ValueError, RecursionError):          # RecursionError: JSON nested deeper than the parser goes
        info = None
    if not isinstance(info, dict):
        raise ProbeError("probe info must be a JSON object")
    W, b, mean, std, thresholds = (arrays[name] for name in ARRAYS)
    if W.ndim != 2 or W.shape[0] < 1 or W.shape[1] < 1:
        raise ProbeError(f"probe W must be (codes, dim), got {W.shape}")
    k, dim = W.shape
    for name, shape in (("b", (k,)), ("thresholds", (k,)), ("mean", (dim,)), ("std", (dim,))):
        if arrays[name].shape != shape:
            raise ProbeError(f"probe {name} has shape {arrays[name].shape}, expected {shape}")
    if len(codes) != k:
        raise ProbeError(f"probe has {len(codes)} codes for {k} rows of W")
    if len(set(codes)) != len(codes):
        raise ProbeError(f"probe codes repeat: {list(codes)}")
    if known_codes is not None:
        unknown = [code for code in codes if code not in set(known_codes)]
        if unknown:
            raise ProbeError(f"probe codes without a header line: {unknown}")
    for name in ARRAYS:
        if not np.isfinite(arrays[name]).all():
            raise ProbeError(f"probe {name} holds values that are not finite")
    if not (std > 0).all():
        raise ProbeError("probe std must be > 0 everywhere")
    if info.get("feature") != FEATURE:
        raise ProbeError(f"probe feature is {info.get('feature')!r}; the runtime computes {FEATURE!r} only")
    if "encoder" in info and info["encoder"] not in ENCODERS:
        raise ProbeError(f"probe encoder is {info['encoder']!r}, not one of {list(ENCODERS)!r}")
    return Probe(W, b, mean, std, thresholds, codes, info)


def probe_pixels(probe):
    """(min_pixels, max_pixels) the probe's features were computed with, as its info records them, or None
    when the info does not record them as two positive integers (kw.expa.run writes ints). Never raises."""
    try:
        preproc = probe.info["encoders"][probe.info.get("encoder", ENCODER)]["preproc"]
        pixels = preproc["min_pixels"], preproc["max_pixels"]
    except (KeyError, TypeError, IndexError):
        return None
    if not all(type(value) is int and value > 0 for value in pixels):     # no bool, no float (inf, 1.5e5)
        return None
    return pixels


def probe_probs(probe, features):
    """(n, k) float64 probabilities: kw.expa.probe.apply_probe on `features` (n, dim), same operations.
    Rows with non-finite features give non-finite probabilities (probe_rows() turns them into None)."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != probe.dim:
        raise ProbeError(f"features have shape {x.shape}, the probe needs (n, {probe.dim})")
    logits = ((x - probe.mean) / probe.std) @ probe.W.T + probe.b
    with np.errstate(over="ignore", invalid="ignore"):      # exp overflow gives 0.0, as in apply_probe
        return 1.0 / (1.0 + np.exp(-logits))


def probe_rows(probe, features):
    """([{code: pA} or None per row], reason). A row whose features or probabilities are not finite is
    None and named in `reason` ("" when every row is usable). Raises ProbeError on a wrong shape."""
    x = np.asarray(features, dtype=np.float64)
    probs = probe_probs(probe, x)
    # An infinite feature can give a finite pA of exactly 0.0 or 1.0, so the features are tested too.
    usable = np.isfinite(x).all(axis=1) & np.isfinite(probs).all(axis=1)
    rows, bad = [], []
    for index, (row, ok) in enumerate(zip(probs, usable.tolist())):
        if ok:
            rows.append({code: float(value) for code, value in zip(probe.codes, row.tolist())})
        else:
            rows.append(None)
            bad.append(index)
    reason = f"features or probe probabilities not finite for batch rows {bad}" if bad else ""
    return rows, reason


def log_odds(p):
    """log(p / (1 - p)) of p clipped to [1e-9, 1 - 1e-9], in Python float64: kw.expb_judge._logit's
    operations (np.clip, then np.log(p / (1 - p))) on one number. Finite for every p in [0, 1]."""
    p = min(max(float(p), LOGIT_CLIP), 1 - LOGIT_CLIP)
    return math.log(p / (1 - p))


def fuse(pa, pb, weight, mode=DEFAULT_MODE):
    """The fused number of one code, in Python float64.

    "prob":  weight * pA + (1 - weight) * pB
    "logit": 1 / (1 + exp(-(weight * logit(pA) + (1 - weight) * logit(pB)))), logit = log_odds(). With
             weight 0.5 this is kw.expb_judge.percode_logit's sigmoid((logit pA + logit pB) / 2) to the last
             bit: halving is exact in binary floating point, so 0.5 * a + 0.5 * b == (a + b) / 2.
    math.log / math.exp (the C library), not numpy: one number at a time gives the same bits wherever it
    runs in this process, whatever the array layout around it. Raises ValueError for another mode."""
    weight = float(weight)
    if mode == "prob":
        return weight * float(pa) + (1.0 - weight) * float(pb)
    if mode == "logit":
        z = weight * log_odds(pa) + (1.0 - weight) * log_odds(pb)
        return 1.0 / (1.0 + math.exp(-z))
    raise ValueError(f"unknown fusion mode {mode!r} (known: {', '.join(MODES)})")


def fused_value(code, pa, pb, weight, mode=DEFAULT_MODE, codes=()):
    """The value `code`'s Y/N is decided with: fuse(pA, pB, weight, mode) when pA exists and `code` is
    fused (codes empty, or `code` in codes), else pB. The one function behind ForceHook, fused_probs
    and tools/forced_exactness.py."""
    if pa is not None and (not codes or code in codes):
        return fuse(pa, pb, weight, mode)
    return float(pb)


def decide(value, threshold):
    """Y iff the value reaches the threshold (>=, as kw.rt.header.threshold_codes)."""
    return float(value) >= float(threshold)


def fused_probs(header_probs, row, weight, mode=DEFAULT_MODE, codes=()):
    """{code: value its Y/N is decided with} for every code of header_probs, in its order:
    fused_value(code, pA, pB, ...), so pB for codes outside the probe (rare codes with include_rare_codes)
    and, with codes, for the probe codes not listed. None when either input is missing."""
    if not isinstance(header_probs, dict) or not isinstance(row, dict):
        return None
    return {code: fused_value(code, row.get(code), pb, weight, mode, codes) for code, pb in header_probs.items()}


def is_probability(value):
    """A real number in [0, 1] (what the offline tools accept from a raw.jsonl)."""
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and 0.0 <= value <= 1.0
