"""Y/N header of answer format v1h (CONTRACTS C9): write it, read it back, locate its Y/N tokens.

Runtime module, shipped in the submission ZIP: standard library only, no network, no file access.
The tokenizer is an object handed in by the caller; nothing is imported from transformers here.

The answer starts with one line per active code, in kw.rt.codes.active_codes() order, then the C6
JSON object:

    fall_height: N
    slip_trip: Y
    ...
    other: N
    {"scene_state":"hazard","hazards":[...],"scene_note":"..."}

The space before Y/N is part of the format: " Y" and " N" are single tokens, while ":N" without
the space merges into one token and ":Y" does not.

The last section holds the header-threshold rule (RuntimeConfig.header_thresholds):
effective_thresholds(cfg) validates the setting, threshold_codes(probs, thresholds, max_hazards)
picks the codes a photo keeps.

Print the token facts measured with the local tokenizer (dev machine):
    .venv/bin/python -m kw.convert facts
"""

import math

from kw.rt import postprocess
from kw.rt.codes import active_codes

YES, NO = "Y", "N"


def header_codes(cfg=None):
    """Codes that have a header line, in line order: 8 by default, 11 with include_rare_codes."""
    return active_codes(postprocess.include_rare_codes(cfg))


def build_header(codes, cfg=None):
    """The header text for a photo whose hazard codes are `codes`; the trailing newline is included.

    `codes` is a collection of code names, or {code: bool} as kw.rt.postprocess accepts it for
    codes_override (only the True codes are Y; a value that is not a bool raises ValueError).
    Raises ValueError for a code that has no header line under `cfg` (a rare code with the default
    config, a misspelt name): leaving it out silently would write a wrong training target.
    """
    if isinstance(codes, (str, bytes)):
        raise ValueError(f"codes must be a collection of code names, got {codes!r}")
    order = header_codes(cfg)
    if isinstance(codes, dict):
        if not all(isinstance(yes, bool) for yes in codes.values()):
            raise ValueError(f"a mapping of codes must hold True/False, got {codes!r}")
        unknown = sorted(str(code) for code in set(codes) - set(order))
        if unknown:
            raise ValueError(f"codes without a header line: {unknown}")
        codes = [code for code, yes in codes.items() if yes]
    positive = set(codes)
    unknown = sorted(str(code) for code in positive - set(order))
    if unknown:
        raise ValueError(f"codes without a header line: {unknown}")
    return "".join(f"{code}: {YES if code in positive else NO}\n" for code in order)


def parse_header(text, cfg=None):
    """(decisions, rest). decisions is {code: bool} for every header code, in header order, or None
    when the header is absent or incomplete; rest is the text after the header (the whole text
    when decisions is None).

    Reading is forgiving (any line order, y/n in either case, yes/no, text around the lines); see
    kw.rt.postprocess.split_header, which post-processing itself uses.
    """
    return postprocess.split_header(text, header_codes(cfg))


def _ids(tokenizer, text):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return list(getattr(encoded, "ids", encoded))        # transformers gives a list, tokenizers an Encoding


def yn_token_ids(tokenizer):
    """(y_id, n_id): the token ids of " Y" and " N". Raises ValueError unless each is one token."""
    y, n = _ids(tokenizer, " " + YES), _ids(tokenizer, " " + NO)
    if len(y) != 1 or len(n) != 1 or y == n:
        raise ValueError(f"' Y' and ' N' must be two different single tokens, got {y} and {n}")
    return y[0], n[0]


def _layout(tokenizer, cfg):
    """(decision steps, header length in tokens), after checking that the layout is fixed."""
    codes = header_codes(cfg)
    y_id, n_id = yn_token_ids(tokenizer)
    all_no, all_yes = _ids(tokenizer, build_header((), cfg)), _ids(tokenizer, build_header(codes, cfg))
    steps, position = [], 0
    for code in codes:
        yes_line, no_line = _ids(tokenizer, f"{code}: {YES}\n"), _ids(tokenizer, f"{code}: {NO}\n")
        step = position + len(no_line) - 2                 # the answer token; the newline token follows it
        same_shape = (len(yes_line) == len(no_line) >= 3 and yes_line[:-2] == no_line[:-2]
                      and yes_line[-1] == no_line[-1] and yes_line[-2] == y_id and no_line[-2] == n_id)
        # A line must tokenize the same alone and inside the header, or the steps would move.
        in_header = (all_no[position:position + len(no_line)] == no_line
                     and all_yes[position:position + len(yes_line)] == yes_line)
        if not (same_shape and in_header):
            raise ValueError(f"header line of {code!r} does not have a fixed token layout")
        steps.append(step)
        position += len(no_line)
    if position != len(all_no) or position != len(all_yes):
        raise ValueError("header token count differs from the sum of its lines")
    return steps, position


def decision_steps(tokenizer, cfg=None):
    """Index, within the generated tokens, of each header code's Y/N token (header order).

    Valid because every header line has the same token count for Y and for N and tokenizes the same
    alone and in context; both are checked here and ValueError is raised otherwise.
    """
    return _layout(tokenizer, cfg)[0]


def header_token_count(tokenizer, cfg=None):
    """Number of tokens of the whole header (the JSON object starts at this index)."""
    return _layout(tokenizer, cfg)[1]


def header_template_ids(tokenizer, cfg=None):
    """Token ids of the all-N header (every line "<code>: N"). Because the layout is fixed (checked by
    _layout), any header is this list with " Y" put in at some decision steps. kw.rt.vlm uses it to
    write the header itself when the Y/N decisions come from thresholds."""
    _layout(tokenizer, cfg)
    return _ids(tokenizer, build_header((), cfg))


# ----------------------------------------------------------------------------------------------
# Header thresholds (RuntimeConfig.header_thresholds, Q3 of 03_계획/모델개선_운영계획.md). One
# implementation for the runtime (kw.rt.vlm, kw.rt.runner), kw.infer_val and the packing checks.

DEFAULT_THRESHOLD = 0.5      # a code left out of the mapping: Y when P(Y) >= 0.5
RATIO_FLOOR = 1e-9           # thresholds below this count as this in the P(Y) / threshold ranking
                             # (kw.expa.probe.decide uses the same constant)


def _logit(p):
    """float64 log-odds with the evidence scripts' clip (1e-6) so a margin is finite."""
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p) - math.log1p(-p)


def threshold_value(value):
    """value as a threshold (float in [0, 1]), or None when it is not one: a bool, anything that is
    not a real number (a string such as "0.3" included), NaN, a value outside [0, 1], or an integer
    too large for a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if 0.0 <= value <= 1.0 else None      # NaN fails both comparisons


def effective_thresholds(cfg, notes=None):
    """{code: threshold} for every header code of cfg, in header order, or None when
    cfg.header_thresholds is empty (the model then writes its own header).

    A code missing from the setting gets DEFAULT_THRESHOLD; a value threshold_value() refuses gets it
    too, and codes without a header line are ignored. Each of these appends an English note to
    `notes`; a setting that is not a mapping is ignored altogether (None, with a note). The run never
    stops over this setting; tools/assemble_submission.py refuses such a setting before packing.
    """
    notes = notes if notes is not None else []
    wanted = getattr(cfg, "header_thresholds", None)
    if not wanted:
        return None
    if not isinstance(wanted, dict):
        notes.append(f"header_thresholds must be an object {{code: threshold}}, got {type(wanted).__name__}; ignored")
        return None
    codes = header_codes(cfg)
    out = {}
    for code in codes:
        value = DEFAULT_THRESHOLD
        if code in wanted:
            value = threshold_value(wanted[code])
            if value is None:
                notes.append(f"header_thresholds[{code!r}] = {wanted[code]!r} is not a number in [0, 1]; "
                             f"{DEFAULT_THRESHOLD} used")
                value = DEFAULT_THRESHOLD
        out[code] = value
    unknown = sorted(str(code) for code in wanted if code not in codes)
    if unknown:
        notes.append(f"header_thresholds has codes without a header line: {unknown}; ignored")
    return out


def threshold_codes(probs, thresholds, max_hazards, rank="ratio"):
    """The codes kept for one photo under thresholds: P(Y) >= threshold, ranked by
    P(Y) / max(threshold, RATIO_FLOOR) from the largest, ties in header order, at most max_hazards.

    probs is {code: P(Y)} (header_probs), thresholds is effective_thresholds() (its order is the
    header order). A code without a number in probs never passes. This is the rule
    kw.expa.probe.decide() applies to a probability matrix, floor included (so a threshold of 0
    ranks by P(Y) / 1e-9 in both, not by an infinite ratio), and the codes kept online are the ones an
    offline evaluation of the same probabilities keeps.

    rank="margin" (p10 blend, the evidence scripts' cap3): ranked by logit(P) - logit(threshold) instead.
    """
    passed = []
    for code, threshold in thresholds.items():
        p = probs.get(code)
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            continue
        p, threshold = float(p), float(threshold)
        if p >= threshold:
            passed.append((code, _logit(p) - _logit(threshold) if rank == "margin" else p / max(threshold, RATIO_FLOOR)))
    passed.sort(key=lambda entry: entry[1], reverse=True)     # stable: equal ratios keep header order
    return [code for code, _ratio in passed[:max(0, int(max_hazards))]]
