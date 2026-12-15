"""Generator protocol between the runner and the model (contract C10).

Runtime module, shipped in the submission ZIP: standard library only.
The runner (kw.rt.runner) talks to the model only through this protocol, so the real model
(kw.rt.vlm.load_generator) and the fakes (kw.rt.fakes.make) are interchangeable.

Nothing to run here; see the runner:
    .venv/bin/python submission_template/main.py --input-dir IN --output-dir OUT
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

Item = tuple[str, Path]          # (image_id, image_path)


@dataclass
class GenOut:
    text: str | None                     # raw model text; None when generation failed for this photo
    header_probs: dict | None = None     # {code: P(Y)} read from the logits when the format has a header
    n_new_tokens: int = 0
    hit_cap: bool = False                # stopped by max_new_tokens or max_time, not by end-of-turn
    error: str = ""
    # A·B fusion (cfg.fusion_probe; appended): {code: pA} of the 실험 A probe on this photo's vision
    # features, and {header code: the value its Y/N is decided with} (kw.rt.fusion.fused_probs).
    # None when fusion is off or failed for this photo (its codes are then decided by header_probs).
    probe_probs: dict | None = None
    fused_probs: dict | None = None
    # p10 blend (big/exl3gen.py with knobs.json members / knn / classifier; appended, None for every other generator):
    # the terms this photo's header was decided with ({"gen": {code: z}, "<member>": {code: z}, "knn": {code: K},
    # "classifier": {code: C}}, log-odds), the thresholds it was decided against when they are not
    # cfg.header_thresholds (a photo decided by the generation member alone), how it was decided ("blend" or
    # "single:<why>"), the run-level stop behind a "single" photo, and how more than max_hazards passing codes are cut
    # ("margin" = by logit(P) - logit(threshold); absent = the P / threshold ratio of kw.rt.header.threshold_codes).
    ensemble_probs: dict | None = None
    decision_thresholds: dict | None = None
    decision_mode: str | None = None
    ensemble_stop: dict | None = None
    decision_rank: str | None = None


class Generator(Protocol):
    """What the runner needs from a model.

    plan_batches  groups photos whose visual-token grid is identical so a batch needs no padding,
                  largest batches first. Every item must appear in exactly one batch; the runner
                  falls back to plain chunks when a plan breaks that rule.
    generate      returns one GenOut per photo, in the order of `batch`. It may raise (the runner
                  halves the batch and retries) and should stop by itself after `max_time` seconds.

    Optional attribute, read by the runner after each generate() call when present:
        last_batch_info: dict    e.g. {"padding_free": True, "grid": [1, 24, 32]}; printed in the
                                 progress line. Without it the runner reports the batch as padding-free
                                 only when every photo in it has the same pixel size.
    """

    def plan_batches(self, items: list[Item], batch_size: int) -> list[list[Item]]: ...

    def generate(self, batch: list[Item], max_new_tokens: int, max_time: float | None) -> list[GenOut]: ...


def chunk(items, size):
    """Plain batches in the given order (what a fake, or a broken plan, falls back to)."""
    size = max(1, int(size))
    items = list(items)
    return [items[start:start + size] for start in range(0, len(items), size)]
