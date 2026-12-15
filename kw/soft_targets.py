"""Soft targets on the v1h header's Y/N tokens (Phase 2-0 design, 02_검증/분류_v2_20261130/soft_target_design.md).

Not wired into kw.train_lora yet (that file is shared with the text branch; the planning session is told before its
interface changes). This module holds the loss and the input check so the wiring in 2-4 is a few lines.

The loss of one provided row stays the mean cross entropy over its supervised tokens (the default loss). At the Y/N
token of a code that has a soft target t (0 <= t <= 1), that token's term becomes
    soft CE = -(t * log p(" Y") + (1 - t) * log p(" N"))       (log-softmax over the full vocabulary)
which is exactly the hard CE when t is the label (1 for a Y token, 0 for an N token). Every other token, and every code
without a soft target, keeps its hard CE. The teacher-forced header text keeps the label's Y/N, so the JSON after it
stays the label's. Label positives are fixed at 1.0: a soft target below 1 on a label-positive code is refused.

Soft-target file (JSONL), one line per photo:
    {"sample_id": "...", "targets": {"other": 0.8, ...}, "source": "<teacher ids and rule>"}
Only training-side rows of the run get their targets (validation photos are scored on the original labels and never
read a soft target); lines for other photos are counted and skipped. Dev-only (not shipped).

Combined with other kw.train_lora options (base v2):
* --decision-mix L (SOFT_MIX_RULE): in an epoch that uses the mix and the targets, a row's loss is
  L * mean over its 8 decision tokens + (1 - L) * mean over its other supervised tokens, where a decision token with a
  target t contributes soft_decision_ce instead of its hard CE and every other decision token keeps the hard CE. The
  (1 - L) part never sees a target. An epoch without the mix (before --decision-mix-from-epoch) is the plain soft loss
  above; an epoch after --soft-last-epoch has no targets.
* --ext-heads (SOFT_EXT_RULE): targets go to provided training rows only; external photos keep their own header-only
  loss with hard labels.
"""
import json
from pathlib import Path

SOFT_RULE = ("soft target t at a v1h header Y/N token: CE = -(t log p(Y) + (1 - t) log p(N)) over the full vocabulary, "
             "in place of that token's hard CE inside the row's mean CE; label positives fixed at 1.0")
SOFT_RULE_POSITIVE = ("soft target t at a v1h header Y/N token: CE = -(t log p(Y) + (1 - t) log p(N)) over the full "
                      "vocabulary, in place of that token's hard CE inside the row's mean CE; label positives may be "
                      "below 1.0 (distillation, 02_검증/증류_추락_20261201/prereg_distill_fall.md)")
# Combination rules (enter the run identity only when the combination is used).
SOFT_MIX_RULE = ("with --decision-mix: in an epoch that uses the mix and the targets, the row loss is L * mean over the 8 "
                 "decision tokens (soft CE at a token with a target, hard CE at the others) + (1 - L) * mean hard CE of "
                 "the other supervised tokens; an epoch without the mix uses the plain soft row loss")
SOFT_EXT_RULE = ("with --ext-heads: targets on provided training rows only; external photos keep the external rule "
                 "(hard CE at their head_mask Y/N tokens)")


def load_soft_targets(path, rows, answers, codes, allow_positive_below_one=False):
    """({sample_id: {code: t}} for the given training rows, n lines skipped because their photo is not one of them).
    rows: the run's training rows; answers: per row True/False per header code (kw.train_lora.decision_answers);
    codes: header codes in order. ValueError names the first bad line."""
    order = list(codes)
    label = {r["sample_id"]: dict(zip(order, a)) for r, a in zip(rows, answers)}
    out, skipped, seen = {}, 0, set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        sid, targets = rec.get("sample_id"), rec.get("targets")
        if sid in seen:
            raise ValueError(f"{path}:{n}: sample_id {sid} 가 두 번 나옵니다")
        seen.add(sid)
        if not isinstance(targets, dict) or not targets:
            raise ValueError(f"{path}:{n}: targets 가 비었거나 사전이 아닙니다")
        for code, t in targets.items():
            if code not in order:
                raise ValueError(f"{path}:{n}: {code} 는 머리줄 코드가 아닙니다")
            if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0.0 <= float(t) <= 1.0:
                raise ValueError(f"{path}:{n}: {code} 의 목표 {t!r} 는 0~1 사이 수여야 합니다")
        if sid not in label:
            skipped += 1
            continue
        bad = [c for c, t in targets.items() if label[sid][c] and float(t) != 1.0]
        if bad and not allow_positive_below_one:
            raise ValueError(f"{path}:{n}: {sid} 의 라벨 양성 {bad} 에 1.0 이 아닌 목표가 있습니다 (원본 양성은 1.0 고정)")
        out[sid] = {c: float(t) for c, t in targets.items()}
    return out, skipped


def soft_decision_ce(logits, t, y_id, n_id):
    """(k,) soft CE of k decision rows: logits (k, V) predict the Y/N token, t (k,) targets in [0, 1]."""
    import torch
    logp = torch.log_softmax(logits.float(), dim=-1)
    t = torch.as_tensor(t, dtype=logp.dtype, device=logp.device)
    return -(t * logp[:, y_id] + (1.0 - t) * logp[:, n_id])


def soft_token_ce(logits, targets, soft_index, soft_t, y_id, n_id):
    """(m,) CE of one row's supervised tokens with soft CE at some of them (hard CE elsewhere).
    logits (m, V): the rows that predict the m supervised tokens; targets (m,): their ids; soft_index: which of the m
    are soft decision tokens; soft_t: their targets."""
    import torch
    ce = torch.nn.functional.cross_entropy(logits.float(), targets.to(logits.device), reduction="none")
    if len(soft_index):
        index = torch.as_tensor(list(soft_index), dtype=torch.long, device=ce.device)
        ce = ce.index_copy(0, index, soft_decision_ce(logits[index], soft_t, y_id, n_id))
    return ce


def soft_row_loss(logits, targets, soft_index, soft_t, y_id, n_id):
    """Mean CE of one row's supervised tokens with soft targets at some of them (soft_token_ce, then the mean).
    With no soft index it is the plain mean CE."""
    return soft_token_ce(logits, targets, soft_index, soft_t, y_id, n_id).mean()
