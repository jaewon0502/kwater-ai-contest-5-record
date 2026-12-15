"""kw.soft_targets (Phase 2-0 design): the soft Y/N loss and the input check, on the CPU without any model.

    .venv/bin/python -m pytest tests/test_soft_targets.py -q
"""
import json

import pytest

torch = pytest.importorskip("torch")

from kw import soft_targets as st  # noqa: E402

CODES = ("fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting", "electrical_energy",
         "fire_explosion", "chemical", "other")
Y, N = 7, 3


def test_soft_ce_with_the_label_as_target_is_the_hard_ce():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(4, 11, generator=g)
    gold = torch.tensor([Y, N, Y, N])
    hard = torch.nn.functional.cross_entropy(logits, gold, reduction="none")
    soft = st.soft_decision_ce(logits, [1.0, 0.0, 1.0, 0.0], Y, N)
    assert torch.allclose(hard, soft, atol=1e-6)


def test_soft_ce_mixes_the_two_tokens_and_its_gradient_is_softmax_minus_target():
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(1, 11, generator=g, requires_grad=True)
    loss = st.soft_decision_ce(logits, [0.8], Y, N).sum()
    loss.backward()
    p = torch.softmax(logits.detach(), -1)[0]
    logp = torch.log(p)
    assert float(loss.detach()) == pytest.approx(float(-(0.8 * logp[Y] + 0.2 * logp[N])), rel=1e-6)
    want = p.clone()
    want[Y] -= 0.8
    want[N] -= 0.2
    assert torch.allclose(logits.grad[0], want, atol=1e-6)


def test_row_loss_replaces_only_the_soft_positions_inside_the_mean():
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(6, 11, generator=g)
    targets = torch.tensor([1, N, 4, Y, 5, N])
    plain = torch.nn.functional.cross_entropy(logits, targets)
    assert float(st.soft_row_loss(logits, targets, [], [], Y, N)) == pytest.approx(float(plain), rel=1e-6)
    same = st.soft_row_loss(logits, targets, [1, 3], [0.0, 1.0], Y, N)   # targets equal to the labels: unchanged
    assert float(same) == pytest.approx(float(plain), rel=1e-6)
    ce = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    ce[1] = st.soft_decision_ce(logits[1:2], [0.8], Y, N)[0]
    assert float(st.soft_row_loss(logits, targets, [1], [0.8], Y, N)) == pytest.approx(float(ce.mean()), rel=1e-6)


def _rows():
    rows = [{"sample_id": "a"}, {"sample_id": "b"}]
    answers = [[c == "other" for c in CODES], [False] * 8]
    return rows, answers


def test_loader_keeps_training_rows_and_skips_others(tmp_path):
    path = tmp_path / "soft.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in (
        {"sample_id": "a", "targets": {"other": 1.0, "fire_explosion": 0.8}},
        {"sample_id": "b", "targets": {"struck_by_lifting": 0.75}},
        {"sample_id": "val_photo", "targets": {"other": 0.8}})))
    rows, answers = _rows()
    targets, skipped = st.load_soft_targets(path, rows, answers, CODES)
    assert targets == {"a": {"other": 1.0, "fire_explosion": 0.8}, "b": {"struck_by_lifting": 0.75}} and skipped == 1


@pytest.mark.parametrize("line", [
    {"sample_id": "a", "targets": {"other": 0.9}},             # label positive below 1.0
    {"sample_id": "a", "targets": {"confined_space": 0.5}},    # not a header code
    {"sample_id": "a", "targets": {"other": 1.2}},             # out of range
    {"sample_id": "a", "targets": {"fire_explosion": True}},   # boolean
    {"sample_id": "a", "targets": {}},                         # empty
])
def test_loader_refuses_bad_lines(tmp_path, line):
    path = tmp_path / "soft.jsonl"
    path.write_text(json.dumps(line) + "\n")
    rows, answers = _rows()
    with pytest.raises(ValueError):
        st.load_soft_targets(path, rows, answers, CODES)


def test_loader_refuses_duplicates(tmp_path):
    path = tmp_path / "soft.jsonl"
    line = json.dumps({"sample_id": "b", "targets": {"other": 0.8}}) + "\n"
    path.write_text(line + line)
    rows, answers = _rows()
    with pytest.raises(ValueError):
        st.load_soft_targets(path, rows, answers, CODES)


def test_loader_takes_positives_below_one_only_when_allowed(tmp_path):
    """Distillation (prereg_distill_fall.md): t = 0.7 y + 0.3 p puts label positives below 1.0."""
    path = tmp_path / "soft.jsonl"
    path.write_text(json.dumps({"sample_id": "a", "targets": {"other": 0.85}}) + "\n")
    rows, answers = _rows()
    with pytest.raises(ValueError):
        st.load_soft_targets(path, rows, answers, CODES)
    targets, _ = st.load_soft_targets(path, rows, answers, CODES, allow_positive_below_one=True)
    assert targets == {"a": {"other": 0.85}}
