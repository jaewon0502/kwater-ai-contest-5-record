"""Tests for 실험 C (kw.expc): the patch-query head, the fine-tune attach/undo, fusion rules, blocked specs.

    .venv/bin/python -m pytest tests/test_expc.py -q
    .venv/bin/python -m pytest tests/test_expc.py -q -m slow     # + the CPU smoke runs on 12 real photos

Synthetic images and tiny randomly initialised models only, except the slow smoke runs (which read
data/val by script and never print a pixel).
"""

import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kw import expb_judge as bj
from kw.expa import embed
from kw.expc import heads, judge, train_cls
from kw.rt.codes import MAJOR_CODES


def test_head_single_and_multi_scale_shapes_and_prior():
    torch.manual_seed(0)
    prior = np.linspace(0.05, 0.4, 8)
    head = heads.PatchQueryHead(32, d_model=16, n_heads=4, prior=prior).eval()
    logits = head(torch.randn(3, 10, 32))
    assert logits.shape == (3, 8)
    np.testing.assert_allclose(torch.sigmoid(head.out_b).detach().numpy(), prior, rtol=1e-5)
    multi = heads.PatchQueryHead([12, 20], d_model=16, n_heads=2).eval()
    assert multi([torch.randn(2, 7, 12), torch.randn(2, 3, 20)]).shape == (2, 8)
    with pytest.raises(ValueError):
        multi(torch.randn(2, 7, 12))


def test_head_learns_a_planted_patch():
    """One code is positive exactly when a marker vector sits in some patch: the queries must find it."""
    torch.manual_seed(0)
    n, patches, dim = 256, 16, 8
    x = torch.randn(n, patches, dim) * 0.1
    y = torch.zeros(n, 8)
    pos = torch.arange(n) % 2 == 0
    where = torch.randint(0, patches, (n,))
    marker = torch.randn(dim)
    x[pos, where[pos]] += 3.0 * (marker - marker.mean())     # not a constant shift: the LayerNorm would remove it
    y[pos, 2] = 1.0
    head = heads.PatchQueryHead(dim, d_model=16, n_heads=2, dropout=0.0)
    opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    for _ in range(150):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(head(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    prob = torch.sigmoid(head.eval()(x))[:, 2].detach()
    assert (prob[pos] > 0.5).float().mean() > 0.9 and (prob[~pos] < 0.5).float().mean() > 0.9


def test_lora_regex_targets_only_the_top_blocks():
    import re
    pattern = heads.lora_target_regex(27, 8)
    names = [f"vision_model.encoder.layers.{i}.self_attn.{m}" for i in range(27)
             for m in ("q_proj", "k_proj", "v_proj", "out_proj")]
    hit = [n for n in names if re.fullmatch(pattern, n)]
    assert len(hit) == 32 and all(int(n.split(".")[3]) >= 19 for n in hit)
    assert not re.fullmatch(pattern, "vision_model.encoder.layers.26.mlp.fc1")


def _args(**kw):
    import argparse
    base = dict(lora_r=4, lora_alpha=8, lora_dropout=0.0, lora_top=1, ft_top=2, lr_ft=1e-3, layer_decay=0.5,
                wd=0.0, grad_ckpt=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_siglip_lora_attach_then_undo_restores_the_base():
    spec = embed.SPECS["siglip2-so400m-512"]
    torch.manual_seed(0)
    backbone = heads.build_backbone(dataclasses.replace(spec, preproc={**spec.preproc, "size": [64, 64]}),
                                    random_tiny=True)
    for p in backbone.parameters():
        p.requires_grad_(False)
    before = {k: v.clone() for k, v in backbone.model.state_dict().items()}
    x = torch.randn(2, 3, 64, 64)
    tokens, pooled = backbone(x)
    assert tokens[0].shape == (2, 16, 32) and pooled.shape == (2, 32)
    import warnings
    for _ in range(2):                         # two folds in a row: the second attach must start clean
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            groups, undo = train_cls.attach_finetune(backbone, _args())
        trainable = [p for g in groups for p in g["params"]]
        assert len(trainable) == 8 and all(p.requires_grad for p in trainable)   # A and B of q, k, v, out
        with torch.no_grad():                  # move the adapters so a leak into the base would show
            for p in trainable:
                p.add_(0.5)
        undo()
        after = backbone.model.state_dict()
        assert set(after) == set(before)
        assert all(torch.equal(after[k], before[k]) for k in before)
        assert not any(p.requires_grad for p in backbone.parameters())


def test_convnext_unfreeze_then_undo_restores_weights_and_layer_decay():
    spec = embed.SPECS["convnextv2-large-512"]
    torch.manual_seed(0)
    backbone = heads.build_backbone(spec, random_tiny=True)
    for p in backbone.parameters():
        p.requires_grad_(False)
    tokens, pooled = backbone(torch.randn(2, 3, 64, 64))
    assert [t.shape[-1] for t in tokens] == [32, 64] and pooled.shape == (2, 64)
    assert tokens[0].shape[1] == 16 and tokens[1].shape[1] == 4        # stride 16 and 32 on 64 px
    before = {k: v.clone() for k, v in backbone.model.state_dict().items()}
    groups, undo = train_cls.attach_finetune(backbone, _args())
    lrs = sorted({g["lr"] for g in groups}, reverse=True)
    assert lrs == [1e-3, 5e-4]                 # depth 0 (last block + final norm), depth 1 (the block before)
    with torch.no_grad():
        for g in groups:
            for p in g["params"]:
                p.add_(1.0)
    undo()
    assert all(torch.equal(backbone.model.state_dict()[k], before[k]) for k in before)


def test_convnext_embed_loader_reads_an_hf_classification_checkpoint(tmp_path):
    """kw.expa.embed._ConvNextV2 on a tiny randomly initialised HF checkpoint (no real weights)."""
    from PIL import Image
    from transformers import ConvNextImageProcessor, ConvNextV2Config, ConvNextV2ForImageClassification
    torch.manual_seed(0)
    cfg = ConvNextV2Config(hidden_sizes=[8, 16, 32, 64], depths=[1, 1, 1, 1], num_labels=5)
    ConvNextV2ForImageClassification(cfg).save_pretrained(tmp_path, safe_serialization=True)
    ConvNextImageProcessor().save_pretrained(tmp_path)
    spec = dataclasses.replace(embed.SPECS["convnextv2-large-384"], weights_dir=tmp_path, blocked="")
    loader = embed._ConvNextV2(spec, "cpu", torch.float32)
    rng = np.random.default_rng(0)
    images = [Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)) for h, w in ((300, 500), (640, 480))]
    feats, n_tok = loader(images)
    assert feats["gap4"].shape == (2, 64) and feats["ms234"].shape == (2, 16 + 32 + 64)
    assert n_tok == [144, 144]                 # 384 / 32 = 12, squared: stretched to a square, no crop
    small = dataclasses.replace(spec, preproc={**spec.preproc, "size": [224, 224]})
    with pytest.raises(ValueError):
        embed._ConvNextV2(small, "cpu", torch.float32)


def test_blocked_spec_never_embeds():
    assert embed.SPECS["convnextv2-large-512"].blocked
    with pytest.raises(SystemExit):
        embed.embed("convnextv2-large-512", source="val", device="cpu")
    with pytest.raises(SystemExit):
        train_cls.main(["--encoder", "convnextv2-large-512", "--mode", "head", "--smoke"])


def test_percode_mean_logit_matches_q15_and_keeps_b_codes():
    rng = np.random.default_rng(0)
    a, b, c = (rng.uniform(0.01, 0.99, (50, 8)) for _ in range(3))
    np.testing.assert_allclose(judge.percode_mean_logit([a, b], b, bj.B_ONLY_CODES), bj.percode_logit(a, b),
                               rtol=0, atol=1e-12)
    three = judge.percode_mean_logit([a, b, c], b, bj.B_ONLY_CODES)
    for j, code in enumerate(MAJOR_CODES):
        if code in bj.B_ONLY_CODES:
            np.testing.assert_array_equal(three[:, j], b[:, j])
        else:
            logit = lambda p: np.log(p / (1 - p))
            np.testing.assert_allclose(three[:, j], 1 / (1 + np.exp(-(logit(a[:, j]) + logit(b[:, j]) + logit(c[:, j])) / 3)))


def test_rule4_codes():
    codes = {c: {"f1": 0.6} for c in MAJOR_CODES}
    core = {c: {"f1": 0.6} for c in MAJOR_CODES}
    core["fire_explosion"] = {"f1": 0.0}
    core["other"] = {"f1": 0.45}              # exactly 0.15 lower: kept
    del core["chemical_exposure"]              # no S·stage F1 at all: counts as 0
    variant = {"all": {"codes": codes}, "core": {"codes": core}}
    assert judge.rule4_codes(variant) == ["fire_explosion", "chemical_exposure"]


def test_forced_v1b_reads_y_lines_and_cuts_to_3_by_ratio(tmp_path):
    import json
    ids = [f"img{i}" for i in range(4)]
    ds = type("DS", (), {"image_ids": ids})()
    fold = np.array([0, 0, 1, 1])
    thr = np.full((2, 8), 0.5)
    thr[0, MAJOR_CODES.index("other")] = 0.1     # fold 0: other has the largest P / threshold
    def rec(image_id, ys, probs):
        text = "".join(f"{c}: {'Y' if c in ys else 'N'}\n" for c in MAJOR_CODES)
        return {"image_id": image_id, "text": text, "header_probs": {c: probs.get(c, 0.01) for c in MAJOR_CODES}}
    four = ["fall_height", "slip_trip", "caught_in_machine", "other"]
    rows = {0: [rec("img0", four, {"fall_height": 0.9, "slip_trip": 0.8, "caught_in_machine": 0.7, "other": 0.2}),
                rec("img1", ["slip_trip"], {"slip_trip": 0.9})],
            1: [rec("img2", [], {}), rec("img3", ["fire_explosion"], {"fire_explosion": 0.3})]}
    for k, records in rows.items():
        base = tmp_path / bj.RUN_NAME.format(fold=k) / "val_e3_forced47"
        base.mkdir(parents=True)
        (base / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    (tmp_path / bj.RUN_NAME.format(fold=0) / "val_e3_forced47" / "summary.json").write_text(json.dumps(
        {"config": {"header_thresholds_effective": dict(zip(MAJOR_CODES, thr[0] + 1e-6))}}), encoding="utf-8")
    pred, notes = judge.load_forced_v1b(ds, fold, thr, runs=tmp_path)
    got = [[c for c, on in zip(MAJOR_CODES, row) if on] for row in pred]
    # img0: ratios fall 1.8, slip 1.6, caught 1.4, other 2.0 -> other, fall, slip; Y lines only, never P >= 0.5
    assert got == [["fall_height", "slip_trip", "other"], ["slip_trip"], [], ["fire_explosion"]]
    assert notes["n_capped_to_3"] == 1 and abs(notes["threshold_gap"]["f0"] - 1e-6) < 1e-9
    (tmp_path / bj.RUN_NAME.format(fold=1) / "val_e3_forced47" / "raw.jsonl").write_text(
        json.dumps(rows[1][0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cover 3 of 4"):
        judge.load_forced_v1b(ds, fold, thr, runs=tmp_path)


def test_record_only_adds_units_and_runtime_to_a_finished_run(tmp_path):
    import json
    out = tmp_path / "run"
    out.mkdir()
    (out / "summary.json").write_text(json.dumps(
        {"name": "S512_lpft", "args": {"seed": 42}, "total_sec": 10.0, "gpu": "NVIDIA L4",
         "colab": {"runtime_version": "2026.07", "units_before": 50.0, "units_after": None}}), encoding="utf-8")
    log_file = tmp_path / "log.jsonl"
    assert train_cls.main(["--record-only", "--out", str(out), "--units-after", "48.75",
                           "--log-file", str(log_file)]) == 0
    colab = json.loads((out / "summary.json").read_text(encoding="utf-8"))["colab"]
    assert colab == {"runtime_version": "2026.07", "units_before": 50.0, "units_after": 48.75,
                     "units_used": 1.25, "missing": []}
    line = json.loads(log_file.read_text(encoding="utf-8").splitlines()[-1])
    assert line["experiment"] == "expC_train_units" and line["compute_units"] == 1.25
    assert line["units_before"] == 50.0 and line["units_after"] == 48.75 and line["runtime_version"] == "2026.07"
    with pytest.raises(SystemExit):
        train_cls.parse(["--record-only"])


def test_augment_shapes_and_range():
    rng = np.random.default_rng(0)
    batch = [torch.randint(0, 256, (3, 72, 72), dtype=torch.uint8) for _ in range(3)]
    x = train_cls.augment(batch, 64, (0.5,) * 3, (0.5,) * 3, rng)
    assert x.shape == (3, 3, 64, 64) and x.min() >= -1.0001 and x.max() <= 1.0001


@pytest.mark.slow
@pytest.mark.parametrize("encoder", ["siglip2-so400m-512", "convnextv2-large-512"])
def test_cpu_smoke_on_12_photos(tmp_path, encoder):
    """Whole lpft path on 12 real photos with a tiny random model: OOF file in the judge's format."""
    out = tmp_path / "run"
    assert train_cls.main(["--encoder", encoder, "--mode", "lpft", "--smoke", "--random-init-tiny",
                           "--out", str(out)]) == 0
    for name in ("oof.npz", "oof_head.npz"):
        z = np.load(out / name)
        assert z["prob"].shape == (12, 8) and np.isfinite(z["prob"]).all()
        assert sorted(set(z["fold"].tolist())) == [0, 1, 2]
        assert list(z["codes"]) == list(MAJOR_CODES)
