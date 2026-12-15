"""tools/train_img_clf.py on a synthetic world: tiny random-config SigLIP / DINOv2 backbones, noise photos, no network,
no real weights. Covers the OOF file, the masked loss, the saved model's reload, --max-minutes 0, the processor-config
preprocessing, the strict checkpoint loader, EXIF orientation, and the revised recipe: head-only warm-up with a frozen
backbone, EMA weights saved, the no-hazard output, ASL, the ext_then_org stages and SigLIP's layer drop; and the two
later backbones: ConvNeXt V1 (transformers) and EVA-02 (timm 1.0.15; those tests skip where timm is absent)."""
import copy
import csv
import inspect
import json
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image, ImageOps

from kw import paths
from kw import train_lora as tl
from kw.rt import header
from kw.rt.codes import MAJOR_CODES
from tools import train_img_clf as tool

SIZE = 32
CODES = list(MAJOR_CODES)
# Per provided row: its positive codes (synthetic; every fold gets positives for a few codes).
ROW_CODES = [["fall_height"], ["slip_trip"], [], ["fall_height", "other"], ["struck_by_lifting"], ["slip_trip"],
             ["other"], [], ["fall_height"], ["electrical_energy"], ["slip_trip", "other"], []]
EXT = [("EXT_a", {"fall_height": 1, "other": 0}), ("EXT_b", {"other": 1}), ("EXT_c", {"fall_height": 0})]


def _noise_jpeg(path, seed, size=(64, 48)):
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(path, quality=90)


def _siglip_ppc(folder, mean=(0.45, 0.5, 0.55), std=(0.2, 0.25, 0.3), resample=3, size=SIZE):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "preprocessor_config.json").write_text(json.dumps({
        "image_processor_type": "SiglipImageProcessor", "do_resize": True, "do_rescale": True, "do_normalize": True,
        "image_mean": list(mean), "image_std": list(std), "rescale_factor": 1 / 255, "resample": resample,
        "size": {"height": size, "width": size}}))
    return folder


def _bit_ppc(folder, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "preprocessor_config.json").write_text(json.dumps({
        "image_processor_type": "BitImageProcessor", "crop_size": {"height": 224, "width": 224},
        "do_center_crop": True, "do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True,
        "image_mean": list(mean), "image_std": list(std), "resample": 3, "rescale_factor": 1 / 255,
        "size": {"shortest_edge": 256}}))
    return folder


def _tiny_siglip_vision():
    from transformers import SiglipVisionConfig
    return SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                              image_size=SIZE, patch_size=16)


def _tiny_dinov2(drop_path=0.0):
    from transformers import Dinov2WithRegistersConfig
    # 48 px positions fed 32 px photos: the model's position interpolation is exercised (as 518 -> 448 for real)
    return Dinov2WithRegistersConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, mlp_ratio=2,
                                     image_size=48, patch_size=16, num_register_tokens=2, drop_path_rate=drop_path)


def _tiny_factory(ppc_dir):
    """The tool's backbone factory hook: tiny random backbones from config objects, preprocessing from ppc_dir."""
    from transformers import Dinov2WithRegistersModel, SiglipVisionModel

    def factory(spec, args):
        if spec["kind"] == "siglip":
            model = SiglipVisionModel(_tiny_siglip_vision())
        else:
            model = Dinov2WithRegistersModel(_tiny_dinov2(args.drop_path))
        pp = tool.read_preprocess(ppc_dir, spec, args.image_size)
        return model, pp, {"weights_dir": None, "weights_source": "test", "revision_verified": False}
    return factory


@pytest.fixture
def world(tmp_path, monkeypatch):
    """12 provided rows in 3 folds with JPEG copies under a fake VAL_DIR, a folds file, 3 external crops."""
    val = tmp_path / "val"
    rows, fold_of, idmap = [], {}, []
    for i, codes in enumerate(ROW_CODES):
        sid, fold = f"s{i:02d}", i % 3
        target = header.build_header(codes) + '{"scene_state":"x"}'
        rows.append({"sample_id": sid, "target": target, "user_text": "u", "prompt_version": "t"})
        fold_of[sid] = fold
        iid = tool.image_id(sid)
        idmap.append({"sample_id": sid, "image_id": iid, "fold": fold})
        _noise_jpeg(val / f"fold{fold}" / "images" / f"{iid}.jpg", i, size=(64 + 8 * (i % 3), 48))
    with (val / "idmap.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "image_id", "fold"])
        writer.writeheader()
        writer.writerows(idmap)
    monkeypatch.setattr(paths, "VAL_DIR", val)
    train = tmp_path / "train.jsonl"
    train.write_text("".join(json.dumps(r) + "\n" for r in rows))
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps({"fold_of": fold_of, "n_folds": 3}))
    ext_dir = tmp_path / "ext"
    heads = []
    for j, (sid, labels) in enumerate(EXT):
        heads.append({"sample_id": sid, "head_mask": list(labels), "labels": labels, "in_train_ext": False})
        _noise_jpeg(ext_dir / "crops" / f"{sid}.jpg", 100 + j)
    (ext_dir / "head_labels.jsonl").write_text("".join(json.dumps(h) + "\n" for h in heads))
    (ext_dir / "train_ext.jsonl").write_text("")
    return {"tmp": tmp_path, "train": train, "folds": folds, "rows": rows, "fold_of": fold_of,
            "ext_heads": ext_dir / "head_labels.jsonl", "ext_images": ext_dir / "crops"}


def _base_argv(world, model, fold, out, *extra):
    return ["--model", model, "--fold", str(fold), "--out", str(out), "--train-file", str(world["train"]),
            "--folds-file", str(world["folds"]), "--device", "cpu", "--workers", "0", "--batch-size", "4",
            "--image-size", str(SIZE), *extra]


def _ext_argv(world):
    return ["--ext-heads", str(world["ext_heads"]), "--ext-images", str(world["ext_images"])]


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_fold_run_writes_oof_for_exactly_the_held_out_rows(world):
    out = world["tmp"] / "run_f0"
    argv = _base_argv(world, "siglip2", 0, out, "--epochs", "2", "--stage", "mixed", *_ext_argv(world))
    assert tool.main(argv, backbone_factory=_tiny_factory(_siglip_ppc(world["tmp"] / "ppc"))) == 0
    held = [r["sample_id"] for r in world["rows"] if world["fold_of"][r["sample_id"]] == 0]
    oof = _jsonl(out / "oof_f0.jsonl")
    assert [r["sample_id"] for r in oof] == held                       # file order, held-out rows only, no EXT_*
    for r in oof:
        assert r["image_id"] == tool.image_id(r["sample_id"])
        assert list(r["probs"]) == CODES
        assert all(0.0 <= p <= 1.0 for p in r["probs"].values()) and 0.0 <= r["p_none"] <= 1.0
        assert list(r["logits"]) == CODES                              # Gemini plan 6: logits next to the probs
        assert all(abs(1 / (1 + np.exp(-r["logits"][c])) - r["probs"][c]) < 1e-3 for c in CODES)
        assert list(r["logits_tta"]) == list(r["probs_tta"]) == CODES and 0.0 <= r["p_none_tta"] <= 1.0
        assert all(abs(1 / (1 + np.exp(-r["logits_tta"][c])) - r["probs_tta"][c]) < 1e-3 for c in CODES)
    emb = np.load(out / "oof_f0_emb.npy")
    assert emb.shape[0] == len(held) and json.loads((out / "oof_f0_emb_ids.json").read_text()) == held
    s = json.loads((out / "summary.json").read_text())
    assert s["rows"] == {"train_provided": 8, "train_external": 3, "oof": 4} and s["stage"] == "mixed"
    assert s["steps_done"] == s["steps_planned"] == 2 * 3 and not s["stopped_early"]
    assert set(s["ap_per_code"]) == set(CODES) and s["outputs"] == 9 and s["loss"] == "asl"
    assert s["macro_ap_x70"] is None or 0.0 <= s["macro_ap_x70"] <= 70.0
    assert s["codes_without_positives"] == [c for c in CODES if s["ap_per_code"][c] is None]
    log = _jsonl(out / "train_log.jsonl")
    assert [(e["epoch"], e["phase"]) for e in log] == [(1, "head"), (2, "full")]
    assert all(np.isfinite(e["loss"]) and e["complete"] for e in log)
    assert not (out / "model").exists()


def test_masked_codes_of_external_rows_get_no_gradient():
    torch.manual_seed(0)
    logits = torch.randn(3, 9, requires_grad=True)
    targets = (torch.rand(3, 9) > 0.5).float()
    ext = tool.external_items([{"sample_id": "e", "image_path": "e.jpg", "mask": ["fall_height", "other"],
                                "yes": ["fall_height"]}], weight=1.0)[0]
    assert ext["weight"] == [1.0] + [0.0] * 6 + [1.0] + [0.0] and ext["target"][0] == 1.0 and ext["target"][7] == 0.0
    weights = torch.ones(3, 9)
    weights[1] = torch.tensor(ext["weight"])
    for kind in ("bce", "asl", "focal"):
        logits.grad = None
        loss = tool.masked_loss(logits, targets, weights, kind=kind)
        loss.backward()
        assert torch.all(logits.grad[1, 1:7] == 0) and logits.grad[1, 8] == 0     # masked cells: exactly zero
        assert torch.all(logits.grad[[0, 2]].abs().sum(1) > 0)
    on = weights > 0
    manual = torch.nn.functional.binary_cross_entropy_with_logits(logits[on], targets[on])
    assert torch.allclose(tool.masked_bce(logits, targets, weights), manual)      # mean over the supervised cells
    flipped = targets.clone()
    flipped[1, 1:7] = 1 - flipped[1, 1:7]
    with torch.no_grad():
        assert tool.masked_bce(logits, flipped, weights) == tool.masked_bce(logits, targets, weights)


def test_none_head_target_and_masking(world):
    items = tool.provided_items(world["rows"], tl.ImageLocator("jpeg"))
    for row_codes, item in zip(ROW_CODES, items):
        assert item["target"][8] == (0.0 if row_codes else 1.0) and item["weight"][8] == 1.0   # 1 = no hazard
        assert len(item["target"]) == len(item["weight"]) == 9
    ext = tool.external_items([{"sample_id": "e", "image_path": "e.jpg", "mask": ["other"], "yes": []}], 1.0)[0]
    assert ext["weight"][8] == 0.0 and ext["target"][8] == 0.0       # the external photo's other codes are unknown
    z = torch.zeros(1, 9, requires_grad=True)
    tool.masked_loss(z, torch.tensor([ext["target"]]), torch.tensor([ext["weight"]]), kind="asl").backward()
    assert z.grad[0, 8] == 0 and z.grad[0, 7] != 0
    prior = tool.prior_bias(items + [ext], 9)
    share = sum(1 for c in ROW_CODES if not c) / len(ROW_CODES)
    assert prior[8] == pytest.approx(np.log(share / (1 - share)))     # the no-hazard bias from provided rows only


def test_asl_against_bce_on_a_toy_example():
    z = torch.tensor([[2.0, -2.0, -3.5, 1.0]], requires_grad=True)
    t = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    bce = tool.cell_loss(z, t, kind="bce")
    plain = tool.cell_loss(z, t, kind="asl", gamma_neg=0.0, gamma_pos=0.0, clip=0.0)
    assert torch.allclose(plain, bce, atol=1e-6)                       # ASL without focusing or clip is BCE
    asl = tool.cell_loss(z, t, kind="asl")                              # gamma_neg 4, gamma_pos 0, clip 0.05
    assert torch.allclose(asl[0, 0], bce[0, 0])                        # a positive with gamma_pos 0: BCE
    p = torch.sigmoid(z.detach())
    assert p[0, 2] < 0.05 and asl[0, 2] == 0                           # an easy negative under the clip: nothing
    pm = p[0, 3] - 0.05                                                 # a hard negative: p_m^4 * -log(1 - p_m)
    assert torch.allclose(asl[0, 3], pm ** 4 * -torch.log(1 - pm), atol=1e-6) and asl[0, 3] < 0.2 * bce[0, 3]
    assert asl[0, 1] < bce[0, 1]
    asl[0, 2].backward()
    assert z.grad[0, 2] == 0


def test_warmup_epoch_freezes_the_backbone(world):
    seen = []

    def on_step(info, clf, ids):
        bb = [p.grad is not None for p in clf.backbone.parameters()]
        seen.append((info["phase"], any(bb), all(p.requires_grad for p in clf.backbone.parameters()),
                     clf.backbone.training, clf.head.weight.grad is not None,
                     clf.backbone.get_input_embeddings().weight.detach().clone()))

    out = world["tmp"] / "run_warm"
    argv = _base_argv(world, "siglip2", 0, out, "--epochs", "2", "--warmup-head-epochs", "1")
    assert tool.main(argv, backbone_factory=_tiny_factory(_siglip_ppc(world["tmp"] / "ppc")),
                     hooks={"on_step": on_step}) == 0
    head = [s for s in seen if s[0] == "head"]
    full = [s for s in seen if s[0] == "full"]
    assert len(head) == len(full) == 2                                 # 8 organizer rows, batch 4
    assert all(not s[1] and not s[2] and not s[3] and s[4] for s in head)   # no backbone grad, frozen, eval mode
    assert all(torch.equal(s[5], head[0][5]) for s in head + full[:1])      # unchanged through the head epoch
    assert all(s[1] and s[2] and s[3] for s in full)
    assert not torch.equal(seen[-1][5], head[0][5])                    # the full epoch moves the backbone


def test_ema_weights_differ_from_raw_and_are_the_ones_saved(world):
    from safetensors.torch import load_file
    got = {}

    def after_train(clf, ema):
        names = [n for n, _ in clf.named_parameters()]
        got["raw"] = {n: p.detach().clone() for n, p in clf.named_parameters()}
        got["ema"] = {n: e.clone() for n, e in zip(names, ema.shadow)}

    out = world["tmp"] / "run_ema"
    argv = _base_argv(world, "siglip2", "all", out, "--epochs", "3", "--ema-decay", "0.9")
    assert tool.main(argv, backbone_factory=_tiny_factory(_siglip_ppc(world["tmp"] / "ppc")),
                     hooks={"after_train": after_train}) == 0
    raw, ema = got["raw"], got["ema"]
    head = load_file(str(out / "model" / "head.safetensors"))
    assert torch.equal(head["weight"], ema["head.weight"]) and not torch.equal(head["weight"], raw["head.weight"])
    assert torch.equal(head["none.weight"], ema["none_head.weight"])
    bb = load_file(str(out / "model" / "backbone.safetensors"))
    assert all(torch.equal(v, ema["backbone." + k].to(torch.bfloat16)) for k, v in bb.items())
    assert any(not torch.equal(v, raw["backbone." + k].to(torch.bfloat16)) for k, v in bb.items())
    s = json.loads((out / "summary.json").read_text())
    assert s["ema"]["used"] and s["ema"]["updates"] == 9 and s["ema"]["max_abs_diff_vs_raw"] > 0


def test_ext_then_org_uses_external_rows_only_in_stage_1(world):
    seen = []
    out = world["tmp"] / "run_e2o"
    argv = _base_argv(world, "siglip2", 0, out, "--stage", "ext_then_org", "--ext-epochs", "2", "--epochs", "2",
                      *_ext_argv(world))
    assert tool.main(argv, backbone_factory=_tiny_factory(_siglip_ppc(world["tmp"] / "ppc")),
                     hooks={"on_step": lambda info, clf, ids: seen.append((info["stage"], info["phase"], ids))}) == 0
    ext_ids = {sid for sid, _ in EXT}
    stage1 = [ids for stage, _, ids in seen if stage == "ext"]
    stage2 = [(phase, ids) for stage, phase, ids in seen if stage == "org"]
    assert stage1 and all(set(ids) <= ext_ids for ids in stage1)
    assert set().union(*map(set, stage1)) == ext_ids                  # every external row, external rows only
    assert stage2 and all(not set(ids) & ext_ids for _, ids in stage2)
    assert [phase for phase, _ in stage2] == ["head", "head", "full", "full"]   # warm-up applies to stage 2
    assert [stage for stage, _, _ in seen] == ["ext"] * 2 + ["org"] * 4
    log = _jsonl(out / "train_log.jsonl")
    assert [(e["stage"], e["phase"]) for e in log] == [("ext", "full"), ("ext", "full"), ("org", "head"),
                                                      ("org", "full")]
    oof = _jsonl(out / "oof_f0.jsonl")
    assert not {r["sample_id"] for r in oof} & ext_ids


def test_siglip_layer_drop_is_replayed_under_checkpointing():
    from transformers import SiglipVisionModel
    torch.manual_seed(0)
    base = SiglipVisionModel(_tiny_siglip_vision())
    x = torch.randn(8, 3, SIZE, SIZE)

    def grads(gc, preserve=True, seed=1):
        m = copy.deepcopy(base)
        info = tool.apply_drop_path(m, "siglip", 0.5)                 # layer rates 0, 0.5
        if gc:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False,
                                                                           "preserve_rng_state": preserve})
        m.train()
        torch.manual_seed(seed)
        m(pixel_values=x).pooler_output.pow(2).sum().backward()
        return info, [p.grad.clone() for p in m.parameters() if p.grad is not None]

    info, plain = grads(gc=False)
    assert info["rate"] == 0.5 and "siglip" in info["how"]
    _, ckpt = grads(gc=True)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(plain, ckpt))   # same masks on recompute
    _, unsafe = grads(gc=True, preserve=False)                         # control: without the RNG replay they differ
    assert not all(torch.allclose(a, b, atol=1e-6) for a, b in zip(plain, unsafe))
    _, other = grads(gc=False, seed=2)
    assert not all(torch.allclose(a, b, atol=1e-6) for a, b in zip(plain, other))   # the masks matter
    m = copy.deepcopy(base)
    tool.apply_drop_path(m, "siglip", 0.5)
    with torch.no_grad():
        assert torch.equal(m.eval()(pixel_values=x).pooler_output, base.eval()(pixel_values=x).pooler_output)


def test_all_mode_saves_a_model_that_reloads_and_reproduces_probs(world):
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import Dinov2WithRegistersModel
    weights = world["tmp"] / "dinov2_weights"
    torch.manual_seed(1)
    Dinov2WithRegistersModel(_tiny_dinov2()).save_pretrained(weights)   # real loader path: config + safetensors
    _bit_ppc(weights, mean=(0.4, 0.45, 0.5), std=(0.21, 0.22, 0.23))
    meta = weights / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    (meta / "model.safetensors.metadata").write_text(tool.BACKBONES["dinov2"]["revision"] + "\netag\n1.0\n")
    out = world["tmp"] / "run_all"
    argv = _base_argv(world, "dinov2", "all", out, "--epochs", "2", "--weights-dir", str(weights))
    assert tool.main(argv) == 0
    model = out / "model"
    assert sorted(p.name for p in model.iterdir()) == ["backbone.safetensors", "config.json", "head.safetensors",
                                                        "reference_probs.jsonl", "selfcheck.json"]
    with safe_open(str(model / "backbone.safetensors"), "pt") as handle:
        assert {handle.get_slice(k).get_dtype() for k in handle.keys()} == {"BF16"}
    head = load_file(str(model / "head.safetensors"))
    assert {k: tuple(v.shape) for k, v in head.items()} == {"weight": (8, 32), "bias": (8,),
                                                            "none.weight": (1, 32), "none.bias": (1,)}
    cfg = json.loads((model / "config.json").read_text())
    assert cfg["codes"] == CODES and cfg["head"]["in_features"] == 32 and cfg["head"]["out_features"] == 8
    assert cfg["head"]["none"]["keys"] == ["none.weight", "none.bias"]
    assert cfg["backbone"]["repo"] == "facebook/dinov2-with-registers-large"
    assert cfg["backbone"]["revision"] == tool.BACKBONES["dinov2"]["revision"]
    assert cfg["backbone"]["config"]["drop_path_rate"] == 0.0 and cfg["train"]["drop_path"]["rate"] == 0.2
    assert cfg["preprocess"]["mean"] == [0.4, 0.45, 0.5] and cfg["preprocess"]["size"] == [SIZE, SIZE]
    s = json.loads((out / "summary.json").read_text())
    assert s["revision_verified"] is True and s["rows"]["train_provided"] == 12 and "macro_ap_x70" not in s
    assert s["reload_max_abs_diff"] < 0.05 and s["ema"]["used"]       # bf16 weights vs the trained fp32 model
    check = json.loads((model / "selfcheck.json").read_text())
    clf, cfg2 = tool.load_classifier(model, "cpu")
    by_id = {r["sample_id"]: r for r in world["rows"]}
    locator = tl.ImageLocator("jpeg")
    items = [{"path": str(locator.path(by_id[sid])), "target": [0.0] * 9, "weight": [1.0] * 9}
             for sid in check["sample_ids"]]
    prob = tool.predict(clf, items, cfg2["preprocess"], torch.device("cpu"), None, 8, 0)
    assert len(items) == 4 and np.allclose(prob, np.array(check["probs"]), atol=1e-6)
    # reference_probs.jsonl: the synthetic fold0 folder has 4 JPEGs (< 8), all of them, in file-name order
    fold0 = sorted((paths.VAL_DIR / "fold0" / "images").glob("*.jpg"), key=lambda p: p.name)
    ref = _jsonl(model / "reference_probs.jsonl")
    assert len(fold0) == 4 and [r["image_id"] for r in ref] == [p.stem for p in fold0]
    assert all(set(r) == {"image_id", "probs", "p_none", "probs_tta", "logits_tta", "p_none_tta"}
               and len(r["probs"]) == len(r["probs_tta"]) == len(r["logits_tta"]) == 8 for r in ref)
    ref_items = [{"path": str(p), "target": [0.0] * 9, "weight": [1.0] * 9} for p in fold0]
    again = tool.predict(clf, ref_items, cfg2["preprocess"], torch.device("cpu"), None, 8, 0, with_features=True,
                         tta=True)
    for key in ("probs", "p_none", "probs_tta", "logits_tta", "p_none_tta"):
        assert np.allclose(again[key], np.array([r[key] for r in ref]), atol=1e-6), key
    assert s["reference_probs"]["photos"] == 4


def test_max_minutes_zero_stops_cleanly_and_still_writes_outputs(world):
    out = world["tmp"] / "run_stop"
    argv = _base_argv(world, "siglip2", 1, out, "--max-minutes", "0")
    assert tool.main(argv, backbone_factory=_tiny_factory(_siglip_ppc(world["tmp"] / "ppc"))) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["stopped_early"] is True and s["stop_reason"] == "max_minutes"
    assert s["steps_done"] == 0 and s["epochs_done"] == 0 and 0.0 <= s["ap_none"] <= 1.0
    held = [r["sample_id"] for r in world["rows"] if world["fold_of"][r["sample_id"]] == 1]
    assert [r["sample_id"] for r in _jsonl(out / "oof_f1.jsonl")] == held
    assert (out / "train_log.jsonl").read_text() == ""
    assert not list(out.glob(".*tmp*"))                                # no temporary files left behind
    assert tool.main(argv, backbone_factory=None) == 0                 # finished folder: skipped, factory never called


def test_preprocessing_values_come_from_the_processor_config(tmp_path):
    from transformers import BitImageProcessor, SiglipImageProcessor
    img = Image.fromarray(np.random.default_rng(3).integers(0, 256, (37, 53, 3), dtype=np.uint8))
    sig = _siglip_ppc(tmp_path / "sig", mean=(0.3, 0.4, 0.6), std=(0.2, 0.3, 0.4), resample=3, size=40)
    pp = tool.read_preprocess(sig, tool.BACKBONES["siglip2"])
    assert pp["size"] == [40, 40] and pp["mean"] == [0.3, 0.4, 0.6] and pp["std"] == [0.2, 0.3, 0.4]
    assert pp["resample"] == 3 and pp["rescale_factor"] == pytest.approx(1 / 255)
    ref = SiglipImageProcessor.from_pretrained(str(sig))(images=img, return_tensors="pt")["pixel_values"][0]
    assert torch.allclose(tool.eval_transform(img, pp), ref, atol=1e-5)
    bit = _bit_ppc(tmp_path / "bit", mean=(0.1, 0.2, 0.3), std=(0.5, 0.6, 0.7))
    pp = tool.read_preprocess(bit, tool.BACKBONES["dinov2"])
    assert pp["size"] == [448, 448] and pp["mean"] == [0.1, 0.2, 0.3] and pp["std"] == [0.5, 0.6, 0.7]
    pp = tool.read_preprocess(bit, tool.BACKBONES["dinov2"], 48)
    ref = BitImageProcessor.from_pretrained(str(bit), do_center_crop=False, size={"height": 48, "width": 48})(
        images=img, return_tensors="pt")["pixel_values"][0]
    assert torch.allclose(tool.eval_transform(img, pp), ref, atol=1e-5)
    aug = {"crop_scale": (0.35, 1.0), "hflip": 0.5, "jitter": 0.3, "grayscale": 1.0, "blur": 1.0,
           "blur_sigma": (0.1, 2.0)}
    x = tool.train_transform(img, pp, random.Random(0), aug)
    assert x.shape == (3, 48, 48) and torch.isfinite(x).all()
    raw = x * torch.tensor(pp["std"]).view(3, 1, 1) + torch.tensor(pp["mean"]).view(3, 1, 1)
    assert torch.allclose(raw[0], raw[1], atol=1e-5) and torch.allclose(raw[1], raw[2], atol=1e-5)   # grayscale
    cfg = json.loads((bit / "preprocessor_config.json").read_text())
    del cfg["image_std"]
    (bit / "preprocessor_config.json").write_text(json.dumps(cfg))
    with pytest.raises(KeyError):
        tool.read_preprocess(bit, tool.BACKBONES["dinov2"])            # nothing is guessed


def test_siglip_loader_takes_the_vision_tower_and_checks_the_revision(tmp_path):
    from transformers import SiglipConfig, SiglipModel, SiglipVisionModel
    text = {"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 2, "max_position_embeddings": 16, "projection_size": 32}
    torch.manual_seed(2)
    full = SiglipModel(SiglipConfig(text_config=text, vision_config=_tiny_siglip_vision().to_dict()))
    weights = tmp_path / "siglip"
    full.save_pretrained(weights)                                      # text + vision tensors, like the real file
    spec = tool.BACKBONES["siglip2"]
    vision = tool.build_backbone(spec, weights)
    assert isinstance(vision, SiglipVisionModel)
    expected = full.vision_model.state_dict()
    got = {k[len("vision_model."):]: v for k, v in vision.state_dict().items()}
    assert set(got) == set(expected) and all(torch.equal(got[k], expected[k]) for k in expected)
    assert tool.check_revision(spec, weights) is False                 # no download record: unverified
    meta = weights / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    (meta / "config.json.metadata").write_text(spec["revision"] + "\n")
    assert tool.check_revision(spec, weights) is True
    (meta / "model.safetensors.metadata").write_text("0" * 40 + "\n")
    with pytest.raises(SystemExit):
        tool.check_revision(spec, weights)                             # another revision is refused


def test_exif_orientation_6_is_applied(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6                                                   # "rotate 90 CW to view"
    Image.fromarray(np.random.default_rng(5).integers(0, 256, (20, 40, 3), dtype=np.uint8)).save(
        tmp_path / "o6.jpg", exif=exif)
    with Image.open(tmp_path / "o6.jpg") as im:
        expected = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    got = tool.load_photo(tmp_path / "o6.jpg")
    assert got.size == (20, 40) and np.array_equal(np.asarray(got), expected)   # 40x20 stored, 20x40 shown


def test_hflip_tta_equals_the_plain_pass_on_a_mirror_symmetric_photo(tmp_path):
    from transformers import SiglipVisionModel
    half = np.random.default_rng(7).integers(0, 256, (40, 30, 3), dtype=np.uint8)
    Image.fromarray(np.concatenate([half, half[:, ::-1]], axis=1)).save(tmp_path / "sym.png")   # left = mirror(right)
    _noise_jpeg(tmp_path / "asym.jpg", 8)
    torch.manual_seed(3)
    clf = tool.Classifier(SiglipVisionModel(_tiny_siglip_vision()), 32, 8, 0.1).eval()
    pp = tool.read_preprocess(_siglip_ppc(tmp_path / "ppc"), tool.BACKBONES["siglip2"])
    items = [{"path": str(tmp_path / n), "target": [0.0] * 9, "weight": [1.0] * 9} for n in ("sym.png", "asym.jpg")]
    r = tool.predict(clf, items, pp, torch.device("cpu"), None, 4, 0, with_features=True, tta=True)
    assert np.allclose(r["logits_tta"][0], r["logits"][0], atol=1e-5) and np.allclose(r["probs_tta"][0], r["probs"][0])
    assert np.isclose(r["p_none_tta"][0], r["p_none"][0], atol=1e-6)
    assert not np.allclose(r["logits_tta"][1], r["logits"][1], atol=1e-5)   # an ordinary photo: TTA differs


# ----------------------------------------------------------------------------------------------- ConvNeXt V1, EVA-02

def _tiny_convnext(**kw):
    from transformers import ConvNextConfig
    return ConvNextConfig(num_channels=3, patch_size=4, num_stages=4, hidden_sizes=[8, 16, 24, 32], depths=[1, 1, 2, 1],
                          image_size=SIZE, **kw)


def _revision_record(folder, model, name):
    meta = folder / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / f"{name}.metadata").write_text(tool.BACKBONES[model]["revision"] + "\netag\n1.0\n")


def _convnext_ppc(folder, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """The real checkpoint's file: old feature-extractor format, size 384 as an int, no rescale_factor, crop_pct null."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "preprocessor_config.json").write_text(json.dumps({
        "crop_pct": None, "do_normalize": True, "do_resize": True, "feature_extractor_type": "ConvNextFeatureExtractor",
        "image_mean": list(mean), "image_std": list(std), "resample": 3, "size": 384}))
    return folder


def _convnext_weights(folder):
    """A tiny ConvNextForImageClassification saved like facebook/convnext-large-384-22k-1k: pytorch_model.bin only."""
    from transformers import ConvNextForImageClassification
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(4)
    model = ConvNextForImageClassification(_tiny_convnext(num_labels=5))
    torch.save(model.state_dict(), folder / "pytorch_model.bin")
    model.config.to_json_file(str(folder / "config.json"))
    _convnext_ppc(folder, mean=(0.41, 0.42, 0.43))
    _revision_record(folder, "convnext", "pytorch_model.bin")
    return folder


def _reloaded_reference_matches(model_dir):
    """load_classifier(model/) reproduces reference_probs.jsonl (plain and TTA) on the fake fold0 photos."""
    clf, cfg = tool.load_classifier(model_dir, "cpu")
    fold0 = sorted((paths.VAL_DIR / "fold0" / "images").glob("*.jpg"), key=lambda p: p.name)
    ref = _jsonl(model_dir / "reference_probs.jsonl")
    assert [r["image_id"] for r in ref] == [p.stem for p in fold0]
    items = [{"path": str(p), "target": [0.0] * 9, "weight": [1.0] * 9} for p in fold0]
    again = tool.predict(clf, items, cfg["preprocess"], torch.device("cpu"), None, 8, 0, with_features=True, tta=True)
    for key in ("probs", "p_none", "probs_tta", "logits_tta", "p_none_tta"):
        assert np.allclose(again[key], np.array([r[key] for r in ref]), atol=1e-6), key
    return clf, cfg


def test_convnext_all_mode_trains_saves_and_reloads(world):
    from safetensors.torch import load_file
    from transformers import ConvNextModel
    weights = _convnext_weights(world["tmp"] / "convnext_weights")
    out = world["tmp"] / "run_convnext"
    assert tool.main(_base_argv(world, "convnext", "all", out, "--epochs", "2", "--weights-dir", str(weights))) == 0
    model = out / "model"
    cfg = json.loads((model / "config.json").read_text())
    bb = cfg["backbone"]
    assert (bb["framework"], bb["model_class"], bb["config_class"]) == ("transformers", "ConvNextModel", "ConvNextConfig")
    assert bb["repo"] == "facebook/convnext-large-384-22k-1k" and bb["revision"] == tool.BACKBONES["convnext"]["revision"]
    assert bb["config"]["drop_path_rate"] == 0.0 and cfg["train"]["drop_path"]["rate"] == pytest.approx(0.2)
    assert bb["output"] == "pooler_output" and cfg["preprocess"]["mean"] == [0.41, 0.42, 0.43]
    assert cfg["preprocess"]["rescale_factor"] == pytest.approx(1 / 255) and cfg["preprocess"]["size"] == [SIZE, SIZE]
    saved = load_file(str(model / "backbone.safetensors"))
    assert set(saved) == set(ConvNextModel(_tiny_convnext()).state_dict())    # no convnext. prefix, no classifier
    head = load_file(str(model / "head.safetensors"))
    assert {k: tuple(v.shape) for k, v in head.items()} == {"weight": (8, 32), "bias": (8,), "none.weight": (1, 32),
                                                            "none.bias": (1,)}
    s = json.loads((out / "summary.json").read_text())
    assert s["revision_verified"] is True and s["grad_checkpointing"] is False and s["ema"]["used"]
    _reloaded_reference_matches(model)
    assert np.load(out / "rows_all_feat.npy").shape == (12, 2, 32) and (out / "rows_all_ids.json").is_file()


def test_convnext_preprocessing_and_llrd(tmp_path):
    from transformers import ConvNextImageProcessor, ConvNextModel
    ppc = _convnext_ppc(tmp_path / "ppc")
    pp = tool.read_preprocess(ppc, tool.BACKBONES["convnext"])
    assert pp["size"] == [384, 384] and pp["resample"] == 3 and pp["rescale_factor"] == pytest.approx(1 / 255)
    img = Image.fromarray(np.random.default_rng(9).integers(0, 256, (37, 53, 3), dtype=np.uint8))
    ref = ConvNextImageProcessor.from_pretrained(str(ppc))(images=img, return_tensors="pt")["pixel_values"][0]
    assert torch.allclose(tool.eval_transform(img, pp), ref, atol=1e-5)    # at 384 transformers warps, no crop
    depths = [3, 3, 27, 3]                                                  # ConvNeXt-L: 12 levels, official rule
    ids = {n: tool.convnext_layer_id("backbone." + n, depths)[0] for n in (
        "embeddings.patch_embeddings.weight", "encoder.stages.0.layers.2.dwconv.weight",
        "encoder.stages.1.downsampling_layer.1.weight", "encoder.stages.2.downsampling_layer.0.weight",
        "encoder.stages.2.layers.0.dwconv.weight", "encoder.stages.2.layers.26.dwconv.weight",
        "encoder.stages.3.layers.0.pwconv1.weight", "layernorm.weight")}
    assert list(ids.values()) == [0, 1, 2, 3, 3, 11, 12, 13]
    clf = tool.Classifier(ConvNextModel(_tiny_convnext()), 32, 8, 0.1, kind="convnext")
    scales = tool.llrd_scales(clf, 0.8)                                     # tiny 1-1-2-1: top level 4
    assert scales["backbone.embeddings.patch_embeddings.weight"] == pytest.approx(0.8 ** 4)
    assert scales["backbone.encoder.stages.3.layers.0.pwconv1.weight"] == scales["backbone.layernorm.weight"] == 1.0


def _timm_or_skip():
    timm = pytest.importorskip("timm")
    if timm.__version__ != tool.TIMM_VERSION:
        pytest.skip(f"timm {timm.__version__} is not {tool.TIMM_VERSION}")
    from timm.models import is_model, register_model
    from timm.models.eva import Eva
    if not is_model("eva02_tiny_test"):
        @register_model
        def eva02_tiny_test(pretrained=False, **kwargs):              # EVA-02's recipe at toy size (rope, SwiGLU)
            accepted = inspect.signature(Eva.__init__).parameters        # create_model also passes cfg / cache_dir
            kwargs = {k: v for k, v in kwargs.items() if k in accepted}
            args = dict(img_size=SIZE, patch_size=8, embed_dim=32, depth=2, num_heads=2, mlp_ratio=4 * 2 / 3,
                        qkv_fused=False, swiglu_mlp=True, scale_mlp=True, use_rot_pos_emb=True, ref_feat_shape=(2, 2))
            return Eva(**dict(args, **kwargs))
    return timm


EVA_CFG = {"tag": "", "input_size": [3, SIZE, SIZE], "interpolation": "bicubic", "crop_pct": 1.0, "crop_mode": "squash",
           "mean": [0.48145466, 0.4578275, 0.40821073], "std": [0.26862954, 0.26130258, 0.27577711],
           "num_classes": 5, "classifier": "head", "license": "mit"}


def _eva_weights(folder, timm):
    """A tiny timm hub folder like timm/eva02_large_patch14_448.*: config.json (architecture, pretrained_cfg) and
    model.safetensors with the timm keys, classifier included."""
    from safetensors.torch import save_file
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(5)
    model = timm.create_model("eva02_tiny_test", num_classes=5)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps({"architecture": "eva02_tiny_test", "num_classes": 5,
                                                    "num_features": 32, "global_pool": "avg", "pretrained_cfg": EVA_CFG}))
    _revision_record(folder, "eva02", "model.safetensors")
    return folder


def test_eva02_all_mode_trains_saves_and_reloads_with_timm(world):
    timm = _timm_or_skip()
    from safetensors.torch import load_file
    weights = _eva_weights(world["tmp"] / "eva_weights", timm)
    out = world["tmp"] / "run_eva"
    assert tool.main(_base_argv(world, "eva02", "all", out, "--epochs", "2", "--weights-dir", str(weights))) == 0
    model = out / "model"
    cfg = json.loads((model / "config.json").read_text())
    bb = cfg["backbone"]
    assert (bb["framework"], bb["timm_version"], bb["timm_model_name"]) == ("timm", "1.0.15", "eva02_tiny_test")
    assert bb["timm_create_kwargs"] == {"num_classes": 0} and bb["pretrained_cfg"] == EVA_CFG
    assert bb["revision"] == tool.BACKBONES["eva02"]["revision"] and "model_class" not in bb
    saved = load_file(str(model / "backbone.safetensors"))
    fresh = timm.create_model("eva02_tiny_test", pretrained=False, num_classes=0).state_dict()
    assert set(saved) == set(fresh) and not any(k.startswith("head.") or "rope" in k for k in saved)
    head = load_file(str(model / "head.safetensors"))
    assert set(head) == {"weight", "bias", "none.weight", "none.bias"} and tuple(head["weight"].shape) == (8, 32)
    assert cfg["preprocess"]["mean"] == EVA_CFG["mean"] and cfg["preprocess"]["resample"] == 3
    s = json.loads((out / "summary.json").read_text())
    assert s["grad_checkpointing"] is True and s["drop_path"]["rate"] == pytest.approx(0.2) and s["ema"]["used"]
    clf, _ = _reloaded_reference_matches(model)
    assert clf.framework == "timm"
    assert np.load(out / "rows_all_logits.npy").shape == (12, 2, 9) and (out / "rows_all_ids.json").is_file()


def test_eva02_preprocessing_matches_timm_eval_transform(tmp_path):
    timm = _timm_or_skip()
    from timm.data import create_transform
    pp = tool.read_preprocess(_eva_weights(tmp_path / "eva", timm), tool.BACKBONES["eva02"])
    assert pp["size"] == [SIZE, SIZE] and pp["mean"] == EVA_CFG["mean"] and pp["std"] == EVA_CFG["std"]
    img = Image.fromarray(np.random.default_rng(11).integers(0, 256, (37, 53, 3), dtype=np.uint8))
    ref = create_transform(input_size=(3, SIZE, SIZE), interpolation="bicubic", mean=EVA_CFG["mean"],
                           std=EVA_CFG["std"], crop_pct=1.0, crop_mode="squash")(img)
    assert torch.allclose(tool.eval_transform(img, pp), ref, atol=1e-5)    # squash = our stretch


def test_timm_is_imported_on_the_eva02_path_only(tmp_path, monkeypatch):
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import tools.train_img_clf as t; "
            "print('timm' in sys.modules)")
    done = subprocess.run([sys.executable, "-c", code, str(tool.REPO)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and done.stdout.strip() == "False", done.stderr[-500:]
    monkeypatch.setitem(sys.modules, "timm", None)                      # timm absent: only eva02 refuses, exit 2
    with pytest.raises(SystemExit) as stop:
        tool.main(["--model", "eva02", "--fold", "0", "--out", str(tmp_path / "x")])
    assert stop.value.code == 2 and not (tmp_path / "x").exists()


def _offline_now():
    from huggingface_hub import constants as hc
    check = getattr(hc, "is_offline_mode", None)                       # hub 1.x; 0.x reads the constant directly
    return bool(check()) if check else bool(hc.HF_HUB_OFFLINE)


@pytest.mark.parametrize("model", ["siglip2", "dinov2", "convnext", "eva02"])
def test_allow_download_lifts_the_runtime_offline_mode(tmp_path, monkeypatch, model):
    """kw.rt.vlm forces HF_HUB_OFFLINE=1 at import (the shipped runtime); --allow-download must reach the Hub anyway
    (B200 review 096ab49: every classifier job dropped on OfflineModeIsEnabled), and the offline state comes back."""
    import os

    import huggingface_hub
    from huggingface_hub import constants as hc
    import kw.rt.vlm  # noqa: F401  (sets the variables)
    monkeypatch.setattr(hc, "HF_HUB_OFFLINE", True)                    # what a hub imported after kw.rt.vlm reads
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(paths, "MODELS", tmp_path / "models")         # nothing local: the hub path is taken
    seen = []

    def fake(repo, revision, allow_patterns, local_files_only):
        seen.append({"offline": _offline_now(), "env": (os.environ["HF_HUB_OFFLINE"], os.environ["TRANSFORMERS_OFFLINE"]),
                     "local_only": local_files_only, "repo": repo})
        return str(tmp_path / "snap")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    spec = tool.BACKBONES[model]
    folder, source = tool.resolve_weights(spec, allow_download=True)
    assert source == "hf-cache" and folder == tmp_path / "snap"
    assert seen == [{"offline": False, "env": ("0", "0"), "local_only": False, "repo": spec["repo"]}]
    assert _offline_now() and os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"
    tool.resolve_weights(spec, allow_download=False)                     # without the flag nothing is lifted
    assert seen[-1]["offline"] is True and seen[-1]["local_only"] is True


def test_allow_download_after_a_fresh_import(tmp_path):
    """The real import order in a new interpreter: tools.train_img_clf -> kw.rt.vlm (offline) -> huggingface_hub."""
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import tools.train_img_clf as t; "
            "import huggingface_hub as h; from huggingface_hub import constants as c; "
            "chk = getattr(c, 'is_offline_mode', lambda: c.HF_HUB_OFFLINE); before = bool(chk()); got = []; "
            "h.snapshot_download = lambda *a, **k: got.append(bool(chk())) or sys.argv[2]; "
            "t.paths.MODELS = t.Path(sys.argv[2]) / 'none'; t.resolve_weights(t.BACKBONES['eva02'], allow_download=True); "
            "print(json.dumps([before, got, bool(chk())]))")
    done = subprocess.run([sys.executable, "-c", code, str(tool.REPO), str(tmp_path)], capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0, done.stderr[-800:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == [True, [False], True]


# ---- B200 return material: rows dump (C1) and fold models (C2), both after summary.json ---------------------------

def _run_c(world, fold, out, *extra, model="siglip2"):
    argv = _base_argv(world, model, fold, out, "--epochs", "1", "--warmup-head-epochs", "0", *extra)
    return tool.main(argv, backbone_factory=_tiny_factory(_siglip_ppc(world["tmp"] / "ppc")))


def _summary_without_timing(path):
    s = json.loads(path.read_text())
    return {k: v for k, v in s.items() if not k.endswith("seconds") and k not in ("sec_per_step", "peak_memory")}


def test_rows_dump_fold_roles_and_matches_the_oof(world):
    out = world["tmp"] / "f0"
    assert _run_c(world, 0, out) == 0
    ids = json.loads((out / "rows_f0_ids.json").read_text())
    feat, logit = np.load(out / "rows_f0_feat.npy"), np.load(out / "rows_f0_logits.npy")
    head = np.load(out / "head_f0.npy")
    meta = json.loads((out / "rows_f0_meta.json").read_text())
    held = [r["sample_id"] for r in ids if r["role"] == "heldout"]
    train = [r["sample_id"] for r in ids if r["role"] == "train"]
    assert sorted(held + train) == sorted(r["sample_id"] for r in world["rows"]) and not set(held) & set(train)
    assert held == [r["sample_id"] for r in world["rows"] if world["fold_of"][r["sample_id"]] == 0]
    assert {r["role"] for r in ids} == {"train", "heldout"}
    assert feat.dtype == np.float16 and logit.dtype == np.float32 and head.dtype == np.float32
    assert feat.shape[:2] == (len(ids), 2) and logit.shape == (len(ids), 2, 9) and head.shape == (9, feat.shape[2] + 1)
    assert meta["n_by_role"] == {"train": len(train), "heldout": len(held)} and meta["source"] == "ema_in_memory"
    assert meta["views"] == ["plain", "hflip"] and meta["n_out"] == 9 and meta["has_none"] is True
    oof = _jsonl(out / "oof_f0.jsonl")
    rows = [i for i, r in enumerate(ids) if r["role"] == "heldout"]
    assert [r["sample_id"] for r in oof] == held
    z = np.array([[r["logits"][c] for c in CODES] for r in oof])
    assert np.abs(logit[rows, 0, :8] - z).max() < 1e-4                      # oof logits are rounded to 5 decimals
    ztta = np.array([[r["logits_tta"][c] for c in CODES] for r in oof])
    assert np.abs(logit[rows, :, :8].mean(1) - ztta).max() < 1e-4
    pn = np.array([r["p_none"] for r in oof])
    assert np.abs(1 / (1 + np.exp(-logit[rows, 0, 8])) - pn).max() < 1e-5
    emb = np.load(out / "oof_f0_emb.npy")
    assert np.abs(feat[rows, 0].astype(np.float32) - emb.astype(np.float32)).max() <= 1e-3
    f = feat[:, 0].astype(np.float32)
    recon = f @ head[:, :-1].T + head[:, -1]                                 # the head reproduces the logits
    assert np.abs(recon - logit[:, 0]).max() < 5e-2
    assert not list(out.glob(".rows_*")) and not list(out.glob(".head_*")) and not (out / "rows_f0_error.json").exists()


@pytest.mark.parametrize("how", ["flag", "env"])
def test_rows_dump_off_leaves_every_existing_output_identical(world, monkeypatch, how):
    a, b = world["tmp"] / "on", world["tmp"] / "off"
    assert _run_c(world, 1, a) == 0
    if how == "env":
        monkeypatch.setenv("KW_CLF_NO_ROWS", "1")
        assert _run_c(world, 1, b) == 0
    else:
        assert _run_c(world, 1, b, "--dump-rows", "off") == 0
    for name in ("oof_f1.jsonl", "oof_f1_emb.npy", "oof_f1_emb_ids.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    assert _summary_without_timing(a / "summary.json") == _summary_without_timing(b / "summary.json")
    assert [json.loads(x)["loss"] for x in (a / "train_log.jsonl").read_text().splitlines()] == \
        [json.loads(x)["loss"] for x in (b / "train_log.jsonl").read_text().splitlines()]
    assert list(a.glob("rows_f1_*")) and not list(b.glob("rows_*")) and not list(b.glob("head_*"))


def test_rows_dump_all_mode_with_external_rows_uses_the_reloaded_model(world):
    out = world["tmp"] / "all"
    assert _run_c(world, "all", out, "--stage", "ext_then_org", "--ext-epochs", "1", *_ext_argv(world)) == 0
    ids = json.loads((out / "rows_all_ids.json").read_text())
    roles = [r["role"] for r in ids]
    assert roles.count("train") == len(world["rows"]) and roles.count("heldout") == 0 and roles.count("ext") == 3
    assert [r["sample_id"] for r in ids if r["role"] == "ext"] == [e[0] for e in EXT]
    assert np.load(out / "rows_all_feat.npy").shape[0] == len(ids)
    meta = json.loads((out / "rows_all_meta.json").read_text())
    assert meta["source"] == "reloaded_model_dir" and meta["n_by_role"] == {"train": 12, "ext": 3}
    assert sorted(p.name for p in (out / "model").iterdir()) == ["backbone.safetensors", "config.json",
                                                                  "head.safetensors", "reference_probs.jsonl",
                                                                  "selfcheck.json"]
    assert json.loads((out / "model" / "config.json").read_text())["train"]["fold"] == "all"
    assert not (out / "fold_model").exists() and not (out / "fold_model_info.json").exists()
    # the dump comes from the saved model: its plain-pass probs equal selfcheck.json's for the first photos
    sc = json.loads((out / "model" / "selfcheck.json").read_text())
    logit = np.load(out / "rows_all_logits.npy")
    k = len(sc["sample_ids"])
    assert [r["sample_id"] for r in ids[:k]] == sc["sample_ids"]
    assert np.abs(1 / (1 + np.exp(-logit[:k, 0, :8])) - np.array(sc["probs"])).max() < 1e-5


def test_rows_dump_failure_keeps_rc_outputs_and_leaves_no_partials(world, monkeypatch):
    real = tool.write_npy

    def half(path, array):                                      # the first file lands, then the disk "fails"
        if "head_" in str(path):
            raise OSError("disk full")
        real(path, array)
    monkeypatch.setattr(tool, "write_npy", half)
    monkeypatch.setenv("KW_CLF_FOLD_MIN_FREE_GIB", "0")
    out = world["tmp"] / "f2"
    assert _run_c(world, 2, out) == 0
    assert json.loads((out / "summary.json").read_text())["fold"] == "2"
    err = json.loads((out / "rows_f2_error.json").read_text())
    assert "disk full" in err["error"] and err["tag"] == "f2" and "Traceback" in err["traceback"]
    assert (out / "oof_f2.jsonl").is_file() and (out / "oof_f2_emb.npy").is_file()
    left = [p.name for p in out.iterdir() if p.name.startswith(("rows_", "head_", ".rows_", ".head_"))]
    assert left == ["rows_f2_error.json"]
    assert json.loads((out / "fold_model_info.json").read_text())["saved"] is True   # C2 still runs after a C1 failure


def test_probe_runs_with_max_steps_dump_and_save_nothing(world, monkeypatch):
    monkeypatch.setenv("KW_CLF_FOLD_MIN_FREE_GIB", "0")
    out = world["tmp"] / "probe"
    assert _run_c(world, 0, out, "--max-steps", "3") == 0
    assert (out / "oof_f0.jsonl").is_file() and not list(out.glob("rows_*")) and not list(out.glob("head_*"))
    assert not (out / "fold_model").exists()
    assert json.loads((out / "fold_model_info.json").read_text())["skipped"].startswith("--max-steps 3")


def test_fold_model_reloads_and_reproduces_the_oof(world, monkeypatch):
    monkeypatch.setenv("KW_CLF_FOLD_MIN_FREE_GIB", "0")
    out = world["tmp"] / "run_f1"
    assert _run_c(world, 1, out) == 0
    info = json.loads((out / "fold_model_info.json").read_text())
    assert info["saved"] and info["fold"] == 1 and set(info["bytes"]) == {"backbone.safetensors", "config.json",
                                                                         "head.safetensors"}
    assert sorted(p.name for p in (out / "fold_model").iterdir()) == ["backbone.safetensors", "config.json",
                                                                       "head.safetensors"]
    clf, cfg = tool.load_classifier(out / "fold_model", "cpu")
    assert cfg["train"]["fold"] == "1" and cfg["train"]["rows"] == 8
    oof = _jsonl(out / "oof_f1.jsonl")
    by_id = {r["sample_id"]: r for r in world["rows"]}
    loc = tl.ImageLocator("jpeg")
    items = [{"path": str(loc.path(by_id[r["sample_id"]])), "target": [0.0] * 9, "weight": [1.0] * 9} for r in oof]
    res = tool.predict(clf, items, cfg["preprocess"], torch.device("cpu"), None, 8, 0, with_features=True, tta=True)
    want = np.array([[r["probs"][c] for c in CODES] for r in oof])
    assert np.abs(res["probs"] - want).max() < 0.05                         # bf16 backbone vs the fp32 run
    assert not list(out.glob(".fold_model.tmp-*"))


def test_fold_model_failure_or_skip_never_fails_the_step(world, monkeypatch):
    monkeypatch.setenv("KW_CLF_FOLD_MIN_FREE_GIB", "0")
    monkeypatch.setenv("KW_CLF_FOLD_SAVE_FAIL", "1")
    out = world["tmp"] / "run_f0"
    assert _run_c(world, 0, out) == 0
    info = json.loads((out / "fold_model_info.json").read_text())
    assert not info["saved"] and "forced" in info["error"]
    assert (out / "summary.json").is_file() and (out / "oof_f0.jsonl").is_file() and (out / "rows_f0_ids.json").is_file()
    assert not (out / "fold_model").exists() and not list(out.glob(".fold_model.tmp-*"))
    monkeypatch.delenv("KW_CLF_FOLD_SAVE_FAIL")
    monkeypatch.setenv("KW_CLF_SAVE_FOLD", "0")
    out2 = world["tmp"] / "run_f2"
    assert _run_c(world, 2, out2) == 0
    assert not (out2 / "fold_model").exists()
    assert json.loads((out2 / "fold_model_info.json").read_text())["skipped"] == "KW_CLF_SAVE_FOLD=0"
    monkeypatch.delenv("KW_CLF_SAVE_FOLD")
    monkeypatch.setenv("KW_CLF_FOLD_MIN_FREE_GIB", "1e9")                   # disk guard
    out3 = world["tmp"] / "run_f1"
    assert _run_c(world, 1, out3) == 0
    assert "GiB free <" in json.loads((out3 / "fold_model_info.json").read_text())["skipped"]


def test_fold_model_default_disk_guard_leaves_the_vlm_queue_its_space(tmp_path, monkeypatch):
    # review 12/03: by default nothing is saved under 200 GiB free (24 fold models are about 15 GB; the B200 queue
    # stops starting jobs at 30 GiB), so the optional fold models never take space a 27B job still needs
    monkeypatch.delenv("KW_CLF_FOLD_MIN_FREE_GIB", raising=False)
    monkeypatch.delenv("KW_CLF_SAVE_FOLD", raising=False)
    monkeypatch.setattr(tool.shutil, "disk_usage", lambda _p: SimpleNamespace(total=0, used=0, free=199 * 2 ** 30))
    info = tool.save_fold_model(tmp_path, None, lambda: {}, 1)
    assert info["saved"] is False and info["skipped"] == "199 GiB free < 200" and "error" not in info
    assert not (tmp_path / "fold_model").exists() and json.loads((tmp_path / "fold_model_info.json").read_text())["fold"] == 1
