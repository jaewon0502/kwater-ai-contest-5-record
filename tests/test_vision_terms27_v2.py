"""kw_cls_v2 of big/vision_terms27.py (12/03): ConvNeXt V1 and EVA-02 (timm) members, TTA (id + hflip), the 9th
"none" head, int8 storage (tools/build_cls_manifest.quantize_int8), and the v1 / v2 key rules. CPU only, tiny random
models.

    .venv/bin/python -m pytest -p no:cacheprovider tests/test_vision_terms27_v2.py
"""
import json

import numpy as np
import pytest
import torch
import transformers
from PIL import Image
from safetensors.torch import save_file

import test_vision_terms27 as T
from kw.rt.codes import MAJOR_CODES
from tools import build_cls_manifest as b

vt = T.vt
TINY_CONVNEXT = {"model_type": "convnext", "hidden_sizes": [8, 16], "depths": [1, 1], "num_stages": 2, "num_channels": 3,
                 "patch_size": 4}
PRE_C = {"size": 32, "resample": "bicubic", "mean": T.IMAGENET_MEAN, "std": T.IMAGENET_STD, "aspect": "stretched"}
PRE_S = {"size": 32, "resample": "bilinear", "mean": [0.5] * 3, "std": [0.5] * 3, "aspect": "stretched"}


def tiny_convnext(seed=3):
    torch.manual_seed(seed)
    model = transformers.ConvNextModel(transformers.ConvNextConfig(**TINY_CONVNEXT))
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.half().float())
    return model.eval()


def member(root, name, model, backbone, config, pre, n_out=8, quant=None, seed=0):
    dim = config["feature_dim"] if backbone == "eva02" else (config["hidden_sizes"][-1] if backbone == "convnext"
                                                              else config["hidden_size"])
    gen = torch.Generator().manual_seed(seed)
    w, bias = torch.randn(n_out, dim, generator=gen) * 0.3, torch.randn(n_out, generator=gen)
    state = {k: v.detach().half().contiguous() for k, v in model.state_dict().items()}
    state.update({"head.weight": w, "head.bias": bias})
    if quant == "int8":
        state, _ = b.quantize_int8(state)
    path = root / "cls" / f"{name}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(path))
    entry = {"name": name, "backbone": backbone, "vision_config": dict(config), "preproc": pre, "feature": "pooled",
             "weights": f"cls/{name}.safetensors", "sha256": vt.sha256_file(path)}
    if quant:
        entry["quant"] = quant
    return entry, w.double().numpy(), bias.double().numpy()


def manifest(root, members, **over):
    data = dict({"format": "kw_cls_v2", "codes": list(MAJOR_CODES), "combine": "mean_logit", "members": members}, **over)
    (root / "cls" / "manifest.json").write_text(json.dumps(data), encoding="utf-8")


def direct(model, path, pre, flip=False):
    """The runtime's preprocessing done by hand with PIL (resize stretched, then mirror), the model called directly."""
    im = vt.load_rgb(path).resize((pre["size"], pre["size"]), resample=vt.RESAMPLE[pre["resample"]], reducing_gap=None)
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    x = vt.normalise(np.asarray(im, dtype=np.uint8), pre["mean"], pre["std"])
    with torch.no_grad():
        return model(pixel_values=torch.from_numpy(x[None]).float()).pooler_output[0].double().numpy()


def run(root, photos, names=("a", "b")):
    return vt.compute_terms([(n, str(photos[n])) for n in names], {"classifier": {"manifest": "cls/manifest.json"}}, root,
                            device="cpu", dtype="float32")


def test_convnext_member_equals_the_model_called_directly(tmp_path):
    model = tiny_convnext()
    entry, w, bias = member(tmp_path, "c0", model, "convnext", TINY_CONVNEXT, PRE_C)
    manifest(tmp_path, [entry])
    photos = T.make_photos(tmp_path / "p")
    terms, stats = run(tmp_path, photos)
    assert stats["classifier"]["on"] and stats["classifier"]["tta"] == ["id"], stats["notes"]
    for name in ("a", "b"):
        want = direct(model, photos[name], PRE_C) @ w.T + bias
        assert np.allclose(terms[name]["classifier"], want, atol=1e-4)


def test_hflip_views_average_the_logits_of_the_mirrored_photo(tmp_path):
    sig = T.tiny_siglip(seed=4)
    entry, w, bias = member(tmp_path, "s0", sig, "siglip", T.TINY_SIGLIP, PRE_S)
    manifest(tmp_path, [entry], tta=["id", "hflip"])
    photos = T.make_photos(tmp_path / "p")
    terms, stats = run(tmp_path, photos)
    assert stats["classifier"]["tta"] == ["id", "hflip"]
    for name in ("a", "b"):
        z_id = direct(sig, photos[name], PRE_S) @ w.T + bias
        z_fl = direct(sig, photos[name], PRE_S, flip=True) @ w.T + bias
        assert np.allclose(terms[name]["classifier"], (z_id + z_fl) / 2, atol=1e-4)
        assert not np.allclose(z_id, z_fl, atol=1e-3)               # the mirror is a different view


def test_the_none_head_is_kept_apart(tmp_path):
    sig = T.tiny_siglip(seed=4)
    entry, w, bias = member(tmp_path, "s0", sig, "siglip", T.TINY_SIGLIP, PRE_S, n_out=9)
    manifest(tmp_path, [entry], none_head=True)
    photos = T.make_photos(tmp_path / "p")
    terms, stats = run(tmp_path, photos)
    assert stats["classifier"]["none_head"] is True
    z = direct(sig, photos["a"], PRE_S) @ w.T + bias
    assert np.allclose(terms["a"]["classifier"], z[:8], atol=1e-4) and abs(terms["a"]["classifier_none"] - z[8]) < 1e-4
    manifest(tmp_path, [entry])                                      # a 9-row head without none_head: off
    terms, stats = run(tmp_path, photos)
    assert terms == {} and any("head shapes" in n for n in stats["notes"])


def test_int8_storage_is_restored_at_load_and_stays_close(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "INT8_MIN_NUMEL", 64)                      # the tiny model's matrices are small
    model = tiny_convnext()
    fp, w, bias = member(tmp_path / "f", "c0", model, "convnext", TINY_CONVNEXT, PRE_C)
    manifest(tmp_path / "f", [fp])
    q, _, _ = member(tmp_path / "q", "c0", model, "convnext", TINY_CONVNEXT, PRE_C, quant="int8")
    manifest(tmp_path / "q", [q])
    photos = T.make_photos(tmp_path / "p")
    a, _ = run(tmp_path / "f", photos)
    c, stats = run(tmp_path / "q", photos)
    assert stats["classifier"]["on"], stats["notes"]
    for name in ("a", "b"):
        assert np.max(np.abs(np.array(a[name]["classifier"]) - np.array(c[name]["classifier"]))) < 0.1
    state = vt._load_state(tmp_path / "q" / "cls" / "c0.safetensors")
    assert not any(k.endswith(vt.INT8_SCALE) for k in state) and state["head.weight"].dtype == torch.float32
    size_fp = (tmp_path / "f" / "cls" / "c0.safetensors").stat().st_size
    size_q = (tmp_path / "q" / "cls" / "c0.safetensors").stat().st_size
    assert size_q < size_fp
    manifest(tmp_path / "q", [dict(q, quant="fp16")])                 # the manifest must say int8
    terms, stats = run(tmp_path / "q", photos)
    assert terms == {} and any("quant fp16 does not match" in n for n in stats["notes"])


def test_quantize_int8_rule():
    t = torch.randn(64, 128)
    state, rep = b.quantize_int8({"layer.weight": t, "layer.norm.weight": torch.randn(64, 128), "head.weight": torch.randn(8, 4096),
                                  "small.weight": torch.randn(8, 8), "embeddings.position_embedding.weight": torch.randn(64, 128)})
    assert state["layer.weight"].dtype == torch.int8 and state["layer.weight.__scale__"].shape == (64,)
    assert state["layer.norm.weight"].dtype == torch.float32 and state["head.weight"].dtype == torch.float32
    assert state["small.weight"].dtype == torch.float32 and state["embeddings.position_embedding.weight"].dtype == torch.float32
    back = state["layer.weight"].float() * state["layer.weight.__scale__"][:, None]
    assert float((back - t).abs().max()) <= float(t.abs().amax(dim=1).max()) / 127 / 2 + 1e-6
    assert rep["tensors"] == 1 and rep["max_rel_err"] < 0.01


@pytest.mark.parametrize("fmt, over, word", [
    ("kw_cls_v1", {"tta": ["id"]}, "keys outside kw_cls_v1"),
    ("kw_cls_v2", {"tta": ["hflip"]}, "tta"),
    ("kw_cls_v2", {"tta": ["id", "vflip"]}, "tta"),
    ("kw_cls_v2", {"none_head": 1}, "none_head"),
    ("kw_cls_v2", {"calibration": {}}, "keys outside kw_cls_v2"),
    ("kw_cls_v3", {}, "format one of"),
])
def test_v1_and_v2_key_rules(tmp_path, fmt, over, word):
    sig = T.tiny_siglip(seed=4)
    entry, _, _ = member(tmp_path, "s0", sig, "siglip", T.TINY_SIGLIP, PRE_S)
    manifest(tmp_path, [entry], format=fmt, **over)
    photos = T.make_photos(tmp_path / "p")
    terms, stats = run(tmp_path, photos)
    assert terms == {} and any(word in n for n in stats["notes"]), stats["notes"]


def test_convnext_and_quant_are_v2_only(tmp_path):
    model = tiny_convnext()
    entry, _, _ = member(tmp_path, "c0", model, "convnext", TINY_CONVNEXT, PRE_C)
    manifest(tmp_path, [entry], format="kw_cls_v1")
    photos = T.make_photos(tmp_path / "p")
    terms, stats = run(tmp_path, photos)
    assert terms == {} and any("backbone" in n for n in stats["notes"])
    sig = T.tiny_siglip(seed=4)
    s, _, _ = member(tmp_path, "s0", sig, "siglip", T.TINY_SIGLIP, PRE_S)
    manifest(tmp_path, [dict(s, quant="fp16")], format="kw_cls_v1")
    terms, stats = run(tmp_path, photos)
    assert terms == {} and any("keys outside kw_cls_v1" in n for n in stats["notes"])


def test_the_float32_retry_leaves_the_model_in_its_dtype_for_the_next_view():
    """A model that, like ConvNextEmbeddings, does not cast its input: after a retry in float32 the next view (hflip)
    sends float16 pixels, so the model must be back in float16."""
    class Out:
        def __init__(self, pooled):
            self.pooler_output = pooled

    class Strict:
        def __init__(self):
            self.dtype = torch.float16

        def float(self):
            self.dtype = torch.float32
            return self

        def to(self, dtype=None, **kw):
            self.dtype = dtype or self.dtype
            return self

        def __call__(self, pixel_values):
            if pixel_values.dtype != self.dtype:
                raise RuntimeError(f"Input type ({pixel_values.dtype}) and bias type ({self.dtype}) should be the same")
            pooled = pixel_values.float().mean(dim=(2, 3))
            if self.dtype == torch.float16:
                pooled[pixel_values.float().mean(dim=(1, 2, 3)) > 0.5] = float("inf")
            return Out(pooled)

    decoded = {"dark": {(4, "bilinear"): np.zeros((4, 4, 3), np.uint8)},
               "bright": {(4, "bilinear"): np.full((4, 4, 3), 255, np.uint8)}}
    model = Strict()
    for flip in (False, True):
        feats, failures = vt.embed_rows(model, ["dark", "bright"], decoded, (4, "bilinear"), vt.SIGLIP_MEAN, vt.SIGLIP_STD,
                                        "pooled", 0, "cpu", torch.float16, flip=flip)
        assert set(feats) == {"dark", "bright"} and failures == {} and model.dtype == torch.float16


# ----------------------------------------------------------------------------------------------
# EVA-02 through timm (12/03, session C 096ab49)

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
PRE_E = {"size": 56, "resample": "bicubic", "mean": CLIP_MEAN, "std": CLIP_STD, "aspect": "stretched"}


def tiny_eva_config(**kwargs):
    import timm
    create = {"num_classes": 0, "img_size": 56, "depth": 2}
    create.update(kwargs)
    return {"framework": "timm", "timm_version": timm.__version__, "model_name": "eva02_tiny_patch14_224",
            "create_kwargs": create, "feature_dim": 192}


def tiny_eva(config, seed=6):
    """eva02_tiny at 56 px, 2 blocks (qkv_fused by default: a non-persistent k_bias next to the rope buffer), weights
    rounded to float16 so the stored file reloads exactly."""
    import timm
    torch.manual_seed(seed)
    model = timm.create_model(config["model_name"], pretrained=False, **config["create_kwargs"])
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.half().float())
    return model.eval()


def direct_eva(model, path, pre, flip=False):
    im = vt.load_rgb(path).resize((pre["size"], pre["size"]), resample=vt.RESAMPLE[pre["resample"]], reducing_gap=None)
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    x = vt.normalise(np.asarray(im, dtype=np.uint8), pre["mean"], pre["std"])
    with torch.no_grad():
        return model.forward_head(model.forward_features(torch.from_numpy(x[None]).float()), pre_logits=True)[0].double().numpy()


def test_eva02_member_equals_the_timm_model_called_directly(tmp_path):
    cfg = tiny_eva_config()
    model = tiny_eva(cfg)
    entry, w, bias = member(tmp_path, "e0", model, "eva02", cfg, PRE_E, n_out=9)
    manifest(tmp_path, [entry], tta=["id", "hflip"], none_head=True)
    photos = T.make_photos(tmp_path / "p")
    terms, stats = run(tmp_path, photos)
    assert stats["classifier"]["on"], stats["notes"]
    assert stats["classifier"]["members"][0]["backbone"] == "eva02"
    for name in ("a", "b"):
        z = (direct_eva(model, photos[name], PRE_E) @ w.T + bias + direct_eva(model, photos[name], PRE_E, flip=True) @ w.T + bias) / 2
        assert np.allclose(terms[name]["classifier"], z[:8], atol=1e-4) and abs(terms[name]["classifier_none"] - z[8]) < 1e-4


@pytest.mark.parametrize("fused", [True, False])
def test_eva02_float16_cast_keeps_the_rotary_buffer_in_float32(fused):
    """build_model in float16: the weights (and the fused k_bias, which is concatenated with q_bias) are float16, the
    rope sin / cos stay the float32 values timm built; a float32 retry and the cast back keep them; the float16
    forward stays close to float32 (CPU)."""
    cfg = tiny_eva_config(qkv_fused=fused)
    ref = tiny_eva(cfg)
    state = {k: v.half() for k, v in ref.state_dict().items()}
    wrapped = vt.build_model("eva02", cfg, state, "cpu", torch.float16, size=56)
    m = wrapped.model
    assert not m.training and next(m.parameters()).dtype == torch.float16
    assert m.rope.pos_embed.dtype == torch.float32 and torch.equal(m.rope.pos_embed, ref.rope.pos_embed)
    if fused:
        assert m.blocks[0].attn.k_bias.dtype == torch.float16
    x = torch.randn(2, 3, 56, 56)
    with torch.inference_mode():
        y16 = wrapped(pixel_values=x.half()).pooler_output.float()
        y32 = ref.forward_head(ref.forward_features(x), pre_logits=True)
    assert float((y16 - y32).abs().max()) < 0.05
    wrapped.float()
    assert next(m.parameters()).dtype == torch.float32 and m.rope.pos_embed.dtype == torch.float32
    wrapped.to(dtype=torch.float16)
    assert next(m.parameters()).dtype == torch.float16 and torch.equal(m.rope.pos_embed, ref.rope.pos_embed)


@pytest.mark.parametrize("change, word", [
    ({"timm_version": "0.9.16"}, "is not the manifest's"),
    ({"create_kwargs": {"num_classes": 1000, "img_size": 56, "depth": 2}}, "num_classes 0"),
    ({"create_kwargs": {"num_classes": False, "img_size": 56, "depth": 2}}, "num_classes 0"),
    ({"create_kwargs": {"num_classes": 0, "img_size": 56, "depth": 2, "checkpoint_path": "x.pth"}}, "not allowed"),
    ({"create_kwargs": {"num_classes": 0, "img_size": 56, "depth": 2, "act_layer": {"x": 1}}}, "JSON scalar"),
    ({"model_name": "vit_large_patch14_clip_224"}, "starting with 'eva02_'"),
    ({"pretrained_cfg": {"mean": CLIP_MEAN}}, "keys outside the timm recipe"),
    ({"framework": "transformers"}, "framework 'timm'"),
    ({"feature_dim": 100}, "num_features 192 != feature_dim 100"),
    ({"create_kwargs": {"num_classes": 0, "img_size": 64, "depth": 2}}, "is not preproc.size 56"),
])
def test_eva02_recipe_rules(tmp_path, change, word):
    cfg = tiny_eva_config()
    model = tiny_eva(cfg)
    entry, _, _ = member(tmp_path, "e0", model, "eva02", cfg, PRE_E)
    if change.get("feature_dim") == 100:              # the head is built for that width: the build-time check speaks
        entry, _, _ = member(tmp_path, "e0", model, "eva02", dict(cfg, feature_dim=100), PRE_E)
    entry["vision_config"] = dict(cfg, **change)
    manifest(tmp_path, [entry])
    photos = T.make_photos(tmp_path / "p")
    terms, stats = run(tmp_path, photos)
    assert terms == {} and any(word in n for n in stats["notes"]), stats["notes"]


def test_eva02_is_v2_only_and_pooled_only(tmp_path):
    cfg = tiny_eva_config()
    entry, _, _ = member(tmp_path, "e0", tiny_eva(cfg), "eva02", cfg, PRE_E)
    photos = T.make_photos(tmp_path / "p")
    manifest(tmp_path, [entry], format="kw_cls_v1")
    terms, stats = run(tmp_path, photos)
    assert terms == {} and any("backbone" in n for n in stats["notes"])
    manifest(tmp_path, [dict(entry, feature="cls_mean")])
    terms, stats = run(tmp_path, photos)
    assert terms == {} and any("pooled only" in n for n in stats["notes"])


def test_eva02_int8_storage_stays_close(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "INT8_MIN_NUMEL", 64)
    cfg = tiny_eva_config(qkv_fused=False)                   # the large model's layout (q / k / v projections)
    model = tiny_eva(cfg)
    fp, _, _ = member(tmp_path / "f", "e0", model, "eva02", cfg, PRE_E)
    manifest(tmp_path / "f", [fp])
    q, _, _ = member(tmp_path / "q", "e0", model, "eva02", cfg, PRE_E, quant="int8")
    manifest(tmp_path / "q", [q])
    photos = T.make_photos(tmp_path / "p")
    a, _ = run(tmp_path / "f", photos)
    c, stats = run(tmp_path / "q", photos)
    assert stats["classifier"]["on"], stats["notes"]
    for name in ("a", "b"):
        assert np.max(np.abs(np.array(a[name]["classifier"]) - np.array(c[name]["classifier"]))) < 0.1
    state = vt._load_state(tmp_path / "q" / "cls" / "e0.safetensors")
    assert state["blocks.0.attn.q_proj.weight"].dtype == torch.float16          # restored from int8
    assert (tmp_path / "q" / "cls" / "e0.safetensors").stat().st_size < (tmp_path / "f" / "cls" / "e0.safetensors").stat().st_size
