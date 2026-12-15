"""tools/build_cls_manifest.py (CPU only): session C's classifier outputs -> cls/ + kw_cls_v1, checked by the runtime's
ClassifierTerm, and the reference comparison through big/vision_terms27.compute_terms.

    .venv/bin/python -m pytest -p no:cacheprovider tests/test_build_cls_manifest.py
"""
import json
import math
import shutil

import pytest
import torch
from safetensors.torch import save_file

import test_vision_terms27 as T
from kw.rt.codes import MAJOR_CODES
from tools import build_cls_manifest as b

vt = T.vt


def session_c_model(folder, model, kind, size, seed=0, **over):
    """A folder shaped as tools/train_img_clf.py --fold all writes it (backbone bf16 without prefix, head fp32)."""
    folder.mkdir(parents=True)
    with torch.no_grad():                                   # the reference model sees the bf16 numbers the file holds
        for p in model.parameters():
            p.copy_(p.bfloat16().float())
    save_file({k: v.detach().bfloat16().contiguous() for k, v in model.state_dict().items()}, str(folder / "backbone.safetensors"))
    gen = torch.Generator().manual_seed(seed)
    hidden = model.config.hidden_size
    w, bias = torch.randn(8, hidden, generator=gen) * 0.3, torch.randn(8, generator=gen)
    save_file({"weight": w, "bias": bias}, str(folder / "head.safetensors"))
    siglip = kind == "siglip"
    config = {"format": "kw_img_clf_v1", "model": "siglip2" if siglip else "dinov2",
              "backbone": {"repo": "google/siglip2-so400m-patch16-512" if siglip else "facebook/dinov2-with-registers-large",
                           "revision": "ceea1cba" if siglip else "e4c89a4e", "revision_verified": True,
                           "model_class": "SiglipVisionModel" if siglip else "Dinov2WithRegistersModel",
                           "config_class": "x", "config": dict(T.TINY_SIGLIP if siglip else T.TINY_DINO),
                           "output": "pooler_output", "weights_dtype": "bfloat16"},
              "preprocess": {"size": [size, size], "mean": [0.5] * 3 if siglip else T.IMAGENET_MEAN,
                             "std": [0.5] * 3 if siglip else T.IMAGENET_STD, "rescale_factor": 1 / 255,
                             "resample": 2 if siglip else 3, "processor": "x", "aspect": "stretched", "crop": "none"},
              "codes": list(MAJOR_CODES), "head": {"in_features": hidden, "out_features": 8, "dropout": 0.1, "dtype": "float32"},
              "train": {"fold": "all", "rows": 10, "external_rows": 0, "steps": 5, "stopped_early": False}}
    for key, value in over.items():
        section, _, leaf = key.partition("__")
        if leaf:
            config[section][leaf] = value
        else:
            config[section] = value
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return w.double().numpy(), bias.double().numpy()


@pytest.fixture
def two_models(tmp_path):
    sig, dino = T.tiny_siglip(seed=4), T.tiny_dino()
    ws = session_c_model(tmp_path / "s", sig, "siglip", 32, seed=2)
    wd = session_c_model(tmp_path / "d", dino, "dinov2_reg", 42, seed=3)
    photos = T.make_photos(tmp_path / "photos")
    images = tmp_path / "images"
    images.mkdir()
    for name in ("a", "b", "g"):
        shutil.copyfile(photos[name], images / f"{name}{photos[name].suffix}")
    refs = {"s0": (sig, T.siglip_processor(32), ws), "d0": (dino, T.bit_processor(42), wd)}
    return tmp_path, refs, images


def reference_file(path, model, processor, head, images, shift=0.0):
    w, bias = head
    rows = []
    for p in sorted(images.iterdir()):
        z = T.ref_features(model, processor, p, "pooled") @ w.T + bias
        z[0] += shift
        rows.append({"image_id": p.stem, "probs": [1 / (1 + math.exp(-v)) for v in z]})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_build_writes_what_the_runtime_reads_and_matches_the_training_side(two_models):
    root, refs, images = two_models
    manifest = b.build(root / "sub", [("s0", root / "s"), ("d0", root / "d")])
    assert [m["name"] for m in manifest["members"]] == ["s0", "d0"]
    assert manifest["members"][0]["preproc"] == {"size": 32, "resample": "bilinear", "mean": [0.5] * 3, "std": [0.5] * 3,
                                                 "aspect": "stretched"}
    assert manifest["members"][1]["backbone"] == "dinov2_reg" and manifest["members"][1]["preproc"]["resample"] == "bicubic"
    assert all(m["feature"] == "pooled" for m in manifest["members"])
    vt.ClassifierTerm({"manifest": "cls/manifest.json"}, root / "sub")       # the runtime's own checks
    for name, (model, processor, head) in refs.items():
        ref = b.read_reference(reference_file(root / f"{name}.jsonl", model, processor, head, images))
        report = b.compare(root / "sub", manifest, name, ref, images, 8, 0.05)
        assert report["ok"] and report["photos"] == 3 and report["max_dlogit"] < 1e-3, report
        bad = b.read_reference(reference_file(root / f"{name}_bad.jsonl", model, processor, head, images, shift=0.5))
        assert not b.compare(root / "sub", manifest, name, bad, images, 8, 0.05)["ok"]


@pytest.mark.parametrize("over, word", [
    ({"codes": list(reversed(MAJOR_CODES))}, "codes"),
    ({"preprocess__crop": "center"}, "crop none"),
    ({"preprocess__rescale_factor": 1.0}, "rescale"),
    ({"preprocess__size": [32, 30]}, r"\[S, S\]"),
    ({"preprocess__size": [48, 48]}, "image_size"),
    ({"preprocess__resample": 1}, "resample"),
    ({"backbone__model_class": "CLIPVisionModel"}, "model_class"),
    ({"backbone__output": "last_hidden_state"}, "pooler_output"),
])
def test_refusals_write_nothing(tmp_path, over, word):
    session_c_model(tmp_path / "s", T.tiny_siglip(seed=4), "siglip", 32, **over)
    with pytest.raises(b.BuildError, match=word):
        b.build(tmp_path / "sub", [("s0", tmp_path / "s")])
    assert not (tmp_path / "sub" / "cls").exists()


def test_head_shape_and_names_are_checked(tmp_path):
    session_c_model(tmp_path / "s", T.tiny_siglip(seed=4), "siglip", 32)
    save_file({"weight": torch.zeros(7, 32), "bias": torch.zeros(7)}, str(tmp_path / "s" / "head.safetensors"))
    with pytest.raises(b.BuildError, match="head shapes"):
        b.build(tmp_path / "sub", [("s0", tmp_path / "s")])
    with pytest.raises(b.BuildError, match="member name"):
        b.build(tmp_path / "sub", [("S-0", tmp_path / "s")])
    with pytest.raises(b.BuildError, match="one --member per name"):
        b.build(tmp_path / "sub", [("s0", tmp_path / "s"), ("s0", tmp_path / "s")])


def test_command_line(two_models, capsys):
    root, refs, images = two_models
    model, processor, head = refs["s0"]
    ref = reference_file(root / "s0.jsonl", model, processor, head, images)
    assert b.main(["--root", str(root / "sub"), "--member", f"s0={root / 's'}", "--images", str(images),
                   "--reference", f"s0={ref}"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["compare"][0]["ok"] and out["members"][0]["sha256"] == vt.sha256_file(root / "sub" / "cls" / "s0.safetensors")
    assert b.main(["--root", str(root / "sub"), "--member", f"s0={root / 's'}"]) == 1          # cls/ not empty


def test_saturated_and_logit_references_and_nothing_written_on_failure(two_models, capsys):
    root, refs, images = two_models
    model, processor, head = refs["s0"]
    w, bias = head
    big_bias = bias.copy()
    big_bias[0] = 40.0                                                 # fall_height: sigmoid rounds to 1.0 in float32
    from safetensors.torch import save_file as save
    save({"weight": torch.from_numpy(w).float(), "bias": torch.from_numpy(big_bias).float()}, str(root / "s" / "head.safetensors"))
    rows_p, rows_z = [], []
    for p in sorted(images.iterdir()):
        z = T.ref_features(model, processor, p, "pooled") @ w.T + big_bias
        rows_p.append({"image_id": p.stem, "probs": [float(torch.sigmoid(torch.tensor(v, dtype=torch.float32))) for v in z]})
        rows_z.append({"image_id": p.stem, "logits": [float(v) for v in z]})
    assert rows_p[0]["probs"][0] == 1.0
    ref_p, ref_z = root / "p.jsonl", root / "z.jsonl"
    ref_p.write_text("".join(json.dumps(r) + "\n" for r in rows_p))
    ref_z.write_text("".join(json.dumps(r) + "\n" for r in rows_z))
    for i, ref in enumerate((ref_p, ref_z)):
        out = root / f"ok{i}"
        assert b.main(["--root", str(out), "--member", f"s0={root / 's'}", "--images", str(images), "--reference", f"s0={ref}"]) == 0
        assert (out / "cls" / "manifest.json").is_file() and not (out / ".cls_stage").exists()
    capsys.readouterr()
    bad = root / "bad.jsonl"
    bad.write_text("".join(json.dumps(dict(r, logits=[v + 0.5 for v in r["logits"]])) + "\n" for r in rows_z))
    assert b.main(["--root", str(root / "no"), "--member", f"s0={root / 's'}", "--images", str(images), "--reference", f"s0={bad}"]) == 1
    assert not (root / "no" / "cls").exists() and not (root / "no" / ".cls_stage").exists()
    assert "nothing written" in capsys.readouterr().out
    assert b.main(["--root", str(root / "no2"), "--member", f"s0={root / 's'}", "--images", str(images),
                   "--reference", f"s0={root / 'missing.jsonl'}"]) == 1
    assert not (root / "no2" / "cls").exists()


# ----------------------------------------------------------------------------------------------
# kw_cls_v2 output (12/03): ConvNeXt V1, a 9th none head, TTA, int8

def _convnext_session_c(folder, none=False, seed=5):
    """A ConvNeXt V1 model folder as session C's trainer writes it (train_img_clf.py save_model, 017aa43): codes = the
    8 MAJOR_CODES, head.safetensors weight / bias and, with the no-hazard head, none.weight / none.bias, config head.none."""
    import test_vision_terms27_v2 as V
    model = V.tiny_convnext(seed)
    folder.mkdir(parents=True)
    save_file({k: v.detach().bfloat16().contiguous() for k, v in model.state_dict().items()}, str(folder / "backbone.safetensors"))
    g = torch.Generator().manual_seed(seed)
    w, bias = torch.randn(8, 16, generator=g) * 0.3, torch.randn(8, generator=g)
    head = {"weight": w, "bias": bias}
    head_meta = {"in_features": 16, "out_features": 8, "dtype": "float32"}
    if none:
        head.update({"none.weight": torch.randn(1, 16, generator=g) * 0.3, "none.bias": torch.randn(1, generator=g)})
        head_meta["none"] = {"keys": ["none.weight", "none.bias"], "shape": [1, 16]}
    save_file(head, str(folder / "head.safetensors"))
    (folder / "config.json").write_text(json.dumps({
        "format": "x", "model": "convnext",
        "backbone": {"repo": "facebook/convnext-large-224-22k-1k", "revision": "r", "model_class": "ConvNextModel",
                     "config": dict(V.TINY_CONVNEXT), "output": "pooler_output", "weights_dtype": "bfloat16"},
        "preprocess": {"size": [32, 32], "mean": T.IMAGENET_MEAN, "std": T.IMAGENET_STD, "rescale_factor": 1 / 255,
                       "resample": 3, "processor": "x", "aspect": "stretched", "crop": "none"},
        "codes": list(MAJOR_CODES), "head": head_meta}), encoding="utf-8")
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.bfloat16().float())
    W = torch.cat([w, head["none.weight"]]) if none else w
    B = torch.cat([bias, head["none.bias"]]) if none else bias
    return model, (W.double().numpy(), B.double().numpy())


def _trainer_reference(path, model, head, images, shift=0.0):
    """reference_probs.jsonl as the trainer writes it: probs (plain view), p_none, probs_tta, logits_tta, p_none_tta."""
    import test_vision_terms27_v2 as V
    sig = lambda v: 1 / (1 + math.exp(-v))
    rows = []
    for p in sorted(images.iterdir()):
        z = V.direct(model, p, V.PRE_C) @ head[0].T + head[1]
        zf = V.direct(model, p, V.PRE_C, flip=True) @ head[0].T + head[1]
        zt = (z + zf) / 2
        zt[0] += shift
        row = {"image_id": p.stem, "probs": [sig(v) for v in z[:8]], "probs_tta": [sig(v) for v in zt[:8]],
               "logits_tta": [float(v) for v in zt[:8]]}
        if len(z) == 9:
            row.update(p_none=sig(z[8]), p_none_tta=sig(zt[8]))
        rows.append(row)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_v2_manifest_with_convnext_none_head_tta_and_int8(tmp_path, monkeypatch, capsys):
    model, head = _convnext_session_c(tmp_path / "c", none=True)
    images = tmp_path / "images"
    images.mkdir()
    photos = T.make_photos(tmp_path / "photos")
    for name in ("a", "b"):
        shutil.copyfile(photos[name], images / f"{name}{photos[name].suffix}")
    ref = _trainer_reference(tmp_path / "ref.jsonl", model, head, images)
    assert b.main(["--root", str(tmp_path / "fp"), "--member", f"c0={tmp_path / 'c'}", "--tta", "hflip",
                   "--images", str(images), "--reference", f"c0={ref}"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["view"] for r in out["compare"]] == ["id", "hflip"]                  # auto: both views the file has
    assert all(r["ok"] and r["none_checked"] == 2 and r["max_dlogit"] < 1e-3 for r in out["compare"]), out["compare"]
    m = json.loads((tmp_path / "fp" / "cls" / "manifest.json").read_text())
    assert m["format"] == "kw_cls_v2" and m["none_head"] is True and m["tta"] == ["id", "hflip"]
    assert m["members"][0]["backbone"] == "convnext" and m["members"][0]["quant"] == "fp16"
    bad = _trainer_reference(tmp_path / "bad.jsonl", model, head, images, shift=0.5)   # only the hflip view is off
    assert b.main(["--root", str(tmp_path / "no"), "--member", f"c0={tmp_path / 'c'}", "--tta", "hflip",
                   "--images", str(images), "--reference", f"c0={bad}"]) == 1
    assert not (tmp_path / "no" / "cls").exists()
    monkeypatch.setattr(b, "INT8_MIN_NUMEL", 64)
    assert b.main(["--root", str(tmp_path / "q"), "--member", f"c0={tmp_path / 'c'}", "--int8", "--max-dlogit", "0.5",
                   "--images", str(images), "--reference", f"c0={ref}"]) == 0
    mq = json.loads((tmp_path / "q" / "cls" / "manifest.json").read_text())
    assert mq["members"][0]["quant"] == "int8"
    assert (tmp_path / "q" / "cls" / "c0.safetensors").stat().st_size < (tmp_path / "fp" / "cls" / "c0.safetensors").stat().st_size
    vt.ClassifierTerm({"manifest": "cls/manifest.json"}, tmp_path / "q")


def test_members_must_share_the_head_size(tmp_path):
    _convnext_session_c(tmp_path / "c8", none=False)
    _convnext_session_c(tmp_path / "c9", none=True)
    with pytest.raises(b.BuildError, match="same head"):
        b.build(tmp_path / "sub", [("a8", tmp_path / "c8"), ("a9", tmp_path / "c9")])
    assert not (tmp_path / "sub" / "cls").exists()


def test_none_keys_must_match_the_config(tmp_path):
    _convnext_session_c(tmp_path / "c", none=True)
    cfg = json.loads((tmp_path / "c" / "config.json").read_text())
    del cfg["head"]["none"]
    (tmp_path / "c" / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(b.BuildError, match="head.none"):
        b.build(tmp_path / "sub", [("c0", tmp_path / "c")])


# ----------------------------------------------------------------------------------------------
# EVA-02 through timm (12/03, session C 096ab49: framework "timm" in config.json)

def _eva_session_c(folder, none=True, seed=7, **backbone_over):
    """An EVA-02 model folder as train_img_clf.py save_model / backbone_meta write it for --model eva02: the timm state
    dict as is in bf16, framework timm, timm_version, timm_model_name, timm_create_kwargs, pretrained_cfg, output,
    feature_dim (no model_class or config)."""
    import test_vision_terms27_v2 as V
    cfg = V.tiny_eva_config()
    model = V.tiny_eva(cfg, seed)
    folder.mkdir(parents=True)
    save_file({k: v.detach().bfloat16().contiguous() for k, v in model.state_dict().items()}, str(folder / "backbone.safetensors"))
    g = torch.Generator().manual_seed(seed)
    w, bias = torch.randn(8, 192, generator=g) * 0.3, torch.randn(8, generator=g)
    head = {"weight": w, "bias": bias}
    head_meta = {"in_features": 192, "out_features": 8, "dtype": "float32"}
    if none:
        head.update({"none.weight": torch.randn(1, 192, generator=g) * 0.3, "none.bias": torch.randn(1, generator=g)})
        head_meta["none"] = {"keys": ["none.weight", "none.bias"], "shape": [1, 192]}
    save_file(head, str(folder / "head.safetensors"))
    backbone = {"repo": "timm/eva02_tiny_patch14_224.mim_in22k", "revision": "r", "revision_verified": True, "license": "mit",
                "weights_dtype": "bfloat16", "feature_dim": 192, "framework": "timm", "timm_version": cfg["timm_version"],
                "timm_model_name": cfg["model_name"], "timm_create_kwargs": cfg["create_kwargs"],
                "pretrained_cfg": {"mean": V.CLIP_MEAN, "std": V.CLIP_STD, "interpolation": "bicubic", "input_size": [3, 56, 56]},
                "output": "forward_head(forward_features(x), pre_logits=True)"}
    backbone.update(backbone_over)
    (folder / "config.json").write_text(json.dumps({
        "format": "kw-img-clf-v1", "model": "eva02", "backbone": backbone,
        "preprocess": {"size": [56, 56], "mean": V.CLIP_MEAN, "std": V.CLIP_STD, "rescale_factor": 1 / 255,
                       "resample": 3, "processor": "timm pretrained_cfg", "aspect": "stretched", "crop": "none"},
        "codes": list(MAJOR_CODES), "head": head_meta}), encoding="utf-8")
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.bfloat16().float())
    W = torch.cat([w, head["none.weight"]]) if none else w
    B = torch.cat([bias, head["none.bias"]]) if none else bias
    return model, (W.double().numpy(), B.double().numpy())


def _eva_reference(path, model, head, images):
    import test_vision_terms27_v2 as V
    sig = lambda v: 1 / (1 + math.exp(-v))
    rows = []
    for p in sorted(images.iterdir()):
        z = V.direct_eva(model, p, V.PRE_E) @ head[0].T + head[1]
        zt = (z + V.direct_eva(model, p, V.PRE_E, flip=True) @ head[0].T + head[1]) / 2
        rows.append({"image_id": p.stem, "probs": [sig(v) for v in z[:8]], "p_none": sig(z[8]),
                     "probs_tta": [sig(v) for v in zt[:8]], "logits_tta": [float(v) for v in zt[:8]], "p_none_tta": sig(zt[8])})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_eva02_session_c_output_builds_and_matches_its_reference(tmp_path, capsys):
    model, head = _eva_session_c(tmp_path / "e")
    images = tmp_path / "images"
    images.mkdir()
    photos = T.make_photos(tmp_path / "photos")
    for name in ("a", "b"):
        shutil.copyfile(photos[name], images / f"{name}{photos[name].suffix}")
    ref = _eva_reference(tmp_path / "ref.jsonl", model, head, images)
    assert b.main(["--root", str(tmp_path / "sub"), "--member", f"e0={tmp_path / 'e'}", "--tta", "hflip",
                   "--images", str(images), "--reference", f"e0={ref}"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["view"] for r in out["compare"]] == ["id", "hflip"]
    assert all(r["ok"] and r["none_checked"] == 2 and r["max_dlogit"] < 1e-3 for r in out["compare"]), out["compare"]
    m = json.loads((tmp_path / "sub" / "cls" / "manifest.json").read_text())
    e = m["members"][0]
    assert e["backbone"] == "eva02" and e["feature"] == "pooled" and m["none_head"] is True
    assert e["vision_config"] == {"framework": "timm", "model_name": "eva02_tiny_patch14_224",
                                  "timm_version": json.loads((tmp_path / "e" / "config.json").read_text())["backbone"]["timm_version"],
                                  "create_kwargs": {"num_classes": 0, "img_size": 56, "depth": 2}, "feature_dim": 192}
    assert e["preproc"] == {"size": 56, "resample": "bicubic", "mean": e["preproc"]["mean"], "std": e["preproc"]["std"],
                            "aspect": "stretched"}


@pytest.mark.parametrize("over, word", [
    ({"output": "pooler_output"}, "forward_head"),
    ({"framework": "jax"}, "transformers or timm"),
    ({"timm_create_kwargs": {"num_classes": 1000}}, "num_classes 0"),
    ({"timm_model_name": "vit_base_patch16_224"}, "eva02_"),
    ({"feature_dim": 1024}, "head shapes"),
])
def test_eva02_session_c_refusals(tmp_path, over, word):
    _eva_session_c(tmp_path / "e", **over)
    with pytest.raises(b.BuildError, match=word):
        b.build(tmp_path / "sub", [("e0", tmp_path / "e")])
    assert not (tmp_path / "sub" / "cls").exists()


def test_eva02_and_convnext_mix_in_one_manifest(tmp_path):
    _eva_session_c(tmp_path / "e")
    _convnext_session_c(tmp_path / "c", none=True)
    m = b.build(tmp_path / "sub", [("c0", tmp_path / "c"), ("e0", tmp_path / "e")], tta=("id", "hflip"))
    assert [x["backbone"] for x in m["members"]] == ["convnext", "eva02"]
    photos = T.make_photos(tmp_path / "p")
    terms, stats = vt.compute_terms([(n, str(photos[n])) for n in ("a", "b")], {"classifier": {"manifest": "cls/manifest.json"}},
                                    tmp_path / "sub", device="cpu", dtype="float32")
    assert stats["classifier"]["on"] and len(terms["a"]["classifier"]) == 8 and "classifier_none" in terms["a"], stats["notes"]
