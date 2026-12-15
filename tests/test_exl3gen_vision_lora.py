"""Vision LoRA of big/exl3gen.py (exl3_config / knobs exl3 "vision_lora"; an adapter folder's vision/ part as
tools/vision_lora27.py writes it) on the CPU stub of exllamav3, and tools/vision_lora27.py itself.

    .venv/bin/python -m pytest -p no:cacheprovider tests/test_exl3gen_vision_lora.py
"""
import json
import math
import subprocess

import numpy as np
import pytest
from safetensors.numpy import save_file

import exl3_harness as H
from test_exl3gen_stub import answer, build, kit_ok, proc, run_runner, stub  # noqa: F401 (fixtures)
from test_exl3gen_blend import (BLEND_T, CODES, EPS, SHIFT_G, SHIFT_M, SINGLE_T, blend_root, gen_with_knobs, logit,
                                write_adapter, z_of)
from big import knobs as kb

VSHIFT_G = [0.6, 0.0, -0.6, 0.3, 0.0, -0.3, 0.9, 0.0]
VSHIFT_M = [-0.8, 0.4, 0.0, 0.0, 0.5, 0.0, -0.4, 0.2]
VISION_KEYS = ("base_model.model.model.visual.blocks.0.attn.q_proj", "base_model.model.model.visual.merger.linear_fc1")


def write_vision(adapter, vshift, only=None, keys=VISION_KEYS):
    """adapter/vision/: a real safetensors header with converted vision keys (the runtime counts its modules) and the
    stub's shift."""
    d = adapter / "vision"
    d.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for key in keys:
        tensors[f"{key}.lora_A.weight"] = np.zeros((2, 4), dtype=np.float16)
        tensors[f"{key}.lora_B.weight"] = np.zeros((4, 2), dtype=np.float16)
    save_file(tensors, str(d / "adapter_model.safetensors"))
    (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 2, "bias": "none"}))
    spec = {"z_shift": vshift}
    if only is not None:
        spec["only"] = only
    (d / "stub_lora.json").write_text(json.dumps(spec))
    return d


def vision_root(tmp_path, name="root", flag=True, knobs=None, members=1, gen_vision=VSHIFT_G, m_vision=VSHIFT_M):
    root = blend_root(tmp_path, name=name, knobs=knobs, members=members)
    if flag:
        cfg = json.loads((root / "exl3_config.json").read_text())
        cfg["vision_lora"] = True
        (root / "exl3_config.json").write_text(json.dumps(cfg))
    if gen_vision is not None:
        write_vision(root / "adapter", gen_vision)
    if m_vision is not None:
        write_vision(root / "adapter_m", m_vision)
    return root


def test_off_is_byte_identical_with_vision_parts_shipped(stub, proc, tmp_path):
    """vision_lora off (the default): vision/ folders are ignored; the outputs equal 0cac5df's and a run without them."""
    stub.WORLD.scripts = H.scripts(6, z_of)
    photos = H.write_photos(tmp_path / "p", 6)
    old = tmp_path / "old_exl3gen.py"
    old.write_text(subprocess.run(["git", "show", "0cac5df:big/exl3gen.py"], capture_output=True, text=True,
                                  cwd=H.REPO, check=True).stdout)
    plain = blend_root(tmp_path, name="plain", knobs={})
    shipped = vision_root(tmp_path, name="shipped", flag=False, knobs={})
    digests = []
    for path, root in ((old, plain), (None, plain), (None, shipped), (old, shipped)):
        module = proc.start(1, path=path)
        gen = build(module, root)
        digests.append(H.outs_digest(answer(gen, photos)))
        assert not [e for e in stub.WORLD.events if e[0] == "vision_lora"]
    assert len(set(map(json.dumps, digests))) == 1


def test_the_generation_adapter_reads_photos_through_its_own_vision_part(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(4, z_of)
    root = vision_root(tmp_path, knobs={}, m_vision=None)
    module = proc.start(1)
    gen = build(module, root)
    assert gen.vision_lora is not None and module.STATS["vision_lora"]["gen_modules"] == 2
    outs = answer(gen, H.write_photos(tmp_path / "p", 4))
    for i, out in enumerate(outs):
        for k, code in enumerate(CODES):
            want = z_of(i)[k] + SHIFT_G[k] + VSHIFT_G[k]
            assert abs(logit(out.header_probs[code]) - want) <= EPS
    assert len([e for e in stub.WORLD.events if e[0] == "vision_lora"]) == 4


def test_knobs_exl3_turns_it_on(stub, proc, tmp_path):
    knobs = {"exl3": {"vision_lora": True}}
    assert kb.validate(knobs) == knobs
    with pytest.raises(kb.KnobError):
        kb.validate({"exl3": {"vision_lora": 1}})
    stub.WORLD.scripts = H.scripts(2, z_of)
    root = vision_root(tmp_path, flag=False, knobs=knobs, m_vision=None)
    module = proc.start(1)
    gen, _, notes = gen_with_knobs(module, root)
    assert notes == [] and gen.vision_lora is not None


def test_each_blend_member_reads_photos_through_its_own_tower(stub, proc, tmp_path):
    """The member's pass: its text LoRA and its vision part; the generation pass: the generation adapter's (here none,
    so the base tower). Every switch unloads the vision part with the text part."""
    stub.WORLD.scripts = H.scripts(4, z_of)
    root = vision_root(tmp_path, gen_vision=None)
    module = proc.start(1)
    gen, knobs, _ = gen_with_knobs(module, root)
    assert gen.blend["on"] and gen.vision_lora is None
    gen.prepare_run([("x", "y")] * 4, 1500.0)
    stub.WORLD.events.clear()
    outs = answer(gen, H.write_photos(tmp_path / "p", 4))
    for i, out in enumerate(outs):
        assert out.decision_mode == "blend"
        for k, code in enumerate(CODES):
            assert abs(out.ensemble_probs["m"][code] - (z_of(i)[k] + SHIFT_M[k] + VSHIFT_M[k])) <= EPS
            assert abs(out.ensemble_probs["gen"][code] - (z_of(i)[k] + SHIFT_G[k])) <= EPS
    loads = [e[1] for e in stub.WORLD.events if e[0] in ("lora_load", "lora_unload")]
    assert loads == ["adapter", "adapter_m", "vision", "adapter_m", "vision", "adapter"]
    assert len([e for e in stub.WORLD.events if e[0] == "vision_lora"]) == 4               # member pass only
    assert all(not m.lora_a_tensors for m in gen.vision.linears)


def test_a_vision_part_that_reaches_fewer_modules_is_a_failed_load(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(4, z_of)
    root = vision_root(tmp_path, m_vision=None)
    write_vision(root / "adapter", VSHIFT_G, only=1)                     # its file names 2 modules, 1 matches
    module = proc.start(1)
    gen = build(module, root)
    assert gen.vision_lora is None and "reached 1 of 2" in module.STATS["vision_lora"]["errors"][0]
    assert all(not m.lora_a_tensors for m in gen.vision.linears)
    outs = answer(gen, H.write_photos(tmp_path / "p", 4))              # the text part still runs, base tower
    for i, out in enumerate(outs):
        assert abs(logit(out.header_probs[CODES[0]]) - (z_of(i)[0] + SHIFT_G[0])) <= EPS
    # a member's partial vision part: the switch raises, the blend stops one way (member_failed)
    root2 = vision_root(tmp_path, name="r2", gen_vision=None)
    write_vision(root2 / "adapter_m", VSHIFT_M, only=1)
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, root2)
    gen.prepare_run([("x", "y")] * 4, 1500.0)
    outs = answer(gen, H.write_photos(tmp_path / "p2", 4))
    assert all(o.decision_mode == "single:member_failed" for o in outs)
    assert all(not m.lora_a_tensors for m in gen.vision.linears)


@pytest.mark.parametrize("keys, cfg, word", [
    (("base_model.model.model.visual.blocks.0.attn.qkv",), None, "not a converted vision Linear key"),
    (("base_model.model.model.visual.patch_embed.proj",), None, "not a converted vision Linear key"),
    (("base_model.model.model.language_model.layers.0.mlp.up_proj",), None, "not a converted vision Linear key"),
    (VISION_KEYS, {"use_dora": True}, "DoRA"),
    (VISION_KEYS, {"bias": "all"}, "trained bias"),
])
def test_a_malformed_vision_part_is_refused(stub, proc, tmp_path, keys, cfg, word):
    stub.WORLD.scripts = H.scripts(2, z_of)
    root = vision_root(tmp_path, gen_vision=None)
    d = write_vision(root / "adapter_m", VSHIFT_M, keys=keys)
    if cfg:
        base = json.loads((d / "adapter_config.json").read_text())
        (d / "adapter_config.json").write_text(json.dumps(dict(base, **cfg)))
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, root)
    assert not gen.blend["on"] and gen.blend["why"] == "setup"
    assert word in json.dumps(module.STATS["blend"]["stopped"], ensure_ascii=False) or word in " ".join(gen.notes)


# ----------------------------------------------------------------------------------------------
# tools/vision_lora27.py

def _peft(folder, r=2, extra=None, text=True, vis=True, cfg=None):
    import torch
    from safetensors.torch import save_file as save
    folder.mkdir(parents=True)
    g = torch.Generator().manual_seed(1)
    t = {}
    if text:
        for i in range(2):
            p = f"base_model.model.model.language_model.layers.{i}.mlp.up_proj"
            t[p + ".lora_A.weight"] = torch.randn(r, 6, generator=g)
            t[p + ".lora_B.weight"] = torch.randn(5, r, generator=g)
    if vis:
        q = "base_model.model.model.visual.blocks.0.attn.qkv"
        t[q + ".lora_A.weight"] = torch.randn(r, 4, generator=g)
        t[q + ".lora_B.weight"] = torch.randn(12, r, generator=g)
        m = "base_model.model.model.visual.merger.linear_fc1"
        t[m + ".lora_A.weight"] = torch.randn(r, 4, generator=g)
        t[m + ".lora_B.weight"] = torch.randn(3, r, generator=g)
    t.update(extra or {})
    save({k: v.bfloat16() for k, v in t.items()}, str(folder / "adapter_model.safetensors"))
    (folder / "adapter_config.json").write_text(json.dumps(dict({"peft_type": "LORA", "r": r, "lora_alpha": 4,
                                                                 "bias": "none", "target_modules": "clsvis-regex"},
                                                                **(cfg or {}))))
    return t


def test_converter_splits_qkv_and_keeps_the_generation_adapters_target_string(tmp_path):
    import torch
    from safetensors.torch import load_file
    from tools import vision_lora27 as vl
    src = _peft(tmp_path / "clsvis")
    ref = tmp_path / "gen"
    _peft(ref, vis=False, cfg={"target_modules": "gen-regex"})
    report = vl.convert(tmp_path / "clsvis", tmp_path / "out", text_config_from=ref)
    assert report["text_modules"] == 2 and report["vision_modules"] == 4 and report["vision_tensors"] == 8
    text_cfg = json.loads((tmp_path / "out" / "adapter_config.json").read_text())
    assert text_cfg["target_modules"] == "gen-regex" and text_cfg["r"] == 2
    vis = load_file(str(tmp_path / "out" / "vision" / "adapter_model.safetensors"))
    q = "base_model.model.model.visual.blocks.0.attn."
    a, b = src[q + "qkv.lora_A.weight"].bfloat16().float(), src[q + "qkv.lora_B.weight"].bfloat16().float()
    x = torch.randn(3, 4)
    fused = x @ a.T @ b.T                                        # [3, 12] = q | k | v
    for j, name in enumerate(("q_proj", "k_proj", "v_proj")):
        part = x @ vis[f"{q}{name}.lora_A.weight"].float().T @ vis[f"{q}{name}.lora_B.weight"].float().T
        assert torch.allclose(part, fused[:, 4 * j:4 * (j + 1)])
    assert not any(".qkv." in k for k in vis) and all(".visual." in k for k in vis)
    assert not any(".visual." in k for k in load_file(str(tmp_path / "out" / "adapter_model.safetensors")))
    from big.exl3gen import _vision_problem, _vision_modules
    assert _vision_problem(tmp_path / "out") is None and _vision_modules(tmp_path / "out" / "vision") == 4


@pytest.mark.parametrize("extra, cfg, word", [
    ({"base_model.model.model.visual.patch_embed.proj.lora_A.weight": __import__("torch").zeros(2, 3),
      "base_model.model.model.visual.patch_embed.proj.lora_B.weight": __import__("torch").zeros(3, 2)}, None, "patch_embed"),
    (None, {"use_dora": True}, "DoRA"),
    (None, {"rank_pattern": {"x": 4}}, "rank_pattern"),
    (None, {"modules_to_save": ["lm_head"]}, "modules_to_save"),
    (None, {"bias": "lora_only"}, "bias"),
    ({"base_model.model.model.visual.blocks.0.attn.qkv.lora_magnitude_vector": __import__("torch").zeros(12)}, None, "DoRA"),
])
def test_converter_refusals_write_nothing(tmp_path, extra, cfg, word):
    from tools import vision_lora27 as vl
    _peft(tmp_path / "a", extra=extra, cfg=cfg)
    _peft(tmp_path / "gen", vis=False)
    with pytest.raises(vl.VisionLoraError, match=word):
        vl.convert(tmp_path / "a", tmp_path / "out", text_config_from=tmp_path / "gen")
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.partial").exists()


def test_converter_needs_matching_text_modules_and_fp16_range(tmp_path):
    import torch
    from tools import vision_lora27 as vl
    _peft(tmp_path / "a")
    _peft(tmp_path / "gen", vis=False, text=False,
          extra={"base_model.model.model.language_model.layers.9.mlp.up_proj.lora_A.weight": torch.zeros(2, 6),
                 "base_model.model.model.language_model.layers.9.mlp.up_proj.lora_B.weight": torch.zeros(5, 2)})
    with pytest.raises(vl.VisionLoraError, match="not the reference adapter's modules"):
        vl.convert(tmp_path / "a", tmp_path / "out", text_config_from=tmp_path / "gen")
    big = "base_model.model.model.visual.merger.linear_fc2"
    _peft(tmp_path / "b", text=False, extra={big + ".lora_A.weight": torch.zeros(2, 4),
                                            big + ".lora_B.weight": torch.full((3, 2), 40000.0)})
    with pytest.raises(vl.VisionLoraError, match="fp16"):
        vl.convert(tmp_path / "b", tmp_path / "out2")                 # 40000 x alpha/r 2 > 65504
    report = vl.convert(tmp_path / "a", tmp_path / "out3", text_config_from=tmp_path / "a")
    assert report["vision_modules"] == 4
    vis_only = tmp_path / "c"
    _peft(vis_only, text=False)
    assert vl.convert(vis_only, tmp_path / "out4")["text_modules"] == 0
    assert not (tmp_path / "out4" / "adapter_model.safetensors").exists()
    assert math.isfinite(report["max_abs_scaled"])


# ----------------------------------------------------------------------------------------------
# Review fixes (12/03)

def test_a_refused_generation_vision_part_is_not_retried_at_switches(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(4, z_of)
    root = vision_root(tmp_path)
    write_vision(root / "adapter", VSHIFT_G, only=1)                     # refused at start (1 of 2 modules)
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, root)
    assert gen.vision_lora is None and "gen" in gen.vision_skip
    gen.prepare_run([("x", "y")] * 4, 1500.0)
    stub.WORLD.events.clear()
    outs = answer(gen, H.write_photos(tmp_path / "p", 4))
    assert all(o.decision_mode == "blend" and o.error == "" for o in outs)
    loads = [e[1] for e in stub.WORLD.events if e[0] == "lora_load"]
    assert loads == ["adapter_m", "vision", "adapter"]                    # gen's text part only, no vision retry
    for i, out in enumerate(outs):
        assert abs(out.ensemble_probs["gen"][CODES[0]] - (z_of(i)[0] + SHIFT_G[0])) <= EPS


def test_a_vision_folder_without_config_or_with_one_half_is_a_problem(stub, proc, tmp_path):
    from big.exl3gen import _vision_problem
    stub.WORLD.scripts = H.scripts(2, z_of)
    root = vision_root(tmp_path, gen_vision=None)
    (root / "adapter_m" / "vision" / "adapter_config.json").unlink()
    assert "unreadable" in _vision_problem(root / "adapter_m")
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, root)
    assert not gen.blend["on"] and "vision/ unreadable" in json.dumps(module.STATS["blend"]["stopped"])
    d = write_vision(tmp_path / "one", VSHIFT_M)
    tensors = {f"{VISION_KEYS[0]}.lora_A.weight": np.zeros((2, 4), np.float16),
               f"{VISION_KEYS[0]}.lora_B.weight": np.zeros((4, 2), np.float16),
               f"{VISION_KEYS[1]}.lora_A.weight": np.zeros((2, 4), np.float16)}
    save_file(tensors, str(d / "adapter_model.safetensors"))
    assert "lacks lora_A or lora_B" in _vision_problem(tmp_path / "one")


def test_converter_refuses_nan_and_a_raw_b_fp16_cannot_hold(tmp_path):
    import torch
    from tools import vision_lora27 as vl
    m = "base_model.model.model.visual.merger.linear_fc2"
    _peft(tmp_path / "n", text=False, extra={m + ".lora_A.weight": torch.zeros(2, 4),
                                            m + ".lora_B.weight": torch.tensor([[float("nan"), 0.0]] * 3)})
    with pytest.raises(vl.VisionLoraError, match="NaN or inf"):
        vl.convert(tmp_path / "n", tmp_path / "o1")
    _peft(tmp_path / "big", text=False, cfg={"r": 2, "lora_alpha": 1},          # scale 0.5: 80000 x 0.5 fits, 80000 not
          extra={m + ".lora_A.weight": torch.zeros(2, 4), m + ".lora_B.weight": torch.full((3, 2), 80000.0)})
    with pytest.raises(vl.VisionLoraError, match="fp16"):
        vl.convert(tmp_path / "big", tmp_path / "o2")
