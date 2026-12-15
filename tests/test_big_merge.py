"""big/merge_adapter27.py on tiny CPU checkpoints: the merge equals PEFT's own merge_and_unload, everything that is not
a LoRA target is copied byte for byte, and adapters the formula does not cover are refused."""
import json
import os
import sys
import tarfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
from safetensors.torch import load_file, save_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from big import merge_adapter27 as m  # noqa: E402

TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_a)|mlp\.down_proj)"


class Tiny(torch.nn.Module):
    """Module paths shaped like Qwen3_5ForConditionalGeneration's (model.language_model.layers.N...)."""

    def __init__(self):
        super().__init__()
        lm = torch.nn.Module()
        lm.layers = torch.nn.ModuleList()
        for i in range(2):
            layer = torch.nn.Module()
            if i == 0:
                layer.linear_attn = torch.nn.Module()
                layer.linear_attn.in_proj_qkv = torch.nn.Linear(8, 12, bias=False)
                layer.linear_attn.in_proj_a = torch.nn.Linear(8, 3, bias=False)
            else:
                layer.self_attn = torch.nn.Module()
                layer.self_attn.q_proj = torch.nn.Linear(8, 16, bias=False)
                layer.self_attn.o_proj = torch.nn.Linear(8, 8, bias=False)
            layer.mlp = torch.nn.Module()
            layer.mlp.down_proj = torch.nn.Linear(20, 8, bias=False)
            layer.input_layernorm = torch.nn.LayerNorm(8)
            lm.layers.append(layer)
        self.model = torch.nn.Module()
        self.model.language_model = lm
        self.model.visual = torch.nn.Module()
        self.model.visual.proj = torch.nn.Linear(8, 8)
        self.lm_head = torch.nn.Linear(8, 30, bias=False)

    def forward(self, x):  # not used
        return x


def make_case(tmp_path, base_dtype=torch.float32, r=4, alpha=8, seed=0, lora_scale=0.1):
    """(base folder with two shards + index + side files, adapter folder, PEFT-merged state dict in float32)."""
    torch.manual_seed(seed)
    model = Tiny()
    base_sd = {k: v.detach().clone().to(base_dtype) for k, v in model.state_dict().items()}
    with torch.no_grad():
        for k, v in model.state_dict().items():
            v.copy_(base_sd[k].to(v.dtype))
    base = tmp_path / "base"
    base.mkdir()
    keys = sorted(base_sd)
    vis = [k for k in keys if k.startswith("model.visual")]
    rest = [k for k in keys if k not in vis]
    shards = {"model-00001-of-00002.safetensors": rest, "model-00002-of-00002.safetensors": vis}
    for name, ks in shards.items():
        save_file({k: base_sd[k].contiguous() for k in ks}, str(base / name), metadata={"format": "pt"})
    index = {"metadata": {"total_size": sum(v.numel() * v.element_size() for v in base_sd.values())},
             "weight_map": {k: n for n, ks in shards.items() for k in ks}}
    (base / "model.safetensors.index.json").write_text(json.dumps(index))
    (base / "config.json").write_text('{"model_type": "tiny"}')
    (base / "chat_template.jinja").write_text("{{ messages }}")

    cfg = peft.LoraConfig(r=r, lora_alpha=alpha, target_modules=TARGETS, lora_dropout=0.0)
    pm = peft.get_peft_model(model, cfg)
    with torch.no_grad():
        for name, p in pm.named_parameters():
            if "lora_" in name:
                p.copy_(torch.randn_like(p) * lora_scale)
    adapter = tmp_path / "adapter"
    pm.save_pretrained(str(adapter))
    merged = {k: v.detach().float().clone() for k, v in pm.merge_and_unload().state_dict().items()}
    return base, adapter, base_sd, merged


def test_fp32_merge_equals_peft_merge_and_copies_the_rest(tmp_path):
    base, adapter, base_sd, peft_merged = make_case(tmp_path)
    plan = m.plan_merge(base, adapter, "fp32")
    assert plan["modules"] == 6 and plan["scale"] == 2.0
    assert plan["shards_changed"] == ["model-00001-of-00002.safetensors"]
    assert plan["shards_unchanged"] == ["model-00002-of-00002.safetensors"]
    out = tmp_path / "out"
    stats, files = m.run_merge(plan, out, log=lambda _: None)
    got = {}
    for f in out.glob("*.safetensors"):
        got.update(load_file(str(f)))
    assert set(got) == set(base_sd)
    for k, v in got.items():
        if k + "" in plan["_targets"]:
            assert torch.allclose(v, peft_merged[k], atol=1e-6, rtol=0), k
            assert not torch.equal(v, base_sd[k])
        else:
            assert torch.equal(v, base_sd[k]), k
    assert (out / "model-00002-of-00002.safetensors").read_bytes() == (base / "model-00002-of-00002.safetensors").read_bytes()
    assert (out / "config.json").read_text() == '{"model_type": "tiny"}'
    assert (out / "chat_template.jinja").exists()
    idx = json.loads((out / "model.safetensors.index.json").read_text())
    assert idx["weight_map"] == json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    assert all(abs(s["retained"] - 1) < 1e-6 and s["rel_err"] < 1e-6 for s in stats.values())
    assert set(files) == {f.name for f in out.iterdir()}


def test_bf16_merge_rounds_once_from_the_exact_sum(tmp_path):
    base, adapter, base_sd, _ = make_case(tmp_path, base_dtype=torch.bfloat16)
    plan = m.plan_merge(base, adapter, "bf16")
    stats, _ = m.run_merge(plan, tmp_path / "out", log=lambda _: None)
    lora = load_file(str(adapter / "adapter_model.safetensors"))
    got = load_file(str(tmp_path / "out" / "model-00001-of-00002.safetensors"))
    for key, t in plan["_targets"].items():
        exact = base_sd[key].double() + (lora[t["B"]].double() @ lora[t["A"]].double()) * plan["scale"]
        assert got[key].dtype == torch.bfloat16
        assert torch.equal(got[key], exact.float().to(torch.bfloat16)), key


def test_small_delta_shows_as_lost_in_bf16_and_kept_in_fp32(tmp_path):
    base, adapter, _, _ = make_case(tmp_path, base_dtype=torch.bfloat16, lora_scale=0.003)
    lost, _ = m.run_merge(m.plan_merge(base, adapter, "bf16"), tmp_path / "o16", log=lambda _: None)
    kept, _ = m.run_merge(m.plan_merge(base, adapter, "fp32"), tmp_path / "o32", log=lambda _: None)
    assert max(s["rel_err"] for s in lost.values()) > 0.3
    assert all(s["rel_err"] < 1e-3 for s in kept.values())   # fp32 rounding of W, relative to a tiny D
    summary = m.summarize(lost)
    assert summary["all"]["rel_err"]["max"] > 0.3 and "mlp.down_proj" in summary


def test_check_only_main_writes_a_report_and_no_folder(tmp_path):
    base, adapter, _, _ = make_case(tmp_path)
    tar = tmp_path / "adapter.tar"
    with tarfile.open(tar, "w") as t:
        t.add(adapter, arcname="epoch-3-bf16")
    report = tmp_path / "r.json"
    assert m.main(["--base", str(base), "--adapter-tar", str(tar), "--check-only", "--report", str(report)]) == 0
    rep = json.loads(report.read_text())
    assert rep["modules"] == 6 and rep["modules_by_type"]["mlp.down_proj"] == 2
    assert "adapter_model.safetensors" in rep["adapter_sha256"] and len(rep["adapter_tar_sha256"]) == 64
    assert not any(k.startswith("_") for k in rep)
    assert not (tmp_path / "out").exists()


def test_main_merge_with_hard_links_for_untouched_shards(tmp_path):
    base, adapter, _, _ = make_case(tmp_path)
    out, report = tmp_path / "out", tmp_path / "r.json"
    m.main(["--base", str(base), "--adapter", str(adapter), "--out", str(out), "--report", str(report),
            "--link-unchanged", "--dtype", "fp32"])
    vis = "model-00002-of-00002.safetensors"
    assert os.stat(out / vis).st_ino == os.stat(base / vis).st_ino
    rep = json.loads(report.read_text())
    assert len(rep["per_module"]) == 6 and rep["delta_stats"]["all"]["retained"]["median"] == pytest.approx(1.0)
    assert set(rep["out_files_sha256"]) == {f.name for f in out.iterdir()}


def edit_config(adapter, **kw):
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    cfg.update(kw)
    (adapter / "adapter_config.json").write_text(json.dumps(cfg))


@pytest.mark.parametrize("kw", [{"use_dora": True}, {"bias": "lora_only"}, {"modules_to_save": ["lm_head"]},
                                {"rank_pattern": {"q_proj": 8}}, {"peft_type": "IA3"}])
def test_refuses_adapters_the_formula_does_not_cover(tmp_path, kw):
    base, adapter, _, _ = make_case(tmp_path)
    edit_config(adapter, **kw)
    with pytest.raises(m.MergeError):
        m.plan_merge(base, adapter)


def test_rslora_scale(tmp_path):
    base, adapter, _, _ = make_case(tmp_path)
    edit_config(adapter, use_rslora=True)
    assert m.plan_merge(base, adapter)["scale"] == pytest.approx(8 / 2)


def test_refuses_a_module_missing_from_the_checkpoint_or_a_shape_mismatch(tmp_path):
    base, adapter, base_sd, _ = make_case(tmp_path)
    shard = base / "model-00001-of-00002.safetensors"
    sd = load_file(str(shard))
    key = "model.language_model.layers.1.self_attn.q_proj.weight"
    sd[key] = torch.zeros(16, 9)
    save_file(sd, str(shard))
    with pytest.raises(m.MergeError, match="shape"):
        m.plan_merge(base, adapter)
    del sd[key]
    save_file(sd, str(shard))
    idx = json.loads((base / "model.safetensors.index.json").read_text())
    del idx["weight_map"][key]
    (base / "model.safetensors.index.json").write_text(json.dumps(idx))
    with pytest.raises(m.MergeError, match="not in the checkpoint"):
        m.plan_merge(base, adapter)


def test_refuses_extra_adapter_tensors_and_a_non_empty_out(tmp_path):
    base, adapter, _, _ = make_case(tmp_path)
    plan = m.plan_merge(base, adapter)
    out = tmp_path / "out"
    out.mkdir()
    (out / "x").write_text("x")
    with pytest.raises(m.MergeError, match="not empty"):
        m.run_merge(plan, out, log=lambda _: None)
    f = adapter / "adapter_model.safetensors"
    sd = load_file(str(f))
    sd["base_model.model.model.language_model.layers.0.mlp.down_proj.lora_magnitude_vector"] = torch.ones(8)
    save_file(sd, str(f))
    with pytest.raises(m.MergeError, match="not lora_A/lora_B"):
        m.plan_merge(base, adapter)


def test_meta_and_merge_info_go_into_the_merged_folder(tmp_path):
    base, adapter, _, _ = make_case(tmp_path)
    meta = {"split": "folds_v1_k3_seed42:holdout0", "prompt_version": "v1c_h", "epoch": 3, "n_rows": 700}
    (adapter / m.TRAIN_META).write_text(json.dumps(meta))
    plan = m.plan_merge(base, adapter)
    assert plan["out_dtype"] == "fp16" and plan["train_meta"]["split"] == "folds_v1_k3_seed42:holdout0"
    assert "preprocessor_config.json" in plan["base_side_files_missing"]
    out = tmp_path / "out"
    _, files = m.run_merge(plan, out, log=lambda _: None)
    assert (out / m.TRAIN_META).read_bytes() == (adapter / m.TRAIN_META).read_bytes()
    info = json.loads((out / m.MERGE_INFO).read_text())
    assert info["modules"] == 6 and info["scale"] == 2.0 and info["dtype"] == "fp16"
    assert info["adapter_sha256"] == m.sha256_file(adapter / "adapter_model.safetensors")
    assert m.TRAIN_META in files and m.MERGE_INFO in files
    got = load_file(str(out / "model-00001-of-00002.safetensors"))
    assert {str(got[k].dtype) for k in plan["_targets"]} == {"torch.float16"}
    assert all(got[k].dtype == torch.float32 for k in got if k not in plan["_targets"])   # the rest stays as stored


def test_refuses_a_quantized_base_a_merged_base_and_a_wrong_module_count(tmp_path):
    base, adapter, _, _ = make_case(tmp_path)
    with pytest.raises(m.MergeError, match="expected 496"):
        m.plan_merge(base, adapter, expect_modules=496)
    assert m.plan_merge(base, adapter, expect_modules=6)["modules"] == 6
    (base / m.MERGE_INFO).write_text("{}")
    with pytest.raises(m.MergeError, match="merged folder"):
        m.plan_merge(base, adapter)
    (base / m.MERGE_INFO).unlink()
    (base / "config.json").write_text('{"model_type": "tiny", "quantization_config": {"quant_method": "exl3"}}')
    with pytest.raises(m.MergeError, match="quantization_config"):
        m.plan_merge(base, adapter)


def test_a_missing_shard_or_key_is_a_merge_error(tmp_path):
    base, adapter, _, _ = make_case(tmp_path)
    idx = json.loads((base / "model.safetensors.index.json").read_text())
    idx["weight_map"]["model.language_model.layers.0.mlp.ghost.weight"] = "model-00001-of-00002.safetensors"
    (base / "model.safetensors.index.json").write_text(json.dumps(idx))
    with pytest.raises(m.MergeError, match="not in their shard"):
        m.plan_merge(base, adapter)
    (base / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(m.MergeError, match="missing"):
        m.plan_merge(base, adapter)


def test_fp16_merge_rounds_once_from_float64(tmp_path):
    base, adapter, base_sd, _ = make_case(tmp_path, base_dtype=torch.bfloat16)
    plan = m.plan_merge(base, adapter, "fp16")
    m.run_merge(plan, tmp_path / "out", log=lambda _: None)
    lora = load_file(str(adapter / "adapter_model.safetensors"))
    got = load_file(str(tmp_path / "out" / "model-00001-of-00002.safetensors"))
    for key, t in plan["_targets"].items():
        exact = base_sd[key].double() + (lora[t["B"]].double() @ lora[t["A"]].double()) * plan["scale"]
        assert torch.equal(got[key], torch.from_numpy(exact.numpy().astype("float16"))), key   # numpy: one rounding
