"""kw.train_lora --ext-only-epochs (two-stage curriculum, B200 plan "3c") and --lora-vision (vision-tower LoRA, "clsvis").

    .venv/bin/python -m pytest tests/test_train_curriculum_vision.py -q -m "slow or not slow"

The shared .venv (transformers 4.57.1, no qwen3_5) runs everything but the needs_v5 tests:
* both flags are off by default, and with them off the config hash, the hyperparameter record and the log config are
  the ones of the code before the flags (pinned values, computed at 6fa13f5);
* the refusals (--ext-only-epochs without --ext-heads, >= --epochs, a mix switch inside stage 1, soft targets that
  would never apply; --lora-vision on a model other than Qwen3.5) and the combinations that are accepted;
* the rows of each epoch (epoch_orders), the per-stage schedule (equal to transformers' cosine with warmup) and the
  vision target regex on module-name lists (synthetic, and the real Qwen3.5 checkpoint indexes when models/ has them);
* lora_coverage / coverage_problems with vision modules, on a small module tree with PEFT LoRA injected;
* slow: the tiny random Qwen3-VL trains stage 1 on the external fixtures of tests/test_ext27.py and stage 2 on provided
  rows, clears the AdamW moments at the boundary, and resumes bit-exactly after a hard stop on either side of it.
needs_v5 (transformers >= 5.2, peft 0.19): the tiny random Qwen3.5 trains with --lora-vision and saves the vision keys.
"""

import functools
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from kw import paths, train_lora

MODELS = paths.REPO / "models"
META_27B, META_4B = MODELS / "Qwen3.8-27B-meta", MODELS / "Qwen3.5-4B-meta"
PROMPT = "현장사진의 위험요인을 코드 8줄과 JSON 하나로 답한다."
FAKE_CONFIG = '{"model_type": "qwen3_vl"}\n'


# ----------------------------------------------------------------------------- identity with the flags off

def _rows():
    from kw.rt import header
    codes = [[], ["slip_trip"], ["fall_height", "other"], []]
    return [{"sample_id": f"s{k}", "user_text": "사진", "target": header.build_header(c) + '{"scene_state":"x"}',
             "prompt_version": "v1c_h"} for k, c in enumerate(codes)]


def identities(module, root):
    """Config hashes of a fixed synthetic set-up under `module` (kw.train_lora, or the code before the flags)."""
    root = Path(root)
    (root / "model").mkdir(parents=True, exist_ok=True)
    (root / "model" / "config.json").write_text(FAKE_CONFIG, encoding="utf-8")
    base = ["--model", str(root / "model"), "--out", str(root / "out"), "--train-file", str(root / "train.jsonl")]
    parse = module.build_parser().parse_args
    rows = _rows()
    ext = {"n_rows": 3, "rows_content": "c" * 64, "weight": 0.005, "image_mode": "crop", "rule": module.EXT_RULE}
    out = {}
    for name, extra, kwargs in (
            ("default", [], {}),
            ("qwen35", [], {"lora": module.LORA_QWEN35}),
            ("qwen35_r32", ["--lora-r", "32", "--lora-dropout", "0.1"], {"lora": module.LORA_QWEN35}),
            ("ext", ["--ext-heads", "h", "--ext-train", "t", "--ext-images", "i"], {"external": ext}),
            ("mix", ["--decision-mix", "0.3", "--decision-mix-from-epoch", "2", "--none-decision-weight", "2.0",
                     "--epochs", "4", "--ext-heads", "h", "--ext-train", "t", "--ext-images", "i"],
             {"external": dict(ext, weight_mix=0.0375, rule_mix=module.EXT_RULE_MIX)})):
        args = parse(base + extra)
        lora = kwargs.get("lora")
        if lora is not None:
            lora = module.lora_overrides(lora, args)
        config_hash, rows_hash, core = module.run_identity(args, rows, PROMPT, "bf16", lora, kwargs.get("external"))
        out[name] = {"config_hash": config_hash, "rows_hash": rows_hash,
                     "hyperparameters": sorted(module._hyperparameters(args)),
                     "log_config": sorted(module._log_config(args, core, len(rows), 3))}
    return out


# Computed with kw/train_lora.py at 6fa13f5 (before --ext-only-epochs and --lora-vision) by identities().
PINNED_HASHES = {
    "default": "25de249ac42bc7c487573babd338db6e6b70f5068d807dc5a06b5ddb0dc14912",
    "qwen35": "29f21c92d34b1c06a6cc46a015b75254a28a39b09524630ffc160e2c03c6dc16",
    "qwen35_r32": "fb4b0d5a5e4ba604a477d7f9eb39a7aec434a4e51aa7250416d82bf963cf147c",
    "ext": "f5bc0c0fdc4a88a8f3d70cd8453121c05a8a969070fddeee67ea625c1c95cff6",
    "mix": "03c34f96200020308c1fb5ff08d3c57e88d84f530c3dcd28930a627f320247d0",
}
PINNED_ROWS_HASH = "3eea1af97a72e88520a67b814d10f9bfc0d639ec9db904d04c83e53acb2934f9"
PINNED_KEYS = {
    "default": [
        ["answer_logits_only", "ckpt_every", "ckpt_mirror", "device", "epochs", "experiment", "folds_file",
         "grad_accum", "grad_checkpointing", "holdout", "images", "keep", "log_file", "lr", "max_pixels",
         "max_steps", "min_pixels", "model", "notes", "out", "preflight", "preflight_steps", "prompt_file",
         "resume", "rfs", "seed", "train_file", "units_after", "units_before"],
        ["answer_logits_only", "ckpt_every", "epochs", "folds_file", "grad_accum", "grad_checkpointing", "holdout",
         "images", "lora", "lr", "max_pixels", "max_steps", "min_pixels", "n_rows", "precision", "prompt_file",
         "rfs", "total_steps", "train_file"],
    ],
    "qwen35": [
        ["answer_logits_only", "ckpt_every", "ckpt_mirror", "device", "epochs", "experiment", "folds_file",
         "grad_accum", "grad_checkpointing", "holdout", "images", "keep", "log_file", "lr", "max_pixels",
         "max_steps", "min_pixels", "model", "notes", "out", "preflight", "preflight_steps", "prompt_file",
         "resume", "rfs", "seed", "train_file", "units_after", "units_before"],
        ["answer_logits_only", "ckpt_every", "epochs", "folds_file", "grad_accum", "grad_checkpointing", "holdout",
         "images", "lora", "lora_target_modules", "lr", "max_pixels", "max_steps", "min_pixels", "n_rows",
         "precision", "prompt_file", "rfs", "total_steps", "train_file"],
    ],
    "qwen35_r32": [
        ["answer_logits_only", "ckpt_every", "ckpt_mirror", "device", "epochs", "experiment", "folds_file",
         "grad_accum", "grad_checkpointing", "holdout", "images", "keep", "log_file", "lora_dropout", "lora_r",
         "lr", "max_pixels", "max_steps", "min_pixels", "model", "notes", "out", "preflight", "preflight_steps",
         "prompt_file", "resume", "rfs", "seed", "train_file", "units_after", "units_before"],
        ["answer_logits_only", "ckpt_every", "epochs", "folds_file", "grad_accum", "grad_checkpointing", "holdout",
         "images", "lora", "lora_target_modules", "lr", "max_pixels", "max_steps", "min_pixels", "n_rows",
         "precision", "prompt_file", "rfs", "total_steps", "train_file"],
    ],
    "ext": [
        ["answer_logits_only", "ckpt_every", "ckpt_mirror", "device", "epochs", "experiment", "ext_heads",
         "ext_image_mode", "ext_images", "ext_train", "folds_file", "grad_accum", "grad_checkpointing", "holdout",
         "images", "keep", "log_file", "lr", "max_pixels", "max_steps", "min_pixels", "model", "notes", "out",
         "preflight", "preflight_steps", "prompt_file", "resume", "rfs", "seed", "train_file", "units_after",
         "units_before"],
        ["answer_logits_only", "ckpt_every", "epochs", "external", "folds_file", "grad_accum",
         "grad_checkpointing", "holdout", "images", "lora", "lr", "max_pixels", "max_steps", "min_pixels",
         "n_rows", "precision", "prompt_file", "rfs", "total_steps", "train_file"],
    ],
    "mix": [
        ["answer_logits_only", "ckpt_every", "ckpt_mirror", "decision_mix", "decision_mix_from_epoch", "device",
         "epochs", "experiment", "ext_heads", "ext_image_mode", "ext_images", "ext_train", "folds_file",
         "grad_accum", "grad_checkpointing", "holdout", "images", "keep", "log_file", "lr", "max_pixels",
         "max_steps", "min_pixels", "model", "none_decision_weight", "notes", "out", "preflight",
         "preflight_steps", "prompt_file", "resume", "rfs", "seed", "train_file", "units_after", "units_before"],
        ["answer_logits_only", "ckpt_every", "decision_mix", "decision_mix_from_epoch", "decision_mix_schedule",
         "decision_rule", "epochs", "external", "folds_file", "grad_accum", "grad_checkpointing", "holdout",
         "images", "lora", "lr", "max_pixels", "max_steps", "min_pixels", "n_rows", "none_decision_rows",
         "none_decision_rule", "none_decision_weight", "precision", "prompt_file", "rfs", "total_steps",
         "train_file"],
    ],
}


def test_both_flags_are_off_by_default_and_every_identity_is_the_old_one(tmp_path):
    args = train_lora.build_parser().parse_args(["--out", "x"])
    assert args.ext_only_epochs == 0 and args.lora_vision is False
    now = identities(train_lora, tmp_path)
    assert {k: v["config_hash"] for k, v in now.items()} == PINNED_HASHES
    assert {v["rows_hash"] for v in now.values()} == {PINNED_ROWS_HASH}
    assert {k: [v["hyperparameters"], v["log_config"]] for k, v in now.items()} == PINNED_KEYS


def test_the_flags_change_the_identity_only_when_on(tmp_path):
    (tmp_path / "config.json").write_text(FAKE_CONFIG, encoding="utf-8")
    base = ["--model", str(tmp_path), "--out", "x", "--ext-heads", "h", "--ext-train", "t", "--ext-images", "i", "--epochs", "4"]
    parse = train_lora.build_parser().parse_args
    off, on = parse(base), parse(base + ["--ext-only-epochs", "2"])
    rows = _rows()
    h_off, r_off, core_off = train_lora.run_identity(off, rows, PROMPT, "bf16")
    h_on, r_on, core_on = train_lora.run_identity(on, rows, PROMPT, "bf16")
    assert h_on != h_off and r_on == r_off
    assert "ext_only_epochs" not in core_off and "curriculum_rule" not in core_off
    assert core_on["ext_only_epochs"] == 2 and core_on["curriculum_rule"] == train_lora.CURRICULUM_RULE
    assert "ext_only_epochs" not in train_lora._hyperparameters(off)
    assert train_lora._hyperparameters(on)["ext_only_epochs"] == 2
    log = train_lora._log_config(on, core_on, 4, 9)
    assert log["ext_only_epochs"] == 2 and log["curriculum_rule"] == train_lora.CURRICULUM_RULE
    # --lora-vision: only the targets of the run's LoRA change (and with them the hash); r / alpha / dropout stay
    vis = parse(["--model", str(tmp_path), "--out", "x", "--lora-vision", "--lora-r", "32"])
    plain = parse(["--model", str(tmp_path), "--out", "x", "--lora-r", "32"])
    assert train_lora.lora_for_run("qwen3_5", parse(["--out", "x"])) == train_lora.LORA_QWEN35
    assert train_lora.lora_for_run("qwen3_vl", parse(["--out", "x"])) == train_lora.LORA
    lora_vis, lora_plain = train_lora.lora_for_run("qwen3_5", vis), train_lora.lora_for_run("qwen3_5", plain)
    assert {k: v for k, v in lora_vis.items() if k != "target_modules"} == {k: v for k, v in lora_plain.items() if k != "target_modules"}
    assert lora_vis["r"] == 32 and lora_vis["lora_alpha"] == 64
    assert lora_vis["target_modules"] == f"(?:{lora_plain['target_modules']})|(?:{train_lora.VISION_TARGETS})"
    # runtime constraints: the overrides never touch the targets; vision adds no other LoRA option (bias none, no DoRA,
    # no rank/alpha pattern, no modules_to_save, no rsLoRA), only target_modules differs from the language recipe
    assert lora_plain["target_modules"] == train_lora.LORA_QWEN35["target_modules"]
    for argv in (["--lora-r", "8"], ["--lora-alpha", "7"], ["--lora-dropout", "0.2"], ["--lora-r", "32", "--lora-alpha", "16"]):
        assert train_lora.lora_for_run("qwen3_5", parse(["--out", "x", *argv]))["target_modules"] == train_lora.LORA_QWEN35["target_modules"]
    assert set(lora_vis) == set(train_lora.LORA_QWEN35) and lora_vis["bias"] == "none"
    assert {k: v for k, v in train_lora.with_vision(train_lora.LORA_QWEN35).items() if k != "target_modules"} == \
        {k: v for k, v in train_lora.LORA_QWEN35.items() if k != "target_modules"}
    assert train_lora.run_identity(vis, rows, PROMPT, "bf16", lora_vis)[0] != train_lora.run_identity(plain, rows, PROMPT, "bf16", lora_plain)[0]
    assert train_lora._hyperparameters(vis)["lora_vision"] is True and "lora_vision" not in train_lora._hyperparameters(plain)
    core = train_lora.run_identity(vis, rows, PROMPT, "bf16", lora_vis)[2]
    assert train_lora._log_config(vis, core, 4, 1)["lora_vision"] is True
    assert "lora_vision" not in train_lora._log_config(plain, train_lora.run_identity(plain, rows, PROMPT, "bf16", lora_plain)[2], 4, 1)


# ----------------------------------------------------------------------------- refusals and accepted combinations

def _main(tmp_path, *extra, model_type="qwen3_vl"):
    """train_lora.main up to its first file read: a refusal is a SystemExit with the message, an accepted flag set
    reaches load_rows of the missing training file (FileNotFoundError)."""
    (tmp_path / "model").mkdir(exist_ok=True)
    (tmp_path / "model" / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
    argv = ["--model", str(tmp_path / "model"), "--out", str(tmp_path / "out"), "--train-file", str(tmp_path / "none.jsonl"),
            *extra]
    return train_lora.main([str(a) for a in argv])


EXT = ("--ext-heads", "h.jsonl", "--ext-train", "t.jsonl", "--ext-images", "imgs")


@pytest.mark.parametrize("extra,message", [
    (("--ext-only-epochs", "1"), "--ext-heads"),
    (("--ext-only-epochs", "2", "--epochs", "2", *EXT), "1..1"),
    (("--ext-only-epochs", "5", "--epochs", "4", *EXT), "1..3"),
    (("--ext-only-epochs", "-1", "--epochs", "4", *EXT), "1..3"),
    (("--ext-only-epochs", "2", "--epochs", "4", "--decision-mix", "0.3", "--decision-mix-from-epoch", "2", *EXT), "1 이거나 3..4"),
    (("--ext-only-epochs", "2", "--epochs", "4", "--soft-targets", "s.jsonl", "--soft-last-epoch", "2", *EXT), "보다 커야"),
    (("--lora-vision",), "Qwen3.5"),
])
def test_refusals(tmp_path, extra, message):
    with pytest.raises(SystemExit) as caught:
        _main(tmp_path, *extra)
    assert message in str(caught.value.code)


@pytest.mark.parametrize("extra", [
    (),
    ("--ext-only-epochs", "0", *EXT),
    ("--ext-only-epochs", "1", "--epochs", "2", *EXT),
    ("--ext-only-epochs", "3", "--epochs", "4", *EXT),
    ("--ext-only-epochs", "2", "--epochs", "4", "--decision-mix", "0.3", *EXT),
    ("--ext-only-epochs", "2", "--epochs", "4", "--decision-mix", "0.3", "--decision-mix-from-epoch", "1", *EXT),
    ("--ext-only-epochs", "2", "--epochs", "4", "--decision-mix", "0.3", "--decision-mix-from-epoch", "3",
     "--none-decision-weight", "2.0", *EXT),
    ("--ext-only-epochs", "2", "--epochs", "4", "--soft-targets", "s.jsonl", *EXT),
    ("--ext-only-epochs", "2", "--epochs", "4", "--soft-targets", "s.jsonl", "--soft-last-epoch", "3", "--decision-mix",
     "0.3", "--decision-mix-from-epoch", "4", *EXT),
])
def test_accepted_combinations_reach_the_data(tmp_path, extra):
    with pytest.raises(FileNotFoundError):
        _main(tmp_path, *extra)


def test_lora_vision_is_accepted_on_qwen35(tmp_path):
    with pytest.raises(FileNotFoundError):
        _main(tmp_path, "--lora-vision", "--ext-only-epochs", "1", "--epochs", "2", *EXT, model_type="qwen3_5")


# ----------------------------------------------------------------------------- rows per epoch and schedule

def _old_orders(epochs, seed, n_rows, factors, n_pairs, stage1_last):
    """The expression main used before epoch_orders."""
    return {epoch: train_lora.epoch_order(n_rows + (n_pairs if epoch <= stage1_last else 0), seed, epoch, factors)
            for epoch in range(1, epochs + 1)}


@pytest.mark.parametrize("seed", [42, 7])
def test_epoch_orders_without_the_flag_are_the_old_orders(seed):
    rows = [{"codes": ["slip_trip"] if k % 5 == 0 else []} for k in range(23)]
    factors = train_lora.repeat_factors(rows, 0.3)
    for kwargs in ({"factors": None, "n_pairs": 0, "stage1_last": 3}, {"factors": factors, "n_pairs": 0, "stage1_last": 3},
                   {"factors": None, "n_pairs": 6, "stage1_last": 2}):
        new = train_lora.epoch_orders(3, seed, 23, kwargs["factors"], kwargs["n_pairs"], kwargs["stage1_last"], 40, 0)
        assert new == _old_orders(3, seed, 23, **kwargs)
    assert train_lora.epoch_orders(2, seed, 23) == _old_orders(2, seed, 23, None, 0, 2)


def test_stage_one_takes_every_external_photo_once_and_stage_two_the_provided_rows():
    n_prov, n_ext, grad_accum = 20, 37, 16
    orders = train_lora.epoch_orders(4, 42, n_prov, None, 0, None, n_ext, 2)
    for epoch in (1, 2):
        assert sorted(orders[epoch]) == list(range(n_ext))
        assert orders[epoch] == train_lora.external_order(n_ext, 42, epoch)
        assert orders[epoch] == train_lora.external_slices(n_ext, 1, 42, epoch)[0]
    assert orders[1] != orders[2]
    for epoch in (3, 4):
        assert orders[epoch] == train_lora.epoch_order(n_prov, 42, epoch)
    steps = [math.ceil(len(orders[e]) / grad_accum) for e in (1, 2, 3, 4)]
    assert steps == [3, 3, 2, 2]
    # external_slices (the mixed runs) keep their old shuffle: the slices of an epoch concatenate to external_order
    for n_steps in (1, 4, 44):
        assert sum(train_lora.external_slices(n_ext, n_steps, 42, 3), []) == train_lora.external_order(n_ext, 42, 3)


def _transformers_factors(total, steps):
    import torch
    from transformers import get_cosine_schedule_with_warmup
    param = torch.nn.Parameter(torch.zeros(1))
    optim = torch.optim.SGD([param], lr=1.0)
    scheduler = get_cosine_schedule_with_warmup(optim, math.ceil(total * train_lora.WARMUP_RATIO), total)
    out = []
    for _ in range(steps):
        out.append(scheduler.get_last_lr()[0])
        optim.step()
        scheduler.step()
    return out


@pytest.mark.parametrize("total", [1, 3, 7, 34, 100, 1234])
def test_each_stage_has_the_default_cosine_with_warmup(total):
    assert [train_lora.cosine_warmup_factor(s, total) for s in range(total + 1)] == pytest.approx(
        _transformers_factors(total, total + 1), abs=1e-12)


def test_the_curriculum_schedule_restarts_at_the_stage_boundary_and_survives_a_checkpoint(tmp_path):
    import torch
    first, second = 34, 25
    factors = [train_lora.curriculum_lr_factor(s, (first, second)) for s in range(first + second)]
    assert factors[:first] == pytest.approx(_transformers_factors(first, first), abs=1e-12)
    assert factors[first:] == pytest.approx(_transformers_factors(second, second), abs=1e-12)
    assert factors[0] == factors[first] == 0.0 and max(factors[first:]) == pytest.approx(1.0)
    # LambdaLR with the partial, as main builds it: saved and loaded like a checkpoint, the lr continues the same
    def build():
        param = torch.nn.Parameter(torch.zeros(1))
        optim = torch.optim.AdamW([param], lr=1e-4)
        partial = functools.partial(train_lora.curriculum_lr_factor, stage_steps=(first, second))
        return optim, torch.optim.lr_scheduler.LambdaLR(optim, partial)
    optim, scheduler = build()
    lrs = []
    for _ in range(first + 3):
        optim.step()
        scheduler.step()
        lrs.append(scheduler.get_last_lr()[0])
    torch.save(scheduler.state_dict(), tmp_path / "scheduler.pt")
    optim2, scheduler2 = build()
    scheduler2.load_state_dict(torch.load(tmp_path / "scheduler.pt", map_location="cpu", weights_only=True))
    assert scheduler2.last_epoch == first + 3 and scheduler2.get_last_lr() == scheduler.get_last_lr()
    optim.step(); scheduler.step(); optim2.step(); scheduler2.step()
    assert scheduler2.get_last_lr() == scheduler.get_last_lr() == [1e-4 * train_lora.curriculum_lr_factor(first + 4, (first, second))]


# ----------------------------------------------------------------------------- vision targets on module names

LANGUAGE = ["model.language_model.layers.0.linear_attn.in_proj_qkv", "model.language_model.layers.0.linear_attn.in_proj_z",
            "model.language_model.layers.0.linear_attn.in_proj_b", "model.language_model.layers.0.linear_attn.in_proj_a",
            "model.language_model.layers.0.linear_attn.out_proj", "model.language_model.layers.3.self_attn.q_proj",
            "model.language_model.layers.3.self_attn.k_proj", "model.language_model.layers.3.self_attn.v_proj",
            "model.language_model.layers.3.self_attn.o_proj", "model.language_model.layers.3.mlp.gate_proj",
            "model.language_model.layers.3.mlp.up_proj", "model.language_model.layers.3.mlp.down_proj"]
VISION = ["model.visual.blocks.0.attn.qkv", "model.visual.blocks.0.attn.proj", "model.visual.blocks.0.mlp.linear_fc1",
          "model.visual.blocks.0.mlp.linear_fc2", "model.visual.blocks.26.attn.qkv", "model.visual.merger.linear_fc1",
          "model.visual.merger.linear_fc2", "model.visual.deepstack_merger_list.1.linear_fc2"]
NEVER = ["model.visual.patch_embed.proj", "model.visual.pos_embed", "model.visual.blocks.0.norm1", "model.visual.blocks.0.norm2",
         "model.visual.merger.norm", "model.visual.blocks.0.attn", "model.visual.blocks.0.mlp", "model.visual.merger",
         "lm_head", "model.language_model.embed_tokens", "model.language_model.layers.0.linear_attn.conv1d",
         "model.language_model.layers.0.linear_attn.norm", "mtp.layers.0.self_attn.q_proj", "mtp.fc",
         "model.visual.blocks.0.attn.qkv.lora_A", "model.visual.blocks.0.attn.qkv.base_layer"]


def test_vision_targets_match_exactly_the_vision_linears():
    plain = train_lora.LORA_QWEN35["target_modules"]
    vision = train_lora.with_vision(train_lora.LORA_QWEN35)["target_modules"]
    for name in LANGUAGE:
        assert re.fullmatch(plain, name) and re.fullmatch(vision, name)
    for name in VISION:
        assert re.fullmatch(vision, name) and not re.fullmatch(plain, name)
        assert re.fullmatch(vision, "base_model.model." + name)          # names inside the PEFT wrapper
    for name in NEVER:
        assert not re.fullmatch(vision, name) and not re.fullmatch(plain, name)
    # the Qwen3-VL recipe with vision: the same vision names, its own language names
    assert re.fullmatch(train_lora.with_vision(train_lora.LORA)["target_modules"], VISION[0])
    assert train_lora.with_vision(train_lora.LORA_QWEN35) is not train_lora.LORA_QWEN35
    assert train_lora.LORA_QWEN35["target_modules"] == plain                 # with_vision copies, never mutates


def _linear_names(meta):
    index = json.loads((meta / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    return sorted(n[:-len(".weight")] for n in index if n.endswith(".weight"))


@pytest.mark.parametrize("meta,depth,language", [(META_27B, 27, 496), (META_4B, 24, 248)])
def test_vision_targets_on_the_real_checkpoint_names(meta, depth, language):
    """Linear (and other) weight names of the pinned Qwen3.5 checkpoints: 4 modules per vision block + the merger's 2;
    the language targets are the same set with or without vision; patch_embed, pos_embed, norms and MTP never."""
    if not (meta / "model.safetensors.index.json").is_file():
        pytest.skip(f"{meta.name} 가 없습니다")
    config = json.loads((meta / "config.json").read_text(encoding="utf-8"))["vision_config"]
    assert config["depth"] == depth and config["deepstack_visual_indexes"] == []
    names = _linear_names(meta)
    plain = [n for n in names if re.fullmatch(train_lora.LORA_QWEN35["target_modules"], n)]
    vision = [n for n in names if re.fullmatch(train_lora.with_vision(train_lora.LORA_QWEN35)["target_modules"], n)]
    added = sorted(set(vision) - set(plain))
    assert len(plain) == language and set(plain) <= set(vision)
    assert len(added) == 4 * depth + 2 and all(n.startswith("model.visual.") for n in added)
    kinds = {re.sub(r"\.\d+\.", ".N.", n) for n in added}
    assert kinds == {"model.visual.blocks.N.attn.qkv", "model.visual.blocks.N.attn.proj", "model.visual.blocks.N.mlp.linear_fc1",
                     "model.visual.blocks.N.mlp.linear_fc2", "model.visual.merger.linear_fc1", "model.visual.merger.linear_fc2"}
    every_visual = {re.sub(r"\.\d+\.", ".N.", n) for n in names if n.startswith("model.visual.")}
    assert every_visual - kinds == {"model.visual.blocks.N.norm1", "model.visual.blocks.N.norm2", "model.visual.merger.norm",
                                    "model.visual.patch_embed.proj", "model.visual.pos_embed"}


# ----------------------------------------------------------------------------- coverage with vision modules

class _Config(SimpleNamespace):
    def to_dict(self):                          # what PEFT reads of a model config
        return {}


def _module_tree(depth=2, drop=None):
    """A small module tree with Qwen3.5's names: 2 language layers (linear, full attention) and a vision tower."""
    import torch
    nn = torch.nn

    def box(**children):
        module = nn.Module()
        for key, child in children.items():
            setattr(module, key, child)
        return module

    lin = functools.partial(nn.Linear, 8, 8)
    mlp = lambda: box(gate_proj=lin(), up_proj=lin(), down_proj=lin())       # noqa: E731
    layers = nn.ModuleList([
        box(linear_attn=box(in_proj_qkv=lin(), in_proj_z=lin(), in_proj_b=lin(), in_proj_a=lin(), out_proj=lin()), mlp=mlp()),
        box(self_attn=box(q_proj=lin(), k_proj=lin(), v_proj=lin(), o_proj=lin()), mlp=mlp())])
    blocks = nn.ModuleList()
    for k in range(depth):
        attn, block_mlp = box(qkv=nn.Linear(8, 24), proj=lin()), box(linear_fc1=lin(), linear_fc2=lin())
        if drop == k:
            del block_mlp.linear_fc2
        blocks.append(box(attn=attn, mlp=block_mlp, norm1=nn.LayerNorm(8)))
    visual = box(patch_embed=box(proj=nn.Conv3d(3, 8, 2)), blocks=blocks, merger=box(linear_fc1=lin(), linear_fc2=lin()))
    root = box(model=box(language_model=box(layers=layers), visual=visual), lm_head=lin())
    root.config = _Config(text_config=SimpleNamespace(layer_types=["linear_attention", "full_attention"]),
                          vision_config=SimpleNamespace(depth=depth, deepstack_visual_indexes=[]))
    return root


def _inject(model, lora):
    from peft import LoraConfig, inject_adapter_in_model
    config = LoraConfig(**{k: v for k, v in lora.items() if k != "task_type"})
    return inject_adapter_in_model(config, model)


def test_coverage_counts_the_vision_modules_and_refuses_a_gap():
    lora = dict(train_lora.with_vision(train_lora.LORA_QWEN35), r=2)
    model = _inject(_module_tree(), lora)
    coverage = train_lora.lora_coverage(model, vision=True)
    assert coverage["vision"] == {"blocks": 2, "blocks_with_lora": 2, "modules": 10, "expected_modules": 10,
                                  "by_module": {"attn.proj": 2, "attn.qkv": 2, "merger.linear_fc1": 1, "merger.linear_fc2": 1,
                                                "mlp.linear_fc1": 2, "mlp.linear_fc2": 2}}
    assert coverage["modules"] == 5 + 3 + 4 + 3 + 10 and coverage["outside_language_layers"] == []
    lora_numbers = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    assert coverage["trainable_parameters"] == lora_numbers == 2 * (15 * 16 + 2 * (8 + 24) + 2 * 16 + 4 * 16 + 2 * 16)   # r x (in + out); qkv 8 -> 24
    assert train_lora.coverage_problems(coverage) == []
    # the same model counted without --lora-vision: the vision modules are LoRA outside the language layers (refused)
    without = train_lora.lora_coverage(model)
    assert "vision" not in without and len(without["outside_language_layers"]) == 10 and train_lora.coverage_problems(without)
    # a block without its mlp.linear_fc2: refused
    gap = train_lora.lora_coverage(_inject(_module_tree(drop=1), lora), vision=True)
    assert gap["vision"]["blocks_with_lora"] == 1 and gap["vision"]["modules"] == 9
    assert any("비전 타워" in p for p in train_lora.coverage_problems(gap))
    with pytest.raises(SystemExit):
        train_lora.check_lora_coverage(_inject(_module_tree(drop=0), lora), "qwen3_5", vision=True)
    # the default targets on the same tree: language only, the report keys of before
    plain = train_lora.lora_coverage(_inject(_module_tree(), dict(train_lora.LORA_QWEN35, r=2)))
    assert set(plain) == {"layer_types", "missing_mixer", "outside_language_layers", "modules", "trainable_parameters"}
    assert plain["modules"] == 15 and train_lora.coverage_problems(plain) == []


# ----------------------------------------------------------------------------- slow: the tiny Qwen3-VL, two stages

def _ext27():
    try:
        import tests.test_ext27 as ext27
    except Exception as exc:                    # noqa: BLE001 - its own skip reasons
        pytest.skip(f"tests/test_ext27.py 를 불러오지 못했습니다 ({exc})")
    for mark in ext27.pytestmark:
        if mark.args and mark.args[0]:
            pytest.skip(mark.kwargs.get("reason", "external fixtures missing"))
    return ext27


@pytest.fixture(scope="module")
def ext_env(tmp_path_factory):
    """tests/test_ext27.py's fixtures, built here: 8 provided rows, 6 external crops, the tiny Qwen3-VL."""
    ext27 = _ext27()
    from kw import tiny_model
    labeled_root = tmp_path_factory.mktemp("cv_labeled")
    py = str(ext27.LABEL_PY) if ext27.LABEL_PY.is_file() else sys.executable
    for argv in ([str(ext27.LABELING / "tests" / "make_fixture_71407.py"), str(labeled_root / "fx"), "--images"],
                 [str(ext27.LABELING / "label_71407.py"), "--labels", str(labeled_root / "fx" / "labels"), "--images",
                  str(labeled_root / "fx" / "images"), "--out", str(labeled_root / "out"), "--write-crops"]):
        done = subprocess.run([py, "-I", "-B", *argv], cwd=labeled_root, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    heads = ext27._jsonl(labeled_root / "out" / "head_labels.jsonl")     # the selection of test_ext27's small_ext
    train = {r["sample_id"]: r for r in ext27._jsonl(labeled_root / "out" / "train_ext.jsonl")}
    root = tmp_path_factory.mktemp("cv_small")
    pick = []
    for want in (("pos", "struck_by_lifting"), ("pos", "fall_height"), ("pos", "other"), ("pos", "fire_explosion"),
                 ("neg", "struck_by_lifting"), ("neg", "fall_height")):
        pick.append(next(h for h in heads if (h["role"], h["head_mask"][0]) == want and h not in pick))
    ext27._write_jsonl(root / "head_labels.jsonl", pick)
    ext27._write_jsonl(root / "train_ext.jsonl", [train[h["sample_id"]] for h in pick if h["in_train_ext"]])
    small = {"heads": root / "head_labels.jsonl", "train": root / "train_ext.jsonl", "images": labeled_root / "out" / "crops"}
    work_root = tmp_path_factory.mktemp("cv_train")
    lines = ext27.TRAIN.read_text(encoding="utf-8").splitlines()[:8]
    (work_root / "train8.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    (work_root / "prompt.txt").write_text(ext27.PROMPT, encoding="utf-8")
    work = {"root": work_root, "model": tiny_model.ensure(), "rows": [json.loads(line) for line in lines]}
    return {"ext27": ext27, "work": work, "small": small}


def _cmd(env, out, *extra):
    ext27 = env["ext27"]
    return ext27.command(env["work"], out, ["--epochs", "2", "--ext-only-epochs", "1", "--ckpt-every", "1",
                                            *ext27.ext_args(env["small"]), *extra])


@pytest.fixture(scope="module")
def curriculum(ext_env):
    out = ext_env["work"]["root"] / "curriculum"
    done = ext_env["ext27"].run(_cmd(ext_env, out))
    return {"out": out, "stdout": done.stdout}


def _optimizer_steps(folder):
    import torch
    state = torch.load(Path(folder) / "optimizer.pt", map_location="cpu", weights_only=True)["state"]
    return {int(s["step"]) for s in state.values()}


@pytest.mark.slow
def test_stage_one_is_external_only_and_stage_two_provided_only(ext_env, curriculum):
    ext27, out = ext_env["ext27"], curriculum["out"]
    steps = ext27.steps_of(out)
    assert [(s["epoch"], s["step"], s["stage"]) for s in steps] == \
        [(1, 1, "external"), (1, 2, "external"), (1, 3, "external")] + [(2, k, "provided") for k in range(4, 8)]
    for s in steps[:3]:                         # 6 external photos, 2 per step; loss = the step's external Y/N CE
        assert s["n_ext"] == 2 and s["loss"] == s["ext_ce"] and s["ext_ce"] > 0
    for s in steps[3:]:                         # no external photo in stage 2
        assert "n_ext" not in s and "ext_ce" not in s and s["loss"] > 0
    expected = [1e-4 * train_lora.curriculum_lr_factor(k, (3, 4)) for k in range(1, 8)]
    assert [s["lr"] for s in steps] == pytest.approx(expected, rel=1e-9, abs=1e-15)
    assert steps[2]["lr"] == 0.0                # the next step (the first of stage 2) starts its warmup
    assert "두 단계 학습: 에폭 1..1 외부 사진만 6장 (3스텝), 에폭 2..2 대회 행만 8개 (4스텝)" in curriculum["stdout"]
    meta1 = json.loads((out / "epoch-1" / "kw_train_meta.json").read_text(encoding="utf-8"))
    meta2 = json.loads((out / "epoch-2" / "kw_train_meta.json").read_text(encoding="utf-8"))
    assert (meta1["stage"], meta2["stage"], meta1["ext_only_epochs"]) == ("external", "provided", 1)
    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    assert [h["stage"] for h in summary["history"]] == ["external", "provided"] and summary["adapters"] == ["epoch-1", "epoch-2"]
    assert summary["history"][0]["train_loss"] == pytest.approx(summary["history"][0]["ext_ce"])
    assert "ext_ce" not in summary["history"][1]
    assert summary["core"]["ext_only_epochs"] == 1 and summary["hyperparameters"]["ext_only_epochs"] == 1
    # AdamW moments: step 3 = the end of stage 1 (3 updates); the checkpoint after step 4 has counted 1 since the clear
    assert _optimizer_steps(out / "ckpt" / "step-000007") == {4}
    assert ext27.bit_equal(ext27.tensors(out / "epoch-2"), ext27.tensors(out / "ckpt" / "step-000007"))


@pytest.mark.slow
@pytest.mark.parametrize("die_after", [3, 4])
def test_a_curriculum_run_resumes_exactly_across_the_stage_boundary(ext_env, curriculum, tmp_path, die_after):
    ext27 = ext_env["ext27"]
    out = tmp_path / f"resumed_{die_after}"
    cmd = _cmd(ext_env, out, "--keep", "8")
    ext27.run(cmd, {train_lora.DIE_ENV: str(die_after)}, expect=train_lora.DIE_EXIT_CODE)
    if die_after == 3:
        assert _optimizer_steps(out / "ckpt" / "step-000003") == {3}
    else:
        assert _optimizer_steps(out / "ckpt" / "step-000004") == {1}
    done = ext27.run(cmd)
    assert f"이어 달리기: step-{die_after:06d}" in done.stdout
    for epoch in (1, 2):
        assert ext27.bit_equal(ext27.tensors(out / f"epoch-{epoch}"), ext27.tensors(curriculum["out"] / f"epoch-{epoch}"))
    strip = lambda steps: [{k: v for k, v in s.items() if k != "seconds"} for s in steps]   # noqa: E731
    assert strip(ext27.steps_of(out)) == strip(ext27.steps_of(curriculum["out"]))


@pytest.mark.slow
@pytest.mark.parametrize("mix_from", [1, 3])
def test_a_curriculum_run_with_the_decision_mix_and_none_weight(ext_env, tmp_path, mix_from):
    """The B200 v2 options on top of the two stages: stage 1 weighs the external photos with w (or w_mix = L / 8 when
    the mix starts at epoch 1), stage 2 switches the mix on at --decision-mix-from-epoch; n_none counts provided rows."""
    ext27 = ext_env["ext27"]
    out = tmp_path / f"mix_{mix_from}"
    ext27.run(ext27.command(ext_env["work"], out, ["--epochs", "3", "--ext-only-epochs", "1", "--decision-mix", "0.3",
                                                   "--decision-mix-from-epoch", str(mix_from), "--none-decision-weight", "2.0",
                                                   *ext27.ext_args(ext_env["small"])]))
    steps = ext27.steps_of(out)
    assert [s["stage"] for s in steps] == ["external"] * 3 + ["provided"] * 8
    stage1, stage2 = steps[:3], steps[3:]
    assert {s["mix"] for s in stage1} == {0.3 if mix_from == 1 else 0.0} and {s["n_none"] for s in stage1} == {0}
    w_mix = 0.3 / 8
    if mix_from == 1:
        assert {s["ext_w"] for s in stage1} == {w_mix}
    else:
        assert len({s["ext_w"] for s in stage1}) == 1 and stage1[0]["ext_w"] != w_mix
    assert [s["mix"] for s in stage2] == [0.0 if mix_from == 3 and s["epoch"] < 3 else 0.3 for s in stage2]
    n_none = sum(1 for a in train_lora.decision_answers(ext_env["work"]["rows"]) if not any(a))
    assert all("ext_w" not in s and "n_ext" not in s for s in stage2) and sum(s["n_none"] for s in stage2) == 2 * n_none
    assert all("decision_ce" in s for s in stage2) and all("decision_ce" not in s for s in stage1)
    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    assert [h["stage"] for h in summary["history"]] == ["external", "provided", "provided"]


@pytest.mark.slow
def test_preflight_of_a_curriculum_run_measures_provided_steps(ext_env, tmp_path):
    ext27 = ext_env["ext27"]
    out = tmp_path / "pre"
    ext27.run(_cmd(ext_env, out, "--preflight", "--preflight-steps", "1"))
    report = json.loads((out / "preflight.json").read_text(encoding="utf-8"))
    assert report["external_rows_per_step"] == 0 and len(report["samples"]) == 2     # a stage-2 step: no photo


# ----------------------------------------------------------------------------- transformers >= 5.2: --lora-vision

def _needs_v5():
    from kw import qwen35
    if not qwen35.transformers_ok():
        pytest.skip("transformers 5.2 이상이 필요합니다 (Qwen3.5)")
    if not (META_4B / "tokenizer.json").is_file():
        pytest.skip("models/Qwen3.5-4B-meta 가 없습니다")


@pytest.fixture(scope="module")
def tiny35(tmp_path_factory):
    _needs_v5()
    import tests.test_qwen35 as q35
    from kw import tiny_model
    model = tmp_path_factory.mktemp("cv_tiny35") / "model"
    tiny_model.build_qwen35(model, META_4B)
    root = tmp_path_factory.mktemp("cv_q35_photos")
    (root / "raw" / "kwater-train" / "images").mkdir(parents=True)
    rows = []
    for k, (size, codes) in enumerate(zip(q35.SIZES, q35.CODES)):
        name = f"syn_{k:03d}"
        q35.draw_photo(root / "raw" / "kwater-train" / "images" / f"{name}.png", size, k)
        rows.append({"sample_id": name, "image": f"images/{name}.png", "user_text": q35.vlm.USER_TEXT,
                     "target": q35.target_of(codes), "codes": codes, "prompt_version": "v1c_h"})
    (root / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {"q35": q35, "model": model, "root": root}


def _train35(env, out, *extra):
    q35 = env["q35"]
    done = q35.sh([sys.executable, "-m", "kw.train_lora", "--model", env["model"], "--train-file", env["root"] / "train.jsonl",
                   "--prompt-file", q35.PROMPT_FILE, "--images", "png", "--out", out, "--epochs", "1", "--grad-accum", "2",
                   "--log-file", env["root"] / "log.jsonl", *q35.SMALL, *extra], KW_RAW_DIR=str(env["root"] / "raw"))
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done.stdout


def test_lora_vision_trains_and_saves_the_vision_keys_on_the_tiny_qwen35(tiny35):
    from safetensors import safe_open
    root = tiny35["root"]
    plain_out = _train35(tiny35, root / "plain")
    vision_out = _train35(tiny35, root / "vision", "--lora-vision")
    assert "LoRA 모듈 합계 62개 · 학습 파라미터 146,176개" in plain_out and "LoRA vision" not in plain_out
    config = json.loads((tiny35["model"] / "config.json").read_text(encoding="utf-8"))["vision_config"]
    depth = config["depth"]
    assert f"LoRA vision: 블록 {depth}개 중 네 모듈 모두 LoRA 인 블록 {depth}개, LoRA 모듈 {4 * depth + 2}개" in vision_out
    with safe_open(str(root / "vision" / "epoch-1" / "adapter_model.safetensors"), "pt") as f:
        keys = sorted(f.keys())
    with safe_open(str(root / "plain" / "epoch-1" / "adapter_model.safetensors"), "pt") as f:
        plain_keys = sorted(f.keys())
    added = sorted(set(keys) - set(plain_keys))
    assert set(plain_keys) <= set(keys) and len(added) == 2 * (4 * depth + 2)
    assert "base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight" in added
    assert "base_model.model.model.visual.merger.linear_fc2.lora_B.weight" in added
    assert all(k.startswith("base_model.model.model.visual.") for k in added)
    adapter = json.loads((root / "vision" / "epoch-1" / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter["target_modules"] == train_lora.with_vision(train_lora.LORA_QWEN35)["target_modules"]
    meta = json.loads((root / "vision" / "epoch-1" / "kw_train_meta.json").read_text(encoding="utf-8"))
    assert meta["lora_vision"] is True
    assert "lora_vision" not in json.loads((root / "plain" / "epoch-1" / "kw_train_meta.json").read_text(encoding="utf-8"))
