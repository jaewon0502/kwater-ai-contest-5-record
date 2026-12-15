"""A PEFT LoRA that also targets the Qwen3.5 vision tower (session C's "clsvis") -> the form big/exl3gen.py loads
(big-p10, 12/03; Mac only, not shipped).

    .venv/bin/python tools/vision_lora27.py --adapter RUN/epoch-3 --text-config-from adapter/ --out OUT

OUT/                 the text part: every key without ".visual.", adapter_config.json with the target_modules string of
                     --text-config-from (the generation adapter's, byte for byte, so big/exl3gen.py _adapter_problem
                     accepts it) and this adapter's r / lora_alpha / use_rslora; refused unless the text modules are
                     exactly the reference adapter's modules
OUT/vision/          the vision part for exl3gen's vision component (exl3_config / knobs exl3 "vision_lora": true):
                     model.visual.blocks.N.attn.qkv split into attn.q_proj / k_proj / v_proj (lora_A copied, lora_B rows
                     0:H, H:2H, 2H:3H: the fused tensor's q/k/v order in both HF, reshape(seq, 3, heads, -1), and
                     exllamav3, attn.py frange_q/k/v), attn.proj, mlp.linear_fc1/fc2, merger(.N).linear_fc1/fc2 as they
                     are; adapter_config.json with the same r / lora_alpha / use_rslora
OUT/vision_lora_report.json   module and tensor counts, bytes, the largest scaled |B| (fp16 range)

Why: exllamav3 1.6.7 attaches a LoRA to the Linear modules of the Model object it is given, matching key suffixes
(model/lora.py:125-139); the vision tower is a separate Model (component "vision") whose fused qkv tensor is loaded as
three sliced Linears (modules/attn.py:270-326), so a PEFT "attn.qkv" key matches nothing and is dropped silently.

Refused (nothing written): DoRA (use_dora or lora_magnitude_vector keys), rank_pattern / alpha_pattern,
modules_to_save, bias other than "none", fan_in_fan_out, a patch_embed / Conv key (no runtime LoRA on Conv), any
visual key that is not one of the modules above, a module without both halves, a qkv lora_B whose rows are not a
multiple of 3, scaled values fp16 cannot hold (exllamav3 casts every LoRA tensor to fp16, lora.py:147-158).
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

WEIGHTS, CONFIG = "adapter_model.safetensors", "adapter_config.json"
FP16_MAX = 65504.0
VISION_LEAF = re.compile(r"(?:blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12])|merger\.linear_fc[12]"
                         r"|deepstack_merger_list\.\d+\.linear_fc[12])$")
KEY = re.compile(r"^(?P<module>.+)\.(?P<half>lora_[AB])(?:\.[^.]+)?\.weight$")


class VisionLoraError(ValueError):
    pass


def _read_config(folder):
    path = Path(folder) / CONFIG
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VisionLoraError(f"{path}: {type(exc).__name__}: {exc}") from None
    if not isinstance(cfg, dict):
        raise VisionLoraError(f"{path}: a JSON object")
    return cfg


def check_config(cfg, where):
    if str(cfg.get("peft_type", "LORA")).upper() != "LORA":
        raise VisionLoraError(f"{where}: peft_type {cfg.get('peft_type')!r}")
    if cfg.get("use_dora"):
        raise VisionLoraError(f"{where}: DoRA (exllamav3 ignores the magnitude vectors)")
    for key in ("rank_pattern", "alpha_pattern"):
        if cfg.get(key):
            raise VisionLoraError(f"{where}: {key} (exllamav3 reads one r and lora_alpha)")
    if cfg.get("modules_to_save"):
        raise VisionLoraError(f"{where}: modules_to_save (exllamav3 loads lora_A / lora_B only)")
    if str(cfg.get("bias", "none")) != "none":
        raise VisionLoraError(f"{where}: bias {cfg.get('bias')!r} (trained biases are dropped at run time)")
    if cfg.get("fan_in_fan_out"):
        raise VisionLoraError(f"{where}: fan_in_fan_out")
    r, alpha = cfg.get("r"), cfg.get("lora_alpha")
    if not isinstance(r, int) or isinstance(r, bool) or r < 1 or not isinstance(alpha, (int, float)) or alpha <= 0:
        raise VisionLoraError(f"{where}: r and lora_alpha")
    return r, float(alpha), bool(cfg.get("use_rslora", False))


def _pairs(tensors, where):
    """{module: {"lora_A": t, "lora_B": t}} from PEFT keys (an adapter-name segment such as .default. is allowed)."""
    out = {}
    for key, tensor in tensors.items():
        if "lora_magnitude_vector" in key:
            raise VisionLoraError(f"{where}: DoRA key {key}")
        m = KEY.match(key)
        if not m:
            raise VisionLoraError(f"{where}: not a LoRA A/B key: {key}")
        out.setdefault(m.group("module"), {})[m.group("half")] = tensor
    for module, halves in out.items():
        if set(halves) != {"lora_A", "lora_B"}:
            raise VisionLoraError(f"{where}: {module} lacks {sorted({'lora_A', 'lora_B'} - set(halves))}")
    return out


def split(tensors, r, scale, where="adapter"):
    """(text tensors, vision tensors, report). Raises VisionLoraError."""
    pairs = _pairs(tensors, where)
    text, vision = {}, {}
    worst = 0.0
    n_vis = 0
    for module, halves in sorted(pairs.items()):
        a, b = halves["lora_A"], halves["lora_B"]
        if a.dim() != 2 or b.dim() != 2 or a.shape[0] != r or b.shape[1] != r:
            raise VisionLoraError(f"{module}: lora_A {tuple(a.shape)} / lora_B {tuple(b.shape)} are not rank {r} matrices")
        if not (bool(a.float().isfinite().all()) and bool(b.float().isfinite().all())):
            raise VisionLoraError(f"{module}: NaN or inf in lora_A / lora_B")
        # lora.py casts to fp16 first (147-148) and scales B after (157-158): both the raw and the scaled B must fit
        worst = max(worst, float(a.abs().max()), float(b.abs().max()), float(b.abs().max()) * scale)
        if ".visual." not in f".{module}.":
            text[f"{module}.lora_A.weight"], text[f"{module}.lora_B.weight"] = a, b
            continue
        if "patch_embed" in module:
            raise VisionLoraError(f"{module}: patch_embed is a Conv; exllamav3 attaches LoRA to Linear modules only")
        if not VISION_LEAF.search(module):
            raise VisionLoraError(f"{module}: not a vision Linear this runtime loads (blocks.N.attn.qkv/proj, "
                                  "mlp.linear_fc1/2, merger.linear_fc1/2)")
        if module.endswith("attn.qkv"):
            if b.shape[0] % 3:
                raise VisionLoraError(f"{module}: lora_B rows {b.shape[0]} are not q, k, v of equal size")
            h = b.shape[0] // 3
            base = module[: -len("qkv")]
            for j, name in enumerate(("q_proj", "k_proj", "v_proj")):
                vision[f"{base}{name}.lora_A.weight"] = a.clone()
                vision[f"{base}{name}.lora_B.weight"] = b[j * h:(j + 1) * h].clone()
                n_vis += 1
        else:
            vision[f"{module}.lora_A.weight"], vision[f"{module}.lora_B.weight"] = a, b
            n_vis += 1
    if worst >= FP16_MAX:
        raise VisionLoraError(f"a value of {worst:g} (scaled) does not fit fp16; exllamav3 would load inf")
    report = {"text_modules": len(text) // 2, "vision_modules": n_vis, "vision_tensors": len(vision),
              "max_abs_scaled": worst}
    return text, vision, report


def _module_set(tensors):
    return {KEY.match(k).group("module") for k in tensors if KEY.match(k)}


def _suffixes(modules):
    """Module paths from the first "model." segment on (PEFT prefixes differ between adapters)."""
    out = set()
    for m in modules:
        i = m.find("model.language_model.")
        out.add(m[i:] if i >= 0 else m)
    return out


def convert(adapter, out, text_config_from=None):
    """Write OUT (text part) and OUT/vision (vision part). Returns the report. Raises VisionLoraError."""
    from safetensors.torch import load_file, save_file
    adapter, out = Path(adapter), Path(out)
    if out.exists():
        raise VisionLoraError(f"{out}: must be a new folder")
    cfg = _read_config(adapter)
    r, alpha, rslora = check_config(cfg, str(adapter))
    scale = alpha / (r ** 0.5 if rslora else r)
    try:
        tensors = load_file(str(adapter / WEIGHTS))
    except Exception as exc:
        raise VisionLoraError(f"{adapter / WEIGHTS}: {type(exc).__name__}: {exc}") from None
    text, vision, report = split(tensors, r, scale, str(adapter))
    if not vision:
        raise VisionLoraError("no vision keys: use the adapter as it is")
    text_cfg = dict(cfg)
    if text:
        if text_config_from is None:
            raise VisionLoraError("--text-config-from (the generation adapter) is needed for the text part's target_modules")
        ref_cfg = _read_config(text_config_from)
        ref = load_file(str(Path(text_config_from) / WEIGHTS), device="cpu")
        ref_text = {m for m in _module_set(ref) if ".visual." not in f".{m}."}    # a reference may carry vision keys
        if _suffixes(_module_set(text)) != _suffixes(ref_text):
            raise VisionLoraError("the text part's modules are not the reference adapter's modules")
        text_cfg["target_modules"] = ref_cfg.get("target_modules")
    vision_cfg = {"peft_type": "LORA", "r": r, "lora_alpha": cfg["lora_alpha"], "use_rslora": rslora, "bias": "none",
                  "fan_in_fan_out": False, "target_modules": sorted({m.rsplit(".", 1)[-1] for m in _module_set(vision)}),
                  "kw_source": {"adapter": adapter.name, "qkv_split": "lora_A copied; lora_B rows q, k, v"}}
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    try:
        (partial / "vision").mkdir(parents=True)
        if text:
            save_file({k: v.contiguous() for k, v in text.items()}, str(partial / WEIGHTS), metadata={"format": "pt"})
            (partial / CONFIG).write_text(json.dumps(text_cfg, indent=2) + "\n", encoding="utf-8")
            for extra in ("kw_train_meta.json",):
                if (adapter / extra).is_file():
                    shutil.copyfile(adapter / extra, partial / extra)
        save_file({k: v.contiguous() for k, v in vision.items()}, str(partial / "vision" / WEIGHTS), metadata={"format": "pt"})
        (partial / "vision" / CONFIG).write_text(json.dumps(vision_cfg, indent=2) + "\n", encoding="utf-8")
        report.update(text_bytes=(partial / WEIGHTS).stat().st_size if text else 0,
                      vision_bytes=(partial / "vision" / WEIGHTS).stat().st_size, r=r, lora_alpha=cfg["lora_alpha"],
                      scale=scale)
        (partial / "vision_lora_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        partial.rename(out)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="PEFT LoRA with vision keys -> text part + vision/ part for exl3gen")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--text-config-from", type=Path, help="the generation adapter folder (its target_modules string)")
    args = p.parse_args(argv)
    try:
        report = convert(args.adapter, args.out, args.text_config_from)
    except VisionLoraError as exc:
        print(f"바꾸지 못했습니다: {exc}")
        return 1
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
