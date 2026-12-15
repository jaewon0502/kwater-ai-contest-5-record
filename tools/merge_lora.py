"""Merge a LoRA adapter into its base model and save plain safetensors (ships without peft).

    .venv/bin/python tools/merge_lora.py --model BASE_MODEL --adapter RUN/epoch-3 --out MERGED_MODEL [--dtype bf16]

Each adapted weight is merged in fp32, W + (alpha / r) * B @ A, and only then cast to the output
dtype (bf16 by default). Merging inside a bf16 model instead would round the small update to bf16
before adding it. Weights without an adapter are written as they were loaded, so with a bf16 base
the model never needs more memory than its bf16 size plus one layer. Tokenizer, chat template and
processor files are copied from the base model; kw_train_meta.json is copied from the adapter so the
runtime still knows the user text and pixel range the adapter was trained with.

The merged model answers like base + adapter up to rounding; in bf16 a few photos can flip, so
score it again with kw.infer_val before shipping (--adapter omitted, --model MERGED_MODEL).
Runs on CPU or CUDA. Dev-only (not shipped).
"""

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kw.rt import vlm  # noqa: E402

ADAPTER_PREFIX = "base_model.model."
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")
NOT_COPIED = ("config.json", "model.safetensors.index.json", "README.md")     # written anew, or about the base model
INFO_NAME = "merge_info.json"
DTYPES = ("bf16", "fp32")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def adapter_scale(config):
    """alpha / r for a plain LoRA; anything this merge does not implement is refused."""
    unsupported = [name for name in ("use_dora", "use_qalora", "lora_bias", "fan_in_fan_out") if config.get(name)]
    unsupported += [name for name in ("rank_pattern", "alpha_pattern") if config.get(name)]
    if config.get("peft_type") != "LORA" or config.get("bias", "none") != "none" or config.get("modules_to_save"):
        unsupported.append("peft_type/bias/modules_to_save")
    if unsupported:
        raise ValueError(f"이 병합 도구가 다루지 않는 어댑터 설정입니다: {unsupported}")
    r, alpha = int(config["r"]), float(config["lora_alpha"])
    return alpha / math.sqrt(r) if config.get("use_rslora") else alpha / r


def lora_pairs(weights):
    """{module path inside the base model: (A, B)} from an adapter state dict."""
    pairs = {}
    for key, tensor in weights.items():
        for part, slot in ((".lora_A.weight", 0), (".lora_B.weight", 1)):
            if key.endswith(part):
                if not key.startswith(ADAPTER_PREFIX):
                    raise ValueError(f"예상하지 못한 어댑터 키: {key}")
                pairs.setdefault(key[len(ADAPTER_PREFIX):-len(part)], [None, None])[slot] = tensor
                break
        else:
            raise ValueError(f"LoRA 가중치가 아닌 키가 어댑터에 있습니다: {key}")
    incomplete = [path for path, (a, b) in pairs.items() if a is None or b is None]
    if incomplete:
        raise ValueError(f"A/B 짝이 맞지 않는 모듈: {incomplete[:3]}")
    return pairs


def merge(model, weights, scale, out_dtype):
    """Add every LoRA update to its weight in fp32, then cast the model to out_dtype. Returns statistics.

    The model is either already in out_dtype (each sum is rounded once, when it is written back) or
    in fp32 (the sums stay exact and the final cast rounds once).
    """
    import torch
    pairs = lora_pairs(weights)
    largest = 0.0
    with torch.no_grad():
        for path in sorted(pairs):
            a, b = pairs[path]
            weight = model.get_submodule(path).weight
            delta = (b.to(weight.device, torch.float32) @ a.to(weight.device, torch.float32)) * scale
            if delta.shape != weight.shape:
                raise ValueError(f"{path}: 어댑터 모양 {tuple(delta.shape)} 이 가중치 {tuple(weight.shape)} 와 다릅니다")
            largest = max(largest, float(delta.abs().max()))
            weight.copy_((weight.to(torch.float32) + delta).to(weight.dtype))
    model.to(out_dtype)
    return {"merged_modules": len(pairs), "max_abs_update": largest}


def run(model_dir, adapter_dir, out_dir, dtype="bf16", device="cpu"):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText

    model_dir, adapter_dir, out_dir = Path(model_dir), Path(adapter_dir), Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} 가 비어 있지 않습니다. 새 폴더를 쓰세요.")
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = adapter_scale(config)
    weights = load_file(str(adapter_dir / "adapter_model.safetensors"))
    out_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
    # "auto" keeps the dtype the checkpoint is stored in (bf16 for the 4B base model).
    model = AutoModelForImageTextToText.from_pretrained(str(model_dir), dtype="auto", local_files_only=True)
    if device == "cuda":
        model = model.to("cuda")
    loaded_dtype = next(model.parameters()).dtype
    if loaded_dtype != out_dtype:
        model.to(torch.float32)             # dtype changes: hold the model in fp32, merge, cast once at the end
    stats = merge(model, weights, scale, out_dtype)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    for path in sorted(model_dir.iterdir()):         # tokenizer, chat template, processor and generation settings
        if path.is_file() and path.suffix not in WEIGHT_SUFFIXES and path.name not in NOT_COPIED:
            shutil.copyfile(path, out_dir / path.name)
    if (adapter_dir / vlm.TRAIN_META).is_file():
        shutil.copyfile(adapter_dir / vlm.TRAIN_META, out_dir / vlm.TRAIN_META)
    info = {"base_config_sha256": _sha256(model_dir / "config.json"),
            "adapter_sha256": _sha256(adapter_dir / "adapter_model.safetensors"),
            "scale": scale, "dtype": dtype, "loaded_dtype": str(loaded_dtype).replace("torch.", ""), **stats}
    (out_dir / INFO_NAME).write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description="LoRA 어댑터를 기반 모델에 병합해 저장한다")
    parser.add_argument("--model", type=Path, required=True, help="기반 모델 폴더")
    parser.add_argument("--adapter", type=Path, required=True, help="어댑터 폴더 (adapter_model.safetensors)")
    parser.add_argument("--out", type=Path, required=True, help="병합본을 쓸 새 폴더")
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    info = run(args.model, args.adapter, args.out, args.dtype, args.device)
    size = sum(p.stat().st_size for p in args.out.glob("*.safetensors")) / 2 ** 30
    print(f"병합 완료: 모듈 {info['merged_modules']}개, 가장 큰 변화량 {info['max_abs_update']:.3e}, "
          f"저장 {args.out} ({info['dtype']}, {size:.2f}GiB)")
    print("제출 설정에서는 model_dir 을 이 폴더로, adapter_dir 을 빈 문자열로 둡니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
