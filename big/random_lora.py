"""Write a random rank-r LoRA adapter in PEFT format for an EXL3 model folder (timing test only).

    python big/random_lora.py --model MODEL_DIR --out ADAPTER_DIR [--rank 16] [--alpha 32] [--seed 0]

The adapter has the shapes a PEFT LoRA trained on the bf16 base would have: every linear layer of the
language model whose name ends in one of TARGETS (full-attention q/k/v/o, linear-attention in_proj_qkv /
in_proj_z / out_proj, MLP gate/up/down). lora_A ~ N(0, 1/in_features), lora_B ~ N(0, 1e-3): small enough
that the answers stay readable, large enough that every matrix product really runs. Prints one JSON line.
"""

import argparse
import json
import sys
from pathlib import Path

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
           "gate_proj", "up_proj", "down_proj")


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    import torch
    from safetensors.torch import save_file
    from exllamav3 import Config, Model
    from exllamav3.modules.linear import Linear

    config = Config.from_directory(args.model)
    model = Model.from_config(config)                     # modules only; no weights are loaded
    gen = torch.Generator().manual_seed(args.seed)
    tensors, per_kind, names = {}, {}, []
    for module in model:
        key = getattr(module, "key", "") or ""
        if not isinstance(module, Linear) or "language_model." not in key:
            continue
        kind = key.rsplit(".", 1)[-1]
        if kind not in TARGETS:
            continue
        fin, fout = int(module.in_features), int(module.out_features)
        a = torch.randn(args.rank, fin, generator=gen) / fin ** 0.5
        b = torch.randn(fout, args.rank, generator=gen) * 1e-3
        tensors[f"base_model.model.{key}.lora_A.weight"] = a.to(torch.bfloat16).contiguous()
        tensors[f"base_model.model.{key}.lora_B.weight"] = b.to(torch.bfloat16).contiguous()
        per_kind[kind] = per_kind.get(kind, 0) + 1
        names.append(key)
    if not tensors:
        raise SystemExit("no target linear layers found")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "adapter_model.safetensors"))
    (out / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": "Qwen/Qwen3.8-27B",
        "r": args.rank, "lora_alpha": args.alpha, "lora_dropout": 0.0, "bias": "none",
        "fan_in_fan_out": False, "use_rslora": False, "target_modules": sorted(per_kind),
        "kw_note": "random weights for a timing test, not a trained adapter"}, indent=1), encoding="utf-8")
    params = sum(t.numel() for t in tensors.values())
    print(json.dumps({"ok": True, "modules": len(names), "per_kind": per_kind, "parameters": params,
                      "bytes": (out / "adapter_model.safetensors").stat().st_size}))


if __name__ == "__main__":
    main(sys.argv[1:])
