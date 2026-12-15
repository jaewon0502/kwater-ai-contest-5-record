"""Export the SigLIP2 vision tower the kNN term ships: vision_model.* tensors only, fp16, plus config.json. Mac, dev-only.

    .venv/bin/python tools/export_siglip_vision.py --out ../06_코드_big/dist/p10/knn/siglip2

Reads <src>/model.safetensors (google/siglip2-so400m-patch16-512 @ ceea1cba, text + vision in fp32) tensor by tensor,
refuses a non-finite value or one at or past the fp16 limit (|w| >= 65504), writes
    <out>/model.safetensors                fp16, the checkpoint's own vision_model.* key names
    <out>/model.safetensors.sha256.json    {"sha256", "bytes", source, revision, source_sha256}: checked at runtime
    <out>/config.json                      the checkpoint's vision_config with patch_size, num_channels, hidden_act,
                                           layer_norm_eps and attention_dropout written out (transformers defaults
                                           today; explicit so 4.52.4 builds the same architecture)
then builds SiglipVisionModel from that folder exactly as big/vision_terms27.py does (strict load) and prints a JSON
summary: tensors, parameters, bytes, max |w|, the share of values that land in the fp16 subnormal range.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from big import vision_terms27 as vt  # noqa: E402
from kw.paths import MODELS  # noqa: E402

HF_NAME = "google/siglip2-so400m-patch16-512"
REVISION = "ceea1cba8130d8271436da4828633198c176a775"
SOURCE_SHA256 = "a621bd212e1b3329b428595f9693217e19587afe826adf3e5c241a16392e8973"   # the download etag (knn.md 2)
PREFIX = "vision_model."
FP16_MAX = 65504.0
FP16_TINY = 2.0 ** -14                     # smallest normal fp16
ARCH_KEYS = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_channels",
             "image_size", "patch_size", "hidden_act", "layer_norm_eps", "attention_dropout")


def vision_config(src):
    from transformers import SiglipVisionConfig
    raw = json.loads((src / "config.json").read_text(encoding="utf-8"))["vision_config"]
    resolved = SiglipVisionConfig.from_dict(dict(raw)).to_dict()
    config = dict(raw)
    config.update({key: resolved[key] for key in ARCH_KEYS})
    config["model_type"] = "siglip_vision_model"
    return config


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=MODELS / "siglip2-so400m-patch16-512")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-source-hash", action="store_true", help="do not hash the 4.5 GB source file")
    args = ap.parse_args(argv)
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.monotonic()
    src_file = args.src / "model.safetensors"
    source_sha = None if args.skip_source_hash else vt.sha256_file(src_file)
    if source_sha is not None and source_sha != SOURCE_SHA256:
        raise SystemExit(f"{src_file}: sha256 {source_sha} is not the {HF_NAME}@{REVISION[:8]} file {SOURCE_SHA256}")
    state, max_abs, n_values, n_subnormal, max_err = {}, 0.0, 0, 0, 0.0
    with safe_open(str(src_file), framework="pt") as handle:
        for key in sorted(k for k in handle.keys() if k.startswith(PREFIX)):
            w = handle.get_tensor(key)
            w32 = w.float()
            if not torch.isfinite(w32).all():
                raise SystemExit(f"{key}: non-finite values")
            peak = float(w32.abs().max())
            if peak >= FP16_MAX:
                raise SystemExit(f"{key}: max |w| {peak} does not fit fp16")
            half = w32.half()
            max_abs = max(max_abs, peak)
            nz = w32 != 0
            n_values += w32.numel()
            n_subnormal += int((nz & (w32.abs() < FP16_TINY)).sum())
            max_err = max(max_err, float((half.float() - w32).abs().max()))
            state[key] = half.contiguous()
    if not state:
        raise SystemExit(f"{src_file}: no tensor under {PREFIX}")
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / "model.safetensors"
    save_file(state, str(out_file), metadata={"format": "pt", "source": HF_NAME, "revision": REVISION,
                                               "dtype": "float16", "keys": PREFIX + "*"})
    config = vision_config(args.src)
    (args.out / "config.json").write_text(json.dumps(config, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    side = vt.write_sidecar(out_file, source=HF_NAME, revision=REVISION, source_file="model.safetensors",
                            source_sha256=source_sha or SOURCE_SHA256, source_sha256_checked=source_sha is not None,
                            dtype="float16", tensors=len(state))
    n_params = sum(t.numel() for t in state.values())
    del state

    t1 = time.monotonic()                     # the runtime's own build: config.json + strict load
    term_config = vt._vision_config(json.loads((args.out / "config.json").read_text(encoding="utf-8")), "config")
    model = vt.build_model("siglip", term_config, vt._load_state(out_file), "cpu", torch.float32)
    built = sum(p.numel() for p in model.parameters())
    del model
    with open(out_file, "rb") as handle:
        header = int(np.frombuffer(handle.read(8), dtype="<u8")[0])
    summary = {"out": str(out_file), "bytes": side["bytes"], "sha256": side["sha256"], "header_bytes": header,
               "config_bytes": (args.out / "config.json").stat().st_size, "tensors": side["tensors"],
               "params": n_params, "params_built_model": built, "max_abs_w": max_abs,
               "fp16_subnormal_share": n_subnormal / n_values, "max_abs_fp16_rounding": max_err,
               "source_sha256_checked": source_sha is not None, "export_sec": round(t1 - t0, 1),
               "strict_load_sec": round(time.monotonic() - t1, 1)}
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
