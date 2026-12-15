"""A tiny random-weight model of the same class as the competition base model, for CPU tests.

    .venv/bin/python -m kw.tiny_model [--out data/tiny_qwen3vl] [--force]

The architecture is the base model's config.json with the sizes shrunk (same model class, same
attention layout with grouped key/value heads, same DeepStack wiring, same vocabulary). The real
tokenizer, chat template and image-processor files are copied next to it, so every code path that
touches text or pixels behaves exactly as with the 4B model. Only the small JSON / tokenizer files
of 00_원자료/data/kwater-baseline/base_model are read; the two weight shards are never opened.

The weights are random (seed 0), so the model writes nonsense. It exists to run the training,
resume, merge and inference code end to end on a laptop. Re-running gives identical weights.
Dev-only (not shipped).
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from kw import paths

DEFAULT_OUT = paths.DATA / "tiny_qwen3vl"
BASE_MODEL = paths.BASELINE_DIR / "base_model"
SEED = 0

# Tokenizer, chat template and processor files. Never the weight shards or their index.
COPIED_FILES = (
    "chat_template.json",
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)

TEXT_OVERRIDES = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 3,          # at least one layer per DeepStack level (3)
    "num_attention_heads": 4,
    "num_key_value_heads": 1,        # 4:1 like the 4B model (32:8), so the grouped-attention path is exercised
    "head_dim": 16,
    "dtype": "float32",
}
# The three sections must fit in head_dim // 2 = 8 rotary frequencies (the 4B model: 24+20+20 = 64).
TINY_MROPE_SECTION = [4, 2, 2]
VISION_OVERRIDES = {
    "depth": 3,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_heads": 2,
    "out_hidden_size": 64,           # must equal the text hidden size
    "deepstack_visual_indexes": [0, 1, 2],
}


def tiny_config_dict(base_config):
    """The base model's config with the sizes shrunk; everything else (token ids, patch sizes) is kept."""
    cfg = json.loads(json.dumps(base_config))
    cfg["text_config"].update(TEXT_OVERRIDES)
    cfg["text_config"]["rope_scaling"] = dict(cfg["text_config"]["rope_scaling"], mrope_section=TINY_MROPE_SECTION)
    cfg["vision_config"].update(VISION_OVERRIDES)
    cfg.pop("transformers_version", None)
    return cfg


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_built(out=DEFAULT_OUT):
    out = Path(out)
    return (out / "config.json").is_file() and (out / "model.safetensors").is_file() and all(
        (out / name).is_file() for name in COPIED_FILES)


def build(out=DEFAULT_OUT, base_model=BASE_MODEL, force=False):
    """Create the tiny model folder. Returns a small report dict."""
    import torch
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    out, base_model = Path(out), Path(base_model)
    if is_built(out) and not force:
        return {"out": str(out), "built": False, "weights_sha256": _sha256(out / "model.safetensors")}
    config = Qwen3VLConfig(**tiny_config_dict(json.loads((base_model / "config.json").read_text(encoding="utf-8"))))
    torch.manual_seed(SEED)
    model = Qwen3VLForConditionalGeneration(config).to(torch.float32).eval()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    model.save_pretrained(out, safe_serialization=True)
    for name in COPIED_FILES:                     # after save_pretrained: the real generation_config.json wins
        shutil.copyfile(base_model / name, out / name)
    return {
        "out": str(out),
        "built": True,
        "parameters": sum(p.numel() for p in model.parameters()),
        "weights_sha256": _sha256(out / "model.safetensors"),
    }


def ensure(out=DEFAULT_OUT):
    """Build the tiny model if it is not there yet and return its folder (used by the tests)."""
    if not is_built(out):
        build(out)
    return Path(out)


# ----------------------------------------------------------------------------------------------
# Qwen3.5 (Q21 ②, transformers >= 5.2 only). Same idea: the config.json of Qwen/Qwen3.5-4B (no weights;
# see kw.qwen35.META_DIR) with the sizes shrunk, keeping the hybrid layer pattern (three Gated DeltaNet
# layers, then one full-attention layer), the output-gated attention, the partial interleaved M-RoPE,
# no DeepStack, the 248,320-token vocabulary and tied embeddings.

QWEN35_DEFAULT_OUT = paths.DATA / "tiny_qwen35"
QWEN35_COPIED_FILES = (
    "chat_template.jinja",
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)
QWEN35_TEXT_OVERRIDES = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 8,          # two blocks of (3 x linear_attention, full_attention), like the 4B pattern
    "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"],
    "num_attention_heads": 2,
    "num_key_value_heads": 1,        # grouped key/value heads like the 4B model (16:4)
    "head_dim": 32,                  # x partial_rotary_factor 0.25 = 8 rotary dims = 4 frequencies
    "linear_num_key_heads": 2,       # 1:2 like the 4B model (16:32)
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "dtype": "float32",
}
QWEN35_MROPE_SECTION = [2, 1, 1]     # sums to the 4 rotary frequencies (the 4B model: 11 + 11 + 10 = 32)
QWEN35_VISION_OVERRIDES = {
    "depth": 2,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_heads": 2,
    "out_hidden_size": 64,           # must equal the text hidden size
}


def qwen35_tiny_config_dict(base_config):
    """Qwen/Qwen3.5-4B's config.json with the sizes shrunk; token ids, patch and merge sizes are kept."""
    cfg = json.loads(json.dumps(base_config))
    text = cfg["text_config"]
    text.update(QWEN35_TEXT_OVERRIDES)
    text["rope_parameters"] = dict(text["rope_parameters"], mrope_section=QWEN35_MROPE_SECTION)
    cfg["vision_config"].update(QWEN35_VISION_OVERRIDES)
    cfg.pop("transformers_version", None)
    return cfg


def qwen35_is_built(out=QWEN35_DEFAULT_OUT):
    out = Path(out)
    return (out / "config.json").is_file() and (out / "model.safetensors").is_file() and all(
        (out / name).is_file() for name in QWEN35_COPIED_FILES)


def build_qwen35(out=QWEN35_DEFAULT_OUT, base_model=None, force=False):
    """Create the tiny Qwen3.5 folder (needs transformers >= 5.2). Returns a small report dict."""
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText

    from kw import qwen35
    out = Path(out)
    base_model = Path(base_model) if base_model else qwen35.META_DIR
    if qwen35_is_built(out) and not force:
        return {"out": str(out), "built": False, "weights_sha256": _sha256(out / "model.safetensors")}
    tiny = qwen35_tiny_config_dict(json.loads((base_model / "config.json").read_text(encoding="utf-8")))
    staging = out.with_name(out.name + ".tmp-config")
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "config.json").write_text(json.dumps(tiny, indent=2) + "\n", encoding="utf-8")
    config = AutoConfig.from_pretrained(str(staging), local_files_only=True)
    shutil.rmtree(staging)
    torch.manual_seed(SEED)
    model = AutoModelForImageTextToText.from_config(config).to(torch.float32).eval()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    model.save_pretrained(out)
    (out / "generation_config.json").unlink(missing_ok=True)    # the Hub repo has none either
    for name in QWEN35_COPIED_FILES:
        shutil.copyfile(base_model / name, out / name)
    return {
        "out": str(out),
        "built": True,
        "parameters": sum(p.numel() for p in model.parameters()),
        "weights_sha256": _sha256(out / "model.safetensors"),
    }


def ensure_qwen35(out=QWEN35_DEFAULT_OUT):
    """Build the tiny Qwen3.5 model if it is not there yet and return its folder (used by the tests)."""
    if not qwen35_is_built(out):
        build_qwen35(out)
    return Path(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description="CPU 테스트용 초소형 Qwen3-VL(무작위 가중치)을 만든다")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--base-model", type=Path, help="config.json 과 토크나이저 파일을 읽을 폴더")
    parser.add_argument("--force", action="store_true", help="이미 있어도 다시 만든다")
    parser.add_argument("--family", choices=("qwen3vl", "qwen35"), default="qwen3vl",
                        help="qwen35 = Qwen3.5 구조 (transformers 5.2 이상, 기본 폴더 data/tiny_qwen35)")
    args = parser.parse_args(argv)
    if args.family == "qwen35":
        report = build_qwen35(args.out or QWEN35_DEFAULT_OUT, args.base_model, args.force)
    else:
        report = build(args.out or DEFAULT_OUT, args.base_model or BASE_MODEL, args.force)
    state = "새로 만들었습니다" if report["built"] else "이미 있어 그대로 둡니다 (--force 로 다시 만들 수 있습니다)"
    print(f"초소형 모델: {report['out']} ({state})")
    if "parameters" in report:
        print(f"  파라미터 {report['parameters']:,}개")
    print(f"  model.safetensors sha256 {report['weights_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
