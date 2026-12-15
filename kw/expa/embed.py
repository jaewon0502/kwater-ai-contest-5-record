"""실험 A, step 1: frozen vision-encoder embeddings, cached as .npy. Dev-only (not shipped).

    .venv/bin/python -m kw.expa.embed list
    .venv/bin/python -m kw.expa.embed assets                       # check folders + licence, write inventory lines
    .venv/bin/python -m kw.expa.embed run --encoder siglip2-so400m-384 --source val
    .venv/bin/python -m kw.expa.embed run --encoder qwen3vl4b-tower --source kit10 --device cuda --dtype bfloat16 \
        --variant l4-bf16                                            # Colab L4 side of the Mac-vs-L4 check
    .venv/bin/python -m kw.expa.embed compare --encoder qwen3vl4b-tower --source kit10 --variant l4-bf16 \
        --probe data/expa/main/probe_qwen3vl4b-tower__lastmean_mergermean.npz   # standardised cosine, probability gap

Sources: val (data/val JPG re-encodes, the reference for every score), png (the PNG originals of the same
photos), kit10 (the organiser kit's 10 samples), bench200 (data/val/bench200).

One forward pass per encoder saves every feature type of that encoder (pooled output, patch-token
mean, ...) as float32. Nothing is centre-cropped. Photos are read by script only; no pixel ever
leaves this process. Rows follow data/val/idmap.csv order and are keyed by the 32-hex image_id.

Cache layout (git-ignored):
    data/emb/<encoder>@<revision[:8]>__<preprocessing tag>/<source>[@variant]/
        ids.json  meta.json  <feature>.npy
The reference run is float32; `--variant` names any other device/dtype run next to it.
"""

import os

# The interpolation with antialiasing used by SigLIP 2 NaFlex and DINOv2 has no MPS kernel; let it run on CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
import csv
import hashlib
import json
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kw.paths import BASELINE_DIR, DATA, KIT_SAMPLE_INPUT, MODELS, TRAIN_DIR, TRAIN_JSONL, VAL_DIR

EMB_DIR = DATA / "emb"
QWEN_MIN_PIXELS = 128 * 32 * 32      # the baseline's resolution window (scripts/common.py load_model)
QWEN_MAX_PIXELS = 384 * 32 * 32
QWEN_SHARD = "model-00002-of-00002.safetensors"   # every model.visual.* tensor lives in the second shard
QWEN_PREFIX = "model.visual."
# Q21 (8B base model): the vision tensors of Qwen3-VL-8B-Instruct are found through the shard index, so the
# 8B spec names the index file instead of one shard. Same image processor bytes as the 4B (colab/v1/q21a.json).
QWEN8B_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
QWEN_INDEX = "model.safetensors.index.json"
MPS_ABORT_GIB = 7.0                  # stop instead of pushing a 16 GiB Mac into swap


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    kind: str                  # which loader below
    hf_name: str
    revision: str
    license: str
    weights_dir: Path
    weights_file: str
    preproc_tag: str           # part of the cache key
    preproc: dict              # recorded in meta.json
    features: tuple
    batch_size: int
    use: str
    mps_ok: bool = True        # False: one tensor shape per photo makes the MPS buffer pool grow without bound
    blocked: str = ""          # non-empty: why these weights must not be downloaded or run (licence)

    @property
    def key(self):
        return f"{self.name}@{self.revision[:8]}__{self.preproc_tag}"

    @property
    def source_url(self):
        return "https://huggingface.co/" + self.hf_name


def _specs():
    siglip_fix = MODELS / "siglip2-so400m-patch16-384"
    siglip_nf = MODELS / "siglip2-so400m-patch16-naflex"
    dino = MODELS / "dinov2-with-registers-large"
    base = BASELINE_DIR / "base_model"
    specs = [
        EncoderSpec(
            name="qwen3vl4b-tower", kind="qwen", hf_name="Qwen/Qwen3-VL-4B-Instruct",
            revision="ebb281ec70b05090aa6165b016eac8ec08e71b17", license="Apache-2.0",
            weights_dir=base, weights_file=QWEN_SHARD, preproc_tag="px393216-fast",
            preproc={"processor": "Qwen2VLImageProcessorFast", "min_pixels": QWEN_MIN_PIXELS,
                     "max_pixels": QWEN_MAX_PIXELS, "aspect": "kept", "crop": "none"},
            features=("lastmean", "mergermean", "deep5mean", "deep11mean", "deep17mean"), batch_size=4, mps_ok=False,
            use="실험 A: 베이스라인 base_model 의 model.visual.* 만 읽어 이미지 임베딩 → 코드별 선형 분류"),
        # Q21: the vision tower of the 8B base model, for the A probe of the 8B fusion (the runtime hooks the
        # generation model's own tower, so an 8B submission needs a probe fitted on these features).
        # KW_MODELS_DIR=/content/models on Colab (session_q21a/b download the weights there).
        EncoderSpec(
            name="qwen3vl8b-tower", kind="qwen", hf_name="Qwen/Qwen3-VL-8B-Instruct",
            revision=QWEN8B_REVISION, license="Apache-2.0",
            weights_dir=MODELS / "Qwen3-VL-8B-Instruct", weights_file=QWEN_INDEX, preproc_tag="px393216-fast",
            preproc={"processor": "Qwen2VLImageProcessorFast", "min_pixels": QWEN_MIN_PIXELS,
                     "max_pixels": QWEN_MAX_PIXELS, "aspect": "kept", "crop": "none"},
            features=("lastmean", "mergermean"), batch_size=4, mps_ok=False,
            use="Q21 8B 융합: Qwen3-VL-8B 기반 모델의 model.visual.* 만 읽어 이미지 임베딩 → 코드별 선형 분류"),
        EncoderSpec(
            name="siglip2-so400m-384", kind="siglip_fix", hf_name="google/siglip2-so400m-patch16-384",
            revision="dd658faac399427308559e2c3ac1e99cbe43845d", license="Apache-2.0",
            weights_dir=siglip_fix, weights_file="model.safetensors", preproc_tag="stretch384-slow",
            preproc={"processor": "SiglipImageProcessor", "size": [384, 384], "aspect": "stretched", "crop": "none"},
            features=("pooled", "patchmean", "mid18mean"), batch_size=8,
            use="실험 A: 이미지 임베딩 → 코드별 선형 분류 (비전 타워만 읽음)"),
    ]
    for n in (576, 1024):
        specs.append(EncoderSpec(
            name=f"siglip2-so400m-naflex{n}", kind="siglip_naflex", hf_name="google/siglip2-so400m-patch16-naflex",
            revision="cc24074f717b612951c2dead130904ab9b65a81e", license="Apache-2.0",
            weights_dir=siglip_nf, weights_file="model.safetensors", preproc_tag=f"naflex{n}-slow",
            preproc={"processor": "Siglip2ImageProcessor", "max_num_patches": n, "aspect": "kept", "crop": "none"},
            features=("pooled", "patchmean"), batch_size=8 if n <= 576 else 4,
            use="실험 A: 종횡비를 유지한 이미지 임베딩 → 코드별 선형 분류 (비전 타워만 읽음)"))
    specs.append(EncoderSpec(
        name="dinov2-reg-large-448", kind="dinov2", hf_name="facebook/dinov2-with-registers-large",
        revision="e4c89a4e05589de9b3e188688a303d0f3c04d0f3", license="Apache-2.0",
        weights_dir=dino, weights_file="model.safetensors", preproc_tag="stretch448-nocrop-slow",
        preproc={"processor": "BitImageProcessor", "size": [448, 448], "aspect": "stretched",
                 "crop": "none (do_center_crop=False)"},
        features=("cls", "patchmean"), batch_size=8,
        use="실험 A: 자기지도 계열 이미지 임베딩 → 코드별 선형 분류"))
    # 실험 C (Q14, 01_리서치/17 candidate 1): SigLIP 2 So400m at a fixed 512x512, 1,024 patch tokens.
    specs.append(EncoderSpec(
        name="siglip2-so400m-512", kind="siglip_fix", hf_name="google/siglip2-so400m-patch16-512",
        revision="ceea1cba8130d8271436da4828633198c176a775", license="Apache-2.0",
        weights_dir=MODELS / "siglip2-so400m-patch16-512", weights_file="model.safetensors",
        preproc_tag="stretch512-slow",
        preproc={"processor": "SiglipImageProcessor", "size": [512, 512], "aspect": "stretched", "crop": "none"},
        features=("pooled", "patchmean", "mid18mean"), batch_size=4,
        use="실험 C(Q14): 분류 전용 후보 1. 이미지 임베딩 → 코드별 선형 분류 (비전 타워만 읽음)"))
    # 실험 C (Q14, 01_리서치/17 candidate 2): ConvNeXt V2 Large, ImageNet-22K fine-tuned at 384. The HF card
    # (written by the HF team) says apache-2.0, but the upstream repository releases its ImageNet pre-trained and
    # fine-tuned weights under CC-BY-NC 4.0 (README "License", LICENSE second part), and timm's copy of the upstream
    # 22K-384 weights is tagged cc-by-nc-4.0. Non-commercial weights: not downloaded, the specs stay blocked.
    convnext_block = ("CC-BY-NC 4.0 weights: github.com/facebookresearch/ConvNeXt-V2 README 'License' and LICENSE "
                      "(MIT code, CC-BY-NC 4.0 ImageNet pre-trained/fine-tuned models); timm copy of the "
                      "upstream weights tagged cc-by-nc-4.0. The HF card's apache-2.0 was written by the HF team. "
                      "Not downloaded (Q14 rule).")
    for size in (384, 512):
        specs.append(EncoderSpec(
            name=f"convnextv2-large-{size}", kind="convnextv2", hf_name="facebook/convnextv2-large-22k-384",
            revision="df688211cd93c25ff75b899bf7018cfd26fc840f", license="CC-BY-NC-4.0 (upstream weights)",
            weights_dir=MODELS / "convnextv2-large-22k-384", weights_file="model.safetensors",
            preproc_tag=f"stretch{size}-slow",
            preproc={"processor": "ConvNextImageProcessor", "size": [size, size], "aspect": "stretched",
                     "crop": "none (shortest_edge >= 384 warps without cropping)"},
            features=("gap4", "ms234"), batch_size=8,
            use="실험 C(Q14): 분류 전용 후보 2. 마지막 단계 전역 평균(gap4)과 2~4단계 전역 평균 연결(ms234)",
            blocked=convnext_block))
    return {s.name: s for s in specs}


SPECS = _specs()


# ----------------------------------------------------------------------------- photo lists

def val_items():
    """[(image_id, sample_id, jpg path)] in data/val/idmap.csv order: the evaluation-shaped JPG re-encodes."""
    rows = idmap_rows()
    where = {}
    for path in sorted(VAL_DIR.glob("fold*/images/*.jpg")):
        where.setdefault(path.stem, path)
    missing = [r["image_id"] for r in rows if r["image_id"] not in where]
    if missing:
        raise FileNotFoundError(f"{len(missing)} photos of idmap.csv have no JPG under data/val/fold*/images")
    return [(r["image_id"], r["sample_id"], where[r["image_id"]]) for r in rows]


def idmap_rows():
    with open(VAL_DIR / "idmap.csv", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def png_items():
    """The same photos and order as val_items(), but the PNG originals of the training set."""
    image_of = {}
    for line in TRAIN_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            image_of[rec["sample_id"]] = TRAIN_DIR / rec["image"]
    return [(r["image_id"], r["sample_id"], image_of[r["sample_id"]]) for r in idmap_rows()]


def kit_items():
    """The organiser kit's 10 sample photos (used for the Mac-versus-L4 feature check)."""
    ids = [json.loads(line)["image_id"]
           for line in (KIT_SAMPLE_INPUT / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return [(i, i, KIT_SAMPLE_INPUT / "images" / f"{i}.jpg") for i in ids]


def bench_items():
    """data/val/bench200: the fixed 200-photo timing set (a subset of the validation JPGs)."""
    folder = VAL_DIR / "bench200"
    sample_of = {r["image_id"]: r["sample_id"] for r in idmap_rows()}
    ids = [json.loads(line)["image_id"]
           for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return [(i, sample_of[i], folder / "images" / f"{i}.jpg") for i in ids]


SOURCES = {"val": val_items, "png": png_items, "kit10": kit_items, "bench200": bench_items}


def load_image(path):
    """RGB PIL image, EXIF orientation applied: the same two steps as the baseline's loader."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


# ----------------------------------------------------------------------------- encoders

def _vision_state(path, prefix, strip):
    """Read only the tensors under `prefix` from a safetensors file (the text tower / LLM is never loaded).
    `path` may also be a shard index (*.index.json): then every shard that holds a key under `prefix` is read."""
    from safetensors import safe_open
    path = Path(path)
    if path.name.endswith(".index.json"):
        weight_map = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted({shard for key, shard in weight_map.items() if key.startswith(prefix)})
        if not shards:
            raise KeyError(f"{path}: no tensor under {prefix!r}")
        state = {}
        for shard in shards:
            part = _vision_state(path.parent / shard, prefix, strip)
            if set(part) & set(state):
                raise KeyError(f"{path}: tensors repeated across shards")
            state.update(part)
        return state
    state = {}
    with safe_open(str(path), framework="pt") as handle:
        for key in sorted(handle.keys()):
            if key.startswith(prefix):
                state[key[len(prefix):] if strip else key] = handle.get_tensor(key)
    return state


class _Qwen:
    """Qwen3-VL vision tower alone. Features (4B widths): last-block token mean (1024), merger output mean
    (2560), and the three deepstack merger means (2560 each). The 8B tower gives 1152 / 4096 and its own
    deepstack indexes; only the features the spec lists are saved. There is no final norm after the last block."""

    def __init__(self, spec, device, dtype):
        import torch
        from transformers import AutoConfig, AutoImageProcessor
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        vcfg = AutoConfig.from_pretrained(spec.weights_dir, local_files_only=True).vision_config
        vcfg._attn_implementation = "sdpa"
        model = Qwen3VLVisionModel(vcfg)
        state = _vision_state(spec.weights_dir / spec.weights_file, QWEN_PREFIX, strip=True)
        model.load_state_dict(state, strict=True)
        self.n_params = sum(p.numel() for p in model.parameters())
        self.model = model.to(device=device, dtype=dtype).eval()
        self.processor = AutoImageProcessor.from_pretrained(
            spec.weights_dir, local_files_only=True, use_fast=True,
            min_pixels=spec.preproc["min_pixels"], max_pixels=spec.preproc["max_pixels"])
        self.processor.size = {"shortest_edge": spec.preproc["min_pixels"], "longest_edge": spec.preproc["max_pixels"]}
        self.device, self.dtype, self.torch = device, dtype, torch
        self.unit = vcfg.spatial_merge_size ** 2
        self.deep = tuple(vcfg.deepstack_visual_indexes)

    def __call__(self, images):
        torch = self.torch
        batch = self.processor(images=images, return_tensors="pt")
        grid = batch["image_grid_thw"]
        n_tok = grid.prod(-1).tolist()
        captured = {}
        hook = self.model.blocks[-1].register_forward_hook(lambda m, i, o: captured.__setitem__("last", o))
        try:
            with torch.inference_mode():
                merged, deepstack = self.model(batch["pixel_values"].to(self.device, self.dtype),
                                               grid_thw=grid.to(self.device))
        finally:
            hook.remove()
        merged_sizes = [n // self.unit for n in n_tok]
        out = {"lastmean": [t.float().mean(0) for t in torch.split(captured["last"], n_tok)],
               "mergermean": [t.float().mean(0) for t in torch.split(merged, merged_sizes)]}
        for index, feats in zip(self.deep, deepstack):
            out[f"deep{index}mean"] = [t.float().mean(0) for t in torch.split(feats, merged_sizes)]
        return {k: torch.stack(v).cpu().numpy() for k, v in out.items()}, n_tok


class _SiglipFix:
    """SigLIP 2 fixed resolution: MAP-head pooled output, patch mean after the final norm, layer-18 patch mean."""

    def __init__(self, spec, device, dtype):
        import torch
        from transformers import AutoConfig, SiglipImageProcessor, SiglipVisionModel
        vcfg = AutoConfig.from_pretrained(spec.weights_dir, local_files_only=True).vision_config
        model = SiglipVisionModel(vcfg)
        model.load_state_dict(_vision_state(spec.weights_dir / spec.weights_file, "vision_model.", strip=False),
                              strict=True)
        self.n_params = sum(p.numel() for p in model.parameters())
        self.model = model.to(device=device, dtype=dtype).eval()
        self.processor = SiglipImageProcessor.from_pretrained(spec.weights_dir, local_files_only=True)
        self.device, self.dtype, self.torch = device, dtype, torch

    def __call__(self, images):
        torch = self.torch
        batch = self.processor(images=images, return_tensors="pt")
        with torch.inference_mode():
            o = self.model(pixel_values=batch["pixel_values"].to(self.device, self.dtype), output_hidden_states=True)
        out = {"pooled": o.pooler_output, "patchmean": o.last_hidden_state.float().mean(1),
               "mid18mean": o.hidden_states[18].float().mean(1)}
        n_tok = [o.last_hidden_state.shape[1]] * len(images)
        return {k: v.float().cpu().numpy() for k, v in out.items()}, n_tok


class _SiglipNaflex:
    """SigLIP 2 NaFlex: aspect ratio kept, at most max_num_patches patches; the patch mean ignores padding."""

    def __init__(self, spec, device, dtype):
        import torch
        from transformers import AutoConfig, Siglip2ImageProcessor, Siglip2VisionModel
        vcfg = AutoConfig.from_pretrained(spec.weights_dir, local_files_only=True).vision_config
        model = Siglip2VisionModel(vcfg)
        model.load_state_dict(_vision_state(spec.weights_dir / spec.weights_file, "vision_model.", strip=False),
                              strict=True)
        self.n_params = sum(p.numel() for p in model.parameters())
        self.model = model.to(device=device, dtype=dtype).eval()
        self.processor = Siglip2ImageProcessor.from_pretrained(
            spec.weights_dir, local_files_only=True, max_num_patches=spec.preproc["max_num_patches"])
        self.device, self.dtype, self.torch = device, dtype, torch

    def __call__(self, images):
        torch = self.torch
        batch = self.processor(images=images, return_tensors="pt")
        mask = batch["pixel_attention_mask"].to(self.device)
        with torch.inference_mode():
            o = self.model(pixel_values=batch["pixel_values"].to(self.device, self.dtype),
                           pixel_attention_mask=mask, spatial_shapes=batch["spatial_shapes"].to(self.device))
        weight = mask.float().unsqueeze(-1)
        patchmean = (o.last_hidden_state.float() * weight).sum(1) / weight.sum(1)
        out = {"pooled": o.pooler_output, "patchmean": patchmean}
        return {k: v.float().cpu().numpy() for k, v in out.items()}, mask.sum(1).tolist()


class _Dinov2:
    """DINOv2-L/14 with registers at 448x448, stretched, no centre crop: CLS and patch mean (registers excluded)."""

    def __init__(self, spec, device, dtype):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        model = AutoModel.from_pretrained(spec.weights_dir, local_files_only=True, dtype=torch.float32)
        self.n_params = sum(p.numel() for p in model.parameters())
        self.n_skip = 1 + model.config.num_register_tokens
        self.model = model.to(device=device, dtype=dtype).eval()
        height, width = spec.preproc["size"]
        self.processor = AutoImageProcessor.from_pretrained(
            spec.weights_dir, local_files_only=True, use_fast=False, do_center_crop=False,
            size={"height": height, "width": width})
        self.device, self.dtype, self.torch = device, dtype, torch

    def __call__(self, images):
        torch = self.torch
        batch = self.processor(images=images, return_tensors="pt")
        with torch.inference_mode():
            o = self.model(pixel_values=batch["pixel_values"].to(self.device, self.dtype))
        patches = o.last_hidden_state[:, self.n_skip:]
        out = {"cls": o.pooler_output, "patchmean": patches.float().mean(1)}
        return {k: v.float().cpu().numpy() for k, v in out.items()}, [patches.shape[1]] * len(images)


class _ConvNextV2:
    """ConvNeXt V2 backbone (no classifier), square input, no crop. gap4: the pooled output (global average of
    the last stage, then the final LayerNorm). ms234: global averages of stages 2, 3 and 4 concatenated
    (stride 8, 16, 32), so the probe also sees the finer stages without any tiling."""

    def __init__(self, spec, device, dtype):
        import torch
        from transformers import AutoConfig, ConvNextImageProcessor, ConvNextV2Model
        cfg = AutoConfig.from_pretrained(spec.weights_dir, local_files_only=True)
        model = ConvNextV2Model(cfg)
        state = _vision_state(spec.weights_dir / spec.weights_file, "convnextv2.", strip=True)
        model.load_state_dict(state, strict=True)
        self.n_params = sum(p.numel() for p in model.parameters())
        self.model = model.to(device=device, dtype=dtype).eval()
        side = spec.preproc["size"][0]
        if side < 384:
            raise ValueError("ConvNextImageProcessor centre-crops below 384; this spec promises no crop")
        self.processor = ConvNextImageProcessor.from_pretrained(spec.weights_dir, local_files_only=True,
                                                                size={"shortest_edge": side})
        self.device, self.dtype, self.torch = device, dtype, torch

    def __call__(self, images):
        torch = self.torch
        batch = self.processor(images=images, return_tensors="pt")
        with torch.inference_mode():
            o = self.model(pixel_values=batch["pixel_values"].to(self.device, self.dtype), output_hidden_states=True)
        stages = o.hidden_states            # (embeddings, stage 1, stage 2, stage 3, stage 4), NCHW
        ms = torch.cat([stages[i].float().mean((2, 3)) for i in (2, 3, 4)], dim=1)
        out = {"gap4": o.pooler_output.float(), "ms234": ms}
        n_tok = [int(stages[4].shape[2] * stages[4].shape[3])] * len(images)
        return {k: v.cpu().numpy() for k, v in out.items()}, n_tok


LOADERS = {"qwen": _Qwen, "siglip_fix": _SiglipFix, "siglip_naflex": _SiglipNaflex, "dinov2": _Dinov2,
           "convnextv2": _ConvNextV2}


def pick_device(name=None, spec=None):
    import torch
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available() and (spec is None or spec.mps_ok):
        return "mps"
    return "cpu"


def _dtype(name):
    import torch
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def _peak_rss_gib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)


def _accel_mem_gib(device):
    import torch
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 2 ** 30
    if device.startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 2 ** 30
    return 0.0


# ----------------------------------------------------------------------------- cache

def cache_dir(spec, source, variant=None):
    return EMB_DIR / spec.key / (source if not variant else f"{source}@{variant}")


def load_cached(encoder, feature, source="val", variant=None):
    """(ids, sample_ids, float32 matrix) for one cached feature; raises FileNotFoundError when not embedded yet."""
    spec = SPECS[encoder]
    folder = cache_dir(spec, source, variant)
    ids = json.loads((folder / "ids.json").read_text(encoding="utf-8"))
    matrix = np.load(folder / f"{feature}.npy")
    if matrix.shape[0] != len(ids["image_ids"]) or matrix.dtype != np.float32:
        raise ValueError(f"{folder}: {feature}.npy does not match ids.json")
    return ids["image_ids"], ids["sample_ids"], matrix


def load_features(encoder, expr, source="val", variant=None):
    """Like load_cached(), but `expr` may join several feature names with '+': they are concatenated in that order."""
    parts = [load_cached(encoder, name, source, variant) for name in expr.split("+")]
    return parts[0][0], parts[0][1], np.concatenate([p[2] for p in parts], axis=1)


def cached_features(source="val"):
    """[(encoder, feature)] that are on disk for `source`, in registry order."""
    found = []
    for spec in SPECS.values():
        folder = cache_dir(spec, source)
        for feature in spec.features:
            if (folder / f"{feature}.npy").is_file() and (folder / "ids.json").is_file():
                found.append((spec.name, feature))
    return found


def read_meta(encoder, source="val", variant=None):
    return json.loads((cache_dir(SPECS[encoder], source, variant) / "meta.json").read_text(encoding="utf-8"))


def embed(encoder, source="val", device=None, dtype="float32", variant=None, limit=None, batch_size=None,
          log=sys.stderr):
    """Run one encoder over one photo list and write the cache. Returns the meta dict."""
    import torch
    spec = SPECS[encoder]
    if spec.blocked:
        raise SystemExit(f"{encoder}: blocked. {spec.blocked}")
    items = SOURCES[source]()
    if limit:
        items = items[:limit]
    device = pick_device(device, spec)
    torch.manual_seed(0)
    started = time.time()
    model = LOADERS[spec.kind](spec, device, _dtype(dtype))
    load_sec = time.time() - started
    size = batch_size or spec.batch_size
    chunks = {name: [] for name in spec.features}
    tokens, accel_peak = [], 0.0
    forward_started = time.time()
    for start in range(0, len(items), size):
        batch = items[start:start + size]
        feats, n_tok = model([load_image(path) for _, _, path in batch])
        for name in spec.features:
            chunks[name].append(feats[name].astype(np.float32))
        tokens.extend(int(n) for n in n_tok)
        now = _accel_mem_gib(device)
        accel_peak = max(accel_peak, now)
        if device == "mps":
            # MPS keeps a buffer pool per tensor shape; with one grid shape per photo it grew past 10 GiB
            # on this 16 GiB machine until the pool was emptied after every batch.
            torch.mps.empty_cache()
            if now > MPS_ABORT_GIB:
                raise MemoryError(f"MPS driver memory {now:.1f} GiB exceeds the {MPS_ABORT_GIB} GiB guard")
        done = start + len(batch)
        if log and (done % (size * 10) == 0 or done == len(items)):
            print(f"  {encoder} {source}: {done}/{len(items)}  {time.time() - forward_started:.0f}s  "
                  f"accel {now:.1f} GiB  rss-peak {_peak_rss_gib():.1f} GiB", file=log, flush=True)
    embed_sec = time.time() - forward_started

    folder = cache_dir(spec, source, variant)
    folder.mkdir(parents=True, exist_ok=True)
    dims = {}
    for name in spec.features:
        matrix = np.concatenate(chunks[name], axis=0)
        if not np.isfinite(matrix).all():
            raise FloatingPointError(f"{encoder}/{name}: non-finite values in the embedding")
        np.save(folder / f"{name}.npy", matrix)
        dims[name] = int(matrix.shape[1])
    ids = {"image_ids": [i for i, _, _ in items], "sample_ids": [s for _, s, _ in items]}
    (folder / "ids.json").write_text(json.dumps(ids, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = {
        "encoder": spec.name, "hf_name": spec.hf_name, "revision": spec.revision, "license": spec.license,
        "preproc": spec.preproc, "preproc_tag": spec.preproc_tag, "source": source, "variant": variant,
        "n_images": len(items), "features": dims, "device": device, "dtype": dtype, "batch_size": size,
        "vision_params": int(model.n_params), "tokens_mean": round(float(np.mean(tokens)), 1),
        "tokens_max": int(max(tokens)), "load_sec": round(load_sec, 2), "embed_sec": round(embed_sec, 2),
        "sec_per_image": round(embed_sec / len(items), 4), "peak_rss_gib": round(_peak_rss_gib(), 2),
        "accel_mem_peak_gib": round(accel_peak, 2), "torch": torch.__version__,
    }
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                                      encoding="utf-8")
    return meta


# ----------------------------------------------------------------------------- assets

def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _card_license(folder):
    """`license:` of the model card's front matter, or None."""
    card = folder / "README.md"
    if not card.is_file():
        return None
    lines = card.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("license:"):
            return line.split(":", 1)[1].strip()
    return None


def _download_record(folder, filename):
    """(revision, etag) that huggingface_hub wrote next to a `hf download --local-dir` file, or (None, None)."""
    meta = folder / ".cache" / "huggingface" / "download" / f"{filename}.metadata"
    if not meta.is_file():
        return None, None
    lines = meta.read_text(encoding="utf-8").splitlines()
    return (lines[0].strip(), lines[1].strip()) if len(lines) >= 2 else (None, None)


# Published LFS sha256 of the Qwen3-VL-4B-Instruct second shard at the pinned revision (01_리서치/16, section 10).
QWEN_SHARD_SHA256_ENDS = ("046296a2", "13d002a6")


def check_asset(spec):
    """Verify one encoder folder -> dict(ok, problems, sha256, ...). Reads files only."""
    folder, problems = spec.weights_dir, []
    needed = ["config.json", "preprocessor_config.json", spec.weights_file]
    for name in needed:
        if not (folder / name).is_file():
            problems.append(f"missing {name}")
    card = _card_license(folder)
    if (card or "").lower() != "apache-2.0":
        problems.append(f"model card license is {card!r}, expected apache-2.0")
    sha = _sha256(folder / spec.weights_file) if (folder / spec.weights_file).is_file() else None
    revision, etag = _download_record(folder, spec.weights_file)
    if spec.name == "qwen3vl8b-tower":
        # The 8B weights are checked file by file (sha256, sizes, licence) by colab/session_q21a/b.sh
        # against colab/v1/q21a.json; the index file has no published LFS hash.
        evidence = "colab/session_q21b.sh assets.json: four shard sha256, index total_size and README licence"
    elif spec.kind == "qwen":
        if sha and not (sha.startswith(QWEN_SHARD_SHA256_ENDS[0]) and sha.endswith(QWEN_SHARD_SHA256_ENDS[1])):
            problems.append("second shard sha256 differs from the published Qwen3-VL-4B-Instruct file")
        evidence = "base_model/README.md front matter 'license: apache-2.0'; shard 2 sha256 equals the official LFS hash"
    else:
        if revision != spec.revision:
            problems.append(f"downloaded revision {revision!r} is not the pinned {spec.revision}")
        if sha and etag and sha != etag:
            problems.append("weights sha256 differs from the hub etag recorded at download")
        evidence = ("model card front matter 'license: apache-2.0' at the pinned revision; "
                    "download metadata revision equals the pin; weights sha256 equals the hub LFS etag")
    return {"ok": not problems, "problems": problems, "sha256": sha, "card_license": card,
            "size_bytes": (folder / spec.weights_file).stat().st_size if sha else None, "evidence": evidence}


def record_assets(names=None, log=sys.stderr):
    """Check each encoder folder and append one assets-inventory line per distinct weights file."""
    from kw import explog
    from kw.paths import REPO
    seen, results = set(), {}
    for spec in SPECS.values():
        if names and spec.name not in names:
            continue
        if spec.blocked:
            results[spec.name] = {"ok": True, "skipped": "blocked: " + spec.blocked}
            print(f"{spec.name}: blocked, not checked ({spec.blocked})", file=log)
            continue
        ident = (spec.hf_name, spec.revision)
        result = results[spec.name] = check_asset(spec) if ident not in seen else {"ok": True, "skipped": "same weights"}
        if ident in seen:
            continue
        seen.add(ident)
        print(f"{spec.name}: {'OK' if result['ok'] else 'PROBLEM ' + '; '.join(result['problems'])}", file=log)
        if not result["ok"]:
            continue
        try:
            local = str(spec.weights_dir.relative_to(REPO))
        except ValueError:
            local = "00_원자료/data/kwater-baseline/base_model (organiser-provided, read-only)"
        explog.add_asset(
            kind="model", name=spec.hf_name + (" (vision tower only)" if spec.kind != "dinov2" else ""),
            source=spec.source_url, revision=spec.revision, license=spec.license, use=spec.use + " (dev, 맥 실험)",
            local_path=local, gated=False, license_evidence=result["evidence"],
            sha256={spec.weights_file: result["sha256"]}, size_bytes=result["size_bytes"])
    return results


# ----------------------------------------------------------------------------- Mac-versus-L4 comparison

def compare(encoder, source, variant, probe_path=None, log=sys.stdout):
    """Reference cache versus a `--variant` cache of the same photos.

    Raw cosine is useless for the Qwen tower (one channel dominates), so features are standardised with the
    probe's mean/std first. Returns per-feature worst cosine and, with a probe, the largest probability gap.
    """
    spec = SPECS[encoder]
    model = None
    if probe_path:
        from kw.expa import probe as probe_mod
        model = probe_mod.load_model(probe_path)
    report = {}
    if model is not None:
        expr = dict(tuple(pair) for pair in model["inputs"])[encoder]
        ids_a, _, a = load_features(encoder, expr, source)
        ids_b, _, b = load_features(encoder, expr, source, variant)
        if ids_a != ids_b:
            raise ValueError("the two caches list different photos")
        if len(model["inputs"]) != 1:
            raise ValueError("compare handles probes over a single encoder")
        za, zb = probe_mod.standardise(a, model), probe_mod.standardise(b, model)
        pa, pb = probe_mod.apply_probe(a, model), probe_mod.apply_probe(b, model)
        da, db = probe_mod.decide(pa, model["thresholds"]), probe_mod.decide(pb, model["thresholds"])
        report["probe:" + expr] = {
            "standardised_cosine_min": float(row_cosine(za, zb).min()),
            "prob_gap_max": float(np.abs(pa - pb).max()),
            "prob_gap_max_per_code": {c: float(g) for c, g in zip(model["codes"], np.abs(pa - pb).max(0))},
            "photos_with_changed_codes": int((da != db).any(1).sum()), "n": len(ids_a)}
    for feature in spec.features:
        ids_a, _, a = load_cached(encoder, feature, source)
        ids_b, _, b = load_cached(encoder, feature, source, variant)
        if ids_a != ids_b:
            raise ValueError("the two caches list different photos")
        mean, std = a.mean(0), a.std(0) + 1e-6
        report[feature] = {"selfstandardised_cosine_min": float(row_cosine((a - mean) / std, (b - mean) / std).min()),
                           "abs_gap_over_std_max": float((np.abs(a - b) / std).max()), "n": len(ids_a)}
    if log:
        print(json.dumps(report, ensure_ascii=False, indent=1), file=log)
    return report


def row_cosine(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


# ----------------------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kw.expa.embed", description="실험 A 임베딩을 뽑아 캐시에 저장한다.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="인코더와 캐시 상태를 보여 준다")
    p_assets = sub.add_parser("assets", help="인코더 폴더와 라이선스를 확인하고 자산 목록에 적는다")
    p_assets.add_argument("--encoder", nargs="*", default=None)
    p_run = sub.add_parser("run", help="인코더 하나로 임베딩을 뽑는다")
    p_run.add_argument("--encoder", required=True, choices=sorted(SPECS))
    p_run.add_argument("--source", default="val", choices=sorted(SOURCES))
    p_run.add_argument("--device", default=None)
    p_run.add_argument("--dtype", default="float32", choices=("float32", "float16", "bfloat16"))
    p_run.add_argument("--variant", default=None, help="기준 실행(float32)과 따로 저장할 때 붙이는 이름")
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--batch-size", type=int, default=None)
    p_run.add_argument("--no-log", action="store_true", help="실험 기록(experiments/log.jsonl)을 남기지 않는다")
    p_cmp = sub.add_parser("compare", help="같은 사진의 두 캐시(예: 맥과 L4)를 비교한다")
    p_cmp.add_argument("--encoder", required=True, choices=sorted(SPECS))
    p_cmp.add_argument("--source", default="kit10", choices=sorted(SOURCES))
    p_cmp.add_argument("--variant", required=True)
    p_cmp.add_argument("--probe", default=None)
    args = parser.parse_args(argv)

    if args.cmd == "list":
        for spec in SPECS.values():
            state = {s: (cache_dir(spec, s) / "meta.json").is_file() for s in sorted(SOURCES)}
            print(f"{spec.key}  features={','.join(spec.features)}  cached={state}"
                  + ("  BLOCKED (licence)" if spec.blocked else ""))
        return 0
    if args.cmd == "assets":
        results = record_assets(args.encoder)
        return 0 if all(r["ok"] for r in results.values()) else 1
    if args.cmd == "run":
        if args.dtype != "float32" and not args.variant:
            parser.error("float32 가 기준 실행입니다. 다른 dtype 은 --variant 이름을 붙여 따로 저장하세요.")
        if args.limit and not args.variant:
            args.variant = f"limit{args.limit}"          # a partial run must never replace the reference cache
        meta = embed(args.encoder, args.source, args.device, args.dtype, args.variant, args.limit, args.batch_size)
        print(json.dumps(meta, ensure_ascii=False, indent=1, sort_keys=True))
        if not args.no_log and not args.limit:
            from kw import explog
            explog.append(
                experiment="expA_embed", seed=0, split=None, duration_sec=meta["load_sec"] + meta["embed_sec"],
                config={"encoder": SPECS[args.encoder].key, "source": args.source, "variant": args.variant,
                        "device": meta["device"], "dtype": meta["dtype"], "batch_size": meta["batch_size"],
                        "preproc": meta["preproc"], "features": meta["features"]},
                scores={"n_images": meta["n_images"], "sec_per_image": meta["sec_per_image"],
                        "embed_sec": meta["embed_sec"], "load_sec": meta["load_sec"],
                        "peak_rss_gib": meta["peak_rss_gib"], "accel_mem_peak_gib": meta["accel_mem_peak_gib"],
                        "tokens_mean": meta["tokens_mean"]},
                notes="실험 A 임베딩 추출 (점수 없음, 시간·메모리 기록)")
        return 0
    compare(args.encoder, args.source, args.variant, args.probe)
    return 0


if __name__ == "__main__":
    sys.exit(main())
