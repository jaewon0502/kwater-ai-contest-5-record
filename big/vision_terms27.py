"""Per-photo vision terms of the p10 blend: the kNN log-odds K_c and the classifier log-odds C_c (big/knobs.py docstring).

    terms, stats = compute_terms([(image_id, path), ...], knobs, root)
    terms[image_id] = {"knn": [8 floats], "classifier": [8 floats]}     MAJOR_CODES order; a term a photo misses is absent

Called once by big/exl3gen.py prepare_run, after the 27B is loaded (so exllamav3 has set up Triton's cache before
transformers is imported), with a deadline of max(60 s, 3 x the knobs plan "terms"); the SigLIP2 tower, then each
classifier member, one model on the GPU at a time, freed afterwards. GPU memory next to the loaded 27B and its cache is
not measured yet (stats["cuda"]). Never raises an Exception: a photo that fails gets no entry for that term; a term whose files do
not load is off for every photo, with a note in stats["notes"]. Without "knn" and "classifier" in the knobs nothing
is imported or read. torch and transformers are imported only once a term's files have passed their checks.
Runtime libraries only (the organiser image: Python 3.12, torch 2.11, transformers 4.52.4, safetensors, pillow 11.3,
numpy; timm 1.0.15 for an eva02 classifier member only): no onnxruntime, scikit-learn or peft.

Photos are decoded once (a thread pool) and resized once per (size, resample) any loaded model needs; each model then
normalises its own copy, so every model sees exactly the slow-processor arithmetic of its preprocessing:
    ImageOps.exif_transpose(im).convert("RGB")          (pixel-identical fallback when the EXIF block cannot be rewritten)
    PIL resize((S, S), resample, reducing_gap=None)     stretched, no crop
    x = float32(float64(u8) * (1/255)); (x - mean) / std in float32; CHW
That is transformers' SiglipImageProcessor / BitImageProcessor (use_fast=False) path (knn.md section 2).

kNN (knobs "knn": corpus, tower, k, temp, eps)
  corpus .npz (write_corpus): emb float32 (n, D) L2-normalised rows; y uint8 (n, 8) in MAJOR_CODES order; image_ids (n,)
      str; codes (8,) str; meta = a JSON string ({"format": "kw_knn_v1", source paths and sha256, ...}).
  tower folder: config.json = the SigLIP vision_config (google/siglip2-so400m-patch16-512 @ ceea1cba..., hidden_size and
      image_size explicit), model.safetensors = the vision_model.* tensors (fp16). SiglipVisionModel(config), strict load.
  e = pooler_output (the MAP head), L2-normalised; s = corpus . e (float64); the top k rows by s (all rows when k > n,
  ties to the lower row); a = exp((s - s_max) / temp); Q = sum a y / sum a; K = lg(eps + (1 - 2 eps) Q) with
  lg(p) = log(p / (1 - p)), p clipped to [1e-6, 1 - 1e-6] (e1.py lg; the clip is inactive for eps >= 1e-6).
  exclude_ids ("self", or {query image_id: corpus image_ids}) drops corpus rows per query: OOF validation only.

classifier (knobs "classifier": manifest), the manifest (format kw_cls_v1):
  {"format": "kw_cls_v1", "codes": [the 8 MAJOR_CODES], "combine": "mean_logit", "members": [
     {"name": "s0", "backbone": "siglip" | "dinov2_reg", "vision_config": {transformers config dict},
      "preproc": {"size": 512, "resample": "bilinear" | "bicubic", "mean": [3], "std": [3], "aspect": "stretched"},
      "feature": "pooled" | "cls_mean", "weights": "cls/s0.safetensors", "sha256": "<hex of the weights file>"}]}
  weights: a path relative to the submission folder, like every knobs path. The file holds the backbone's own
      state_dict keys (SiglipVisionModel: vision_model.*; Dinov2WithRegistersModel: embeddings.*, encoder.*,
      layernorm.*; a "backbone." prefix on every one of them is stripped) plus head.weight (8, F) and head.bias (8).
  feature "pooled"  : pooler_output (SigLIP: the MAP head; DINOv2: the final-norm CLS token), F = hidden_size.
          "cls_mean": concat(pooler_output, the mean of last_hidden_state over the patch tokens), F = 2 * hidden_size;
                      the mean leaves out DINOv2's CLS and register tokens (SigLIP has none: every token).
  member logits = feature @ head.weight.T + head.bias (float64); C = the mean over members. Every weights file is
  checked against its sha256 (and every head shape) before any model runs: a mismatch turns the classifier off. A
  photo any member fails on gets no classifier entry.

kw_cls_v2 (tools/build_cls_manifest.py) adds: top keys "none_head" (a 9th head row kept apart as classifier_none) and
"tta" (["id"] or ["id", "hflip"]: logits averaged over the photo and its mirror); member key "quant" ("fp16" or "int8",
_load_state); backbones "convnext" (transformers ConvNextModel, feature "pooled" only, F = hidden_sizes[-1]) and
"eva02" (timm, feature "pooled" only). An eva02 member's "vision_config" is
  {"framework": "timm", "timm_version": "1.0.15", "model_name": "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
   "create_kwargs": {"num_classes": 0}, "feature_dim": 1024}
built as timm.create_model(model_name, pretrained=False, **create_kwargs) (no download, random init the strict load
overwrites), only when the installed timm is that version exactly (EVA's rotary embedding is a non-persistent buffer
timm rebuilds in code); its input size must be preproc.size. Feature = forward_head(forward_features(x),
pre_logits=True) (patch-token mean, fc_norm), F = feature_dim. Casts keep the rotary buffers in float32 (TimmPooled),
as in training (float32 weights under bf16 autocast; Attention casts q, k back with type_as(v)). timm is imported only
when an eva02 member is built.

A file next to which a sidecar <name>.sha256.json ({"sha256", "bytes"}) exists is checked against it (corpus.npz,
model.safetensors); a mismatch turns that term off, a missing sidecar is a note.
"""
import contextlib
import gc
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from big.knobs import KNN_DEFAULTS
from kw.rt.codes import MAJOR_CODES

CORPUS_FORMAT = "kw_knn_v1"
CLS_FORMAT = "kw_cls_v1"
CORPUS_KEYS = ("emb", "y", "image_ids", "codes", "meta")
P_CLIP = 1e-6                                   # e1.py lg: log-odds of p clipped to [1e-6, 1 - 1e-6]
BATCH_SIZE = 16
DECODE_WORKERS = 4
NORM_TOL = 1e-3                                 # corpus rows must be unit vectors within this
SIGLIP_MEAN = SIGLIP_STD = (0.5, 0.5, 0.5)      # preprocessor_config.json of siglip2-so400m-patch16-512
RESAMPLE = {"bilinear": 2, "bicubic": 3}        # PIL.Image.BILINEAR / BICUBIC (the processors' resample=2 / 3)
BACKBONES = {"siglip": ("SiglipVisionConfig", "SiglipVisionModel"),
             "dinov2_reg": ("Dinov2WithRegistersConfig", "Dinov2WithRegistersModel"),
             "convnext": ("ConvNextConfig", "ConvNextModel")}          # kw_cls_v2 only (ConvNeXt V1, transformers)
TIMM_BACKBONES = {"eva02": "eva02_"}    # kw_cls_v2 only: timm backbone -> the prefix its model_name must have
TIMM_CONFIG_KEYS = {"framework", "timm_version", "model_name", "create_kwargs", "feature_dim"}
TIMM_RESERVED = {"pretrained", "pretrained_cfg", "pretrained_cfg_overlay", "pretrained_strict", "checkpoint_path",
                 "cache_dir", "features_only", "scriptable", "exportable", "no_jit"}      # would load files or change
CLS_FORMATS = ("kw_cls_v1", "kw_cls_v2")                                               # the module's output
TTA_VIEWS = ("id", "hflip")
INT8_SCALE = ".__scale__"        # kw_cls_v2 int8 storage: <key> int8 + <key>.__scale__ float32, one scale per row
FEATURES = ("pooled", "cls_mean")
HEAD_KEYS = ("head.weight", "head.bias")
_EXIF_METHODS = {2: "FLIP_LEFT_RIGHT", 3: "ROTATE_180", 4: "FLIP_TOP_BOTTOM", 5: "TRANSPOSE", 6: "ROTATE_270",
                 7: "TRANSVERSE", 8: "ROTATE_90"}


class TermOff(Exception):
    """A term's files are missing or outside the contract: the term is off for every photo."""


def _why(exc):
    return f"{type(exc).__name__}: {exc}"[:240]


# ----------------------------------------------------------------------------- files

def sha256_file(path, chunk=1 << 23):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sidecar_path(path):
    path = Path(path)
    return path.with_name(path.name + ".sha256.json")


def write_sidecar(path, **extra):
    """<path>.sha256.json: {"file", "bytes", "sha256", **extra}. Returns that dict."""
    path = Path(path)
    info = dict(extra, file=path.name, bytes=path.stat().st_size, sha256=sha256_file(path))
    sidecar_path(path).write_text(json.dumps(info, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return info


def verify_sidecar(path):
    """None without a sidecar; the sha256 when the file matches it; TermOff otherwise."""
    path, side = Path(path), sidecar_path(path)
    if not side.is_file():
        return None
    try:
        info = json.loads(side.read_text(encoding="utf-8"))
        want, size = str(info["sha256"]).lower(), int(info["bytes"])
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise TermOff(f"{side.name} unreadable ({_why(exc)})")
    if path.stat().st_size != size:
        raise TermOff(f"{path.name}: {path.stat().st_size} bytes, its sidecar says {size}")
    got = sha256_file(path)
    if got != want:
        raise TermOff(f"{path.name}: sha256 {got[:16]}.. differs from its sidecar's {want[:16]}..")
    return got


def _inside(root, rel, what):
    if not isinstance(rel, str) or not rel or rel.startswith("/") or ".." in Path(rel).parts:
        raise TermOff(f"{what}: a relative path inside the submission folder, not {rel!r}")
    path = Path(root) / rel
    if not path.exists():
        raise TermOff(f"{what}: {rel} is not in the submission folder")
    return path


def lg(p):
    """e1.py's log-odds: p clipped to [1e-6, 1 - 1e-6], float64."""
    p = np.clip(np.asarray(p, dtype=np.float64), P_CLIP, 1.0 - P_CLIP)
    return np.log(p / (1.0 - p))


def write_corpus(path, emb, y, image_ids, meta):
    """Write the kNN corpus (rows L2-normalised here, in float64, stored float32) and its sidecar; read it back through
    the runtime's own check. Returns the sidecar dict."""
    emb = np.asarray(emb, dtype=np.float64)
    if emb.ndim != 2 or not len(emb) or not np.isfinite(emb).all():
        raise ValueError("emb: a finite (n, D) matrix")
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    if (norms <= 0).any():
        raise ValueError("emb: a zero row")
    y = np.asarray(y)
    if y.shape != (len(emb), len(MAJOR_CODES)) or not np.isin(y, (0, 1)).all():
        raise ValueError(f"y: ({len(emb)}, {len(MAJOR_CODES)}) of 0/1")
    ids = [str(i) for i in image_ids]
    if len(ids) != len(emb) or len(set(ids)) != len(ids):
        raise ValueError("image_ids: one distinct id per row")
    meta = dict(meta, format=CORPUS_FORMAT, n=len(ids), dim=int(emb.shape[1]), codes=list(MAJOR_CODES))
    path = Path(path)
    with open(path, "wb") as handle:           # a handle: np.savez would append .npz to a str path
        np.savez(handle, emb=(emb / norms).astype(np.float32), y=y.astype(np.uint8),
                 image_ids=np.array(ids, dtype=str), codes=np.array(MAJOR_CODES, dtype=str),
                 meta=np.array(json.dumps(meta, sort_keys=True, ensure_ascii=True)))
    read_corpus(path)
    return write_sidecar(path, n=len(ids), dim=int(emb.shape[1]), format=CORPUS_FORMAT)


def read_corpus(path):
    """{"emb": float32 (n, D), "y": float64 (n, 8), "image_ids": [str], "meta": dict}; TermOff on anything else."""
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = sorted(set(CORPUS_KEYS) - set(data.files))
            if missing:
                raise TermOff(f"corpus: missing arrays {missing}")
            emb, y, ids, codes, meta = (data[key] for key in CORPUS_KEYS)
    except TermOff:
        raise
    except Exception as exc:
        raise TermOff(f"corpus unreadable ({_why(exc)})")
    if emb.dtype != np.float32 or emb.ndim != 2 or not len(emb) or not np.isfinite(emb).all():
        raise TermOff("corpus emb: a finite float32 (n, D) matrix")
    if np.abs(np.linalg.norm(emb.astype(np.float64), axis=1) - 1.0).max() > NORM_TOL:
        raise TermOff("corpus emb: rows are not L2-normalised")
    if y.shape != (len(emb), len(MAJOR_CODES)) or y.dtype.kind not in "biuf" or not np.isfinite(y).all() \
            or y.min() < 0 or y.max() > 1:
        raise TermOff(f"corpus y: ({len(emb)}, {len(MAJOR_CODES)}) in [0, 1]")
    if [str(c) for c in codes.tolist()] != list(MAJOR_CODES):
        raise TermOff("corpus codes: not the MAJOR_CODES order")
    ids = [str(i) for i in ids.tolist()] if ids.ndim == 1 else []
    if len(ids) != len(emb) or len(set(ids)) != len(ids):
        raise TermOff("corpus image_ids: one distinct id per row")
    try:
        meta = json.loads(str(meta.item()))
    except Exception as exc:
        raise TermOff(f"corpus meta: not a JSON string ({_why(exc)})")
    if not isinstance(meta, dict) or meta.get("format") != CORPUS_FORMAT:
        raise TermOff(f"corpus meta: format {CORPUS_FORMAT} required")
    return {"emb": emb, "y": y.astype(np.float64), "image_ids": ids, "meta": meta}


def _read_json(path, what):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise TermOff(f"{what} unreadable ({_why(exc)})")
    if not isinstance(data, dict):
        raise TermOff(f"{what}: a JSON object")
    return data


def _vision_config(data, what):
    """The vision config dict (a full SiglipConfig's vision_config is accepted), hidden_size and image_size explicit."""
    if isinstance(data.get("vision_config"), dict):
        data = data["vision_config"]
    for key in ("hidden_size", "image_size"):
        if not isinstance(data.get(key), int) or isinstance(data.get(key), bool) or data[key] < 1:
            raise TermOff(f"{what}: {key} must be a positive int")
    return dict(data)


# ----------------------------------------------------------------------------- photos

def _orient(im):
    """What ImageOps.exif_transpose gives, pixel for pixel, for an image whose EXIF block it cannot rewrite."""
    from PIL import Image
    try:
        orientation = im.getexif().get(0x0112, 1)
    except Exception:
        orientation = 1
    name = _EXIF_METHODS.get(orientation) if isinstance(orientation, int) else None
    return im.transpose(getattr(Image.Transpose, name)) if name else im


def load_rgb(path):
    """The photo with its EXIF orientation applied, RGB (kw.expa.embed.load_image, kw.rt.vlm.load_image)."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        try:
            turned = ImageOps.exif_transpose(im)
        except Exception:
            im.load()
            turned = _orient(im)
        return turned.convert("RGB")


def resize_u8(im, size, resample):
    """(size, size, 3) uint8: PIL resize, stretched, reducing_gap=None (transformers.image_transforms.resize)."""
    out = im.resize((int(size), int(size)), resample=RESAMPLE[resample], reducing_gap=None)
    return np.asarray(out, dtype=np.uint8)


def normalise(u8, mean, std):
    """(3, S, S) float32: rescale through float64 then cast (rescale), (x - mean) / std in float32 (normalize)."""
    x = (u8.astype(np.float64) * (1 / 255)).astype(np.float32)
    x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def preprocess(im, size, resample, mean, std):
    """One RGB PIL image -> the (3, size, size) float32 pixel_values row of the slow image processor."""
    return normalise(resize_u8(im, size, resample), mean, std)


def decode_items(items, keys, workers=None, deadline=None):
    """({image_id: {key: uint8 (S, S, 3)}}, {image_id: why}) for keys = [(size, resample)]; each photo decoded once."""
    def one(path):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("deadline")
        im = load_rgb(path)
        try:
            return {key: resize_u8(im, *key) for key in keys}
        finally:
            im.close()

    decoded, failures = {}, {}
    workers = max(1, int(workers or min(DECODE_WORKERS, os.cpu_count() or 1)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(image_id, pool.submit(one, path)) for image_id, path in items]
        for image_id, future in futures:
            try:
                decoded[image_id] = future.result()
            except Exception as exc:
                failures[image_id] = _why(exc)
    return decoded, failures


# ----------------------------------------------------------------------------- models

def resolve_device(device=None, dtype=None):
    """(device str, torch dtype): cuda fp16 when available, cpu fp32 otherwise; dtype names or torch dtypes."""
    import torch
    dev = str(device) if device else ("cuda" if torch.cuda.is_available() else "cpu")
    if dtype is None:
        dt = torch.float16 if dev.startswith("cuda") else torch.float32
    elif isinstance(dtype, torch.dtype):
        dt = dtype
    else:
        names = {"float16": torch.float16, "fp16": torch.float16, "half": torch.float16, "bfloat16": torch.bfloat16,
                 "bf16": torch.bfloat16, "float32": torch.float32, "fp32": torch.float32, "float": torch.float32}
        dt = names[str(dtype).replace("torch.", "")]
    return dev, dt


def _no_init():
    """transformers' no_init_weights (4.52 and 4.57): skip the random init the strict load overwrites anyway."""
    try:
        from transformers.modeling_utils import no_init_weights
        return no_init_weights()
    except Exception:
        return contextlib.nullcontext()


class _Pooled:
    def __init__(self, pooled):
        self.pooler_output = pooled


class TimmPooled:
    """A timm model behind the call embed_rows makes: model(pixel_values=x).pooler_output is
    forward_head(forward_features(x), pre_logits=True). to() / float() cast the model, then put back float32 copies of
    the rotary-embedding buffers (model.rope: non-persistent, built by timm in float32), so a float16 member computes
    the rotary product in float32 as training did."""

    def __init__(self, model):
        self.model = model
        rope = getattr(model, "rope", None)
        self.keep = {}
        if rope is not None:
            for name, buf in rope.named_buffers():
                if buf is not None and buf.is_floating_point():
                    self.keep[name] = buf.detach().to(device="cpu").float().clone()

    def __call__(self, pixel_values):
        m = self.model
        return _Pooled(m.forward_head(m.forward_features(pixel_values), pre_logits=True))

    def to(self, device=None, dtype=None):
        kwargs = {k: v for k, v in (("device", device), ("dtype", dtype)) if v is not None}
        if kwargs:
            self.model.to(**kwargs)
        if self.keep:
            rope = self.model.rope
            dev = next(self.model.parameters()).device
            for name, buf in self.keep.items():
                path, _, leaf = name.rpartition(".")
                (rope.get_submodule(path) if path else rope)._buffers[leaf] = buf.to(device=dev)
        return self

    def float(self):
        import torch
        return self.to(dtype=torch.float32)

    def eval(self):
        self.model.eval()
        return self


def _timm_config(data, what, backbone):
    """An eva02 member's vision_config (module docstring): the timm build recipe, checked without importing timm."""
    extra = sorted(set(data) - TIMM_CONFIG_KEYS)
    if extra:
        raise TermOff(f"{what}: keys outside the timm recipe {extra}")
    if data.get("framework") != "timm":
        raise TermOff(f"{what}: framework 'timm'")
    name, version, kwargs, dim = (data.get(k) for k in ("model_name", "timm_version", "create_kwargs", "feature_dim"))
    if not isinstance(name, str) or not name.startswith(TIMM_BACKBONES[backbone]):
        raise TermOff(f"{what}: model_name starting with {TIMM_BACKBONES[backbone]!r}")
    if not isinstance(version, str) or not version:
        raise TermOff(f"{what}: timm_version")
    if not isinstance(dim, int) or isinstance(dim, bool) or dim < 1:
        raise TermOff(f"{what}: feature_dim a positive int")
    if not isinstance(kwargs, dict) or kwargs.get("num_classes") != 0 or isinstance(kwargs.get("num_classes"), bool):
        raise TermOff(f"{what}: create_kwargs with num_classes 0 (the head is the manifest's)")
    reserved = sorted(set(kwargs) & TIMM_RESERVED)
    if reserved:
        raise TermOff(f"{what}: create_kwargs {reserved} not allowed")
    for key, value in kwargs.items():
        values = value if isinstance(value, list) else [value]
        if not all(v is None or isinstance(v, (bool, int, float, str)) for v in values):
            raise TermOff(f"{what}: create_kwargs.{key} must be a JSON scalar or a list of them")
    return {"framework": "timm", "model_name": name, "timm_version": version, "create_kwargs": dict(kwargs),
            "feature_dim": dim}


def _build_timm(config, state, device, dtype, size):
    """TimmPooled of timm.create_model(model_name, pretrained=False, **create_kwargs), cast, strict load, eval, moved."""
    import timm
    if timm.__version__ != config["timm_version"]:
        raise TermOff(f"timm {timm.__version__} is not the manifest's {config['timm_version']}")
    model = timm.create_model(config["model_name"], pretrained=False, **config["create_kwargs"])
    img = getattr(getattr(model, "patch_embed", None), "img_size", None)
    if size is not None and img is not None and tuple(img) != (size, size):
        raise TermOff(f"{config['model_name']}: input {tuple(img)} is not preproc.size {size}")
    if int(getattr(model, "num_features", -1)) != config["feature_dim"]:
        raise TermOff(f"{config['model_name']}: num_features {getattr(model, 'num_features', None)} != feature_dim "
                      f"{config['feature_dim']}")
    wrapped = TimmPooled(model).to(dtype=dtype)
    model.load_state_dict(state, strict=True)
    return wrapped.to(device=device).eval()


def build_model(backbone, config, state, device, dtype, size=None):
    """SiglipVisionModel / Dinov2WithRegistersModel / ConvNextModel from a config dict, strict state load, eval, on
    device in dtype. Built on the CPU without random init, cast, loaded, then moved: no download, no from_pretrained.
    A timm backbone (eva02) goes through _build_timm (size: the member's preproc.size)."""
    if backbone in TIMM_BACKBONES:
        return _build_timm(config, state, device, dtype, size)
    import transformers
    config_cls, model_cls = (getattr(transformers, name) for name in BACKBONES[backbone])
    cfg = config_cls.from_dict(dict(config))
    with _no_init():
        model = model_cls(cfg)
    model.to(dtype=dtype)
    model.load_state_dict(state, strict=True)
    return model.to(device=device).eval()


def n_skip_tokens(backbone, model):
    """Leading non-patch tokens of last_hidden_state: DINOv2's CLS and registers; SigLIP has none."""
    if backbone == "dinov2_reg":
        return 1 + int(getattr(model.config, "num_register_tokens", 0))
    return 0


def _feature(out, feature, n_skip, torch):
    pooled = out.pooler_output.float()
    if feature == "pooled":
        return pooled
    return torch.cat([pooled, out.last_hidden_state[:, n_skip:].float().mean(dim=1)], dim=1)


def embed_rows(model, ids, decoded, key, mean, std, feature, n_skip, device, dtype, batch_size=BATCH_SIZE,
               deadline=None, info=None, flip=False):
    """({image_id: float32 feature row}, {image_id: why}). A batch that raises is retried photo by photo; rows that
    come out non-finite in a half dtype are recomputed once with the model cast to float32 (info["fp32_retry"] counts
    them, info["batch_errors"] the batches retried photo by photo)."""
    import torch
    feats, failures, retry, batch_errors = {}, {}, [], 0
    todo = [i for i in ids if key in decoded.get(i, {})]

    def forward(chunk, dt):
        x = np.stack([normalise(decoded[i][key], mean, std) for i in chunk])
        if flip:          # kw_cls_v2 tta "hflip": the resized photo mirrored (normalise is per pixel, so this equals
            x = np.ascontiguousarray(x[..., ::-1])       # resize, mirror, normalise)
        with torch.inference_mode():
            out = model(pixel_values=torch.from_numpy(x).to(device=device, dtype=dt))
            return _feature(out, feature, n_skip, torch).cpu().numpy()

    def keep(chunk, rows):
        for image_id, row in zip(chunk, rows):
            if np.isfinite(row).all():
                feats[image_id] = row
            else:
                retry.append(image_id)

    for start in range(0, len(todo), max(1, int(batch_size))):
        chunk = todo[start:start + max(1, int(batch_size))]
        if deadline is not None and time.monotonic() > deadline:
            failures.update({i: "deadline" for i in todo[start:]})
            break
        try:
            keep(chunk, forward(chunk, dtype))
        except Exception:
            batch_errors += 1
            _empty_cache(device)
            for image_id in chunk:
                try:
                    keep([image_id], forward([image_id], dtype))
                except Exception as exc:
                    failures[image_id] = _why(exc)
    if retry and dtype != torch.float32:
        try:
            model.float()
            for image_id in list(retry):
                if deadline is not None and time.monotonic() > deadline:
                    failures.setdefault(image_id, "deadline")
                    continue
                try:
                    keep([image_id], forward([image_id], torch.float32))
                except Exception as exc:
                    failures[image_id] = _why(exc)
        except Exception as exc:
            failures.update({i: f"float32 retry failed ({_why(exc)})" for i in retry})
        finally:          # back to the half dtype (exact): a next view (kw_cls_v2 tta) runs this model again, and
            try:          # ConvNextEmbeddings does not cast its input to the weights' dtype
                model.to(dtype=dtype)
            except Exception:
                pass
    failures.update({i: "non-finite features" for i in retry if i not in feats and i not in failures})
    if isinstance(info, dict):
        info.update(fp32_retry=len(set(retry)), batch_errors=batch_errors)
    return feats, failures


def _empty_cache(device):
    gc.collect()
    try:
        if str(device).startswith("cuda"):
            import torch
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load_state(path):
    """The weights file's tensors; int8 ones (kw_cls_v2 "quant": "int8", tools/build_cls_manifest.py --int8) are
    restored to float16 as int8 x the row's float32 scale."""
    import torch
    from safetensors.torch import load_file
    state = load_file(str(path), device="cpu")
    for scale_key in [k for k in state if k.endswith(INT8_SCALE)]:
        key = scale_key[: -len(INT8_SCALE)]
        q, scale = state.pop(key, None), state.pop(scale_key)
        if q is None or q.dtype != torch.int8 or scale.dim() != 1 or scale.shape[0] != q.shape[0]:
            raise TermOff(f"{Path(path).name}: {key} is not an int8 tensor with one scale per row")
        state[key] = (q.float() * scale.float().reshape(-1, *([1] * (q.dim() - 1)))).to(torch.float16)
    return state


# ----------------------------------------------------------------------------- kNN

def neighbour_vote(s, y, k, temp):
    """Q (8,) float64 of one query from its cosine row s over the corpus (an excluded row is -inf), or None when no
    row is left. The top min(k, rows left) by s (stable: ties to the lower row), a = exp((s - s_max) / temp)."""
    s = np.asarray(s, dtype=np.float64)
    valid = np.flatnonzero(np.isfinite(s))
    if not valid.size:
        return None
    nb = valid[np.argsort(-s[valid], kind="stable")[:int(k)]]
    a = np.exp((s[nb] - s[nb].max()) / float(temp))
    return (a[:, None] * y[nb]).sum(axis=0) / a.sum()


class KnnTerm:
    """The knobs "knn" section: the corpus and the SigLIP tower checked at construction (numpy, json, hashlib only),
    the tower built by embed()."""

    def __init__(self, conf, root):
        if not isinstance(conf, dict):
            raise TermOff("knn: an object")
        conf = dict(KNN_DEFAULTS, **conf)
        try:
            self.k, self.temp, self.eps = int(conf["k"]), float(conf["temp"]), float(conf["eps"])
        except (TypeError, ValueError) as exc:
            raise TermOff(f"knn: k, temp, eps ({_why(exc)})")
        if self.k < 1 or not self.temp > 0 or not 0.0 <= self.eps < 0.5:
            raise TermOff("knn: k >= 1, temp > 0, eps in [0, 0.5)")
        corpus_path = _inside(root, conf.get("corpus"), "knn.corpus")
        tower = _inside(root, conf.get("tower"), "knn.tower")
        self.notes = []
        self.corpus_sha256 = verify_sidecar(corpus_path)
        if self.corpus_sha256 is None:
            self.notes.append("knn corpus: no sidecar, sha256 not checked")
        corpus = read_corpus(corpus_path)
        self.emb, self.y, self.ids, self.meta = corpus["emb"], corpus["y"], corpus["image_ids"], corpus["meta"]
        self.row_of = {image_id: row for row, image_id in enumerate(self.ids)}
        self.config = _vision_config(_read_json(tower / "config.json", "knn tower config.json"), "knn tower config")
        self.weights = tower / "model.safetensors"
        if not self.weights.is_file():
            raise TermOff("knn tower: model.safetensors missing")
        self.tower_sha256 = verify_sidecar(self.weights)
        if self.tower_sha256 is None:
            self.notes.append("knn tower: no sidecar, sha256 not checked")
        if self.config["hidden_size"] != self.emb.shape[1]:
            raise TermOff(f"knn: corpus dim {self.emb.shape[1]} != tower hidden_size {self.config['hidden_size']}")
        self.size = self.config["image_size"]
        if self.meta.get("image_size", self.size) != self.size:
            raise TermOff(f"knn: corpus image_size {self.meta.get('image_size')} != tower image_size {self.size}")
        self.key = (self.size, "bilinear")

    def keys(self):
        return [self.key]

    def embed(self, ids, decoded, device, dtype, batch_size=BATCH_SIZE, deadline=None):
        """({image_id: L2-normalised float64 embedding}, {image_id: why}, {load, embed seconds, fp32_retry,
        batch_errors}). Frees the tower."""
        t0 = time.monotonic()
        if deadline is not None and t0 > deadline:            # no model load once the deadline has passed
            return {}, {i: "deadline" for i in ids}, {"load": 0.0, "embed": 0.0, "fp32_retry": 0, "batch_errors": 0,
                                                       "skipped": "deadline"}
        model = build_model("siglip", self.config, _load_state(self.weights), device, dtype)
        t1, info = time.monotonic(), {}
        try:
            feats, failures = embed_rows(model, ids, decoded, self.key, SIGLIP_MEAN, SIGLIP_STD, "pooled", 0, device,
                                         dtype, batch_size, deadline, info)
        finally:
            del model
            _empty_cache(device)
        out = {}
        for image_id, row in feats.items():
            norm = float(np.linalg.norm(row.astype(np.float64)))
            if norm > 0:
                out[image_id] = row.astype(np.float64) / norm
            else:
                failures[image_id] = "zero embedding"
        return out, failures, dict(info, load=round(t1 - t0, 3), embed=round(time.monotonic() - t1, 3))

    def excluded_rows(self, query_id, exclude_ids):
        if exclude_ids is None:
            return []
        if exclude_ids == "self" or exclude_ids is True:
            names = [query_id]
        else:
            names = list(exclude_ids.get(query_id, ()))
        return [self.row_of[name] for name in names if name in self.row_of]

    def search(self, embeddings, exclude_ids=None):
        """{image_id: {"Q": (8,), "K": (8,), "top1": (cosine, corpus image_id)}} for {image_id: unit embedding};
        a query with no corpus row left is absent."""
        out = {}
        if not embeddings:
            return out
        query_ids = list(embeddings)
        sims = np.stack([embeddings[i] for i in query_ids]) @ self.emb.astype(np.float64).T
        for query_id, s in zip(query_ids, sims):
            rows = self.excluded_rows(query_id, exclude_ids)
            if rows:
                s = s.copy()
                s[rows] = -np.inf
            q = neighbour_vote(s, self.y, self.k, self.temp)
            if q is None:
                continue
            top = int(np.argmax(s))
            out[query_id] = {"Q": q, "K": lg(self.eps + (1.0 - 2.0 * self.eps) * q),
                             "top1": (float(s[top]), self.ids[top])}
        return out


# ----------------------------------------------------------------------------- classifier

CLS_INFO_KEYS = {"hf_name", "revision", "dtype", "note", "source"}      # read by nobody: provenance only
CLS_TOP_KEYS = {"format", "codes", "combine", "members"} | CLS_INFO_KEYS
CLS_MEMBER_KEYS = {"name", "backbone", "vision_config", "preproc", "feature", "weights", "sha256"} | CLS_INFO_KEYS
CLS_PREPROC_KEYS = {"size", "resample", "mean", "std", "aspect"}
CLS_V2_TOP_KEYS = CLS_TOP_KEYS | {"none_head", "tta"}
CLS_V2_MEMBER_KEYS = CLS_MEMBER_KEYS | {"quant"}


def _convnext_config(data, what):
    """ConvNextConfig dict: hidden_sizes (the last is the pooled feature width) and depths, both explicit."""
    if isinstance(data.get("vision_config"), dict):
        data = data["vision_config"]
    sizes, depths = data.get("hidden_sizes"), data.get("depths")
    if not (isinstance(sizes, list) and sizes and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in sizes)
            and isinstance(depths, list) and len(depths) == len(sizes)):
        raise TermOff(f"{what}: ConvNeXt hidden_sizes and depths lists")
    return dict(data)


def _member(raw, root, index, v2=False, n_heads=None):
    what = f"classifier member {index}"
    if not isinstance(raw, dict):
        raise TermOff(f"{what}: an object")
    extra = sorted(set(raw) - (CLS_V2_MEMBER_KEYS if v2 else CLS_MEMBER_KEYS)) + sorted(f"preproc.{k}" for k in
                                                       (set(raw["preproc"]) if isinstance(raw.get("preproc"), dict) else set()) - CLS_PREPROC_KEYS)
    if extra:          # a temperature, calibration or TTA key would be ignored here: the whole term is off instead
        raise TermOff(f"{what}: keys outside kw_cls_v1 {extra}")
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        raise TermOff(f"{what}: name")
    backbone, feature = raw.get("backbone"), raw.get("feature")
    allowed = sorted(set(BACKBONES) | set(TIMM_BACKBONES)) if v2 else ["dinov2_reg", "siglip"]
    if backbone not in allowed:
        raise TermOff(f"{what}: backbone {allowed}")
    if feature not in FEATURES or (backbone in ("convnext", *TIMM_BACKBONES) and feature != "pooled"):
        raise TermOff(f"{what}: feature {list(FEATURES)} (ConvNeXt, EVA-02: pooled only)")
    if not isinstance(raw.get("vision_config"), dict):
        raise TermOff(f"{what}: vision_config dict")
    if backbone in TIMM_BACKBONES:
        config = _timm_config(raw["vision_config"], f"{what} vision_config", backbone)
    elif backbone == "convnext":
        config = _convnext_config(raw["vision_config"], f"{what} vision_config")
    else:
        config = _vision_config(raw["vision_config"], f"{what} vision_config")
    quant = raw.get("quant", "fp16") if v2 else "fp16"
    if quant not in ("fp16", "int8"):
        raise TermOff(f"{what}: quant fp16 or int8")
    pre = raw.get("preproc")
    if not isinstance(pre, dict) or pre.get("aspect") != "stretched" or pre.get("resample") not in RESAMPLE:
        raise TermOff(f"{what}: preproc with aspect stretched and resample {sorted(RESAMPLE)}")
    size = pre.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise TermOff(f"{what}: preproc.size a positive int")
    try:
        mean = [float(v) for v in pre["mean"]]
        std = [float(v) for v in pre["std"]]
    except (KeyError, TypeError, ValueError):
        raise TermOff(f"{what}: preproc mean / std lists of numbers")
    if len(mean) != 3 or len(std) != 3 or not all(np.isfinite(mean)) or not all(v > 0 for v in std):
        raise TermOff(f"{what}: preproc mean / std of 3 (std > 0)")
    if backbone == "siglip" and size != config["image_size"]:
        raise TermOff(f"{what}: SigLIP preproc.size {size} != vision_config.image_size {config['image_size']}")
    weights = _inside(root, raw.get("weights"), f"{what} weights")
    want = raw.get("sha256")
    if not isinstance(want, str) or len(want) != 64:
        raise TermOff(f"{what}: sha256 of the weights file")
    got = sha256_file(weights)
    if got != want.lower():
        raise TermOff(f"{what} ({name}): weights sha256 {got[:16]}.. differs from the manifest's {want[:16]}..")
    if backbone in TIMM_BACKBONES:
        dim = config["feature_dim"]
    elif backbone == "convnext":
        dim = config["hidden_sizes"][-1]
    else:
        dim = config["hidden_size"] * (1 if feature == "pooled" else 2)
    n_out = n_heads if n_heads is not None else len(MAJOR_CODES)
    try:
        from safetensors import safe_open
        with safe_open(str(weights), framework="np") as handle:
            keys = set(handle.keys())
            if not set(HEAD_KEYS) <= keys:
                raise TermOff(f"{what}: head.weight and head.bias missing")
            shapes = [tuple(handle.get_slice(k).get_shape()) for k in HEAD_KEYS]
            scaled = sorted(k for k in keys if k.endswith(INT8_SCALE))
    except TermOff:
        raise
    except Exception as exc:
        raise TermOff(f"{what}: weights unreadable ({_why(exc)})")
    if shapes != [(n_out, dim), (n_out,)]:
        raise TermOff(f"{what}: head shapes {shapes}, want [({n_out}, {dim}), ({n_out},)] for feature {feature}")
    if (quant == "int8") != bool(scaled) or any(k.startswith("head.") for k in scaled):
        raise TermOff(f"{what}: quant {quant} does not match the weights file ({len(scaled)} int8 scales; the head stays float)")
    return {"name": name, "backbone": backbone, "feature": feature, "config": config, "key": (size, pre["resample"]),
            "mean": mean, "std": std, "weights": weights, "sha256": got, "quant": quant}


class ClassifierTerm:
    """The knobs "classifier" section: the manifest and every member's weights (sha256, head shapes) checked at
    construction; members built one at a time by run()."""

    def __init__(self, conf, root):
        if not isinstance(conf, dict):
            raise TermOff("classifier: an object")
        manifest = _read_json(_inside(root, conf.get("manifest"), "classifier.manifest"), "classifier manifest")
        fmt = manifest.get("format")
        if fmt not in CLS_FORMATS:
            raise TermOff(f"classifier manifest: format one of {list(CLS_FORMATS)}")
        v2 = fmt == "kw_cls_v2"
        top = CLS_V2_TOP_KEYS if v2 else CLS_TOP_KEYS
        if set(manifest) - top:
            raise TermOff(f"classifier manifest: keys outside {fmt} {sorted(set(manifest) - top)}")
        none_head = manifest.get("none_head", False) if v2 else False
        tta = manifest.get("tta", ["id"]) if v2 else ["id"]
        if not isinstance(none_head, bool):
            raise TermOff("classifier manifest: none_head true or false")
        if not (isinstance(tta, list) and tta and tta[0] == "id" and len(set(tta)) == len(tta) and set(tta) <= set(TTA_VIEWS)):
            raise TermOff(f"classifier manifest: tta a list starting with 'id' from {list(TTA_VIEWS)}")
        self.none_head, self.tta = none_head, list(tta)
        self.n_out = len(MAJOR_CODES) + (1 if none_head else 0)
        if manifest.get("codes") != list(MAJOR_CODES):
            raise TermOff("classifier manifest: codes must be the 8 MAJOR_CODES in order")
        if manifest.get("combine") != "mean_logit":
            raise TermOff("classifier manifest: combine mean_logit")
        members = manifest.get("members")
        if not isinstance(members, list) or not members:
            raise TermOff("classifier manifest: a non-empty members list")
        self.members = [_member(raw, root, i, v2=v2, n_heads=self.n_out) for i, raw in enumerate(members)]
        if len({m["name"] for m in self.members}) != len(self.members):
            raise TermOff("classifier manifest: member names repeat")
        self.notes = []

    def keys(self):
        return sorted({m["key"] for m in self.members})

    def member_logits(self, member, ids, decoded, device, dtype, batch_size=BATCH_SIZE, deadline=None):
        """({image_id: (8,) float64 logits}, {image_id: why}, {load, forward seconds, fp32_retry, batch_errors}).
        Frees the member."""
        t0 = time.monotonic()
        if deadline is not None and t0 > deadline:            # no model load once the deadline has passed
            return {}, {i: "deadline" for i in ids}, {"load": 0.0, "forward": 0.0, "fp32_retry": 0, "batch_errors": 0,
                                                       "skipped": "deadline"}
        state = _load_state(member["weights"])
        weight = state.pop("head.weight").double().numpy()
        bias = state.pop("head.bias").double().numpy()
        if state and all(k.startswith("backbone.") for k in state):
            state = {k[len("backbone."):]: v for k, v in state.items()}
        model = build_model(member["backbone"], member["config"], state, device, dtype, size=member["key"][0])
        del state
        t1, info, views = time.monotonic(), {}, []
        failures = {}
        try:
            for view in self.tta:          # logits averaged over the views (kw_cls_v2 tta), each a full pass
                part = {}
                feats, fails = embed_rows(model, ids, decoded, member["key"], member["mean"], member["std"],
                                          member["feature"], n_skip_tokens(member["backbone"], model), device, dtype,
                                          batch_size, deadline, part, flip=view == "hflip")
                views.append({i: row.astype(np.float64) @ weight.T + bias for i, row in feats.items()})
                for k, v in fails.items():
                    failures.setdefault(k, f"{view}: {v}" if view != "id" else v)
                for k, v in part.items():
                    info[k] = info.get(k, 0) + v
        finally:
            del model
            _empty_cache(device)
        logits = {i: np.mean([v[i] for v in views], axis=0) for i in views[0] if all(i in v for v in views)}
        return logits, failures, dict(info, load=round(t1 - t0, 3), forward=round(time.monotonic() - t1, 3))


# ----------------------------------------------------------------------------- the entry point

def _clean_items(items, stats):
    queue, seen, bad = [], set(), 0
    for item in items or ():
        try:
            image_id, path = item
            if not isinstance(image_id, str) or not image_id or not isinstance(path, (str, os.PathLike)):
                raise TypeError
        except (TypeError, ValueError):
            bad += 1
            continue
        if image_id not in seen:
            seen.add(image_id)
            queue.append((image_id, path))
    if bad:
        stats["notes"].append(f"{bad} items are not (image_id, path) pairs")
    return queue


def _off(stats, name, exc):
    stats[name] = {"on": False}
    stats["notes"].append(f"{name} off ({_why(exc)})")


def _compute(terms, stats, items, knobs, root, device, dtype, batch_size, exclude_ids, deadline, workers):
    seconds = stats["seconds"]
    wanted = [name for name in ("knn", "classifier") if isinstance(knobs, dict) and name in knobs]
    if not wanted:
        return
    for name in wanted:
        stats[name] = {"on": False}
    queue = _clean_items(items, stats)
    stats["n_items"] = len(queue)
    loaded, t = {}, time.monotonic()
    for name, cls in (("knn", KnnTerm), ("classifier", ClassifierTerm)):
        if name in wanted:
            try:
                loaded[name] = cls(knobs[name], root)
                stats["notes"].extend(loaded[name].notes)
            except Exception as exc:
                _off(stats, name, exc)
    seconds["files"] = round(time.monotonic() - t, 3)
    if not loaded or not queue:
        return
    t = time.monotonic()
    try:
        import torch
        import transformers  # noqa: F401  (imported here so its cost is counted apart)
        dev, dt = resolve_device(device, dtype)
    except Exception as exc:
        for name in loaded:
            _off(stats, name, exc)
        return
    seconds["import"] = round(time.monotonic() - t, 3)
    stats["device"], stats["dtype"] = dev, str(dt).replace("torch.", "")
    cuda = dev.startswith("cuda")
    if cuda:
        stats["cuda"] = {"alloc_start_mib": round(torch.cuda.memory_allocated() / 2 ** 20, 1)}

    t = time.monotonic()
    keys = sorted({key for term in loaded.values() for key in term.keys()})
    decoded, bad_photos = decode_items(queue, keys, workers, deadline)
    seconds["decode"] = round(time.monotonic() - t, 3)
    stats["n_decoded"] = len(decoded)
    ids = [image_id for image_id, _ in queue if image_id in decoded]
    if not ids:
        for name in loaded:
            stats[name]["failures"] = dict(bad_photos)
        stats["notes"].append("no photo decoded")
        return
    try:
        if "knn" in loaded:
            term, t = loaded["knn"], time.monotonic()
            try:
                emb, failures, secs = term.embed(ids, decoded, dev, dt, batch_size, deadline)
                t1 = time.monotonic()
                found = term.search(emb, exclude_ids)
                failures.update({i: "no corpus row left" for i in emb if i not in found})
                for image_id, hit in found.items():
                    terms.setdefault(image_id, {})["knn"] = [float(v) for v in hit["K"]]
                top1 = np.array([hit["top1"][0] for hit in found.values()]) if found else np.zeros(0)
                stats["knn"] = {"on": True, "n_ok": len(found), "failures": {**bad_photos, **failures},
                                "k": term.k, "temp": term.temp, "eps": term.eps, "corpus_rows": len(term.ids),
                                "corpus_sha256": term.corpus_sha256, "tower_sha256": term.tower_sha256,
                                "top1_cos_median": float(np.median(top1)) if top1.size else None,
                                "n_top1_ge_0.95": int((top1 >= 0.95).sum()),
                                "fp32_retry": secs["fp32_retry"], "batch_errors": secs["batch_errors"]}
                seconds.update({"knn_load": secs["load"], "knn_embed": secs["embed"],
                                "knn_search": round(time.monotonic() - t1, 3)})
            except Exception as exc:
                for entry in terms.values():
                    entry.pop("knn", None)
                _off(stats, "knn", exc)
            seconds["knn"] = round(time.monotonic() - t, 3)
        if "classifier" in loaded:
            term, t = loaded["classifier"], time.monotonic()
            try:
                per_member, failures, member_stats = [], dict(bad_photos), []
                for member in term.members:
                    logits, fails, secs = term.member_logits(member, ids, decoded, dev, dt, batch_size, deadline)
                    per_member.append(logits)
                    failures.update({i: f"{member['name']}: {why}" for i, why in fails.items() if i not in failures})
                    member_stats.append({"name": member["name"], "backbone": member["backbone"], "n_ok": len(logits),
                                         "sha256": member["sha256"], **secs})
                n_ok = 0
                for image_id in ids:
                    if all(image_id in logits for logits in per_member):
                        mean = np.mean([logits[image_id] for logits in per_member], axis=0)
                        entry = terms.setdefault(image_id, {})
                        entry["classifier"] = [float(v) for v in mean[:len(MAJOR_CODES)]]
                        if term.none_head:          # kw_cls_v2 9th row: the "no hazard" logit, kept apart
                            entry["classifier_none"] = float(mean[len(MAJOR_CODES)])
                        n_ok += 1
                stats["classifier"] = {"on": True, "n_ok": n_ok, "failures": failures, "members": member_stats,
                                       "tta": term.tta, "none_head": term.none_head}
            except Exception as exc:
                for entry in terms.values():
                    entry.pop("classifier", None)
                _off(stats, "classifier", exc)
            seconds["classifier"] = round(time.monotonic() - t, 3)
    finally:
        decoded.clear()
        _empty_cache(dev)
        if cuda:
            try:
                stats["cuda"].update({"alloc_end_mib": round(torch.cuda.memory_allocated() / 2 ** 20, 1),
                                      "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
                                      "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1)})
            except Exception:
                pass
    for image_id in [i for i, entry in terms.items() if not entry]:
        del terms[image_id]


def compute_terms(items, knobs, root, device=None, dtype=None, batch_size=BATCH_SIZE, exclude_ids=None, deadline=None,
                  workers=None):
    """(terms, stats). items = [(image_id, path)]; knobs = big.knobs.validate()'s dict (only its "knn" and
    "classifier" sections are read); root = the submission folder the knobs paths are relative to.
    device None = cuda when available else cpu; dtype None = float16 on cuda, float32 on cpu ("float32" etc. to force).
    exclude_ids: OOF validation only ("self" or {query image_id: corpus image_ids}). deadline: a time.monotonic()
    value after which no new photo or batch starts (the photos left get no entry). Never raises an Exception.
    stats: notes, seconds per stage (files, import, decode, knn_load, knn_embed, knn_search, classifier, total),
    counts and failures per term, device / dtype, and on cuda the allocator's process-wide peak (max_memory_allocated,
    not reset here)."""
    t0 = time.monotonic()
    terms, stats = {}, {"notes": [], "seconds": {}, "n_items": 0}
    try:
        _compute(terms, stats, items, knobs, root, device, dtype, batch_size, exclude_ids, deadline, workers)
    except Exception as exc:
        stats["notes"].append(f"vision terms stopped ({_why(exc)})")
    stats["seconds"]["total"] = round(time.monotonic() - t0, 3)
    return terms, stats
