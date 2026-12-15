"""Supervised 8-code multi-label photo classifier: a public vision backbone fine-tuned in full, plus dropout and a
linear head to one logit per code of kw.rt.codes.MAJOR_CODES, and a 9th "no hazard" logit trained beside it.

    # out-of-fold: train on the rows outside fold K of splits/folds_v1_k3_seed42.json, predict fold K
    python tools/train_img_clf.py --model siglip2 --fold 0 --out runs/clf_siglip2_f0
    python tools/train_img_clf.py --model dinov2  --fold 0 --out runs/clf_dinov2_f0
    # every provided row, the fine-tuned model saved to OUT/model/
    python tools/train_img_clf.py --model siglip2 --fold all --out runs/clf_siglip2_all
    python tools/train_img_clf.py --model dinov2  --fold all --out runs/clf_dinov2_all
    # --model convnext (ConvNeXt-L V1, transformers) and --model eva02 (EVA-02-L, timm 1.0.15) take the same options
    # external photos first (2 epochs, their head-label codes only), then the organizer rows
    ... --stage ext_then_org --ext-heads HEAD_LABELS.jsonl --ext-images CROPS_DIR [--ext-train TRAIN_EXT.jsonl]

Data (nothing re-implemented; kw.train_lora is imported):
* rows: kw.train_lora.load_rows(--train-file, default KW_DATA_DIR/train_fmt/v1h_v1c/train.jsonl); labels:
  kw.train_lora.decision_answers (True/False per kw.rt.header.header_codes() code), mapped by name onto MAJOR_CODES.
  The 9th target ("no hazard") is 1 when none of the 8 codes is positive.
* photos: kw.train_lora.ImageLocator(--images, default jpeg: the kw.evalinput copies KW_DATA_DIR/val/fold*/images/
  <image_id>.jpg found through idmap.csv). Every photo (provided and external, train and eval) is opened, turned by
  PIL.ImageOps.exif_transpose (as the runtime and the kNN corpus do), then converted to RGB (load_photo).
* folds: kw.train_lora.load_fold_of / select_rows. --fold K trains on the other folds and predicts fold K (OOF);
  --fold all trains on every row and saves the model.
* external photos: kw.train_lora.load_external (the --ext-heads / --ext-train / --ext-images / --ext-image-mode files
  of kw/train_lora.py; --ext-train defaults to train_ext.jsonl next to --ext-heads). Only the codes of a photo's
  head_mask are supervised (weight --ext-weight); every other code and the "no hazard" output are masked out of its
  loss (weight 0). External photos are training rows only and are never predicted.

Stages (--stage):
* org (default): the organizer rows only; --ext-* arguments are accepted and ignored (a line says so).
* ext_then_org: stage 1 = the external rows only for --ext-epochs (2) epochs, the whole model trained, with their
  masks; then stage 2 = org above. Stage 1 has its own AdamW and schedule; the head warm-up applies to stage 2 only.
* mixed: the organizer and external rows shuffled together in every epoch of the main stage (the first recipe).
Main stage (org or mixed): --epochs (5) epochs in all, of which the first --warmup-head-epochs (1) train the heads only
(the backbone frozen: requires_grad off, eval mode, no drop path), the rest the whole model.

Backbones (transformers ones are built from the checkpoint's own config and the weights are read with safetensors /
torch.load(weights_only=True), so nothing depends on from_pretrained's loading code, which differs between
transformers 4.57 and 5.x; the tests pass under both):
* siglip2: google/siglip2-so400m-patch16-512 @ ceea1cba (the revision of the kw.expa.embed cache
  siglip2-so400m-512@ceea1cba), SiglipVisionModel = the vision tower only (tensors under vision_model.), pooled
  output (the MAP head), 512 x 512 stretched (the processor's size).
* dinov2: facebook/dinov2-with-registers-large @ e4c89a4e (cache dinov2-reg-large-448@e4c89a4e),
  Dinov2WithRegistersModel, pooler output (CLS after the final layer norm), 448 x 448 stretched, no centre crop
  (the cache's stretch448-nocrop setting; the position embeddings are interpolated by the model).
* convnext: facebook/convnext-large-384-22k-1k @ 2a166cf1 (ConvNeXt V1, Apache-2.0; V2 weights are CC-BY-NC),
  ConvNextModel (the ConvNextForImageClassification file's convnext.* tensors; it ships pytorch_model.bin only),
  pooler output (global average pool, then the final layer norm), 384 x 384 stretched (crop_pct never applies; the
  transformers processor also warps without crop at 384), mean / std / filter from its preprocessor_config.json
  (rescale_factor absent there: the processor class default 1/255). No gradient checkpointing (transformers has none
  for ConvNeXt). LLRD: the official ConvNeXt rule (stage 2 in groups of 3 blocks: 12 levels for 3-3-27-3).
* eva02: timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k @ fae13da4 (MIT) through timm 1.0.15 exactly (EVA's
  rope buffers are rebuilt by timm code; timm is imported on this path only, and a missing or other timm stops with
  exit 2): timm.create_model(<architecture>.<tag> of the repo's config.json, pretrained=False, num_classes=0,
  drop_path_rate), the repo's model.safetensors through timm's eva checkpoint_filter_fn, classifier dropped, strict
  load. Feature: forward_head(forward_features(x), pre_logits=True) (patch-token mean, fc_norm), 448 x 448 stretched,
  mean / std / interpolation from the repo's pretrained_cfg (rescale 1/255: timm's ToTensor). LLRD over the 24 blocks.
* weights: --weights-dir, else KW_MODELS_DIR/<folder> (kw.paths.MODELS, as kw.expa.embed), else the local Hugging
  Face cache at the pinned revision (local files only; --allow-download lets huggingface_hub fetch that revision).
  The revision a folder was downloaded at (hf download metadata, or the cache snapshot name) must be the pinned one;
  a folder without that record is used and reported as revision_verified false.
* preprocessing: mean, std, rescale factor and resample filter come from the checkpoint's preprocessor_config.json
  (missing keys stop the run); the input size is --image-size, else the table above. Eval: resize the whole photo to
  the input size (PIL, the processor's filter), rescale, normalise: pixel for pixel the slow transformers processor
  (tests compare them). Train (torch / PIL only, no torchvision): random resized crop (area --crop-scale 0.35-1.0,
  aspect within 3/4-4/3 of the photo's), horizontal flip (p --hflip 0.5), Gaussian blur (p --blur 0.2, sigma
  --blur-sigma 0.1-2.0 px), brightness, contrast and saturation jitter (factors 1 +- --jitter 0.3), grayscale
  (p --grayscale 0.1), then rescale and normalise. Each photo's augmentation is a function of (seed, epoch, row).
* drop path (--drop-path 0.2): DINOv2 uses its own config drop_path_rate (per residual branch, the same rate in every
  layer); ConvNeXt its config drop_path_rate (per block, linear 0 -> rate); EVA-02 timm's drop_path_rate (per
  branch, linear 0 -> rate). SigLIP's HF encoder has none, so a forward hook on each encoder layer drops the whole layer's residual
  update per sample (stochastic depth), the rate rising linearly from 0 at the first layer to --drop-path at the last;
  the module tree and the state dict are unchanged, and gradient checkpointing replays the same mask (torch restores
  the RNG state on recompute; a test compares the gradients with and without checkpointing). Train mode only.

Training: loss --loss asl (asymmetric loss: gamma_neg 4, gamma_pos 0, probability clip 0.05 on negatives; also focal,
bce), per cell times its weight, summed and divided by the summed weight (masked cells add nothing). AdamW with
layer-wise lr decay: the last encoder layer (and the layers after it: post layer norm, SigLIP's MAP head) at
--lr-backbone 1.5e-5, each layer below times --llrd 0.8, the embeddings one step below the first layer; the heads at
--lr-head 5e-4; weight decay --weight-decay on matrices only. Schedules: heads: linear warmup (--warmup-ratio of the
head-only steps, else of all steps) then cosine to 0 at the end of the stage; backbone: 0 during the head-only epochs,
then linear warmup (--warmup-ratio of its steps) and cosine to 0. Gradient clipping --clip-norm, --batch-size 16, seed
42, bf16 autocast on CUDA (--amp), gradient checkpointing (--grad-checkpointing). Head biases start at the log-odds of
the training prevalence. EMA (--ema-decay 0.999; 0 = off) of every weight over the main stage's steps, with the
num_updates ramp decay_t = min(decay, (1 + t) / (10 + t)) so that a run of a few hundred steps is not left near its
starting weights; the EMA weights at the end (a fixed endpoint, never a best-epoch pick) make the OOF predictions and
the saved model. KW_SDP_NO_CUDNN=1 keeps SDPA off the cuDNN backend (kw.train_lora.sdp_from_env).
Stopping: --max-minutes M (wall time from the start of the process, model loading included) or --max-steps N or
SIGTERM stops training before the next step; the outputs are still written and summary.json says stopped_early.

Outputs in --out (each file written to a temporary name, then renamed):
* oof_fK.jsonl (fold mode): one line per held-out photo, {"sample_id", "image_id", "probs": {code: p},
  "logits": {code: z}, "p_none", and the horizontal-flip TTA scores "logits_tta" (mean of the logits of the photo and
  its mirror image), "probs_tta" (their sigmoid), "p_none_tta" (sigmoid of the mean no-hazard logit)};
  oof_fK_emb.npy (float16 pooled features of the plain pass, the same row order) and oof_fK_emb_ids.json (the sample
  ids of those rows);
* train_log.jsonl: one line per epoch (stage, phase, mean loss, steps, seconds, learning rates; partial last epoch
  marked);
* model/ (all mode): backbone.safetensors (the fine-tuned backbone in bf16, keys of the transformers module, or the
  timm state dict as is for eva02),
  head.safetensors (fp32: "weight" [8, hidden] and "bias" [8], the 8-code head of the runtime contract, plus
  "none.weight" [1, hidden] and "none.bias" [1], the no-hazard output), config.json (backbone id, revision, module
  and config class, the backbone config for inference; for eva02 instead framework "timm", timm_version,
  timm_model_name, timm_create_kwargs {"num_classes": 0} and pretrained_cfg, to be loaded with
  timm.create_model(timm_model_name, pretrained=False, **timm_create_kwargs) + load_state_dict; input size, mean /
  std / filter, code order, head shapes, the none head's keys), selfcheck.json (probs of a few training photos computed by the reloaded model: load_classifier
  must reproduce them), reference_probs.jsonl (for the runtime's preprocessing check: the first 8 photos by file name
  of KW_DATA_DIR/val/fold0/images/*.jpg, one line each {"image_id": <file name without .jpg>, "probs": [8 floats,
  MAJOR_CODES order], "p_none", "probs_tta", "logits_tta", "p_none_tta" (lists in that order; TTA as in the OOF)},
  the sigmoid of the logits of the saved model as load_classifier rebuilds it, eval
  preprocessing, computed in fp32 with TF32 off, no autocast, on the run's device; skipped when that folder has no JPEG);
* summary.json, written last (its presence means the run ended): rows, stages, epochs, steps, seconds, seconds per
  step, peak memory, macro AP x70 over the 8 codes on the OOF (sklearn average_precision_score; codes without positives
  skipped), per-code AP and the no-hazard AP in fold mode, stopped_early and the reason.
Post-hoc extras after summary.json (B200 return material; written only after the outputs above, never change them or
the exit code; any failure is recorded and the run still ends as it would have):
* rows dump (--dump-rows on, the default; off with --dump-rows off, KW_CLF_NO_ROWS=1, any --max-steps run or after
  SIGTERM): every row (role train, heldout, ext) through the model the outputs came from (fold mode: the EMA weights in
  memory; all mode: the reloaded model/), plain and hflip pass. rows_<tag>_feat.npy float16 [N, 2, F] (view 0 plain,
  1 hflip; the pooled pre-dropout feature, the oof_fK_emb.npy tensor), rows_<tag>_logits.npy float32 [N, 2, n_out]
  (8 codes in CODES order, then no-hazard), head_<tag>.npy float32 [n_out, F + 1] (head weight | bias, then the
  no-hazard head), rows_<tag>_meta.json, and rows_<tag>_ids.json [{sample_id, role}] (row order; written last, its
  presence means the dump is complete). tag = fK or all. On failure rows_<tag>_error.json and no partial rows_ files.
* fold_model/ (fold mode): the fold model in the model/ format (bf16 backbone, fp32 heads, config.json with
  train.fold = K) and fold_model_info.json (saved / skipped / error). Skipped with KW_CLF_SAVE_FOLD=0, any --max-steps
  run, or under KW_CLF_FOLD_MIN_FREE_GIB (default 200) GiB free at save time (they must never take space the 27B
  jobs still in the queue need: 24 fold models are about 15 GB, the B200 queue's job-start floor is 30 GiB).
A folder that already has summary.json is left alone (exit 0) unless --overwrite.
Exit codes: 0 done (also when stopped early), 2 refused (bad input), 3 the loss or the gradient norm became non-finite
(training stops before that update; the outputs of the last finite weights are written).

Dev-only (not shipped).
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import random
import re
import resource
import shutil
import signal
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# MPS (dev Mac only) has no backward for the antialiased bicubic resize DINOv2 uses to fit its position embeddings to
# 448 px; that one small op then runs on the CPU. Must be set before torch loads; CUDA is unaffected.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageFilter, ImageOps  # noqa: E402
from torch import nn  # noqa: E402

from kw import paths  # noqa: E402
from kw import train_lora as tl  # noqa: E402
from kw.rt import header, vlm  # noqa: E402
from kw.rt.codes import MAJOR_CODES  # noqa: E402

CODES = tuple(MAJOR_CODES)
NONE = "none"                  # the 9th output: no hazard (none of the 8 codes positive)
FORMAT = "kw-img-clf-v1"
WEIGHT_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
BACKBONES = {
    "siglip2": {"repo": "google/siglip2-so400m-patch16-512", "revision": "ceea1cba8130d8271436da4828633198c176a775",
                "folder": "siglip2-so400m-patch16-512", "kind": "siglip", "size": None, "framework": "transformers",
                "files": WEIGHT_FILES, "license": "apache-2.0"},
    "dinov2": {"repo": "facebook/dinov2-with-registers-large", "revision": "e4c89a4e05589de9b3e188688a303d0f3c04d0f3",
               "folder": "dinov2-with-registers-large", "kind": "dinov2", "size": (448, 448), "framework": "transformers",
               "files": WEIGHT_FILES, "license": "apache-2.0"},
    # ConvNeXt V1 (V2 weights are CC-BY-NC): ImageNet-22k pretrained, 1k fine-tuned at 384; the repo has
    # pytorch_model.bin only (read with torch.load(weights_only=True)).
    "convnext": {"repo": "facebook/convnext-large-384-22k-1k", "revision": "2a166cf1cbb8b63652775179726b4da8747b312a",
                 "folder": "convnext-large-384-22k-1k", "kind": "convnext", "size": (384, 384),
                 "framework": "transformers", "files": ("config.json", "preprocessor_config.json", "pytorch_model.bin"),
                 "license": "apache-2.0"},
    # EVA-02-L through timm (TIMM_VERSION); the timm model name is <architecture>.<tag> of the repo's config.json.
    "eva02": {"repo": "timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
              "revision": "fae13da496eea422cb162dfdb693dc125b68f04d", "folder": "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
              "kind": "eva02", "size": None, "framework": "timm", "files": ("config.json", "model.safetensors"),
              "license": "mit"},
}
TIMM_VERSION = "1.0.15"         # the runtime image's timm: EVA's rope buffers are rebuilt by timm code
TIMM_CREATE_KWARGS = {"num_classes": 0}
PIL_RESAMPLE = {"nearest": 0, "lanczos": 1, "bilinear": 2, "bicubic": 3, "box": 4, "hamming": 5}
# Keys of a config's to_dict() that differ between transformers versions and do not shape the module.
CONFIG_DROP = ("transformers_version", "torch_dtype", "dtype", "architectures", "_name_or_path",
               "_attn_implementation_autoset", "_attn_implementation_internal", "_commit_hash")
SELFCHECK_PHOTOS = 4
REFERENCE_PHOTOS = 8           # model/reference_probs.jsonl: first photos by name of VAL_DIR/fold0/images
RATIO = (3 / 4, 4 / 3)
LAYER_INDEX = re.compile(r"\.layers?\.(\d+)\.")     # SigLIP encoder.layers.N, DINOv2 encoder.layer.N
STAGES = ("org", "ext_then_org", "mixed")
STOP = {}                      # set by the SIGTERM handler: training stops before the next step


class Refused(SystemExit):
    def __init__(self, message):
        print("중단: " + str(message), file=sys.stderr, flush=True)
        super().__init__(2)


def import_timm():
    """timm, imported only on the eva02 path (no other backbone ever imports it). Refused (exit 2) when it is missing
    or not TIMM_VERSION."""
    try:
        import timm
    except ImportError:
        raise Refused(f"--model eva02 에는 timm=={TIMM_VERSION} 이 필요합니다 (다른 모델은 timm 을 쓰지 않습니다)") from None
    if timm.__version__ != TIMM_VERSION:
        raise Refused(f"--model eva02 는 timm {TIMM_VERSION} 으로만 학습합니다 (설치된 것은 {timm.__version__})")
    return timm


# ----------------------------------------------------------------------------------------------- small helpers

def image_id(sample_id):
    """Contract C3 (kw.train_lora.ID_PREFIX): the image id of a provided photo."""
    return hashlib.md5((tl.ID_PREFIX + sample_id).encode("utf-8")).hexdigest()


def write_atomic(path, data):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(tmp, "wb") as handle:
        handle.write(data.encode("utf-8") if isinstance(data, str) else data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_json(path, value):
    write_atomic(path, json.dumps(value, ensure_ascii=False, indent=1) + "\n")


def write_jsonl(path, records):
    write_atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def write_npy(path, array):
    buffer = io.BytesIO()
    np.save(buffer, array)
    write_atomic(path, buffer.getvalue())


def pick_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def amp_dtype(amp, device):
    if amp == "auto":
        return torch.bfloat16 if device.type == "cuda" else None
    return torch.bfloat16 if amp == "bf16" else None


def autocast(device, dtype):
    if dtype is None:
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type=device.type, dtype=dtype)


def to_device(t, device):
    """Copy to the device; non_blocking only on CUDA, where the DataLoader's pinned host blocks stay alive until the
    copy is done. On MPS a non-blocking copy from a CPU tensor that is freed right after (x, y, w rebound) read
    garbage: targets near 1e10 on the Mac smoke of 12/02."""
    return t.to(device, non_blocking=device.type == "cuda")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@contextlib.contextmanager
def exact_fp32():
    """TF32 off for CUDA matmuls and cuDNN convolutions (no effect elsewhere); restored afterwards."""
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def reference_photos():
    """The first REFERENCE_PHOTOS JPEGs by file name of VAL_DIR/fold0/images (none when the folder is absent)."""
    return sorted((paths.VAL_DIR / "fold0" / "images").glob("*.jpg"), key=lambda p: p.name)[:REFERENCE_PHOTOS]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Memory:
    """Peak accelerator memory: CUDA's own peak counters; on MPS the largest value sampled after each step."""

    def __init__(self, device):
        self.device, self.mps_driver, self.mps_alloc = device, 0, 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def sample(self):
        if self.device.type == "mps":
            self.mps_driver = max(self.mps_driver, torch.mps.driver_allocated_memory())
            self.mps_alloc = max(self.mps_alloc, torch.mps.current_allocated_memory())

    def report(self):
        gib = 2 ** 30
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (gib if sys.platform == "darwin" else 2 ** 20)
        out = {"process_rss_gib": round(rss, 3)}
        if self.device.type == "cuda":
            out.update(cuda_allocated_gib=round(torch.cuda.max_memory_allocated() / gib, 3),
                       cuda_reserved_gib=round(torch.cuda.max_memory_reserved() / gib, 3))
        elif self.device.type == "mps":
            self.sample()
            out.update(mps_driver_gib=round(self.mps_driver / gib, 3), mps_allocated_gib=round(self.mps_alloc / gib, 3))
        return out


# ----------------------------------------------------------------------------------------------- preprocessing

def _processor_default(ppc, key):
    """The default of `key` in the transformers image-processor class the config names (an old feature-extractor
    config such as ConvNeXt's leaves rescale_factor to the class: 1/255). KeyError when the class is unknown."""
    import inspect
    import transformers
    name = ppc.get("image_processor_type") or str(ppc.get("feature_extractor_type") or "").replace(
        "FeatureExtractor", "ImageProcessor")
    cls = getattr(transformers, name, None) if name else None
    param = inspect.signature(cls.__init__).parameters.get(key) if cls is not None else None
    if param is None or param.default is inspect.Parameter.empty:
        raise KeyError(f"preprocessor_config.json: {key} 가 없고 처리기 클래스 {name!r} 의 기본값도 없습니다")
    return param.default


def _timm_preprocess(weights_dir, size=None):
    """timm checkpoint: mean, std, interpolation and input size from the repo's config.json pretrained_cfg (the timm
    config of that tag); rescale 1/255 is timm's ToTensor. Eval stretches to the input size (crop_mode squash)."""
    path = Path(weights_dir) / "config.json"
    pcfg = json.loads(path.read_text(encoding="utf-8")).get("pretrained_cfg") or {}
    missing = [k for k in ("mean", "std", "interpolation", "input_size") if pcfg.get(k) is None]
    if missing:
        raise KeyError(f"{path}: pretrained_cfg 에 {missing} 가 없습니다")
    if pcfg["interpolation"] not in PIL_RESAMPLE:
        raise ValueError(f"{path}: interpolation {pcfg['interpolation']!r}")
    if size is None:
        size = tuple(pcfg["input_size"][-2:])
    height, width = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
    return {"size": [height, width], "mean": [float(v) for v in pcfg["mean"]], "std": [float(v) for v in pcfg["std"]],
            "rescale_factor": 1 / 255, "resample": PIL_RESAMPLE[pcfg["interpolation"]],
            "processor": "timm pretrained_cfg", "aspect": "stretched", "crop": "none"}


def read_preprocess(weights_dir, spec, size=None):
    """Input size and pixel normalisation. transformers checkpoints: mean, std, rescale factor and resample filter from
    preprocessor_config.json (a missing rescale factor is the processor class's default; any other missing key is a
    KeyError: nothing is guessed). timm checkpoints: _timm_preprocess. Size: `size`, else the backbone table's, else
    the processor's {height, width}. Always a stretched resize: no crop (crop_pct never applies)."""
    if spec.get("framework") == "timm":
        return _timm_preprocess(weights_dir, size if size is not None else spec.get("size"))
    path = Path(weights_dir) / "preprocessor_config.json"
    ppc = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in ("image_mean", "image_std", "resample") if ppc.get(k) is None]
    if missing:
        raise KeyError(f"{path}: {missing} 가 없습니다")
    if ppc.get("do_rescale") is False or ppc.get("do_normalize") is False:
        raise ValueError(f"{path}: do_rescale / do_normalize 가 꺼진 처리기는 지원하지 않습니다")
    rescale = ppc.get("rescale_factor")
    if rescale is None:
        rescale = _processor_default(ppc, "rescale_factor")
    if size is None:
        size = spec.get("size")
    if size is None:
        proc_size = ppc.get("size") or {}
        if "height" not in proc_size or "width" not in proc_size:
            raise KeyError(f"{path}: size 에 height/width 가 없습니다 (--image-size 를 주세요)")
        size = (proc_size["height"], proc_size["width"])
    height, width = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
    mean, std = [float(v) for v in ppc["image_mean"]], [float(v) for v in ppc["image_std"]]
    if len(mean) != 3 or len(std) != 3:
        raise ValueError(f"{path}: image_mean / image_std 는 3개 값이어야 합니다")
    return {"size": [height, width], "mean": mean, "std": std, "rescale_factor": float(rescale),
            "resample": int(ppc["resample"]),
            "processor": ppc.get("image_processor_type") or ppc.get("feature_extractor_type"),
            "aspect": "stretched", "crop": "none"}


def load_photo(path):
    """RGB photo, EXIF orientation applied first by ImageOps.exif_transpose. Should exif_transpose raise while
    rewriting a malformed EXIF block, kw.rt.vlm.orient turns the pixels the same way (its docstring)."""
    with Image.open(path) as im:
        try:
            im = ImageOps.exif_transpose(im)
        except Exception:                                      # noqa: BLE001 - metadata only; pixels as exif_transpose
            im = vlm.orient(im)
        return im.convert("RGB")


def to_tensor(img, pp):
    array = np.asarray(img, dtype=np.uint8)
    return torch.from_numpy(array.copy()).permute(2, 0, 1).float() * pp["rescale_factor"]


def normalise(x, pp):
    mean = torch.tensor(pp["mean"], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(pp["std"], dtype=torch.float32).view(3, 1, 1)
    return (x - mean) / std


def eval_transform(img, pp):
    """Whole photo resized (stretched) to the input size, rescaled, normalised: the slow transformers processor."""
    height, width = pp["size"]
    return normalise(to_tensor(img.resize((width, height), resample=pp["resample"]), pp), pp)


def random_resized_box(width, height, rng, scale):
    """torchvision's RandomResizedCrop box, the aspect ratio taken relative to the photo's own (output is stretched)."""
    area = width * height
    for _ in range(10):
        target = area * rng.uniform(scale[0], scale[1])
        aspect = (width / height) * math.exp(rng.uniform(math.log(RATIO[0]), math.log(RATIO[1])))
        w = int(round(math.sqrt(target * aspect)))
        h = int(round(math.sqrt(target / aspect)))
        if 0 < w <= width and 0 < h <= height:
            x0, y0 = rng.randint(0, width - w), rng.randint(0, height - h)
            return (x0, y0, x0 + w, y0 + h)
    return (0, 0, width, height)


def _luma(x):
    return (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).unsqueeze(0)


def train_transform(img, pp, rng, aug):
    """Random resized crop, flip, blur (PIL), then brightness / contrast / saturation jitter and grayscale (tensor)."""
    height, width = pp["size"]
    box = random_resized_box(img.width, img.height, rng, aug["crop_scale"])
    img = img.resize((width, height), resample=pp["resample"], box=box)
    if rng.random() < aug["hflip"]:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < aug.get("blur", 0.0):
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(*aug.get("blur_sigma", (0.1, 2.0)))))
    x = to_tensor(img, pp)
    top = 255.0 * pp["rescale_factor"]
    j = aug["jitter"]
    if j > 0:
        x = (x * rng.uniform(1 - j, 1 + j)).clamp(0, top)                       # brightness
        mean = _luma(x).mean()
        x = ((x - mean) * rng.uniform(1 - j, 1 + j) + mean).clamp(0, top)       # contrast
        gray = _luma(x)
        x = ((x - gray) * rng.uniform(1 - j, 1 + j) + gray).clamp(0, top)       # saturation
    if rng.random() < aug.get("grayscale", 0.0):
        x = _luma(x).expand(3, -1, -1).clone()
    return normalise(x, pp)


class PhotoSet(torch.utils.data.Dataset):
    """items: dicts path, target and weight (one per output: the 8 codes, then no-hazard; weight 0 = masked). Keys are
    row indices, or (row, epoch) pairs for training so that augmentation depends on (seed, epoch, row) only, whatever
    the worker. Yields (pixels, target, weight, row index), target and weight cut to n_out outputs."""

    def __init__(self, items, pp, train=False, aug=None, seed=0, n_out=len(CODES)):
        self.items, self.pp, self.train, self.aug, self.seed, self.n_out = items, pp, train, aug, seed, n_out

    def __len__(self):
        return len(self.items)

    def __getitem__(self, key):
        i, epoch = key if isinstance(key, tuple) else (key, 0)
        item = self.items[i]
        img = load_photo(item["path"])
        if self.train:
            x = train_transform(img, self.pp, random.Random(f"{self.seed}:{epoch}:{i}"), self.aug)
        else:
            x = eval_transform(img, self.pp)
        return (x, torch.tensor(item["target"][:self.n_out], dtype=torch.float32),
                torch.tensor(item["weight"][:self.n_out], dtype=torch.float32), i)


def make_loader(dataset, keys, batch_size, workers, device):
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, sampler=keys, num_workers=workers,
                                       pin_memory=device.type == "cuda", drop_last=False)


# ----------------------------------------------------------------------------------------------- losses

def cell_loss(logits, targets, kind="bce", gamma_neg=4.0, gamma_pos=0.0, clip=0.05, focal_gamma=2.0, eps=1e-8):
    """Per-cell loss (float32). asl: asymmetric loss (Ridnik et al. 2021): positives (1 - p)^gamma_pos * -log p;
    negatives p_m^gamma_neg * -log(1 - p_m), p_m = max(p - clip, 0) (a negative below the clip adds nothing).
    focal: the sigmoid focal loss (1 - p_t)^gamma * BCE. bce: BCE-with-logits."""
    z = logits.float()
    if kind == "bce":
        return nn.functional.binary_cross_entropy_with_logits(z, targets, reduction="none")
    p = torch.sigmoid(z)
    if kind == "focal":
        bce = nn.functional.binary_cross_entropy_with_logits(z, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        return bce * (1 - p_t).pow(focal_gamma)
    if kind != "asl":
        raise ValueError(kind)
    q = (1 - p + clip).clamp(max=1.0) if clip > 0 else 1 - p          # q = 1 - p_m
    pos = -nn.functional.logsigmoid(z) * (1 - p).pow(gamma_pos)
    neg = -torch.log(q.clamp(min=eps)) * (1 - q).pow(gamma_neg)
    return targets * pos + (1 - targets) * neg


def masked_loss(logits, targets, weights, **loss_args):
    """Cell losses times their weights, summed, divided by the summed weight. A cell of weight 0 (a code an external
    photo does not label, its no-hazard output) adds nothing to the loss and gets no gradient."""
    return (cell_loss(logits, targets, **loss_args) * weights).sum() / weights.sum().clamp_min(1e-12)


def masked_bce(logits, targets, weights):
    return masked_loss(logits, targets, weights, kind="bce")


# ----------------------------------------------------------------------------------------------- model

class Classifier(nn.Module):
    """backbone (pooled feature) -> dropout -> linear head (one logit per code) and, beside it, a 1-logit no-hazard
    head. forward gives the 8 code logits, then the no-hazard logit when that head exists. The pooled feature is the
    transformers pooler_output, or timm's forward_head(forward_features(x), pre_logits=True) (framework "timm")."""

    def __init__(self, backbone, hidden, n_codes, dropout, none_head=True, kind=None, framework="transformers"):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_codes)
        self.none_head = nn.Linear(hidden, 1) if none_head else None
        self.kind, self.framework = kind, framework

    @property
    def n_out(self):
        return self.head.out_features + (1 if self.none_head is not None else 0)

    def forward(self, pixel_values):
        return self.features_and_logits(pixel_values)[1]

    def pooled(self, pixel_values):
        if self.framework == "timm":
            return self.backbone.forward_head(self.backbone.forward_features(pixel_values), pre_logits=True)
        return self.backbone(pixel_values=pixel_values).pooler_output

    def features_and_logits(self, pixel_values):
        """(pooled feature, logits): the OOF embedding and the logits of the same pass."""
        pooled = self.pooled(pixel_values)
        z = self.dropout(pooled)
        logits = self.head(z)
        if self.none_head is not None:
            logits = torch.cat([logits, self.none_head(z)], dim=1)
        return pooled, logits


def feature_dim(backbone, kind):
    if kind == "eva02":
        return int(backbone.num_features)
    if kind == "convnext":
        return int(backbone.config.hidden_sizes[-1])
    return int(backbone.config.hidden_size)


def enable_grad_checkpointing(backbone, framework):
    """True when the backbone checkpoints its blocks: timm set_grad_checkpointing (non-reentrant in timm 1.0.15), or
    transformers gradient_checkpointing_enable where supported (ConvNeXt is not: False)."""
    if framework == "timm":
        backbone.set_grad_checkpointing(True)
        return True
    if getattr(backbone, "supports_gradient_checkpointing", False):
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return True
    return False


class LayerDrop:
    """Stochastic depth for an encoder whose layers return the new hidden states (SigLIP): a forward hook replaces a
    layer's output y by x + (y - x) * mask / keep, mask ~ Bernoulli(keep) per sample, in train mode only. The mask is
    drawn from the device RNG inside the layer call, so a gradient-checkpointing recompute (RNG state restored by
    torch.utils.checkpoint) draws the same one."""

    def __init__(self, layers, rates):
        self.rates = [float(r) for r in rates]
        self.handles = [layer.register_forward_hook(self._hook(r)) for layer, r in zip(layers, self.rates) if r > 0]

    @staticmethod
    def _hook(rate):
        keep = 1.0 - rate

        def hook(module, args, output):
            if not module.training or not args or not torch.is_tensor(output):
                return output
            x = args[0]
            mask = torch.empty((x.shape[0],) + (1,) * (x.ndim - 1), dtype=output.dtype, device=output.device)
            return x + (output - x) * (mask.bernoulli_(keep) / keep)
        return hook

    def remove(self):
        for handle in self.handles:
            handle.remove()


def apply_drop_path(backbone, kind, rate):
    """SigLIP: LayerDrop hooks, rate linear 0 -> `rate` over the encoder layers. DINOv2, ConvNeXt, EVA-02: built with
    their own drop path (config drop_path_rate / timm drop_path_rate, build_backbone); the largest rate found in the
    module is reported. Returns a description for the summary."""
    if kind == "siglip":
        if rate <= 0:
            return {"rate": 0.0, "how": "off"}
        layers = backbone.vision_model.encoder.layers
        n = len(layers)
        rates = [rate * i / (n - 1) for i in range(n)] if n > 1 else [rate]
        LayerDrop(layers, rates)
        return {"rate": rate, "how": "siglip whole-layer stochastic depth (forward hooks), linear 0 -> rate"}
    found = max((float(getattr(m, "drop_prob", 0.0) or 0.0) for m in backbone.modules()
                 if type(m).__name__.endswith("DropPath")), default=0.0)
    how = {"dinov2": "dinov2 config drop_path_rate (per residual branch, uniform)",
           "convnext": "convnext config drop_path_rate (per block, linear 0 -> rate over the blocks)",
           "eva02": "timm drop_path_rate (per residual branch, linear 0 -> rate over the blocks)"}.get(kind, kind)
    return {"rate": round(found, 6), "how": how if found > 0 else "off"}


def _checkpoint_state(weights_dir, prefix="", strip=False):
    """Tensors of a checkpoint folder whose keys start with `prefix` (stripped when `strip`): model.safetensors, or
    pytorch_model.bin read with torch.load(weights_only=True) (ConvNeXt V1 has no safetensors file)."""
    weights_dir = Path(weights_dir)
    st, pt = weights_dir / "model.safetensors", weights_dir / "pytorch_model.bin"
    if st.is_file():
        from safetensors import safe_open
        state = {}
        with safe_open(str(st), framework="pt") as handle:
            for key in handle.keys():
                if key.startswith(prefix):
                    state[key] = handle.get_tensor(key)
        source = st
    elif pt.is_file():
        state = {k: v for k, v in torch.load(str(pt), map_location="cpu", weights_only=True).items()
                 if k.startswith(prefix)}
        source = pt
    else:
        raise FileNotFoundError(f"{weights_dir}: model.safetensors 도 pytorch_model.bin 도 없습니다")
    if not state:
        raise KeyError(f"{source}: {prefix!r} 아래 텐서가 없습니다")
    return {k[len(prefix):]: v for k, v in state.items()} if strip else state


def _vision_state(path, prefix):
    """Tensors under `prefix` of one safetensors file (the SigLIP text tower is never read)."""
    return _checkpoint_state(Path(path).parent, prefix)


def downloaded_revisions(weights_dir):
    """Commit hashes a weights folder records: `hf download --local-dir` metadata (first line of every
    .cache/huggingface/download/<file>.metadata), or the snapshot folder name of the hub cache."""
    weights_dir = Path(weights_dir)
    meta = weights_dir / ".cache" / "huggingface" / "download"
    found = set()
    for record in sorted(meta.glob("*.metadata")) if meta.is_dir() else []:
        lines = record.read_text(encoding="utf-8").splitlines()
        if lines:
            found.add(lines[0].strip())
    if not found and weights_dir.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", weights_dir.name):
        found.add(weights_dir.name)
    return found


def check_revision(spec, weights_dir):
    """True when the folder records the pinned revision, False when it records none; Refused on another one."""
    found = downloaded_revisions(weights_dir)
    if not found:
        return False
    if found != {spec["revision"]}:
        raise Refused(f"{weights_dir}: 내려받은 리비전 {sorted(found)} 이 고정값 {spec['revision']} 과 다릅니다")
    return True


@contextlib.contextmanager
def hub_online():
    """kw.rt.vlm (imported above) sets HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 for the shipped runtime, so
    huggingface_hub refuses every request (OfflineModeIsEnabled). --allow-download lifts that for the one
    snapshot_download call: the hub reads its module constant on each request (constants.is_offline_mode() in hub 1.x),
    so the constant and both variables are switched off here and put back afterwards. Same path for every backbone
    (eva02 too: timm.create_model(pretrained=False) never downloads)."""
    from huggingface_hub import constants as hub_constants
    names = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    old_env, old_const = {n: os.environ.get(n) for n in names}, hub_constants.HF_HUB_OFFLINE
    hub_constants.HF_HUB_OFFLINE = False
    os.environ.update({n: "0" for n in names})
    try:
        yield
    finally:
        hub_constants.HF_HUB_OFFLINE = old_const
        for n, v in old_env.items():
            if v is None:
                os.environ.pop(n, None)
            else:
                os.environ[n] = v


def resolve_weights(spec, weights_dir=None, allow_download=False):
    """(folder, source): --weights-dir, else KW_MODELS_DIR/<folder>, else the hub cache at the pinned revision (only the
    backbone's files: config, processor config, weights). allow_download: fetched from the Hub (hub_online)."""
    files = list(spec.get("files", WEIGHT_FILES))
    if weights_dir is not None:
        return Path(weights_dir), "weights-dir"
    local = paths.MODELS / spec["folder"]
    if all((local / name).is_file() for name in files):
        return local, "models-dir"
    try:
        from huggingface_hub import snapshot_download
        with hub_online() if allow_download else contextlib.nullcontext():
            folder = snapshot_download(spec["repo"], revision=spec["revision"], allow_patterns=files,
                                       local_files_only=not allow_download)
    except Exception as exc:                                   # noqa: BLE001 - any hub error means "not available"
        raise Refused(f"{spec['repo']}@{spec['revision'][:8]} 가중치가 {local} 에도 HF 캐시에도 없습니다 "
                      f"(--weights-dir 또는 --allow-download): {type(exc).__name__}") from None
    return Path(folder), "hf-cache"


def timm_model_name(weights_dir):
    """<architecture>.<tag> from a timm hub folder's config.json (the name timm.create_model knows)."""
    cfg = json.loads((Path(weights_dir) / "config.json").read_text(encoding="utf-8"))
    arch, tag = cfg.get("architecture"), (cfg.get("pretrained_cfg") or {}).get("tag")
    if not isinstance(arch, str) or not arch.startswith("eva02"):
        raise ValueError(f"{weights_dir}/config.json: architecture {arch!r} 는 eva02 가 아닙니다")
    return f"{arch}.{tag}" if tag else arch, cfg.get("pretrained_cfg") or {}


def build_backbone(spec, weights_dir, drop_path=0.0):
    """The vision module with the checkpoint's weights (strict: every key must match). DINOv2 and ConvNeXt get
    drop_path_rate = drop_path in their config, EVA-02 in timm.create_model (no parameters, so the weights load the
    same). EVA-02: timm.create_model(name, pretrained=False, num_classes=0, drop_path_rate), the repo's model.safetensors
    through timm's eva checkpoint_filter_fn, the classifier dropped; the module gets kw_timm = {name, pretrained_cfg}."""
    weights_dir = Path(weights_dir)
    if spec["kind"] == "eva02":
        timm = import_timm()
        from timm.models.eva import checkpoint_filter_fn
        name, pcfg = timm_model_name(weights_dir)
        model = timm.create_model(name, pretrained=False, drop_path_rate=float(drop_path), **TIMM_CREATE_KWARGS)
        state = checkpoint_filter_fn(_checkpoint_state(weights_dir), model)
        state = {k: v for k, v in state.items() if not k.startswith("head.")}
        model.load_state_dict(state, strict=True)
        model.kw_timm = {"name": name, "pretrained_cfg": pcfg}
        return model.float()
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(str(weights_dir), local_files_only=True)
    if spec["kind"] == "siglip":
        from transformers import SiglipVisionModel
        vcfg = getattr(config, "vision_config", config)
        vcfg._attn_implementation = "sdpa"
        model = SiglipVisionModel(vcfg)
        state = _checkpoint_state(weights_dir, "vision_model.")
    elif spec["kind"] == "dinov2":
        from transformers import Dinov2WithRegistersModel
        config._attn_implementation = "sdpa"
        if drop_path > 0:
            config.drop_path_rate = float(drop_path)
        model = Dinov2WithRegistersModel(config)
        state = _checkpoint_state(weights_dir)
    elif spec["kind"] == "convnext":
        from transformers import ConvNextModel
        if drop_path > 0:
            config.drop_path_rate = float(drop_path)
        model = ConvNextModel(config)
        state = _checkpoint_state(weights_dir, "convnext.", strip=True)   # ConvNextForImageClassification file
    else:
        raise ValueError(spec["kind"])
    model.load_state_dict(state, strict=True)
    return model.float()


def default_backbone_factory(spec, args):
    """(backbone, preprocess, info) of the real checkpoint. Tests hand main() another factory (tiny configs)."""
    weights_dir, source = resolve_weights(spec, args.weights_dir, args.allow_download)
    verified = check_revision(spec, weights_dir)
    if not verified:
        print(f"경고: {weights_dir} 에 리비전 기록이 없어 {spec['revision'][:8]} 인지 확인하지 못했습니다", flush=True)
    pp = read_preprocess(weights_dir, spec, args.image_size)
    backbone = build_backbone(spec, weights_dir, args.drop_path)
    return backbone, pp, {"weights_dir": str(weights_dir), "weights_source": source, "revision_verified": verified}


def backbone_config_dict(backbone):
    """The backbone config for inference: version-specific keys dropped, drop path off (eval ignores it anyway), a
    1000-class label map (ConvNeXt's) dropped."""
    config = {k: v for k, v in backbone.config.to_dict().items() if k not in CONFIG_DROP}
    if "drop_path_rate" in config:
        config["drop_path_rate"] = 0.0
    if len(config.get("id2label") or {}) > 2:
        config.pop("id2label", None)
        config.pop("label2id", None)
    return config


def backbone_meta(backbone, spec, info, hidden):
    """config.json "backbone" block. transformers: model_class, config_class, config (the runtime's kw_cls_v1 fields).
    timm: framework, timm_version, timm_model_name, timm_create_kwargs, pretrained_cfg (load with
    timm.create_model(timm_model_name, pretrained=False, **timm_create_kwargs) + load_state_dict)."""
    meta = {"repo": spec["repo"], "revision": spec["revision"], "revision_verified": info.get("revision_verified"),
            "license": spec.get("license"), "weights_dtype": "bfloat16", "feature_dim": hidden}
    if spec.get("framework") == "timm":
        import timm
        kw = getattr(backbone, "kw_timm", None) or info.get("kw_timm") or {}
        meta.update(framework="timm", timm_version=timm.__version__, timm_model_name=kw.get("name"),
                    timm_create_kwargs=dict(TIMM_CREATE_KWARGS), pretrained_cfg=kw.get("pretrained_cfg"),
                    output="forward_head(forward_features(x), pre_logits=True)")
        return meta
    meta.update(framework="transformers", model_class=type(backbone).__name__,
                config_class=type(backbone.config).__name__, config=backbone_config_dict(backbone),
                output="pooler_output")
    return meta


def save_model(model_dir, clf, meta):
    """model_dir (temporary folder, then renamed): backbone.safetensors (bf16, the module's own state-dict keys: the
    transformers module's, or timm's as is), head.safetensors (fp32: weight, bias of the 8-code head, none.weight,
    none.bias of the no-hazard head), config.json."""
    from safetensors.torch import save_file
    model_dir = Path(model_dir)
    tmp = model_dir.with_name(f".{model_dir.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    backbone = {k: v.detach().to("cpu", torch.bfloat16).contiguous() for k, v in clf.backbone.state_dict().items()}
    save_file(backbone, str(tmp / "backbone.safetensors"), metadata={"format": "pt"})
    head = {k: v.detach().to("cpu", torch.float32).contiguous() for k, v in clf.head.state_dict().items()}
    if clf.none_head is not None:
        head.update({f"{NONE}.{k}": v.detach().to("cpu", torch.float32).contiguous()
                     for k, v in clf.none_head.state_dict().items()})
    save_file(head, str(tmp / "head.safetensors"), metadata={"format": "pt"})
    for name in ("backbone.safetensors", "head.safetensors"):
        os.chmod(tmp / name, 0o644)                             # safetensors writes 0600; let any user read them
    write_json(tmp / "config.json", meta)
    if model_dir.exists():
        old = model_dir.with_name(f".{model_dir.name}.old-{os.getpid()}")
        os.replace(model_dir, old)
        shutil.rmtree(old, ignore_errors=True)
    os.replace(tmp, model_dir)


FOLD_MODEL_MIN_FREE_GIB = 200   # review 12/03: well above what the rest of the B200 queue needs


def save_fold_model(out, clf, meta, holdout, max_steps=0):
    """Fold mode, after summary.json (and after the rows dump): out/fold_model/ in the model/ format (bf16 backbone,
    fp32 heads, config.json with train.fold = K), so features of any recipe can be computed later out-of-fold.
    Optional: KW_CLF_SAVE_FOLD=0, a --max-steps run or a nearly full disk skips it; any failure is written to
    fold_model_info.json and never fails the step. No reload or selfcheck (the OOF file is the reference)."""
    info = {"fold": holdout, "saved": False}
    t = time.time()
    try:
        if os.environ.get("KW_CLF_SAVE_FOLD", "1") == "0":
            info["skipped"] = "KW_CLF_SAVE_FOLD=0"
        elif max_steps:
            info["skipped"] = f"--max-steps {max_steps} (probe or smoke run)"
        else:
            free = shutil.disk_usage(out).free / 2 ** 30
            need = float(os.environ.get("KW_CLF_FOLD_MIN_FREE_GIB") or FOLD_MODEL_MIN_FREE_GIB)
            if free < need:
                info["skipped"] = f"{free:.0f} GiB free < {need:.0f}"
            else:
                if os.environ.get("KW_CLF_FOLD_SAVE_FAIL"):       # tests: force the failure path
                    raise OSError("forced failure (KW_CLF_FOLD_SAVE_FAIL)")
                save_model(out / "fold_model", clf, meta() if callable(meta) else meta)
                info.update(saved=True, bytes={f.name: f.stat().st_size for f in sorted((out / "fold_model").iterdir())})
    except Exception as exc:                                    # never fail the step: OOF and summary.json are written
        info["error"] = repr(exc)[:500]
        shutil.rmtree(out / f".fold_model.tmp-{os.getpid()}", ignore_errors=True)
        print(f"경고: fold_model 저장 실패 ({type(exc).__name__}); OOF 결과는 그대로입니다", flush=True)
    info["seconds"] = round(time.time() - t, 2)
    try:
        write_json(out / "fold_model_info.json", info)
    except Exception:
        pass
    return info


def load_classifier(model_dir, device="cpu"):
    """(Classifier in eval mode on `device`, config) from a model/ folder written by this tool. Needs no original
    weights: the backbone is rebuilt from the config saved with it (transformers class + config, or
    timm.create_model(name, pretrained=False, **create_kwargs)). The no-hazard head is loaded when saved."""
    from safetensors.torch import load_file
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("format") != FORMAT:
        raise ValueError(f"{model_dir}: format {cfg.get('format')!r} != {FORMAT}")
    bmeta = cfg["backbone"]
    framework = bmeta.get("framework", "transformers")
    if framework == "timm":
        timm = import_timm()
        backbone = timm.create_model(bmeta["timm_model_name"], pretrained=False, **bmeta.get("timm_create_kwargs", {}))
    else:
        import transformers
        bcfg = getattr(transformers, bmeta["config_class"]).from_dict(dict(bmeta["config"]))
        model_cls = getattr(transformers, bmeta["model_class"])
        if getattr(model_cls, "_supports_sdpa", False):
            bcfg._attn_implementation = "sdpa"
        backbone = model_cls(bcfg)
    backbone.load_state_dict(load_file(str(model_dir / "backbone.safetensors")), strict=True)
    head_cfg = cfg["head"]
    tensors = load_file(str(model_dir / "head.safetensors"))
    none_cfg = head_cfg.get("none")
    clf = Classifier(backbone.float(), head_cfg["in_features"], head_cfg["out_features"], head_cfg["dropout"],
                     none_head=bool(none_cfg), kind=BACKBONES.get(cfg.get("model"), {}).get("kind"),
                     framework=framework)
    clf.head.load_state_dict({"weight": tensors["weight"], "bias": tensors["bias"]}, strict=True)
    if none_cfg:
        clf.none_head.load_state_dict({"weight": tensors[f"{NONE}.weight"], "bias": tensors[f"{NONE}.bias"]},
                                      strict=True)
    return clf.to(device).eval(), cfg


@torch.no_grad()
def predict(clf, items, pp, device, amp, batch_size, workers, with_features=False, tta=False):
    """Probabilities [n, 8 codes] in item order (eval transform). with_features: a dict with probs [n, 8], logits
    [n, 8], p_none [n] (None without the no-hazard head) and features [n, F] (pooler_output) of the same pass; with tta
    also logits_tta (the mean of the logits of the photo and its horizontal flip), probs_tta (their sigmoid) and
    p_none_tta (sigmoid of the mean no-hazard logit). The flip is of the preprocessed pixels (x.flip(-1)), which equals
    preprocessing the flipped photo: 20 of 20 real photos identical at 512 bilinear and 448 bicubic."""
    clf.eval()
    n_codes = clf.head.out_features
    loader = make_loader(PhotoSet(items, pp), list(range(len(items))), batch_size, workers, device)
    logit_out, feat_out, flip_out = [], [], []
    for x, _y, _w, _i in loader:
        x = to_device(x, device)
        with autocast(device, amp):
            feats, logits = clf.features_and_logits(x)
            flipped = clf(x.flip(-1)) if tta else None
        logit_out.append(logits.float().cpu())
        if with_features:
            feat_out.append(feats.float().cpu())
        if tta:
            flip_out.append(flipped.float().cpu())
    empty = torch.zeros((0, clf.n_out))
    logits = torch.cat(logit_out) if logit_out else empty
    probs = torch.sigmoid(logits[:, :n_codes]).numpy()
    if not with_features:
        return probs
    has_none = clf.none_head is not None
    out = {"probs": probs, "logits": logits[:, :n_codes].numpy(),
           "p_none": torch.sigmoid(logits[:, n_codes]).numpy() if has_none else None,
           "features": torch.cat(feat_out).numpy() if feat_out else np.zeros((0, 0), dtype=np.float32)}
    if tta:
        mean = (logits + (torch.cat(flip_out) if flip_out else empty)) / 2
        out.update(logits_tta=mean[:, :n_codes].numpy(), probs_tta=torch.sigmoid(mean[:, :n_codes]).numpy(),
                   p_none_tta=torch.sigmoid(mean[:, n_codes]).numpy() if has_none else None)
    return out


@torch.no_grad()
def dump_rows(out, tag, clf, roles, pp, device, amp, batch_size, workers, source="in_memory"):
    """Post-hoc raw material, written after summary.json (see the module docstring). roles: [(role, items)] with role
    train | heldout | ext (empty lists add nothing). Every row through clf, plain and hflip pass, the same autocast as
    the OOF pass. Returns the number of rows. Raises on any problem; the caller records it."""
    t = time.time()
    items = [it for _role, group in roles for it in group]
    ids = [{"sample_id": it["sample_id"], "role": role} for role, group in roles for it in group]
    clf.eval()
    loader = make_loader(PhotoSet(items, pp), list(range(len(items))), batch_size, workers, device)
    feats, logits = [], []
    for x, _y, _w, _i in loader:
        if STOP.get("reason"):                                   # SIGTERM: do not spend the kill grace on extras
            raise RuntimeError("SIGTERM during the rows dump")
        x = to_device(x, device)
        with autocast(device, amp):
            f0, z0 = clf.features_and_logits(x)
            f1, z1 = clf.features_and_logits(x.flip(-1))
        feats.append(torch.stack([f0.float(), f1.float()], 1).cpu())
        logits.append(torch.stack([z0.float(), z1.float()], 1).cpu())
    if not feats:
        raise RuntimeError("no rows to dump")
    w = [torch.cat([clf.head.weight, clf.head.bias[:, None]], 1)]
    if clf.none_head is not None:
        w.append(torch.cat([clf.none_head.weight, clf.none_head.bias[:, None]], 1))
    feat = torch.cat(feats).numpy().astype(np.float16)
    logit = torch.cat(logits).numpy().astype(np.float32)
    write_npy(out / f"rows_{tag}_feat.npy", feat)
    write_npy(out / f"rows_{tag}_logits.npy", logit)
    write_npy(out / f"head_{tag}.npy", torch.cat(w).detach().float().cpu().numpy())
    n_by_role = {}
    for r in ids:
        n_by_role[r["role"]] = n_by_role.get(r["role"], 0) + 1
    write_json(out / f"rows_{tag}_meta.json",
               {"tag": tag, "source": source, "amp": None if amp is None else str(amp).replace("torch.", ""),
                "seconds": round(time.time() - t, 2), "n_by_role": n_by_role, "feature_dim": int(feat.shape[2]),
                "n_out": int(logit.shape[2]), "codes": list(CODES), "has_none": clf.none_head is not None,
                "views": ["plain", "hflip"], "feat_dtype": "float16", "logits_dtype": "float32"})
    write_json(out / f"rows_{tag}_ids.json", ids)               # last: its presence means the dump is complete
    return len(items)


def _rows_partials(out, tag):
    """Files of a rows dump for `tag`, finished or not (temporary names of write_atomic included)."""
    return [p for pattern in (f"rows_{tag}_*", f"head_{tag}.npy", f".rows_{tag}_*", f".head_{tag}.npy.tmp-*")
            for p in out.glob(pattern)]


def dump_rows_safely(out, tag, clf, roles, pp, device, amp, batch_size, workers, source):
    """dump_rows; never raises. On failure removes the partial files and writes rows_<tag>_error.json."""
    t = time.time()
    try:
        (out / f"rows_{tag}_error.json").unlink(missing_ok=True)
        n = dump_rows(out, tag, clf, roles, pp, device, amp, batch_size, workers, source=source)
        print(f"rows_{tag}: {n}장 덤프 ({time.time() - t:.1f}s)", flush=True)
    except Exception as exc:                                    # post-hoc extra: never fails or changes the run
        import traceback
        try:
            for p in _rows_partials(out, tag):
                p.unlink(missing_ok=True)
            write_json(out / f"rows_{tag}_error.json",
                       {"tag": tag, "error": repr(exc)[:2000], "traceback": traceback.format_exc()[-4000:],
                        "seconds": round(time.time() - t, 2)})
            print(f"경고: rows_{tag} 덤프 실패 ({type(exc).__name__}); 학습 결과는 그대로", flush=True)
        except Exception:
            pass


def ap_scores(y, prob):
    """Per-code AP (None for a code without positives) and the macro AP x 70 over the codes that have positives."""
    from sklearn.metrics import average_precision_score
    per = {}
    for j, code in enumerate(CODES):
        per[code] = round(float(average_precision_score(y[:, j], prob[:, j])), 6) if y[:, j].any() else None
    values = [v for v in per.values() if v is not None]
    return (round(70.0 * float(np.mean(values)), 4) if values else None), per


# ----------------------------------------------------------------------------------------------- data

def provided_items(rows, locator):
    """Training items of provided rows: the 8 decisions (by name, MAJOR_CODES order) and the no-hazard target (1 when
    none is positive); every output supervised."""
    order = list(header.header_codes())
    lost = [c for c in CODES if c not in order]
    if lost:
        raise ValueError(f"머리줄에 없는 코드 {lost}")
    answers = tl.decision_answers(rows)
    items = []
    for row, ans in zip(rows, answers):
        target = [1.0 if ans[order.index(c)] else 0.0 for c in CODES]
        items.append({"sample_id": row["sample_id"], "path": str(locator.path(row)),
                      "target": target + [0.0 if any(target) else 1.0], "weight": [1.0] * (len(CODES) + 1),
                      "external": False})
    return items


def external_items(ext_rows, weight):
    """Training items of external rows (kw.train_lora.load_external dicts): only their head_mask codes have weight; the
    no-hazard output is masked (the other codes of the photo are unknown)."""
    items = []
    for r in ext_rows:
        mask = set(r["mask"])
        items.append({"sample_id": r["sample_id"], "path": str(r["image_path"]),
                      "target": [1.0 if c in r["yes"] else 0.0 for c in CODES] + [0.0],
                      "weight": [float(weight) if c in mask else 0.0 for c in CODES] + [0.0], "external": True})
    return items


def load_ext(args, all_rows):
    ext_train = args.ext_train or Path(args.ext_heads).with_name("train_ext.jsonl")
    if not Path(ext_train).is_file():
        raise Refused(f"--ext-train 이 없고 {ext_train} 도 없습니다")
    try:
        ext_rows = tl.load_external(args.ext_heads, ext_train, args.ext_images, args.ext_image_mode,
                                    header.header_codes(), {row["sample_id"] for row in all_rows})
    except (ValueError, KeyError) as exc:
        raise Refused(f"--ext-heads: {exc}") from None
    outside = sorted({c for r in ext_rows for c in r["mask"]} - set(CODES))
    if outside:
        raise Refused(f"외부 head_mask 에 8코드 밖의 코드 {outside}")
    return ext_rows


# ----------------------------------------------------------------------------------------------- training

def llrd_scale(name, n_layers, decay):
    """ViT learning-rate factor of a backbone parameter (SigLIP, DINOv2): encoder layer i -> decay^(n_layers - 1 - i),
    embeddings -> decay^n_layers, anything after the encoder (post layer norm, SigLIP's MAP head, the final layer
    norm) -> 1."""
    match = LAYER_INDEX.search(name)
    if match:
        return decay ** (n_layers - 1 - int(match.group(1)))
    if ".embeddings." in name:
        return decay ** n_layers
    return 1.0


def convnext_layer_id(name, depths):
    """(layer id, top id) of a ConvNeXt parameter, the official ConvNeXt fine-tuning rule (optim_factory.
    get_num_layer_for_convnext) in transformers names: stem 0; stages 0 and 1 -> 1 and 2 (their downsampling too);
    stage 2 block j -> 3 + j // 3 and its downsampling 3; stage 3 and its downsampling -> top; the final layer norm
    above top. Top = 3 + ceil(depths[2] / 3) (12 for ConvNeXt-L's 3-3-27-3)."""
    if len(depths) != 4:
        raise ValueError(f"ConvNeXt LLRD needs 4 stages, not {depths}")
    top = 3 + math.ceil(depths[2] / 3)
    if ".embeddings." in name:
        return 0, top
    match = re.search(r"\.stages\.(\d+)\.(?:layers\.(\d+)|downsampling_layer)\.", name)
    if not match:
        return top + 1, top
    stage, block = int(match.group(1)), match.group(2)
    if stage < 2:
        return stage + 1, top
    if stage == 2:
        return (3 + int(block) // 3 if block is not None else 3), top
    return top, top


def eva_layer_id(name, n_blocks):
    """EVA-02 (timm names): blocks.i -> i, the stem (patch_embed, cls_token, pos_embed, reg_token) -> -1, the rest
    (norm, fc_norm) -> n_blocks (above the last block)."""
    match = re.search(r"\.blocks\.(\d+)\.", name)
    if match:
        return int(match.group(1))
    if name.split(".")[1] in ("patch_embed", "cls_token", "pos_embed", "reg_token"):
        return -1
    return n_blocks


def llrd_scales(clf, decay):
    """name -> lr factor of every backbone parameter. The last encoder layer (block, stage) and everything above it get
    1, each level below decay times less, the stem lowest."""
    bb, kind = clf.backbone, clf.kind
    if kind == "convnext":
        depths = list(bb.config.depths)
        return {n: decay ** max(0, convnext_layer_id(n, depths)[1] - convnext_layer_id(n, depths)[0])
                for n, _ in clf.named_parameters() if n.startswith("backbone.")}
    if kind == "eva02":
        n_blocks = len(bb.blocks)
        return {n: decay ** max(0, n_blocks - 1 - eva_layer_id(n, n_blocks))
                for n, _ in clf.named_parameters() if n.startswith("backbone.")}
    n_layers = int(bb.config.num_hidden_layers)
    return {n: llrd_scale(n, n_layers, decay) for n, _ in clf.named_parameters() if n.startswith("backbone.")}


def param_groups(clf, args):
    """AdamW groups: the heads (lr_head) and the backbone per LLRD level (lr_backbone * scale), each split into
    weight-decay (matrices) and no-decay (biases, norms, tokens)."""
    scales = llrd_scales(clf, args.llrd)
    groups = {}
    for name, p in clf.named_parameters():
        part = "backbone" if name.startswith("backbone.") else "head"
        scale = scales[name] if part == "backbone" else 1.0
        key = (part, round(scale, 12), p.ndim >= 2)
        groups.setdefault(key, []).append(p)
    out = []
    for (part, scale, decay), params in sorted(groups.items(), key=lambda kv: (kv[0][0], -kv[0][1], not kv[0][2])):
        out.append({"params": params, "lr": (args.lr_head if part == "head" else args.lr_backbone * scale),
                    "weight_decay": args.weight_decay if decay else 0.0, "part": part, "scale": scale,
                    "name": f"{part}{'' if decay else '_nd'}@{scale:.3g}"})
    return out


def warmup_cosine(start, total, warmup):
    """lr factor: 0 before `start`, linear warmup over `warmup` steps, then cosine to 0 at `total`."""
    def f(step):
        if step < start:
            return 0.0
        s = step - start
        if s < warmup:
            return (s + 1) / warmup
        span = max(1, total - start - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / span)))
    return f


def stage_schedule(groups, total, head_steps, warmup_ratio):
    """Per-group lr lambdas of one stage: heads from step 0 (warmup over a share of the head-only steps, or of all
    steps without them), backbone from the end of the head-only steps."""
    head_warm = max(1, int(round(warmup_ratio * (head_steps or total)))) if warmup_ratio > 0 else 0
    bb_warm = max(1, int(round(warmup_ratio * (total - head_steps)))) if warmup_ratio > 0 else 0
    return [warmup_cosine(0, total, head_warm) if g["part"] == "head" else warmup_cosine(head_steps, total, bb_warm)
            for g in groups]


class Ema:
    """Exponential moving average of every parameter; decay_t = min(decay, (1 + t) / (10 + t)) at update t."""

    def __init__(self, model, decay):
        self.decay, self.updates = float(decay), 0
        self.shadow = [p.detach().clone() for p in model.parameters()]

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for e, p in zip(self.shadow, model.parameters()):
            e.lerp_(p.detach(), 1.0 - d)

    @torch.no_grad()
    def copy_to(self, model):
        for e, p in zip(self.shadow, model.parameters()):
            p.copy_(e)


def epoch_keys(n, seed, stage, epoch):
    order = list(range(n))
    random.Random(f"order:{seed}:{stage}:{epoch}").shuffle(order)
    return [(i, epoch) for i in order]


def should_stop(step, deadline, max_steps):
    if STOP.get("reason"):
        return STOP["reason"]
    if max_steps and step >= max_steps:
        return "max_steps"
    if deadline is not None and time.time() >= deadline:
        return "max_minutes"
    return None


def set_backbone_frozen(clf, frozen):
    for p in clf.backbone.parameters():
        p.requires_grad_(not frozen)
    clf.backbone.train(not frozen)


class Trainer:
    """Runs the stages; keeps the global step, epoch counter, timing, history and the stop reason."""

    def __init__(self, clf, args, device, amp, memory, deadline, log_path, hooks=None):
        self.clf, self.args, self.device, self.amp, self.memory = clf, args, device, amp, memory
        self.deadline, self.log_path, self.hooks = deadline, log_path, hooks or {}
        self.step, self.gepoch, self.history, self.step_seconds, self.wait_seconds = 0, 0, [], [], []
        self.reason, self.nonfinite, self.ema, self.planned = None, False, None, 0
        self.loss_args = {"kind": args.loss, "gamma_neg": args.asl_gamma_neg, "gamma_pos": args.asl_gamma_pos,
                          "clip": args.asl_clip, "focal_gamma": args.focal_gamma}

    def run_stage(self, stage, dataset, epochs, head_epochs, ema_decay):
        """One stage: a fresh AdamW, `head_epochs` head-only epochs then full fine-tuning; EMA over the stage when
        ema_decay > 0. Returns False when training stopped."""
        args, clf, n = self.args, self.clf, len(dataset)
        per_epoch = math.ceil(n / args.batch_size)
        total, head_steps = per_epoch * epochs, per_epoch * head_epochs
        groups = param_groups(clf, args)
        optim = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
        sched = torch.optim.lr_scheduler.LambdaLR(optim, stage_schedule(groups, total, head_steps, args.warmup_ratio))
        if ema_decay > 0:
            self.ema = Ema(clf, ema_decay)
        for k in range(epochs):
            phase = "head" if k < head_epochs else "full"
            self.reason = should_stop(self.step, self.deadline, args.max_steps)
            if self.reason:
                break
            clf.train()
            set_backbone_frozen(clf, phase == "head")
            t_epoch, losses, t_ready = time.time(), [], time.time()
            keys = epoch_keys(n, args.seed, stage, self.gepoch)
            info = {"stage": stage, "phase": phase, "epoch": self.gepoch + 1}
            for x, y, w, idx in make_loader(dataset, keys, args.batch_size, args.workers, self.device):
                self.reason = should_stop(self.step, self.deadline, args.max_steps)
                if self.reason:
                    break
                t0 = time.time()
                self.wait_seconds.append(t0 - t_ready)
                x, y, w = (to_device(t, self.device) for t in (x, y, w))
                with autocast(self.device, self.amp):
                    logits = clf(x)
                loss = masked_loss(logits, y, w, **self.loss_args)
                value = float(loss.item())
                if not math.isfinite(value):                   # checked before any update: the weights stay finite
                    self.nonfinite, self.reason = True, "nonfinite_loss"
                    break
                optim.zero_grad(set_to_none=True)
                loss.backward()
                if "on_step" in self.hooks:
                    self.hooks["on_step"](info, clf, [dataset.items[i]["sample_id"] for i in idx.tolist()])
                norm = torch.nn.utils.clip_grad_norm_([p for p in clf.parameters() if p.grad is not None],
                                                      args.clip_norm if args.clip_norm > 0 else math.inf)
                if not math.isfinite(float(norm)):
                    self.nonfinite, self.reason = True, "nonfinite_grad"
                    break
                optim.step()
                sched.step()
                if self.ema is not None and ema_decay > 0:
                    self.ema.update(clf)
                sync(self.device)                               # honest step time
                self.step += 1
                self.memory.sample()
                t_ready = time.time()
                self.step_seconds.append(t_ready - t0)
                losses.append(value)
            self.gepoch += 1
            if losses:
                lrs = {g["name"]: g["lr"] for g in optim.param_groups}
                top = max((g for g in optim.param_groups if g["part"] == "backbone"), key=lambda g: g["scale"])
                self.history.append({
                    "epoch": self.gepoch, "stage": stage, "phase": phase, "rows": n,
                    "loss": round(statistics.fmean(losses), 6), "steps": len(losses),
                    "seconds": round(time.time() - t_epoch, 2), "lr_backbone": top["lr"],
                    "lr_head": next(v for k, v in lrs.items() if k.startswith("head")),
                    "complete": not self.reason and len(losses) == per_epoch})
                write_jsonl(self.log_path, self.history)
                print(json.dumps({k: self.history[-1][k] for k in ("epoch", "stage", "phase", "loss", "seconds")}),
                      flush=True)
            if self.reason:
                break
        set_backbone_frozen(clf, False)
        del optim, sched
        return not self.reason

    def stats(self):
        s = self.step_seconds
        return {"steps_done": self.step, "steps_planned": self.planned,
                "epochs_done": sum(1 for h in self.history if h["complete"]),
                "first_step_seconds": round(s[0], 3) if s else None,
                "sec_per_step": round(statistics.median(s[1:]), 4) if len(s) > 1 else (round(s[0], 4) if s else None),
                "data_wait_seconds": round(sum(self.wait_seconds), 2), "nonfinite": self.nonfinite}


def prior_bias(items, n_out):
    """Log-odds of each output's training prevalence over its supervised cells (clipped away from 0 and 1)."""
    target = np.array([it["target"][:n_out] for it in items], dtype=np.float64)
    weight = np.array([it["weight"][:n_out] for it in items], dtype=np.float64)
    p = (target * weight).sum(0) / np.maximum(weight.sum(0), 1e-12)
    p = np.where(weight.sum(0) > 0, np.clip(p, 1e-3, 1 - 1e-3), 0.5)
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------------------------------- CLI

def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(BACKBONES), required=True)
    p.add_argument("--fold", required=True, help="0, 1, 2 (OOF on that fold) or all (every row; saves model/)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=STAGES, default="org",
                   help="org: organizer rows only; ext_then_org: external rows first (--ext-epochs), then org; "
                        "mixed: organizer and external rows together")
    p.add_argument("--train-file", type=Path, default=paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl")
    p.add_argument("--folds-file", type=Path, default=paths.SPLITS / "folds_v1_k3_seed42.json")
    p.add_argument("--images", choices=("jpeg", "png"), default="jpeg")
    p.add_argument("--weights-dir", type=Path, help="checkpoint folder (default KW_MODELS_DIR/<folder>, then HF cache)")
    p.add_argument("--allow-download", action="store_true", help="let huggingface_hub fetch the pinned revision")
    p.add_argument("--image-size", type=int, help="square input size (default: siglip2 512 from the processor, dinov2 448)")
    p.add_argument("--ext-heads", type=Path)
    p.add_argument("--ext-train", type=Path, help="default: train_ext.jsonl next to --ext-heads")
    p.add_argument("--ext-images", type=Path)
    p.add_argument("--ext-image-mode", choices=("crop", "full"), default="crop")
    p.add_argument("--ext-weight", type=float, default=1.0, help="loss weight of an external supervised cell")
    p.add_argument("--ext-epochs", type=int, default=2, help="--stage ext_then_org: epochs of the external stage")
    p.add_argument("--epochs", type=int, default=5, help="epochs of the main stage, head-only epochs included")
    p.add_argument("--warmup-head-epochs", type=int, default=1, help="first main-stage epochs with the backbone frozen")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--lr-backbone", type=float, default=1.5e-5, help="lr of the last encoder layer (LLRD top)")
    p.add_argument("--llrd", type=float, default=0.8, help="layer-wise lr decay per encoder layer downwards")
    p.add_argument("--lr-head", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1, help="dropout before the heads")
    p.add_argument("--drop-path", type=float, default=0.2, help="DINOv2 config drop_path_rate; SigLIP layer drop max")
    p.add_argument("--ema-decay", type=float, default=0.999, help="EMA of the weights (0 = off)")
    p.add_argument("--none-head", choices=("on", "off"), default="on", help="the 9th no-hazard output")
    p.add_argument("--loss", choices=("asl", "focal", "bce"), default="asl")
    p.add_argument("--asl-gamma-neg", type=float, default=4.0)
    p.add_argument("--asl-gamma-pos", type=float, default=0.0)
    p.add_argument("--asl-clip", type=float, default=0.05)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--crop-scale", type=float, nargs=2, default=(0.35, 1.0), metavar=("MIN", "MAX"))
    p.add_argument("--hflip", type=float, default=0.5)
    p.add_argument("--jitter", type=float, default=0.3, help="brightness, contrast, saturation factor range 1 +- this")
    p.add_argument("--grayscale", type=float, default=0.1, help="probability of a grayscale photo")
    p.add_argument("--blur", type=float, default=0.2, help="probability of a Gaussian blur")
    p.add_argument("--blur-sigma", type=float, nargs=2, default=(0.1, 2.0), metavar=("MIN", "MAX"))
    p.add_argument("--grad-checkpointing", choices=("on", "off"), default="on")
    p.add_argument("--amp", choices=("auto", "bf16", "off"), default="auto", help="auto = bf16 on CUDA, off elsewhere")
    p.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    p.add_argument("--workers", type=int, help="DataLoader workers (default: min(8, CPUs) on CUDA, 0 elsewhere)")
    p.add_argument("--max-minutes", type=float, help="stop training this long after the start; outputs still written")
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (0 = no limit)")
    p.add_argument("--dump-rows", choices=("on", "off"), default="on",
                   help="after summary.json: features and logits (plain + hflip) of every row (rows_<tag>_*.npy); "
                        "KW_CLF_NO_ROWS=1 also turns it off; skipped on any --max-steps run")
    p.add_argument("--overwrite", action="store_true", help="run again in a folder that already has summary.json")
    return p


def _sigterm(signum, _frame):
    STOP["reason"] = "sigterm"


def main(argv=None, backbone_factory=None, hooks=None):
    """hooks (tests): {"on_step": f(info, clf, sample_ids) after each backward, "after_train": f(clf, ema) before the
    EMA weights are copied in}."""
    t_start = time.time()
    args = build_parser().parse_args(argv)
    spec = dict(BACKBONES[args.model], name=args.model)
    if spec["framework"] == "timm":
        import_timm()                                           # fail fast (exit 2) before any data is read
    deadline = None if args.max_minutes is None else t_start + 60.0 * args.max_minutes
    fold = str(args.fold).lower()
    if args.epochs < 1 or args.batch_size < 1 or not 0 <= args.warmup_head_epochs <= args.epochs:
        raise Refused("--epochs / --batch-size 는 1 이상, --warmup-head-epochs 는 0..--epochs")
    if not 0 < args.crop_scale[0] <= args.crop_scale[1] <= 1:
        raise Refused("--crop-scale 은 0 < MIN <= MAX <= 1")
    if not 0 <= args.drop_path < 1 or not 0 <= args.ema_decay < 1 or not 0 < args.llrd <= 1:
        raise Refused("--drop-path 는 0..1 미만, --ema-decay 는 0..1 미만, --llrd 는 0 초과 1 이하")
    if (args.ext_images is None) != (args.ext_heads is None) or (args.ext_train and not args.ext_heads):
        raise Refused("--ext-heads 와 --ext-images 는 함께 씁니다 (--ext-train 은 --ext-heads 와 함께만)")
    if args.stage != "org" and not args.ext_heads:
        raise Refused(f"--stage {args.stage} 에는 --ext-heads / --ext-images 가 필요합니다")
    if args.stage == "ext_then_org" and args.ext_epochs < 1:
        raise Refused("--ext-epochs 는 1 이상")
    out = Path(args.out)
    if (out / "summary.json").is_file() and not args.overwrite:
        print(f"{out}/summary.json 이 이미 있습니다: 건너뜀 (--overwrite 로 다시)", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("summary.json", "train_log.jsonl"):
        (out / stale).unlink(missing_ok=True)
    STOP.clear()
    try:
        previous = signal.signal(signal.SIGTERM, _sigterm)
    except ValueError:                                          # not the main thread: no handler
        previous = None
    try:
        return run(args, spec, fold, out, deadline, t_start, backbone_factory, hooks or {})
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def run(args, spec, fold, out, deadline, t_start, backbone_factory, hooks):
    # ---- data first (fail fast, before the backbone loads) -----------------------------------------------
    try:
        all_rows = tl.load_rows(args.train_file)
        if fold == "all":
            holdout, train_rows, oof_rows = None, list(all_rows), []
        else:
            fold_of, n_folds = tl.load_fold_of(args.folds_file)
            if not fold.isdigit() or not 0 <= int(fold) < n_folds:
                raise ValueError(f"--fold 는 0..{n_folds - 1} 또는 all")
            holdout = int(fold)
            train_rows = tl.select_rows(all_rows, fold_of, holdout)
            oof_rows = [row for row in all_rows if fold_of[row["sample_id"]] == holdout]
            if not oof_rows:
                raise ValueError(f"fold {holdout} 에 행이 없습니다")
        locator = tl.ImageLocator(args.images)
        train_items = provided_items(train_rows, locator)
        oof_items = provided_items(oof_rows, locator)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise Refused(exc) from None
    ext_items = []
    if args.ext_heads and args.stage == "org":
        print("--stage org: --ext-heads 등은 쓰지 않습니다 (외부 행 없이 학습)", flush=True)
    elif args.ext_heads:
        ext_items = external_items(load_ext(args, all_rows), args.ext_weight)
    main_items = train_items + ext_items if args.stage == "mixed" else train_items
    missing = [it["path"] for it in train_items + ext_items + oof_items if not Path(it["path"]).is_file()]
    if missing:
        raise Refused(f"사진 {len(missing)}장이 없습니다 (예: {missing[0]})")

    device = pick_device(args.device)
    amp = amp_dtype(args.amp, device)
    if args.workers is None:
        args.workers = min(8, os.cpu_count() or 1) if device.type == "cuda" else 0
    if device.type == "cuda":
        tl.sdp_from_env()
    seed_everything(args.seed)
    memory = Memory(device)

    # ---- model -------------------------------------------------------------------------------------------
    t_load = time.time()
    backbone, pp, info = (backbone_factory or default_backbone_factory)(spec, args)
    hidden = feature_dim(backbone, spec["kind"])
    drop = apply_drop_path(backbone, spec["kind"], args.drop_path)
    gc_on = args.grad_checkpointing == "on" and enable_grad_checkpointing(backbone, spec["framework"])
    seed_everything(args.seed)
    clf = Classifier(backbone, hidden, len(CODES), args.dropout, none_head=args.none_head == "on", kind=spec["kind"],
                     framework=spec["framework"])
    n_out = clf.n_out
    with torch.no_grad():
        bias = torch.tensor(prior_bias(train_items + ext_items, n_out), dtype=torch.float32)
        clf.head.bias.copy_(bias[:len(CODES)])
        if clf.none_head is not None:
            clf.none_head.bias.copy_(bias[len(CODES):])
    clf.to(device)
    load_seconds = time.time() - t_load
    n_params = sum(p.numel() for p in clf.parameters())
    print(f"{args.model} fold {fold} stage {args.stage}: 학습 {len(train_items)}장 + 외부 {len(ext_items)}장, "
          f"OOF {len(oof_items)}장, 입력 {pp['size']}, {n_params / 1e6:.1f}M 파라미터, 출력 {n_out}, {device} amp={amp} "
          f"gc={gc_on} workers={args.workers} loss={args.loss} (불러오기 {load_seconds:.1f}s)", flush=True)

    aug = {"crop_scale": tuple(args.crop_scale), "hflip": args.hflip, "jitter": args.jitter,
           "grayscale": args.grayscale, "blur": args.blur, "blur_sigma": tuple(args.blur_sigma)}
    trainer = Trainer(clf, args, device, amp, memory, deadline, out / "train_log.jsonl", hooks)
    main_set = PhotoSet(main_items, pp, train=True, aug=aug, seed=args.seed, n_out=n_out)
    stages = []
    if args.stage == "ext_then_org":
        ext_set = PhotoSet(ext_items, pp, train=True, aug=aug, seed=args.seed, n_out=n_out)
        stages.append(("ext", ext_set, args.ext_epochs, 0, 0.0))
    stages.append(("mixed" if args.stage == "mixed" else "org", main_set, args.epochs, args.warmup_head_epochs,
                   args.ema_decay))
    trainer.planned = sum(math.ceil(len(ds) / args.batch_size) * ep for _, ds, ep, _, _ in stages)
    t_train = time.time()
    for name, dataset, epochs, head_epochs, ema_decay in stages:
        if not trainer.run_stage(name, dataset, epochs, head_epochs, ema_decay):
            break
    train_seconds = time.time() - t_train
    if not trainer.history:
        write_jsonl(out / "train_log.jsonl", [])
    stats = trainer.stats()
    reason = trainer.reason
    peak = memory.report()
    if "after_train" in hooks:
        hooks["after_train"](clf, trainer.ema)
    ema_info = {"decay": args.ema_decay, "used": False, "updates": 0}
    if trainer.ema is not None and trainer.ema.updates > 0:
        diff = max(float((e - p.detach()).abs().max()) for e, p in zip(trainer.ema.shadow, clf.parameters()))
        trainer.ema.copy_to(clf)
        ema_info.update(used=True, updates=trainer.ema.updates, max_abs_diff_vs_raw=round(diff, 8))
    trainer.ema = None

    # ---- outputs -----------------------------------------------------------------------------------------
    summary_extra = {}
    if oof_items:
        res = predict(clf, oof_items, pp, device, amp, args.eval_batch_size, args.workers, with_features=True,
                      tta=True)
        records = []
        for k, it in enumerate(oof_items):
            rec = {"sample_id": it["sample_id"], "image_id": image_id(it["sample_id"]),
                   "probs": {c: round(float(p), 6) for c, p in zip(CODES, res["probs"][k])},
                   "logits": {c: round(float(v), 5) for c, v in zip(CODES, res["logits"][k])}}
            if res["p_none"] is not None:
                rec["p_none"] = round(float(res["p_none"][k]), 6)
            rec["logits_tta"] = {c: round(float(v), 5) for c, v in zip(CODES, res["logits_tta"][k])}
            rec["probs_tta"] = {c: round(float(p), 6) for c, p in zip(CODES, res["probs_tta"][k])}
            if res["p_none_tta"] is not None:
                rec["p_none_tta"] = round(float(res["p_none_tta"][k]), 6)
            records.append(rec)
        write_jsonl(out / f"oof_f{holdout}.jsonl", records)
        write_npy(out / f"oof_f{holdout}_emb.npy", res["features"].astype(np.float16))   # pooled, row order
        write_json(out / f"oof_f{holdout}_emb_ids.json", [it["sample_id"] for it in oof_items])   # = oof_fK.jsonl
        y = np.array([it["target"] for it in oof_items], dtype=bool)
        macro, per = ap_scores(y[:, :len(CODES)], res["probs"])
        summary_extra.update(macro_ap_x70=macro, ap_per_code=per,
                             codes_without_positives=[c for c in CODES if per[c] is None])
        if res["p_none"] is not None and y[:, len(CODES)].any():
            from sklearn.metrics import average_precision_score
            summary_extra["ap_none"] = round(float(average_precision_score(y[:, len(CODES)], res["p_none"])), 6)
    def model_meta():                                           # config.json of model/ (all) and fold_model/ (fold)
        head_meta = {"in_features": hidden, "out_features": len(CODES), "dropout": args.dropout, "dtype": "float32"}
        if clf.none_head is not None:
            head_meta["none"] = {"keys": [f"{NONE}.weight", f"{NONE}.bias"], "shape": [1, hidden],
                                 "target": "1 when none of the 8 codes is positive (external rows masked)"}
        return {"format": FORMAT, "model": args.model, "backbone": backbone_meta(backbone, spec, info, hidden),
                "preprocess": pp, "codes": list(CODES), "head": head_meta,
                "train": {"fold": fold, "stage": args.stage, "rows": len(train_items), "external_rows": len(ext_items),
                          "steps": stats["steps_done"], "stopped_early": bool(reason), "loss": args.loss,
                          "ema": ema_info, "drop_path": drop}}
    if fold == "all":
        check = train_items[:SELFCHECK_PHOTOS]
        trained_prob = predict(clf, check, pp, device, amp, args.eval_batch_size, 0)
        meta = model_meta()
        clf.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        save_model(out / "model", clf, meta)
        del clf, backbone
        reloaded, _cfg = load_classifier(out / "model", device)
        reloaded_prob = predict(reloaded, check, pp, device, amp, args.eval_batch_size, 0)
        write_json(out / "model" / "selfcheck.json",
                   {"sample_ids": [it["sample_id"] for it in check], "device": device.type,
                    "amp": None if amp is None else str(amp).replace("torch.", ""), "codes": list(CODES),
                    "probs": [[float(p) for p in row] for row in reloaded_prob]})
        ref_paths = reference_photos()
        if ref_paths:
            ref_items = [{"path": str(p), "target": [0.0] * (len(CODES) + 1), "weight": [1.0] * (len(CODES) + 1)}
                         for p in ref_paths]
            with exact_fp32():
                ref = predict(reloaded, ref_items, pp, device, None, args.eval_batch_size, 0, with_features=True,
                              tta=True)
            lines = []
            for k, p in enumerate(ref_paths):
                line = {"image_id": p.stem, "probs": [float(v) for v in ref["probs"][k]]}
                if ref["p_none"] is not None:
                    line["p_none"] = float(ref["p_none"][k])
                line["probs_tta"] = [float(v) for v in ref["probs_tta"][k]]
                line["logits_tta"] = [float(v) for v in ref["logits_tta"][k]]
                if ref["p_none_tta"] is not None:
                    line["p_none_tta"] = float(ref["p_none_tta"][k])
                lines.append(line)
            write_jsonl(out / "model" / "reference_probs.jsonl", lines)
        else:
            print(f"경고: {paths.VAL_DIR / 'fold0' / 'images'} 에 JPEG 가 없어 reference_probs.jsonl 을 쓰지 않습니다",
                  flush=True)
        summary_extra["reference_probs"] = {
            "file": "model/reference_probs.jsonl" if ref_paths else None, "photos": len(ref_paths),
            "folder": str(paths.VAL_DIR / "fold0" / "images"), "weights": "saved model/ via load_classifier",
            "device": device.type, "amp": None, "tf32": False}
        model_bytes = {f.name: f.stat().st_size for f in sorted((out / "model").iterdir())}
        summary_extra.update(model_dir=str(out / "model"), model_bytes=model_bytes,
                             model_total_bytes=sum(model_bytes.values()),
                             reload_max_abs_diff=round(float(np.abs(reloaded_prob - trained_prob).max()), 6)
                             if len(check) else None)

    import transformers
    label_counts = {c: int(sum(it["target"][j] > 0 and it["weight"][j] > 0 for it in train_items + ext_items))
                    for j, c in enumerate(CODES + (NONE,))}
    summary = {
        "model": args.model, "backbone": spec["repo"], "revision": spec["revision"],
        "revision_verified": info.get("revision_verified"), "weights_dir": info.get("weights_dir"),
        "weights_source": info.get("weights_source"), "fold": fold, "mode": "all" if fold == "all" else "oof",
        "stage": args.stage, "stages": [{"stage": s, "rows": len(ds), "epochs": ep, "head_epochs": he}
                                        for s, ds, ep, he, _ in stages],
        "rows": {"train_provided": len(train_items), "train_external": len(ext_items), "oof": len(oof_items)},
        "external_ignored": bool(args.ext_heads) and args.stage == "org",
        "train_positives": label_counts, "epochs": args.epochs, **stats,
        "seconds": round(time.time() - t_start, 2), "load_seconds": round(load_seconds, 2),
        "train_seconds": round(train_seconds, 2), "peak_memory": peak,
        "stopped_early": bool(reason), "stop_reason": reason, **summary_extra,
        "ema": ema_info, "drop_path": drop, "outputs": n_out, "loss": args.loss,
        "input_size": pp["size"], "preprocess": pp, "params": n_params, "device": device.type,
        "amp": None if amp is None else "bf16", "grad_checkpointing": gc_on, "workers": args.workers,
        "hyperparameters": {k: (list(v) if isinstance(v, tuple) else v) for k, v in {
            "epochs": args.epochs, "warmup_head_epochs": args.warmup_head_epochs, "ext_epochs": args.ext_epochs,
            "batch_size": args.batch_size, "lr_backbone": args.lr_backbone, "llrd": args.llrd,
            "lr_head": args.lr_head, "weight_decay": args.weight_decay, "warmup_ratio": args.warmup_ratio,
            "clip_norm": args.clip_norm, "dropout": args.dropout, "drop_path": args.drop_path,
            "ema_decay": args.ema_decay, "none_head": args.none_head, "loss": args.loss,
            "asl_gamma_neg": args.asl_gamma_neg, "asl_gamma_pos": args.asl_gamma_pos, "asl_clip": args.asl_clip,
            "focal_gamma": args.focal_gamma, "seed": args.seed, "crop_scale": aug["crop_scale"],
            "hflip": args.hflip, "jitter": args.jitter, "grayscale": args.grayscale, "blur": args.blur,
            "blur_sigma": aug["blur_sigma"], "ext_weight": args.ext_weight,
            "max_minutes": args.max_minutes, "max_steps": args.max_steps}.items()},
        "train_file": str(args.train_file), "folds_file": None if fold == "all" else str(args.folds_file),
        "ext_heads": None if not args.ext_heads else str(args.ext_heads),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }
    write_json(out / "summary.json", summary)
    # ---- post-hoc extras (B200 return material): never change the outputs above or the exit code -----------------
    if (args.dump_rows == "on" and os.environ.get("KW_CLF_NO_ROWS", "") in ("", "0") and not STOP.get("reason")
            and not args.max_steps):
        tag = "all" if fold == "all" else f"f{holdout}"
        source = "reloaded_model_dir" if fold == "all" else ("ema_in_memory" if ema_info["used"] else "final_in_memory")
        dump_rows_safely(out, tag, reloaded if fold == "all" else clf,
                         [("train", train_items), ("heldout", oof_items), ("ext", ext_items)], pp, device, amp,
                         args.eval_batch_size, args.workers, source)
    if fold != "all" and not STOP.get("reason"):
        save_fold_model(out, clf, model_meta, holdout, args.max_steps)
    print(json.dumps({k: summary.get(k) for k in ("model", "fold", "stage", "rows", "steps_done", "sec_per_step",
                                                   "macro_ap_x70", "ap_none", "stopped_early", "stop_reason",
                                                   "peak_memory")}, ensure_ascii=False), flush=True)
    return 3 if stats["nonfinite"] else 0


if __name__ == "__main__":
    sys.exit(main())
