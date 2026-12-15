"""LoRA training for 실험 B with exact resume. The same code runs on the Mac (tiny model, CPU) and on Colab.

    .venv/bin/python -m kw.train_lora --train-file data/train_fmt/v1/train.jsonl \
        --folds-file splits/folds_v1_k3_seed42.json --holdout 0 --out runs/expB_f0 \
        [--ckpt-mirror /content/drive/MyDrive/kwater/ckpt/expB_f0]

Defaults are the organiser baseline's recipe (scripts/train.py), unchanged: LoRA r 16, alpha 32,
dropout 0.05 on the language model's attention and MLP projections; AdamW lr 1e-4, weight decay 0.01,
cosine schedule with 3% warmup; one photo per forward pass, 16 photos per optimizer step, gradient
clipping at 1.0; 3 epochs; 128..384 visual tokens; seed 42; loss on the answer tokens only; each
epoch's order is random.Random(seed + epoch).shuffle. No augmentation, no horizontal flips.

What is different from the baseline:
* the answer is the row's `target` string as written by kw.convert (official code names);
* photos are the re-encoded JPEGs of kw.evalinput by default (--images jpeg), found through
  data/val/idmap.csv; --images png reads the provided PNG files;
* --holdout K trains on every fold but K of --folds-file;
* exact resume: every --ckpt-every optimizer steps and at each epoch end the adapter, optimizer,
  scheduler, RNG states, position and running loss are written to OUT/ckpt/step-N (temporary folder,
  then rename), the last --keep are kept, and with --ckpt-mirror each one is also copied as one tar
  file. Running the same command again continues from the newest complete checkpoint (--resume
  auto); a checkpoint from a different configuration or different training rows is refused;
* every finished epoch leaves its adapter in OUT/epoch-N (epoch 2 and 3 are both evaluated later);
* --max-steps N stops after N optimizer steps in total without changing the schedule, so a short
  timing run can be continued later by the same command without --max-steps;
* --preflight runs a few optimizer steps on the longest samples and reports peak memory and seconds
  per step; nothing is checkpointed;
* --answer-logits-only (off by default) computes the output layer on the answer positions only. The
  loss is the same number; the full-vocabulary logits of the prompt positions are never built;
* --load-in-4bit (off by default; CUDA only; Q21 of 03_계획/모델개선_운영계획.md) is QLoRA: the base
  model's language-model linears are loaded as bitsandbytes NF4 with double quantization and bf16
  compute (QLORA_4BIT); the vision tower and lm_head stay bf16. LoRA, optimiser, schedule, prompt and
  pixels are unchanged, and only the LoRA weights are saved, so the adapter loads on the bf16 base for
  validation. The quantization settings enter the config hash (a 4-bit run never resumes a bf16 one or
  the reverse) and kw_train_meta.json; without the flag nothing written or hashed changes.
* a Qwen3.5 base model (config model_type qwen3_5, transformers >= 5.2; plan Q21 ②) gets LORA_QWEN35
  (same recipe, its projection names) and the enable_thinking=False prompt, and before training the LoRA
  modules per layer type and the trainable parameter count are printed; a layer whose token mixer has no
  LoRA stops the run. Qwen3-VL is untouched: LORA itself, the same prompt call, the same config hash.

One line is appended to experiments/log.jsonl when a run finishes (and one per preflight).
Dev-only (not shipped).
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import tarfile
import time
from pathlib import Path

from kw import explog, paths
from kw.rt import vlm

LORA = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
}
# --load-in-4bit: transformers BitsAndBytesConfig arguments (compute dtype by name). With skip modules
# given, transformers adds no default skips, so lm_head is listed here; "visual" keeps the vision tower
# (and its mergers) bf16, as it is in the bf16 validation that follows.
QLORA_4BIT = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "bfloat16",
    "llm_int8_skip_modules": ["visual", "lm_head"],
}
# Qwen3.5 (Q21 ②, transformers >= 5.2): 24 of its 32 language layers are Gated DeltaNet layers whose token
# mixer is `linear_attn` with other projection names, so LORA's regex would leave them without LoRA (only
# their MLP would be adapted). The recipe is the same - r 16, alpha 32, dropout 0.05, every Linear
# projection of each layer's token mixer and of its MLP, language model only - and only the names change:
#   full attention (8 layers)    self_attn.{q,k,v,o}_proj           (q_proj also carries the output gate)
#   Gated DeltaNet (24 layers)   linear_attn.in_proj_qkv            q, k, v of the delta rule
#                                linear_attn.in_proj_z              output gate (before the gated RMSNorm)
#                                linear_attn.in_proj_b, in_proj_a   write strength (beta) and decay, 32 outputs each
#                                linear_attn.out_proj               output, the o_proj of this mixer
#   every layer                  mlp.{gate,up,down}_proj
# Not adapted, as in the Qwen3-VL recipe: norms, the depthwise causal conv1d, A_log / dt_bias, embeddings,
# lm_head and the vision tower. On the 4B config this is 248 modules and 32,464,896 trainable parameters
# (Qwen3-VL-4B recipe: 252 modules, 33,030,144); without the linear_attn names it would be 21,233,664
# (the CDVQA Table I figure for Qwen3.5-4B r16).
LORA_QWEN35 = dict(LORA, target_modules=(
    r".*language_model\.layers\.\d+\.("
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj))"))
LORA_BY_MODEL_TYPE = {"qwen3_5": LORA_QWEN35}
TOKEN_MIXERS = {"linear_attention": "linear_attn", "full_attention": "self_attn"}   # layer type -> module name
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.03
CLIP_NORM = 1.0
COMPLETE = "COMPLETE"
DIE_ENV = "KW_TRAIN_DIE_AFTER_STEP"       # tests only: hard-exit after this optimizer step, like a dropped session
DIE_EXIT_CODE = 75
ID_PREFIX = "kwater-val-v1:"              # contract C3: image_id = md5(prefix + sample_id)


class Refused(SystemExit):
    """The run must not continue (wrong checkpoint, unsafe folder). Exit code 2."""

    def __init__(self, message):
        print("중단: " + message, file=sys.stderr, flush=True)
        super().__init__(2)


# ----------------------------------------------------------------------------------------------
# Data.

def load_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [row["sample_id"] for row in rows]
    if not rows or len(ids) != len(set(ids)):
        raise ValueError("학습 파일이 비어 있거나 sample_id 가 겹칩니다")
    for row in rows:
        if not isinstance(row.get("target"), str) or not row["target"] or not isinstance(row.get("user_text"), str):
            raise ValueError(f"{row['sample_id']}: target / user_text 가 문자열이 아닙니다")
    return rows


def load_fold_of(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {sample_id: int(fold) for sample_id, fold in data["fold_of"].items()}, int(data["n_folds"])


def select_rows(rows, fold_of, holdout):
    """Rows whose fold is not `holdout` (all rows when holdout is None), in file order."""
    if holdout is None:
        return list(rows)
    missing = [row["sample_id"] for row in rows if row["sample_id"] not in fold_of]
    if missing:
        raise ValueError(f"fold 파일에 없는 sample_id {len(missing)}개 (예: {missing[0]})")
    return [row for row in rows if fold_of[row["sample_id"]] != holdout]


class ImageLocator:
    """Where a training row's photo is: the provided PNG, or the JPEG copy made by kw.evalinput."""

    def __init__(self, kind):
        self.kind = kind
        self.idmap = {}
        if kind == "jpeg":
            idmap_path = paths.VAL_DIR / "idmap.csv"
            if not idmap_path.is_file():
                raise FileNotFoundError(
                    f"{idmap_path} 가 없습니다. 먼저 `python -m kw.evalinput build` 로 JPEG 사본을 만드세요 "
                    "(또는 --images png).")
            with idmap_path.open(encoding="utf-8", newline="") as handle:
                for record in csv.DictReader(handle):
                    self.idmap[record["sample_id"]] = (record["image_id"], record["fold"])

    def path(self, row):
        if self.kind == "png":
            return paths.TRAIN_DIR / row["image"]
        sample_id = row["sample_id"]
        image_id = hashlib.md5((ID_PREFIX + sample_id).encode("utf-8")).hexdigest()
        if sample_id in self.idmap:
            image_id, fold = self.idmap[sample_id]
            candidate = paths.VAL_DIR / f"fold{fold}" / "images" / f"{image_id}.jpg"
            if candidate.is_file():
                return candidate
        for candidate in sorted(paths.VAL_DIR.glob(f"fold*/images/{image_id}.jpg")):
            return candidate
        raise FileNotFoundError(f"{sample_id}: JPEG 사본이 없습니다 ({paths.VAL_DIR}/fold*/images/{image_id}.jpg)")


def repeat_factors(rows, threshold):
    """Repeat-factor sampling (LVIS): r(row) = max over its codes of max(1, sqrt(T / share of rows with the code))."""
    n = len(rows)
    share = {}
    for row in rows:
        for code in set(row.get("codes") or []):
            share[code] = share.get(code, 0) + 1 / n
    return [max([1.0] + [math.sqrt(threshold / share[code]) for code in set(row.get("codes") or [])]) for row in rows]


def epoch_order(n_rows, seed, epoch, factors=None):
    """Row indices of one epoch: a function of seed and epoch only (the baseline's shuffle)."""
    if factors is None:
        order = list(range(n_rows))
    else:                                   # stochastic rounding of the repeat factor, seeded per epoch
        rounding = random.Random(seed * 100003 + epoch)
        order = []
        for index, factor in enumerate(factors):
            order.extend([index] * (int(factor) + (rounding.random() < factor - int(factor))))
    random.Random(seed + epoch).shuffle(order)
    return order


# ----------------------------------------------------------------------------------------------
# One training sample (the baseline's encode_sample with training=True).

def encode_training_sample(processor, system_prompt, user_text, answer, image, model_type=None):
    """Processor batch for one photo with labels on the answer, end-of-turn and newline only.

    For a thinking model (Qwen3.5, vlm.THINKING_OFF_MODEL_TYPES) the prefix is the generation prompt with
    enable_thinking=False, which ends with the empty block "<think>\\n\\n</think>\\n\\n"; the template writes
    the same empty block in front of the last assistant turn, so the supervised tokens start right after
    it (checked as text here and as token ids below). The block itself is not supervised: it is part of
    the prompt at inference too."""
    extra = vlm.chat_template_kwargs(model_type)
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]}]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **extra)
    messages.append({"role": "assistant", "content": answer})
    full = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, **extra)
    if extra and not (prefix.endswith(vlm.THINK_OFF_SUFFIX) and full.startswith(prefix)
                      and full[len(prefix):].startswith(answer.strip())):
        raise RuntimeError("the answer does not follow the empty thinking block of the prompt")
    batch = processor(text=[full], images=[image], return_tensors="pt")
    ip = processor.image_processor
    n_image = int(batch["image_grid_thw"][0].prod()) // ip.merge_size ** 2
    # The baseline runs the processor a second time on the prefix. Its token ids are the prefix text
    # with the image placeholder repeated n_image times, so tokenising that text gives the same ids
    # without resizing the photo twice (tests/test_train_resume.py compares both ways).
    expanded = prefix.replace(processor.image_token, processor.image_token * n_image, 1)
    prefix_ids = processor.tokenizer(expanded, return_tensors="pt")["input_ids"]
    n = prefix_ids.shape[-1]
    if n >= batch["input_ids"].shape[-1] or not bool((batch["input_ids"][0, :n] == prefix_ids[0]).all()):
        raise RuntimeError("assistant mask prefix mismatch")
    labels = batch["input_ids"].clone()
    labels[:, :n] = -100
    if not bool((labels != -100).any()):
        raise RuntimeError("empty assistant labels")
    batch["labels"] = labels
    max_tokens = ip.size["longest_edge"] // (ip.patch_size * ip.merge_size) ** 2
    if n_image > max_tokens:
        raise RuntimeError(f"image token cap exceeded: {n_image}>{max_tokens}")
    return batch


# ----------------------------------------------------------------------------------------------
# Hashes that decide whether a checkpoint belongs to this run.

def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_json(value):
    return _sha256_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def model_fingerprint(model_dir):
    """Cheap identity of a model folder: its config and the names and sizes of its weight files."""
    model_dir = Path(model_dir)
    weights = sorted((p.name, p.stat().st_size) for p in model_dir.glob("*.safetensors"))
    return _sha256_json({"config": _sha256_bytes((model_dir / "config.json").read_bytes()), "weights": weights})


def run_identity(args, rows, system_prompt, precision, lora=None):
    """(config_hash, rows_hash, core): everything that changes the training trajectory, nothing else.

    Left out on purpose: --out, --max-steps, checkpoint cadence and mirror, gradient checkpointing
    (same arithmetic), units and notes. A run may therefore be continued in another folder, with
    another cadence or without the step cap. `lora` is lora_settings(model type); None means LORA.
    """
    core = {
        "seed": args.seed, "epochs": args.epochs, "grad_accum": args.grad_accum, "lr": args.lr,
        "weight_decay": WEIGHT_DECAY, "warmup_ratio": WARMUP_RATIO, "clip_norm": CLIP_NORM,
        "lora": LORA if lora is None else lora,
        "max_pixels": args.max_pixels, "min_pixels": args.min_pixels, "images": args.images, "rfs": args.rfs,
        "answer_logits_only": bool(args.answer_logits_only),      # same loss, but not bit-identical arithmetic
        "precision": precision, "model": model_fingerprint(args.model),
        "prompt_sha256": _sha256_bytes(system_prompt.encode("utf-8")),
        "rows_content": _sha256_json([[r["sample_id"], r["user_text"], r["target"]] for r in rows]),
    }
    if getattr(args, "load_in_4bit", False):    # only when on, so every bf16 run keeps its hash
        core["quantization"] = QLORA_4BIT
    return _sha256_json(core), _sha256_json([r["sample_id"] for r in rows]), core


# ----------------------------------------------------------------------------------------------
# LoRA targets per model type (Q21 ②). Qwen3-VL keeps LORA itself, so its config hash is unchanged.

_LAYER_INDEX = re.compile(r"language_model\.layers\.(\d+)\.(\w+)\.(\w+)$")


def lora_settings(model_type):
    """The LoraConfig arguments for this model type: LORA_BY_MODEL_TYPE, else LORA (the baseline recipe)."""
    return LORA_BY_MODEL_TYPE.get(model_type, LORA)


def layer_types_of(model):
    """text_config.layer_types of a (PEFT-wrapped) model, or [] when the config has none (Qwen3-VL)."""
    config = getattr(model, "config", None)
    text = getattr(config, "text_config", None) or config
    return list(getattr(text, "layer_types", None) or [])


def lora_coverage(model):
    """Which language-model modules carry LoRA, per layer type.

    {"layer_types": {type: {"layers": n, "layers_with_mixer_lora": n, "modules": n,
                            "by_module": {"linear_attn.in_proj_qkv": n, ...}}},
     "missing_mixer": [(layer index, layer type), ...],   layers whose token mixer has no LoRA at all
     "outside_language_layers": [names], "modules": n, "trainable_parameters": n}
    """
    from peft.tuners.lora import LoraLayer
    types = layer_types_of(model)
    per_layer = {}
    outside = []
    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        match = _LAYER_INDEX.search(name)
        if match is None:
            outside.append(name)
            continue
        per_layer.setdefault(int(match.group(1)), []).append(f"{match.group(2)}.{match.group(3)}")
    report = {}
    missing = []
    for index, layer_type in enumerate(types):
        names = per_layer.get(index, [])
        mixer = TOKEN_MIXERS.get(layer_type, "")
        entry = report.setdefault(layer_type, {"layers": 0, "layers_with_mixer_lora": 0, "modules": 0, "by_module": {}})
        entry["layers"] += 1
        entry["modules"] += len(names)
        has_mixer = any(n.split(".")[0] == mixer for n in names)
        entry["layers_with_mixer_lora"] += int(has_mixer)
        if not has_mixer:
            missing.append((index, layer_type))
        for n in names:
            entry["by_module"][n] = entry["by_module"].get(n, 0) + 1
    for entry in report.values():
        entry["by_module"] = dict(sorted(entry["by_module"].items()))
    trainable = sum(p.numel() for _n, p in model.named_parameters() if p.requires_grad)
    return {"layer_types": report, "missing_mixer": missing, "outside_language_layers": outside,
            "modules": sum(len(v) for v in per_layer.values()) + len(outside), "trainable_parameters": trainable}


def print_lora_coverage(coverage):
    for layer_type, entry in coverage["layer_types"].items():
        print(f"LoRA {layer_type}: 층 {entry['layers']}개 중 토큰 믹서에 LoRA 가 있는 층 {entry['layers_with_mixer_lora']}개, "
              f"LoRA 모듈 {entry['modules']}개 (" + ", ".join(f"{k} {v}" for k, v in entry["by_module"].items()) + ")",
              flush=True)
    print(f"LoRA 모듈 합계 {coverage['modules']}개 · 학습 파라미터 {coverage['trainable_parameters']:,}개"
          + (f" · 언어 모델 층 밖 {len(coverage['outside_language_layers'])}개" if coverage["outside_language_layers"] else ""),
          flush=True)


def coverage_problems(coverage):
    """Reasons to refuse training: a layer (of any type) whose token mixer has no LoRA, LoRA outside the
    language-model layers, or no layer types at all."""
    problems = []
    if not coverage["layer_types"]:
        problems.append("text_config.layer_types 가 없어 층 종류별로 셀 수 없습니다")
    if coverage["missing_mixer"]:
        sample = ", ".join(f"{i}({t})" for i, t in coverage["missing_mixer"][:6])
        problems.append(f"토큰 믹서(어텐션)에 LoRA 가 없는 층 {len(coverage['missing_mixer'])}개: {sample}")
    if coverage["outside_language_layers"]:
        problems.append(f"언어 모델 층 밖의 LoRA 모듈 {len(coverage['outside_language_layers'])}개 "
                        f"(예: {coverage['outside_language_layers'][0]})")
    return problems


def check_lora_coverage(model, model_type):
    """For a model type with its own targets (LORA_BY_MODEL_TYPE): print the coverage and refuse to train
    when coverage_problems finds anything. Other model types: nothing (returns None)."""
    if model_type not in LORA_BY_MODEL_TYPE:
        return None
    coverage = lora_coverage(model)
    print_lora_coverage(coverage)
    problems = coverage_problems(coverage)
    if problems:
        raise Refused("LoRA 대상이 맞지 않습니다: " + "; ".join(problems))
    return coverage


# ----------------------------------------------------------------------------------------------
# Checkpoints.

def _rng_state(cuda):
    import numpy as np
    import torch
    version, internal, gauss = random.getstate()
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    state = {
        "python": [version, list(internal), gauss],
        "numpy": [kind, torch.from_numpy(keys.astype("int64")), int(pos), int(has_gauss), float(cached)],
        "torch": torch.get_rng_state(),
    }
    if cuda:
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state, cuda):
    import numpy as np
    import torch
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    kind, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, keys.numpy().astype("uint32"), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if cuda and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def step_name(step):
    return f"step-{step:06d}"


def complete_checkpoints(ckpt_dir):
    """[(step, folder)] of finished checkpoints, oldest first. Half-written folders are ignored."""
    found = []
    for folder in sorted(Path(ckpt_dir).glob("step-*")):
        if folder.is_dir() and (folder / COMPLETE).is_file() and folder.name[5:].isdigit():
            found.append((int(folder.name[5:]), folder))
    return sorted(found)


def mirror_checkpoints(mirror):
    """[(step, tar file)] in the mirror folder, oldest first."""
    found = []
    if mirror is not None and Path(mirror).is_dir():
        for tar in sorted(Path(mirror).glob("step-*.tar")):
            if tar.stem[5:].isdigit():
                found.append((int(tar.stem[5:]), tar))
    return sorted(found)


def _tar_folder(folder, tar_path):
    """One uncompressed tar of a folder, written under a temporary name and then renamed."""
    tar_path = Path(tar_path)
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    partial = tar_path.with_name("." + tar_path.name + ".tmp")
    with tarfile.open(partial, "w") as archive:
        for path in sorted(Path(folder).iterdir()):
            archive.add(path, arcname=f"{Path(folder).name}/{path.name}")
    os.replace(partial, tar_path)


def _untar_folder(tar_path, parent):
    """Extract a tar made by _tar_folder below parent (temporary folder, then rename). Returns the folder."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    name = Path(tar_path).stem
    staging = parent / f".tmp-{name}-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    with tarfile.open(tar_path) as archive:
        archive.extractall(staging, filter="data")
    target = parent / name
    if target.exists():
        shutil.rmtree(target)
    os.replace(staging / name, target)
    shutil.rmtree(staging)
    return target


def clean_partials(folder):
    for leftover in Path(folder).glob(".tmp-*"):
        shutil.rmtree(leftover, ignore_errors=True)


def save_adapter(model, folder, meta):
    """Adapter weights and config plus kw_train_meta.json, written to a temporary folder then renamed."""
    folder = Path(folder)
    staging = folder.with_name(f".tmp-{folder.name}-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    model.save_pretrained(staging)
    (staging / vlm.TRAIN_META).write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                          encoding="utf-8")
    if folder.exists():
        shutil.rmtree(folder)
    os.replace(staging, folder)


def save_checkpoint(ckpt_dir, model, optim, scheduler, state, meta, cuda):
    """Write OUT/ckpt/step-N atomically. Returns the folder."""
    import torch
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    target = ckpt_dir / step_name(state["global_step"])
    if (target / COMPLETE).is_file():
        return target
    staging = ckpt_dir / f".tmp-{target.name}-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    model.save_pretrained(staging)
    (staging / vlm.TRAIN_META).write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                          encoding="utf-8")
    torch.save(optim.state_dict(), staging / "optimizer.pt")
    torch.save(scheduler.state_dict(), staging / "scheduler.pt")
    torch.save(_rng_state(cuda), staging / "rng.pt")
    (staging / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")
    (staging / COMPLETE).write_text(str(state["global_step"]) + "\n", encoding="utf-8")
    if target.exists():
        shutil.rmtree(target)
    os.replace(staging, target)
    return target


def prune(ckpt_dir, mirror, keep):
    for _step, folder in complete_checkpoints(ckpt_dir)[:-keep]:
        shutil.rmtree(folder, ignore_errors=True)
    for _step, tar in mirror_checkpoints(mirror)[:-keep]:
        tar.unlink(missing_ok=True)


def load_checkpoint(folder, model, optim, scheduler, device, cuda):
    """Restore everything save_checkpoint wrote. Returns the state dict."""
    import torch
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    folder = Path(folder)
    state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    weights = load_file(str(folder / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, dict(weights))
    current = get_peft_model_state_dict(model)
    if set(current) != set(weights) or any(not torch.equal(current[k].cpu(), weights[k]) for k in weights):
        raise RuntimeError("어댑터 가중치가 체크포인트와 다르게 올라갔습니다")
    optim.load_state_dict(torch.load(folder / "optimizer.pt", map_location=device, weights_only=True))
    scheduler.load_state_dict(torch.load(folder / "scheduler.pt", map_location="cpu", weights_only=True))
    _set_rng_state(torch.load(folder / "rng.pt", map_location="cpu", weights_only=True), cuda)
    return state


# ----------------------------------------------------------------------------------------------

def seed_all(seed):
    """The baseline's seed_all."""
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def bitsandbytes_version():
    """Installed bitsandbytes version, or None."""
    from importlib import metadata
    try:
        return metadata.version("bitsandbytes")
    except metadata.PackageNotFoundError:
        return None


def load_model_4bit(model_dir, min_pixels, max_pixels, device="auto"):
    """(model, processor) like vlm.load_model, with the QLORA_4BIT quantization. CUDA only."""
    import torch
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
    target, dtype = vlm.pick_device(False, device)          # raises without CUDA
    if target.type != "cuda":
        raise RuntimeError("--load-in-4bit 은 CUDA 에서만 됩니다")
    settings = dict(QLORA_4BIT, bnb_4bit_compute_dtype=getattr(torch, QLORA_4BIT["bnb_4bit_compute_dtype"]),
                    llm_int8_skip_modules=list(QLORA_4BIT["llm_int8_skip_modules"]))
    processor = vlm.load_processor(model_dir, min_pixels, max_pixels)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_dir), dtype=dtype, attn_implementation="sdpa", local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(**settings))
    config = model.generation_config
    config.do_sample = False
    config.temperature = config.top_p = config.top_k = None
    return model, processor


def peak_memory_gib(cuda):
    import torch
    if cuda:
        return {"allocated": torch.cuda.max_memory_allocated() / 2 ** 30,
                "reserved": torch.cuda.max_memory_reserved() / 2 ** 30}
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"process_rss": rss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)}


def timing_report(step_seconds, steps_this_run, steps_full_set):
    """Seconds per optimizer step and what that means for this run and for training on every row."""
    if not step_seconds:
        return {}
    tail = step_seconds[1:] or step_seconds           # the first step carries start-up costs
    mean = statistics.fmean(tail)
    return {
        "steps_measured": len(step_seconds),
        "sec_per_step_mean": mean,
        "sec_per_step_median": statistics.median(tail),
        "sec_first_step": step_seconds[0],
        "this_run": {"steps": steps_this_run, "minutes": steps_this_run * mean / 60},
        "full_set": {"steps": steps_full_set, "minutes": steps_full_set * mean / 60},
    }


def print_timing(report, memory):
    if not report:
        return
    print(f"시간: 스텝당 평균 {report['sec_per_step_mean']:.1f}초 (중앙값 {report['sec_per_step_median']:.1f}초, "
          f"첫 스텝 {report['sec_first_step']:.1f}초, 잰 스텝 {report['steps_measured']}개)", flush=True)
    print(f"  이 설정 전체 {report['this_run']['steps']}스텝 예상 {report['this_run']['minutes']:.0f}분 · "
          f"학습 파일 전체로 학습하면 {report['full_set']['steps']}스텝 예상 {report['full_set']['minutes']:.0f}분", flush=True)
    print("  최대 메모리(GiB): " + ", ".join(f"{k} {v:.2f}" for k, v in memory.items()), flush=True)


def build_parser():
    p = argparse.ArgumentParser(description="실험 B LoRA 학습 (이어 달리기 지원)")
    p.add_argument("--model", type=Path, default=paths.BASELINE_DIR / "base_model", help="기반 모델 폴더")
    p.add_argument("--train-file", type=Path, default=paths.DATA / "train_fmt" / "v1" / "train.jsonl")
    p.add_argument("--prompt-file", type=Path, help="시스템 프롬프트 (기본: prompts/system_prompt_<prompt_version>.txt)")
    p.add_argument("--images", choices=("jpeg", "png"), default="jpeg", help="jpeg = kw.evalinput 이 만든 사본 (기본)")
    p.add_argument("--folds-file", type=Path, help="splits/folds_v1_k3_seed42.json 등")
    p.add_argument("--holdout", default="none", help="학습에서 뺄 fold 번호, 또는 none (전체 학습)")
    p.add_argument("--out", type=Path, required=True, help="실행 폴더")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-pixels", type=int, default=vlm.MAX_PIXELS)
    p.add_argument("--min-pixels", type=int, default=vlm.MIN_PIXELS)
    p.add_argument("--grad-checkpointing", choices=("on", "off"), default="on")
    p.add_argument("--rfs", type=float, default=0.0, help="소수 코드 과표집 기준 T (0 = 끔)")
    p.add_argument("--answer-logits-only", action="store_true",
                   help="답 위치의 로짓만 계산한다 (손실은 같고 메모리·시간이 준다. 기본은 베이스라인과 같은 전체 계산)")
    p.add_argument("--load-in-4bit", action="store_true",
                   help="QLoRA: 언어부 선형층을 bitsandbytes NF4(이중 양자화, bf16 계산)로 올린다. 시각부·lm_head 는 bf16. "
                        "CUDA 전용. 설정 해시에 들어가 bf16 실행과 섞이지 않는다")
    p.add_argument("--max-steps", type=int, default=0, help="옵티마이저 스텝이 이만큼 되면 멈춘다 (0 = 끝까지). 일정은 바뀌지 않는다")
    p.add_argument("--preflight", action="store_true", help="가장 긴 샘플로 몇 스텝만 돌려 메모리와 시간을 잰다")
    p.add_argument("--preflight-steps", type=int, default=2)
    p.add_argument("--ckpt-every", type=int, default=20)
    p.add_argument("--keep", type=int, default=2)
    p.add_argument("--ckpt-mirror", type=Path, help="체크포인트를 tar 한 파일로 함께 복사할 폴더 (예: Drive)")
    p.add_argument("--resume", choices=("auto", "never"), default="auto")
    p.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    p.add_argument("--units-before", type=float, help="시작할 때의 Colab 단위 잔액")
    p.add_argument("--units-after", type=float, help="끝난 뒤의 Colab 단위 잔액 (끝난 실행에 같은 명령으로 덧붙일 수 있다)")
    p.add_argument("--experiment", default="expB_lora")
    p.add_argument("--notes", default="")
    p.add_argument("--log-file", type=Path, help="실험 기록 파일 (기본: experiments/log.jsonl)")
    return p


def _units(args):
    extra = {"units_before": args.units_before, "units_after": args.units_after}
    spent = None
    if args.units_before is not None and args.units_after is not None:
        spent = round(args.units_before - args.units_after, 3)
    return spent, extra


def _log_config(args, core, n_rows, total_steps):
    config = {
        "train_file": str(args.train_file), "prompt_file": str(args.prompt_file), "images": args.images,
        "folds_file": args.folds_file.name if args.folds_file else None, "holdout": args.holdout,
        "n_rows": n_rows, "total_steps": total_steps, "epochs": args.epochs, "grad_accum": args.grad_accum,
        "lr": args.lr, "max_pixels": args.max_pixels, "min_pixels": args.min_pixels, "rfs": args.rfs,
        "grad_checkpointing": args.grad_checkpointing, "answer_logits_only": bool(args.answer_logits_only),
        "lora": {k: LORA[k] for k in ("r", "lora_alpha", "lora_dropout")},
        "precision": core["precision"], "max_steps": args.max_steps, "ckpt_every": args.ckpt_every,
    }
    if core["lora"] != LORA:                 # Q21 ②: other target names; Qwen3-VL lines stay as they were
        config["lora_target_modules"] = core["lora"]["target_modules"]
    if "quantization" in core:              # --load-in-4bit only
        config.update(quantization=core["quantization"], bitsandbytes=bitsandbytes_version())
    return config


def _hyperparameters(args):
    """vars(args) for training_summary.json; load_in_4bit appears only when it is on."""
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in sorted(vars(args).items())
            if not (k == "load_in_4bit" and not v)}


def main(argv=None):
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    if args.grad_accum < 1 or args.epochs < 1 or args.ckpt_every < 1 or args.keep < 1:
        raise SystemExit("--grad-accum, --epochs, --ckpt-every, --keep 는 1 이상이어야 합니다")
    holdout = None if str(args.holdout).lower() == "none" else int(args.holdout)

    # ---- data, before the model is loaded (fail fast) ------------------------------------
    all_rows = load_rows(args.train_file)
    split = "all"
    if holdout is not None:
        if args.folds_file is None:
            raise SystemExit("--holdout 에 fold 번호를 주려면 --folds-file 이 필요합니다")
        fold_of, n_folds = load_fold_of(args.folds_file)
        if not 0 <= holdout < n_folds:
            raise SystemExit(f"--holdout 은 0..{n_folds - 1} 이어야 합니다")
        split = f"{args.folds_file.stem}:holdout{holdout}"
    else:
        fold_of = {}
    rows = select_rows(all_rows, fold_of, holdout)
    if not rows:
        raise SystemExit("학습할 행이 없습니다")
    user_texts = sorted({row["user_text"] for row in rows})
    if len(user_texts) != 1:
        raise SystemExit("학습 행의 user_text 가 한 가지가 아닙니다")
    if args.prompt_file is None:
        versions = sorted({str(row.get("prompt_version")) for row in rows})
        if len(versions) != 1:
            raise SystemExit("prompt_version 이 섞여 있습니다. --prompt-file 을 주세요")
        args.prompt_file = paths.REPO / "prompts" / f"system_prompt_{versions[0]}.txt"
    system_prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    locator = ImageLocator(args.images)
    image_paths = [locator.path(row) for row in rows]
    missing = [str(p) for p in image_paths if not p.is_file()]
    if missing:
        raise SystemExit(f"사진 {len(missing)}장이 없습니다 (예: {missing[0]})")
    factors = repeat_factors(rows, args.rfs) if args.rfs > 0 else None
    orders = {epoch: epoch_order(len(rows), args.seed, epoch, factors) for epoch in range(1, args.epochs + 1)}
    steps_in = {epoch: math.ceil(len(order) / args.grad_accum) for epoch, order in orders.items()}
    total_steps = sum(steps_in.values())
    steps_full_set = math.ceil(len(all_rows) / args.grad_accum) * args.epochs

    # ---- model ------------------------------------------------------------------------------
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    seed_all(args.seed)
    if args.load_in_4bit:
        model, processor = load_model_4bit(args.model, args.min_pixels, args.max_pixels, device=args.device)
    else:
        model, processor = vlm.load_model(args.model, None, args.min_pixels, args.max_pixels,
                                          allow_cpu=True, device=args.device)
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    precision = "bf16" if cuda else "fp32"
    model_type = vlm.model_type_of(model)
    lora = lora_settings(model_type)
    config_hash, rows_hash, core = run_identity(args, rows, system_prompt, precision, lora)
    if args.load_in_4bit:
        print(f"QLoRA: {json.dumps(QLORA_4BIT, ensure_ascii=False)} · bitsandbytes {bitsandbytes_version()}", flush=True)
    model = get_peft_model(model, LoraConfig(**lora))
    check_lora_coverage(model, model_type)      # Qwen3.5: prints modules per layer type, refuses a gap
    model.enable_input_require_grads()
    if args.grad_checkpointing == "on":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    assert trainable and all("lora_" in name and "language_model" in name for name, _param in trainable)
    n_trainable = sum(param.numel() for _name, param in trainable)
    print(f"학습 행 {len(rows)}개 (분할 {split}), 전체 {total_steps}스텝, 학습 파라미터 {n_trainable:,}개, "
          f"장치 {device} {precision}", flush=True)
    optim = torch.optim.AdamW([param for _name, param in trainable], lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = get_cosine_schedule_with_warmup(optim, math.ceil(total_steps * WARMUP_RATIO), total_steps)

    def meta(epoch=None, global_step=0, train_loss=None):
        record = {
            "format": 1, "user_text": user_texts[0], "prompt_file": Path(args.prompt_file).name,
            "prompt_sha256": core["prompt_sha256"], "prompt_version": rows[0].get("prompt_version"),
            "max_pixels": args.max_pixels, "min_pixels": args.min_pixels, "images": args.images,
            "seed": args.seed, "epochs": args.epochs, "epoch": epoch, "global_step": global_step,
            "train_loss": train_loss, "split": split, "n_rows": len(rows), "train_file": Path(args.train_file).name,
            "config_hash": config_hash, "rows_hash": rows_hash, "model_fingerprint": core["model"],
        }
        if "quantization" in core:          # --load-in-4bit only: the adapter was trained on a 4-bit base
            record.update(quantization=core["quantization"], bitsandbytes=bitsandbytes_version())
        return record

    def forward_backward(index, divisor):
        row = rows[index]
        batch = encode_training_sample(processor, system_prompt, row["user_text"], row["target"],
                                       vlm.load_image(image_paths[index]), model_type).to(device)
        n_supervised = int((batch["labels"][:, 1:] != -100).sum())
        if args.answer_logits_only:
            # Same loss, computed on the supervised positions only: position t predicts token t + 1.
            labels = batch.pop("labels")
            keep = (labels[0, 1:] != -100).nonzero().squeeze(1)
            logits = model(**batch, use_cache=False, logits_to_keep=keep).logits
            loss = torch.nn.functional.cross_entropy(logits[0].float(), labels[0, keep + 1])
        else:
            loss = model(**batch, use_cache=False).loss
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"non-finite loss ({row['sample_id']})")
        (loss / divisor).backward()
        return float(loss.detach()), n_supervised

    def optimizer_step():
        grad_norm = torch.nn.utils.clip_grad_norm_([param for _name, param in trainable], CLIP_NORM)
        if not bool(torch.isfinite(grad_norm)):
            raise RuntimeError("non-finite gradient norm")
        optim.step()
        scheduler.step()
        if cuda:
            torch.cuda.synchronize()
        return float(grad_norm)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    spent, unit_fields = _units(args)

    # ---- preflight ----------------------------------------------------------------------------
    if args.preflight:
        ip = processor.image_processor
        rule = vlm.resize_rule(ip)

        def length(index):
            grid = vlm.grid_for_size(*vlm.image_size(image_paths[index]), ip.patch_size, ip.merge_size,
                                     args.min_pixels, args.max_pixels, rule)
            return grid[0] * grid[1] + len(processor.tokenizer(rows[index]["target"])["input_ids"])

        longest = sorted(range(len(rows)), key=lambda i: (-length(i), i))[:args.grad_accum * args.preflight_steps]
        model.train()
        step_seconds, losses, max_sequence = [], [], 0
        for start in range(0, len(longest), args.grad_accum):
            tick = time.perf_counter()
            group = longest[start:start + args.grad_accum]
            optim.zero_grad(set_to_none=True)
            for index in group:
                loss, _n = forward_backward(index, len(group))
                losses.append(loss)
            grads = [param.grad for _name, param in trainable if param.grad is not None]
            if not grads or not any(bool((g != 0).any()) for g in grads):
                raise RuntimeError("LoRA gradients missing")
            optimizer_step()
            step_seconds.append(time.perf_counter() - tick)
            print(f"preflight step {len(step_seconds)}: {step_seconds[-1]:.1f}초", flush=True)
        max_sequence = max(length(i) for i in longest)
        memory = peak_memory_gib(cuda)
        timing = timing_report(step_seconds, total_steps, steps_full_set)
        report = {"mode": "preflight", "samples": [rows[i]["sample_id"] for i in longest], "losses": losses,
                  "longest_image_plus_answer_tokens": max_sequence, "trainable_parameters": n_trainable,
                  "peak_memory_gib": memory, "timing": timing, "config_hash": config_hash}
        (out / "preflight.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("preflight: 가장 긴 샘플 기준이라 스텝당 시간은 평균보다 길게 나옵니다(상한으로 보세요).", flush=True)
        print_timing(timing, memory)
        explog.append(experiment=args.experiment + "_preflight", config=_log_config(args, core, len(rows), total_steps),
                      seed=args.seed, split=split,
                      scores={"headline": f"{timing['sec_per_step_mean']:.1f}s/step", "peak_memory_gib": memory, "timing": timing},
                      duration_sec=time.perf_counter() - started, compute_units=spent, notes=args.notes,
                      path=args.log_file, run_dir=str(out), **unit_fields)
        return 0

    # ---- finished already? --------------------------------------------------------------------
    summary_path = out / "training_summary.json"
    ckpt_dir = out / "ckpt"
    steps_path = out / "steps.jsonl"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("config_hash") != config_hash or summary.get("rows_hash") != rows_hash:
            raise Refused(f"{out} 에는 다른 설정으로 끝난 학습이 있습니다. 새 --out 을 쓰세요.")
        print(f"이미 끝난 학습입니다: {summary['optimizer_steps']}스텝, 어댑터 {summary['adapters']}", flush=True)
        if args.units_after is not None and not summary.get("units_logged"):
            before = args.units_before if args.units_before is not None else summary.get("units_before")
            used = None if before is None else round(before - args.units_after, 3)
            explog.append(experiment=args.experiment + "_units", config={"run_dir": str(out), "config_hash": config_hash},
                          seed=args.seed, split=split, scores={"headline": f"units {used}"},
                          duration_sec=summary.get("training_seconds"), compute_units=used, notes=args.notes,
                          path=args.log_file, units_before=before, units_after=args.units_after, run_dir=str(out))
            summary["units_logged"] = True
            summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"단위 기록을 덧붙였습니다: 사용 {used}", flush=True)
        return 0

    # ---- resume -------------------------------------------------------------------------------
    state = {"epoch": 1, "pos": 0, "global_step": 0, "sum_loss": 0.0, "n_tokens": 0, "history": [],
             "training_seconds": 0.0, "n_resumes": 0, "config_hash": config_hash, "rows_hash": rows_hash,
             "units_before": args.units_before}
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    clean_partials(ckpt_dir)
    clean_partials(out)
    local = complete_checkpoints(ckpt_dir)
    remote = mirror_checkpoints(args.ckpt_mirror)
    if args.resume == "never" and (local or remote or steps_path.exists()):
        raise Refused(f"{out} 에 이전 실행의 흔적이 있습니다. --resume auto 로 잇거나 새 --out 을 쓰세요.")
    candidates = sorted([(step, 1, folder) for step, folder in local] + [(step, 0, tar) for step, tar in remote],
                        key=lambda c: (c[0], c[1]), reverse=True)
    resumed_from = None
    for step, is_local, source in candidates:
        try:
            folder = source if is_local else _untar_folder(source, ckpt_dir)
            saved = json.loads((folder / "state.json").read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"체크포인트 {source} 를 읽지 못해 건너뜁니다 ({type(exc).__name__}: {exc})", flush=True)
            continue
        if saved.get("config_hash") != config_hash or saved.get("rows_hash") != rows_hash:
            raise Refused(f"체크포인트 {folder} 는 다른 설정이나 다른 학습 행으로 만든 것입니다 "
                          f"(config {str(saved.get('config_hash'))[:12]} != {config_hash[:12]} 또는 "
                          f"rows {str(saved.get('rows_hash'))[:12]} != {rows_hash[:12]}). 새 --out 을 쓰세요.")
        try:
            state = load_checkpoint(folder, model, optim, scheduler, device, cuda)
        except Exception as exc:
            print(f"체크포인트 {folder} 를 올리지 못해 건너뜁니다 ({type(exc).__name__}: {exc})", flush=True)
            continue
        state["n_resumes"] = int(state.get("n_resumes", 0)) + 1
        if args.units_before is not None and state.get("units_before") is None:
            state["units_before"] = args.units_before
        resumed_from = folder
        break
    if candidates and resumed_from is None:
        raise Refused("체크포인트가 있지만 하나도 올리지 못했습니다. 폴더를 확인하세요.")
    kept_steps = []
    if steps_path.exists():                 # drop the log lines of steps that will be run again
        for line in steps_path.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line)["step"] <= state["global_step"]:
                kept_steps.append(line)
    steps_path.write_text("".join(line + "\n" for line in kept_steps), encoding="utf-8")
    for epoch in range(1, args.epochs + 1):  # epoch adapters finished before a session was lost live in the mirror
        tar = None if args.ckpt_mirror is None else Path(args.ckpt_mirror) / f"epoch-{epoch}.tar"
        if epoch < state["epoch"] and not (out / f"epoch-{epoch}").is_dir() and tar is not None and tar.is_file():
            _untar_folder(tar, out)
    if resumed_from is not None:
        print(f"이어 달리기: {resumed_from.name} 에서 시작 (에폭 {state['epoch']}, 에폭 안 위치 {state['pos']}, "
              f"이어 달린 횟수 {state['n_resumes']})", flush=True)
    else:
        print("처음부터 학습합니다", flush=True)

    # ---- training loop ------------------------------------------------------------------------
    die_after = int(os.environ.get(DIE_ENV, "0") or 0)
    step_seconds = []
    stopped_early = False
    session_start = time.perf_counter()
    base_seconds = float(state["training_seconds"])

    def to_mirror(action):
        """Run a copy into the mirror folder; a full or disconnected Drive must not stop the training."""
        if args.ckpt_mirror is None:
            return
        try:
            Path(args.ckpt_mirror).mkdir(parents=True, exist_ok=True)
            action(Path(args.ckpt_mirror))
        except OSError as exc:
            print(f"주의: 보관 폴더({args.ckpt_mirror})에 쓰지 못했습니다 ({type(exc).__name__}: {exc}). "
                  "학습은 계속하고 로컬 체크포인트는 남아 있습니다.", flush=True)

    def checkpoint():
        state["training_seconds"] = base_seconds + (time.perf_counter() - session_start)
        folder = save_checkpoint(ckpt_dir, model, optim, scheduler, state,
                                 meta(state["epoch"], state["global_step"]), cuda)
        to_mirror(lambda mirror: (_tar_folder(folder, mirror / (folder.name + ".tar")),
                                  shutil.copyfile(steps_path, mirror / "steps.jsonl")))
        try:
            prune(ckpt_dir, args.ckpt_mirror, args.keep)
        except OSError as exc:
            print(f"주의: 오래된 체크포인트를 지우지 못했습니다 ({exc})", flush=True)

    while state["epoch"] <= args.epochs and not stopped_early:
        epoch = state["epoch"]
        order = orders[epoch]
        if shutil.disk_usage(out).free < 2 * 2 ** 30:
            raise RuntimeError("less than 2 GiB disk free")
        model.train()
        while state["pos"] < len(order):
            if args.max_steps and state["global_step"] >= args.max_steps:
                stopped_early = True
                break
            tick = time.perf_counter()
            group = order[state["pos"]:state["pos"] + args.grad_accum]
            optim.zero_grad(set_to_none=True)
            group_loss = 0.0
            for index in group:
                loss, n_tokens = forward_backward(index, len(group))
                state["sum_loss"] += loss * n_tokens
                state["n_tokens"] += n_tokens
                group_loss += loss / len(group)
            grad_norm = optimizer_step()
            state["global_step"] += 1
            state["pos"] += args.grad_accum
            seconds = time.perf_counter() - tick
            step_seconds.append(seconds)
            record = {"epoch": epoch, "step": state["global_step"], "loss": group_loss,
                      "lr": scheduler.get_last_lr()[0], "seconds": seconds, "grad_norm": grad_norm}
            with steps_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print("train " + json.dumps(record), flush=True)
            epoch_done = state["pos"] >= len(order)
            if epoch_done:
                optim.zero_grad(set_to_none=True)
                train_loss = state["sum_loss"] / max(1, state["n_tokens"])
                save_adapter(model, out / f"epoch-{epoch}", meta(epoch, state["global_step"], train_loss))
                to_mirror(lambda mirror: _tar_folder(out / f"epoch-{epoch}", mirror / f"epoch-{epoch}.tar"))
                entry = {"epoch": epoch, "train_loss": train_loss, "global_step": state["global_step"]}
                state["history"] = [h for h in state["history"] if h["epoch"] != epoch] + [entry]
                state.update(epoch=epoch + 1, pos=0, sum_loss=0.0, n_tokens=0)
                print("epoch_complete " + json.dumps(entry), flush=True)
            if epoch_done or state["global_step"] % args.ckpt_every == 0:
                checkpoint()
            if die_after and state["global_step"] >= die_after:
                print(f"{DIE_ENV}={die_after}: 끊긴 세션을 흉내 내어 바로 종료합니다", flush=True)
                os._exit(DIE_EXIT_CODE)
            if epoch_done:
                break

    memory = peak_memory_gib(cuda)
    timing = timing_report(step_seconds, total_steps, steps_full_set)
    if timing:
        (out / "timing.json").write_text(json.dumps({"timing": timing, "peak_memory_gib": memory}, indent=2) + "\n",
                                         encoding="utf-8")
    print_timing(timing, memory)
    if stopped_early:
        checkpoint()
        print(f"--max-steps {args.max_steps} 에서 멈췄습니다. 같은 명령에서 --max-steps 를 빼고 다시 실행하면 "
              f"{state['global_step']}스텝부터 이어집니다.", flush=True)
        return 0

    # ---- done ---------------------------------------------------------------------------------
    training_seconds = base_seconds + (time.perf_counter() - session_start)
    adapters = [f"epoch-{h['epoch']}" for h in sorted(state["history"], key=lambda h: h["epoch"])]
    units_before = args.units_before if args.units_before is not None else state.get("units_before")
    used = None if units_before is None or args.units_after is None else round(units_before - args.units_after, 3)
    summary = {
        "config_hash": config_hash, "rows_hash": rows_hash, "split": split, "n_rows": len(rows),
        "optimizer_steps": state["global_step"], "history": state["history"], "adapters": adapters,
        "training_seconds": training_seconds, "n_resumes": state["n_resumes"], "trainable_parameters": n_trainable,
        "peak_memory_gib_last_session": memory, "timing_last_session": timing, "core": core,
        "hyperparameters": _hyperparameters(args),
        "units_before": units_before, "units_logged": used is not None,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    to_mirror(lambda mirror: (shutil.copyfile(summary_path, mirror / summary_path.name),
                              shutil.copyfile(steps_path, mirror / "steps.jsonl")))
    last_loss = state["history"][-1]["train_loss"] if state["history"] else None
    explog.append(
        experiment=args.experiment, config=_log_config(args, core, len(rows), total_steps), seed=args.seed, split=split,
        scores={"headline": None if last_loss is None else f"train_loss {last_loss:.4f}",
                "train_loss_by_epoch": {str(h["epoch"]): h["train_loss"] for h in state["history"]},
                "peak_memory_gib": memory, "sec_per_step": timing.get("sec_per_step_mean")},
        duration_sec=training_seconds, compute_units=used, notes=args.notes, path=args.log_file, run_dir=str(out),
        n_resumes=state["n_resumes"], config_hash=config_hash, rows_hash=rows_hash,
        units_before=units_before, units_after=args.units_after)
    print("TRAIN_COMPLETE " + json.dumps({"steps": state["global_step"], "adapters": adapters,
                                          "seconds": round(training_seconds, 1), "resumes": state["n_resumes"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
