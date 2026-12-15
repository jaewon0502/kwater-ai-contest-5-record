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

Next-train options (branch next-train, 03_계획/다음학습_설계/설계.md). Both are off by default; with neither
flag the code path, the config hash, kw_train_meta.json and steps.jsonl are the ones above:
* --decision-mix L (0 < L <= 1) makes the loss of one photo L * mean(CE of the 8 header Y/N tokens) +
  (1 - L) * mean(CE of every other supervised token). The Y/N tokens are DECISION_RULE: the first answer
  token plus kw.rt.header.decision_steps; every photo is checked (the ids there must be the " Y" / " N" of
  its header) and a mismatch stops the run. Every target must start with the v1h header. The default loss
  is the plain mean, where the 8 Y/N tokens carry about 5% (181 answer tokens on average). L enters the
  config hash, kw_train_meta.json and the log; the logged loss is the mixed loss, and decision_ce /
  rest_ce (mean over the photos of the step) are added to every steps.jsonl record.
* --decision-mix-from-epoch E (needs --decision-mix L > 0; 1 <= E <= --epochs; absent = every epoch, as above) is a
  schedule (MIX_SCHEDULE_RULE): epochs < E train on the default loss (mix 0: the plain mean, exactly the default path,
  decision_ce logged from the same logits as --log-decision-loss does; with --soft-targets the plain soft path, its
  decision_ce being the mean of the 8 decision terms of that loss) and epochs >= E on the mixed loss. E and the
  rule enter the config hash, kw_train_meta.json and the log only when given (so every earlier mix run keeps its
  hash), and every steps.jsonl record and epoch history entry gets mix (the share used: 0.0 or L).
* --none-decision-weight W (needs --decision-mix L > 0; W > 0; absent = off) applies NONE_DECISION_RULE in the epochs
  that use the mix only: a provided training row whose v1h header is all N (no visible hazard; decision_answers) has
  the loss L * W * mean(8 decision-token CE) + (1 - L) * mean(other CE); every other provided row keeps W = 1. With
  --soft-targets the decision mean is the soft-aware one of SOFT_MIX_RULE, then times W. External photos keep
  w_mix = L / 8 (a provided decision token of weight 1); epochs without the mix are unchanged. W, the rule and the
  number of no-hazard training rows enter the config hash, kw_train_meta.json, the log and the start-up line only
  when given, and every steps.jsonl record gets n_none (no-hazard provided rows in that step, whatever the epoch).
  The logged loss is the weighted one; decision_ce / rest_ce stay the unweighted means.
  The base v2 setting is --decision-mix 0.3 --decision-mix-from-epoch 2 --none-decision-weight 2.0.
* --log-decision-loss adds decision_ce (the 8 Y/N tokens' mean CE, read from the logits the default loss
  already computed, under no_grad) to every steps.jsonl record and to the epoch history, without
  touching the loss or the gradients. Not part of the config hash (a run may be resumed with or without it).

External photos (branch next-train, 03_계획/다음학습_설계/외부데이터_실행절차.md). Off unless --ext-heads is given;
without it the code path, the config hash, kw_train_meta.json and steps.jsonl are the ones above:
* --ext-heads HEAD_LABELS --ext-train TRAIN_EXT --ext-images DIR [--ext-image-mode crop|full] adds the selected
  AI Hub 71407 frames of 02_검증/외부데이터_라벨링_20261130 (README there). Every line of head_labels.jsonl is one
  external photo; train_ext.jsonl must agree with it (same ids for in_train_ext, same positive codes) or the run
  stops. crop: DIR/<sample_id>.jpg (label_71407.py --write-crops); full: DIR/<image> (the --images root there).
* only the codes of an external photo's head_mask are supervised: its answer is the v1h header alone (known
  positive codes Y, every other line N as teacher forcing only, no JSON, so no sentence loss), and its loss is
  w * sum of the cross entropies at the Y/N tokens of its head_mask codes (EXT_RULE). w = mean over the provided
  training rows of 1 / (their supervised tokens): an external Y/N label weighs what a provided one weighs.
* external photos never change the provided rows' schedule: the step count, warmup and cosine schedule, the
  provided order and each provided row's loss are B0's. Each optimizer step also takes a slice of the external
  photos (shuffled per epoch with EXT_SHUFFLE, spread evenly over the epoch's steps), divided by the same step
  divisor. They are only ever training rows: validation stays the provided out-of-fold photos (kw.infer_val).
* the external rows' ids, masks, positive codes and image bytes (sha256), w, the image mode and EXT_RULE enter
  the config hash and kw_train_meta.json; steps.jsonl records get ext_ce (mean CE of the external Y/N tokens of
  the step) and n_ext. The logged loss and train_loss stay the provided rows' (comparable with B0).
* with --decision-mix L (EXT_RULE_MIX) the rule "one external Y/N label weighs one provided Y/N label" is kept per
  epoch. An epoch without the mix (before --decision-mix-from-epoch) uses w as above. In an epoch with the mix a
  provided Y/N token weighs L / 8 inside its row's loss (mixed_loss: L x the mean over the 8 decision tokens, the
  same for every row), so the external photos of that epoch take w_mix = L / 8 instead of w. weight_mix and the rule
  enter the external entry (config hash, kw_train_meta.json, the experiments/log.jsonl line), the start-up line
  prints both weights, and every steps.jsonl record gets ext_w (the weight used in that step).

Soft targets (branch next-train, Phase 2-4 of LoRA_cls_v2; design 02_검증/분류_v2_20261130/soft_target_design.md).
Off unless --soft-targets is given; without it nothing above changes:
* --soft-targets FILE (kw.soft_targets format) puts a target t in [0, 1] on header Y/N tokens of provided training
  rows: that token's CE becomes -(t log p(Y) + (1 - t) log p(N)) inside the row's mean CE (kw.soft_targets.SOFT_RULE);
  label positives stay 1.0 (a lower target is refused); lines for photos outside this run's training rows are skipped.
  Rows with targets compute the output layer on their supervised positions only (same loss as the full path when the
  targets equal the labels, not bit-identical arithmetic); rows without targets take the default path unchanged.
* --soft-last-epoch E uses the targets in epochs 1..E only; later epochs train on the original labels (prior
  calibration). The targets' content, counts, rule and E enter the config hash and kw_train_meta.json; steps.jsonl
  records get n_soft.
* with --decision-mix L (kw.soft_targets.SOFT_MIX_RULE): in an epoch with the mix and the targets, a targeted decision
  token's term inside the mean over the 8 decision tokens is the soft CE, the other decision tokens keep the hard CE,
  and the (1 - L) part is unchanged (mixed_loss with soft_at). An epoch without the mix (before
  --decision-mix-from-epoch) takes the plain soft path above; --soft-last-epoch keeps its meaning (no targets after it).
  The decision_ce / rest_ce / plain_ce logged in a mixed epoch are those of the loss trained on (soft terms included).
* with --ext-heads (kw.soft_targets.SOFT_EXT_RULE): targets apply to provided rows only; external photos keep EXT_RULE
  (and w / w_mix: a soft decision token still weighs what a hard one weighs).
* each rule used enters the soft entry of the config hash and kw_train_meta.json (mix_rule, ext_rule).
  --log-decision-loss is refused with --soft-targets unless --decision-mix is on (where decision_ce is logged anyway).

LoRA_cls_v2 inputs (branch next-train, 03_계획/다음학습_설계/학습입력_형식.md; tools/cls_v2_bundle.py build makes the
files). Off unless given; without them nothing above changes:
* --analysis FILE (analysis_train.jsonl) puts kw.cls_v2_format.prefix_lines ("분석: ..."/"영역: ...") in front of every
  training row's answer; its tokens get the plain CE and the header's Y/N positions move by the prefix's token count
  (checked for every row before the model loads). The prefixed targets enter the rows hash.
* --pairs FILE (pairs_train.jsonl) adds the counterfactual edited photos whose source photo is a training row of this
  run (others are counted and skipped; validation photos are never trained on). Their answer is the prefix (with
  --analysis) and the header of the source labels with the edited code N, no JSON; plain CE. They join the shuffled
  order of the stage-1 epochs 1..--soft-last-epoch only, so later epochs train on the provided rows alone.
* --private-root DIR refuses a run whose training file, photos, bundle files, output or mirror lie outside DIR
  (Vast.ai: /dev/shm); the base model may be elsewhere.
* --max-projected-hours H: after --projection-steps optimizer steps of this session the projected training time
  (seconds per step x all steps) is written to OUT/projection.json; above H the run checkpoints and exits 77 (continue with a higher H or without the flag; it is not in the hash).

Two-stage curriculum and vision LoRA (branch next-train, B200 plan "3c" and "clsvis"). Both are off by default; without
them the code path, the config hash, kw_train_meta.json, steps.jsonl and the saved LoRA targets are the ones above:
* --ext-only-epochs N (needs --ext-heads; 1 <= N < --epochs) is CURRICULUM_RULE. Epochs 1..N train on the external
  photos alone: each photo once per epoch in its EXT_SHUFFLE order, --grad-accum photos per optimizer step, the EXT_RULE
  loss with w (w_mix = L / 8 in an epoch with --decision-mix). Epochs N+1..--epochs train on the provided rows alone,
  with the order and loss of a run without --ext-heads and no external photo. Each stage has its own schedule (warmup over
  3% of its steps, then cosine decay to 0, peak --lr), and the AdamW moments are cleared before the first step of epoch
  N+1, because the header-only gradients of stage 1 have another scale than the full-answer ones. The epoch adapters
  stay epoch-1..epoch-K; epoch-1..epoch-N are stage-1 adapters (stage "external" in their kw_train_meta.json). N and
  the rule enter the config hash, kw_train_meta.json and the log; steps.jsonl records and the epoch history get stage,
  and the loss of a stage-1 step is the mean CE of its external Y/N tokens (= its ext_ce). --decision-mix-from-epoch E
  must be 1 or above N (a switch inside stage 1 would only rescale the whole gradient there) and --soft-last-epoch
  above N; --none-decision-weight and --soft-targets act on the provided rows of stage 2. --preflight measures stage-2
  steps (provided rows, no external photo); --max-projected-hours measures the first steps of the session.
* --lora-vision (Qwen3.5 only) adds VISION_TARGETS to the LoRA targets: every Linear of the vision tower, i.e.
  blocks.N.attn.qkv / attn.proj / mlp.linear_fc1 / mlp.linear_fc2 and merger.linear_fc1 / linear_fc2 (Qwen3.5 has no
  deepstack mergers; patch_embed is a Conv3d and stays frozen, as do pos_embed and the norms), with the same r, alpha
  and dropout. check_lora_coverage also requires the four modules in every vision block and both merger modules.
  The target regex enters the config hash (core lora) and adapter_config.json, and kw_train_meta.json gets lora_vision.
  PEFT saves the vision keys as base_model.model.model.visual.blocks.<N>.attn.qkv.lora_A.weight and so on.

One line is appended to experiments/log.jsonl when a run finishes (and one per preflight).
Dev-only (not shipped).
"""

import argparse
import csv
import functools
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
from kw import cls_v2_format as clsfmt
from kw import soft_targets as soft
from kw.rt import header, vlm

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
# --decision-mix: which supervised tokens are the decisions (enters the config hash with the mix).
DECISION_RULE = "v1h header Y/N tokens of the 8 major codes: first answer token + kw.rt.header.decision_steps (1)"
# --decision-mix-from-epoch: which epochs use the mix (enters the config hash only when the flag is given).
MIX_SCHEDULE_RULE = ("epochs < decision_mix_from_epoch: the default loss (plain mean CE, mix 0); "
                     "epochs >= decision_mix_from_epoch: the --decision-mix loss (mixed_loss)")
# --none-decision-weight: the decision share of no-hazard rows in a mixed epoch (enters the config hash only when given).
NONE_DECISION_RULE = ("in an epoch with --decision-mix L, a provided training row whose v1h header is all N (no visible "
                      "hazard) has loss L * W * mean(8 decision-token CE) + (1 - L) * mean(other CE), the decision mean "
                      "soft-aware as with --soft-targets; other provided rows keep W = 1; external photos keep "
                      "w_mix = L / 8; epochs without the mix are unchanged")
# --ext-heads with --decision-mix: the external weight of an epoch with the mix (enters the external entry).
EXT_RULE_MIX = ("in an epoch with --decision-mix L: w_mix = L / 8, the weight of one provided decision token inside "
                "mixed_loss (L x mean of the 8 header Y/N CEs), so one external Y/N label still weighs one provided "
                "Y/N label; epochs without the mix keep w")
# --ext-heads: how an external photo is trained (enters the config hash with the external rows).
EXT_RULE = ("external photo: answer = v1h header only (head_mask positives Y, every other line N, no JSON); "
            "loss = w * sum CE at the Y/N tokens of its head_mask codes, w = mean over the provided training rows "
            "of 1 / supervised tokens; rides in the provided rows' optimizer steps (same steps, schedule, order) "
            "with the same step divisor")
EXT_SHUFFLE = "ext:{seed}:{epoch}"           # random.Random(str) seed of the external order of one epoch
# --ext-only-epochs N: the two stages (enters the config hash only when N > 0).
CURRICULUM_RULE = ("epochs 1..N: the external photos alone, each once per epoch in its EXT_SHUFFLE order, grad_accum "
                   "photos per optimizer step, EXT_RULE loss (w, or w_mix in an epoch with --decision-mix); epochs "
                   "N+1..epochs: the provided rows alone, no external photo; each stage its own warmup (3% of its "
                   "steps) and cosine decay to 0 at peak lr; AdamW moments cleared before the first step of epoch N+1")
# --lora-vision (Qwen3.5): every Linear of the vision tower; deepstack mergers (Qwen3-VL) would match too, Qwen3.5 has none.
VISION_TARGETS = (r".*visual\.(blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2))"
                  r"|merger\.(linear_fc1|linear_fc2)|deepstack_merger_list\.\d+\.(linear_fc1|linear_fc2))")
VISION_BLOCK_MODULES = ("attn.proj", "attn.qkv", "mlp.linear_fc1", "mlp.linear_fc2")
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.03
CLIP_NORM = 1.0
COMPLETE = "COMPLETE"
DIE_ENV = "KW_TRAIN_DIE_AFTER_STEP"       # tests only: hard-exit after this optimizer step, like a dropped session
DIE_EXIT_CODE = 75
BUDGET_EXIT_CODE = 77                     # --max-projected-hours exceeded (checkpoint written; the same command resumes)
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
# Decision tokens (--decision-mix, --log-decision-loss; DECISION_RULE).

def decision_answers(rows):
    """[[True/False per header code]] per row from its target's v1h header (kw.rt.header order).
    ValueError when a target does not start with the 8-line header that build_header would write."""
    out = []
    for row in rows:
        decisions, _rest = header.parse_header(row["target"])
        head = None if decisions is None else header.build_header([c for c, yes in decisions.items() if yes])
        if head is None or not row["target"].startswith(head):
            raise ValueError(f"{row['sample_id']}: 정답이 v1h 머리줄(코드 8줄의 Y/N)로 시작하지 않습니다")
        out.append([bool(decisions[c]) for c in header.header_codes()])
    return out


def decision_positions(labels, input_ids, steps, answers, yn_ids, offset=0):
    """Positions in input_ids of the header's Y/N tokens: the first supervised token + offset + each decision step.
    offset: tokens before the header inside the answer (the cls_v2 "분석:"/"영역:" lines, kw.cls_v2_format.header_start;
    0 for a v1h answer). answers: True/False per header code; yn_ids: (y_id, n_id). RuntimeError unless every
    position holds the expected " Y" / " N" id in both input_ids and labels."""
    supervised = (labels[0] != -100).nonzero()
    if supervised.numel() == 0:
        raise RuntimeError("empty assistant labels")
    start = int(supervised[0, 0]) + int(offset)
    positions = [start + int(s) for s in steps]
    expected = [yn_ids[0] if yes else yn_ids[1] for yes in answers]
    if positions[-1] >= labels.shape[-1]:
        raise RuntimeError("decision tokens fall outside the answer")
    got_ids = [int(input_ids[0, p]) for p in positions]
    got_labels = [int(labels[0, p]) for p in positions]
    if got_ids != expected or got_labels != expected:
        raise RuntimeError(f"decision tokens do not line up with the header (expected {expected}, got {got_ids})")
    return positions


def decision_ce(logits, positions, input_ids, offset=0):
    """Mean cross entropy (float) of the decision tokens: row (p - 1 - offset) of logits predicts token p.
    offset is the first position the logits cover (0 for full logits)."""
    import torch
    with torch.no_grad():
        rows = torch.tensor([p - 1 - offset for p in positions], device=logits.device)
        targets = torch.tensor([int(input_ids[0, p]) for p in positions], device=logits.device)
        return float(torch.nn.functional.cross_entropy(logits[rows].float(), targets))


def mixed_loss(model, batch, positions, mix, answer_logits_only=False, soft_at=None, yn_ids=None, dec_weight=1.0):
    """(loss, stats) of one photo under --decision-mix: mix * mean CE(decision tokens) + (1 - mix) * mean
    CE(other supervised tokens), over the same shifted positions as the default loss (position t
    predicts token t + 1). The labels are removed from batch.

    soft_at (--soft-targets, kw.soft_targets.SOFT_MIX_RULE): [(k, t)], decision token k (header order, positions[k])
    has the soft target t; its term in the decision mean is kw.soft_targets.soft_decision_ce instead of the hard CE
    (yn_ids = (y_id, n_id)). The other decision tokens and the (1 - mix) part keep the hard CE. None or empty: the
    arithmetic is the plain mixed loss. The stats are those of the loss trained on (soft terms included).

    dec_weight (--none-decision-weight W on a no-hazard row, NONE_DECISION_RULE): the decision part becomes
    mix * W * mean; 1.0 keeps the arithmetic of the plain mixed loss. decision_ce / rest_ce stay unweighted means."""
    import torch
    labels = batch.pop("labels")
    keep = (labels[0, 1:] != -100).nonzero().squeeze(1)
    if answer_logits_only:
        logits = model(**batch, use_cache=False, logits_to_keep=keep).logits[0]
    else:
        logits = model(**batch, use_cache=False).logits[0, keep]
    targets = labels[0, keep + 1]
    ce = torch.nn.functional.cross_entropy(logits.float(), targets, reduction="none")
    is_decision = torch.isin(keep + 1, torch.tensor(positions, dtype=keep.dtype, device=keep.device))
    if int(is_decision.sum()) != len(positions):
        raise RuntimeError("decision positions are not all supervised")
    if soft_at:                                 # soft CE in place of the hard CE at the targeted decision tokens
        where = {int(p): j for j, p in enumerate((keep + 1).tolist())}
        index = torch.tensor([where[positions[k]] for k, _t in soft_at], dtype=torch.long, device=ce.device)
        ce = ce.index_copy(0, index, soft.soft_decision_ce(logits[index], [t for _k, t in soft_at], yn_ids[0], yn_ids[1]))
    dec, rest = ce[is_decision].mean(), ce[~is_decision]
    rest = rest.mean() if rest.numel() else torch.zeros((), device=ce.device)
    loss = (mix if dec_weight == 1.0 else mix * dec_weight) * dec + (1.0 - mix) * rest
    # plain_ce: the default (unweighted) loss of the same photo, so the curve stays comparable with B0's
    return loss, {"decision_ce": float(dec.detach()), "rest_ce": float(rest.detach()), "plain_ce": float(ce.detach().mean())}


def check_decision_alignment(processor, system_prompt, rows, answers, steps, yn_ids, model_type=None, offsets=None):
    """Before the model is loaded: for every row, the answer's tokens after the chat prefix (text only, the image
    placeholder unexpanded, which does not touch the answer) hold the expected " Y" / " N" ids at the decision
    steps (+ the row's offset, see decision_positions). Returns the number of rows checked; RuntimeError names the
    first row that does not line up."""
    extra = vlm.chat_template_kwargs(model_type)
    offsets = [0] * len(rows) if offsets is None else offsets
    for row, row_answers, offset in zip(rows, answers, offsets):
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["user_text"]}]}]
        prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **extra)
        full = processor.apply_chat_template(messages + [{"role": "assistant", "content": row["target"]}],
                                             tokenize=False, add_generation_prompt=False, **extra)
        prefix_ids = processor.tokenizer(prefix)["input_ids"]
        full_ids = processor.tokenizer(full)["input_ids"]
        n = len(prefix_ids)
        at = n + int(offset)
        expected = [yn_ids[0] if yes else yn_ids[1] for yes in row_answers]
        if full_ids[:n] != prefix_ids or [full_ids[at + s] if at + s < len(full_ids) else None for s in steps] != expected:
            raise RuntimeError(f"{row['sample_id']}: 판정 토큰이 머리줄 자리에 없습니다 (프롬프트 뒤 {steps})")
    return len(rows)


# ----------------------------------------------------------------------------------------------
# External photos (--ext-heads; EXT_RULE, 03_계획/다음학습_설계/외부데이터_실행절차.md).

def _jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_external(heads_path, train_path, images_dir, image_mode, codes, provided_ids):
    """External photos from the labeling outputs (head_labels.jsonl, checked against train_ext.jsonl), as dicts
    sample_id, image_path, mask (supervised codes, header order), yes (positive codes), answers (True/False per
    header code; unknown codes False), group, source. ValueError names the first problem; nothing is guessed."""
    heads, train = _jsonl(heads_path), _jsonl(train_path)
    if not heads:
        raise ValueError(f"{heads_path}: 외부 사진이 없습니다")
    ids = [h.get("sample_id") for h in heads]
    if not all(isinstance(i, str) and i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"{heads_path}: sample_id 가 비었거나 겹칩니다")
    clash = sorted(set(ids) & set(provided_ids))
    if clash:
        raise ValueError(f"외부 sample_id {len(clash)}개가 제공 학습 행과 같습니다 (예: {clash[0]})")
    order = list(codes)
    images_dir = Path(images_dir)
    rows = []
    for h in heads:
        sid, mask, labels = h["sample_id"], h.get("head_mask"), h.get("labels")
        if (not isinstance(mask, list) or not mask or len(mask) != len(set(mask))
                or not all(c in order for c in mask)):
            raise ValueError(f"{sid}: head_mask {mask!r} 가 머리줄 코드의 목록이 아닙니다 ({order})")
        if (not isinstance(labels, dict) or set(labels) != set(mask)
                or not all(type(v) is int and v in (0, 1) for v in labels.values())):
            raise ValueError(f"{sid}: labels {labels!r} 는 head_mask 의 코드마다 0 또는 1 이어야 합니다")
        if image_mode == "crop":
            path = images_dir / f"{sid}.jpg"
        elif image_mode == "full":
            rel = Path(str(h.get("image") or ""))
            if not str(rel) or rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"{sid}: image {h.get('image')!r} 는 --ext-images 아래의 상대 경로여야 합니다")
            path = images_dir / rel
        else:
            raise ValueError(f"image_mode {image_mode!r}")
        yes = [c for c in order if labels.get(c) == 1]
        rows.append({"sample_id": sid, "image_path": path, "mask": [c for c in order if c in mask], "yes": yes,
                     "answers": [c in yes for c in order], "group": h.get("group"), "source": h.get("source"),
                     "in_train_ext": bool(h.get("in_train_ext"))})
    by_id = {r["sample_id"]: r for r in rows}
    train_ids = [t.get("sample_id") for t in train]
    if len(train_ids) != len(set(train_ids)):
        raise ValueError(f"{train_path}: sample_id 가 겹칩니다")
    expected = {r["sample_id"] for r in rows if r["in_train_ext"]}
    if set(train_ids) != expected:
        extra, lost = sorted(set(train_ids) - expected), sorted(expected - set(train_ids))
        raise ValueError(f"{train_path} 와 head_labels 의 in_train_ext 가 다릅니다 (train_ext 에만 {extra[:3]}, "
                         f"head_labels 에만 {lost[:3]})")
    for t in train:
        r, target = by_id[t["sample_id"]], t.get("target")
        if not isinstance(target, dict) or target.get("status") not in ("hazard", "no_visible_hazard"):
            raise ValueError(f"{t['sample_id']}: train_ext target 이 대회 형식(status hazard / no_visible_hazard)이 아닙니다")
        hazards = set(target.get("hazards") or {})
        if target["status"] == "hazard" and not (hazards == set(r["yes"]) and hazards):
            raise ValueError(f"{t['sample_id']}: train_ext 의 위험 코드 {sorted(hazards)} 와 head_labels 의 양성 {r['yes']} 가 다릅니다")
        if target["status"] == "no_visible_hazard" and (hazards or r["yes"]):
            raise ValueError(f"{t['sample_id']}: 위험없음 행인데 양성 코드가 있습니다")
    return rows


def external_answer(row):
    """The answer text of an external photo: the v1h header alone (EXT_RULE)."""
    return header.build_header(row["yes"])


def supervised_counts(processor, system_prompt, rows, model_type=None):
    """Supervised tokens of each row (answer + end of turn + newline): the full chat text minus the prefix, text
    only (the image placeholder sits in the prefix). Equals the n_supervised of the training forward pass."""
    extra = vlm.chat_template_kwargs(model_type)
    counts = []
    for row in rows:
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["user_text"]}]}]
        prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **extra)
        full = processor.apply_chat_template(messages + [{"role": "assistant", "content": row["target"]}],
                                             tokenize=False, add_generation_prompt=False, **extra)
        counts.append(len(processor.tokenizer(full)["input_ids"]) - len(processor.tokenizer(prefix)["input_ids"]))
    return counts


def external_weight(counts):
    """w of EXT_RULE: mean over the provided training rows of 1 / supervised tokens."""
    if not counts or min(counts) < 1:
        raise ValueError("supervised token counts must be positive")
    return sum(1.0 / n for n in counts) / len(counts)


def external_order(n_external, seed, epoch):
    """Every external row index once, in the shuffled order of one epoch (EXT_SHUFFLE)."""
    order = list(range(n_external))
    random.Random(EXT_SHUFFLE.format(seed=seed, epoch=epoch)).shuffle(order)
    return order


def external_slices(n_external, n_steps, seed, epoch):
    """External row indices of each optimizer step of one epoch: one shuffle per epoch (EXT_SHUFFLE), cut into
    n_steps nearly equal consecutive slices. A function of (n_external, n_steps, seed, epoch) only (resume)."""
    order = external_order(n_external, seed, epoch)
    return [order[j * n_external // n_steps:(j + 1) * n_external // n_steps] for j in range(n_steps)]


def epoch_orders(epochs, seed, n_rows, factors=None, n_pairs=0, pairs_last_epoch=None, n_external=0, ext_only_epochs=0):
    """{epoch: row indices} of a run. Epochs 1..ext_only_epochs (CURRICULUM_RULE stage 1): indices into the external
    rows, external_order. Other epochs: epoch_order over the provided rows, with the counterfactual pairs (indices from
    n_rows on) in epochs <= pairs_last_epoch (default: every epoch). ext_only_epochs 0: the orders before the flag."""
    pairs_last = epochs if pairs_last_epoch is None else pairs_last_epoch
    return {epoch: (external_order(n_external, seed, epoch) if epoch <= ext_only_epochs
                    else epoch_order(n_rows + (n_pairs if epoch <= pairs_last else 0), seed, epoch, factors))
            for epoch in range(1, epochs + 1)}


def cosine_warmup_factor(step, total):
    """The factor of transformers.get_cosine_schedule_with_warmup(num_warmup_steps=ceil(total * WARMUP_RATIO),
    num_training_steps=total) at `step` (warmup from 0, then a half cosine down to 0)."""
    warmup = math.ceil(total * WARMUP_RATIO)
    if step < warmup:
        return float(step) / float(max(1, warmup))
    progress = float(step - warmup) / float(max(1, total - warmup))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * 0.5 * 2.0 * progress)))


def curriculum_lr_factor(step, stage_steps):
    """CURRICULUM_RULE schedule: stage 1 (stage_steps[0] steps) and stage 2 (stage_steps[1]) each get their own
    cosine_warmup_factor. Global optimizer step `step` (0-based, the LambdaLR count)."""
    first, second = stage_steps
    return cosine_warmup_factor(step, first) if step < first else cosine_warmup_factor(step - first, second)


def external_weight_mix(mix, n_decisions):
    """w_mix of EXT_RULE_MIX: the weight of one provided decision token inside mixed_loss, mix / n_decisions (8)."""
    if not 0.0 < mix <= 1.0 or n_decisions < 1:
        raise ValueError("w_mix needs 0 < mix <= 1 and at least one decision token")
    return mix / n_decisions


def external_identity(rows, weight, image_mode, weight_mix=None):
    """The config-hash entry of the external photos: ids, masks, positives and image bytes, w, mode, EXT_RULE; with
    --decision-mix also w_mix and EXT_RULE_MIX (absent otherwise, so an external run without the mix keeps its hash)."""
    content = [[r["sample_id"], r["mask"], r["yes"], _sha256_bytes(Path(r["image_path"]).read_bytes())] for r in rows]
    entry = {"n_rows": len(rows), "rows_content": _sha256_json(content), "weight": round(float(weight), 12),
             "image_mode": image_mode, "rule": EXT_RULE}
    if weight_mix is not None:
        entry.update(weight_mix=round(float(weight_mix), 12), rule_mix=EXT_RULE_MIX)
    return entry


def external_loss(model, batch, positions, weight):
    """(loss, mean CE) of one external photo: weight * sum of CE at `positions` (row p - 1 of the logits predicts
    token p). Only those rows of the output layer are computed. The labels are removed from batch."""
    import torch
    batch.pop("labels")
    input_ids = batch["input_ids"]
    keep = torch.tensor([p - 1 for p in positions], dtype=torch.long)       # CPU index: any device of the logits
    logits = model(**batch, use_cache=False, logits_to_keep=keep).logits[0]
    targets = input_ids[0, positions].to(logits.device)
    ce = torch.nn.functional.cross_entropy(logits.float(), targets, reduction="none")
    return weight * ce.sum(), float(ce.detach().mean())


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


def run_identity(args, rows, system_prompt, precision, lora=None, external=None, soft_identity=None, cls_v2=None):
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
    if getattr(args, "decision_mix", 0.0):      # next-train: only when on, so every earlier run keeps its hash
        core["decision_mix"] = float(args.decision_mix)
        core["decision_rule"] = DECISION_RULE
        if getattr(args, "decision_mix_from_epoch", None) is not None:     # only when given: earlier mix runs keep theirs
            core["decision_mix_from_epoch"] = int(args.decision_mix_from_epoch)
            core["decision_mix_schedule"] = MIX_SCHEDULE_RULE
        if getattr(args, "none_decision_weight", None) is not None:        # only when given, likewise
            core["none_decision_weight"] = float(args.none_decision_weight)
            core["none_decision_rule"] = NONE_DECISION_RULE
            core["none_decision_rows"] = sum(1 for a in decision_answers(rows) if not any(a))
    if external is not None:                    # --ext-heads only (external_identity), so every other run keeps its hash
        core["external"] = external
    if soft_identity is not None:               # --soft-targets only
        core["soft_targets"] = soft_identity
    if cls_v2 is not None:                      # --analysis / --pairs only (the prefixed targets are in rows_content)
        core["cls_v2"] = cls_v2
    if getattr(args, "ext_only_epochs", 0):     # --ext-only-epochs only, so every other run keeps its hash
        core["ext_only_epochs"] = int(args.ext_only_epochs)
        core["curriculum_rule"] = CURRICULUM_RULE
    return _sha256_json(core), _sha256_json([r["sample_id"] for r in rows]), core


# ----------------------------------------------------------------------------------------------
# LoRA targets per model type (Q21 ②). Qwen3-VL keeps LORA itself, so its config hash is unchanged.

_LAYER_INDEX = re.compile(r"language_model\.layers\.(\d+)\.(\w+)\.(\w+)$")
_VISION_INDEX = re.compile(r"visual\.(?:blocks\.(\d+)\.((?:attn|mlp)\.\w+)|(merger|deepstack_merger_list\.\d+)\.(\w+))$")


def lora_settings(model_type):
    """The LoraConfig arguments for this model type: LORA_BY_MODEL_TYPE, else LORA (the baseline recipe)."""
    return LORA_BY_MODEL_TYPE.get(model_type, LORA)


def with_vision(lora):
    """--lora-vision: the same settings, target_modules = (language targets) | VISION_TARGETS (PEFT re.fullmatch)."""
    return dict(lora, target_modules=f"(?:{lora['target_modules']})|(?:{VISION_TARGETS})")


def lora_for_run(model_type, args):
    """The LoraConfig arguments of this run: lora_settings, lora_overrides, and with --lora-vision with_vision."""
    lora = lora_overrides(lora_settings(model_type), args)
    return with_vision(lora) if getattr(args, "lora_vision", False) else lora


def layer_types_of(model):
    """text_config.layer_types of a (PEFT-wrapped) model, or [] when the config has none (Qwen3-VL)."""
    config = getattr(model, "config", None)
    text = getattr(config, "text_config", None) or config
    return list(getattr(text, "layer_types", None) or [])


def lora_coverage(model, vision=False):
    """Which language-model modules carry LoRA, per layer type.

    {"layer_types": {type: {"layers": n, "layers_with_mixer_lora": n, "modules": n,
                            "by_module": {"linear_attn.in_proj_qkv": n, ...}}},
     "missing_mixer": [(layer index, layer type), ...],   layers whose token mixer has no LoRA at all
     "outside_language_layers": [names], "modules": n, "trainable_parameters": n}
    vision=True (--lora-vision) also adds "vision": {"blocks": depth, "blocks_with_lora": blocks with all four
    VISION_BLOCK_MODULES, "modules": n, "expected_modules": 4 x depth + 2 + 2 x deepstack, "by_module": {...}}; the
    vision-tower modules then count there instead of in outside_language_layers.
    """
    from peft.tuners.lora import LoraLayer
    types = layer_types_of(model)
    per_layer = {}
    outside = []
    per_block, vision_other = {}, []
    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        match = _LAYER_INDEX.search(name)
        seen = _VISION_INDEX.search(name) if vision and match is None else None
        if seen is not None and seen.group(1) is not None:
            per_block.setdefault(int(seen.group(1)), []).append(seen.group(2))
            continue
        if seen is not None:
            vision_other.append(f"{seen.group(3).split('.')[0]}.{seen.group(4)}")
            continue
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
    coverage = {"layer_types": report, "missing_mixer": missing, "outside_language_layers": outside,
                "modules": sum(len(v) for v in per_layer.values()) + len(outside), "trainable_parameters": trainable}
    if vision:                                  # --lora-vision only, so the default report keeps its keys
        config = getattr(getattr(model, "config", None), "vision_config", None)
        depth = int(getattr(config, "depth", 0) or 0)
        deepstack = len(getattr(config, "deepstack_visual_indexes", None) or [])
        by_module = {}
        for name in [n for names in per_block.values() for n in names] + vision_other:
            by_module[name] = by_module.get(name, 0) + 1
        n_vision = sum(len(v) for v in per_block.values()) + len(vision_other)
        coverage["vision"] = {"blocks": depth, "modules": n_vision, "expected_modules": 4 * depth + 2 + 2 * deepstack,
                              "blocks_with_lora": sum(1 for v in per_block.values() if set(VISION_BLOCK_MODULES) <= set(v)),
                              "by_module": dict(sorted(by_module.items()))}
        coverage["modules"] += n_vision
    return coverage


def print_lora_coverage(coverage):
    for layer_type, entry in coverage["layer_types"].items():
        print(f"LoRA {layer_type}: 층 {entry['layers']}개 중 토큰 믹서에 LoRA 가 있는 층 {entry['layers_with_mixer_lora']}개, "
              f"LoRA 모듈 {entry['modules']}개 (" + ", ".join(f"{k} {v}" for k, v in entry["by_module"].items()) + ")",
              flush=True)
    if "vision" in coverage:                    # --lora-vision only
        vision = coverage["vision"]
        print(f"LoRA vision: 블록 {vision['blocks']}개 중 네 모듈 모두 LoRA 인 블록 {vision['blocks_with_lora']}개, "
              f"LoRA 모듈 {vision['modules']}개 (기대 {vision['expected_modules']}개; "
              + ", ".join(f"{k} {v}" for k, v in vision["by_module"].items()) + ")", flush=True)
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
    vision = coverage.get("vision")             # --lora-vision only
    if vision is not None and (vision["blocks"] < 1 or vision["blocks_with_lora"] != vision["blocks"]
                               or vision["modules"] != vision["expected_modules"]):
        problems.append(f"비전 타워 LoRA 가 맞지 않습니다: 블록 {vision['blocks']}개 중 네 모듈 모두 있는 블록 "
                        f"{vision['blocks_with_lora']}개, 모듈 {vision['modules']}개 (기대 {vision['expected_modules']}개)")
    return problems


def check_lora_coverage(model, model_type, vision=False):
    """For a model type with its own targets (LORA_BY_MODEL_TYPE): print the coverage and refuse to train
    when coverage_problems finds anything. Other model types: nothing (returns None). vision: --lora-vision."""
    if model_type not in LORA_BY_MODEL_TYPE:
        return None
    coverage = lora_coverage(model, vision)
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

def lora_overrides(lora, args):
    """--lora-r / --lora-alpha / --lora-dropout on top of the model's LoRA settings (none given: unchanged, so the run
    identity and every existing run stay the same). --lora-r alone sets alpha = 2 r (the default's ratio, 32 / 16)."""
    out = dict(lora)
    if getattr(args, "lora_r", None):
        out.update(r=args.lora_r, lora_alpha=args.lora_alpha or 2 * args.lora_r)
    elif getattr(args, "lora_alpha", None):
        out.update(lora_alpha=args.lora_alpha)
    if getattr(args, "lora_dropout", None) is not None:
        out.update(lora_dropout=args.lora_dropout)
    return out


def sdp_from_env():
    """KW_SDP_NO_CUDNN=1 (server/b200/run_all.sh): keep SDPA off the cuDNN backend, which torch 2.11 tries first on
    sm_100 (B200) and which has silent-corruption reports there; the A100 runs used flash / memory-efficient. Unset:
    nothing changes."""
    import os
    if os.environ.get("KW_SDP_NO_CUDNN"):
        import torch
        torch.backends.cuda.enable_cudnn_sdp(False)
        print("SDPA: cuDNN backend off (KW_SDP_NO_CUDNN)", flush=True)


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
    p.add_argument("--lora-r", type=int, help="LoRA rank (default 16; B200 low-lr member 32). Without --lora-alpha the alpha is 2 x r")
    p.add_argument("--lora-alpha", type=int, help="LoRA alpha (default 32)")
    p.add_argument("--lora-dropout", type=float, help="LoRA dropout (default 0.05)")
    p.add_argument("--lora-vision", action="store_true",
                   help="Qwen3.5 만: 비전 타워의 Linear (blocks.N.attn.qkv/proj, mlp.linear_fc1/2, merger.linear_fc1/2) 에도 같은 LoRA")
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
    p.add_argument("--decision-mix", type=float, default=0.0,
                   help="머리줄 Y/N 8토큰 손실의 몫 L (0 = 끔, 기존과 같음). 사진 하나의 손실 = L·판정 토큰 평균 + (1-L)·나머지 평균")
    p.add_argument("--decision-mix-from-epoch", type=int,
                   help="--decision-mix 를 이 에폭부터 쓴다 (그 앞 에폭은 기본 손실). 없으면 모든 에폭")
    p.add_argument("--none-decision-weight", type=float,
                   help="--decision-mix 를 쓰는 에폭에서 위험없음 행(머리줄 8줄 모두 N)의 판정 몫에 곱할 W (> 0). 없으면 끔")
    p.add_argument("--log-decision-loss", action="store_true",
                   help="스텝 기록에 판정 토큰 8개의 평균 CE 를 덧붙인다 (손실·기울기는 그대로, 설정 해시에 들어가지 않음)")
    p.add_argument("--ext-heads", type=Path, help="외부 사진 head_labels.jsonl (라벨링 산출물). 주면 외부 사진을 학습 스텝에 얹는다 (EXT_RULE)")
    p.add_argument("--ext-train", type=Path, help="같은 산출물의 train_ext.jsonl (head_labels 와 맞는지 확인만 한다)")
    p.add_argument("--ext-images", type=Path, help="외부 사진 폴더 (crop: <sample_id>.jpg 들, full: label_71407 --images 의 뿌리)")
    p.add_argument("--ext-image-mode", choices=("crop", "full"), default="crop",
                   help="crop = label_71407 --write-crops 의 잘라낸 사진 (기본), full = 원본 프레임")
    p.add_argument("--ext-only-epochs", type=int, default=0,
                   help="두 단계 학습 (CURRICULUM_RULE): 에폭 1..N 은 외부 사진만, N+1..--epochs 는 대회 행만. 0 = 끔 (기본)")
    p.add_argument("--soft-targets", type=Path, help="머리줄 Y/N 소프트 목표 JSONL (kw.soft_targets 형식). 학습 쪽 행에만 쓴다")
    p.add_argument("--soft-allow-positive", action="store_true",
                   help="라벨 양성에도 1 미만 소프트 목표를 받는다 (증류; 없으면 양성은 1.0 고정)")
    p.add_argument("--soft-last-epoch", type=int, help="소프트 목표를 이 에폭까지만 쓴다 (그 뒤는 원본 라벨만). 없으면 모든 에폭")
    p.add_argument("--analysis", type=Path, help="analysis_train.jsonl: 답 앞에 분석·영역 줄 (cls_v2 형식)")
    p.add_argument("--pairs", type=Path, help="pairs_train.jsonl: 반사실 편집본 행 (1단계 에폭에만)")
    p.add_argument("--private-root", type=Path, help="제공 데이터·교사 산출물·출력이 모두 이 폴더 아래여야 한다 (Vast.ai: /dev/shm)")
    p.add_argument("--max-projected-hours", type=float, help="첫 --projection-steps 스텝으로 어림한 학습 시간이 이보다 길면 멈춘다")
    p.add_argument("--projection-steps", type=int, default=50)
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
        "lora": {k: core["lora"].get(k, LORA[k]) for k in ("r", "lora_alpha", "lora_dropout")},
        "precision": core["precision"], "max_steps": args.max_steps, "ckpt_every": args.ckpt_every,
    }
    if core["lora"] != LORA:                 # Q21 ②: other target names; Qwen3-VL lines stay as they were
        config["lora_target_modules"] = core["lora"]["target_modules"]
    if "quantization" in core:              # --load-in-4bit only
        config.update(quantization=core["quantization"], bitsandbytes=bitsandbytes_version())
    if "decision_mix" in core:              # --decision-mix only
        config.update(decision_mix=core["decision_mix"], decision_rule=core["decision_rule"])
    if "decision_mix_from_epoch" in core:   # --decision-mix-from-epoch only
        config.update(decision_mix_from_epoch=core["decision_mix_from_epoch"],
                      decision_mix_schedule=core["decision_mix_schedule"])
    if "none_decision_weight" in core:      # --none-decision-weight only
        config.update({k: core[k] for k in ("none_decision_weight", "none_decision_rule", "none_decision_rows")})
    if getattr(args, "log_decision_loss", False):
        config["log_decision_loss"] = True
    if "external" in core:                  # --ext-heads only
        config["external"] = dict(core["external"], heads=str(args.ext_heads))
    if "soft_targets" in core:              # --soft-targets only
        config["soft_targets"] = dict(core["soft_targets"], file=str(args.soft_targets))
    if "cls_v2" in core:                    # --analysis / --pairs only
        config["cls_v2"] = core["cls_v2"]
    if "ext_only_epochs" in core:           # --ext-only-epochs only
        config.update(ext_only_epochs=core["ext_only_epochs"], curriculum_rule=core["curriculum_rule"])
    if getattr(args, "lora_vision", False):  # --lora-vision only (the targets are in lora_target_modules)
        config["lora_vision"] = True
    return config


def _hyperparameters(args):
    """vars(args) for training_summary.json; load_in_4bit, decision_mix, decision_mix_from_epoch, none_decision_weight,
    lora_r / lora_alpha / lora_dropout, lora_vision, ext_only_epochs and log_decision_loss appear only when they are on (so the summary of a run without
    them is the one written before they existed)."""
    ext_off = getattr(args, "ext_heads", None) is None
    soft_off = getattr(args, "soft_targets", None) is None and getattr(args, "pairs", None) is None
    budget_off = getattr(args, "max_projected_hours", None) is None
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in sorted(vars(args).items())
            if not (k in ("load_in_4bit", "decision_mix", "log_decision_loss", "soft_allow_positive", "lora_vision",
                          "ext_only_epochs") and not v)
            and not (k in ("decision_mix_from_epoch", "none_decision_weight") and v is None)
            and not (ext_off and k.startswith("ext_")) and not (soft_off and k.startswith("soft_"))
            and not (k in ("analysis", "pairs", "private_root", "lora_r", "lora_alpha", "lora_dropout") and v is None)
            and not (budget_off and k in ("max_projected_hours", "projection_steps"))}


def main(argv=None):
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    if args.grad_accum < 1 or args.epochs < 1 or args.ckpt_every < 1 or args.keep < 1:
        raise SystemExit("--grad-accum, --epochs, --ckpt-every, --keep 는 1 이상이어야 합니다")
    if not (args.decision_mix == 0.0 or 0.0 < args.decision_mix <= 1.0):
        raise SystemExit("--decision-mix 는 0(끔)이거나 0 초과 1 이하여야 합니다")
    if args.decision_mix_from_epoch is not None:
        if not args.decision_mix:
            raise SystemExit("--decision-mix-from-epoch 는 --decision-mix (0 초과) 와 함께만 씁니다")
        if not 1 <= args.decision_mix_from_epoch <= args.epochs:
            raise SystemExit(f"--decision-mix-from-epoch 는 1..{args.epochs} 이어야 합니다")
    if args.none_decision_weight is not None:
        if not args.decision_mix:
            raise SystemExit("--none-decision-weight 는 --decision-mix (0 초과) 와 함께만 씁니다")
        if not (args.none_decision_weight > 0 and math.isfinite(args.none_decision_weight)):
            raise SystemExit("--none-decision-weight 는 0 보다 큰 유한한 수여야 합니다")
    use_ext = args.ext_heads is not None
    if use_ext and (args.ext_train is None or args.ext_images is None):
        raise SystemExit("--ext-heads 에는 --ext-train 과 --ext-images 가 함께 필요합니다")
    if not use_ext and (args.ext_train is not None or args.ext_images is not None):
        raise SystemExit("--ext-train / --ext-images 는 --ext-heads 와 함께만 씁니다")
    use_soft = args.soft_targets is not None
    use_analysis, use_pairs = args.analysis is not None, args.pairs is not None
    if args.soft_allow_positive and not use_soft:
        raise SystemExit("--soft-allow-positive 는 --soft-targets 와 함께만 씁니다")
    if args.soft_last_epoch is not None and not (use_soft or use_pairs):
        raise SystemExit("--soft-last-epoch 는 --soft-targets 나 --pairs 와 함께만 씁니다")
    if (use_analysis or use_pairs) and (use_ext or args.decision_mix or args.log_decision_loss):
        raise SystemExit("--analysis / --pairs 는 --ext-heads / --decision-mix / --log-decision-loss 와 함께 쓰지 않습니다")
    if use_pairs and args.rfs > 0:
        raise SystemExit("--pairs 와 --rfs 는 함께 쓰지 않습니다")
    if use_soft and args.log_decision_loss and not args.decision_mix:
        raise SystemExit("--soft-targets 는 --decision-mix 없이 --log-decision-loss 와 함께 쓰지 않습니다 (한 번에 한 가지; "
                         "--decision-mix 가 있으면 판정 토큰 CE 는 어차피 기록됩니다)")
    if args.soft_last_epoch is not None and not 1 <= args.soft_last_epoch <= args.epochs:
        raise SystemExit(f"--soft-last-epoch 는 1..{args.epochs} 이어야 합니다")
    n_ext_only = args.ext_only_epochs
    if n_ext_only:                              # CURRICULUM_RULE
        if not use_ext:
            raise SystemExit("--ext-only-epochs 는 --ext-heads (외부 사진) 와 함께만 씁니다")
        if not 1 <= n_ext_only < args.epochs:
            raise SystemExit(f"--ext-only-epochs 는 1..{args.epochs - 1} 이어야 합니다 (--epochs {args.epochs} 보다 작아야 "
                             "대회 행만 쓰는 에폭이 남습니다; 0 = 끔)")
        if args.decision_mix_from_epoch is not None and 1 < args.decision_mix_from_epoch <= n_ext_only:
            raise SystemExit(f"--decision-mix-from-epoch 는 --ext-only-epochs {n_ext_only} 와 함께면 1 이거나 "
                             f"{n_ext_only + 1}..{args.epochs} 이어야 합니다 (외부 사진만 쓰는 에폭 안에서 바뀌면 외부 무게만 "
                             "w 에서 L/8 로 바뀌어 기울기 크기만 흔들립니다)")
        if use_soft and args.soft_last_epoch is not None and args.soft_last_epoch <= n_ext_only:
            raise SystemExit(f"--soft-last-epoch 는 --ext-only-epochs {n_ext_only} 보다 커야 합니다 "
                             f"(소프트 목표는 대회 행에만 걸리고, 대회 행은 에폭 {n_ext_only + 1}부터 나옵니다)")
    if args.lora_vision:
        try:
            vision_type = json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8")).get("model_type")
        except (OSError, ValueError) as exc:
            raise SystemExit(f"--lora-vision: {args.model}/config.json 을 읽지 못했습니다 ({exc})") from None
        if vision_type not in LORA_BY_MODEL_TYPE:
            raise SystemExit(f"--lora-vision 은 Qwen3.5 (config model_type qwen3_5) 에만 씁니다 (이 모델: {vision_type})")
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
    ext_rows, ext_weight, ext_weight_mix, expected_sup, external = [], None, None, None, None
    if use_ext:
        try:
            ext_rows = load_external(args.ext_heads, args.ext_train, args.ext_images, args.ext_image_mode,
                                     header.header_codes(), {row["sample_id"] for row in all_rows})
        except (ValueError, KeyError) as exc:
            raise SystemExit(f"--ext-heads: {exc}") from None
        missing = [str(r["image_path"]) for r in ext_rows if not Path(r["image_path"]).is_file()]
        if missing:
            raise SystemExit(f"외부 사진 {len(missing)}장이 없습니다 (예: {missing[0]})")
        tally = {}
        for r in ext_rows:
            for code in r["mask"]:
                key = f"{code}:{'Y' if code in r['yes'] else 'N'}"
                tally[key] = tally.get(key, 0) + 1
        print(f"외부 사진 {len(ext_rows)}장 ({args.ext_image_mode}), 감독 코드:정답별 {json.dumps(dict(sorted(tally.items())))}",
              flush=True)
        if n_ext_only and not ext_rows:
            raise SystemExit("--ext-only-epochs: 외부 사진이 한 장도 없습니다")
    base_answers = None
    if use_soft or use_analysis or use_pairs:               # the header answers of the v1h targets, before any prefix
        try:
            base_answers = decision_answers(rows)
        except ValueError as exc:
            raise SystemExit(f"--soft-targets / --analysis / --pairs: {exc}") from None
    prefixes = [""] * len(rows)
    cls_v2 = None
    if use_analysis:
        try:
            records = {r["sample_id"]: r for r in _jsonl(args.analysis)}
            lost = [r["sample_id"] for r in rows if r["sample_id"] not in records]
            if lost:
                raise ValueError(f"분석 줄이 없는 학습 행 {len(lost)}개 (예: {lost[0]})")
            prefixes = [clsfmt.prefix_lines(records[r["sample_id"]].get("analysis"),
                                            records[r["sample_id"]].get("hazard_boxes") or []) for r in rows]
        except (ValueError, KeyError, TypeError) as exc:
            raise SystemExit(f"--analysis: {exc}") from None
        rows = [dict(r, target=pre + r["target"]) for r, pre in zip(rows, prefixes)]
        cls_v2 = {"format": clsfmt.FORMAT_VERSION, "analysis_rows": len(rows),
                  "analysis_null": sum(1 for r in rows if records[r["sample_id"]].get("analysis") is None)}
    pair_rows = []
    if use_pairs:
        train_ids = {r["sample_id"] for r in rows}
        outside = 0
        try:
            for rec in _jsonl(args.pairs):
                source = rec["source_sample_id"]
                if source not in train_ids:
                    outside += 1
                    continue
                if holdout is not None and fold_of.get(source) == holdout:
                    raise ValueError(f"{rec['pair_id']}: 원본 {source} 가 검증 fold 입니다")
                if holdout is not None and int(rec.get("source_fold", fold_of[source])) != fold_of[source]:
                    raise ValueError(f"{rec['pair_id']}: source_fold 가 fold 파일과 다릅니다")
                pair_answers = [bool(a) for a in rec["answers"]]
                head = header.build_header([c for c, a in zip(header.header_codes(), pair_answers) if a])
                if rec["header_text"] != head:
                    raise ValueError(f"{rec['pair_id']}: header_text 가 answers 와 다릅니다")
                pre = clsfmt.prefix_lines(rec.get("analysis"), rec.get("hazard_boxes") or []) if use_analysis else ""
                pair_rows.append({"sample_id": rec["pair_id"], "user_text": user_texts[0], "target": pre + head,
                                  "image_path": Path(rec["edited_image"]), "answers": pair_answers, "prefix": pre,
                                  "source": source})
        except (ValueError, KeyError, TypeError) as exc:
            raise SystemExit(f"--pairs: {exc}") from None
        clash = {p["sample_id"] for p in pair_rows} & {r["sample_id"] for r in all_rows}
        if clash or len({p["sample_id"] for p in pair_rows}) != len(pair_rows):
            raise SystemExit("--pairs: pair_id 가 겹치거나 제공 행 id 와 같습니다")
        missing = [str(p["image_path"]) for p in pair_rows if not p["image_path"].is_file()]
        if missing:
            raise SystemExit(f"--pairs: 편집 사진 {len(missing)}장이 없습니다 (예: {missing[0]})")
        if not pair_rows:
            raise SystemExit("--pairs: 이 실행의 학습 행에서 나온 짝이 없습니다")
        content = [[p["sample_id"], p["source"], p["answers"], p["prefix"], _sha256_bytes(p["image_path"].read_bytes())]
                   for p in pair_rows]
        cls_v2 = dict(cls_v2 or {"format": clsfmt.FORMAT_VERSION}, pairs=len(pair_rows), pairs_outside=outside,
                      pairs_content=_sha256_json(content),
                      pairs_last_epoch=args.soft_last_epoch if args.soft_last_epoch is not None else args.epochs)
        print(f"반사실 짝: {len(pair_rows)}개 (이 실행 밖 {outside}개), 에폭 1..{cls_v2['pairs_last_epoch']}", flush=True)
    if args.private_root is not None:
        root = Path(args.private_root).resolve()
        checked = [args.train_file, paths.DATA, args.out, args.ckpt_mirror, args.soft_targets, args.analysis, args.pairs]
        checked += image_paths + [p["image_path"] for p in pair_rows]
        outside_root = [str(x) for x in checked if x is not None and root not in Path(x).resolve().parents
                        and Path(x).resolve() != root]
        if outside_root:
            raise SystemExit(f"--private-root {root} 밖에 있는 경로 {len(outside_root)}개 (예: {outside_root[0]})")
    track_decisions = bool(args.decision_mix) or bool(args.log_decision_loss)
    try:
        answers = decision_answers(rows) if track_decisions else None
    except ValueError as exc:
        raise SystemExit(f"--decision-mix / --log-decision-loss: {exc}") from None
    # --none-decision-weight: provided rows whose header is all N (NONE_DECISION_RULE; the mix makes answers exist)
    none_rows = None if args.none_decision_weight is None else {i for i, a in enumerate(answers) if not any(a)}
    soft_map, soft_answers, soft_identity = None, None, None
    soft_last = args.soft_last_epoch if args.soft_last_epoch is not None else args.epochs
    if use_soft:
        try:
            soft_answers = base_answers
            targets, skipped = soft.load_soft_targets(args.soft_targets, rows, soft_answers, header.header_codes(),
                                                      allow_positive_below_one=args.soft_allow_positive)
        except (ValueError, KeyError) as exc:
            raise SystemExit(f"--soft-targets: {exc}") from None
        if not targets:
            raise SystemExit("--soft-targets: 이 실행의 학습 행에 걸린 목표가 없습니다")
        codes = list(header.header_codes())
        index_of = {row["sample_id"]: i for i, row in enumerate(rows)}
        soft_map = {index_of[sid]: sorted((codes.index(c), t) for c, t in tg.items()) for sid, tg in targets.items()}
        per_code = {c: sum(1 for tg in targets.values() if c in tg and tg[c] < 1.0) for c in codes}
        soft_identity = {"content": _sha256_json(sorted([sid, sorted(tg.items())] for sid, tg in targets.items())),
                         "n_rows": len(targets), "n_skipped_lines": skipped,
                         "per_code_below_1": {c: n for c, n in per_code.items() if n},
                         "rule": soft.SOFT_RULE_POSITIVE if args.soft_allow_positive else soft.SOFT_RULE,
                         "last_epoch": soft_last}
        if args.decision_mix:                       # only when combined, so a soft-only run keeps its hash
            soft_identity["mix_rule"] = soft.SOFT_MIX_RULE
        if use_ext:
            soft_identity["ext_rule"] = soft.SOFT_EXT_RULE
        print(f"소프트 목표: 학습 행 {len(targets)}개 (건너뛴 줄 {skipped}), 1 미만 목표 코드별 "
              f"{json.dumps(soft_identity['per_code_below_1'])}, 에폭 1..{soft_last}", flush=True)
    factors = repeat_factors(rows, args.rfs) if args.rfs > 0 else None
    n_prov = len(rows)
    stage1_last = args.soft_last_epoch if args.soft_last_epoch is not None else args.epochs
    orders = epoch_orders(args.epochs, args.seed, n_prov, factors, len(pair_rows), stage1_last, len(ext_rows), n_ext_only)
    steps_in = {epoch: math.ceil(len(order) / args.grad_accum) for epoch, order in orders.items()}
    total_steps = sum(steps_in.values())
    steps_full_set = math.ceil(len(all_rows) / args.grad_accum) * args.epochs
    stage_steps = None
    if n_ext_only:                              # CURRICULUM_RULE: (stage-1 steps, stage-2 steps)
        stage_steps = (sum(steps_in[e] for e in orders if e <= n_ext_only), sum(steps_in[e] for e in orders if e > n_ext_only))
        steps_full_set = stage_steps[0] + math.ceil(len(all_rows) / args.grad_accum) * (args.epochs - n_ext_only)
        print(f"두 단계 학습: 에폭 1..{n_ext_only} 외부 사진만 {len(ext_rows)}장 ({stage_steps[0]}스텝), "
              f"에폭 {n_ext_only + 1}..{args.epochs} 대회 행만 {n_prov}개 ({stage_steps[1]}스텝); 단계마다 워밍업과 코사인, "
              f"에폭 {n_ext_only + 1} 첫 스텝 앞에서 AdamW 모멘트를 비운다", flush=True)

    # ---- model ------------------------------------------------------------------------------
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    prov_offsets = [0] * len(rows)
    if track_decisions or use_ext or use_soft or use_analysis or use_pairs:  # fail fast before the model load: Y/N line up
        early = vlm.load_processor(args.model, args.min_pixels, args.max_pixels)
        early_type = json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8")).get("model_type")
        decision_steps = header.decision_steps(early.tokenizer)     # raises where the header layout does not hold
        yn_ids = header.yn_token_ids(early.tokenizer)
        if track_decisions:
            checked = check_decision_alignment(early, system_prompt, rows, answers, decision_steps, yn_ids, early_type)
            print(f"판정 토큰: 답의 {decision_steps}번째 토큰 (Y {yn_ids[0]}, N {yn_ids[1]}), {checked}행 확인"
                  + (f" · 손실 몫 {args.decision_mix}" if args.decision_mix else " · 기록만")
                  + (f" (에폭 {args.decision_mix_from_epoch}부터, 그 앞 에폭은 기본 손실)"
                     if args.decision_mix_from_epoch is not None else "")
                  + ("" if none_rows is None else
                     f" · 위험없음 행 {len(none_rows)}개(학습 행 {len(rows)}개 중)는 섞는 에폭의 판정 몫에 "
                     f"×{args.none_decision_weight} (--none-decision-weight)"), flush=True)
        if use_analysis or use_pairs:
            try:
                prov_offsets = [clsfmt.header_start(early.tokenizer, pre) if pre else 0 for pre in prefixes]
                for p in pair_rows:
                    p["offset"] = clsfmt.header_start(early.tokenizer, p["prefix"]) if p["prefix"] else 0
            except ValueError as exc:
                raise SystemExit(f"--analysis: {exc}") from None
            checked = check_decision_alignment(early, system_prompt, rows, base_answers, decision_steps, yn_ids,
                                               early_type, prov_offsets)
            checked += check_decision_alignment(early, system_prompt, pair_rows, [p["answers"] for p in pair_rows],
                                                decision_steps, yn_ids, early_type, [p["offset"] for p in pair_rows])
            print(f"cls_v2: 행 {checked}개의 판정 토큰 자리 확인 (분석 줄 {'있음' if use_analysis else '없음'})", flush=True)
        if use_soft:
            soft_idx = sorted(soft_map)
            checked = check_decision_alignment(early, system_prompt, [rows[i] for i in soft_idx],
                                               [soft_answers[i] for i in soft_idx], decision_steps, yn_ids, early_type,
                                               [prov_offsets[i] for i in soft_idx])
            print(f"소프트 목표 행 {checked}개의 판정 토큰 자리 확인", flush=True)
        if use_ext:
            patterns = sorted({tuple(r["answers"]) for r in ext_rows})
            codes = header.header_codes()
            pseudo = [{"sample_id": "외부 머리줄 " + "".join("Y" if a else "N" for a in pattern), "user_text": user_texts[0],
                       "target": header.build_header([c for c, a in zip(codes, pattern) if a])} for pattern in patterns]
            check_decision_alignment(early, system_prompt, pseudo, [list(pt) for pt in patterns], decision_steps, yn_ids,
                                     early_type)
            expected_sup = supervised_counts(early, system_prompt, rows, early_type)
            ext_weight = external_weight(expected_sup)
            if args.decision_mix:                   # EXT_RULE_MIX: a provided decision token's weight in mixed_loss
                ext_weight_mix = external_weight_mix(args.decision_mix, len(decision_steps))
            external = external_identity(ext_rows, ext_weight, args.ext_image_mode, ext_weight_mix)  # reads every photo once
            print(f"외부 사진: 머리줄 {len(patterns)}가지 판정 자리 확인, 판정 토큰 무게 w = {ext_weight:.6g} "
                  f"(제공 학습 행 {len(rows)}개의 감독 토큰 평균 {sum(expected_sup) / len(expected_sup):.1f})"
                  + ("" if ext_weight_mix is None else
                     f", --decision-mix 를 쓰는 에폭({args.decision_mix_from_epoch or 1}..{args.epochs})은 "
                     f"w_mix = {args.decision_mix}/{len(decision_steps)} = {ext_weight_mix:.6g}"), flush=True)
        del early
    seed_all(args.seed)
    sdp_from_env()
    if args.load_in_4bit:
        model, processor = load_model_4bit(args.model, args.min_pixels, args.max_pixels, device=args.device)
    else:
        model, processor = vlm.load_model(args.model, None, args.min_pixels, args.max_pixels,
                                          allow_cpu=True, device=args.device)
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    precision = "bf16" if cuda else "fp32"
    model_type = vlm.model_type_of(model)
    lora = lora_for_run(model_type, args)
    config_hash, rows_hash, core = run_identity(args, rows, system_prompt, precision, lora, external, soft_identity,
                                                cls_v2)
    if (track_decisions or use_ext or use_soft or use_analysis or use_pairs) and (header.decision_steps(processor.tokenizer) != decision_steps
                            or header.yn_token_ids(processor.tokenizer) != yn_ids or model_type != early_type):
        raise RuntimeError("모델과 함께 올린 토크나이저의 판정 토큰 자리가 미리 확인한 것과 다릅니다")
    if args.load_in_4bit:
        print(f"QLoRA: {json.dumps(QLORA_4BIT, ensure_ascii=False)} · bitsandbytes {bitsandbytes_version()}", flush=True)
    model = get_peft_model(model, LoraConfig(**lora))
    check_lora_coverage(model, model_type, args.lora_vision)    # Qwen3.5: prints modules per layer type, refuses a gap
    model.enable_input_require_grads()
    if args.grad_checkpointing == "on":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    lora_parts = ("language_model", "visual") if args.lora_vision else ("language_model",)
    assert trainable and all("lora_" in name and any(part in name for part in lora_parts) for name, _param in trainable)
    n_trainable = sum(param.numel() for _name, param in trainable)
    print(f"학습 행 {len(rows)}개 (분할 {split}), 전체 {total_steps}스텝, 학습 파라미터 {n_trainable:,}개, "
          f"장치 {device} {precision}", flush=True)
    optim = torch.optim.AdamW([param for _name, param in trainable], lr=args.lr, weight_decay=WEIGHT_DECAY)
    if stage_steps is None:
        scheduler = get_cosine_schedule_with_warmup(optim, math.ceil(total_steps * WARMUP_RATIO), total_steps)
    else:                                       # CURRICULUM_RULE: one warmup and cosine per stage
        scheduler = torch.optim.lr_scheduler.LambdaLR(optim, functools.partial(curriculum_lr_factor,
                                                                               stage_steps=stage_steps))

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
        if "decision_mix" in core:          # --decision-mix only
            record.update(decision_mix=core["decision_mix"], decision_rule=core["decision_rule"])
        if "decision_mix_from_epoch" in core:   # --decision-mix-from-epoch only
            record.update(decision_mix_from_epoch=core["decision_mix_from_epoch"],
                          decision_mix_schedule=core["decision_mix_schedule"])
        if "none_decision_weight" in core:  # --none-decision-weight only
            record.update({k: core[k] for k in ("none_decision_weight", "none_decision_rule", "none_decision_rows")})
        if "external" in core:              # --ext-heads only (with --decision-mix: weight_mix, rule_mix)
            record["external"] = dict(core["external"], heads=Path(args.ext_heads).name)
        if "soft_targets" in core:          # --soft-targets only
            record["soft_targets"] = dict(core["soft_targets"], file=Path(args.soft_targets).name)
        if "cls_v2" in core:                # --analysis / --pairs only
            record["cls_v2"] = core["cls_v2"]
        if "ext_only_epochs" in core:       # --ext-only-epochs only: which stage this epoch's adapter ends
            record.update(ext_only_epochs=core["ext_only_epochs"], curriculum_rule=core["curriculum_rule"])
            if epoch is not None:
                record["stage"] = "external" if epoch <= n_ext_only else "provided"
        if args.lora_vision:                # --lora-vision only (adapter_config.json has the target regex)
            record["lora_vision"] = True
        return record

    def mix_of(epoch):
        """The --decision-mix share of an epoch (MIX_SCHEDULE_RULE): L from --decision-mix-from-epoch on (every epoch
        without that flag), 0.0 (the default loss) before it or without --decision-mix."""
        if not args.decision_mix:
            return 0.0
        if args.decision_mix_from_epoch is not None and epoch < args.decision_mix_from_epoch:
            return 0.0
        return args.decision_mix

    def forward_backward(index, divisor, soft_now=False, mix=0.0):
        """(loss, n_supervised, stats); stats is {} unless decisions are tracked. soft_now: this epoch uses the soft
        targets (only rows that have some take the soft path). mix: this epoch's --decision-mix share (mix_of; 0.0 =
        the default loss); with soft_now as well, the row's targets go into mixed_loss (SOFT_MIX_RULE). Indices from
        n_prov on are counterfactual pairs."""
        if index >= n_prov:
            return pair_forward_backward(index - n_prov, divisor)
        row = rows[index]
        batch = encode_training_sample(processor, system_prompt, row["user_text"], row["target"],
                                       vlm.load_image(image_paths[index]), model_type).to(device)
        n_supervised = int((batch["labels"][:, 1:] != -100).sum())
        if expected_sup is not None and n_supervised != expected_sup[index]:     # --ext-heads: w rests on these counts
            raise RuntimeError(f"{row['sample_id']}: 감독 토큰 {n_supervised}개가 미리 센 {expected_sup[index]}개와 다릅니다")
        stats = {}
        positions = None
        if track_decisions:
            positions = decision_positions(batch["labels"], batch["input_ids"], decision_steps, answers[index], yn_ids)
            input_ids = batch["input_ids"]
        soft_at = soft_map[index] if soft_now and index in soft_map else None   # [(code index, t)]
        if mix:                                     # --decision-mix epoch (soft targets, if any, inside the decision mean)
            dec_weight = args.none_decision_weight if none_rows is not None and index in none_rows else 1.0
            loss, stats = mixed_loss(model, batch, positions, mix, args.answer_logits_only, soft_at, yn_ids, dec_weight)
        elif soft_at is not None:                   # --soft-targets: soft CE at this row's targeted Y/N tokens
            every = decision_positions(batch["labels"], batch["input_ids"], decision_steps, soft_answers[index], yn_ids,
                                       prov_offsets[index])
            labels = batch.pop("labels")
            keep = (labels[0, 1:] != -100).nonzero().squeeze(1)
            logits = model(**batch, use_cache=False, logits_to_keep=keep.cpu()).logits[0]
            where = {int(p): j for j, p in enumerate((keep + 1).tolist())}
            token_ce = soft.soft_token_ce(logits, labels[0, keep + 1], [where[every[c]] for c, _t in soft_at],
                                          [t for _c, t in soft_at], yn_ids[0], yn_ids[1])
            loss = token_ce.mean()                  # = soft.soft_row_loss, the same arithmetic
            if positions is not None:               # --decision-mix before its first epoch: log the decision terms
                stats = {"decision_ce": float(token_ce.detach()[[where[p] for p in positions]].mean())}
        elif args.answer_logits_only:
            # Same loss, computed on the supervised positions only: position t predicts token t + 1.
            labels = batch.pop("labels")
            keep = (labels[0, 1:] != -100).nonzero().squeeze(1)
            logits = model(**batch, use_cache=False, logits_to_keep=keep).logits
            loss = torch.nn.functional.cross_entropy(logits[0].float(), labels[0, keep + 1])
            if positions is not None:
                stats = {"decision_ce": decision_ce(logits[0], positions, input_ids, offset=int(keep[0]))}
        elif positions is not None:                 # --log-decision-loss: the default loss, logits read once
            output = model(**batch, use_cache=False)
            loss = output.loss
            stats = {"decision_ce": decision_ce(output.logits[0], positions, input_ids)}
            del output
        else:                                       # the default path, exactly as before
            loss = model(**batch, use_cache=False).loss
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"non-finite loss ({row['sample_id']})")
        (loss / divisor).backward()
        return float(loss.detach()), n_supervised, stats

    def pair_forward_backward(p_index, divisor):
        """(loss, n_supervised, {}) of one counterfactual edited photo: plain CE over its prefix + header answer."""
        row = pair_rows[p_index]
        batch = encode_training_sample(processor, system_prompt, row["user_text"], row["target"],
                                       vlm.load_image(row["image_path"]), model_type).to(device)
        decision_positions(batch["labels"], batch["input_ids"], decision_steps, row["answers"], yn_ids, row["offset"])
        n_supervised = int((batch["labels"][:, 1:] != -100).sum())
        loss = model(**batch, use_cache=False).loss
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"non-finite loss ({row['sample_id']})")
        (loss / divisor).backward()
        return float(loss.detach()), n_supervised, {}

    def external_forward_backward(e_index, divisor, weight):
        """(mean CE, n supervised tokens) of one external photo (EXT_RULE), its gradient added. weight: w, or w_mix in
        an epoch with --decision-mix (EXT_RULE_MIX)."""
        row = ext_rows[e_index]
        batch = encode_training_sample(processor, system_prompt, user_texts[0], external_answer(row),
                                       vlm.load_image(row["image_path"]), model_type).to(device)
        every = decision_positions(batch["labels"], batch["input_ids"], decision_steps, row["answers"], yn_ids)
        positions = [pos for pos, code in zip(every, header.header_codes()) if code in row["mask"]]
        loss, ce = external_loss(model, batch, positions, weight)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"non-finite loss ({row['sample_id']})")
        (loss / divisor).backward()
        return ce, len(positions)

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
        pre_epoch = n_ext_only + 1              # the first epoch with provided rows (1 without --ext-only-epochs)
        ext_per_step = math.ceil(len(ext_rows) / steps_in[1]) if ext_rows and not n_ext_only else 0
        ext_largest = sorted(range(len(ext_rows)), key=lambda i: (-math.prod(vlm.image_size(ext_rows[i]["image_path"])), i))
        model.train()
        step_seconds, losses, max_sequence = [], [], 0
        for start in range(0, len(longest), args.grad_accum):
            tick = time.perf_counter()
            group = longest[start:start + args.grad_accum]
            optim.zero_grad(set_to_none=True)
            for index in group:                     # as in epoch pre_epoch (its mix share)
                loss, _n, _stats = forward_backward(index, len(group), soft_map is not None, mix_of(pre_epoch))
                losses.append(loss)
            first = (start // args.grad_accum) * ext_per_step
            for e_index in ext_largest[first:first + ext_per_step]:   # a real step also carries this many external photos
                external_forward_backward(e_index, len(group), ext_weight_mix if mix_of(pre_epoch) else ext_weight)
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
        if ext_rows:
            report["external_rows_per_step"] = ext_per_step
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
    session_steps = 0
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

    ext_plan = {epoch: external_slices(len(ext_rows), steps_in[epoch], args.seed, epoch)
                for epoch in orders} if ext_rows and not n_ext_only else None
    while state["epoch"] <= args.epochs and not stopped_early:
        epoch = state["epoch"]
        order = orders[epoch]
        ext_stage = epoch <= n_ext_only         # CURRICULUM_RULE stage 1: `order` holds external row indices
        if shutil.disk_usage(out).free < 2 * 2 ** 30:
            raise RuntimeError("less than 2 GiB disk free")
        model.train()
        while state["pos"] < len(order):
            if args.max_steps and state["global_step"] >= args.max_steps:
                stopped_early = True
                break
            if n_ext_only and epoch == n_ext_only + 1 and state["pos"] == 0:
                optim.state.clear()             # CURRICULUM_RULE: stage 2 starts from fresh AdamW moments (also on resume)
            tick = time.perf_counter()
            group = order[state["pos"]:state["pos"] + args.grad_accum]
            optim.zero_grad(set_to_none=True)
            group_loss = 0.0
            group_stats = {}
            soft_now = soft_map is not None and epoch <= soft_last
            mix_now = mix_of(epoch)
            provided = () if ext_stage else group   # provided row indices of this step (none in stage 1)
            for index in provided:
                loss, n_tokens, stats = forward_backward(index, len(group), soft_now, mix_now)
                state["sum_loss"] += loss * n_tokens
                state["n_tokens"] += n_tokens
                group_loss += loss / len(group)
                for key, value in stats.items():
                    group_stats[key] = group_stats.get(key, 0.0) + value / len(group)
                if "decision_ce" in stats:      # only when decisions are tracked (state of other runs unchanged)
                    state["sum_decision_ce"] = state.get("sum_decision_ce", 0.0) + stats["decision_ce"]
                    state["n_decision_photos"] = state.get("n_decision_photos", 0) + 1
            if soft_map is not None:            # --soft-targets: photos of this step that took the soft path
                group_stats["n_soft"] = sum(1 for index in provided if soft_now and index in soft_map)
            if pair_rows:                       # --pairs: edited photos in this step
                group_stats["n_pair"] = sum(1 for index in group if index >= n_prov)
            if ext_stage or ext_plan is not None:   # --ext-heads: this step's slice of the external photos (stage 1: all)
                ext_slice = group if ext_stage else ext_plan[epoch][state["pos"] // args.grad_accum]
                ext_w = ext_weight_mix if mix_now else ext_weight     # EXT_RULE_MIX in an epoch with the mix
                ext_sum, ext_tokens = 0.0, 0
                for e_index in ext_slice:
                    ce, n_positions = external_forward_backward(e_index, len(group), ext_w)
                    ext_sum += ce * n_positions
                    ext_tokens += n_positions
                group_stats["ext_ce"] = ext_sum / ext_tokens if ext_tokens else None
                group_stats["n_ext"] = len(ext_slice)
                if ext_weight_mix is not None:  # --ext-heads with --decision-mix only: the weight used in this step
                    group_stats["ext_w"] = ext_w
                state["sum_ext_ce"] = state.get("sum_ext_ce", 0.0) + ext_sum
                state["n_ext_tokens"] = state.get("n_ext_tokens", 0) + ext_tokens
                if ext_stage:                   # a stage-1 step's loss: the mean CE of its external Y/N tokens
                    group_loss = group_stats["ext_ce"]
                    state["sum_loss"] += ext_sum
                    state["n_tokens"] += ext_tokens
            if n_ext_only:                      # --ext-only-epochs only
                group_stats["stage"] = "external" if ext_stage else "provided"
            if args.decision_mix_from_epoch is not None:    # the schedule: the mix share of this step
                group_stats["mix"] = mix_now
            if none_rows is not None:           # --none-decision-weight: no-hazard provided rows of this step
                group_stats["n_none"] = sum(1 for index in provided if index in none_rows)
            grad_norm = optimizer_step()
            state["global_step"] += 1
            state["pos"] += args.grad_accum
            seconds = time.perf_counter() - tick
            step_seconds.append(seconds)
            record = {"epoch": epoch, "step": state["global_step"], "loss": group_loss,
                      "lr": scheduler.get_last_lr()[0], "seconds": seconds, "grad_norm": grad_norm}
            record.update(group_stats)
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
                if state.get("n_decision_photos"):
                    entry["decision_ce"] = state["sum_decision_ce"] / state["n_decision_photos"]
                    state.update(sum_decision_ce=0.0, n_decision_photos=0)
                if state.get("n_ext_tokens"):
                    entry["ext_ce"] = state["sum_ext_ce"] / state["n_ext_tokens"]
                    state.update(sum_ext_ce=0.0, n_ext_tokens=0)
                if args.decision_mix_from_epoch is not None:
                    entry["mix"] = mix_now
                if n_ext_only:                  # --ext-only-epochs only
                    entry["stage"] = "external" if ext_stage else "provided"
                state["history"] = [h for h in state["history"] if h["epoch"] != epoch] + [entry]
                state.update(epoch=epoch + 1, pos=0, sum_loss=0.0, n_tokens=0)
                print("epoch_complete " + json.dumps(entry), flush=True)
            if epoch_done or state["global_step"] % args.ckpt_every == 0:
                checkpoint()
            if die_after and state["global_step"] >= die_after:
                print(f"{DIE_ENV}={die_after}: 끊긴 세션을 흉내 내어 바로 종료합니다", flush=True)
                os._exit(DIE_EXIT_CODE)
            session_steps += 1
            if args.max_projected_hours is not None and session_steps == args.projection_steps:
                per_step = (time.perf_counter() - session_start) / session_steps
                projection = {"steps_measured": session_steps, "seconds_per_step": per_step, "total_steps": total_steps,
                              "projected_hours": per_step * total_steps / 3600, "limit_hours": args.max_projected_hours}
                (out / "projection.json").write_text(json.dumps(projection, indent=2) + "\n", encoding="utf-8")
                print("projection " + json.dumps(projection), flush=True)
                if projection["projected_hours"] > args.max_projected_hours:
                    checkpoint()
                    print(f"어림 학습 시간 {projection['projected_hours']:.2f}시간이 한도 {args.max_projected_hours}시간을 넘어 "
                          f"멈춥니다 (체크포인트 저장. 한도를 올리거나 --max-projected-hours 를 빼고 같은 명령으로 이어 달림)", flush=True)
                    raise SystemExit(BUDGET_EXIT_CODE)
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
