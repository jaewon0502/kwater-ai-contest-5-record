"""LoRA_text: the text-pass adapter (03_계획/다음학습_설계/학습입력_형식.md section 4). SFT first, then DPO against it.

    python -m kw.train_text --mode sft --model DIR --rows BUILD/sft.jsonl --images jpeg --out runs/text_sft
    python -m kw.train_text --mode dpo --model DIR --rows BUILD/dpo.jsonl --images jpeg --out runs/text_dpo \
        --ref-adapter runs/text_sft/epoch-3 [--init-adapter runs/text_sft/epoch-3] [--beta 0.1]
    ... --preflight [--preflight-steps 20]     # steps on the longest rows only; writes OUT/preflight.json

Rows come from tools/text_build.py (sft: sample_id, code, citation, law_text, requirement, evidence, prevention;
dpo: the same with chosen / rejected {evidence, prevention}). Every row is checked before the model is loaded:
* the chat is cls_v2_format.text_pass_messages(code, citation, law_text, requirement) with the row's photo, the answer
  cls_v2_format.text_pass_answer(evidence, prevention); a row that does not build stops the run;
* a row whose photo is in the holdout fold (--folds-file, --holdout-fold, default 0) stops the run, and so does a
  photo missing from the folds file; the system prompt file must still have cls_v2_format.TEXT_SYSTEM_SHA256.

Training (kw.train_lora's recipe and helpers): LoRA of lora_settings(model type) (r 16, alpha 32, dropout 0.05;
Qwen3.5 gets LORA_QWEN35 and enable_thinking=False), AdamW weight decay 0.01, cosine schedule with 3% warmup,
gradient clipping 1.0, gradient checkpointing, one photo per forward pass, --grad-accum rows per optimizer step
(the step's losses are divided by the group size), random.Random(seed + epoch) row order. The labels are those of
kw.train_lora.encode_training_sample: the answer and the end-of-turn tokens; the system prompt and the user text never.
The output layer is computed on the supervised positions only (same numbers as the full logits).
* sft: loss of a row = mean cross entropy of its supervised tokens (SFT_RULE).
* dpo: loss of a pair = -logsigmoid(beta * ((lp_c - ref_c) - (lp_r - ref_r))), lp = sum of the log-probabilities of
  the supervised tokens (DPO_RULE). The reference is --ref-adapter (the SFT adapter) in eval mode, computed once for
  every row before training under no_grad and kept in OUT/ref_logps.jsonl (a run that stops halfway through it
  continues there). The policy starts from --init-adapter (default: the reference adapter). steps.jsonl gets the
  loss, reward_chosen, reward_rejected, reward_margin and accuracy (margin > 0) of every step.
* defaults: sft 3 epochs at lr 1e-4 (kw.train_lora's), dpo 1 epoch at lr 5e-6.

Exact resume as kw.train_lora: OUT/ckpt/step-N every --ckpt-every steps and at each epoch end (the last --keep kept);
the same command continues from the newest complete checkpoint; a checkpoint of another configuration is refused.
The config hash covers mode, rows content, beta (dpo), lr, epochs, grad_accum, seed, pixels, images, precision, LoRA
settings, model fingerprint, system prompt sha256, format version, the init adapter and the reference adapter (dpo).
Every finished epoch leaves OUT/epoch-N with kw_train_meta.json (mode, beta, rows hash, prompt sha, format version).
--max-steps N stops after N optimizer steps without changing the schedule. Dev-only (not shipped).
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

from kw import cls_v2_format as fmt
from kw import paths
from kw import train_lora as tl
from kw.rt import vlm

MODES = ("sft", "dpo")
DEFAULTS = {"sft": {"epochs": 3, "lr": 1e-4}, "dpo": {"epochs": 1, "lr": 5e-6}}
SFT_RULE = "row loss = mean CE of the supervised tokens (answer + end of turn); a step averages its rows"
DPO_RULE = ("pair loss = -logsigmoid(beta * ((lp_c - ref_c) - (lp_r - ref_r))), lp = sum of log-probs of the supervised "
            "tokens (answer + end of turn); ref = --ref-adapter in eval mode, once before training; a step averages its pairs")
REF_FILE = "ref_logps.jsonl"
DEFAULT_FOLDS = paths.SPLITS / "folds_v1_k3_seed42.json"
Refused = tl.Refused


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_json(value):
    return _sha256_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8"))


# ----------------------------------------------------------------------------------------------
# Rows (all checks run before the model is loaded).

def load_text_rows(path, mode):
    """(items, raw rows). item: sample_id, code, messages (text_pass_messages), answers ([answer] for sft,
    [chosen, rejected] for dpo). SystemExit names the first line that does not build."""
    items, raw = [], []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            sid, code = row["sample_id"], row["code"]
            if not isinstance(sid, str) or not sid:
                raise ValueError("sample_id 가 비었습니다")
            messages = fmt.text_pass_messages(code, row["citation"], row["law_text"], row.get("requirement") or "")
            if mode == "sft":
                answers = [fmt.text_pass_answer(row["evidence"], row["prevention"])]
            else:
                answers = [fmt.text_pass_answer(row[side]["evidence"], row[side]["prevention"])
                           for side in ("chosen", "rejected")]
                if answers[0] == answers[1]:
                    raise ValueError("chosen 과 rejected 가 같습니다")
        except (ValueError, KeyError, TypeError) as exc:
            raise SystemExit(f"{path}:{number}: 학습 행이 형식에 맞지 않습니다 ({type(exc).__name__}: {exc})") from None
        raw.append(row)
        items.append({"sample_id": sid, "code": code, "messages": messages, "answers": answers})
    if not items:
        raise SystemExit(f"{path}: 학습 행이 없습니다")
    if len({json.dumps(r, ensure_ascii=False, sort_keys=True) for r in raw}) != len(raw):
        raise SystemExit(f"{path}: 똑같은 행이 두 번 있습니다")
    return items, raw


def check_holdout(items, folds_file, holdout_fold):
    """Split name; SystemExit when a row's photo is in the holdout fold or not in the folds file."""
    fold_of, n_folds = tl.load_fold_of(folds_file)
    if not 0 <= holdout_fold < n_folds:
        raise SystemExit(f"--holdout-fold 는 0..{n_folds - 1} 이어야 합니다")
    unknown = sorted({it["sample_id"] for it in items if it["sample_id"] not in fold_of})
    if unknown:
        raise SystemExit(f"fold 파일에 없는 sample_id {len(unknown)}개 (예: {unknown[0]})")
    held = sorted({it["sample_id"] for it in items if fold_of[it["sample_id"]] == holdout_fold})
    if held:
        raise SystemExit(f"홀드아웃 fold {holdout_fold} 의 사진 {len(held)}장이 학습 행에 있습니다 (예: {held[0]}). "
                         "tools/text_build.py 로 다시 만드세요")
    return f"{Path(folds_file).stem}:holdout{holdout_fold}"


def image_paths_of(items, kind):
    """Photo of each row: the provided PNG (sample_id -> image of the provided train.jsonl) or kw.evalinput's JPEG."""
    try:
        locator = tl.ImageLocator(kind)
        if kind == "png":
            provided = {}
            for line in paths.TRAIN_JSONL.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    provided[record["sample_id"]] = record["image"]
            unknown = sorted({it["sample_id"] for it in items if it["sample_id"] not in provided})
            if unknown:
                raise SystemExit(f"제공 train.jsonl 에 없는 sample_id {len(unknown)}개 (예: {unknown[0]})")
            found = [locator.path({"sample_id": it["sample_id"], "image": provided[it["sample_id"]]}) for it in items]
        else:
            found = [locator.path({"sample_id": it["sample_id"]}) for it in items]
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from None
    missing = [str(p) for p in found if not Path(p).is_file()]
    if missing:
        raise SystemExit(f"사진 {len(missing)}장이 없습니다 (예: {missing[0]})")
    return found


def check_adapter(folder, lora):
    """sha256 of the adapter weights; SystemExit unless the folder holds an adapter of this LoRA recipe."""
    folder = Path(folder)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (folder / name).is_file():
            raise SystemExit(f"{folder}: {name} 가 없습니다")
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    differs = [k for k in ("r", "lora_alpha", "target_modules") if config.get(k) != lora[k]]
    if differs:
        raise SystemExit(f"{folder}: LoRA 설정 {differs} 가 이 학습({lora['r']}, {lora['lora_alpha']})과 다릅니다")
    return _sha256_bytes((folder / "adapter_model.safetensors").read_bytes())


# ----------------------------------------------------------------------------------------------
# One sample, log-probabilities, the DPO loss.

def split_messages(messages):
    """(system prompt, user text) of a text-pass chat. RuntimeError unless it is exactly the one-photo chat that
    kw.train_lora.encode_training_sample builds (system; user = [image, text]), so its masking rule applies as is."""
    try:
        system, user_text = messages[0]["content"], messages[1]["content"][1]["text"]
    except (IndexError, KeyError, TypeError):
        raise RuntimeError("text_pass_messages 가 사진 한 장짜리 대화가 아닙니다") from None
    rebuilt = [{"role": "system", "content": system},
               {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]}]
    if rebuilt != messages:
        raise RuntimeError("text_pass_messages 가 encode_training_sample 의 대화 형식과 다릅니다")
    return system, user_text


def encode_text_sample(processor, messages, answer, image, model_type=None):
    """Processor batch of one text-pass row with labels on the answer and end-of-turn tokens only."""
    system, user_text = split_messages(messages)
    return tl.encode_training_sample(processor, system, user_text, answer, image, model_type)


def answer_logps(model, batch):
    """float32 log-probabilities of the supervised tokens of one encoded sample (position t predicts token t + 1);
    the output layer is computed on those positions only. The labels are removed from batch."""
    import torch
    labels = batch.pop("labels")
    keep = (labels[0, 1:] != -100).nonzero().squeeze(1)
    logits = model(**batch, use_cache=False, logits_to_keep=keep).logits[0]
    return -torch.nn.functional.cross_entropy(logits.float(), labels[0, keep + 1], reduction="none")


def dpo_loss(lp_chosen, lp_rejected, ref_chosen, ref_rejected, beta):
    """(loss tensor, stats) of one pair: -logsigmoid(beta * ((lp_c - ref_c) - (lp_r - ref_r)))."""
    import torch
    reward_chosen = beta * (lp_chosen - ref_chosen)
    reward_rejected = beta * (lp_rejected - ref_rejected)
    margin = reward_chosen - reward_rejected
    loss = -torch.nn.functional.logsigmoid(margin)
    margin_value = float(margin.detach())
    return loss, {"reward_chosen": float(reward_chosen.detach()), "reward_rejected": float(reward_rejected.detach()),
                  "reward_margin": margin_value, "accuracy": 1.0 if margin_value > 0 else 0.0}


def load_adapter_weights(model, folder):
    """Put the LoRA weights of an adapter folder into the PEFT model; RuntimeError unless they land exactly."""
    import torch
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    weights = load_file(str(Path(folder) / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, dict(weights))
    current = get_peft_model_state_dict(model)
    if set(current) != set(weights) or any(not torch.equal(current[k].cpu(), weights[k]) for k in weights):
        raise RuntimeError(f"{folder}: 어댑터 가중치가 그대로 올라가지 않았습니다")


def reference_logps(model, processor, items, image_paths, indices, model_type, device, cache=None, identity=None):
    """{index: (ref_chosen, ref_rejected)} of the given rows: the current weights in eval mode, under no_grad.
    With cache (a JSONL file whose first line holds identity) values written before are read back and new ones are
    appended line by line, so a session lost halfway continues where it stopped."""
    import torch
    done = {}
    if cache is not None:
        cache = Path(cache)
        lines = cache.read_text(encoding="utf-8").splitlines() if cache.is_file() else []
        if lines:
            if json.loads(lines[0]).get("config_hash") != identity:
                raise Refused(f"{cache} 는 다른 설정의 기준 로그확률입니다. 새 --out 을 쓰세요.")
            for line in lines[1:]:
                try:
                    record = json.loads(line)
                except ValueError:              # the last line of a lost session may be cut
                    break
                i = record["i"]
                if items[i]["sample_id"] != record["sample_id"] or items[i]["code"] != record["code"]:
                    raise Refused(f"{cache}: {i}번째 행이 학습 행과 다릅니다")
                done[i] = (record["ref_chosen"], record["ref_rejected"])
        header = json.dumps({"config_hash": identity}) + "\n"
        cache.write_text(header + "".join(json.dumps({"i": i, "sample_id": items[i]["sample_id"], "code": items[i]["code"],
                                                      "ref_chosen": v[0], "ref_rejected": v[1]}) + "\n"
                                          for i, v in sorted(done.items())), encoding="utf-8")
    todo = [i for i in indices if i not in done]
    if todo:
        print(f"기준 로그확률: {len(todo)}행 계산 (이미 있는 {len(indices) - len(todo)}행은 그대로)", flush=True)
    model.eval()
    with torch.no_grad():
        for count, i in enumerate(todo, 1):
            image = vlm.load_image(image_paths[i])
            values = []
            for answer in items[i]["answers"]:
                batch = encode_text_sample(processor, items[i]["messages"], answer, image, model_type).to(device)
                values.append(float(answer_logps(model, batch).sum()))
            if not all(math.isfinite(v) for v in values):
                raise RuntimeError(f"기준 로그확률이 유한하지 않습니다 ({items[i]['sample_id']})")
            done[i] = tuple(values)
            if cache is not None:
                with cache.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"i": i, "sample_id": items[i]["sample_id"], "code": items[i]["code"],
                                             "ref_chosen": values[0], "ref_rejected": values[1]}) + "\n")
            if count % 50 == 0:
                print(f"  기준 로그확률 {count}/{len(todo)}", flush=True)
    return {i: done[i] for i in indices}


# ----------------------------------------------------------------------------------------------
# Identity.

def run_identity(args, raw_rows, precision, lora, ref_hash=None, init_hash=None):
    """(config_hash, rows_hash, core): everything that changes the trajectory. Left out: --out, --max-steps,
    checkpoint cadence, --preflight*, --device, --folds-file / --holdout-fold (they only refuse rows)."""
    core = {
        "kind": "text_pass", "mode": args.mode, "format_version": fmt.FORMAT_VERSION,
        "rule": DPO_RULE if args.mode == "dpo" else SFT_RULE,
        "seed": args.seed, "epochs": args.epochs, "grad_accum": args.grad_accum, "lr": args.lr,
        "weight_decay": tl.WEIGHT_DECAY, "warmup_ratio": tl.WARMUP_RATIO, "clip_norm": tl.CLIP_NORM, "lora": lora,
        "max_pixels": args.max_pixels, "min_pixels": args.min_pixels, "images": args.images, "precision": precision,
        "model": tl.model_fingerprint(args.model), "prompt_sha256": fmt.text_system_sha256(),
        "rows_content": _sha256_json(raw_rows), "init_adapter": init_hash,
    }
    if args.mode == "dpo":
        core.update(beta=args.beta, ref_adapter=ref_hash)
    return _sha256_json(core), core["rows_content"], core


# ----------------------------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description="문장 패스 어댑터(LoRA_text) 학습: SFT, 그다음 SFT 어댑터를 기준으로 DPO")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--model", type=Path, required=True, help="기반 모델 폴더")
    p.add_argument("--rows", type=Path, required=True, help="tools/text_build.py 의 sft.jsonl 또는 dpo.jsonl")
    p.add_argument("--images", choices=("jpeg", "png"), default="jpeg", help="jpeg = kw.evalinput 이 만든 사본 (기본)")
    p.add_argument("--out", type=Path, required=True, help="실행 폴더")
    p.add_argument("--ref-adapter", type=Path, help="dpo: 기준 어댑터 (SFT 어댑터)")
    p.add_argument("--init-adapter", type=Path, help="학습을 시작할 어댑터 (dpo 기본: --ref-adapter)")
    p.add_argument("--beta", type=float, default=0.1, help="dpo 의 beta")
    p.add_argument("--epochs", type=int, help="기본 sft 3, dpo 1")
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--lr", type=float, help="기본 sft 1e-4, dpo 5e-6")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-pixels", type=int, default=vlm.MAX_PIXELS)
    p.add_argument("--min-pixels", type=int, default=vlm.MIN_PIXELS)
    p.add_argument("--folds-file", type=Path, default=DEFAULT_FOLDS)
    p.add_argument("--holdout-fold", type=int, default=0, help="이 fold 의 사진이 학습 행에 있으면 멈춘다")
    p.add_argument("--preflight", action="store_true", help="가장 긴 행으로 몇 스텝만 돌려 메모리와 시간을 잰다")
    p.add_argument("--preflight-steps", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=0, help="옵티마이저 스텝이 이만큼 되면 멈춘다 (0 = 끝까지)")
    p.add_argument("--ckpt-every", type=int, default=20)
    p.add_argument("--keep", type=int, default=2)
    p.add_argument("--resume", choices=("auto", "never"), default="auto")
    p.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    for key, value in DEFAULTS[args.mode].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if min(args.grad_accum, args.epochs, args.ckpt_every, args.keep, args.preflight_steps) < 1:
        raise SystemExit("--grad-accum, --epochs, --ckpt-every, --keep, --preflight-steps 는 1 이상이어야 합니다")
    dpo = args.mode == "dpo"
    if dpo:
        if args.ref_adapter is None:
            raise SystemExit("--mode dpo 에는 --ref-adapter (SFT 어댑터)가 필요합니다")
        if not args.beta > 0:
            raise SystemExit("--beta 는 0 보다 커야 합니다")
        if args.init_adapter is None:
            args.init_adapter = args.ref_adapter
    elif args.ref_adapter is not None:
        raise SystemExit("--ref-adapter 는 --mode dpo 에서만 씁니다")
    if fmt.text_system_sha256() != fmt.TEXT_SYSTEM_SHA256:
        raise SystemExit(f"{fmt.TEXT_SYSTEM_FILE.name} 가 고정된 sha256 과 다릅니다 (cls_v2_format.TEXT_SYSTEM_SHA256)")

    # ---- data, before the model is loaded (fail fast) ------------------------------------
    items, raw = load_text_rows(args.rows, args.mode)
    split = check_holdout(items, args.folds_file, args.holdout_fold)
    image_paths = image_paths_of(items, args.images)
    model_type = vlm.model_type_of(args.model)
    lora = tl.lora_settings(model_type)
    ref_hash = check_adapter(args.ref_adapter, lora) if dpo else None
    init_hash = check_adapter(args.init_adapter, lora) if args.init_adapter is not None else None
    orders = {epoch: tl.epoch_order(len(items), args.seed, epoch) for epoch in range(1, args.epochs + 1)}
    steps_per_epoch = math.ceil(len(items) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs

    # ---- model ------------------------------------------------------------------------------
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    tl.seed_all(args.seed)
    model, processor = vlm.load_model(args.model, None, args.min_pixels, args.max_pixels,
                                      allow_cpu=True, device=args.device)
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    precision = "bf16" if cuda else "fp32"
    if vlm.model_type_of(model) != model_type:
        raise RuntimeError("올린 모델의 model_type 이 config.json 과 다릅니다")
    config_hash, rows_hash, core = run_identity(args, raw, precision, lora, ref_hash, init_hash)
    model = get_peft_model(model, LoraConfig(**lora))
    tl.check_lora_coverage(model, model_type)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    assert trainable and all("lora_" in name and "language_model" in name for name, _param in trainable)
    n_trainable = sum(param.numel() for _name, param in trainable)
    print(f"{args.mode}: 학습 행 {len(items)}개 (분할 {split}), 전체 {total_steps}스텝, 학습 파라미터 {n_trainable:,}개, "
          f"장치 {device} {precision}", flush=True)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    def meta(epoch=None, global_step=0, train_loss=None):
        return {
            "format": 1, "kind": "text_pass", "mode": args.mode, "format_version": fmt.FORMAT_VERSION,
            "beta": args.beta if dpo else None, "rows_hash": rows_hash, "rows_file": Path(args.rows).name,
            "n_rows": len(items), "prompt_file": fmt.TEXT_SYSTEM_FILE.name, "prompt_sha256": core["prompt_sha256"],
            "prompt_version": fmt.TEXT_SYSTEM_FILE.stem.removeprefix("system_prompt_"),
            "max_pixels": args.max_pixels, "min_pixels": args.min_pixels, "images": args.images, "seed": args.seed,
            "epochs": args.epochs, "epoch": epoch, "global_step": global_step, "train_loss": train_loss, "split": split,
            "config_hash": config_hash, "model_fingerprint": core["model"], "ref_adapter": ref_hash,
            "init_adapter": init_hash,
        }

    ref = {}

    def forward_backward(index, divisor):
        """(loss, weight, stats) of one row with its gradient added; weight = supervised tokens (sft) or 1 (dpo)."""
        item = items[index]
        image = vlm.load_image(image_paths[index])
        if not dpo:
            batch = encode_text_sample(processor, item["messages"], item["answers"][0], image, model_type).to(device)
            logps = answer_logps(model, batch)
            loss, weight, stats = -logps.mean(), int(logps.numel()), {}
        else:
            sums = []
            for answer in item["answers"]:
                batch = encode_text_sample(processor, item["messages"], answer, image, model_type).to(device)
                sums.append(answer_logps(model, batch).sum())
            loss, stats = dpo_loss(sums[0], sums[1], ref[index][0], ref[index][1], args.beta)
            weight = 1
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"non-finite loss ({item['sample_id']} {item['code']})")
        (loss / divisor).backward()
        return float(loss.detach()), weight, stats

    def optimizer_step():
        grad_norm = torch.nn.utils.clip_grad_norm_([param for _name, param in trainable], tl.CLIP_NORM)
        if not bool(torch.isfinite(grad_norm)):
            raise RuntimeError("non-finite gradient norm")
        optim.step()
        scheduler.step()
        if cuda:
            torch.cuda.synchronize()
        return float(grad_norm)

    def run_group(group):
        """Loss and stat means of one optimizer step's rows (gradients accumulated, step not taken)."""
        optim.zero_grad(set_to_none=True)
        loss_sum, weight_sum, stat_means, group_loss = 0.0, 0, {}, 0.0
        for index in group:
            loss, weight, stats = forward_backward(index, len(group))
            loss_sum += loss * weight
            weight_sum += weight
            group_loss += loss / len(group)
            for key, value in stats.items():
                stat_means[key] = stat_means.get(key, 0.0) + value / len(group)
        return group_loss, loss_sum, weight_sum, stat_means

    def build_optimizer():
        opt = torch.optim.AdamW([param for _name, param in trainable], lr=args.lr, weight_decay=tl.WEIGHT_DECAY)
        return opt, get_cosine_schedule_with_warmup(opt, math.ceil(total_steps * tl.WARMUP_RATIO), total_steps)

    def init_policy():
        if args.init_adapter is not None:
            load_adapter_weights(model, args.init_adapter)
            print(f"시작 어댑터: {args.init_adapter} ({init_hash[:12]})", flush=True)

    # ---- preflight ----------------------------------------------------------------------------
    if args.preflight:
        ip = processor.image_processor
        rule = vlm.resize_rule(ip)

        def length(index):
            rows_, cols = vlm.grid_for_size(*vlm.image_size(image_paths[index]), ip.patch_size, ip.merge_size,
                                            args.min_pixels, args.max_pixels, rule)
            user = len(processor.tokenizer(split_messages(items[index]["messages"])[1])["input_ids"])
            return sum(rows_ * cols + user + len(processor.tokenizer(a)["input_ids"]) for a in items[index]["answers"])

        ranked = sorted(range(len(items)), key=lambda i: (-length(i), i))
        picked = [ranked[j % len(ranked)] for j in range(args.grad_accum * args.preflight_steps)]
        ref_seconds = None
        if dpo:
            tick = time.perf_counter()
            load_adapter_weights(model, args.ref_adapter)
            ref.update(reference_logps(model, processor, items, image_paths, sorted(set(picked)), model_type, device))
            ref_seconds = time.perf_counter() - tick
        init_policy()
        optim, scheduler = build_optimizer()
        model.train()
        step_seconds, records = [], []
        for start in range(0, len(picked), args.grad_accum):
            tick = time.perf_counter()
            group_loss, _sum, _weight, stats = run_group(picked[start:start + args.grad_accum])
            grads = [param.grad for _name, param in trainable if param.grad is not None]
            if not grads or not any(bool((g != 0).any()) for g in grads):
                raise RuntimeError("LoRA gradients missing")
            grad_norm = optimizer_step()
            step_seconds.append(time.perf_counter() - tick)
            records.append(dict({"step": len(step_seconds), "loss": group_loss, "seconds": step_seconds[-1],
                                 "grad_norm": grad_norm}, **stats))
            print("preflight " + json.dumps(records[-1]), flush=True)
        memory = tl.peak_memory_gib(cuda)
        timing = tl.timing_report(step_seconds, total_steps, total_steps)
        report = {"mode": "preflight", "train_mode": args.mode, "steps": records,
                  "sec_per_step": timing["sec_per_step_mean"], "peak_memory_gib": memory, "timing": timing,
                  "reference_seconds": ref_seconds, "rows_used": len(set(picked)),
                  "samples": [[items[i]["sample_id"], items[i]["code"]] for i in sorted(set(picked))],
                  "longest_tokens": length(ranked[0]), "trainable_parameters": n_trainable,
                  "config_hash": config_hash, "beta": args.beta if dpo else None}
        (out / "preflight.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("preflight: 가장 긴 행 기준이라 스텝당 시간은 평균보다 길게 나옵니다(상한으로 보세요).", flush=True)
        tl.print_timing(timing, memory)
        return 0

    # ---- finished already? --------------------------------------------------------------------
    summary_path, ckpt_dir, steps_path = out / "training_summary.json", out / "ckpt", out / "steps.jsonl"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("config_hash") != config_hash or summary.get("rows_hash") != rows_hash:
            raise Refused(f"{out} 에는 다른 설정으로 끝난 학습이 있습니다. 새 --out 을 쓰세요.")
        print(f"이미 끝난 학습입니다: {summary['optimizer_steps']}스텝, 어댑터 {summary['adapters']}", flush=True)
        return 0

    # ---- checkpoints of this configuration only ---------------------------------------------
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tl.clean_partials(ckpt_dir)
    tl.clean_partials(out)
    candidates = []
    for _step, folder in reversed(tl.complete_checkpoints(ckpt_dir)):
        try:
            saved = json.loads((folder / "state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"체크포인트 {folder} 를 읽지 못해 건너뜁니다 ({type(exc).__name__}: {exc})", flush=True)
            continue
        if saved.get("config_hash") != config_hash or saved.get("rows_hash") != rows_hash:
            raise Refused(f"체크포인트 {folder} 는 다른 설정이나 다른 학습 행으로 만든 것입니다 "
                          f"(config {str(saved.get('config_hash'))[:12]} != {config_hash[:12]}). 새 --out 을 쓰세요.")
        candidates.append(folder)
    if args.resume == "never" and (candidates or steps_path.exists() or (out / REF_FILE).exists()):
        raise Refused(f"{out} 에 이전 실행의 흔적이 있습니다. --resume auto 로 잇거나 새 --out 을 쓰세요.")

    # ---- reference (dpo), then the policy's starting weights -------------------------------
    if dpo:
        load_adapter_weights(model, args.ref_adapter)
        tick = time.perf_counter()
        ref.update(reference_logps(model, processor, items, image_paths, list(range(len(items))), model_type, device,
                                   cache=out / REF_FILE, identity=config_hash))
        print(f"기준 로그확률 {len(ref)}행 준비 ({time.perf_counter() - tick:.1f}초, 기준 어댑터 {ref_hash[:12]})",
              flush=True)
    init_policy()
    optim, scheduler = build_optimizer()

    # ---- resume -------------------------------------------------------------------------------
    state = {"epoch": 1, "pos": 0, "global_step": 0, "sum_loss": 0.0, "sum_weight": 0, "sum_stats": {}, "n_stats": 0,
             "history": [], "training_seconds": 0.0, "n_resumes": 0, "config_hash": config_hash, "rows_hash": rows_hash}
    resumed_from = None
    for folder in candidates:
        try:
            state = tl.load_checkpoint(folder, model, optim, scheduler, device, cuda)
        except Exception as exc:
            print(f"체크포인트 {folder} 를 올리지 못해 건너뜁니다 ({type(exc).__name__}: {exc})", flush=True)
            continue
        state["n_resumes"] = int(state.get("n_resumes", 0)) + 1
        resumed_from = folder
        break
    if candidates and resumed_from is None:
        raise Refused("체크포인트가 있지만 하나도 올리지 못했습니다. 폴더를 확인하세요.")
    kept = []
    if steps_path.exists():                 # drop the log lines of steps that will be run again
        kept = [line for line in steps_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and json.loads(line)["step"] <= state["global_step"]]
    steps_path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    if resumed_from is not None:
        print(f"이어 달리기: {resumed_from.name} 에서 시작 (에폭 {state['epoch']}, 위치 {state['pos']}, "
              f"이어 달린 횟수 {state['n_resumes']})", flush=True)
    else:
        print("처음부터 학습합니다", flush=True)

    # ---- training loop ------------------------------------------------------------------------
    die_after = int(os.environ.get(tl.DIE_ENV, "0") or 0)
    step_seconds, stopped_early = [], False
    session_start, base_seconds = time.perf_counter(), float(state["training_seconds"])

    def checkpoint():
        state["training_seconds"] = base_seconds + (time.perf_counter() - session_start)
        tl.save_checkpoint(ckpt_dir, model, optim, scheduler, state, meta(state["epoch"], state["global_step"]), cuda)
        try:
            tl.prune(ckpt_dir, None, args.keep)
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
            group_loss, loss_sum, weight_sum, stats = run_group(order[state["pos"]:state["pos"] + args.grad_accum])
            grad_norm = optimizer_step()
            state["global_step"] += 1
            state["pos"] += args.grad_accum
            state["sum_loss"] += loss_sum
            state["sum_weight"] += weight_sum
            if stats:
                state["sum_stats"] = {k: state["sum_stats"].get(k, 0.0) + v for k, v in stats.items()}
                state["n_stats"] += 1
            seconds = time.perf_counter() - tick
            step_seconds.append(seconds)
            record = dict({"epoch": epoch, "step": state["global_step"], "loss": group_loss,
                           "lr": scheduler.get_last_lr()[0], "seconds": seconds, "grad_norm": grad_norm}, **stats)
            with steps_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print("train " + json.dumps(record), flush=True)
            epoch_done = state["pos"] >= len(order)
            if epoch_done:
                optim.zero_grad(set_to_none=True)
                train_loss = state["sum_loss"] / max(1, state["sum_weight"])
                tl.save_adapter(model, out / f"epoch-{epoch}", meta(epoch, state["global_step"], train_loss))
                entry = {"epoch": epoch, "train_loss": train_loss, "global_step": state["global_step"]}
                entry.update({k: v / state["n_stats"] for k, v in state["sum_stats"].items()} if state["n_stats"] else {})
                state["history"] = [h for h in state["history"] if h["epoch"] != epoch] + [entry]
                state.update(epoch=epoch + 1, pos=0, sum_loss=0.0, sum_weight=0, sum_stats={}, n_stats=0)
                print("epoch_complete " + json.dumps(entry), flush=True)
            if epoch_done or state["global_step"] % args.ckpt_every == 0:
                checkpoint()
            if die_after and state["global_step"] >= die_after:
                print(f"{tl.DIE_ENV}={die_after}: 끊긴 세션을 흉내 내어 바로 종료합니다", flush=True)
                os._exit(tl.DIE_EXIT_CODE)
            if epoch_done:
                break

    memory = tl.peak_memory_gib(cuda)
    timing = tl.timing_report(step_seconds, total_steps, total_steps)
    if timing:
        (out / "timing.json").write_text(json.dumps({"timing": timing, "peak_memory_gib": memory}, indent=2) + "\n",
                                         encoding="utf-8")
    tl.print_timing(timing, memory)
    if stopped_early:
        checkpoint()
        print(f"--max-steps {args.max_steps} 에서 멈췄습니다. 같은 명령에서 --max-steps 를 빼고 다시 실행하면 "
              f"{state['global_step']}스텝부터 이어집니다.", flush=True)
        return 0

    # ---- done ---------------------------------------------------------------------------------
    training_seconds = base_seconds + (time.perf_counter() - session_start)
    adapters = [f"epoch-{h['epoch']}" for h in sorted(state["history"], key=lambda h: h["epoch"])]
    summary = {
        "config_hash": config_hash, "rows_hash": rows_hash, "mode": args.mode, "split": split, "n_rows": len(items),
        "optimizer_steps": state["global_step"], "history": state["history"], "adapters": adapters,
        "training_seconds": training_seconds, "n_resumes": state["n_resumes"], "trainable_parameters": n_trainable,
        "peak_memory_gib_last_session": memory, "timing_last_session": timing, "core": core,
        "hyperparameters": {k: (str(v) if isinstance(v, Path) else v) for k, v in sorted(vars(args).items())},
        "wall_seconds_last_session": time.perf_counter() - started,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("TRAIN_COMPLETE " + json.dumps({"mode": args.mode, "steps": state["global_step"], "adapters": adapters,
                                          "seconds": round(training_seconds, 1), "resumes": state["n_resumes"]}),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
