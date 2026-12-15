"""실험 C (Q14), options 2 and 3: frozen backbone + patch-query head, and head first then light fine-tuning.

    # Colab L4, bf16 (data and weights in place, see docs/실험C_분류전용.md):
    python -m kw.expc.train_cls --encoder siglip2-so400m-512 --mode lpft --device cuda --dtype bfloat16
    python -m kw.expc.train_cls --encoder siglip2-so400m-512 --mode head --device cuda --dtype bfloat16
    # CPU smoke tests (12 photos, tiny settings, written to data/expc/runs/smoke_*):
    python -m kw.expc.train_cls --encoder siglip2-so400m-512 --mode lpft --smoke
    python -m kw.expc.train_cls --encoder convnextv2-large-512 --mode lpft --smoke --random-init-tiny

Dev-only (not shipped). Out-of-fold on the shared 3-fold split, exactly like 실험 A and B: for each fold k the
head (and the fine-tuned layers) are trained on the photos of the other two folds only and then predict the
photos of fold k. The output has the format of kw.expa OOF files (prob, fold, pred_nested, image_ids,
sample_ids, codes), so `python -m kw.expc.judge --oof NAME=<out>/oof.npz` scores it under gate A.

What one run does
  1. one frozen forward pass over the photos with the encoder's own image processor (stretched square, no
     crop, the preprocessing of kw.expa.embed), keeping the patch tokens (fp16) and the pooled output; the
     pooled output is checked against the kw.expa.embed cache when that cache exists;
  2. per outer fold, stage 1 (option 2): the patch-query head (kw.expc.heads.PatchQueryHead) on the frozen
     tokens; the number of epochs is chosen by grouped inner 3-fold CV inside the training folds (mean AP);
  3. --mode lpft, per outer fold, stage 2 (option 3, LP-FT): starting from that head, LoRA (r 8, alpha 16) on
     q/k/v/out of the top 8 SigLIP blocks, or the last 3 ConvNeXt V2 blocks unfrozen with layer-wise learning
     rate decay; fixed epochs on augmented photos (random resized crop, scale 0.85-1, horizontal flip); then
     the backbone is restored before the next fold (LoRA unloaded / weights put back).
  A lpft run writes both results: oof_head.npz (after stage 1) and oof.npz (after stage 2).
Nothing here reads a Public score or a held-out fold during training. Thresholds are not chosen here; the
nested thresholds of the judge decide (pred_nested in the file is the same rule, for a quick look).
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np

from kw.expa import embed, probe
from kw.expa import run as expa
from kw.paths import DATA
from kw.rt.codes import MAJOR_CODES

RUNS = DATA / "expc" / "runs"
SHORT = {"siglip2-so400m-512": "S512", "convnextv2-large-512": "CNX512", "convnextv2-large-384": "CNX384"}
HEAD_EPOCH_GRID = (5, 10, 20, 30, 40)


def log(msg, handle=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, file=sys.stderr, flush=True)
    if handle:
        handle.write(line + "\n")
        handle.flush()


# ----------------------------------------------------------------------------- photos

def choose_rows(ds, limit):
    """All rows, or `limit` rows spread evenly over the 3 folds (first rows of each fold in idmap order)."""
    fold = ds.folds["k3"]
    if not limit:
        return np.arange(len(fold))
    per = max(1, limit // 3)
    return np.sort(np.concatenate([np.flatnonzero(fold == k)[:per] for k in sorted(set(fold.tolist()))]))


def make_processor(spec, random_tiny):
    from transformers import ConvNextImageProcessor, SiglipImageProcessor
    side = spec.preproc["size"][0]
    if spec.kind == "siglip_fix":
        if random_tiny:
            return SiglipImageProcessor(size={"height": side, "width": side})
        return SiglipImageProcessor.from_pretrained(spec.weights_dir, local_files_only=True)
    if random_tiny:
        return ConvNextImageProcessor(size={"shortest_edge": side})
    return ConvNextImageProcessor.from_pretrained(spec.weights_dir, local_files_only=True, size={"shortest_edge": side})


def preload_uint8(paths, side):
    """Photos stretched to a (side x side) square, uint8 CHW tensors: the source of the training crops."""
    import torch
    from PIL import Image
    out = []
    for path in paths:
        image = embed.load_image(path).resize((side, side), Image.BICUBIC)
        out.append(torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1).contiguous())
    return out


def augment(batch_u8, size, mean, std, rng, scale=(0.85, 1.0), ratio=(3 / 4, 4 / 3)):
    """Random resized crop (area scale, log-uniform aspect) + horizontal flip, then normalise. CPU tensors."""
    import torch
    import torch.nn.functional as F
    out = []
    for img in batch_u8:
        _, h, w = img.shape
        area = h * w * rng.uniform(*scale)
        aspect = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        cw = min(w, int(round(math.sqrt(area * aspect))))
        ch = min(h, int(round(math.sqrt(area / aspect))))
        x0, y0 = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1)
        crop = img[:, y0:y0 + ch, x0:x0 + cw].float().unsqueeze(0) / 255.0
        crop = F.interpolate(crop, size=(size, size), mode="bilinear", antialias=True, align_corners=False)[0]
        if rng.random() < 0.5:
            crop = crop.flip(-1)
        out.append(crop)
    x = torch.stack(out)
    m = torch.tensor(mean).view(1, 3, 1, 1)
    s = torch.tensor(std).view(1, 3, 1, 1)
    return (x - m) / s


# ----------------------------------------------------------------------------- frozen pass

def frozen_pass(backbone, processor, paths, device, dtype, batch, cache_device, logf):
    """Patch tokens (list per token set of (n, N, D) fp16 tensors on cache_device) and pooled (n, D) float32."""
    import torch
    token_sets, pooled = None, []
    started = time.time()
    for start in range(0, len(paths), batch):
        images = [embed.load_image(p) for p in paths[start:start + batch]]
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device, dtype)
        with torch.inference_mode():
            tokens, pool = backbone(pixels)
        if token_sets is None:
            token_sets = [[] for _ in tokens]
        for i, t in enumerate(tokens):
            token_sets[i].append(t.to(torch.float16).to(cache_device))
        pooled.append(pool.float().cpu())
        if device == "mps":
            torch.mps.empty_cache()
        done = start + len(images)
        if done % (batch * 20) == 0 or done == len(paths):
            log(f"frozen pass {done}/{len(paths)}  {time.time() - started:.0f}s", logf)
    return [torch.cat(t) for t in token_sets], torch.cat(pooled).numpy(), time.time() - started


def check_pooled(spec, pooled, rows, ds, logf):
    """Compare the backbone's pooled output with the kw.expa.embed cache of the same photos."""
    feature = {"siglip_fix": "pooled", "convnextv2": "gap4"}[spec.kind]
    try:
        ids, _, cached = embed.load_cached(spec.name, feature, "val")
    except FileNotFoundError:
        return {"checked": False, "why": "no kw.expa.embed cache"}
    index = {i: k for k, i in enumerate(ids)}
    ref = cached[[index[ds.image_ids[r]] for r in rows]]
    cos = embed.row_cosine(ref.astype(np.float64), pooled.astype(np.float64))
    out = {"checked": True, "n": int(len(rows)), "cosine_min": round(float(cos.min()), 6),
           "abs_gap_max": round(float(np.abs(ref - pooled).max()), 6)}
    log(f"pooled vs kw.expa.embed cache: {out}", logf)
    return out


# ----------------------------------------------------------------------------- stage 1: head on frozen tokens

def pos_weight(y, how):
    n_pos = y.sum(0).clip(min=1)
    if how == "none":
        return np.ones(y.shape[1])
    return np.sqrt((len(y) - n_pos) / n_pos)


def train_head(tokens, y, train, args, device, seed, record_at=(), score_rows=None):
    """Head on cached tokens of rows `train`. Warm-up for one epoch, then a constant learning rate, so the
    snapshot after E epochs is what an E-epoch run gives. Returns (head, {epoch: probs of score_rows})."""
    import torch
    from kw.expc.heads import PatchQueryHead
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = PatchQueryHead([t.shape[-1] for t in tokens], n_codes=y.shape[1], d_model=args.d_model,
                          n_heads=args.n_heads, dropout=args.dropout, prior=y[train].mean(0)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr_head, weight_decay=args.wd)
    pw = torch.tensor(pos_weight(y[train], args.pos_weight), dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    target = torch.tensor(y, dtype=torch.float32)
    steps_per_epoch = math.ceil(len(train) / args.head_batch)
    epochs = max([e for e in (args.head_epochs,) if e] + list(record_at))
    snapshots, step = {}, 0
    for epoch in range(1, epochs + 1):
        head.train()
        order = rng.permutation(train)
        for start in range(0, len(order), args.head_batch):
            idx = torch.as_tensor(order[start:start + args.head_batch])
            for g in opt.param_groups:
                g["lr"] = args.lr_head * min(1.0, (step + 1) / steps_per_epoch)
            batch = [t[idx].to(device).float() for t in tokens]
            loss = loss_fn(head(batch), target[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            step += 1
        if epoch in record_at and score_rows is not None:
            snapshots[epoch] = predict_head(head, tokens, score_rows, device, args.head_batch)
    return head, snapshots


def predict_head(head, tokens, rows, device, batch):
    import torch
    head.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch):
            idx = torch.as_tensor(np.asarray(rows[start:start + batch]))
            out.append(torch.sigmoid(head([t[idx].to(device).float() for t in tokens]).float()).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def inner_folds(y, groups, seed, n_splits=3):
    """Grouped inner folds, stratified on each photo's rarest code (kw.expa.run.alt_folds' labelling)."""
    from sklearn.model_selection import StratifiedGroupKFold
    label = np.full(len(y), y.shape[1])
    for j in np.argsort(y.sum(0), kind="stable")[::-1]:
        label[y[:, j]] = j
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), label, groups))


def mean_ap(y, prob):
    from sklearn.metrics import average_precision_score
    values = [average_precision_score(y[:, j], prob[:, j]) for j in range(y.shape[1]) if y[:, j].any()]
    return float(np.mean(values)) if values else float("nan")


def choose_head_epochs(tokens, y, groups, train, args, device, seed, logf):
    grid = tuple(args.head_epoch_grid)
    pooled = {e: np.full((len(train), y.shape[1]), np.nan) for e in grid}
    for i, (tr, he) in enumerate(inner_folds(y[train], groups[train], seed)):
        _, snaps = train_head(tokens, y, train[tr], args, device, seed + 17 * (i + 1), record_at=grid,
                              score_rows=train[he])
        for e in grid:
            pooled[e][he] = snaps[e]
    scores = {e: round(mean_ap(y[train], pooled[e]), 4) for e in grid}
    best = max(grid, key=lambda e: (scores[e], -e))           # ties: fewer epochs
    log(f"  inner mean AP by head epochs {scores} -> {best}", logf)
    return best, scores


# ----------------------------------------------------------------------------- stage 2: light fine-tuning

def attach_finetune(backbone, args):
    """Make the light fine-tune trainable. Returns (param groups without the head, undo())."""
    import torch
    if backbone.kind == "siglip":
        from peft import LoraConfig, get_peft_model
        from kw.expc.heads import lora_target_regex
        cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
                         target_modules=lora_target_regex(backbone.n_layers, args.lora_top))
        peft_model = get_peft_model(backbone.model, cfg)            # replaces the target layers in place
        params = [p for p in backbone.model.parameters() if p.requires_grad]
        if args.grad_ckpt:
            backbone.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        def undo():
            backbone.model = peft_model.unload()                    # LoRA removed, base weights untouched
            if hasattr(backbone.model, "peft_config"):              # or the next fold's get_peft_model sees it
                del backbone.model.peft_config
            if args.grad_ckpt:
                backbone.model.gradient_checkpointing_disable()
            for p in backbone.model.parameters():
                p.requires_grad_(False)
        return [{"params": params, "lr": args.lr_ft, "weight_decay": 0.0}], undo
    chosen = backbone.finetune_parameters(args.ft_top)
    saved = {id(p): p.detach().clone() for _, p, _ in chosen}
    groups = {}
    for _, p, depth in chosen:
        p.requires_grad_(True)
        groups.setdefault(depth, []).append(p)
    param_groups = [{"params": ps, "lr": args.lr_ft * args.layer_decay ** d, "weight_decay": args.wd}
                    for d, ps in sorted(groups.items())]

    def undo():
        with torch.no_grad():
            for _, p, _ in chosen:
                p.copy_(saved[id(p)])
                p.requires_grad_(False)
    return param_groups, undo


def finetune(backbone, head, images_u8, y, train, args, device, dtype, seed, mean, std, size, logf):
    import torch
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    backbone_groups, undo = attach_finetune(backbone, args)
    n_backbone = sum(p.numel() for g in backbone_groups for p in g["params"])
    head.train()
    opt = torch.optim.AdamW(backbone_groups + [{"params": head.parameters(), "lr": args.lr_ft_head,
                                                "weight_decay": args.wd}])
    base_lr = [g["lr"] for g in opt.param_groups]
    pw = torch.tensor(pos_weight(y[train], args.pos_weight), dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    target = torch.tensor(y, dtype=torch.float32)
    steps = args.ft_epochs * math.ceil(len(train) / args.batch)
    warmup = max(1, steps // 10)
    use_autocast = device.startswith("cuda") and dtype != torch.float32
    step, losses = 0, []
    from kw.expc.heads import cosine_lr
    for epoch in range(1, args.ft_epochs + 1):
        backbone.train()
        order = rng.permutation(train)
        epoch_loss = []
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            factor = cosine_lr(step, steps, warmup)
            for g, lr in zip(opt.param_groups, base_lr):
                g["lr"] = lr * factor
            x = augment([images_u8[i] for i in idx], size, mean, std, rng).to(device, dtype)
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_autocast):
                tokens, _ = backbone(x)
                logits = head([t.float() for t in tokens])
            loss = loss_fn(logits.float(), target[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            opt.step()
            epoch_loss.append(float(loss.detach()))
            step += 1
        losses.append(round(float(np.mean(epoch_loss)), 4))
        log(f"  fine-tune epoch {epoch}/{args.ft_epochs} loss {losses[-1]}", logf)
    backbone.eval()
    head.eval()
    return undo, {"trainable_backbone_params": int(n_backbone), "losses": losses}


def predict_images(backbone, head, processor, paths, device, dtype, batch):
    import torch
    out = []
    use_autocast = device.startswith("cuda") and dtype != torch.float32
    with torch.inference_mode():
        for start in range(0, len(paths), batch):
            pixels = processor(images=[embed.load_image(p) for p in paths[start:start + batch]],
                               return_tensors="pt")["pixel_values"].to(device, dtype)
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_autocast):
                tokens, _ = backbone(pixels)
                logits = head([t.float() for t in tokens])
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
            if device == "mps":
                torch.mps.empty_cache()
    return np.concatenate(out).astype(np.float64)


# ----------------------------------------------------------------------------- outputs

def save_oof(path, ds, rows, prob):
    fold = ds.folds["k3"][rows]
    y = ds.y[rows]
    if len(set(fold.tolist())) > 1 and y.any(0).all():
        pred = probe.decide(prob, probe.per_row_thresholds(probe.nested_thresholds(prob, y, fold), fold))
    else:
        pred = np.zeros_like(y)
    np.savez(path, prob=prob, fold=fold, pred_nested=pred, image_ids=np.array([ds.image_ids[r] for r in rows]),
             sample_ids=np.array([ds.sample_ids[r] for r in rows]), codes=np.array(MAJOR_CODES))
    if len(rows) == len(ds.image_ids):
        core = ds.core
        return {"major8_all": expa.quick(ds, pred)["major8_score"], "major8_core": expa.quick(ds, pred, core)["major8_score"],
                "per_code_f1": expa.quick(ds, pred)["f1"]}
    return {"note": "subset run: scores not meaningful"}


def peak_mem_gib(device):
    import torch
    if device.startswith("cuda"):
        return round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    if device == "mps":
        return round(torch.mps.driver_allocated_memory() / 2 ** 30, 2)
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20), 2)


# ----------------------------------------------------------------------------- main

def parse(argv=None):
    p = argparse.ArgumentParser(prog="python -m kw.expc.train_cls", description=__doc__.splitlines()[0])
    p.add_argument("--encoder", default="siglip2-so400m-512",
                   choices=sorted(n for n, s in embed.SPECS.items() if s.kind in ("siglip_fix", "convnextv2")))
    p.add_argument("--mode", choices=("head", "lpft"), default="lpft")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    p.add_argument("--name", default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="이 수만큼의 사진만 (fold마다 고르게). 점수는 의미 없음")
    p.add_argument("--smoke", action="store_true", help="CPU, 사진 12장, 아주 작은 설정")
    p.add_argument("--random-init-tiny", action="store_true", help="가중치 없이 아주 작은 무작위 모델 (스모크 전용)")
    p.add_argument("--allow-blocked", action="store_true", help="라이선스로 막힌 가중치를 실제로 쓴다 (본인 결정 뒤에만)")
    p.add_argument("--eval-batch", type=int, default=None)
    p.add_argument("--cache-device", default=None, help="고정 토큰을 둘 곳 (기본: cuda면 cuda, 아니면 cpu)")
    p.add_argument("--token-cache", type=Path, default=None, help="고정 토큰을 저장하거나 읽을 .npz (fp16)")
    p.add_argument("--no-log", action="store_true", help="실험 기록을 남기지 않는다")
    p.add_argument("--log-file", type=Path, default=None, help="실험 기록 파일 (기본 experiments/log.jsonl)")
    p.add_argument("--units-before", type=float, default=None, help="Colab: 시작할 때의 단위 잔액 (리소스 창에서 읽은 값)")
    p.add_argument("--units-after", type=float, default=None,
                   help="Colab: 끝난 뒤의 단위 잔액. 보통은 끝난 실행에 --record-only 로 덧붙인다")
    p.add_argument("--runtime-version", default=None, help="Colab: 고른 런타임 버전 (예: 2026.07)")
    p.add_argument("--record-only", action="store_true",
                   help="학습하지 않고, --out 의 끝난 실행에 단위 잔액(전·후)과 런타임 버전만 덧붙여 기록한다")
    # head
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--head-batch", type=int, default=32)
    p.add_argument("--head-epochs", type=int, default=None, help="고정 에폭. 주지 않으면 내부 CV로 고른다")
    p.add_argument("--head-epoch-grid", type=int, nargs="+", default=list(HEAD_EPOCH_GRID))
    p.add_argument("--pos-weight", choices=("sqrt", "none"), default="sqrt")
    # fine-tune
    p.add_argument("--ft-epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr-ft", type=float, default=1e-4, help="LoRA(SigLIP) 또는 마지막 블록(ConvNeXt) 학습률")
    p.add_argument("--lr-ft-head", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-top", type=int, default=8)
    p.add_argument("--ft-top", type=int, default=3, help="ConvNeXt: 끝에서부터 풀 블록 수")
    p.add_argument("--layer-decay", type=float, default=0.8)
    p.add_argument("--grad-ckpt", action="store_true")
    args = p.parse_args(argv)
    if args.record_only and args.out is None:
        p.error("--record-only 에는 끝난 실행의 --out 이 필요합니다")
    if args.smoke:
        args.device = args.device or "cpu"
        args.limit = args.limit or 12
        args.head_epochs = args.head_epochs or 1
        args.ft_epochs, args.batch, args.head_batch = 1, 2, 4
        args.lora_top, args.ft_top = 1, 1
        args.d_model, args.n_heads = 64, 4
    return args


def colab_record(args, previous=None):
    """GPU run bookkeeping the plan asks for: runtime version and unit balance before and after (read by a
    person in the Colab resources panel; no script can read it). Values given now win over stored ones."""
    old = previous or {}
    rec = {key: (getattr(args, key) if getattr(args, key) is not None else old.get(key))
           for key in ("runtime_version", "units_before", "units_after")}
    rec["units_used"] = (None if rec["units_before"] is None or rec["units_after"] is None
                         else round(rec["units_before"] - rec["units_after"], 3))
    rec["missing"] = [key for key in ("runtime_version", "units_before", "units_after") if rec[key] is None]
    return rec


def record_only(args):
    """Add the runtime version and unit balances to a finished run (summary.json and one log line)."""
    path = args.out / "summary.json"
    if not path.is_file():
        raise SystemExit(f"{path} 가 없습니다: 끝난 실행의 --out 을 주세요")
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["colab"] = colab_record(args, summary.get("colab"))
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    from kw import explog
    c = summary["colab"]
    explog.append(experiment="expC_train_units", seed=summary["args"]["seed"], split="k3",
                  duration_sec=summary.get("total_sec"), compute_units=c["units_used"],
                  config={"name": summary["name"], "out": str(args.out), "gpu": summary.get("gpu")},
                  scores={"headline": None if c["units_used"] is None else f"units {c['units_used']}"},
                  path=args.log_file, units_before=c["units_before"], units_after=c["units_after"],
                  runtime_version=c["runtime_version"], notes="실험 C (Q14): 끝난 실행에 단위 잔액·런타임 버전 덧붙임")
    log(f"{args.out}: runtime {c['runtime_version']}, units {c['units_before']} -> {c['units_after']} "
        f"(used {c['units_used']})" + (f"; 아직 없음: {', '.join(c['missing'])}" if c["missing"] else ""))
    return 0


def main(argv=None):
    args = parse(argv)
    if args.record_only:
        return record_only(args)
    import torch
    spec = embed.SPECS[args.encoder]
    if spec.blocked and not args.random_init_tiny and not args.allow_blocked:
        raise SystemExit(f"{spec.name}: blocked. {spec.blocked}")
    device = args.device or embed.pick_device(None, spec)
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    cache_device = args.cache_device or ("cuda" if device.startswith("cuda") else "cpu")
    name = args.name or (("smoke_" if args.smoke else "") + f"{SHORT[spec.name]}_{args.mode}"
                         + ("_tiny" if args.random_init_tiny else ""))
    out = args.out or RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a", encoding="utf-8")
    started = time.time()
    log(f"start {name}: encoder {spec.key} mode {args.mode} device {device} dtype {args.dtype}", logf)

    ds = expa.load_dataset()
    items = embed.val_items()
    if [i for i, _, _ in items] != ds.image_ids:
        raise ValueError("data/val photos are not in idmap order")
    rows = choose_rows(ds, args.limit)
    paths = [items[r][2] for r in rows]
    y, groups, fold = ds.y[rows], ds.groups[rows], ds.folds["k3"][rows]

    from kw.expc import heads
    torch.manual_seed(args.seed)
    backbone = heads.build_backbone(spec, args.random_init_tiny).to(device=device, dtype=dtype).eval()
    for prm in backbone.parameters():
        prm.requires_grad_(False)
    processor = make_processor(spec, args.random_init_tiny)
    size = spec.preproc["size"][0]
    mean, std = heads.pixel_stats(spec)
    eval_batch = args.eval_batch or (16 if device.startswith("cuda") else 4)
    summary = {"name": name, "encoder": spec.key, "hf_name": spec.hf_name, "revision": spec.revision,
               "licence": spec.license, "mode": args.mode, "device": device, "dtype": args.dtype,
               "random_init_tiny": bool(args.random_init_tiny), "n_photos": int(len(rows)),
               "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
               "torch": torch.__version__, "cuda": torch.version.cuda, "colab": colab_record(args), "folds": {}}
    if device.startswith("cuda"):
        summary["gpu"] = torch.cuda.get_device_name(0)
        summary["gpu_mem_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
        if summary["colab"]["missing"]:
            log("Colab 기록에 아직 없음: " + ", ".join(summary["colab"]["missing"])
                + " (끝난 뒤 --record-only --out ... 로 덧붙인다)", logf)

    # 1. frozen pass
    tokens = None
    if args.token_cache and args.token_cache.is_file():
        z = np.load(args.token_cache, allow_pickle=False)
        if [str(i) for i in z["image_ids"]] == [ds.image_ids[r] for r in rows] and str(z["encoder"]) == spec.key:
            tokens = [torch.from_numpy(z[f"tokens{i}"]).to(cache_device) for i in range(int(z["n_sets"]))]
            pooled, frozen_sec = z["pooled"], 0.0
            log(f"frozen tokens read from {args.token_cache}", logf)
    if tokens is None:
        tokens, pooled, frozen_sec = frozen_pass(backbone, processor, paths, device, dtype, eval_batch, cache_device, logf)
        if args.token_cache:
            np.savez(args.token_cache, encoder=np.array(spec.key), n_sets=np.array(len(tokens)), pooled=pooled,
                     image_ids=np.array([ds.image_ids[r] for r in rows]),
                     **{f"tokens{i}": t.cpu().numpy() for i, t in enumerate(tokens)})
    summary["frozen_pass_sec"] = round(frozen_sec, 1)
    summary["token_shapes"] = [list(t.shape) for t in tokens]
    summary["pooled_check"] = (check_pooled(spec, pooled, rows, ds, logf) if not args.random_init_tiny
                               else {"checked": False, "why": "random tiny model"})

    images_u8 = preload_uint8(paths, size + size // 8) if args.mode == "lpft" else None
    prob_head = np.full(y.shape, np.nan)
    prob_ft = np.full(y.shape, np.nan)
    for k in sorted(set(fold.tolist())):
        fold_started = time.time()
        train, held = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        seed = args.seed + 1000 * k
        info = {"n_train": int(len(train)), "n_held": int(len(held))}
        if args.head_epochs:
            epochs, info["inner_ap"] = args.head_epochs, None
        else:
            epochs, info["inner_ap"] = choose_head_epochs(tokens, y, groups, train, args, device, seed, logf)
        info["head_epochs"] = epochs
        local = argparse.Namespace(**{**vars(args), "head_epochs": epochs})
        head, _ = train_head(tokens, y, train, local, device, seed)
        prob_head[held] = predict_head(head, tokens, held, device, args.head_batch)
        info["head_sec"] = round(time.time() - fold_started, 1)
        log(f"fold {k}: head {epochs} epochs on {len(train)} photos, {info['head_sec']}s", logf)
        if args.mode == "lpft":
            ft_started = time.time()
            undo, ft_info = finetune(backbone, head, images_u8, y, train, args, device, dtype, seed, mean, std, size, logf)
            prob_ft[held] = predict_images(backbone, head, processor, [paths[i] for i in held], device, dtype, eval_batch)
            undo()
            info.update(ft_info)
            info["ft_sec"] = round(time.time() - ft_started, 1)
            log(f"fold {k}: fine-tune {args.ft_epochs} epochs, {info['ft_sec']}s", logf)
        info["peak_mem_gib"] = peak_mem_gib(device)
        summary["folds"][str(k)] = info

    summary["scores_head"] = save_oof(out / ("oof_head.npz" if args.mode == "lpft" else "oof.npz"), ds, rows, prob_head)
    if args.mode == "lpft":
        summary["scores_lpft"] = save_oof(out / "oof.npz", ds, rows, prob_ft)
    summary["total_sec"] = round(time.time() - started, 1)
    summary["peak_mem_gib"] = peak_mem_gib(device)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if not args.limit and not args.no_log:
        log_run(summary, out, args.log_file)
    log(f"done {name}: {summary['total_sec']}s, peak {summary['peak_mem_gib']} GiB -> {out}", logf)
    if device.startswith("cuda") and summary["colab"]["units_after"] is None:
        log("런타임을 지우기 전에 단위 잔액을 읽어 기록하세요: python -m kw.expc.train_cls --record-only "
            f"--out {out} --units-after <잔액>" + ("" if args.log_file is None else f" --log-file {args.log_file}"), logf)
    logf.close()
    return 0


def log_run(summary, out, path=None):
    """One experiments/log.jsonl line (or `path`, e.g. a Drive copy on Colab) for a full run."""
    from kw import explog
    colab = summary.get("colab") or {}
    explog.append(
        experiment="expC_train", seed=summary["args"]["seed"], split="k3", duration_sec=summary["total_sec"],
        config={k: summary[k] for k in ("name", "encoder", "mode", "device", "dtype", "n_photos")}
        | {"args": summary["args"], "head_epochs": {k: v["head_epochs"] for k, v in summary["folds"].items()},
           "out": str(out)},
        scores={"headline": (summary.get("scores_lpft") or summary["scores_head"]).get("major8_all"),
                "head": summary["scores_head"], "lpft": summary.get("scores_lpft"),
                "peak_mem_gib": summary["peak_mem_gib"], "frozen_pass_sec": summary["frozen_pass_sec"]},
        compute_units=colab.get("units_used"), units_before=colab.get("units_before"),
        units_after=colab.get("units_after"), runtime_version=colab.get("runtime_version"),
        gpu=summary.get("gpu"), path=path,
        notes="실험 C (Q14): 고정 백본 + 패치 쿼리 헤드(head) / 헤드 먼저 학습 후 미세조정(lpft), 공용 3-fold OOF. "
              "headline 은 중첩 임계값 major8 (전체 사진); 판정은 kw.expc.judge")


if __name__ == "__main__":
    sys.exit(main())
