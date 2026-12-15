"""실험 C (Q14): the patch-query head and the backbones that feed it. Dev-only (not shipped). torch only.

PatchQueryHead is ML-Decoder style (arXiv:2111.12933): one learned query per code, one cross-attention layer
over the unpooled patch tokens (no self-attention between the queries), a feed-forward block, and one linear
read-out per query ("group decoding" with group size 1). Several token sets (e.g. ConvNeXt stages 3 and 4)
each get their own LayerNorm + projection and a learned scale embedding before they are concatenated.

Backbones return (tokens: list of (B, N_i, D_i), pooled: (B, D)) from preprocessed pixel values:
  SiglipBackbone     SigLIP 2 vision tower at a fixed square size; tokens = last_hidden_state (after the
                     final LayerNorm, 1,024 tokens at 512), pooled = the MAP-head output
  ConvNextV2Backbone ConvNeXt V2; tokens = stage 3 and stage 4 maps flattened, pooled = pooler output
Both read weights the way kw.expa.embed does, so the pooled output equals the cached `pooled` / `gap4`.
"""

import math

import torch
from torch import nn


class PatchQueryHead(nn.Module):
    def __init__(self, in_dims, n_codes=8, d_model=512, n_heads=8, ffn_mult=2, dropout=0.1, prior=None):
        super().__init__()
        in_dims = [in_dims] if isinstance(in_dims, int) else list(in_dims)
        self.in_dims = in_dims
        self.proj = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d_model)) for d in in_dims)
        self.scale_embed = nn.Parameter(torch.zeros(len(in_dims), d_model))
        self.queries = nn.Parameter(torch.randn(n_codes, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn_mult * d_model), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ffn_mult * d_model, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.out_w = nn.Parameter(torch.randn(n_codes, d_model) * 0.02)
        bias = torch.zeros(n_codes)
        if prior is not None:                     # start at the base rate of each code
            p = torch.as_tensor(prior, dtype=torch.float32).clamp(1e-4, 1 - 1e-4)
            bias = torch.log(p / (1 - p))
        self.out_b = nn.Parameter(bias)

    def forward(self, tokens):
        if isinstance(tokens, torch.Tensor):
            tokens = [tokens]
        if len(tokens) != len(self.proj):
            raise ValueError(f"expected {len(self.proj)} token sets, got {len(tokens)}")
        memory = torch.cat([proj(t) + self.scale_embed[i] for i, (proj, t) in enumerate(zip(self.proj, tokens))], 1)
        query = self.queries.unsqueeze(0).expand(memory.shape[0], -1, -1)
        attended, _ = self.attn(query, memory, memory, need_weights=False)
        h = self.norm1(query + self.drop(attended))
        h = self.norm2(h + self.drop(self.ffn(h)))
        return (h * self.out_w).sum(-1) + self.out_b


def lora_target_regex(n_layers, top):
    """peft target_modules regex: q/k/v/out projections of the top `top` encoder layers of a SigLIP tower."""
    layers = "|".join(str(i) for i in range(max(0, n_layers - top), n_layers))
    return rf".*encoder\.layers\.({layers})\.self_attn\.(q_proj|k_proj|v_proj|out_proj)"


class SiglipBackbone(nn.Module):
    kind = "siglip"

    def __init__(self, weights_dir=None, weights_file="model.safetensors", config=None):
        super().__init__()
        from transformers import AutoConfig, SiglipVisionConfig, SiglipVisionModel
        if config is None:
            config = AutoConfig.from_pretrained(weights_dir, local_files_only=True).vision_config
        elif isinstance(config, dict):
            config = SiglipVisionConfig(**config)
        self.model = SiglipVisionModel(config)
        if weights_dir is not None:
            from kw.expa.embed import _vision_state
            self.model.load_state_dict(_vision_state(weights_dir / weights_file, "vision_model.", strip=False), strict=True)
        self.n_layers = config.num_hidden_layers
        self.token_dims = [config.hidden_size]
        self.pooled_dim = config.hidden_size
        self.image_size = config.image_size

    def forward(self, pixel_values):
        o = self.model(pixel_values=pixel_values)
        return [o.last_hidden_state], o.pooler_output

    def finetune_parameters(self, top):
        """None: SigLIP is fine-tuned through LoRA (see lora_target_regex), not by unfreezing."""
        return None


class ConvNextV2Backbone(nn.Module):
    kind = "convnextv2"

    def __init__(self, weights_dir=None, weights_file="model.safetensors", config=None):
        super().__init__()
        from transformers import AutoConfig, ConvNextV2Config, ConvNextV2Model
        if config is None:
            config = AutoConfig.from_pretrained(weights_dir, local_files_only=True)
        elif isinstance(config, dict):
            config = ConvNextV2Config(**config)
        self.model = ConvNextV2Model(config)
        if weights_dir is not None:
            from kw.expa.embed import _vision_state
            self.model.load_state_dict(_vision_state(weights_dir / weights_file, "convnextv2.", strip=True), strict=True)
        self.token_dims = list(config.hidden_sizes[2:4])
        self.pooled_dim = config.hidden_sizes[-1]
        self.n_stages = len(config.hidden_sizes)

    def forward(self, pixel_values):
        o = self.model(pixel_values=pixel_values, output_hidden_states=True)
        maps = o.hidden_states[3:5]               # stage 3 (stride 16) and stage 4 (stride 32), NCHW
        return [m.flatten(2).transpose(1, 2) for m in maps], o.pooler_output

    def finetune_parameters(self, top):
        """Parameters to unfreeze for the light fine-tune: the last `top` blocks of stage 4 (counted from the
        end, spilling into stage 3) and the final LayerNorm. Returned as [(name, param, depth)] where depth 0
        is the last block, for layer-wise learning-rate decay."""
        blocks = []
        for s, stage in enumerate(self.model.encoder.stages):
            for b, layer in enumerate(stage.layers):
                blocks.append((f"encoder.stages.{s}.layers.{b}", layer))
        chosen = list(reversed(blocks))[:top]
        out = [(f"layernorm.{n}", p, 0) for n, p in self.model.layernorm.named_parameters()]
        for depth, (name, layer) in enumerate(chosen):
            out += [(f"{name}.{n}", p, depth) for n, p in layer.named_parameters()]
        return out


def build_backbone(spec, random_tiny=False):
    """The backbone of a kw.expa.embed EncoderSpec. random_tiny: a few-layer randomly initialised model of the
    same family with no weights at all (CPU smoke tests only; its outputs mean nothing)."""
    if spec.kind == "siglip_fix":
        if random_tiny:
            return SiglipBackbone(config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                                          "num_attention_heads": 2, "image_size": spec.preproc["size"][0],
                                          "patch_size": 16})
        return SiglipBackbone(spec.weights_dir, spec.weights_file)
    if spec.kind == "convnextv2":
        if random_tiny:
            return ConvNextV2Backbone(config={"hidden_sizes": [8, 16, 32, 64], "depths": [1, 1, 2, 1]})
        return ConvNextV2Backbone(spec.weights_dir, spec.weights_file)
    raise ValueError(f"{spec.name}: no patch-token backbone for kind {spec.kind!r}")


def pixel_stats(spec):
    """(mean, std) of the encoder's image processor, for the training-time tensor pipeline."""
    if spec.kind == "siglip_fix":
        return (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    if spec.kind == "convnextv2":
        return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    raise ValueError(spec.kind)


def count(params):
    return int(sum(p.numel() for p in params))


def cosine_lr(step, total, warmup):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
