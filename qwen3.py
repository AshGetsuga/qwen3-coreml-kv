"""Qwen3 (dense) in plain PyTorch: no Hugging Face / transformers imports.

Module names mirror the checkpoint's tensor names (model.layers.N.self_attn.q_proj, ...),
so the weights load with a plain load_state_dict, the same trick as export/model_torch.py in mlx-coreml-inference.

Qwen3 details worth knowing:
  - head_dim comes from the config (128 for 0.6B), NOT hidden_size / n_heads (= 64),
    so q_proj is 1024 -> 2048 and o_proj is 2048 -> 1024.
  - Qwen3 has no bias on q/k/v (attention_bias: false); Qwen2.5 did.
  - QK-norm (RMSNorm over each head's 128 dims) runs BEFORE RoPE.
  - SwiGLU uses plain SiLU (Swish with Beta = 1).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Qwen3Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    # Ours, not in the checkpoint's config.json: fixed context the model is built for (RoPE table, causal mask,
    # KV cache size). Static shapes for Core ML / ANE. Keep in sync with config.CONTEXT_LEN.
    # (config.json's max_position_embeddings = 40960 is the model's trained limit, not this.)
    context_len: int = 1024

    @classmethod
    def from_json(cls, path, **overrides):
        raw = json.loads(Path(path).read_text())
        assert raw.get("rope_scaling") is None, "rope_scaling not implemented"
        assert not raw.get("use_sliding_window", False), "sliding window not implemented"
        assert not raw.get("attention_bias", False), "attention bias not implemented"
        # Fields missing from config.json (context_len) fall back to their dataclass default; overrides win
        fields = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        return cls(**{**fields, **overrides})


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * weight, computed in fp32 (as the reference does) then cast back."""
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        
        # Adding scaling to ensure no overflow when cast to fp16 (RMSNorm is scale-invariant: norm(x) == norm(x / s))
        s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        # OUT-of-place: in fp32, x.float() returns the SAME tensor, so `x /= s` would shrink the caller's residual stream
        x = x / s

        # eps / s^2 keeps this exactly equal to x * rsqrt(mean(x^2) + eps) on the unscaled x
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps / (s * s))
        return self.weight * x.to(dtype)


def rope_cos_sin(seq_len, head_dim, theta, device, dtype):
    """cos/sin tables, shape [seq_len, head_dim]. Pairs dim i with dim i + head_dim/2 ("rotate_half" layout)."""
    
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    # arange -> explicit .float(): coremltools converts arange(..., dtype=float32) as int32, which breaks the outer matmul
    angles = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)               # [T, head_dim/2]
    angles = torch.cat([angles, angles], dim=-1)                                                # [T, head_dim]
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x, cos, sin):
    """x: [B, H, T, head_dim]. Rotates each (i, i + d/2) pair by its position's angle."""
    #half = torch.tensor([x.shape[-1] // 2]).to(dtype = torch.long)
    half = 64 # Fixed Head dim
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.n_heads, self.n_kv, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, mask):
        B, T = int(x.shape[0]), int(x.shape[1])  # int(): static under trace (see Qwen3.forward)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv, self.head_dim)

        # QK-norm per head, then [B, H, T, head_dim], then RoPE on q and k only
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        # GQA: each KV head serves n_rep consecutive query heads
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5) + mask
        out = torch.softmax(scores.float(), dim=-1).to(q.dtype) @ v  # softmax in fp32, as the reference does
        return self.o_proj(out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim))


class MLP(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x))."""
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Backbone(nn.Module):
    """Named to match the checkpoint's "model." prefix."""
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class Qwen3(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight  # same tensor, not a copy

    def forward(self, tokens, last: int | torch.Tensor | None = None):
        """tokens: [B, T] int64 -> logits [B, T, vocab] (all positions: parity / teacher forcing),
        or [B, 1, vocab] for position `last` only (generation). Full-sequence forward, no KV cache yet.
        `last` may be an int (PyTorch generation) or a 1-element int tensor (traced/CoreML export input)."""
        # int(): under torch.jit.trace this freezes T as a constant (fine: the CoreML export is fixed-shape),
        # instead of a traced size -> aten::Int node that coremltools 9.0 can't convert with NumPy >= 2.4
        T = int(tokens.shape[1])
        x = self.model.embed_tokens(tokens)
        cos, sin = rope_cos_sin(T, self.cfg.head_dim, self.cfg.rope_theta, x.device, x.dtype)
        # Causal mask built once per forward pass (the lesson from the CoreML GPT: one mask, not one per layer)
        mask = torch.full((T, T), torch.finfo(x.dtype).min, device=x.device, dtype=x.dtype).triu(1)
        for layer in self.model.layers:
            x = layer(x, cos, sin, mask)
        # Optimization: norm + LM head on one position only (slice BEFORE the norm; keep the T dim -> [B, 1, V])
        # index_select keeps the position a TENSOR op, so torch.jit.trace records it as a real input
        # (a Python slice or .item() would be frozen into the trace as a constant). % T maps -1 -> T-1.
        if last is not None:
            if not torch.is_tensor(last):
                last = torch.tensor([last], device=x.device)
            x = x.index_select(1, last.reshape(-1) % T)
        return self.lm_head(self.model.norm(x))
