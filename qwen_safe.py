import torch
import torch.nn as nn

from qwen3 import MLP, Qwen3Config, RMSNorm, apply_rope, rope_cos_sin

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

    def forward(self, x, k_cache, v_cache, cos, sin, mask):
        '''
        Forward Pass Causal Masked Attention with KV cache
        '''
        #B, T = int(x.shape[0]), int(x.shape[1])  # int(): static under trace (see Qwen3.forward)
        #assert B == 1, "Batching not supported!"

        # Projection
        q = self.q_proj(x).view(1, -1, self.n_heads, self.head_dim)
        k, v = self.k_proj(x), self.v_proj(x)

        # Reshape KV for Multi-Head Attention
        k = k.view(1, -1, self.n_kv, self.head_dim)
        v = v.view(1, -1, self.n_kv, self.head_dim)
        
        # QK-norm per head, then [B, H, T, head_dim], then RoPE on q and k only
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        
        # Conditional for Prefill vs Decode
        is_single_token = (torch.sum(k_cache) != 0)

        # Based on single token choose method of decode
        # During Trace, get 2 models -- One for Prefill and one for Decode
        if is_single_token: # Decode
            k_cache = torch.cat((k_cache.unsqueeze(0), k), dim = -2)
            v_cache = torch.cat((v_cache.unsqueeze(0), v), dim = -2)
        else: # During Prefill, no cache
            k_cache, v_cache = k, v

        # GQA: each KV head serves n_rep consecutive query heads
        k_cache = k_cache.repeat_interleave(self.n_rep, dim=1)
        v_cache = v_cache.repeat_interleave(self.n_rep, dim=1)

        scores = (q @ k_cache.transpose(-2, -1)) / (self.head_dim ** 0.5) + mask
        out = torch.softmax(scores.float(), dim=-1).to(q.dtype) @ v_cache  # softmax in fp32, as the reference does
        out = self.o_proj(out.transpose(1, 2).reshape(1, -1, self.n_heads * self.head_dim))

        # Return k, v and output
        return out, k, v



class DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)


    def forward(self, x, k_cache, v_cache, cos, sin, mask):
        attn_out, k, v =  self.self_attn(self.input_layernorm(x), k_cache, v_cache, cos, sin, mask)
        x = x + attn_out
        return x + self.mlp(self.post_attention_layernorm(x)), k, v


class Backbone(nn.Module):
    """Named to match the checkpoint's "model." prefix."""
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class Qwen3(nn.Module):
    def __init__(self, cfg: Qwen3Config, precision: torch.dtype):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg).to(precision)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).to(precision)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight  # same tensor, not a copy
        self.precision = precision
        
    def forward(self, tokens, k_cache, v_cache, cos, sin, mask):
        """tokens: [B, T] int64 -> logits [B, T, vocab] (all positions: parity / teacher forcing),
        or [B, 1, vocab] for position `last` only (generation). Full-sequence forward, no KV cache yet.
        `last` may be an int (PyTorch generation) or a 1-element int tensor (traced/CoreML export input)."""
        # int(): under torch.jit.trace this freezes T as a constant (fine: the CoreML export is fixed-shape),
        # instead of a traced size -> aten::Int node that coremltools 9.0 can't convert with NumPy >= 2.4
        
        #B, T = tokens.shape
        x = self.model.embed_tokens(tokens)

        ks, vs = [], []
        for n, layer in enumerate(self.model.layers):
            x, k, v = layer(x, k_cache[n], v_cache[n], cos, sin, mask)   # k, v: (1, H, T, D)
            ks.append(k)
            vs.append(v)

        return self.lm_head(self.model.norm(x[:, -1, :])), torch.cat(ks, dim=0), torch.cat(vs, dim=0)   # (L, H, T, D)
                