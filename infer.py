"""Inference loops shared by parity/ and bench/, for PyTorch (qwen_safe) and Core ML (prefill + decode packages).

A `step` is one model call: step(x, k, v, cos, sin, mask, decode) -> (logits [V] fp32 numpy, K, V).
    KV cache off: every call is a prefill over the whole sequence with empty K/V (Prefill below).
    KV cache on : the prompt is prefilled once through utils.Cache, then one decode call per new token.
"""
import gc
import time

import coremltools as ct
import numpy as np
import torch

import config
import tokenizer
from qwen3 import rope_cos_sin
from utils import Cache, chat_ids

NP_DTYPES = {torch.float16: np.float16, torch.float32: np.float32}


# ── One model call ────────────────────────────────────────────────────────────
class TorchStep:
    '''model_ms = the last call's forward pass alone (MPS synchronized before the clock stops): no input building,
    no logits copy to NumPy.'''
    def __init__(self, model):
        self.model, self.model_ms = model, None
        self.device = next(model.parameters()).device

    def __call__(self, x, k, v, cos, sin, mask, decode):
        with torch.no_grad():
            t0 = time.perf_counter()
            logits, k, v = self.model(x, k, v, cos, sin, mask)
            if self.device.type == "mps":
                torch.mps.synchronize()   # MPS dispatches async: wait for the GPU before stopping the clock
            self.model_ms = (time.perf_counter() - t0) * 1000
        return logits[0].float().cpu().numpy(), k, v


def torch_step(model):
    return TorchStep(model)


class CoreMLStep:
    '''Core ML takes NumPy; K/V come back as torch tensors so utils.Cache can store them.
    Only ONE package is in memory at a time (prefill and decode loaded together can segfault): the first call of a
    stage loads it and frees the other, as in export.generate_coreml. load_ms collects every load (incl. compile) time.'''
    def __init__(self, paths, units, dtype):
        self.paths, self.units, self.dtype, self.fdt = paths, units, dtype, NP_DTYPES[dtype]
        self.stage, self.model, self.load_ms = None, None, []
        self.model_ms = None   # the last call's predict() alone (Core ML's own input/output copies included, our NumPy conversions not)

    def release(self):
        self.stage, self.model = None, None
        gc.collect()

    def load(self, stage):
        if stage != self.stage:
            self.release()
            t0 = time.perf_counter()
            path = self.paths[stage]
            # A fixed .mlmodelc hits Core ML's hardware cache; an .mlpackage recompiles to a new temp dir on every load
            load = ct.models.CompiledMLModel if path.suffix == ".mlmodelc" else ct.models.MLModel
            self.model = load(str(path), compute_units=self.units)
            self.load_ms.append((time.perf_counter() - t0) * 1000)
            self.stage = stage
        return self.model

    def __call__(self, x, k, v, cos, sin, mask, decode):
        if decode:   # the Cache returns cos/sin (D,) and a (1, WINDOW_SIZE + 1) mask; the decode model takes (1, 1, D) and (1, WINDOW_SIZE + 1)
            cos, sin, mask = cos.reshape(1, 1, -1), sin.reshape(1, 1, -1), mask.reshape(1, -1)
        feed = {"token_ids": x.cpu().numpy().astype(np.int32)}
        feed.update({name: t.cpu().numpy().astype(self.fdt) for name, t in
                     zip(("k_cache", "v_cache", "cos", "sin", "mask"), (k, v, cos, sin, mask))})
        model = self.load("decode" if decode else "prefill")
        t0 = time.perf_counter()
        out = model.predict(feed)
        self.model_ms = (time.perf_counter() - t0) * 1000
        return (out["logits"][0].astype(np.float32),
                torch.from_numpy(out["k_cache_out"]).to(self.dtype), torch.from_numpy(out["v_cache_out"]).to(self.dtype))


# ── KV cache off: prefill inputs for any token sequence ──────────────────────
class Prefill:
    '''(x, k, v, cos, sin, mask) for a prefill over `tokens`: the same tensors utils.Cache.get() returns at its
    prefill step, built for an arbitrary sequence. RoPE tables and the mask are built once and sliced.'''
    def __init__(self, cfg, dtype, device, context_len=config.CONTEXT_LEN):
        self.cfg, self.dtype, self.device = cfg, dtype, device
        self.cos, self.sin = rope_cos_sin(seq_len=context_len, head_dim=cfg.head_dim, theta=cfg.rope_theta,
                                          device=device, dtype=dtype)
        self.mask = torch.full((context_len, context_len), torch.finfo(dtype).min, device=device, dtype=dtype).triu(1)

    def __call__(self, tokens):
        T = len(tokens)
        x = torch.tensor([tokens], dtype=torch.long, device=self.device)
        k = torch.zeros(self.cfg.num_hidden_layers, self.cfg.num_key_value_heads, T, self.cfg.head_dim,
                        dtype=self.dtype, device=self.device)
        return x, k, k.clone(), self.cos[:T].unsqueeze(0), self.sin[:T].unsqueeze(0), self.mask[:T, :T]


class Runner:
    '''Greedy decoding / teacher forcing / one timed call, with the KV cache on or off. `step`: see TorchStep / CoreMLStep.'''
    def __init__(self, step, kv, cfg, dtype, device):
        self.step, self.kv, self.cfg, self.dtype, self.device = step, kv, cfg, dtype, device
        self.prefill = Prefill(cfg, dtype, device)

    def new_cache(self, prompt):
        return Cache(input=prompt, context_len=config.CONTEXT_LEN, dtype=self.dtype, device=self.device, qwen_config=self.cfg)

    def cache_step(self, cache):
        '''One call at the Cache's current step (prefill on the first call, decode after).'''
        return self.step(*cache.get(), not cache.prefill)

    def advance(self, cache, token, k, v):
        cache.update(torch.tensor([token], device=self.device), k, v)

    def greedy(self, prompt, n_new=config.PARITY_NEW_TOKENS):
        '''Prompt ids + up to n_new greedy tokens. The stop token is kept, so the decision to stop is compared too.'''
        tokens = chat_ids(prompt)
        cache = self.new_cache(prompt) if self.kv else None
        for _ in range(n_new):
            logits, k, v = self.cache_step(cache) if self.kv else self.step(*self.prefill(tokens), False)
            tokens.append(int(np.argmax(logits)))
            if tokens[-1] in tokenizer.STOP_IDS:
                break
            if self.kv:
                self.advance(cache, tokens[-1], k, v)
        return tokens

    def teacher_forced(self, prompt, ref_tokens):
        '''Row i = logits predicting position n_prompt + i, with ref_tokens[:n_prompt + i] as the input.'''
        n_prompt = len(chat_ids(prompt))
        assert list(ref_tokens[:n_prompt]) == chat_ids(prompt), "ref_tokens don't start with this prompt"
        if not self.kv:
            return np.stack([self.step(*self.prefill(list(ref_tokens[:p])), False)[0]
                             for p in range(n_prompt, len(ref_tokens))])
        cache, rows = self.new_cache(prompt), []
        for p in range(n_prompt, len(ref_tokens)):
            logits, k, v = self.cache_step(cache)
            rows.append(logits)
            if p + 1 < len(ref_tokens):
                self.advance(cache, int(ref_tokens[p]), k, v)   # feed the reference token, not our own prediction
        return np.stack(rows)

    def timed_calls(self, prompt, warmup, iters, clock):
        '''KV off: each call is a prefill over the whole prompt. KV on: the prompt is prefilled once (untimed), then
        each call is ONE decode step + its Cache update, so positions advance prompt_len, prompt_len + 1, ...
        Returns (full_ms, model_ms):
            full_ms : the whole call (KV on: Cache.get + input conversion + model + output conversion + Cache.update)
            model_ms: the model call alone, as the step measured it (step.model_ms)'''
        if self.kv:
            cache = self.new_cache(prompt)
            assert cache.prompt_len + 1 + warmup + iters < config.CONTEXT_LEN, "warmup + iters run past CONTEXT_LEN"
            _, k, v = self.cache_step(cache)                       # prefill
            token = cache.tokens[0, cache.prompt_len - 1].item()   # token content doesn't change the work
            self.advance(cache, token, k, v)
            def call():
                _, k, v = self.cache_step(cache)
                self.advance(cache, token, k, v)
        else:
            inputs = self.prefill(chat_ids(prompt))
            def call():
                self.step(*inputs, False)

        for _ in range(warmup):
            call()
        full, model = [], []
        for _ in range(iters):
            t0 = clock()
            call()
            full.append((clock() - t0) * 1000)
            model.append(self.step.model_ms)
        return np.array(full), np.array(model)
