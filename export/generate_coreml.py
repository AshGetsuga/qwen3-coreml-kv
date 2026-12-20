# Sample Prompts from the exported CoreML prefill + decode models. Run: python -m export.generate_coreml [--precision fp16|fp32]
import argparse

import numpy as np
import torch
import coremltools as ct
from pathlib import Path
import tokenizer
from qwen3 import Qwen3Config
from utils import Cache
import os
from export.export_coreml import MAX_TOK_LEN, TORCH_PRECISIONS, WEIGHTS_DIR, out_path
import gc

CONTEXT_LEN = MAX_TOK_LEN  # the Cache buffer must fit inside the RangeDims the models were exported with


def to_np(t: torch.Tensor, dtype) -> np.ndarray:
    '''Core ML predict takes NumPy, not torch tensors.'''
    return t.detach().cpu().numpy().astype(dtype)


# ── Autoregressive generation ─────────────────────────────────────────────────
def generate(prefill_path: Path, decode_path: Path, cfg: Qwen3Config, prompt: str, precision: str = "fp16") -> str:
    '''
    Prefill once on the whole prompt, then decode one token at a time.
    The Cache owns the token buffer, the KV cache, the RoPE tables and the mask; this loop only moves
    its tensors in and out of the two Core ML models.
    '''
    dtype = TORCH_PRECISIONS[precision]
    fdt = np.float16 if precision == "fp16" else np.float32

    # The exact location of the cache is flexible
    cache = Cache(input = prompt, context_len = CONTEXT_LEN, dtype = dtype, device = torch.device("cpu"), qwen_config = cfg) # Load onto CPU

    print(f"Starting generation: prompt length {cache.prompt_len}, context {CONTEXT_LEN}")

    stop_reason = "MAX"
    last = cache.prompt_len  # one past the last written token
    switch = False # Switch for the prefill model

    for _ in range(cache.prompt_len, CONTEXT_LEN):

        x, k, v, cos, sin, mask = cache.get()

        # Switch on Decode and turn switch back off
        if switch:
            # Clean up the old model
            del model
            gc.collect()
            print(f"Loading Decode Model: {decode_path}")
            model = ct.models.MLModel(str(decode_path), compute_units=ct.ComputeUnit.CPU_AND_GPU)
            switch = False

        if cache.prefill:
            # Prefill: token_ids (1, T), k/v_cache (L, H, T, D), cos/sin (1, T, D), mask (T, T)
            print(f"Loading Pre-Fill Model: {prefill_path}")
            model = ct.models.MLModel(str(prefill_path), compute_units=ct.ComputeUnit.CPU_AND_GPU)
            switch = True # Pre-fill loaded, turn on switch for decode
        else:
            # Decode: the Cache returns cos/sin (D,) and a (1, WINDOW_SIZE + 1) mask; the decode model takes (1, 1, D) and (1, WINDOW_SIZE + 1)
            cos, sin, mask = cos.reshape(1, 1, -1), sin.reshape(1, 1, -1), mask.reshape(1, -1)

        out = model.predict({
            "token_ids": to_np(x, np.int32),
            "k_cache":   to_np(k, fdt),
            "v_cache":   to_np(v, fdt),
            "cos":       to_np(cos, fdt),
            "sin":       to_np(sin, fdt),
            "mask":      to_np(mask, fdt),
        })

        logits = out["logits"]  # (1, VOCAB_SIZE): LM head on the last position only

        # is Nan sanity check
        if np.isnan(logits).any():
            print("NaN values detected. Check mask!")
            stop_reason = "NAN"
            break

        next_id = int(logits[0].argmax())

        # Stop on <|endoftext|> or <|im_end|>; don't append the stop token
        if next_id in tokenizer.STOP_IDS:
            stop_reason = "STOP"
            break

        # Hand the new token and this step's K/V back to the Cache (it advances its own pointer)
        cache.update(torch.tensor([next_id]),
                     torch.from_numpy(out["k_cache_out"]).to(dtype),
                     torch.from_numpy(out["v_cache_out"]).to(dtype))
        last += 1

    generated = cache.tokens[0, cache.prompt_len:last].tolist()

    return tokenizer.decode(generated) + ":" + stop_reason

# ── Run ───────────────────────────────────────────────────────────────────────
PROMPTS = ["Explain the difference between United Kingdom and England", "Write a python function to multiply 2 floats", "What is the difference between Metal and Cuda"]

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", choices = TORCH_PRECISIONS, default = "fp16")
    args = parser.parse_args()

    # MLModel is a Python handle to the compiled hardware graph.
    # On first load, CoreML compiles the MIL ops to device-specific bytecode
    # (Metal shaders for GPU, ANE kernels for Neural Engine).
    prefill_path, decode_path = out_path(args.precision, "prefill"), out_path(args.precision, "decode")

    assert os.path.exists(prefill_path) and os.path.exists(decode_path), "Model Paths are invalid!"

    cfg = Qwen3Config.from_json(WEIGHTS_DIR / "config.json")

    for prompt in PROMPTS:

        answer = generate(prefill_path, decode_path, cfg, prompt = prompt, precision = args.precision)
        print(f"\nUser: {prompt}\n")
        print(f"\nQwen: {answer}\n")
        print(f"-"*50)
