"""Greedy-decode the parity prompt with PyTorch (qwen_safe) fp32 (CPU, the reference) and fp16 (MPS).

Run (from repo root):  python -m parity.pred_pytorch [--precision fp32 fp16] [--kv-cache]
Outputs: results/parity/{torch,torch-kv}_{tokens,logits}_{fp32,fp16}.npy

KV cache off: every step is a prefill over the whole sequence. On: prefill the prompt once, then one decode step per token.
Logits are teacher-forced on the SAME sequence as the no-cache fp32 run (torch_tokens_fp32.npy) when that file exists,
so parity.compare can line every model up.
"""
import argparse

import numpy as np
import torch

import config
import tokenizer
from infer import Runner, torch_step
from load_weights import load_qwen3
from qwen3 import Qwen3Config
from utils import chat_ids

# fp32 on CPU is the reference every other run is compared against.
# fp16 runs on MPS: PyTorch's CPU fp16 kernels are slow and not representative (see bench.bench_pytorch)
DEVICES = {"fp32": "cpu", "fp16": "mps"}
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", nargs="+", default=list(DEVICES), choices=DEVICES)
    parser.add_argument("--kv-cache", "--kv_cache", action="store_true", help="prefill once, then decode with the KV cache")
    args = parser.parse_args()
    kv = args.kv_cache
    name = config.tag("torch", kv)

    config.PARITY_DIR.mkdir(parents=True, exist_ok=True)
    cfg = Qwen3Config.from_json(config.WEIGHTS_DIR / "config.json")
    n_prompt = len(chat_ids(config.PARITY_PROMPT))

    # Teacher-forcing input: the no-cache fp32 sequence if it exists (so torch / torch-kv / coreml are comparable),
    # else this run's own fp32 sequence (set below)
    ref_path = config.PARITY_DIR / "torch_tokens_fp32.npy"
    ref_tokens = np.load(ref_path).tolist() if ((kv or "fp32" not in args.precision) and ref_path.exists()) else None
    if ref_tokens is None and "fp32" not in args.precision:
        parser.error(f"{ref_path.name} not found: run fp32 first (python -m parity.pred_pytorch --precision fp32)")
    if kv and ref_tokens is None:
        print(f"({ref_path.name} not found: teacher-forcing on this run's own fp32 sequence)\n")

    for precision, device in DEVICES.items():
        if precision not in args.precision:
            continue
        # DEVICES order = fp32 first: its decoded sequence is the input every model's logits are taken on
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"
        model = load_qwen3(weights_dir=config.WEIGHTS_DIR, dtype=DTYPES[precision], device=device)
        runner = Runner(torch_step(model), kv, cfg, DTYPES[precision], torch.device(device))
        tokens = runner.greedy(config.PARITY_PROMPT)
        if ref_tokens is None:
            ref_tokens = tokens
            np.save(config.PARITY_DIR / "prompt_len.npy", np.array(n_prompt))

        print(f"── {name} {precision} ({device}), {len(tokens) - n_prompt} new tokens\n{tokenizer.decode(tokens[n_prompt:])}\n")

        np.save(config.PARITY_DIR / f"{name}_tokens_{precision}.npy", np.array(tokens))
        # Row i is the prediction for generated token i, teacher-forced on ref_tokens
        np.save(config.PARITY_DIR / f"{name}_logits_{precision}.npy", runner.teacher_forced(config.PARITY_PROMPT, ref_tokens))
        del model, runner
