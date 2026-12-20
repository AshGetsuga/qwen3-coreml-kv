"""Greedy-decode the parity prompt with the fp16 and fp32 Core ML models (prefill + decode packages).

Run (after parity.pred_pytorch):  python -m parity.pred_coreml [--precision fp16 fp32] [--kv-cache]
Outputs: results/parity/{coreml,coreml-kv}_{tokens,logits}_{fp16,fp32}.npy

KV cache off: only the prefill package, over the whole sequence every step. On: prefill once, then the decode package.
"""
import argparse

import coremltools as ct
import numpy as np
import torch

import config
import tokenizer
from infer import CoreMLStep, Runner
from qwen3 import Qwen3Config
from utils import chat_ids

# Each precision runs on the compute units it is benchmarked on (see bench.bench_coreml):
# fp16 on the Neural Engine, fp32 on ALL (the ANE is fp16-only, so this lands on GPU/CPU)
COMPUTE_UNITS = {"fp16": ct.ComputeUnit.CPU_AND_NE, "fp32": ct.ComputeUnit.ALL}
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", nargs="+", default=list(COMPUTE_UNITS), choices=COMPUTE_UNITS)
    parser.add_argument("--kv-cache", "--kv_cache", action="store_true", help="prefill once, then decode with the KV cache")
    args = parser.parse_args()
    kv = args.kv_cache
    name = config.tag("coreml", kv)

    cfg = Qwen3Config.from_json(config.WEIGHTS_DIR / "config.json")
    n_prompt = len(chat_ids(config.PARITY_PROMPT))

    # Logits are compared on the SAME input as PyTorch (its fp32 decoded sequence), so a divergence in greedy
    # tokens doesn't make the logit comparison meaningless
    ref_path = config.PARITY_DIR / "torch_tokens_fp32.npy"
    if not ref_path.exists():
        parser.error(f"{ref_path.name} not found: run python -m parity.pred_pytorch --precision fp32 first")
    ref_tokens = np.load(ref_path).tolist()

    for precision in args.precision:
        units = COMPUTE_UNITS[precision]
        stages = config.STAGES if kv else ("prefill",)
        paths = {s: config.MLPACKAGE_PATHS[precision, s] for s in stages}
        # Prefer the compiled model: an .mlpackage recompiles to a new temp dir on every load (see export.compile_coreml)
        paths = {s: (c if (c := config.ROOT / "export" / "compiled" / f"{p.stem}.mlmodelc").exists() else p) for s, p in paths.items()}
        missing = [p.name for p in paths.values() if not p.exists()]
        if missing:
            print(f"── {precision}: {', '.join(missing)} not found, skipping (export: python -m export.export_coreml --precision {precision})\n")
            continue
        # The Cache lives on the CPU: Core ML takes NumPy in and out
        runner = Runner(CoreMLStep(paths, units, DTYPES[precision]), kv, cfg, DTYPES[precision], torch.device("cpu"))
        tokens = runner.greedy(config.PARITY_PROMPT)

        print(f"── {name} {precision} ({units.name}), {len(tokens) - n_prompt} new tokens\n{tokenizer.decode(tokens[n_prompt:])}\n")

        np.save(config.PARITY_DIR / f"{name}_tokens_{precision}.npy", np.array(tokens))
        # Row i is the prediction for generated token i, teacher-forced on ref_tokens
        np.save(config.PARITY_DIR / f"{name}_logits_{precision}.npy", runner.teacher_forced(config.PARITY_PROMPT, ref_tokens))
        del runner
