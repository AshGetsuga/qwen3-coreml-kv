"""Sliding-window parity: PyTorch vs Core ML (same precision, both with the KV cache) on a prompt longer than the window.

Run (from repo root):  python -m parity.parity_window_check [--precision fp32|fp16] [--new-tokens 128]
Outputs: results/parity/window_{torch-kv,coreml-kv}_{tokens,logits}_<precision>.npy and results/parity_window_<precision>.txt

The prompt ("Summarize the following passage" + parity/long_prompt.txt, Julius Caesar 3.2) is longer than
utils.Cache.WINDOW_SIZE. So decode slides from its FIRST step: every decode call attends to the SINK first prompt tokens
plus the most recent cached tokens, and the middle of the prompt is already evicted. The short parity prompt never
reaches the window (21 + 64 tokens < 512), so this is the only parity check that exercises the sliding path.

Both models run the same windowed algorithm, so they should agree as closely as in the short-prompt parity. They are
NOT compared with a no-cache (full attention) model here: that one sees the whole prompt and is supposed to differ.
1. PyTorch greedy-decodes the summary: its tokens are the reference sequence.
2. Core ML greedy-decodes independently: its text and first divergent token are reported.
3. Both are teacher-forced on the PyTorch sequence: per-position logit diff, RMSE, argmax agreement.
"""
import argparse
import gc
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

import config
import tokenizer
from infer import CoreMLStep, Runner, torch_step
from load_weights import load_qwen3
from qwen3 import Qwen3Config
from utils import Cache, chat_ids

PROMPT_FILE = Path(__file__).parent / "long_prompt.txt"
INSTRUCTION = "Summarize the following passage:\n\n"
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}
TORCH_DEVICES = {"fp32": "cpu", "fp16": "mps"}                                     # as parity.pred_pytorch
COREML_UNITS = {"fp32": ct.ComputeUnit.ALL, "fp16": ct.ComputeUnit.CPU_AND_NE}     # as parity.pred_coreml
COMPILED_DIR = config.ROOT / "export" / "compiled"


def coreml_paths(precision):
    '''Compiled models (fast load, as the benchmarks use); fall back to the .mlpackage if not compiled.'''
    paths = {}
    for s in config.STAGES:
        pkg = config.MLPACKAGE_PATHS[precision, s]
        compiled = COMPILED_DIR / f"{pkg.stem}.mlmodelc"
        paths[s] = compiled if compiled.exists() else pkg
        if not paths[s].exists():
            raise SystemExit(f"{pkg.name} not found: python -m export.export_coreml --precision {precision}")
    return paths


def run(runner, prompt, new_tokens, ref_tokens=None):
    '''Greedy tokens (stop token kept), then logits teacher-forced on ref_tokens (default: this run's own tokens).'''
    tokens = runner.greedy(prompt, new_tokens)
    logits = runner.teacher_forced(prompt, tokens if ref_tokens is None else ref_tokens)
    return tokens, logits


def report(torch_tokens, coreml_tokens, torch_logits, coreml_logits, n_prompt):
    lines = []
    gen_t, gen_c = torch_tokens[n_prompt:], coreml_tokens[n_prompt:]
    first = next((i for i, (a, b) in enumerate(zip(gen_t, gen_c)) if a != b), None)
    if first is None and len(gen_t) == len(gen_c):
        lines.append(f"greedy tokens : identical ({len(gen_t)} generated tokens)")
    else:
        first = min(len(gen_t), len(gen_c)) if first is None else first
        lines.append(f"greedy tokens : first divergence at generated token {first} "
                     f"(PyTorch {len(gen_t)} tokens, Core ML {len(gen_c)})")

    err = np.abs(torch_logits.astype(np.float32) - coreml_logits.astype(np.float32))
    per_pos = err.max(-1)
    am_t, am_c = torch_logits.argmax(-1), coreml_logits.argmax(-1)
    agree = (am_t == am_c)
    lines.append(f"logits        : |diff| mean {err.mean():.3e} · max {err.max():.3e} (position {int(per_pos.argmax())})"
                 f" · RMSE {np.sqrt((err ** 2).mean()):.3e}")
    lines.append(f"                argmax agreement {100 * agree.mean():.1f}% ({int(agree.sum())}/{len(agree)})")
    # Drift check: if the window handling diverged, the error would grow with position, not stay flat
    lines.append(f"                max |diff| by quarter of the generation: "
                 + " · ".join(f"{q.max():.2e}" for q in np.array_split(per_pos, 4) if len(q)))
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--precision", default="fp32", choices=DTYPES)
    parser.add_argument("--new-tokens", type=int, default=128, help="max greedy tokens (stops early at a stop token)")
    args = parser.parse_args()
    p, dtype = args.precision, DTYPES[args.precision]

    cfg = Qwen3Config.from_json(config.WEIGHTS_DIR / "config.json")
    prompt = INSTRUCTION + PROMPT_FILE.read_text().strip()
    n_prompt = len(chat_ids(prompt))
    window, sink = Cache.WINDOW_SIZE, Cache.SINK
    if n_prompt <= window:
        parser.error(f"prompt is {n_prompt} tokens, not longer than the window ({window}): it would not slide")
    assert n_prompt + args.new_tokens < config.CONTEXT_LEN, "prompt + new tokens run past CONTEXT_LEN"

    header = [f"Sliding-window parity ({p}): prompt {n_prompt} tokens > window {window} (sink {sink}), "
              f"up to {args.new_tokens} new tokens",
              f"Decode attends to prompt tokens 0..{sink - 1} + the last {window - sink} tokens: "
              f"prompt tokens {sink}..{n_prompt - (window - sink) - 1} are evicted before the first decode step"]
    print("\n".join(header) + "\n")

    # 1. PyTorch (reference sequence). Freed before Core ML loads.
    device = TORCH_DEVICES[p] if (TORCH_DEVICES[p] != "mps" or torch.backends.mps.is_available()) else "cpu"
    model = load_qwen3(weights_dir=config.WEIGHTS_DIR, dtype=dtype, device=device)
    torch_tokens, torch_logits = run(Runner(torch_step(model), True, cfg, dtype, torch.device(device)), prompt, args.new_tokens)
    del model
    gc.collect()
    print(f"── torch-kv {p} ({device})\n{tokenizer.decode(torch_tokens[n_prompt:])}\n")

    # 2 + 3. Core ML: own greedy text, logits teacher-forced on the PyTorch sequence. The Cache lives on the CPU.
    units = COREML_UNITS[p]
    step = CoreMLStep(coreml_paths(p), units, dtype)
    coreml_tokens, coreml_logits = run(Runner(step, True, cfg, dtype, torch.device("cpu")), prompt, args.new_tokens, torch_tokens)
    step.release()
    print(f"── coreml-kv {p} ({units.name})\n{tokenizer.decode(coreml_tokens[n_prompt:])}\n")

    lines = report(torch_tokens, coreml_tokens, torch_logits, coreml_logits, n_prompt)
    print("\n".join(lines))

    config.PARITY_DIR.mkdir(parents=True, exist_ok=True)
    for name, tokens, logits in (("torch-kv", torch_tokens, torch_logits), ("coreml-kv", coreml_tokens, coreml_logits)):
        np.save(config.PARITY_DIR / f"window_{name}_tokens_{p}.npy", np.array(tokens))
        np.save(config.PARITY_DIR / f"window_{name}_logits_{p}.npy", logits)
    out = config.RESULTS_DIR / f"parity_window_{p}.txt"
    out.write_text("\n".join(header + ["", f"torch-kv ({device}) vs coreml-kv ({units.name})"] + lines) + "\n")
    print(f"\nSaved → {out.relative_to(config.ROOT)}")
