"""Validated export: qwen_safe -> torch.jit.trace -> two Core ML .mlpackages, prefill (variable T) and decode
(static shapes: T = 1 over a fixed sink + sliding window of utils.Cache.WINDOW_SIZE K/V).
Run: python -m export.export_coreml [--precision fp16|fp32] [--prompt "..."] [--check-prompt "..."] [--no-save]
                                    [--generate [--decode-steps N]] [--layerwise]

The model is traced on REAL inputs from the Cache orchestrator, and traced == eager is asserted before converting.
Two steps, driven by the Cache exactly as generation drives it:
    1. Prefill: cache.get() -> trace -> assert traced == eager -> convert -> cache.update(next token, K, V)
    2. Decode : cache.get() -> trace -> assert traced == eager -> convert
At each step the traced module is also checked on a second prompt of a DIFFERENT length. A trace can bake
shapes/values from its example inputs (e.g. the [8, 512, 128] reshape); checking only on the trace inputs can't catch that.
The Core ML model is then compared to eager on the trace inputs (reported, not asserted: fp16 Core ML won't be bit-exact).
--generate : afterwards, run prefill + N greedy decode steps (default 20) with the eager, traced and Core ML models
             on the trace prompt, each with its own fresh Cache, and print the generated text of each.
--layerwise: debug only. Converts with the first 1, 2, ... N decoder layers and stops at the first N that fails. Saves nothing.
"""
import argparse
import contextlib
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import coremltools as ct

import config
import tokenizer
from load_weights import load_qwen3
from qwen3 import Qwen3Config
from utils import Cache

EXPORT_DIR = Path(__file__).parent
WEIGHTS_DIR = config.WEIGHTS_DIR
LOG_DIR = EXPORT_DIR / "logs"
PRECISIONS = {"fp16": ct.precision.FLOAT16, "fp32": ct.precision.FLOAT32}
TORCH_PRECISIONS = {"fp16": torch.float16, "fp32": torch.float32}
NP_PRECISIONS = {"fp16": np.float16, "fp32": np.float32}
MAX_TOK_LEN = config.CONTEXT_LEN
STAGES = config.STAGES

TRACE_PROMPT = "Write a python function to multiply 2 floats"
CHECK_PROMPT = "Explain how a transformer uses attention to model long range dependencies in text"  # 26 tokens vs 21
INPUT_NAMES = ("token_ids", "k_cache", "v_cache", "cos", "sin", "mask")
OUTPUT_NAMES = ("logits", "k_cache_out", "v_cache_out")
DECODE_STEPS = 20
DEVICE = "mps"


@contextlib.contextmanager
def log_to_file(path):
    '''
    Send everything written to stdout/stderr inside the block to `path` instead of the terminal:
    prints, TracerWarnings, tqdm progress bars, coremltools logging, and C-level output from the Core ML compiler.
    Redirects the OS file descriptors 1 and 2, since Python-level redirect_stdout misses output from C/ObjC code.
    The terminal is restored on exit, even on an exception, so tracebacks raised from the block still print.
    '''
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    sys.stdout.flush(); sys.stderr.flush()
    saved_out, saved_err = os.dup(1), os.dup(2)
    with open(path, "w") as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
        try:
            yield path
        finally:
            sys.stdout.flush(); sys.stderr.flush()
            os.dup2(saved_out, 1)
            os.dup2(saved_err, 2)
            os.close(saved_out)
            os.close(saved_err)


def out_path(precision, stage):
    return config.MLPACKAGE_PATHS[precision, stage]


# ── Inputs ────────────────────────────────────────────────────────────────────
def ct_inputs(stage, cfg, precision, n_layers = None):
    '''CoreML input specs. Prefill: T is a RangeDim. Decode: all static, T = 1 and KV length = Cache.WINDOW_SIZE.'''
    L, H, D = n_layers or cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim
    fdt = NP_PRECISIONS[precision]
    if stage == "prefill":
        T = ct.RangeDim(lower_bound = 1, upper_bound = MAX_TOK_LEN)
        tok_shape, kv_shape = (1, T), (L, H, T, D)
        rope_shape, mask_shape = (1, T, D), (T, T)
    else:
        W = Cache.WINDOW_SIZE   # static: sink + sliding window, padded with masked zeros until the window fills
        tok_shape, kv_shape = (1, 1), (L, H, W, D)
        rope_shape, mask_shape = (1, 1, D), (1, W + 1)   # + 1: the current token's K/V, appended inside the model
    return [
        ct.TensorType(name = "token_ids", shape = ct.Shape(tok_shape),  dtype = np.int32),
        ct.TensorType(name = "k_cache",   shape = ct.Shape(kv_shape),   dtype = fdt),
        ct.TensorType(name = "v_cache",   shape = ct.Shape(kv_shape),   dtype = fdt),
        ct.TensorType(name = "cos",       shape = ct.Shape(rope_shape), dtype = fdt),
        ct.TensorType(name = "sin",       shape = ct.Shape(rope_shape), dtype = fdt),
        ct.TensorType(name = "mask",      shape = ct.Shape(mask_shape), dtype = fdt),
    ]


def new_cache(prompt: str, cfg, precision: str):
    return Cache(input = prompt, context_len = MAX_TOK_LEN, dtype = TORCH_PRECISIONS[precision],
                 device = torch.device(DEVICE), qwen_config = cfg)


def stage_inputs(cache: Cache, stage: str):
    '''
    (tokens, k_cache, v_cache, cos, sin, mask) for the Cache's current step, cloned so no call can alias its buffers.
    Decode: the Cache returns cos/sin (D,) and a (1, WINDOW_SIZE + 1) mask; the decode model takes (1, 1, D) and (1, WINDOW_SIZE + 1).
    '''
    assert cache.prefill == (stage == "prefill"), f"Cache is not at the {stage} step"
    x, k, v, cos, sin, mask = (t.clone() for t in cache.get())
    if stage == "decode":
        cos, sin, mask = cos.reshape(1, 1, -1), sin.reshape(1, 1, -1), mask.reshape(1, -1)
    return x, k, v, cos, sin, mask


def to_np(t: torch.Tensor, dtype) -> np.ndarray:
    '''Core ML predict takes NumPy, not torch tensors.'''
    return t.detach().cpu().numpy().astype(dtype)


# ── Conversion ────────────────────────────────────────────────────────────────
def convert(traced, cfg, stage: str, precision: str, n_layers = None):
    '''Traced module -> Core ML model (not saved). n_layers: size of the KV cache's layer dim (default: all layers).'''
    return ct.convert(
        traced,
        inputs = ct_inputs(stage, cfg, precision, n_layers),
        outputs = [ct.TensorType(name = "logits", dtype = np.float32),
                   ct.TensorType(name = "k_cache_out", dtype = NP_PRECISIONS[precision]),
                   ct.TensorType(name = "v_cache_out", dtype = NP_PRECISIONS[precision])],
        minimum_deployment_target = ct.target.macOS13,
        compute_units = ct.ComputeUnit.ALL,
        compute_precision = PRECISIONS[precision]
    )


# ── Checks ────────────────────────────────────────────────────────────────────
def assert_equal(label: str, traced_out, eager_out):
    '''Traced and eager run the same ops on the same device: outputs must be bit-identical.'''
    for name, a, b in zip(OUTPUT_NAMES, traced_out, eager_out):
        assert a.shape == b.shape, f"[{label}] {name}: traced shape {tuple(a.shape)} != eager shape {tuple(b.shape)}"
        if not torch.equal(a, b):
            diff = (a.float() - b.float()).abs().max().item()
            raise AssertionError(f"[{label}] {name}: traced != eager (max |diff| = {diff:.3e})")
    print(f"[{label}] traced == eager: logits {tuple(eager_out[0].shape)}, K/V {tuple(eager_out[1].shape)}")


def report_coreml(label: str, mlmodel, inputs, eager_out, precision: str):
    '''Core ML vs eager on the same inputs. Printed only: argmax agreement and max |diff| per output.'''
    fdt = NP_PRECISIONS[precision]
    feed = {name: to_np(t, np.int32 if name == "token_ids" else fdt) for name, t in zip(INPUT_NAMES, inputs)}
    out = mlmodel.predict(feed)

    eager_tok = int(eager_out[0][0].float().argmax())
    coreml_tok = int(out["logits"][0].argmax())
    print(f"[{label}] Core ML next token {coreml_tok} vs eager {eager_tok} -> {'MATCH' if coreml_tok == eager_tok else 'MISMATCH'}")
    for name, ref in zip(OUTPUT_NAMES, eager_out):
        got = out[name].astype(np.float32)
        ref = ref.cpu().float().numpy()
        if got.shape != ref.shape:
            print(f"    {name:12s} SHAPE MISMATCH: Core ML {got.shape} vs eager {ref.shape}")
            continue
        print(f"    {name:12s} Core ML {got.shape} vs eager {ref.shape}   max |diff| = {np.abs(got - ref).max():.3e}   nan: {np.isnan(got).any()}   inf: {np.isinf(got).any()}")


# ── One stage: trace -> assert -> convert -> advance the Caches ───────────────
def validate_stage(model, cfg, stage: str, caches: list, precision: str, save: bool):
    '''caches[0] provides the trace inputs; every other Cache checks that the trace generalizes to other lengths.'''
    with torch.no_grad():
        all_inputs = [stage_inputs(c, stage) for c in caches]
        eager_outs = [model(*inp) for inp in all_inputs]

        print("-" * 50)
        print(f"[{stage}] tracing on the Cache inputs (T = {all_inputs[0][0].shape[1]}, KV length = {all_inputs[0][1].shape[2]})")
        traced = torch.jit.trace(model, all_inputs[0], check_trace = False)  # example inputs = ONE tuple

        for i, (inp, eager_out) in enumerate(zip(all_inputs, eager_outs)):
            label = f"{stage} | {'trace prompt' if i == 0 else 'check prompt'} | T = {inp[0].shape[1]}, KV = {inp[1].shape[2]}"
            assert_equal(label, traced(*inp), eager_out)

    log = LOG_DIR / f"{precision}_{stage}_validation.log"
    print(f"[{stage}] converting... logs -> {log}")
    try:
        with log_to_file(log):
            mlmodel = convert(traced, cfg, stage, precision)
    except Exception:
        print(f"[{stage}] conversion FAILED. Full log: {log}")
        raise

    report_coreml(f"{stage} | Core ML vs eager", mlmodel, all_inputs[0], eager_outs[0], precision)

    if save:
        path = out_path(precision, stage)
        mlmodel.save(str(path))
        print(f"[{stage}] saved to {path}")

    # Advance every Cache with its own eager outputs (greedy token + this step's K/V), as generation would
    for cache, (logits, k, v) in zip(caches, eager_outs):
        cache.update(logits.argmax(dim = -1), k, v)

    return traced, mlmodel


# ── Debug: find the first decoder layer that fails to convert ────────────────
def export_layerwise(model, cfg, precision: str, prompt: str):
    '''
    For each stage, trace + convert the model truncated to its first n decoder layers, n = 1 .. L, on the Cache
    inputs with K/V sliced to n layers. Stops a stage at the first n that fails and prints the traceback. Nothing is saved.
    '''
    # Inputs for both stages from the FULL model: prefill, then advance the Cache to its decode step
    cache = new_cache(prompt, cfg, precision)
    with torch.no_grad():
        inputs = {"prefill": stage_inputs(cache, "prefill")}
        logits, k, v = model(*inputs["prefill"])
        cache.update(logits.argmax(dim = -1), k, v)
        inputs["decode"] = stage_inputs(cache, "decode")

    all_layers = model.model.layers
    try:
        for stage in STAGES:
            for n in range(1, len(all_layers) + 1):
                model.model.layers = all_layers[:n]  # ModuleList slice -> ModuleList sharing the same layer modules
                x, k, v, cos, sin, mask = (t.clone() for t in inputs[stage])
                log = LOG_DIR / f"{precision}_{stage}_layers{n}.log"
                try:
                    with log_to_file(log):
                        with torch.no_grad():
                            traced = torch.jit.trace(model, (x, k[:n], v[:n], cos, sin, mask), check_trace = False)
                        convert(traced, cfg, stage, precision, n_layers = n)
                except Exception:
                    traceback.print_exc()
                    print(f"[{stage}] FAILED with {n} layer(s): first failure at layer index {n - 1}. Full log: {log}")
                    break
                print(f"[{stage}] OK with {n} layer(s)")
            else:
                print(f"[{stage}] all {len(all_layers)} layers converted")
    finally:
        model.model.layers = all_layers


# ── Generation: prefill + N decode steps through any backend ──────────────────
def coreml_runner(mlmodel, precision: str):
    '''Wrap a Core ML model as inputs tuple -> (logits, K, V) torch tensors, the same interface as the torch models.'''
    fdt, dtype = NP_PRECISIONS[precision], TORCH_PRECISIONS[precision]
    def run(*inputs):
        feed = {name: to_np(t, np.int32 if name == "token_ids" else fdt) for name, t in zip(INPUT_NAMES, inputs)}
        out = mlmodel.predict(feed)
        return (torch.from_numpy(out["logits"]),
                torch.from_numpy(out["k_cache_out"]).to(dtype),
                torch.from_numpy(out["v_cache_out"]).to(dtype))
    return run


def generate(prefill_fn, decode_fn, prompt: str, cfg, precision: str, decode_steps: int):
    '''Greedy: 1 prefill step + up to `decode_steps` decode steps, driven by a fresh Cache. Returns (token ids, stop reason).'''
    cache = new_cache(prompt, cfg, precision)
    generated = []
    with torch.no_grad():
        for step in range(decode_steps + 1):
            stage = "prefill" if step == 0 else "decode"
            logits, k, v = (prefill_fn if stage == "prefill" else decode_fn)(*stage_inputs(cache, stage))
            next_id = int(logits[0].float().argmax())
            if next_id in tokenizer.STOP_IDS:
                return generated, "STOP"
            generated.append(next_id)
            cache.update(torch.tensor([next_id]), k, v)
    return generated, "MAX"


def run_generation(model, traced, mlmodels, prompt: str, cfg, precision: str, decode_steps: int):
    '''Same prompt through eager, traced and Core ML; prints each text and whether its tokens match eager.'''
    backends = {
        "PyTorch (eager)": (model, model),
        "Traced":          (traced["prefill"], traced["decode"]),
        "Core ML":         (coreml_runner(mlmodels["prefill"], precision), coreml_runner(mlmodels["decode"], precision)),
    }
    print("=" * 50)
    print(f"Generation: prefill + {decode_steps} decode steps\nUser: {prompt}")
    reference = None
    for name, (prefill_fn, decode_fn) in backends.items():
        ids, reason = generate(prefill_fn, decode_fn, prompt, cfg, precision, decode_steps)
        reference = ids if reference is None else reference
        match = "reference" if ids is reference else ("tokens MATCH eager" if ids == reference else "tokens DIFFER from eager")
        print("-" * 50)
        print(f"[{name}] {len(ids)} tokens, stop: {reason}, {match}")
        print(f"{tokenizer.decode(ids)}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main(precision: str, trace_prompt: str, check_prompt: str, save: bool, gen: bool, decode_steps: int, layerwise: bool):
    dtype = TORCH_PRECISIONS[precision]
    model = load_qwen3(weights_dir = WEIGHTS_DIR, dtype = dtype).to(DEVICE)  # qwen_safe, eval mode
    cfg = Qwen3Config.from_json(WEIGHTS_DIR / "config.json")
    print(f"Loaded weights from {WEIGHTS_DIR} ({precision})")

    if layerwise:
        export_layerwise(model, cfg, precision, trace_prompt)
        return

    caches = [new_cache(p, cfg, precision) for p in (trace_prompt, check_prompt)]
    assert caches[0].prompt_len != caches[1].prompt_len, \
        "Trace and check prompts must have different token lengths, or baked shapes go undetected"
    print(f"Prompt lengths: trace {caches[0].prompt_len}, check {caches[1].prompt_len}")

    # Step 1: Prefill, Step 2: Decode. The Cache flips from prefill to decode inside validate_stage's update.
    traced, mlmodels = {}, {}
    for stage in STAGES:
        traced[stage], mlmodels[stage] = validate_stage(model, cfg, stage, caches, precision, save)

    print("-" * 50)
    print("Prefill and decode: traced == eager on both prompts.")
    print(f"Prefill: token_ids (1, T)  k/v_cache (L, H, T, D)  cos/sin (1, T, D)  mask (T, T)   T in [1, {MAX_TOK_LEN}]")
    print(f"Decode : token_ids (1, 1)  k/v_cache (L, H, {Cache.WINDOW_SIZE}, D)  cos/sin (1, 1, D)  mask (1, {Cache.WINDOW_SIZE + 1})   all static (sink {Cache.SINK})")
    print(f"Outputs: logits (1, Vocab) float32, k_cache_out, v_cache_out")

    if gen:
        run_generation(model, traced, mlmodels, trace_prompt, cfg, precision, decode_steps)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", choices = PRECISIONS, default = "fp16")
    parser.add_argument("--prompt", default = TRACE_PROMPT, help = "prompt whose Cache inputs are used for tracing")
    parser.add_argument("--check-prompt", default = CHECK_PROMPT, help = "prompt of a different length, to check the trace generalizes")
    parser.add_argument("--no-save", action = "store_true", help = "validate and convert, but don't overwrite the .mlpackages")
    parser.add_argument("--generate", action = "store_true", help = "after export, generate with eager, traced and Core ML models and print the text")
    parser.add_argument("--decode-steps", type = int, default = DECODE_STEPS, help = "decode steps after prefill for --generate")
    parser.add_argument("--layerwise", action = "store_true", help = "debug: convert with 1..N decoder layers, stop at first failure, save nothing")
    args = parser.parse_args()
    main(args.precision, args.prompt, args.check_prompt, save = not args.no_save, gen = args.generate,
         decode_steps = args.decode_steps, layerwise = args.layerwise)
