# Qwen3-0.6B on Core ML with a KV cache, attention sinks and a sliding window

A hand-written PyTorch implementation of Qwen3-0.6B (no `transformers`), exported to Core ML as two models:
**prefill** (variable prompt length) and **decode** (one token, static shapes). Decode runs on the Apple Neural Engine.
Every conversion is checked with teacher-forced logit parity against the PyTorch fp32 model.

```
qwen3.py / qwen_safe.py ──trace──▶ Core ML prefill (T = 1…2048)  ─┐
                                    Core ML decode  (T = 1, static) ├─▶ utils.Cache orchestrates: prefill once,
utils.Cache: 4 sink tokens + a 512-token sliding window K/V ───────┘   then one decode step per token
```

This is the second step of a pipeline I first built on a small Shakespeare-trained GPT (MLX → PyTorch → Core ML,
[mlx-coreml-inference](https://github.com/AshGetsuga/mlx-coreml-inference)), applied here to a real open-weights LLM.

## How parity is measured

- **Reference:** the PyTorch fp32 model (CPU) greedy-decodes a chat prompt. Its token sequence is the input for every
  other model.
- **Teacher forcing:** every model predicts each position from the *same* reference prefix. One early token flip can't
  cascade, so we compare the predicted distribution at every position, not just whether the greedy text matches.
- **Metrics:** mean / max / RMSE of the absolute logit difference, and top-token (argmax) agreement. Greedy tokens are
  compared too.
- **Criterion for fp16:** Core ML fp16 should be about as far from fp32 as PyTorch fp16 is. **It isn't yet.** Its mean
  error is about 4× PyTorch fp16's with the KV cache, and about 8× without it. The top token still agrees at every
  position. A layer-by-layer comparison is the next step to find where the error comes from.

## Results (Apple M4 Pro, macOS 26.7.3, coremltools 9.0, torch 2.11)

**Parity.** All models were teacher-forced on the PyTorch fp32 sequence (64 generated tokens, chat prompt), so every
model sees the same input at every position. All 8 variants generate **identical tokens** and agree on the top token at
**every position**.

| vs PyTorch fp32 (no cache) | mean abs logit diff | max abs logit diff |
|---|---|---|
| PyTorch fp32 + KV cache | 8.2e-6 | 8.7e-5 |
| Core ML fp32 | 8.3e-6 | 1.0e-4 |
| Core ML fp32 + KV cache | 9.2e-6 | 1.0e-4 |
| PyTorch fp16 | 8.2e-3 | 8.2e-2 |
| Core ML fp16 + KV cache (Neural Engine) | 3.5e-2 | 5.2e-1 |
| Core ML fp16 (no cache) | 6.7e-2 | 6.4e-1 |

**Sliding-window parity** (`parity/parity_window_check.py`). An 874-token prompt (Julius Caesar, Act 3 Scene 2) is longer
than the window, so decode slides from its first step. PyTorch vs Core ML, both with the KV cache:
- fp32: identical 110-token summary, max logit diff 1.1e-4.
- fp16: top token agrees at 99.1% of positions. The error doesn't grow with position.

**Speed** (mean ms per generated token). Every call is timed two ways:
- **model**: the model call alone. That's Core ML `predict()`, which includes Core ML's own input/output copies, or the
  PyTorch forward pass with the GPU synchronized.
- **full step**: the whole Python call, including the `Cache` bookkeeping and the torch↔NumPy conversions.

The model column is the inference number. The gap between the two is what this Python harness costs; an app that
builds the window in place would avoid most of it.

| | model | full step |
|---|---|---|
| No cache, 21-token context: Core ML fp16 (GPU) | 16.5 | 17.0 |
| No cache, 21-token context: Core ML fp32 (ALL) | 18.5 | 18.9 |
| No cache, 21-token context: PyTorch fp32 (CPU) | 92.5 | 92.7 |
| KV decode, any position: Core ML fp32 (ALL) | **19.9** | 34.1 |
| KV decode, any position: Core ML fp16 (ALL) | 25.7 | 31.8 |
| KV decode, any position: Core ML fp16 (Neural Engine) | 35.6 | 42.5 |
| KV decode, any position: PyTorch fp16 / fp32 (MPS) | 43.1 / 44.1 | 43.6 / 44.7 |
| **No cache vs KV at an 874–985-token context, Core ML fp16** | — | **537 vs 38.5** |

- **Most of the decode cost sits inside `predict()`, not in Python.** On the Neural Engine, `predict()` takes 35.6 ms,
  but the Instruments trace shows the hardware busy for only 17.9 ms. The rest is spent moving the 512-slot K/V cache
  (2 × 28 MB in fp16) in and out on every step. A stateful KV cache (`ct.StateType`) should remove most of that.
- **The Python overhead grows with the bytes copied:** about 6 ms per step in fp16 and 14–16 ms in fp32.
- **Open question: fp16 decode `predict()` is slower than fp32** (25.7 vs 19.9 ms), while fp16 prefill is faster. My
  guess is the coremltools Python conversion of large fp16 arrays; I haven't checked it yet.
- **PyTorch on MPS at 21 tokens is unstable from run to run** (e.g. fp16 min 34 ms, median 101 ms), so those rows
  aren't used for comparisons. Raw times for every call are in `results/*.json`.

![No cache vs KV decode on the long prompt: time per token and divergence](docs/decode_vs_prefill.png)

Decode time is flat across 600 steps, including after the window starts sliding, because the decode shapes are fixed.
At very short contexts, a full no-cache pass is cheaper than a decode step padded to 512. The KV cache pays off as the
context grows: about 14× at ~900 tokens.

## Findings

1. **"CPU_AND_NE" doesn't mean it runs on the Neural Engine.** `MLComputePlan` placed 2873 of 2875 ops on the
   Neural Engine, yet an Instruments trace showed **zero** Neural Engine inference events. The work ran in `libBNNS` on the CPU.
   The decode inputs had variable shapes (a K/V cache that grew every step). After re-exporting decode with **static shapes**,
   310 of 310 decode passes ran on the Neural Engine, at 17.9 ms each. The same change took GPU decode from 111 ms to 33.8 ms.
2. **A static shape needs a fixed-size cache, so: attention sinks plus a sliding window.** Decode always attends to the
   first 4 tokens (the attention sinks of StreamingLLM, Xiao et al. 2023) plus the last 508 cached tokens. The `Cache` is
   checked against an independent exact implementation over 599 decode steps (max diff 2.9e-5; that test isn't in
   the repo yet). `parity/parity_window_check.py` checks PyTorch against Core ML on the sliding path.
3. **The window has a visible cost.** On the long prompt, Brutus's speech is evicted before the first decode step. The
   windowed model's summary opens with "Brutus and Cassius argue…", but Cassius never speaks in the passage. The full-attention
   model strongly disagrees at that token (KL divergence 10 nats, against a median of 0.06; bottom panel of the chart).
4. **fp16 RMSNorm overflow.** From layer 23, Σx² exceeds fp16's maximum (65504), so `rsqrt(inf) = 0` and the logits are
   all zeros. The fix uses RMSNorm's scale invariance: divide by max|x| first.
5. **fp16 RoPE.** Building the RoPE tables in fp16 breaks: θ = 1e6 is above fp16's maximum, and large angles lose
   precision. Fix: compute in fp32 and cast only the cos/sin outputs.
6. **Tracing bakes values and shapes into the graph.** A `.item()` becomes a constant, and a traced reshape can freeze a
   shape. The export asserts traced == eager on **two prompts of different lengths**, which catches both.
7. **Load `.mlmodelc`, not `.mlpackage`.** Loading an `.mlpackage` compiles it into a new temporary directory each time.
   The hardware-compile cache is keyed by that path, so it never hits, and adds about 1.4 GB per load. A compiled model at
   a fixed path loads in 65 ms instead of 14.6 s (`export/compile_coreml.py`).

## Next

- **Remove the per-step K/V copies.** Each decode step takes ~38 ms in Python against a 17.9 ms Neural Engine pass,
  because the 512-token K/V is copied in and out every step. A stateful Core ML model (`ct.StateType`) should fix that.
- **Prefill on the Neural Engine.** Prefill is compute-bound, which suits the Neural Engine, but it needs a fixed shape
  (fixed-size chunks).
- **int8 / int4 weights.** At batch 1, decode is memory-bandwidth-bound, so fewer weight bytes should mean faster tokens.
- **Track down the extra fp16 error** in Core ML, layer by layer.
- **Larger Qwen3 models** (1.7B first). The model code reads its configuration from `config.json`.
- **Speculative decoding:** the 0.6B model drafts on the Neural Engine and a larger Qwen3 verifies. That needs a third
  export, a verify model that scores k draft tokens in one pass.
- **A native Swift app** that runs the compiled models (in progress).

## Design notes

- **Why two models.** Prefill takes T tokens and no cache; decode takes 1 token plus the cache. A traced graph has
  exactly one input signature, so each stage is its own model. Prompt length is flexible through a `RangeDim` on
  prefill (1–2048 tokens).
- **Without a cache, generating each token *is* a prefill** over the whole context so far. Its cost grows with the
  context, while a KV decode step costs the same at every position.
- **Why 4 sinks and a 512 window.** StreamingLLM found about 4 sink tokens to be enough. With a chat template, those
  are always template tokens. A 512-token K/V is about 57 MB in fp16 (28 layers × 8 KV heads × 128 dims × 2 bytes ×
  2, per token: 112 KB). That's about 5% on top of the ~1.2 GB of weights each decode step reads. Prompts can be up to
  2048 tokens (`config.CONTEXT_LEN`); decode always attends to 4 + 508 of them.
- **A fixed window means fixed cost, not lower cost.** The cache is padded to 512 with masked slots, so the 30th token
  costs the same as the 500th. Anything older than 512 tokens is gone, apart from the sinks.
- **RoPE is applied before caching**, so positions are absolute. Long sessions are bounded by the positions the model
  was trained on (`max_position_embeddings` = 40960), not by the window.
- **The sinks and window are class attributes** (`Cache.SINK`, `Cache.WINDOW_SIZE`). Changing the window changes the
  decode model's input shapes, so re-export decode afterwards.

## Practical notes

- **Keep one Core ML model in memory at a time in Python.** Holding the prefill and decode models together has
  segfaulted. `infer.CoreMLStep` loads a stage on first use and releases the other.
- **The hardware-compile cache is per process name, machine and OS version**, under `~/Library/Caches/<process>/`.
  The first load of a compiled model on a new machine still takes ~15 s.
- **Check where the model actually runs with Instruments** (the Core ML template plus the Neural Engine instrument),
  not just with the compute plan. Count the Neural Engine inference events and the CPU time spent in `libBNNS`.

## Run it

Requires Python 3.12, `torch`, `coremltools` 9.0, `numpy` and `regex`.

```bash
# 1. Weights: config.json, model.safetensors, tokenizer.json from huggingface.co/Qwen/Qwen3-0.6B
#    into weights/qwen3-0.6b/

# 2. Export (validates traced == eager, then converts) and compile
python -m export.export_coreml --precision fp16           # also: --precision fp32, --generate
python -m export.compile_coreml --mlpackage "export/Qwen3:0.6b_fp16_prefill.mlpackage" --output export/compiled
python -m export.compile_coreml --mlpackage "export/Qwen3:0.6b_fp16_decode.mlpackage"  --output export/compiled

# 3. Parity
python -m parity.pred_pytorch && python -m parity.pred_pytorch --kv-cache
python -m parity.pred_coreml  && python -m parity.pred_coreml --kv-cache
python -m parity.compare                                   # → results/parity_raw.txt
python -m parity.parity_window_check --precision fp32      # → results/parity_window_fp32.txt

# 4. Benchmarks
python -m bench.bench_coreml --kv-cache --iters 600
python -m bench.bench_pytorch --kv-cache --iters 600
python -m bench.summary                                    # → results/bench_summary.txt
```

## Layout

| Path | What |
|---|---|
| `qwen3.py` | Config, RMSNorm, RoPE, MLP, and the no-cache model |
| `qwen_safe.py` | The traceable model used for export: `forward(tokens, k_cache, v_cache, cos, sin, mask)` |
| `utils.py` | `Cache`: prefill/decode orchestration, sinks + sliding window, masks |
| `load_weights.py`, `tokenizer.py` | safetensors loader and BPE tokenizer, without HF libraries |
| `infer.py` | Greedy decoding / teacher forcing / timing loops shared by `parity/` and `bench/` |
| `export/` | Trace + convert, compile, and Core ML generation |
| `parity/`, `bench/`, `results/` | Checks, benchmarks and their outputs |

The model is Qwen3-0.6B by the Qwen team (Apache 2.0); the weights aren't included here.
