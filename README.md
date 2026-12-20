# Qwen3-0.6B on Core ML with a KV cache, attention sinks and a sliding window

A hand-written PyTorch implementation of Qwen3-0.6B (no `transformers`), exported to Core ML as two models:
**prefill** (variable prompt length) and **decode** (one token, static shapes). Decode runs on the Apple Neural Engine.
Every conversion is checked with teacher-forced logit parity against the PyTorch fp32 model.

```
qwen3.py / qwen_safe.py ──trace──▶ Core ML prefill (T = 1…2048)  ─┐
                                    Core ML decode  (T = 1, static) ├─▶ utils.Cache orchestrates: prefill once,
utils.Cache: 4 sink tokens + a 512-token sliding window K/V ───────┘   then one decode step per token
```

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

**Speed** (ms per generated token):

| | ms / token |
|---|---|
| No cache, 21-token context: Core ML fp16 (GPU) | 16.9 |
| No cache, 21-token context: PyTorch fp32 (CPU) | 95.9 |
| KV decode, any position: Core ML fp32 (GPU) / fp16 (ALL) | 32.6 / 33.0 |
| KV decode, any position: Core ML fp16 (Neural Engine) | 40.2 |
| KV decode, any position: PyTorch fp16 (MPS) | 42.5 |
| **No cache vs KV at an 874–985-token context, Core ML fp16** | **537 vs 38.5** |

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

**Open:** each decode step takes ~38 ms in Python against a 17.9 ms Neural Engine pass, because the 512-token K/V is
copied in and out every step. A stateful Core ML model (`ct.StateType`) should remove that. Also open: prefill on the
Neural Engine (fixed-size chunks), and int8/int4 weights (decode is memory-bandwidth-bound).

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
