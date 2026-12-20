"""Raw differences between the models (PyTorch / Core ML × fp32 / fp16, each with and without KV cache), every pair
that has results, no tolerances. Ported from mlx parity/compare.py.

Run (after parity.pred_pytorch and parity.pred_coreml):  python -m parity.compare
Outputs: results/parity_raw.txt

Logit row i predicts generated token i (sequence position n_prompt + i). All logits are teacher-forced on the PyTorch
fp32 sequence, so every model sees the same input.
"""
import io
from contextlib import redirect_stdout
from itertools import combinations

import numpy as np

import config
import tokenizer

# <framework>_<precision>; "-kv" variants come from the --kv-cache runs. Missing ones are skipped.
MODELS = [f"{fw}_{p}" for fw in ("torch", "torch-kv", "coreml", "coreml-kv") for p in ("fp32", "fp16")]


def load(model):
    framework, precision = model.split("_")
    tokens, logits = (config.PARITY_DIR / f"{framework}_{kind}_{precision}.npy" for kind in ("tokens", "logits"))
    if not (tokens.exists() and logits.exists()):
        return None
    return np.load(tokens), np.load(logits).astype(np.float32)


def compare(a, b, n_prompt):
    (tok_a, log_a), (tok_b, log_b) = a, b

    # Tokens: free-running greedy decode, so after the first divergence the sequences are unrelated
    n = min(len(tok_a), len(tok_b))
    diverged = np.flatnonzero(tok_a[:n] != tok_b[:n])
    if len(diverged):
        print(f"  tokens : first divergence at generated token {int(diverged[0]) - n_prompt} (position {int(diverged[0])})")
    elif len(tok_a) != len(tok_b):
        print(f"  tokens : identical for {n - n_prompt} generated tokens, then one stops ({len(tok_a) - n_prompt} vs {len(tok_b) - n_prompt})")
    else:
        print(f"  tokens : identical ({n - n_prompt} generated tokens)")

    # Logits: same input for both, so every row is comparable
    err = np.abs(log_a - log_b)
    am_a, am_b = log_a.argmax(-1), log_b.argmax(-1)
    differs = np.flatnonzero(am_a != am_b)
    print(f"  logits : |diff| mean {err.mean():.3e} · std {err.std():.3e} · max {err.max():.3e}"
          f" · RMSE {np.sqrt((err ** 2).mean()):.3e}")
    print(f"           argmax agreement {100 * (1 - len(differs) / len(am_a)):.1f}% ({len(am_a) - len(differs)}/{len(am_a)})")
    for i in differs[:5]:
        # Near-ties explain most fp16 argmax flips: show both models' top-2 margin at the flip
        top2 = np.sort(log_a[i])[-2:]
        print(f"           row {i}: {tokenizer.decode([int(am_a[i])])!r} vs {tokenizer.decode([int(am_b[i])])!r}"
              f"  (top-1/top-2 margin in first model: {top2[1] - top2[0]:.3f})")


if __name__ == "__main__":
    outputs = {m: o for m in MODELS if (o := load(m)) is not None}
    missing = [m for m in MODELS if m not in outputs]
    n_prompt = int(np.load(config.PARITY_DIR / "prompt_len.npy"))
    ref = outputs["torch_fp32"]

    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Prompt {config.PARITY_PROMPT!r} (chat template, {n_prompt} tokens) · "
              f"{len(ref[0]) - n_prompt} reference tokens · teacher-forced on torch_fp32\n")
        if missing:
            print(f"(missing, skipped: {', '.join(missing)})\n")
        for a, b in combinations(outputs, 2):
            print(f"{a} vs {b}")
            compare(outputs[a], outputs[b], n_prompt)
            print()
    text = buf.getvalue()
    print(text, end="")

    out_path = config.RESULTS_DIR / "parity_raw.txt"
    out_path.write_text(text)
    print(f"Saved → {out_path.relative_to(config.ROOT)}")
