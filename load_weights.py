"""Load a .safetensors checkpoint into Qwen3 without the safetensors / transformers packages.

The .safetensors format is simple:
    [8 bytes: header length N, little-endian uint64]
    [N bytes: JSON header {tensor_name: {"dtype", "shape", "data_offsets": [start, end]}, "__metadata__": {...}}]
    [raw tensor bytes; offsets are relative to the end of the header]

Memory: the file is read ONCE into a single buffer and every tensor is a zero-copy view into it.
The model is built on the "meta" device (shapes only, no memory, no random init) and the
checkpoint tensors are assigned straight into it, so nothing is allocated twice.
"""
import json
import struct
from pathlib import Path

import torch

import qwen_safe as qwen3
from qwen3 import Qwen3Config

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def read_safetensors(path):
    """Return {name: tensor} for every tensor in the file. Tensors are views into one shared buffer."""
    path = Path(path)
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        buf = bytearray(path.stat().st_size - 8 - n)  # writable, so torch can own views into it
        f.readinto(buf)
    header.pop("__metadata__", None)

    tensors = {}
    for name, info in header.items():
        start, end = info["data_offsets"]
        dtype = DTYPES[info["dtype"]]
        count = (end - start) // dtype.itemsize
        tensors[name] = torch.frombuffer(buf, dtype=dtype, count=count, offset=start).reshape(info["shape"])
    return tensors


def load_qwen3(weights_dir, dtype=torch.float32, device="cpu"):
    """Build qwen_safe.Qwen3 from <weights_dir>/config.json and load <weights_dir>/model.safetensors.
    The same model serves both modes: KV cache off = prefill over the whole sequence every step, on = prefill + decode."""
    weights_dir = Path(weights_dir)
    cfg = Qwen3Config.from_json(weights_dir / "config.json")
    with torch.device(device):  # skeleton only: no 600M-parameter random init that we'd overwrite anyway
        model = qwen3.Qwen3(cfg, dtype)

    tensors = read_safetensors(weights_dir / "model.safetensors")
    if cfg.tie_word_embeddings:
        # Qwen3-0.6B's file ALSO stores lm_head.weight as a separate (identical) copy. Ignore it and point
        # at the embedding, so the 155M-parameter matrix is converted once, not twice.
        stored = tensors.get("lm_head.weight")
        if stored is not None and not torch.equal(stored, tensors["model.embed_tokens.weight"]):
            raise ValueError("tie_word_embeddings is true but the stored lm_head differs from the embedding")
        tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"]

    expected = model.state_dict()
    missing, unexpected = set(expected) - set(tensors), set(tensors) - set(expected)
    if missing or unexpected:
        raise KeyError(f"missing: {sorted(missing)[:5]}... unexpected: {sorted(unexpected)[:5]}...")
    for name, t in tensors.items():
        if t.shape != expected[name].shape:
            raise ValueError(f"{name}: checkpoint {tuple(t.shape)} vs model {tuple(expected[name].shape)}")

    # Cast + move each tensor once, then hand it to the model as-is (assign=True: no extra copy).
    # The tied embedding is converted once and shared, so it isn't duplicated in memory.
    converted = {}
    for name, t in tensors.items():
        key = t.data_ptr()
        if key not in converted:
            converted[key] = t.to(device=device, dtype=dtype)
        tensors[name] = converted[key]
    model.load_state_dict(tensors, strict=True, assign=True)
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight  # one Parameter, as in __init__th
    return model.eval()
