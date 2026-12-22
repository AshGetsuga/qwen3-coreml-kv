"""Benchmark PyTorch Qwen3 (qwen_safe) latency across devices (cpu/mps) and precisions (fp32/fp16).

Same work as the Core ML benchmark (see infer.Runner.timed_calls):
    KV cache off: each timed call is a prefill over the whole parity prompt, logits for the last position.
    KV cache on : the prompt is prefilled once (untimed); each timed call is ONE decode step + its Cache update.
Each call is timed twice: 'full' = the whole Python call (Cache.get/update, logits to NumPy, forward) and
'model' = the forward pass alone (MPS synchronized). 'overhead' = full - model is the Python harness's cost.
Run (from repo root):  python -m bench.bench_pytorch [--configs cpu:fp32 mps:fp32 mps:fp16] [--precision fp16 fp32] [--warmup 10] [--iters 100] [--kv-cache]
Outputs: results/bench_pytorch.{txt,csv,json}  (bench_pytorch_kv.* with --kv-cache)
"""
import argparse
import io
import time
from contextlib import redirect_stdout
from datetime import datetime

import torch

import config
from bench.common import MODEL_STATS, STATS, machine_info, print_table, save, section, timing_cells, timing_headers, timing_stats
from infer import Runner, torch_step
from load_weights import load_qwen3
from qwen3 import Qwen3Config
from utils import chat_ids

DTYPES = {'fp32': torch.float32, 'fp16': torch.float16}
# cpu:fp16 is left out by default: PyTorch's CPU fp16 kernels are slow and not representative (same call as in mlx)
DEFAULT_CONFIGS = ['cpu:fp32', 'mps:fp32', 'mps:fp16']


def sync(device):
    # MPS dispatches async — flush before stopping the clock
    if device == 'mps':
        torch.mps.synchronize()


def bench_one(device, precision, kv, cfg, warmup, iters):
    """Load weights onto the device, then time `iters` calls after `warmup`. Returns (load_ms, (full_ms, model_ms))."""
    t0 = time.perf_counter()
    model = load_qwen3(weights_dir=config.WEIGHTS_DIR, dtype=DTYPES[precision], device=device)
    sync(device)
    load_ms = (time.perf_counter() - t0) * 1000

    # TorchStep syncs MPS after the forward pass, so both the full and the model-only times include the GPU work
    runner = Runner(torch_step(model), kv, cfg, DTYPES[precision], torch.device(device))
    times = runner.timed_calls(config.PARITY_PROMPT, warmup, iters, time.perf_counter)

    del model, runner
    if device == 'mps':
        torch.mps.empty_cache()   # between configs only (not timed): don't carry one model's cache into the next
    return load_ms, times


def report(records, meta):
    m = meta['machine']
    print(f"Machine       : {m['chip']}  (macOS {m['macos']}, torch {m['torch']})")
    if meta['kv_cache']:
        print(f"Input         : 1 token per decode step after prefilling {meta['prompt_len']} prompt tokens (KV cache)")
    else:
        print(f"Input         : prefill over the {meta['prompt_len']}-token prompt (no KV cache)")
    print(f"Iterations    : {meta['iters']} timed  (+{meta['warmup']} warmup)")
    print(f"Timestamp     : {meta['timestamp']}")
    print("Columns       : full = whole Python call (cache bookkeeping + conversions + forward); "
          "model = forward pass alone; overhead = full mean - model mean")

    ref = next((r['model_mean'] for r in records if (r['device'], r['precision']) == ('cpu', 'fp32')), None)
    fastest = min(r['model_mean'] for r in records)
    section(f"PyTorch{' + KV cache (per decode step)' if meta['kv_cache'] else ''}  —  Qwen3-0.6B  "
            "(latency in ms; ratio and fastest use model mean)")
    headers = ['device', 'precision', *timing_headers(), 'load', 'model / CPU fp32', '']
    print_table(
        headers,
        [[r['device'], r['precision'], *timing_cells(r), f"{r['load_ms']:.0f}",
          f"{r['model_mean'] / ref:.2f}x" if ref else '—', '← fastest' if r['model_mean'] == fastest else '']
         for r in records],
        'll' + 'r' * (len(headers) - 3) + 'l',
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--configs', nargs='+', default=DEFAULT_CONFIGS,
                        help='device:precision pairs, e.g. cpu:fp32 mps:fp16 (cpu:fp16 allowed but slow)')
    parser.add_argument('--precision', nargs='+', default=list(DTYPES), choices=DTYPES,
                        help='only run the --configs with these precisions')
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--iters', type=int, default=100)
    parser.add_argument('--kv-cache', '--kv_cache', action='store_true', help='time single-token decode steps of the KV-cache model')
    args = parser.parse_args()
    configs = [c for c in args.configs if c.split(':')[1] in args.precision]
    if not configs:
        parser.error(f'no --configs entry has precision {args.precision}')

    cfg = Qwen3Config.from_json(config.WEIGHTS_DIR / 'config.json')
    meta = {
        'framework': 'pytorch-kv' if args.kv_cache else 'pytorch',
        'kv_cache': args.kv_cache,
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'machine': machine_info(),
        'context_len': config.CONTEXT_LEN,
        'prompt_len': len(chat_ids(config.PARITY_PROMPT)),
        'warmup': args.warmup,
        'iters': args.iters,
    }

    records, raw_times = [], []
    for entry in configs:
        device, precision = entry.split(':')
        if device == 'mps' and not torch.backends.mps.is_available():
            print(f'  skipping {entry}: MPS not available')
            continue
        print(f'  running {device} / {precision} …', flush=True)
        load_ms, times = bench_one(device, precision, args.kv_cache, cfg, args.warmup, args.iters)
        records.append({'device': device, 'precision': precision,
                        **timing_stats(*times), 'load_ms': load_ms})
        raw_times.append(times)

    buf = io.StringIO()
    with redirect_stdout(buf):
        report(records, meta)
    text = buf.getvalue()
    print('\n' + text, end='')

    stem = save('bench_pytorch_kv' if args.kv_cache else 'bench_pytorch', records, raw_times, meta, text, ['device', 'precision', *STATS, *MODEL_STATS, 'overhead_mean', 'load_ms'])
    print(f'\nSaved → {stem.relative_to(config.ROOT)}.{{txt,csv,json}}')
