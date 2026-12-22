"""Benchmark Core ML Qwen3 latency across precisions (fp16/fp32) and compute units (prefill + decode packages).

Same work as the PyTorch benchmark (see infer.Runner.timed_calls):
    KV cache off: each timed call is the prefill package over the whole parity prompt, logits for the last position.
    KV cache on : the prompt is prefilled once (untimed); each timed call is ONE decode-package step + its Cache update.
Each call is timed twice: 'full' = the whole Python call (Cache.get/update, NumPy conversions, predict) and
'model' = predict() alone. 'model' is the inference number; 'overhead' = full - model is the Python harness's cost.
Loads the compiled models in export/compiled/<package>.mlmodelc (python -m export.compile_coreml), not the .mlpackage:
a package recompiles on every load, so 'load' would time a full compile instead of an app's cached load.
Run (from repo root):  python -m bench.bench_coreml [--precision fp16 fp32] [--warmup 10] [--iters 100] [--kv-cache]
Outputs: results/bench_coreml.{txt,csv,json}  (bench_coreml_kv.* with --kv-cache)
"""
import argparse
import io
import time
from contextlib import redirect_stdout
from datetime import datetime

import coremltools as ct
import torch

import config
from bench.common import MODEL_STATS, STATS, machine_info, print_table, save, section, timing_cells, timing_headers, timing_stats
from infer import CoreMLStep, Runner
from qwen3 import Qwen3Config
from utils import chat_ids

# The ANE only runs fp16, so CPU_AND_NE on an fp32 model would just fall back to CPU.
COMPUTE_MAP = {
    'fp16': [ct.ComputeUnit.ALL, ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_GPU, ct.ComputeUnit.CPU_AND_NE],
    'fp32': [ct.ComputeUnit.ALL, ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_GPU],
}
DTYPES = {'fp32': torch.float32, 'fp16': torch.float16}
COMPILED_DIR = config.ROOT / 'export' / 'compiled'


def bench_one(paths, units, precision, kv, cfg, warmup, iters):
    """Time `iters` calls after `warmup`. Returns (load_ms, (full_ms, model_ms)); load_ms = load (incl. on-device compile) of the
    package being timed: prefill without KV, decode with KV (its prefill load happens in the untimed setup).
    model.predict() is synchronous: no extra sync needed."""
    # The Cache lives on the CPU: Core ML takes NumPy in and out
    step = CoreMLStep(paths, units, DTYPES[precision])
    runner = Runner(step, kv, cfg, DTYPES[precision], torch.device('cpu'))
    times = runner.timed_calls(config.PARITY_PROMPT, warmup, iters, time.perf_counter)
    step.release()   # free this package before the next compute units load theirs
    return step.load_ms[-1], times


def report(records, meta):
    m = meta['machine']
    print(f"Machine       : {m['chip']}  (macOS {m['macos']}, coremltools {m['coremltools']})")
    if meta['kv_cache']:
        print(f"Input         : 1 token per decode step after prefilling {meta['prompt_len']} prompt tokens (KV cache)")
    else:
        print(f"Input         : prefill over the {meta['prompt_len']}-token prompt (no KV cache)")
    print(f"Iterations    : {meta['iters']} timed  (+{meta['warmup']} warmup)")
    print(f"Timestamp     : {meta['timestamp']}")
    print("Columns       : full = whole Python call (cache bookkeeping + conversions + predict); "
          "model = predict() alone; overhead = full mean - model mean")

    for precision in dict.fromkeys(r['precision'] for r in records):
        rows = [r for r in records if r['precision'] == precision]
        cpu = next((r['model_mean'] for r in rows if r['compute_units'] == 'CPU_ONLY'), None)
        fastest = min(r['model_mean'] for r in rows)

        section(f"{precision}  —  {rows[0]['model']}  (latency in ms; ratio and fastest use model mean)")
        headers = ['units', *timing_headers(), 'load', 'model / CPU', '']
        print_table(
            headers,
            [[r['compute_units'], *timing_cells(r), f"{r['load_ms']:.0f}",
              f"{r['model_mean'] / cpu:.2f}x" if cpu else '—',  # <1 = faster than CPU_ONLY
              '← fastest' if r['model_mean'] == fastest else '']
             for r in rows],
            'l' + 'r' * (len(headers) - 2) + 'l',
        )

    if len({r['precision'] for r in records}) > 1:
        section('fp16 vs fp32  (model-only mean ms, same compute units)')
        by_key = {(r['precision'], r['compute_units']): r['model_mean'] for r in records}
        shared = [u for u in dict.fromkeys(r['compute_units'] for r in records)
                  if ('fp16', u) in by_key and ('fp32', u) in by_key]
        print_table(
            ['units', 'fp16', 'fp32', 'fp32 / fp16'],
            [[u, f"{by_key['fp16', u]:.2f}", f"{by_key['fp32', u]:.2f}", f"{by_key['fp32', u] / by_key['fp16', u]:.2f}x"]
             for u in shared],
            'lrrr',
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--precision', nargs='+', default=list(COMPUTE_MAP), choices=COMPUTE_MAP)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--iters', type=int, default=100)
    parser.add_argument('--kv-cache', '--kv_cache', action='store_true', help='time single-token decode steps (decode package) after one prefill')
    args = parser.parse_args()

    cfg = Qwen3Config.from_json(config.WEIGHTS_DIR / 'config.json')
    meta = {
        'framework': config.tag('coreml', args.kv_cache),
        'kv_cache': args.kv_cache,
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'machine': machine_info(),
        'context_len': config.CONTEXT_LEN,
        'prompt_len': len(chat_ids(config.PARITY_PROMPT)),
        'warmup': args.warmup,
        'iters': args.iters,
    }

    records, raw_times = [], []
    for precision in args.precision:
        stages = config.STAGES if args.kv_cache else ('prefill',)
        packages = {s: config.MLPACKAGE_PATHS[precision, s] for s in stages}
        # Benchmark the compiled models (export/compiled/<package>.mlmodelc), as an app would load them
        paths = {s: COMPILED_DIR / f'{p.stem}.mlmodelc' for s, p in packages.items()}
        for s in stages:
            if not paths[s].exists():
                parser.error(f'{paths[s].name} not found — compile first: python -m export.compile_coreml '
                             f'--mlpackage "{packages[s].relative_to(config.ROOT)}" --output {COMPILED_DIR.relative_to(config.ROOT)}')
            if packages[s].exists() and packages[s].stat().st_mtime > paths[s].stat().st_mtime:
                parser.error(f'{paths[s].name} is older than {packages[s].name} — recompile with export.compile_coreml --force')

        for units in COMPUTE_MAP[precision]:
            print(f'  running {precision} / {units.name} …', flush=True)
            load_ms, times = bench_one(paths, units, precision, args.kv_cache, cfg, args.warmup, args.iters)
            records.append({'precision': precision, 'compute_units': units.name, 'model': paths['decode' if args.kv_cache else 'prefill'].stem,
                            **timing_stats(*times), 'load_ms': load_ms})
            raw_times.append(times)

    # Capture the report so the exact same text goes to the terminal and the .txt file
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(records, meta)
    text = buf.getvalue()
    print('\n' + text, end='')

    stem = save('bench_coreml_kv' if args.kv_cache else 'bench_coreml', records, raw_times, meta, text,
                ['precision', 'compute_units', 'model', *STATS, *MODEL_STATS, 'overhead_mean', 'load_ms'])
    print(f'\nSaved → {stem.relative_to(config.ROOT)}.{{txt,csv,json}}')
