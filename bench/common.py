"""Shared helpers for the benchmarks: latency stats, tables, machine info, saving (ported from mlx ML_Bench)."""
import csv
import json
import platform
import subprocess

import numpy as np

import config

STATS = ['mean', 'std', 'min', 'p50', 'p90', 'p99', 'max']
# Every timed call is measured twice (see infer.Runner.timed_calls):
#   full  = the whole Python call (cache bookkeeping + NumPy/torch conversions + model)
#   model = the model call alone (Core ML predict(); PyTorch forward + MPS sync)
MODEL_STATS = [f'model_{s}' for s in STATS]
SHOWN = ['mean', 'min', 'p50', 'p90', 'std']   # columns in the printed tables; the csv/json keep all STATS


def summarize(times):
    return {
        'mean': times.mean(), 'std': times.std(), 'min': times.min(),
        'p50': np.percentile(times, 50), 'p90': np.percentile(times, 90), 'p99': np.percentile(times, 99),
        'max': times.max(),
    }


def timing_stats(full, model):
    '''Record fields for one config: STATS of the full call, model_* STATS of the model call, mean overhead.'''
    return {**{k: float(v) for k, v in summarize(full).items()},
            **{f'model_{k}': float(v) for k, v in summarize(model).items()},
            'overhead_mean': float(full.mean() - model.mean())}


def timing_headers():
    return [*(f'full {s}' for s in SHOWN), *(f'model {s}' for s in SHOWN), 'overhead']


def timing_cells(r):
    return [*(f'{r[s]:.2f}' for s in SHOWN), *(f"{r[f'model_{s}']:.2f}" for s in SHOWN), f"{r['overhead_mean']:.2f}"]


def machine_info():
    try:
        chip = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip()
    except OSError:
        chip = platform.processor()
    import coremltools as ct
    import torch
    return {'chip': chip, 'macos': platform.mac_ver()[0], 'coremltools': ct.__version__, 'torch': torch.__version__}


def print_table(headers, rows, align):
    """align: string of 'l'/'r' per column."""
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]

    def fmt(row):
        return '  '.join(str(c).ljust(w) if a == 'l' else str(c).rjust(w) for c, w, a in zip(row, widths, align))

    print(fmt(headers))
    print('  '.join('─' * w for w in widths))
    for row in rows:
        print(fmt(row))


def section(title):
    print(f'\n{title}\n{"═" * len(title)}')


def save(name, records, raw_times, meta, text, fields):
    """results/<name>.{txt,csv,json}; the json keeps every raw timing (full and model-only) for later plots.
    raw_times: one (full_ms, model_ms) pair of arrays per record."""
    config.RESULTS_DIR.mkdir(exist_ok=True)
    stem = config.RESULTS_DIR / name

    stem.with_suffix('.txt').write_text(text)

    with open(stem.with_suffix('.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})

    with open(stem.with_suffix('.json'), 'w') as f:
        json.dump({**meta, 'results': [{**r, 'times_ms': full.round(4).tolist(), 'model_times_ms': model.round(4).tolist()}
                                       for r, (full, model) in zip(records, raw_times)]},
                  f, indent=2)

    return stem
