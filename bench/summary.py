"""One table across both frameworks (reads the json from bench_coreml and bench_pytorch, plus the _kv runs if present).

Run (after the benchmarks):  python -m bench.summary
No-cache rows time a prefill over the whole prompt; -kv rows time ONE decode step against the cache.
'model' columns = the model call alone (the inference number); 'full' = the whole Python call incl. cache bookkeeping.
Outputs: results/bench_summary.txt
"""
import io
import json
from contextlib import redirect_stdout

import config
from bench.common import print_table, section

if __name__ == '__main__':
    rows = []
    for name in ('bench_pytorch', 'bench_coreml', 'bench_pytorch_kv', 'bench_coreml_kv'):
        path = config.RESULTS_DIR / f'{name}.json'
        if not path.exists():
            print(f'(skipping {path.name}: not found)')
            continue
        data = json.loads(path.read_text())
        for r in data['results']:
            where = r.get('device') or r['compute_units']
            if 'model_mean' not in r:
                print(f'(skipping {path.name}: no model-only timings, re-run the benchmark)')
                break
            rows.append({'framework': data['framework'], 'precision': r['precision'], 'where': where,
                         **{k: r[k] for k in ('model_mean', 'model_min', 'model_p50', 'model_p90', 'model_std', 'mean', 'overhead_mean')}})

    ref = next((r['model_mean'] for r in rows if (r['framework'], r['where'], r['precision']) == ('pytorch', 'cpu', 'fp32')), None)
    rows.sort(key=lambda r: r['model_mean'])

    buf = io.StringIO()
    with redirect_stdout(buf):
        section('Qwen3-0.6B: no-cache = prefill over the prompt; -kv = one decode step  (model-only ms, fastest first)')
        print_table(
            ['framework', 'precision', 'device / units', 'model mean', 'model min', 'model p50', 'model p90', 'model std',
             'full mean', 'overhead', 'speedup vs torch CPU fp32 (model)'],
            [[r['framework'], r['precision'], r['where'],
              *(f"{r[k]:.2f}" for k in ('model_mean', 'model_min', 'model_p50', 'model_p90', 'model_std', 'mean', 'overhead_mean')),
              f"{ref / r['model_mean']:.2f}x" if ref else '—'] for r in rows],
            'lll' + 'r' * 8,
        )
    text = buf.getvalue()
    print(text, end='')
    (config.RESULTS_DIR / 'bench_summary.txt').write_text(text)
    print(f"\nSaved → {(config.RESULTS_DIR / 'bench_summary.txt').relative_to(config.ROOT)}")
