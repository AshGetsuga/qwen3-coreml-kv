"""One table across both frameworks (reads the json from bench_coreml and bench_pytorch, plus the _kv runs if present).

Run (after the benchmarks):  python -m bench.summary
No-cache rows time a prefill over the whole prompt; -kv rows time ONE decode step against the cache.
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
            rows.append({'framework': data['framework'], 'precision': r['precision'], 'where': where,
                         'mean': r['mean'], 'p50': r['p50'], 'p90': r['p90'], 'std': r['std']})

    ref = next((r['mean'] for r in rows if (r['framework'], r['where'], r['precision']) == ('pytorch', 'cpu', 'fp32')), None)
    rows.sort(key=lambda r: r['mean'])

    buf = io.StringIO()
    with redirect_stdout(buf):
        section('Qwen3-0.6B: no-cache = prefill over the prompt; -kv = one decode step  (ms, fastest first)')
        print_table(
            ['framework', 'precision', 'device / units', 'mean', 'p50', 'p90', 'std', 'speedup vs torch CPU fp32'],
            [[r['framework'], r['precision'], r['where'], f"{r['mean']:.2f}", f"{r['p50']:.2f}", f"{r['p90']:.2f}",
              f"{r['std']:.2f}", f"{ref / r['mean']:.2f}x" if ref else '—'] for r in rows],
            'lllrrrrr',
        )
    text = buf.getvalue()
    print(text, end='')
    (config.RESULTS_DIR / 'bench_summary.txt').write_text(text)
    print(f"\nSaved → {(config.RESULTS_DIR / 'bench_summary.txt').relative_to(config.ROOT)}")
