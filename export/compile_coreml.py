"""Compile a .mlpackage once into a .mlmodelc at a fixed location, then test-load it on the chosen compute units.

Why: ct.models.MLModel(<.mlpackage>) recompiles into a new temp folder on every load, so Core ML's hardware cache
(~/Library/Caches/<app>/com.apple.e5rt.e5bundlecache) never gets a hit: ~14 s and ~1.4 GB (fp16) per load.
Loading a fixed .mlmodelc with ct.models.CompiledMLModel hits that cache after the first load.

The .mlmodelc itself is hardware-independent: compute units are picked at load time (here and in Swift via
MLModelConfiguration.computeUnits). --compute-units only chooses what the test load runs on; that load also warms
the cache for Python on this machine (a Swift app keeps its own cache).

Run (from repo root):
    python -m export.compile_coreml --mlpackage "export/Qwen3:0.6b_fp16_decode.mlpackage" \
        --compute-units CPU_AND_NE --output export/compiled
Outputs: <output>/<package name>.mlmodelc
"""
import argparse
import gc
import shutil
import time
from pathlib import Path

import coremltools as ct


def compile_package(mlpackage: Path, output_dir: Path, force: bool) -> Path:
    dst = output_dir / f"{mlpackage.stem}.mlmodelc"
    if dst.exists():
        if not force:
            raise SystemExit(f"{dst} already exists: pass --force to replace it")
        shutil.rmtree(dst)
    output_dir.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    ct.utils.compile_model(str(mlpackage), destination_path=str(dst))
    print(f"compiled  {mlpackage.name} → {dst}  ({time.perf_counter() - t:.1f} s)")
    return dst


def test_load(compiled: Path, units: ct.ComputeUnit) -> None:
    """Load twice, one model in memory at a time: the first load fills the hardware cache, the second should hit it."""
    for i in (1, 2):
        t = time.perf_counter()
        model = ct.models.CompiledMLModel(str(compiled), compute_units=units)
        print(f"load {i}    {units.name}: {(time.perf_counter() - t) * 1e3:,.0f} ms")
        del model
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mlpackage", type=Path, required=True, help="path to the .mlpackage to compile")
    parser.add_argument("--compute-units", "--compute_units", default="ALL",
                        choices=[u.name for u in ct.ComputeUnit], help="compute units for the test load")
    parser.add_argument("--output", type=Path, required=True, help="folder to write the .mlmodelc into")
    parser.add_argument("--force", action="store_true", help="replace an existing .mlmodelc")
    parser.add_argument("--no-load", action="store_true", help="compile only, skip the test load")
    args = parser.parse_args()

    if args.mlpackage.suffix != ".mlpackage" or not args.mlpackage.exists():
        parser.error(f"not an existing .mlpackage: {args.mlpackage}")

    compiled = compile_package(args.mlpackage, args.output, args.force)
    if not args.no_load:
        test_load(compiled, ct.ComputeUnit[args.compute_units])
