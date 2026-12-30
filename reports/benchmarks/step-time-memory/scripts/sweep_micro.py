"""Sweep bench_micro.py's point over batches 1, 2, 4, ... until one runs out of memory, for each subband x size.

One process for the whole sweep, so the imports and the GPU start are paid once and each config is
set up once; the allocator's peak only grows within a process, so memory is XLA's plan. Runs already
in the output are reused, so a requeued sweep resumes where it stopped. While a point is timed, the
next --compile-ahead points compile on CPU threads (default: half the CPUs with autotuning off, none
with it on, since autotuning runs kernels on the GPU).

Run from the repo root inside an allocation (see micro.sbatch):
    uv run --extra cuda --frozen python reports/benchmarks/step-time-memory/scripts/sweep_micro.py out.jsonl --bands band1 --sizes XS --max-batch 4
"""

import argparse
import gc
import json
import os
import traceback
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path

import jax

import bench_micro


def recorded(out: Path, cfg: str, batch: int) -> dict | None:
    for line in reversed(out.read_text().splitlines()):
        record = json.loads(line)
        if (record["config"], record["batch"], record["micro_batches"]) == (cfg, batch, 1):
            return record
    return None


def sweep(out: Path, cfg: str, max_batch: int, pool: ThreadPoolExecutor, ahead: int) -> None:
    prepared = None
    compiling: dict[int, Future] = {}

    def run(batch: int, upcoming: list[int]) -> dict | None:
        """One point's record, or None when it failed for a reason other than OOM; `upcoming` compile meanwhile."""
        nonlocal prepared
        if (done := recorded(out, cfg, batch)) is not None:
            return done
        try:
            if prepared is None:
                prepared = bench_micro.prepare(cfg, 3)
            for b in [batch, *upcoming[:ahead]]:
                if b not in compiling and recorded(out, cfg, b) is None:
                    compiling[b] = pool.submit(bench_micro.compile_point, *prepared, b, 3)
            record = compiling.pop(batch).result()()
        except Exception:
            traceback.print_exc()
            print(f"{cfg} batch {batch}: failed", flush=True)
            return None
        finally:
            gc.collect()
        record["compile_ahead"] = ahead
        with open(out, "a") as fh:
            fh.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        return record

    try:
        sizes = [2**i for i in range(max_batch.bit_length())]
        for i, batch in enumerate(sizes):
            record = run(batch, sizes[i + 1 :])
            if record is None or "oom" in record:
                break
    finally:
        # drop this config's speculative compiles before the next one sets up
        for future in compiling.values():
            future.cancel()
        wait(compiling.values())
        compiling.clear()
        jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    autotune = "--xla_gpu_autotune_level=0" not in os.environ.get("XLA_FLAGS", "")
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--bands", nargs="+", default=[f"band{b}" for b in range(1, 6)])
    parser.add_argument("--sizes", nargs="+", default=["XS", "S", "B", "L", "XL"])
    parser.add_argument("--max-batch", type=int, default=16384)
    parser.add_argument(
        "--compile-ahead",
        type=int,
        default=0 if autotune else int(os.environ.get("SLURM_CPUS_PER_TASK", 2)) // 2,
    )
    cli = parser.parse_args()
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    cli.out.touch()
    print(jax.devices()[0].device_kind, flush=True)
    print(f"compile ahead: {cli.compile_ahead}", flush=True)
    with ThreadPoolExecutor(max(1, cli.compile_ahead)) as pool:
        for band in cli.bands:
            for size in cli.sizes:
                sweep(cli.out, f"{band}-{size}", cli.max_batch, pool, cli.compile_ahead)
