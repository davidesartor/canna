"""Step time and memory of a size's compiled epoch, evaluations included, as its batch doubles, until it runs out: python bench_batch.py <size> <first batch> <last batch>."""

import json
import sys
import time
from pathlib import Path

import jax
import jax.random as jr

from canna.lisa import config
from canna.lisa.injections import eval_injections
from canna.lisa.simulator import sample_galaxies
from canna.lisa.train import catalog_batch, setup, train_epoch

size, batch, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cfg = config.load(size)
n_steps = cfg.eval_interval
problems, tx, state = setup(cfg)
galaxies = {band: sample_galaxies(p, jr.key(1), 2) for band, p in problems.items()}
catalogs = {
    band: catalog_batch(p, jr.key(2), eval_injections(p, cfg.seed))
    for band, p in problems.items()
}
out = Path(__file__).parents[1] / "data" / f"a100-{size}-batch.json"


def seconds(batch: int) -> float:
    start = time.perf_counter()
    jax.block_until_ready(
        train_epoch(
            problems, galaxies, tx, state, batch, n_steps, cfg.draws, catalogs, cfg.eval_interval
        )
    )
    return time.perf_counter() - start


rows, out_of_memory = [], None
while batch <= last and out_of_memory is None:
    try:
        first, *repeats = [seconds(batch) for _ in range(3)]
        epoch_s = min(repeats)
        peak = jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 2**30
        rows.append(
            dict(batch=batch, step_s=epoch_s / n_steps, compile_s=first - epoch_s, peak_gib=peak)
        )
        print(rows[-1], flush=True)
    except jax.errors.JaxRuntimeError as error:
        if "RESOURCE_EXHAUSTED" not in str(error):
            raise
        out_of_memory = batch
        print(f"batch {batch} is out of memory", flush=True)
    result = dict(
        chip=jax.devices()[0].device_kind, config=size, out_of_memory=out_of_memory, rows=rows
    )
    out.write_text(json.dumps(result, indent=1) + "\n")
    batch *= 2
