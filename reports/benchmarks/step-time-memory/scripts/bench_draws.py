"""Time the data generation and the whole core step against the time draws per observation: python bench_draws.py <size>..."""

import json
import statistics
import sys
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from einops import rearrange

from canna.lisa import config
from canna.lisa.simulator import sample_galaxies
from canna.lisa.train import TIME_DECADES, setup, train_epoch, train_sample

BATCH = 1024
DRAWS = (16, 8, 4, 2)
STEPS = 30  # a multiple of the core's 3 subbands
REPEATS = 5


def step_milliseconds(function, *args) -> float:
    """The median wall time per step of a compiled scan of STEPS steps."""
    jax.block_until_ready(function(*args))
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        jax.block_until_ready(function(*args))
        times.append(time.perf_counter() - start)
    return 1e3 * statistics.median(times) / STEPS


def data_milliseconds(problem, galaxies, draws: int) -> float:
    """Drawing a batch, scanned so that no dispatch counts; every output is summed so that none is optimized away."""

    @eqx.filter_jit
    def draw_batches(key):
        def draw(total, key):
            key_t, key_batch = jr.split(key)
            u = (jr.permutation(key_t, BATCH) + 0.5) / BATCH
            t = rearrange(1 - 10.0 ** (-TIME_DECADES * u), "(b k) -> b k", k=draws)
            sample = lambda key, t: train_sample(problem, key, t, galaxies)
            batch = jax.vmap(sample)(jr.split(key_batch, BATCH // draws), t)
            arrays = [x for x in jax.tree.leaves(batch) if jnp.issubdtype(x.dtype, jnp.inexact)]
            return total + sum(jnp.abs(x).sum() for x in arrays), None

        return jax.lax.scan(draw, jnp.zeros(()), jr.split(key, STEPS))[0]

    return step_milliseconds(draw_batches, jr.key(3))


for size in sys.argv[1:]:
    cfg = config.load(size)
    problems, tx, state = setup(cfg)
    galaxies = {b: sample_galaxies(problem, jr.key(1), 2) for b, problem in problems.items()}
    rows = []
    for draws in DRAWS:
        data = {b: data_milliseconds(problems[b], galaxies[b], draws) for b in problems}
        step = step_milliseconds(train_epoch, problems, galaxies, tx, state, BATCH, STEPS, draws)
        rows.append(dict(draws=draws, observations=BATCH // draws, step_ms=step, data_ms=data))
        print(size, rows[-1], f"data {statistics.mean(data.values()) / step:.1%}", flush=True)
        result = dict(chip=jax.devices()[0].device_kind, size=size, batch=BATCH, rows=rows)
        out = Path(__file__).parents[1] / "data" / f"a100-{size}-draws.json"
        out.write_text(json.dumps(result, indent=1) + "\n")
