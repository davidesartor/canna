"""Time each part of a training step, and the evals, on every subband alone: python bench_parts.py <size>..."""

import json
import statistics
import sys
import time
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from einops import rearrange

from canna.lisa import config
from canna.lisa.injections import eval_injections
from canna.lisa.simulator import sample_galaxies
from canna.lisa.train import (
    TIME_DECADES,
    catalog_batch,
    diagnostics,
    losses,
    setup,
    train_epoch,
    train_sample,
    update,
)

REPEATS = 20


def milliseconds(function, *args, repeats: int = REPEATS) -> float:
    """The median wall time of a compiled call, dispatch included."""
    jax.block_until_ready(function(*args))
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(function(*args))
        times.append(time.perf_counter() - start)
    return 1e3 * statistics.median(times)


def parts(cfg: config.Config, band: int, problem, tx, state) -> dict:
    galaxies = sample_galaxies(problem, jr.key(1), 2)
    injections = eval_injections(problem, cfg.seed)
    catalog = catalog_batch(problem, jr.key(2), injections)
    observations = cfg.batch_size // cfg.draws

    @eqx.filter_jit
    def data(key):
        u = (jr.permutation(key, cfg.batch_size) + 0.5) / cfg.batch_size
        t = rearrange(1 - 10.0 ** (-TIME_DECADES * u), "(b k) -> b k", k=cfg.draws)
        sample = lambda key, t: train_sample(problem, key, t, galaxies)
        return jax.vmap(sample)(jr.split(key, observations), t)

    def objective(flow, batch):
        values, _ = losses(flow, problem, batch)
        return values[0], values

    forward = eqx.filter_jit(lambda flow, batch: objective(flow, batch)[1])
    gradient = eqx.filter_jit(eqx.filter_grad(objective, has_aux=True))
    batch = data(jr.key(3))
    grads, _ = gradient(state.flow, batch)

    epoch = partial(train_epoch, {band: problem}, {band: galaxies}, tx, state, cfg.batch_size)
    return dict(
        band=band,
        window_bins=problem.window_bins,
        n_sources=problem.n_sources,
        catalog_samples=int(catalog.t.size),
        data_ms=milliseconds(data, jr.key(3)),
        forward_ms=milliseconds(forward, state.flow, batch),
        forward_backward_ms=milliseconds(gradient, state.flow, batch),
        update_ms=milliseconds(eqx.filter_jit(update), tx, state, grads),
        # the compiled scan training runs, without its evals
        step_ms=milliseconds(epoch, REPEATS, cfg.draws, repeats=3) / REPEATS,
        # the weight average's loss on the catalog; on the step's batch it costs one more forward
        eval_catalog_ms=milliseconds(forward, state.flow, catalog),
        diagnostics_ms=milliseconds(
            diagnostics, problem, state.flow, catalog, jnp.asarray(injections.snr)
        ),
    )


for size in sys.argv[1:]:
    cfg = config.load(size)
    problems, tx, state = setup(cfg)
    rows = []
    for band, problem in problems.items():
        rows.append(parts(cfg, band, problem, tx, state))
        print(size, rows[-1], flush=True)
        result = dict(
            chip=jax.devices()[0].device_kind, size=size, batch=cfg.batch_size, draws=cfg.draws, rows=rows
        )
        out = Path(__file__).parents[1] / "data" / f"a100-{size}-parts.json"
        out.write_text(json.dumps(result, indent=1) + "\n")
