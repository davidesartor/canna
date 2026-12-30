"""Training: the flow-matching draw, the losses, the scanned train epoch and the checkpoint."""

import dataclasses
import math
import os
import subprocess
import time
from functools import partial
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import orbax.checkpoint as ocp
import yaml
from einops import rearrange
from jaxtyping import Array, Complex, Float, Int, Key
from tqdm import tqdm

from . import config as run_config
from .chart import physical_to_flow
from .config import Config
from .injections import Injections, eval_injections
from .network import (
    LOSS_F0_BINS,
    LOSS_GROUPS,
    LOSS_LOG10_SNR,
    LOSS_SNR_BINS,
    LOSS_TIME_BINS,
    LOSS_TIME_DECADES,
    TIME_DECADES,
    Z90,
    LisaFlow,
    path_angle,
    reference_frame,
)
from .optim import optimizer, routing_report
from .problem import LisaGB, f0_window, subband_problems
from .simulator import (
    add_noise,
    preprocess,
    sample_galaxies,
    sample_scene,
    sample_window,
    subband_shares,
)


# the smallest share of the windows a subband is trained for: below it, a run draws no batch of it
MIN_SHARE = 1e-6
# the weight average's mean age, as a share of the steps so far
AVERAGE_SPAN = 0.05


class TrainSample(NamedTuple):
    z0: Float[Array, "K S 8"]
    t: Float[Array, " K"]
    y: Float[Array, "F 6"]
    x1: Float[Array, "S 8"]
    f: Float[Array, ""]


def train_sample(
    problem: LisaGB,
    key: Key[Array, ""],
    t: Float[Array, " K"],
    galaxies: Complex[Array, "G B 3"] | None = None,
) -> TrainSample:
    """One observation (a window and its noisy data), its sources of highest snr x1, and K base draws at the caller's times t."""
    key_c, key_p, key_o, key_z0 = jr.split(key, 4)
    f = sample_window(problem, key_c)
    scene = sample_scene(problem, key_p, f, galaxies)
    y = preprocess(problem, add_noise(problem, key_o, scene.signal, f), f)
    return paths(problem, key_z0, scene.p, f, y, t)


def paths(
    problem: LisaGB,
    key: Key[Array, ""],
    p: Float[Array, "S 8"],
    f: Float[Array, ""],
    y: Float[Array, "F 6"],
    t: Float[Array, " K"],
) -> TrainSample:
    """The sources p of the observation y as x1, in their slots' order, and K standard normal base draws z0 at times t."""
    return TrainSample(
        z0=jr.normal(key, (t.shape[0], *p.shape)),
        t=t,
        y=y,
        x1=physical_to_flow(problem, p, f),
        f=f,
    )


class Binned(NamedTuple):
    """The diagnostics per bin: the frame per (f0 bin, snr bin, group), the flow per (time bin, snr or f0 bin, group)."""

    # mean log10(half-width / the prior's) and the share of sources inside the frame, 0.8 when calibrated
    frame: Float[Array, "2 F N G"]
    # mean log10 of f0's half-width / Z90 over the monochromatic Fisher width sqrt(3) / (pi snr), in bins
    f0_fisher: Float[Array, "F N"]
    # mean square error of the target, by the source's snr and by its window's f0
    flow_snr: Float[Array, "T N G"]
    flow_f0: Float[Array, "T F G"]


def interval_loss(
    k: Float[Array, "*shape"],
    delta_mu: Float[Array, "*shape"],
    delta_s: Float[Array, "*shape"],
) -> Float[Array, "*shape"]:
    """The pinball losses that put x1's 10% and 90% quantiles at mu -+ e^{log_sigma}; k is x1 in the frame.

    Per entry the gradient is 0 inside and -+1 outside on delta_mu, 0.2 inside and -0.8 outside on delta_s.
    """
    sg = jax.lax.stop_gradient
    pinball = lambda r, tau: jnp.maximum(tau * r, (tau - 1) * r)
    # x1 and the frame's center and half-width in the prior's half-widths, from the prior's center
    x = sg(delta_mu + k * jnp.exp(delta_s))

    def interval(center, half_width):
        return pinball(x - center + half_width, 0.1) + pinball(
            x - center - half_width, 0.9
        )

    half_width = jnp.exp(delta_s)
    return interval(delta_mu, sg(half_width)) + interval(
        sg(delta_mu), half_width
    ) / sg(half_width)


class FrameFit(NamedTuple):
    """A frame against its x1: the interval loss, the log half-widths (over the prior's, and in x) and x1 in the frame."""

    loss: Float[Array, "*batch S 8"]
    delta_s: Float[Array, "*batch S 8"]
    log_sigma: Float[Array, "*batch S 8"]
    k: Float[Array, "*batch S 8"]


class FlowFit(NamedTuple):
    """The flow against a draw's target: its square error and the target's log volume element."""

    square: Float[Array, "*batch S 8"]
    volume: Float[Array, "*batch S 8"]


def fit(flow: LisaFlow, problem: LisaGB, sample: TrainSample) -> tuple[FrameFit, FlowFit]:
    """The flow at one draw (z0, t) of one observation. The frame, held fixed, only defines the flow's target."""
    z0, t, y, x1, f = sample
    delta, m = flow(problem, (1 - t) * z0 + t * x1, t, y, f)
    delta_mu, delta_s = jnp.split(delta, 2, axis=-1)
    mu, log_sigma = reference_frame(problem, delta, f)
    k = (x1 - mu) * jnp.exp(-log_sigma)

    theta = path_angle(jax.lax.stop_gradient(log_sigma), t)
    target = jax.lax.stop_gradient(k) * jnp.cos(theta) - z0 * jnp.sin(theta)
    # a unit of the target is sigma cos(theta) of x1 at a given xt
    log_cos = jnp.log(1 - t) - jnp.log(jnp.hypot(jnp.exp(log_sigma) * t, 1 - t))
    return (
        FrameFit(interval_loss(k, delta_mu, delta_s), delta_s, log_sigma, k),
        FlowFit(jnp.square(target - m), 2 * (delta_s + log_cos)),
    )


def losses(
    flow: LisaFlow, problem: LisaGB, batch: TrainSample
) -> tuple[Float[Array, "3"], tuple[FrameFit, FlowFit]]:
    """The objective (interval loss + flow MSE), the target's mean log volume element and the flow's MSE on its target.

    The last two add up to -2 log density of x1 given the noisy point, up to constants, for a
    unit normal error of the target.
    """
    # an observation's K draws share its data and its frame, which vmap computes once
    of_draw = TrainSample(z0=0, t=0, y=None, x1=None, f=None)
    draws = jax.vmap(partial(fit, flow, problem), in_axes=(of_draw,), out_axes=(None, 0))
    frame, target = jax.vmap(draws)(batch)
    volume, mse = jnp.mean(target.volume), jnp.mean(target.square)
    return jnp.stack([jnp.mean(frame.loss) + mse, volume, mse]), (frame, target)


def bin_mean(
    values: Float[Array, "*batch G"], bins: tuple[Int[Array, "..."], ...], shape: tuple[int, ...]
) -> Float[Array, "*shape G"]:
    """The mean of the values in each bin, NaN in an empty one; bins are indices that broadcast to *batch."""
    *bins, _ = jnp.broadcast_arrays(*bins, values[..., 0])
    count = jnp.zeros(shape).at[tuple(bins)].add(1)
    total = jnp.zeros((*shape, values.shape[-1])).at[tuple(bins)].add(values)
    return total / jnp.where(count > 0, count, jnp.nan)[..., None]


def binned(
    problem: LisaGB,
    batch: TrainSample,
    snr: Float[Array, "B S"],
    frame: FrameFit,
    target: FlowFit,
) -> Binned:
    """The fit's diagnostics per bin; snr is each source's over the unresolved ones."""
    F, N, T = LOSS_F0_BINS, LOSS_SNR_BINS, LOSS_TIME_BINS

    def bin_of(v: Array, lo: float, hi: float, n: int) -> Array:
        return jnp.clip((v - lo) / (hi - lo) * n, 0, n - 1).astype(int)

    def by_group(a: Array) -> Array:
        return jnp.stack([jnp.mean(a[..., g], axis=-1) for g in LOSS_GROUPS], axis=-1)

    # a source's bins: its window's f0, its snr, and its draw's log10(1 - t)
    lo, hi = jax.vmap(partial(f0_window, problem))(batch.f)
    f0_range = (math.log10(v) for v in problem.f0_range)
    f0_bin = bin_of(0.5 * jnp.log10(lo * hi), *f0_range, F)[:, None]
    snr_bin = bin_of(jnp.log10(snr), *LOSS_LOG10_SNR, N)
    decades = jnp.log10(jnp.maximum(1 - batch.t, 1e-30))
    time_bin = bin_of(decades, -LOSS_TIME_DECADES, 0.0, T)[..., None]

    # f0's half-width in bins: x_f maps log f0 onto [-1, 1] over the window's f0 range
    half_log_span = 0.5 * jnp.log(hi / lo)[:, None]
    f0 = jnp.sqrt(lo * hi)[:, None] * jnp.exp(batch.x1[..., 0] * half_log_span)
    sigma_bins = jnp.exp(frame.log_sigma[..., 0]) / Z90 * half_log_span * f0 * problem.t_obs
    fisher = jnp.log10(sigma_bins * jnp.pi * snr / math.sqrt(3))

    frame_parts = (frame.delta_s / math.log(10), 1.0 * (jnp.abs(frame.k) < 1))
    square = by_group(target.square)
    by_source = lambda a: bin_mean(a, (f0_bin, snr_bin), (F, N))
    by_time = lambda a, bins, n: bin_mean(a, (time_bin, bins[:, None]), (T, n))
    return Binned(
        frame=jnp.stack([by_source(by_group(a)) for a in frame_parts]),
        f0_fisher=by_source(fisher[..., None])[..., 0],
        flow_snr=by_time(square, snr_bin, N),
        flow_f0=by_time(square, f0_bin, F),
    )


def train_times(key: Key[Array, ""], observations: int, draws: int) -> Float[Array, "B K"]:
    """1 - t log-uniform over TIME_DECADES, one in each of the batch's equal strata, shuffled."""
    key_perm, key_u = jr.split(key)
    n = observations * draws
    u = (jr.permutation(key_perm, n) + jr.uniform(key_u, (n,))) / n
    return rearrange(1 - 10.0 ** (-TIME_DECADES * u), "(b k) -> b k", k=draws)


def train_batch(
    problem: LisaGB,
    key: Key[Array, ""],
    t: Float[Array, "B K"],
    galaxies: Complex[Array, "G B 3"] | None = None,
) -> TrainSample:
    """One training sample per row of times."""
    return jax.vmap(lambda key, t: train_sample(problem, key, t, galaxies))(
        jr.split(key, t.shape[0]), t
    )


class TrainState(NamedTuple):
    flow: LisaFlow
    # the weights averaged over the last steps: only a preview of the cooldown, never the run's result
    average: LisaFlow
    opt_state: optax.OptState
    step: Int[Array, ""]
    key: Key[Array, ""]


def setup(
    config: Config,
) -> tuple[dict[int, LisaGB], optax.GradientTransformation, TrainState]:
    """The problem of each subband the run draws, the optimizer and a fresh training state, all from the run config."""
    _, key_network, key_train = jr.split(jr.key(config.seed), 3)
    problems = subband_problems(config.n_sources, **config.problem)
    flow = LisaFlow(
        # the subband with the most sources sizes the slots
        max(problems.values(), key=lambda problem: problem.n_sources),
        **config.network,
        dtype=jnp.bfloat16 if config.bf16 == "backbone" else jnp.float32,
        param_dtype=jnp.float32,
        key=key_network,
    )
    tx = optimizer(config)
    opt_state = tx.init(eqx.filter(flow, eqx.is_inexact_array))
    # a narrow window law never reaches the far subbands: do not compile them
    shares = subband_shares(problems)
    problems = {b: p for (b, p), share in zip(problems.items(), shares) if share > MIN_SHARE}
    return problems, tx, TrainState(flow, flow, opt_state, jnp.array(0), key_train)


def update(
    tx: optax.GradientTransformation, state: TrainState, grads: LisaFlow
) -> TrainState:
    """One optimizer step along the gradient, and the weight average's step towards the new weights."""
    params, average = eqx.filter((state.flow, state.average), eqx.is_inexact_array)
    updates, opt_state = tx.update(grads, state.opt_state, params)
    # a rate falling as 1 / step keeps the average's age a fixed share of the run so far
    rate = 1 / (1 + AVERAGE_SPAN * state.step.astype(jnp.float32))
    average = optax.incremental_update(eqx.apply_updates(params, updates), average, rate)
    return state._replace(
        flow=eqx.apply_updates(state.flow, updates),
        average=eqx.combine(average, state.average),
        opt_state=opt_state,
        step=state.step + 1,
    )


@eqx.filter_jit
def train_epoch(
    problems: dict[int, LisaGB],
    galaxies: dict[int, Complex[Array, "G B 3"] | None],
    tx: optax.GradientTransformation,
    state: TrainState,
    batch_size: int,
    n_steps: int,
    draws: int = 1,
) -> tuple[TrainState, Float[Array, "S 3"]]:
    """n_steps optimizer steps in one XLA dispatch, and each step's log volume, flow MSE and gradient norm.

    A batch is batch_size (z0, t) samples, `draws` per observation, t stratified over all of them. Its windows share
    one size, so one subband, drawn with the share of the windows it holds.
    """
    observations = batch_size // draws
    log_shares = jnp.log(subband_shares(problems))
    dynamic, static = eqx.partition(state, eqx.is_array)

    def band_gradient(band: int, flow: LisaFlow, key: Key[Array, ""], t: Float[Array, "B K"]):
        """The gradient on a batch of the subband, and the objective's parts."""
        batch = train_batch(problems[band], key, t, galaxies[band])

        @partial(eqx.filter_grad, has_aux=True)
        def gradient(flow: LisaFlow):
            parts, _ = losses(flow, problems[band], batch)
            return parts[0], parts

        return gradient(flow)

    def step(dynamic: TrainState, _: None) -> tuple[TrainState, Float[Array, "3"]]:
        state = eqx.combine(dynamic, static)
        key, key_band, key_batch, key_t = jr.split(state.key, 4)
        # only the draw and the gradient depend on the subband's shapes: one update serves them all
        grads, parts = jax.lax.switch(
            jr.categorical(key_band, log_shares),
            [partial(band_gradient, band, state.flow) for band in problems],
            key_batch,
            train_times(key_t, observations, draws),
        )
        state = update(tx, state._replace(key=key), grads)
        history = jnp.concat([parts[1:], optax.global_norm(grads)[None]])
        return eqx.filter(state, eqx.is_array), history

    dynamic, history = jax.lax.scan(step, dynamic, length=n_steps)
    return eqx.combine(dynamic, static), history


@eqx.filter_jit
def compare_average(
    problem: LisaGB,
    state: TrainState,
    key: Key[Array, ""],
    t: Float[Array, "B K"],
    galaxies: Complex[Array, "G B 3"] | None,
    catalog: TrainSample,
) -> Float[Array, "6"]:
    """The log volume and flow MSE of the weights on a fresh batch, then of their average on it and on the catalog."""
    batch = train_batch(problem, key, t, galaxies)
    on = lambda flow, batch: losses(flow, problem, batch)[0][1:]
    return jnp.concat([on(state.flow, batch), on(state.average, batch), on(state.average, catalog)])


@eqx.filter_jit
def catalog_batch(
    problem: LisaGB, key: Key[Array, ""], catalog: Injections
) -> TrainSample:
    """The eval catalog's injections and noise, one draw per injection in each time bin."""
    y = jax.vmap(
        lambda key, signal, f: preprocess(problem, add_noise(problem, key, signal, f), f)
    )(catalog.noise_key, catalog.signal, catalog.f)
    along = jax.vmap(partial(paths, problem), in_axes=(0, 0, 0, 0, None))
    n = catalog.f.shape[0]
    # one time per injection in each log10(1 - t) bin, at its midpoint: training's times, evenly spaced
    u = (jnp.arange(LOSS_TIME_BINS) + 0.5) / LOSS_TIME_BINS
    t = 1 - 10.0 ** (-LOSS_TIME_DECADES * u)
    return along(jr.split(key, n), catalog.p, catalog.f, y, t)


@eqx.filter_jit
def diagnostics(
    problem: LisaGB, flow: LisaFlow, batch: TrainSample, snr: Float[Array, "B S"]
) -> tuple[Float[Array, "7"], Binned]:
    """The log volume and the flow MSE on the catalog's batch, the backbone weight RMS and each stream's largest activation.

    Also the frame per (f0 bin, snr bin, group) and the flow per (time bin, snr or f0 bin, group).
    """
    backbone = jax.tree.leaves(eqx.filter(flow.backbone, eqx.is_inexact_array))
    w_rms = jnp.sqrt(
        sum(jnp.sum(jnp.square(a.astype(jnp.float32))) for a in backbone)
        / sum(a.size for a in backbone)
    )

    @jax.vmap
    def largest(sample: TrainSample) -> Float[Array, "K 4"]:
        at = lambda z0, t: flow.largest_activations(
            problem, (1 - t) * z0 + t * sample.x1, t, sample.y, sample.f
        )
        return jax.vmap(at)(sample.z0, sample.t)

    parts, (frame, target) = losses(flow, problem, batch)
    activations = jnp.max(largest(batch), axis=(0, 1))
    return jnp.concat([parts[1:], w_rms[None], activations]), binned(
        problem, batch, snr, frame, target
    )


def checkpoint_manager(
    run_dir: Path, read_only: bool = False, folder: str = "checkpoints"
) -> ocp.CheckpointManager:
    """The run's checkpoints in run_dir/folder, keeping only the latest (orbax holds the old one while saving).

    read_only: for a reader beside a live trainer, which must not delete the save it is writing.
    folder: checkpoints for the latest epoch, best for the lowest catalog frame + flow, snapshots for every one.
    """
    # a requeue can kill a save midway: drop its partial folder when the run restarts
    return ocp.CheckpointManager(
        (run_dir / folder).absolute(),
        options=ocp.CheckpointManagerOptions(
            max_to_keep=None if read_only or folder == "snapshots" else 1,
            cleanup_tmp_directories=not read_only,
            read_only=read_only,
        ),
    )


def weighted_mean(
    values: Float[np.ndarray, "N ..."], weights: Float[np.ndarray, " N"]
) -> Float[np.ndarray, "..."]:
    """The mean over the first axis, NaN entries left out; NaN where all are."""
    weights = np.where(np.isnan(values), 0.0, np.expand_dims(weights, tuple(range(1, values.ndim))))
    with np.errstate(invalid="ignore"):
        return np.sum(weights * np.nan_to_num(values), axis=0) / np.sum(weights, axis=0)


def empty_histories(
    epochs: int, interval: int, evals: int, n_bands: int
) -> dict[str, np.ndarray]:
    """The trainer's per-epoch records, NaN until filled; no name may repeat a `TrainState` field, their checkpoint item."""
    f0_bins = LOSS_F0_BINS * n_bands
    return dict(
        loss=np.full((epochs, interval, 3), np.nan),
        catalog=np.full((epochs, n_bands, 7), np.nan),
        # per subband, the volume and flow MSE of the weights on a fresh batch, then of their average on it and on the catalog
        average_loss=np.full((epochs, evals, n_bands, 6), np.nan),
        # float32: they are checkpointed every epoch, and float64 doubles a long run's checkpoint
        frame=np.full(
            (epochs, 2, f0_bins, LOSS_SNR_BINS, len(LOSS_GROUPS)), np.nan, np.float32
        ),
        fisher=np.full((epochs, f0_bins, LOSS_SNR_BINS), np.nan, np.float32),
        flow_snr=np.full(
            (epochs, LOSS_TIME_BINS, LOSS_SNR_BINS, len(LOSS_GROUPS)), np.nan, np.float32
        ),
        flow_f0=np.full(
            (epochs, LOSS_TIME_BINS, f0_bins, len(LOSS_GROUPS)), np.nan, np.float32
        ),
    )


def save_checkpoint(
    checkpoints: ocp.CheckpointManager,
    state: TrainState,
    epoch: int,
    histories: dict[str, np.ndarray],
) -> None:
    """Save the training state and the named histories; orbax writes them in the background."""
    checkpoints.save(
        epoch,
        args=ocp.args.Composite(
            flow=ocp.args.StandardSave(eqx.filter(state.flow, eqx.is_array)),
            average=ocp.args.StandardSave(eqx.filter(state.average, eqx.is_array)),
            opt_state=ocp.args.StandardSave(eqx.filter(state.opt_state, eqx.is_array)),
            step=ocp.args.ArraySave(state.step),
            # a bare key array is not a pytree StandardSave will take
            key=ocp.args.ArraySave(jr.key_data(state.key)),
            # copies: the trainer fills the next epoch's rows while this one is written
            **{name: ocp.args.ArraySave(h.copy()) for name, h in histories.items()},
        ),
    )


def restore_checkpoint(
    checkpoints: ocp.CheckpointManager,
    state: TrainState,
    histories: tuple[str, ...] = (),
    epoch: int | None = None,
) -> tuple[TrainState, int, dict[str, np.ndarray] | None]:
    """The state, epoch (the latest, or the given one) and the named histories to resume from, or `state` at 0."""
    epoch = checkpoints.latest_step() if epoch is None else epoch
    if epoch is None:
        return state, 0, None

    # the key and histories have no skeleton to take a sharding from, so orbax would fall back
    # to the one recorded at save time -- a device that need not exist here (a GPU checkpoint
    # read on a CPU). Place them locally.
    local = ocp.ArrayRestoreArgs(
        sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0])
    )
    restored = checkpoints.restore(
        epoch,
        args=ocp.args.Composite(
            flow=ocp.args.StandardRestore(eqx.filter(state.flow, eqx.is_array)),
            average=ocp.args.StandardRestore(eqx.filter(state.average, eqx.is_array)),
            step=ocp.args.ArrayRestore(restore_args=local),
            opt_state=ocp.args.StandardRestore(
                eqx.filter(state.opt_state, eqx.is_array)
            ),
            key=ocp.args.ArrayRestore(restore_args=local),
            **{name: ocp.args.ArrayRestore(restore_args=local) for name in histories},
        ),
    )
    state = TrainState(
        flow=eqx.combine(restored["flow"], state.flow),
        average=eqx.combine(restored["average"], state.average),
        step=restored["step"],
        opt_state=eqx.combine(restored["opt_state"], state.opt_state),
        key=jr.wrap_key_data(restored["key"]),
    )
    print(f"[checkpoint] resuming at epoch {epoch}", flush=True)
    return state, epoch, {name: np.asarray(restored[name]) for name in histories}


def continue_config(config: Config, commit: str) -> Config:
    """A continuation's config: its parent's, as run config.run on `commit`, starting from the parent's snapshot at
    <epoch>; LISA_<FIELD> env vars may change any field, e.g. LISA_TOTAL_STEPS for an earlier cooldown."""
    parent, epoch = config.continue_from.rsplit("/", 1)
    assert config.run and config.run != parent, "a continuation needs its own LISA_RUN"
    stored = yaml.safe_load(
        (config.output_dir / "runs" / parent / "config.yaml").read_text()
    )
    name = stored.pop("name")
    child = Config(
        name=name,
        **run_config.merge([stored, run_config.env_layer()])
        | dict(
            output_dir=config.output_dir,
            run=config.run,
            commit=commit,
            continue_from=config.continue_from,
        ),
    )
    assert (
        0 < int(epoch) * child.log_interval < child.total_steps
    ), f"{config.continue_from} is not inside the run's {child.total_steps} steps"
    return child


def load_trained(config: Config) -> tuple[dict[int, LisaGB], LisaFlow, int]:
    """The problem of each subband, the trained flow (the latest checkpoint's, or with weights: best the best one's) and its epoch."""
    folder = "checkpoints" if config.weights == "last" else "best"
    if not (config.run_dir / folder).is_dir():
        raise SystemExit(f"no {folder} in {config.run_dir}: nothing to evaluate")
    problems, _, skeleton = setup(config)
    with checkpoint_manager(config.run_dir, read_only=True, folder=folder) as saved:
        state, epoch, _ = restore_checkpoint(saved, skeleton)
    if epoch == 0:
        raise SystemExit(f"no {folder} in {config.run_dir}: nothing to evaluate")
    return problems, state.flow, epoch


def print_peak_memory() -> None:
    """The device's peak memory so far, where the backend reports it (not the CPU)."""
    stats = jax.devices()[0].memory_stats() or {}
    if "peak_bytes_in_use" in stats:
        print(
            f"[memory] peak {stats['peak_bytes_in_use'] / 2**30:.1f} GiB"
            f" of {stats.get('bytes_limit', 0) / 2**30:.0f} GiB",
            flush=True,
        )


def start_run(config: Config) -> Config:
    """The full config of the run to train: a resumed run's own, or a new one's, saved and pinned to its commit."""
    src = Path(__file__).parents[2]
    git = lambda *args: subprocess.run(
        ["git", "-C", str(src), *args], capture_output=True, text=True, check=True
    ).stdout.strip()
    commit, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", ".")
    record = config.run_dir / "config.yaml" if config.run else None

    if record and record.exists():
        config = run_config.load_run(allowed=run_config.RESUME_FIELDS)
        if dirty or commit != config.commit:
            raise SystemExit(
                f"{config.run} trained at {config.commit}: resume it from that commit's"
                f" worktree, outputs/src/{config.commit}"
            )
        # an extended (or shortened) run: its config.yaml records the new length
        stored = yaml.safe_load(record.read_text())
        if stored["total_steps"] != config.total_steps:
            stored["total_steps"] = config.total_steps
            record.write_text(yaml.safe_dump(stored, sort_keys=False))
        return config

    if dirty:
        raise SystemExit(f"uncommitted changes in {src}: commit them to start a run")
    if config.continue_from:
        config = continue_config(config, commit)
    else:
        run = config.run or run_config.run_name(config.name, config.output_dir)
        config = dataclasses.replace(config, run=run, commit=commit)
    config.run_dir.mkdir(parents=True, exist_ok=True)
    run_config.save(config, config.run_dir / "config.yaml")
    return config


def main() -> None:
    config = start_run(run_config.load())
    run_dir = config.run_dir
    print(f"[run] {config.run} at {config.commit} -> {run_dir}", flush=True)
    print(f"JAX backend: {jax.default_backend()}", flush=True)
    print(f"devices: {jax.local_device_count()}", flush=True)

    problems, tx, state = setup(config)
    print(routing_report(state.flow), flush=True)
    epochs = config.total_steps // config.log_interval
    evals = config.log_interval // config.eval_interval
    histories = empty_histories(epochs, config.log_interval, evals, len(problems))
    checkpoints, best, snapshots = managers = [
        checkpoint_manager(run_dir, folder=folder)
        for folder in ("checkpoints", "best", "snapshots")
    ]
    state, start_epoch, restored = restore_checkpoint(
        checkpoints, state, tuple(histories)
    )
    if start_epoch == 0 and config.continue_from:
        parent, epoch = config.continue_from.rsplit("/", 1)
        with checkpoint_manager(
            config.output_dir / "runs" / parent, read_only=True, folder="snapshots"
        ) as parent_snapshots:
            state, start_epoch, restored = restore_checkpoint(
                parent_snapshots, state, tuple(histories), epoch=int(epoch)
            )
    # the restored rows, into histories sized for this (maybe extended) run
    for name, rows in (restored or {}).items():
        histories[name][: len(rows)] = rows[: len(histories[name])]
    # the saved best's catalog frame + flow: a requeue can cut its save, so read its epoch, not the rows' minimum
    best_epoch = best.latest_step() or 0
    # a subband counts in the catalog's losses as often as it is trained on
    over_bands = partial(weighted_mean, weights=subband_shares(problems))
    best_loss = (
        over_bands(histories["catalog"][best_epoch - 1])[:2].sum()
        if 0 < best_epoch <= start_epoch
        else np.inf
    )
    # the catalog's fixed draws: the eval's injections and noise; both keys come from one the seed's setup leaves unused
    injections = {b: eval_injections(problem, config.seed) for b, problem in problems.items()}
    key_catalog, key_galaxies, key_fresh = jr.split(jr.split(jr.key(config.seed), 3)[0], 3)
    catalogs = {
        b: catalog_batch(problem, key_catalog, injections[b])
        for b, problem in problems.items()
    }
    galaxies = {
        b: sample_galaxies(problem, jr.fold_in(key_galaxies, b))
        for b, problem in problems.items()
    }

    pbar = tqdm(range(start_epoch, epochs), initial=start_epoch, total=epochs)
    for epoch in pbar:
        started = time.perf_counter()
        for i in range(evals):
            state, steps = train_epoch(
                problems, galaxies, tx, state, config.batch_size, config.eval_interval, config.draws
            )
            trained = slice(i * config.eval_interval, (i + 1) * config.eval_interval)
            histories["loss"][epoch, trained] = steps
            key_batch, key_t = jr.split(jr.fold_in(key_fresh, state.step))
            t = train_times(key_t, config.batch_size // config.draws, config.draws)
            histories["average_loss"][epoch, i] = [
                compare_average(problem, state, key_batch, t, galaxies[b], catalogs[b])
                for b, problem in problems.items()
            ]
        by_band = [
            jax.device_get(diagnostics(problem, state.flow, catalogs[b], injections[b].snr))
            for b, problem in problems.items()
        ]
        histories["catalog"][epoch] = np.stack([parts for parts, _ in by_band])
        # the subbands' f0 bins side by side; the flow by snr is their weighted mean
        bins = [bins for _, bins in by_band]
        histories["frame"][epoch] = np.concatenate([b.frame for b in bins], axis=1)
        histories["fisher"][epoch] = np.concatenate([b.f0_fisher for b in bins])
        histories["flow_f0"][epoch] = np.concatenate([b.flow_f0 for b in bins], axis=1)
        histories["flow_snr"][epoch] = over_bands(np.stack([b.flow_snr for b in bins]))
        seconds = time.perf_counter() - started  # the first epoch includes the compile

        # a non-finite loss has poisoned the weights: stop before saving over the last checkpoint
        finite = np.isfinite(histories["loss"][epoch]).all(axis=-1)
        if not finite.all() or not np.isfinite(histories["catalog"][epoch]).all():
            for manager in managers:
                manager.close()
            where = (
                f"loss at step {epoch * config.log_interval + int(np.argmin(finite))}"
                if not finite.all()
                else "catalog loss"
            )
            raise SystemExit(f"[epoch {epoch + 1}] non-finite {where}, stopping")

        # orbax writes the checkpoint while the next epoch trains
        save_checkpoint(checkpoints, state, epoch + 1, histories)
        if config.snapshot_every and (epoch + 1) % config.snapshot_every == 0:
            save_checkpoint(snapshots, state, epoch + 1, histories)
        frame_l, flow_l, grad_norm = np.median(histories["loss"][epoch], axis=0)
        frame_c, flow_c, w_rms = over_bands(histories["catalog"][epoch])[:3]
        frame_a, flow_a = over_bands(histories["average_loss"][epoch, -1])[4:]
        if frame_c + flow_c < best_loss:
            best_loss = frame_c + flow_c
            save_checkpoint(best, state, epoch + 1, {})
        pbar.set_postfix(frame=f"{frame_c:.4f}", flow=f"{flow_c:.4f}")
        print(
            f"[epoch {epoch + 1}/{epochs}] frame={frame_l:.4f} flow={flow_l:.4f}"
            f" catalog frame={frame_c:.4f} flow={flow_c:.4f} best={best_loss:.4f}"
            f" averaged frame={frame_a:.4f} flow={flow_a:.4f}"
            f" grad_norm={grad_norm:.3f} w_rms={w_rms:.4f} time={seconds:.0f}s by band "
            + " ".join(
                f"{b}:{loss:.3f}"
                for b, loss in zip(problems, histories["catalog"][epoch, :, :2].sum(-1))
            ),
            flush=True,
        )
        if epoch == start_epoch:
            print_peak_memory()

        # the histories so far, for `-m canna.lisa.plots`; replaced whole so a reader never sees half a file
        done = epoch + 1
        np.savez(
            run_dir / "history.tmp.npz",
            epoch=done,
            steps=np.arange(1, done + 1) * config.log_interval,
            # float32: the plots take percentiles of them, and float64 doubles a long run's file
            losses=histories["loss"][:done].astype(np.float32),
            loss_names=np.array(["frame", "flow", "grad_norm"]),
            catalog=over_bands(histories["catalog"][:done].swapaxes(0, 1)),
            # per subband
            bands=np.array(list(problems)),
            band_shares=subband_shares(problems),
            catalog_bands=histories["catalog"][:done],
            catalog_names=np.array(
                ["frame", "flow", "w_rms"]
                + [f"max_{stream}" for stream in ("data", "registers", "sources", "sinks")]
            ),
            # per evaluation and subband: the weights on a fresh batch, their average on it and on the catalog
            average=histories["average_loss"][:done],
            average_names=np.array(
                ["latest_frame", "latest_flow", "frame", "flow", "catalog_frame", "catalog_flow"]
            ),
            eval_interval=config.eval_interval,
            frame_width=histories["frame"][:done, 0],
            frame_calibration=histories["frame"][:done, 1],
            f0_fisher=histories["fisher"][:done],
            flow_mse_snr=histories["flow_snr"][:done],
            flow_mse_f0=histories["flow_f0"][:done],
            groups=np.array(["f0", "fdot", "sky", "z+", "z-"]),
            snr_edges=np.linspace(*LOSS_LOG10_SNR, LOSS_SNR_BINS + 1),
            f0_edges=np.concatenate(
                [
                    np.linspace(*np.log10(problem.f0_range), LOSS_F0_BINS + 1)[i > 0 :]
                    for i, problem in enumerate(problems.values())
                ]
            ),
            time_edges=LOSS_TIME_DECADES
            * (np.arange(LOSS_TIME_BINS + 1) / LOSS_TIME_BINS - 1),
        )
        os.replace(run_dir / "history.tmp.npz", run_dir / "history.npz")

    for manager in managers:
        manager.close()
    print(f"[done] {config.run} -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
