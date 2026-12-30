"""How much a trained LisaFlow's velocity depends on the data, per source slot, coordinate, path time and SNR.

At fixed path times t, on fresh training observations (the velocity the sampler follows):
- shares: the velocity's spread when only the data change (another observation's y, same x_t) and
  when only x_t changes (another base draw for the same observation), each over twice its variance;
- sensitivity: the Jacobian of the velocity in the whitened data, its squared norm per window bin,
  split into the slot's own band (the bins holding 95% of its source's power), the other sources'
  bands and the rest, and against the distance from its own f0 bin.
One record per subband the run trained on, data/<tag>-band<b>.json; build_page.py makes the page.

Run from the repo root on the run's commit (slurm/run-src.sh), as data_dependence.sbatch does:
    LISA_RUN=<run> uv run --extra cuda --frozen python reports/architecture/data-dependence/scripts/data_dependence.py [tag]
"""

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from einops import reduce
from jaxtyping import Array, Complex, Float, Key

from canna.lisa import config
from canna.lisa.network import LisaFlow, path_angle, reference_frame
from canna.lisa.problem import LisaGB, window_power, window_start
from canna.lisa.simulator import (
    sample_galaxies,
    sample_scene,
    sample_window,
    source_segments,
    subband_shares,
)
from canna.lisa.train import load_trained, train_batch

REPORT = Path(__file__).parents[1]
COORDINATES = ["f0", "fdot", "l", "b", "Re z+", "Im z+", "Re z-", "Im z-"]
T_GRID = (0.1, 0.5, 0.9, 0.99, 0.999, 0.9999)
SNR_EDGES = (0.0, 3.0, 10.0, 30.0, 100.0, 1000.0)
BAND_POWER = 0.95
SHARE_BATCHES, SHARE_BATCH = 8, 64
JACOBIAN_OBSERVATIONS = 32
EXAMPLE_COLUMNS = 512
GALAXIES = 4
# a run's subbands holding less than this share of its windows are not probed
LEAST_SHARE = 0.05
# the page's slot groups, and the slots its example map shows
SLOT_GROUPS, EXAMPLE_SLOTS = 8, 16


def source_bands(
    problem: LisaGB, key: Key[Array, ""], galaxies: Complex[Array, "G B 3"] | None
) -> tuple[Float[Array, " S"], Float[Array, "S F"], Float[Array, " S"]]:
    """train_sample's sources for this key: their snr, whitened power per window bin and f0 bin."""
    key_c, key_p = jr.split(key, 4)[:2]
    f = sample_window(problem, key_c)
    scene = sample_scene(problem, key_p, f, galaxies)
    idxs, segments = source_segments(problem, scene.p, f)
    inside = (idxs >= 0) & (idxs < problem.window_bins)
    bins = jnp.clip(idxs, 0, problem.window_bins - 1)
    power = reduce(
        2 * jnp.abs(segments) ** 2 / window_power(problem, f)[bins], "s n c -> s n", "sum"
    )
    rows = jnp.arange(problem.n_sources)[:, None]
    dense = jnp.zeros((problem.n_sources, problem.window_bins))
    return (
        scene.snr,
        dense.at[rows, bins].add(power * inside),
        scene.p[:, 0] * problem.t_obs - window_start(problem, f),
    )


def band_masks(power: np.ndarray) -> np.ndarray:
    """[..., S, F] -> each source's smallest set of bins holding BAND_POWER of its power."""
    order = np.argsort(-power, axis=-1)
    sorted_power = np.take_along_axis(power, order, -1)
    before = np.cumsum(sorted_power, -1) - sorted_power
    keep = before < BAND_POWER * sorted_power.sum(-1, keepdims=True)
    mask = np.zeros_like(keep)
    np.put_along_axis(mask, order, keep, -1)
    return mask


def velocity(
    problem: LisaGB,
    flow: LisaFlow,
    xt: Float[Array, "S X"],
    t: Float[Array, ""],
    y: Float[Array, "F 6"],
    f: Float[Array, ""],
) -> tuple[Float[Array, "S X"], Float[Array, "S X"]]:
    """The straight path's velocity (x1 - xt) / (1 - t), and the mean x1 the flow implies at xt."""
    delta, m = flow(problem, xt, t, y, f)
    mu, log_sigma = reference_frame(problem, delta, f)
    sigma, theta = jnp.exp(log_sigma), path_angle(log_sigma, t)
    # w = k sin + z0 cos and m = E[k cos - z0 sin], so E[k] = w sin + m cos
    w = (xt - t * mu) / jnp.hypot(sigma * t, 1 - t)
    x1 = mu + sigma * (w * jnp.sin(theta) + m * jnp.cos(theta))
    return (x1 - xt) / (1 - t), x1


def offset_rings(window_bins: int) -> list[int]:
    """|bin - f0 bin| ring edges: 0, 1, 2, 4, ... up to the window."""
    edges = [0, 1]
    while edges[-1] < window_bins:
        edges.append(2 * edges[-1])
    return edges


def probe_subband(cfg: config.Config, band: int, problem: LisaGB, flow: LisaFlow) -> dict:
    """The record of one subband."""
    n_bins, n_slots = problem.window_bins, problem.n_sources
    started = time.perf_counter()

    galaxies = sample_galaxies(problem, jr.key(299), GALAXIES)
    draws = jax.jit(
        lambda key, t: train_batch(problem, key, jnp.full((SHARE_BATCH, 2), t), galaxies)
    )
    # train_batch splits its key into the observations'
    bands = jax.jit(
        lambda key: jax.vmap(lambda k: source_bands(problem, k, galaxies))(
            jr.split(key, SHARE_BATCH)
        )
    )

    @eqx.filter_jit
    def batched(flow, xt, t, y, f):
        return jax.vmap(lambda xt, y, f: velocity(problem, flow, xt, t, y, f)[0])(xt, y, f)

    @eqx.filter_jit
    def jacobian_power(flow, xt, t, y, f):
        def one(inputs):
            xt, y, f = inputs
            J = jax.jacrev(lambda y: velocity(problem, flow, xt, t, y, f)[0])(y)
            return reduce(jnp.square(J.astype(jnp.float32)), "s x f c -> s x f", "sum")

        # one observation at a time: its Jacobian has a row per slot and coordinate
        return jax.lax.map(one, (xt, y, f))

    # every t sees the same observations: their sources' snr, bands and f0 bins once
    keys = [jr.key(300 + k) for k in range(SHARE_BATCHES)]
    snr, power, f0_bin = (
        np.concatenate(a) for a in zip(*(map(np.asarray, bands(k)) for k in keys))
    )
    own = band_masks(power)
    others = np.stack(
        [
            own[:, [j for j in range(n_slots) if j != s]].any(1) & ~own[:, s]
            for s in range(n_slots)
        ],
        1,
    )
    snr_bin = np.clip(np.digitize(snr, SNR_EDGES) - 1, 0, len(SNR_EDGES) - 2)
    rings = offset_rings(n_bins)
    stride = max(1, n_bins // EXAMPLE_COLUMNS)
    slot_groups = np.array_split(np.arange(n_slots), min(n_slots, SLOT_GROUPS))
    shown = np.unique(np.linspace(0, n_slots - 1, min(n_slots, EXAMPLE_SLOTS)).round().astype(int))
    ring = np.clip(
        np.searchsorted(
            rings, np.abs(np.arange(n_bins) - f0_bin[..., None]), side="right"
        )
        - 1,
        0,
        len(rings) - 2,
    )
    ring_counts = np.stack([(ring == r).sum(-1) for r in range(len(rings) - 1)], -1)

    shares, jac, centres = [], [], []
    for t in T_GRID:
        # the velocity, with x_t swapped for another base draw, with the data swapped for another observation's
        parts = {k: [] for k in ("v", "x", "y")}
        for k, key in enumerate(keys):
            b = draws(key, t)
            tt = jnp.asarray(t)
            xt, xt_other = ((1 - t) * b.z0[:, i] + t * b.x1 for i in range(2))
            parts["v"].append(np.asarray(batched(flow, xt, tt, b.y, b.f)))
            parts["x"].append(np.asarray(batched(flow, xt_other, tt, b.y, b.f)))
            parts["y"].append(
                np.asarray(batched(flow, xt, tt, jnp.roll(b.y, 1, axis=0), b.f))
            )
            centres.append(np.asarray(b.f))
            if k == 0:
                sl = slice(JACOBIAN_OBSERVATIONS)
                M = np.asarray(jacobian_power(flow, xt[sl], tt, b.y[sl], b.f[sl]))
        V, VX, VY = (np.concatenate(parts[k]) for k in ("v", "x", "y"))

        def share_of(mask):
            if mask.sum() < 2:
                return dict(data=None, xt=None, n=int(mask.sum()))
            var = V[mask].var(0)
            return dict(
                data=(((V - VY)[mask] ** 2).mean(0) / (2 * var)).tolist(),
                xt=(((V - VX)[mask] ** 2).mean(0) / (2 * var)).tolist(),
                n=int(mask.sum()),
            )

        shares.append(
            dict(
                t=t,
                all=share_of(np.ones_like(snr, bool)),
                slot=[
                    share_of(np.broadcast_to(np.isin(np.arange(n_slots), group), snr.shape))
                    for group in slot_groups
                ],
                snr=[share_of(snr_bin == i) for i in range(len(SNR_EDGES) - 1)],
            )
        )

        # each slot's squared Jacobian per bin, as shares of its total: own band, other bands, rest; enrichment per ring
        n = len(M)
        total = M.sum(-1)
        split = (
            np.stack(
                [(M * own[:n, :, None]).sum(-1), (M * others[:n, :, None]).sum(-1)], -1
            )
            / total[..., None]
        )
        split = np.concatenate([split, 1 - split.sum(-1, keepdims=True)], -1)
        density = np.stack(
            [(M * (ring[:n, :, None] == r)).sum(-1) for r in range(len(rings) - 1)], -1
        )
        enrichment = (
            density
            / total[..., None]
            / np.maximum(ring_counts[:n, :, None], 1)
            * n_bins
        )
        present = ring_counts[:n, :, None] > 0
        jac.append(
            dict(
                t=t,
                split=split.mean((0, 1)).tolist(),
                enrichment=(
                    np.where(present, enrichment, 0).sum(0)
                    / np.maximum(present.sum(0), 1)
                )
                .mean(0)
                .tolist(),
                # one observation, summed over coordinates, as each slot's share per `stride` bins
                example=reduce(
                    (M[0].sum(1) / M[0].sum((1, 2))[:, None])[shown],
                    "s (f k) -> s f",
                    "sum",
                    k=stride,
                )
                .round(5)
                .tolist(),
            )
        )
        print(f"t {t}: {time.perf_counter() - started:.0f} s", flush=True)

    n_jac = len(M)
    baseline = np.stack([own[:n_jac].mean(-1), others[:n_jac].mean(-1)], -1)
    return dict(
        run=cfg.run,
        subband=band,
        f_mhz=float(np.median(np.concatenate(centres))) * 1e3,
        config=cfg.name,
        commit=cfg.commit,
        total_steps=cfg.total_steps,
        weights=cfg.weights,
        bf16=cfg.bf16,
        device=jax.devices()[0].device_kind,
        seconds=round(time.perf_counter() - started),
        coordinates=COORDINATES,
        t_grid=list(T_GRID),
        snr_edges=list(SNR_EDGES),
        window_bins=n_bins,
        patch=flow.patch,
        observations=len(snr),
        jacobian_observations=n_jac,
        band_power=BAND_POWER,
        rings=rings,
        shares=shares,
        jacobian=jac,
        baseline=np.concatenate([baseline, 1 - baseline.sum(-1, keepdims=True)], -1)
        .mean((0, 1))
        .tolist(),
        slot_groups=[[int(g[0]), int(g[-1])] for g in slot_groups],
        example=dict(
            slots=shown.tolist(),
            snr=snr[0, shown].tolist(),
            f0_bin=f0_bin[0, shown].tolist(),
            own=reduce(own[0, shown], "s (f k) -> s f", "max", k=stride).astype(int).tolist(),
            stride=stride,
        ),
    )


def main(tag: str | None) -> None:
    cfg = config.load_run()
    problems, flow, epoch = load_trained(cfg)
    row = lambda label, values: print(
        f"{label:<22}" + " ".join(f"{v:7.3f}" for v in values)
    )
    for (band, problem), held in zip(problems.items(), subband_shares(problems)):
        if held < LEAST_SHARE:
            continue
        record = probe_subband(cfg, band, problem, flow)
        record |= dict(epoch=epoch, steps=epoch * cfg.log_interval)
        out = REPORT / "data" / f"{tag or cfg.run}-band{band}.json"
        out.write_text(json.dumps(record))
        print(f"{cfg.name} {cfg.run} epoch {epoch} ({cfg.weights}), subband {band} -> {out}")
        print(f"{'':<22}" + " ".join(f"{n:>7s}" for n in COORDINATES))
        for s, j in zip(record["shares"], record["jacobian"]):
            row(f"t {s['t']} data share", s["all"]["data"])
            row(f"t {s['t']} x_t share", s["all"]["xt"])
            row(f"t {s['t']} own band", np.asarray(j["split"])[:, 0])
        print(f"own-band bin fraction {record['baseline'][0]:.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).stem if len(sys.argv) > 1 else None)
