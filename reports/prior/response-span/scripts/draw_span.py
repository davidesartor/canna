"""The snr² each prior source loses outside R response bins, against a 4096-point jaxgb reference, on a GPU.

A enters the response linearly, so each source's shape is computed once and A is integrated out exactly.
Two sets of draws: a stored one, log f0 uniform, with stratified amplitudes (response-span.npz), and a long
stream under an importance proposal, kept only as histograms of the lost share per f0 bin and block
(span-hist.npz). float32 with the noise weights tabulated in float64, checked against float64 at the end.

Run from the repo root (a GPU job: scripts/span.sbatch):
    python reports/prior/response-span/scripts/draw_span.py <out_dir> [stream seconds] [stored sources] [check sources] [control seconds]
"""

import json
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import lisaorbits
import numpy as np
from jax.scipy.special import ndtr, ndtri
from jaxgb import jaxgb
from jaxtyping import Array, Bool, Float, Int
from scipy.special import ndtr as host_ndtr

from canna.lisa.physics import (
    ANTENNA_HARMONICS,
    EARTH_ORBIT_SPEED,
    FDOT_STD,
    SOURCE_COVARIANCE,
    SOURCE_INTERCEPT,
    SOURCE_MEAN,
    SOURCE_RESIDUAL,
    SOURCE_SLOPE,
    SPEED_OF_LIGHT,
    YEAR,
    log10_fdot_mean,
    response_span,
    sample_sky,
)
from canna.lisa.problem import F0_BAND, SUBBANDS, LisaGB, noise_psd

from cut_snr import LOSS_EDGES, QUANTILES, VISIBLE_SNR, fine_edges, statistics

STREAM_SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 300.0
SOURCES = int(sys.argv[3]) if len(sys.argv) > 3 else 131072
CHECK_SOURCES = int(sys.argv[4]) if len(sys.argv) > 4 else 16384
# a second, untilted stream that the tilted one is checked against
CONTROL_SECONDS = float(sys.argv[5]) if len(sys.argv) > 5 else 60.0
# stratified draws of A per stored source, inside the share of A that puts a bin above the noise
AMPLITUDES = 16
CHUNK = 128
STREAM_CHUNK = 512
# independent groups of stream chunks, whose spread gives the standard errors
BLOCKS = 16
# 4x the old hard bound: what falls beyond it is sinc leakage of ~1e-4 of the power
REFERENCE_POINTS = 4096
# the finer reference the 4096-point one is checked against
FINE_REFERENCE_POINTS = 16384
# the amplitude the waveforms are computed at, so that float32 neither overflows nor underflows
AMPLITUDE_UNIT = 1e-22
# the above-noise shares x whose centred width each draw records, and the R whose loss it records
KEEP = (0.5, 0.9, 0.99, 0.999, 1.0)
POWERS = tuple(2**k for k in range(2, 12))
# a complex noise bin's expected power per channel, in the units where a bin's signal power sums to snr²
NOISE_POWER = 2.0
GRID = 256
# log10 A given (log10 f0, log10 fdot): the prior's conditional Gaussian, as in physics.sample_sources
AMP_FDOT_SLOPE = SOURCE_RESIDUAL[0, 1] / SOURCE_RESIDUAL[0, 0]
AMP_STD = float(np.sqrt(SOURCE_RESIDUAL[1, 1] - AMP_FDOT_SLOPE * SOURCE_RESIDUAL[0, 1]))
# the fdot cut, this many FDOT_STDs above the mean, that once gave every response a hard bound
FDOT_SIGMAS = 5.0
# stream proposal: draws per segment (below the subbands, then each subband), uniform in log f0 inside it
ALLOCATION = (0.04, 0.24, 0.18, 0.18, 0.18, 0.18)
# below this f0 visibility is a tail event: half the draws favour face-on orbits and a high fdot residual
TILT_BELOW = SUBBANDS[4][0][0]
TILT_SHIFT = 2.0


def fdot_ceiling(f0: np.ndarray) -> np.ndarray:
    return 10.0 ** (np.asarray(log10_fdot_mean(f0)) + FDOT_SIGMAS * FDOT_STD)


def draw(
    key: jax.Array, log_f0: Float[Array, ""], tilted: Bool[Array, ""]
) -> tuple[Float[Array, "8"], Float[Array, ""], Float[Array, "J"], Float[Array, ""]]:
    """One source at A = AMPLITUDE_UNIT: parameters, mean log10 A, A strata's uniforms and prior / proposal weight."""
    keys = jr.split(key, 9)
    # fdot residual in stds and |sin iota|, from the prior or a half-and-half mixture with a visible-leaning one
    favoured = tilted & (jr.uniform(keys[7], (2,)) < 0.5)
    z = jr.normal(keys[1]) + TILT_SHIFT * favoured[0]
    u = jr.uniform(keys[4])
    abs_sin_iota = jnp.where(favoured[1], jnp.cbrt(u), u)
    z_weight = 1.0 / (0.5 + 0.5 * jnp.exp(TILT_SHIFT * z - 0.5 * TILT_SHIFT**2))
    iota_weight = 1.0 / (0.5 + 1.5 * abs_sin_iota**2)
    weight = jnp.where(tilted, z_weight * iota_weight, 1.0)

    residual_fdot = FDOT_STD * z
    fdot = 10.0 ** (SOURCE_INTERCEPT[0] + SOURCE_SLOPE[0] * log_f0 + residual_fdot)
    mean_log_a = (
        SOURCE_INTERCEPT[1] + SOURCE_SLOPE[1] * log_f0 + AMP_FDOT_SLOPE * residual_fdot
    )

    # a galactic sky, an isotropic orientation, as simulator.sample_physical
    sky = sample_sky(keys[2])
    psi = jr.uniform(keys[3], maxval=2 * jnp.pi)
    iota = jnp.arcsin(abs_sin_iota) * jr.rademacher(keys[8])
    phi0 = jr.uniform(keys[5], maxval=2 * jnp.pi)
    p = jnp.concat(
        [jnp.stack([10.0**log_f0, fdot, AMPLITUDE_UNIT]), sky, jnp.stack([psi, iota, phi0])]
    )
    strata = (jnp.arange(AMPLITUDES) + jr.uniform(keys[6], (AMPLITUDES,))) / AMPLITUDES
    return p, mean_log_a, strata, weight


def noise_weights(problem: LisaGB, bins: int) -> np.ndarray:
    """1 / sqrt(noise variance) of every rfft bin and channel, in float64 as the PSD underflows float32."""
    freqs = jnp.arange(1, bins) / problem.t_obs
    weights = 1.0 / np.sqrt(np.asarray(noise_psd(problem, freqs)) * problem.t_obs / 2.0)
    return np.concatenate([np.zeros((1, 3)), weights])


def response_shape(
    reference: jaxgb.JaxGB, weights: Float[Array, "F 3"], p: Float[Array, "N 8"]
) -> Float[Array, "N M 3"]:
    """Each source's snr² per reference bin and channel."""
    p = p.at[:, 6].set(jnp.pi / 2 - p[:, 6])
    h = jnp.stack(reference.get_tdi(p, 1.5, "AET"), axis=-1)
    bins = reference.get_kmin(p[:, 0])[:, None] + jnp.arange(reference.n)
    return 2.0 * jnp.abs(h * weights[bins]) ** 2


def outside_power(
    power: Float[Array, "... M"], half_widths: Int[Array, "P"]
) -> Float[Array, "... P"]:
    """The power outside the 2m bins centred on the middle, summed from both ends so small shares do not cancel."""
    centre = power.shape[-1] // 2
    pad = [(0, 0)] * (power.ndim - 1) + [(1, 0)]
    below = jnp.pad(jnp.cumsum(power, axis=-1), pad)
    above = jnp.pad(jnp.cumsum(power[..., ::-1], axis=-1), pad)
    return below[..., centre - half_widths] + above[..., centre - half_widths]


def lost_share(
    reference: jaxgb.JaxGB, weights: Float[Array, "F 3"], p: Float[Array, "N 8"]
) -> tuple[Float[Array, "N"], Float[Array, "N P"]]:
    """Per source its snr at AMPLITUDE_UNIT and the share of its snr² outside each R in POWERS."""
    total = response_shape(reference, weights, p).sum(axis=-1)
    outside = outside_power(total, jnp.asarray(POWERS) // 2)
    snr_square = total.sum(axis=-1)
    return jnp.sqrt(snr_square), outside / snr_square[:, None]


def kept_power(
    reference: jaxgb.JaxGB,
    weights: Float[Array, "F 3"],
    p: Float[Array, "N 8"],
    mean_log_a: Float[Array, "N"],
    strata: Float[Array, "N J"],
) -> tuple[
    Float[Array, "N"],
    Float[Array, "N"],
    Float[Array, "N J"],
    Int[Array, "N J K"],
    Float[Array, "N J P"],
    Float[Array, "N P"],
]:
    """Per source its snr at AMPLITUDE_UNIT and the prior share of A above the noise; per A draw there, log10 A, the centred width holding each share in KEEP of the above-noise power, and the share each R in POWERS loses; then per source the snr outside each R."""
    shape = response_shape(reference, weights, p)

    # a bin rises above the noise iff (A / unit)² · peak > NOISE_POWER; A's draws fill that tail, stratified by its survival
    peak = jnp.max(shape, axis=(-2, -1))
    log_unit = np.log10(AMPLITUDE_UNIT)
    threshold = (log_unit + 0.5 * jnp.log10(NOISE_POWER / peak) - mean_log_a) / AMP_STD
    seen = ndtr(-threshold)
    log_a = mean_log_a[:, None] - AMP_STD * ndtri(
        jnp.maximum(seen[:, None] * strata, 1e-30)
    )
    power = 10.0 ** (2 * (log_a - log_unit))[:, :, None, None] * shape[:, None]
    # per bin and channel, the signal power past the noise's expected power there
    excess = jnp.sum(jnp.maximum(power - NOISE_POWER, 0.0), axis=-1)

    # the share of it outside the 2m bins [rint(f0 T) - m, rint(f0 T) + m), m = 1 … M/2: an R-point response holds m = R/2
    m = jnp.arange(1, REFERENCE_POINTS // 2 + 1)
    above = excess.sum(axis=-1)
    lost = outside_power(excess, m) / jnp.where(above > 0, above, 1.0)[..., None]
    width = jnp.stack(
        [2 * (jnp.argmax(lost <= 1 - x + 1e-9, axis=-1) + 1) for x in KEEP], axis=-1
    )
    loss = jnp.stack([lost[..., r // 2 - 1] for r in POWERS], axis=-1)
    # the whole response's power outside R bins, below the noise too: its square root is the snr R truncates away
    total = shape.sum(axis=-1)
    cut_snr = jnp.sqrt(outside_power(total, jnp.asarray(POWERS) // 2))
    return jnp.sqrt(total.sum(axis=-1)), seen, log_a, width, loss, cut_snr


def span(f0: np.ndarray, fdot: np.ndarray, t_obs: float) -> np.ndarray:
    """response_span before its ceil: 2 (Doppler + drift + antenna) bins."""
    return 2 * (
        (f0 * EARTH_ORBIT_SPEED / SPEED_OF_LIGHT + fdot * t_obs) * t_obs
        + ANTENNA_HARMONICS * t_obs / YEAR
    )


def prior_density(log_f0: np.ndarray) -> np.ndarray:
    """The catalogue's density in log10 f0, up to a constant."""
    return np.exp(-0.5 * (log_f0 - SOURCE_MEAN[0]) ** 2 / SOURCE_COVARIANCE[0, 0])


def stream_proposal() -> tuple[np.ndarray, ...]:
    """Per place in a chunk: its segment's lower edge and width in log10 f0, its stratum, the stratum count, its tilt."""
    edges = np.log10([F0_BAND[0], *(low for (low, _), _ in SUBBANDS.values()), F0_BAND[1]])
    counts = np.round(np.asarray(ALLOCATION) * STREAM_CHUNK).astype(int)
    counts[1] += STREAM_CHUNK - counts.sum()
    segment = np.repeat(np.arange(counts.size), counts)
    rank = np.concatenate([np.arange(n) for n in counts])
    tilted = edges[segment] < np.log10(TILT_BELOW) - 1e-9
    return edges[segment], np.diff(edges)[segment], rank, counts[segment], tilted


def stream(
    reference: jaxgb.JaxGB, weights: Float[Array, "F 3"], seconds: float, seed: int, tilt: bool
) -> tuple[dict, int, float]:
    """Histograms of the lost share per block, f0 bin and R, until `seconds` have passed."""
    proposal = stream_proposal()
    low, width, rank, count, tilted = (jnp.asarray(a) for a in proposal)
    tilted = tilted & tilt
    density = proposal[3] / proposal[1] / STREAM_CHUNK

    @jax.jit
    def chunk(key: jax.Array):
        key_f0, key_source = jr.split(key)
        log_f0 = low + width * (rank + jr.uniform(key_f0, rank.shape)) / count
        p, mean_log_a, _, weight = jax.vmap(draw)(jr.split(key_source, STREAM_CHUNK), log_f0, tilted)
        snr, lost = lost_share(reference, weights, p)
        return p[:, 0], mean_log_a, weight, snr, lost

    edges = fine_edges()
    n_f0, n_r, n_loss = edges.size - 1, len(POWERS), LOSS_EDGES.size - 1
    hist = np.zeros((BLOCKS, n_f0, n_r, n_loss))
    prior, visible, square = (np.zeros((BLOCKS, n_f0)) for _ in range(3))
    step = (LOSS_EDGES[-1] - LOSS_EDGES[0]) / n_loss
    root, i, start = jr.key(seed), 0, time.perf_counter()
    while i % BLOCKS or time.perf_counter() - start < seconds:
        f0, mean_log_a, weight, snr, lost = (
            np.asarray(a, np.float64) for a in chunk(jr.fold_in(root, i))
        )
        block = i % BLOCKS
        w = weight * prior_density(np.log10(f0)) / density
        v = w * host_ndtr((mean_log_a - np.log10(VISIBLE_SNR * AMPLITUDE_UNIT / snr)) / AMP_STD)
        f0_bin = np.clip(np.searchsorted(edges, f0, side="right") - 1, 0, n_f0 - 1)
        loss_bin = np.clip(
            ((np.log10(np.maximum(lost, 1e-30)) - LOSS_EDGES[0]) / step).astype(int), 0, n_loss - 1
        )
        index = (f0_bin[:, None] * n_r + np.arange(n_r)) * n_loss + loss_bin
        np.add.at(hist[block].reshape(-1), index.ravel(), np.repeat(v, n_r))
        prior[block] += np.bincount(f0_bin, w, n_f0)
        visible[block] += np.bincount(f0_bin, v, n_f0)
        square[block] += np.bincount(f0_bin, v**2, n_f0)
        i += 1
    out = dict(f0_edges=edges, hist=hist.astype(np.float32), prior=prior, visible=visible, visible_square=square)
    return out, i * STREAM_CHUNK, time.perf_counter() - start


def check_draws(n: int) -> tuple[jax.Array, ...]:
    """n fixed sources above 0.4 mHz, log f0 uniform, in float32 whatever the precision they are run in."""
    log_f0 = jnp.linspace(np.log10(SUBBANDS[1][0][0]), np.log10(F0_BAND[1]), n, dtype=jnp.float32)
    p, mean_log_a, _, weight = jax.vmap(draw)(jr.split(jr.key(2), n), log_f0, log_f0 < np.log10(TILT_BELOW))
    return tuple(np.asarray(a) for a in (p, mean_log_a, weight))


def check_responses(
    problem: LisaGB, p: np.ndarray, points: int, x64: bool
) -> tuple[np.ndarray, np.ndarray]:
    """snr and lost shares of the sources p, with a `points` reference in either precision."""
    jax.config.update("jax_enable_x64", True)
    weights = noise_weights(problem, int(F0_BAND[1] * problem.t_obs) + FINE_REFERENCE_POINTS)
    jax.config.update("jax_enable_x64", x64)
    dtype = np.float64 if x64 else np.float32
    reference = jaxgb.JaxGB(lisaorbits.EqualArmlengthOrbits(), t_obs=problem.t_obs, n=points)
    run = jax.jit(partial(lost_share, reference, jnp.asarray(weights, dtype)))
    size = 64
    parts = [run(jnp.asarray(p[i : i + size], dtype)) for i in range(0, len(p), size)]
    snr, lost = (np.concatenate([np.asarray(part[k], np.float64) for part in parts]) for k in (0, 1))
    jax.config.update("jax_enable_x64", False)
    return snr, lost


def quantile_shifts(draws: tuple, runs: dict) -> dict:
    """Per subband, at R and R/2, the relative move of the visible sources' loss quantiles away from float32."""
    p, mean_log_a, weight = (np.asarray(a, np.float64) for a in draws)
    snr = runs["float32"][0]
    visible = weight * prior_density(np.log10(p[:, 0])) * host_ndtr(
        (mean_log_a - np.log10(VISIBLE_SNR * AMPLITUDE_UNIT / snr)) / AMP_STD
    )
    out = {}
    for band, ((low, high), response_points) in SUBBANDS.items():
        inside = (p[:, 0] >= low) & (p[:, 0] < high)
        for r in (response_points // 2, response_points):
            quantile = {}
            for name, (_, lost) in runs.items():
                values = lost[inside, POWERS.index(r)]
                order = np.argsort(values)
                cumulative = np.cumsum(visible[inside][order]) / visible[inside].sum()
                quantile[name] = values[order][np.searchsorted(cumulative, QUANTILES)]
            out[f"{band}, R={r}"] = {
                name: (q / quantile["float32"] - 1).tolist() for name, q in quantile.items() if name != "float32"
            }
    return out


def compare(
    name: str, snr: np.ndarray, lost: np.ndarray, snr_ref: np.ndarray, lost_ref: np.ndarray
) -> dict:
    """Relative differences of snr and of the lost shares at every R."""
    relative = np.abs(lost / lost_ref - 1)
    signed = lost / lost_ref - 1
    out = dict(
        sources=snr.size,
        snr_relative_max=float(np.max(np.abs(snr / snr_ref - 1))),
        lost_relative_mean={r: float(np.mean(signed[:, k])) for k, r in enumerate(POWERS)},
        lost_relative_median={r: float(np.median(relative[:, k])) for k, r in enumerate(POWERS)},
        lost_relative_q99={r: float(np.quantile(relative[:, k], 0.99)) for k, r in enumerate(POWERS)},
    )
    print(name, json.dumps(out), flush=True)
    return out


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = jax.devices()[0]
    print(f"device: {device.device_kind} ({device.platform})", flush=True)
    problem = LisaGB(response_points=SUBBANDS[5][1], f0_range=F0_BAND)
    weights_64 = noise_weights(problem, int(F0_BAND[1] * problem.t_obs) + FINE_REFERENCE_POINTS)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "src"], capture_output=True, text=True
    ).stdout.strip()
    print(f"commit: {commit}{' (src dirty)' if dirty else ''}", flush=True)

    # float32 from here: fp64 runs at 1/32 speed on this card
    jax.config.update("jax_enable_x64", False)
    reference = jaxgb.JaxGB(
        lisaorbits.EqualArmlengthOrbits(), t_obs=problem.t_obs, n=REFERENCE_POINTS
    )
    weights = jnp.asarray(weights_64, jnp.float32)
    start = time.perf_counter()

    # the stored sources, log f0 stratified over the band, then every A draw's kept share against the reference
    log_f0 = np.log10(F0_BAND[0]) + np.log10(F0_BAND[1] / F0_BAND[0]) * (
        jnp.arange(SOURCES) + jr.uniform(jr.key(3), (SOURCES,))
    ) / SOURCES
    p, mean_log_a, strata, _ = jax.vmap(draw)(jr.split(jr.key(0), SOURCES), log_f0, jnp.zeros(SOURCES, bool))
    run = jax.jit(partial(kept_power, reference, weights))
    parts = [
        [np.asarray(a) for a in run(p[i : i + CHUNK], mean_log_a[i : i + CHUNK], strata[i : i + CHUNK])]
        for i in range(0, SOURCES, CHUNK)
    ]
    snr, seen, log_a, width, loss, cut_snr = (np.concatenate(a) for a in zip(*parts))
    seconds = time.perf_counter() - start
    f0 = np.asarray(p[:, 0], np.float64)
    f0_weight = prior_density(np.log10(f0))
    f0_weight /= f0_weight.mean()
    source_weight = f0_weight * seen
    ess = source_weight.sum() ** 2 / (source_weight**2).sum()
    np.savez(
        out_dir / "response-span.npz",
        f0=f0,
        f0_weight=f0_weight,
        snr_unit=snr.astype(np.float64) / AMPLITUDE_UNIT,
        mean_log_a=np.asarray(mean_log_a),
        seen=seen,
        log_a=log_a.astype(np.float32),
        width=width.astype(np.int16),
        loss=loss.astype(np.float32),
        cut_snr_unit=cut_snr.astype(np.float64) / AMPLITUDE_UNIT,
    )
    print(
        f"{SOURCES} stored sources x {AMPLITUDES} A in {seconds:.0f} s; prior share above the noise {np.mean(source_weight):.4g},"
        f" effective sources {ess:.0f}; median width {dict(zip(KEEP, np.median(width, axis=(0, 1)).tolist()))}",
        flush=True,
    )

    histograms, stream_sources, stream_seconds = stream(reference, weights, STREAM_SECONDS, 1, True)
    np.savez_compressed(out_dir / "span-hist.npz", **histograms)
    print(f"{stream_sources} stream sources in {stream_seconds:.0f} s, {stream_sources / stream_seconds:.0f}/s", flush=True)

    # the same statistics without the tilt, from independent draws
    control, control_sources, _ = stream(reference, weights, CONTROL_SECONDS, 4, False)
    control["hist"] = control["hist"].astype(np.float64)
    edges = control["f0_edges"]
    middle = np.sqrt(edges[1:] * edges[:-1])
    untilted = {}
    for band, ((low, high), response_points) in SUBBANDS.items():
        row = {}
        for name, data in (("tilted", histograms), ("untilted", control)):
            data = dict(data, hist=data["hist"].astype(np.float64))
            found = statistics(data, (middle >= low) & (middle < high), list(POWERS))
            k, q = POWERS.index(response_points), QUANTILES.index(0.99)
            row[name] = dict(
                visible=found["visible"], visible_se=found["visible_se"],
                q99=found["quantiles"][k][q], q99_se=found["quantiles_se"][k][q],
            )
        untilted[band] = row
        print(f"subband {band} {json.dumps(row)}", flush=True)
    print(f"{control_sources} control sources", flush=True)

    # float32 against float64, and the reference against one four times as long, on the same sources
    start = time.perf_counter()
    draws = check_draws(CHECK_SOURCES)
    single = check_responses(problem, draws[0], REFERENCE_POINTS, False)
    double = check_responses(problem, draws[0], REFERENCE_POINTS, True)
    finer = check_responses(problem, draws[0], FINE_REFERENCE_POINTS, False)
    checks = dict(
        float32=compare("float32 vs float64", *single, *double),
        reference=compare("4096 vs 16384 reference", *single, *finer),
        quantile_shifts=quantile_shifts(draws, dict(float32=single, float64=double, fine=finer)),
        untilted=untilted,
        control_sources=control_sources,
    )
    print("quantile shifts", json.dumps(checks["quantile_shifts"]), flush=True)
    print(f"checks in {time.perf_counter() - start:.0f} s", flush=True)
    np.savez_compressed(
        out_dir / "span-check.npz",
        lost_float32=single[1], lost_float64=double[1], lost_fine=finer[1],
    )

    jax.config.update("jax_enable_x64", True)
    grid = np.geomspace(*F0_BAND, GRID)
    record = dict(
        commit=commit,
        src_dirty=bool(dirty),
        device=device.device_kind,
        sources=SOURCES,
        amplitudes=AMPLITUDES,
        amp_std=AMP_STD,
        noise_power=NOISE_POWER,
        t_obs=problem.t_obs,
        f0_range=list(F0_BAND),
        subbands=[
            dict(band=band, f0_range=f0_range, response_points=response_points)
            for band, (f0_range, response_points) in SUBBANDS.items()
        ],
        bound_points=1
        << (
            response_span(F0_BAND[1], float(fdot_ceiling(F0_BAND[1])), problem.t_obs) - 1
        ).bit_length(),
        reference_points=REFERENCE_POINTS,
        keep=list(KEEP),
        powers=list(POWERS),
        seconds=seconds,
        stream_sources=stream_sources,
        stream_seconds=stream_seconds,
        stream_blocks=BLOCKS,
        stream_allocation=list(ALLOCATION),
        checks=checks,
        grid=dict(
            f0=grid.tolist(),
            ceiling=span(grid, fdot_ceiling(grid), problem.t_obs).tolist(),
            median=span(
                grid, 10.0 ** np.asarray(log10_fdot_mean(grid)), problem.t_obs
            ).tolist(),
        ),
        span_top=float(span(F0_BAND[1], float(fdot_ceiling(F0_BAND[1])), problem.t_obs)),
    )
    (out_dir / "response-span.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
