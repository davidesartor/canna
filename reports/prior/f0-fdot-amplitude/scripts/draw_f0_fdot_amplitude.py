"""Draw the sources LisaGB infers per subband, the loudest S of each window: their parameters, snr and z at the prior's frame, the catalogue's curves and C(f0).

Run from the repo root (JAX: a GPU job), optionally with the seconds spent on the stratified windows:
    .venv/bin/python reports/prior/f0-fdot-amplitude/scripts/draw_f0_fdot_amplitude.py reports/prior/f0-fdot-amplitude/data [seconds]
"""

import json
import math
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from einops import rearrange

from canna.lisa.chart import physical_to_flow, prior_moments
from canna.lisa.config import Config
from canna.lisa.physics import (
    ANTENNA_HARMONICS,
    EARTH_ORBIT_SPEED,
    SKY_CATALOGUE_SOURCES,
    SOURCE_COVARIANCE,
    SOURCE_INTERCEPT,
    SOURCE_MEAN,
    SOURCE_RESIDUAL,
    SOURCE_SLOPE,
    SPEED_OF_LIGHT,
    YEAR,
    equatorial_to_galactic,
    sample_sky,
)
from canna.lisa.problem import (
    F0_BAND,
    SUBBANDS,
    WINDOW_F0,
    LisaGB,
    amplitude_unit,
    f0_window,
    subband_problems,
)
from canna.lisa.simulator import (
    sample_scene,
    source_snrs,
    subband_shares,
    window_quantile,
)

SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 390.0
SMOKE = SECONDS < 100
# the iid windows of jr.key(0), kept source by source, and their chunk
WINDOWS = 8192
CHECK_CHUNK = 256
# the stratified windows: each subband's share of the time and its windows per call
TIME_SHARE = {1: 1.4, 2: 1.0, 3: 1.2, 4: 1.0, 5: 1.0}
CHUNK = {1: 4096, 2: 1024, 3: 256, 4: 256, 5: 256}
BATCHES = 32  # independent groups of blocks, for the standard errors
GRID = 97
# the page's bins: the corner's 2-D cells and 1-D bins, the f0 histogram both divide, z, sin iota and window centres
CELLS, BINS, F0_CELLS = 64, 80, 640
Z_BINS, Z_RANGE = 60, 5.0
CENTRE_BINS = 16
VISIBLE_POINTS = 2000
# fine log10 grids the quantiles are read from
LOG_SNR = (-7.0, 5.0, 2400)
LOG_DRIFT = (-8.0, 4.0, 2400)
LOG_Z = (-6.0, 4.0, 2000)
SPAN_BINS = 4096
CUT = math.log10(1e-4)  # the catalogue's f0 cut, where the fit truncates the parent
VISIBLE_SNR = 7.0
SKY_SOURCES = 1024 if SMOKE else 65536
SKY_CHUNK = 512
SKY_GRID = 32
SKY_FLAT_BELOW = 1.5e-3  # [Hz]
MONOCHROMATIC_DRIFT = 1e-4  # [bins] fdot T^2 of the C(f0) sources


def draw(problem: LisaGB, u: jax.Array, key: jax.Array) -> dict:
    """The window at quantile u: per slot, its source's parameters, snr over the instrument, drift, span and z."""
    f = window_quantile(problem, u)
    scene = sample_scene(problem, key, f)
    p, t = scene.p, problem.t_obs
    # the flow's target z1 = (x1 - mu) / sigma, in the frame the network starts from (delta = 0)
    mean, std = prior_moments(problem, f)
    drift = p[..., 1] * t**2
    doppler = p[..., 0] * EARTH_ORBIT_SPEED / SPEED_OF_LIGHT * t
    return dict(
        f=f,
        log_f0=jnp.log10(p[..., 0]),
        log_fdot=jnp.log10(p[..., 1]),
        log_a=jnp.log10(p[..., 2]),
        snr=source_snrs(problem, p, f),
        drift=drift,
        span=2 * jnp.ceil(doppler + drift + ANTENNA_HARMONICS * t / YEAR),
        z=(physical_to_flow(problem, p, f) - mean) / std,
        log_a_unit=jnp.log10(p[..., 2] / amplitude_unit(problem, f)),
        sin_iota=jnp.sin(p[..., 6]),
        b=equatorial_to_galactic(p[..., 3], p[..., 4])[1],
    )


def histogram(x: jax.Array, lo: float, hi: float, bins: int) -> jax.Array:
    """Counts of x in equal bins over [lo, hi], dropping what falls outside."""
    i = jnp.floor((x.ravel() - lo) / (hi - lo) * bins).astype(int)
    i = jnp.where(i < 0, bins, i)
    return jnp.zeros(bins, jnp.int32).at[i].add(1, mode="drop")


def clipped_histogram(x: jax.Array, lo: float, hi: float, bins: int) -> jax.Array:
    return histogram(jnp.clip(x, lo, hi - (hi - lo) / bins / 2), lo, hi, bins)


def accumulate(d: dict, grids: dict) -> dict:
    """The counts and sums of a chunk of windows; keys ending in _max combine by maximum, the rest by sum."""
    n_sources = d["snr"].shape[-1]
    ranges = grids["range"]
    cols = [d["log_f0"], d["log_fdot"], d["log_a"]]
    visible = d["snr"] >= VISIBLE_SNR
    z = rearrange(d["z"], "w s c -> c (w s)")

    out = dict()
    for cx, cy in ((0, 1), (0, 2), (1, 2)):
        ix, iy = (
            jnp.floor((cols[c] - ranges[c][0]) / (ranges[c][1] - ranges[c][0]) * CELLS)
            .astype(int)
            .ravel()
            for c in (cx, cy)
        )
        inside = (0 <= ix) & (ix < CELLS) & (0 <= iy) & (iy < CELLS)
        flat = jnp.where(inside, iy * CELLS + ix, CELLS**2)
        out[f"pair{cx}{cy}"] = (
            jnp.zeros(CELLS**2, jnp.int32).at[flat].add(1, mode="drop")
        )
    for c in range(3):
        out[f"marginal{c}"] = histogram(cols[c], *ranges[c], BINS)
        out[f"visible{c}"] = histogram(
            jnp.where(visible, cols[c], -jnp.inf), *ranges[c], BINS
        )
    out["f0"] = clipped_histogram(cols[0], *grids["f0"], F0_CELLS)
    out["z"] = jax.vmap(histogram, (0, None, None, None))(z, -Z_RANGE, Z_RANGE, Z_BINS)
    out["z_log_abs"] = clipped_histogram(jnp.log10(jnp.abs(z)), *LOG_Z)
    out["z_sum"] = z.sum(1)
    out["z_square"] = jnp.square(z).sum(1)
    out["z_outside"] = (jnp.abs(z) > Z_RANGE).sum(1)
    out["z_max"] = jnp.abs(z).max()

    out["slot_snr"] = jax.vmap(clipped_histogram, (1, None, None, None))(
        jnp.log10(d["snr"]), *LOG_SNR
    )
    out["slot_visible"] = visible.sum(0)
    # windows per centre bin and count of visible inferred sources
    lo, hi = grids["centre"]
    where = jnp.clip(
        ((jnp.log10(d["f"]) - lo) / (hi - lo) * CENTRE_BINS).astype(int),
        0,
        CENTRE_BINS - 1,
    )
    out["centre"] = (
        jnp.zeros((CENTRE_BINS, n_sources + 1), jnp.int32)
        .at[where, visible.sum(1)]
        .add(1)
    )
    out["sin_iota"] = clipped_histogram(d["sin_iota"], -1.0, 1.0, Z_BINS)

    # (log10 fdot, log10 A) against the galaxy's at the source's f0, in residual stds
    given = SOURCE_INTERCEPT[:, None, None] + SOURCE_SLOPE[:, None, None] * cols[0]
    scatter = np.sqrt(np.diag(SOURCE_RESIDUAL))
    out["fdot_excess"] = ((cols[1] - given[0]) / scatter[0]).sum()
    out["amp_excess"] = ((cols[2] - given[1]) / scatter[1]).sum()
    out["faint"] = (d["log_a_unit"] < 0).sum()
    out["face_on"] = (jnp.abs(d["sin_iota"]) > 0.75).sum()
    out["drift_over"] = (d["drift"] > 1).sum()
    out["drift"] = clipped_histogram(jnp.log10(d["drift"]), *LOG_DRIFT)
    out["span"] = clipped_histogram(d["span"], 0.0, float(SPAN_BINS), SPAN_BINS)
    out["span_max"] = d["span"].max()
    return out


def add(total: dict | None, new: dict) -> dict:
    if total is None:
        return new
    return {
        k: np.maximum(total[k], v) if k.endswith("_max") else total[k] + v
        for k, v in new.items()
    }


def wide(counts: dict) -> dict:
    """The counts in 64 bits, for sums over many blocks."""
    return {
        k: v.astype(np.int64) if np.issubdtype(v.dtype, np.integer) else v
        for k, v in jax.device_get(counts).items()
    }


def quantile(counts: np.ndarray, lo: float, hi: float, q: float) -> float:
    """The q quantile of a histogram over [lo, hi], linear within its bin."""
    cum = np.concatenate([[0], np.cumsum(counts)])
    i = int(np.clip(np.searchsorted(cum, q * cum[-1]) - 1, 0, len(counts) - 1))
    inside = (q * cum[-1] - cum[i]) / max(counts[i], 1)
    return lo + (hi - lo) * (i + inside) / len(counts)


def statistics(c: dict) -> dict:
    """Every number the report quotes, from one set of counts."""
    n_sources = c["slot_visible"].size
    count = c["centre"].sum(0)
    windows = count.sum()
    n = windows * n_sources
    z_mean = c["z_sum"] / n
    levels = sorted({1, n_sources // 4, n_sources // 2, n_sources})
    per_bin = c["centre"].sum(1)
    with np.errstate(invalid="ignore"):
        at_least = [c["centre"][:, k:].sum(1) / per_bin for k in levels]
    cdf_snr = c["slot_snr"]
    return dict(
        visible=c["slot_visible"].sum() / n,
        none=count[0] / windows,
        all=count[n_sources] / windows,
        mean_count=(count * np.arange(n_sources + 1)).sum() / windows,
        snr_median=10 ** quantile(cdf_snr.sum(0), *LOG_SNR[:2], 0.5),
        slot_snr=np.array(
            [
                [10 ** quantile(row, *LOG_SNR[:2], q) for q in (0.1, 0.5, 0.9)]
                for row in cdf_snr
            ]
        ),
        slot_visible=c["slot_visible"] / windows,
        fdot_excess=c["fdot_excess"] / n,
        amp_excess=c["amp_excess"] / n,
        faint=c["faint"] / n,
        face_on=c["face_on"] / n,
        drift_over=c["drift_over"] / n,
        drift_median=10 ** quantile(c["drift"], *LOG_DRIFT[:2], 0.5),
        span_q999=math.floor(quantile(c["span"], 0.0, float(SPAN_BINS), 0.999)),
        z_std=np.sqrt(c["z_square"] / n - z_mean**2),
        z_outside=c["z_outside"] / n,
        z_q9999=10 ** quantile(c["z_log_abs"], *LOG_Z[:2], 0.9999),
        at_least=np.array(at_least),
    )


def estimate(batches: list[dict]) -> tuple[dict, dict, dict]:
    """The statistics over all batches, their batch-means standard errors and the summed counts."""
    total = None
    for batch in batches:
        total = add(total, batch)
    value = statistics(total)
    each = [statistics(batch) for batch in batches]
    # a batch without windows in a centre bin is left out of that bin's error
    error = dict()
    for k in value:
        values = np.stack([e[k] for e in each])
        error[k] = np.nanstd(values, axis=0, ddof=1) / np.sqrt(
            np.isfinite(values).sum(0)
        )
    return value, error, total


def jsonable(values: dict) -> dict:
    """Arrays as lists, empty bins as null."""
    out = {}
    for k, v in values.items():
        a = np.asarray(v, dtype=float)
        out[k] = np.where(np.isfinite(a), a.astype(object), None).tolist()
    return out


def page_grids(problem: LisaGB, sources: dict) -> dict:
    """The histogram ranges: f0 over all a window can infer, fdot and A over the drawn and the galaxy's sources."""
    f0 = [
        math.log10(float(f0_window(problem, window_quantile(problem, u))[i]))
        for i, u in enumerate((0.0, 1.0))
    ]
    log_f0 = sources["log_f0"].ravel()
    residual = np.random.default_rng(0).multivariate_normal(
        [0.0, 0.0], SOURCE_RESIDUAL, log_f0.size
    )
    galaxy = SOURCE_INTERCEPT + SOURCE_SLOPE * log_f0[:, None] + residual
    ranges = [f0]
    for c, key in enumerate(("log_fdot", "log_a")):
        both = galaxy[:, c], sources[key].ravel()
        a = min(float(np.quantile(x, 5e-4)) for x in both)
        b = max(float(np.quantile(x, 1 - 5e-4)) for x in both)
        ranges.append([a - 0.04 * (b - a), b + 0.04 * (b - a)])
    return dict(
        range=ranges,
        f0=f0,
        centre=[math.log10(f) for f in problem.centre_range],
    )


def draw_iid(problem: LisaGB) -> tuple[dict, dict, list[dict]]:
    """The windows of jr.key(0), source by source, with their grids and batches of counts."""

    @jax.jit
    def chunk(keys: jax.Array) -> dict:
        key_f, key_p = jnp.moveaxis(jax.vmap(jr.split)(keys), 1, 0)
        u = jax.vmap(jr.uniform)(key_f)
        return jax.vmap(partial(draw, problem))(u, key_p)

    keys = jr.split(jr.key(0), WINDOWS)
    chunks = [
        jax.device_get(chunk(keys[i : i + CHECK_CHUNK]))
        for i in range(0, WINDOWS, CHECK_CHUNK)
    ]
    sources = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    grids = page_grids(problem, sources)
    count = jax.jit(partial(accumulate, grids=grids))
    batches = [None] * BATCHES
    for i, c in enumerate(chunks):
        batches[i % BATCHES] = add(batches[i % BATCHES], wide(count(c)))
    return sources, grids, batches


def draw_stratified(
    problem: LisaGB, band: int, grids: dict, seconds: float
) -> tuple[list[dict], np.ndarray]:
    """As many blocks of stratified window centres as fit in `seconds`, and a uniform sample of visible sources."""
    n = CHUNK[band]
    root = jr.fold_in(jr.key(7), band)

    @jax.jit
    def block(i: int) -> tuple[dict, jax.Array, jax.Array]:
        key_u, key_p, key_pick = jr.split(jr.fold_in(root, i), 3)
        u = (jnp.arange(n) + jr.uniform(key_u, (n,))) / n
        d = jax.vmap(partial(draw, problem))(u, jr.split(key_p, n))
        # the highest of uniform priorities among the visible ones: a uniform sample of them
        snr = d["snr"].ravel()
        priority = jnp.where(snr >= VISIBLE_SNR, jr.uniform(key_pick, snr.shape), -1.0)
        priority, i_top = jax.lax.top_k(priority, min(VISIBLE_POINTS, snr.size))
        points = jnp.stack(
            [d[k].ravel()[i_top] for k in ("log_f0", "log_fdot", "log_a", "snr")], -1
        )
        return accumulate(d, grids), priority, points

    batches = [None] * BATCHES
    best = np.full(0, -1.0), np.zeros((0, 4))
    jax.block_until_ready(block(0))
    start, i = time.perf_counter(), 0
    # whole rounds, so the batches hold equally many blocks
    while i < BATCHES or i % BATCHES or time.perf_counter() - start < seconds:
        counts, priority, points = block(i)
        batches[i % BATCHES] = add(batches[i % BATCHES], wide(counts))
        priority = np.concatenate([best[0], np.asarray(priority)])
        points = np.concatenate([best[1], np.asarray(points)])
        keep = np.argsort(-priority)[:VISIBLE_POINTS]
        keep = keep[priority[keep] >= 0]
        best = priority[keep], points[keep]
        i += 1
    return batches, best[1]


def band_record(problem: LisaGB, sky: dict) -> dict:
    """The subband's problem and the catalogue's curves against log10 f0, with the snr-7 amplitude."""
    f_lo, f_hi = problem.f0_range
    grid = np.linspace(math.log10(f_lo), math.log10(f_hi), GRID)
    cond = SOURCE_INTERCEPT[:, None] + SOURCE_SLOPE[:, None] * grid
    unit_grid = np.asarray(
        jax.vmap(partial(amplitude_unit, problem))(jnp.asarray(10.0**grid))
    )
    c = np.interp(grid, np.log10(sky["f0"]), sky["galactic"]["C"])
    return dict(
        problem=dict(
            f0_range=[f_lo, f_hi],
            t_obs=problem.t_obs,
            n_sources=problem.n_sources,
            response_points=problem.response_points,
            window_bins=problem.window_bins,
            centre_range=list(problem.centre_range),
        ),
        curves=dict(
            log_f0=grid.tolist(),
            fdot_mean=cond[0].tolist(),
            amp_mean=cond[1].tolist(),
            amp_snr7=np.log10(VISIBLE_SNR * unit_grid / np.sqrt(c)).tolist(),
        ),
    )


def sky_average(problem: LisaGB) -> dict:
    """C(f0) = <rho^2> at A = amplitude_unit(f0), the same orientations at every f0, under an isotropic and the galactic sky."""
    keys = jr.split(jr.key(1), 6)
    n = SKY_SOURCES
    galactic = jax.vmap(sample_sky)(jr.split(keys[2], n))
    skies = dict(
        isotropic=(
            jr.uniform(keys[0], (n,), maxval=2 * jnp.pi),
            jnp.arcsin(jr.uniform(keys[1], (n,), minval=-1.0, maxval=1.0)),
        ),
        galactic=(galactic[:, 0], galactic[:, 1]),
    )
    psi = jr.uniform(keys[3], (n,), maxval=2 * jnp.pi)
    iota = jnp.arcsin(jr.uniform(keys[4], (n,), minval=-1.0, maxval=1.0))
    phi0 = jr.uniform(keys[5], (n,), maxval=2 * jnp.pi)
    grid = np.geomspace(*problem.f0_range, SKY_GRID)
    fdot = MONOCHROMATIC_DRIFT / problem.t_obs**2

    # each source alone in the window centred on it, so rho^2 = C(f0) for that orientation
    @jax.jit
    def kappa_squared(f0, lon, lat):
        ones = jnp.ones(n)
        unit = amplitude_unit(problem, f0)
        p = jnp.stack(
            [f0 * ones, fdot * ones, unit * ones, lon, lat, psi, iota, phi0], axis=-1
        )
        chunks = rearrange(p, "(c b) d -> c b d", b=SKY_CHUNK)
        rho = jax.lax.map(partial(source_snrs, problem, f=f0), chunks)
        return rho.ravel() ** 2

    out = dict(f0=grid.tolist(), sources=n, flat_below=SKY_FLAT_BELOW)
    for name, (lon, lat) in skies.items():
        c = np.stack(
            [np.asarray(kappa_squared(jnp.asarray(f0), lon, lat)) for f0 in grid]
        )
        low = c[grid < SKY_FLAT_BELOW].mean(0)
        c_low = low.mean()
        ratio = c.mean(1) / c_low
        # paired with the low-f0 mean over the same orientations, so the ratio's error is the drift's alone
        out[name] = dict(
            C=c.mean(1).tolist(),
            C_se=(c.std(1) / math.sqrt(n)).tolist(),
            C_low=float(c_low),
            C_low_se=float(low.std() / math.sqrt(n)),
            ratio=ratio.tolist(),
            ratio_se=(
                (c - ratio[:, None] * low).std(1) / math.sqrt(n) / c_low
            ).tolist(),
        )
    return out


def prior_record() -> dict:
    sigma = np.sqrt(np.diag(SOURCE_COVARIANCE))
    return dict(
        mean=SOURCE_MEAN.tolist(),
        cov=SOURCE_COVARIANCE.tolist(),
        std=sigma.tolist(),
        corr=(SOURCE_COVARIANCE / np.outer(sigma, sigma)).tolist(),
        slope=SOURCE_SLOPE.tolist(),
        intercept=SOURCE_INTERCEPT.tolist(),
        residual_std=np.sqrt(np.diag(SOURCE_RESIDUAL)).tolist(),
        residual_corr=float(
            SOURCE_RESIDUAL[0, 1]
            / math.sqrt(SOURCE_RESIDUAL[0, 0] * SOURCE_RESIDUAL[1, 1])
        ),
        cut=CUT,
    )


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = jax.devices()[0]
    print(f"device: {device.platform} {device.device_kind}  x64: {jax.config.jax_enable_x64}", flush=True)
    assert device.platform == "gpu", "a node without its GPU: resubmit elsewhere"
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "src"], capture_output=True, text=True
    ).stdout.strip()
    print(f"commit: {commit}  src dirty: {bool(dirty)}", flush=True)
    start = time.perf_counter()
    record = dict(
        commit=commit,
        src_dirty=bool(dirty),
        device=device.device_kind,
        prior=prior_record() | dict(sources=SKY_CATALOGUE_SOURCES, f0_band=F0_BAND),
        # the widest response, over the whole band
        sky_average=sky_average(
            LisaGB(response_points=SUBBANDS[5][1], f0_range=F0_BAND)
        ),
        bands={},
    )
    print(f"sky average: {SKY_SOURCES} sources, {time.perf_counter() - start:.0f} s", flush=True)
    problems = subband_problems(Config().n_sources)
    record["window_f0"] = WINDOW_F0
    shares = subband_shares(problems)
    for (band, problem), window_share in zip(problems.items(), shares):
        start = time.perf_counter()
        sources, grids, iid_batches = draw_iid(problem)
        iid_seconds = time.perf_counter() - start
        share = TIME_SHARE[band] / sum(TIME_SHARE.values())
        batches, points = draw_stratified(problem, band, grids, SECONDS * share)
        seconds = time.perf_counter() - start

        value, error, total = estimate(batches)
        iid_value, iid_error, _ = estimate(iid_batches)
        windows = int(total["centre"].sum())
        record["bands"][f"band{band}"] = band_record(
            problem, record["sky_average"]
        ) | dict(
            window_share=float(window_share),
            windows=windows,
            iid_windows=WINDOWS,
            seconds=seconds,
            grids=grids,
            batches=BATCHES,
            stats=jsonable(value),
            errors=jsonable(error),
            iid_stats=jsonable(iid_value),
            iid_errors=jsonable(iid_error),
        )
        np.savez(
            out_dir / f"band{band}.npz",
            **{k: v.astype(np.float32) for k, v in sources.items()},
        )
        np.savez_compressed(
            out_dir / f"band{band}-counts.npz",
            points=points.astype(np.float32),
            **{
                k: np.stack([b[k] for b in batches]).astype(
                    np.float64 if batches[0][k].dtype.kind == "f" else np.int32
                )
                for k in batches[0]
            },
        )

        # the stratified estimate against the iid one, in standard errors of their difference
        pulls = {
            k: np.nanmax(
                np.abs(value[k] - iid_value[k])
                / np.where(
                    np.hypot(error[k], iid_error[k]) > 0,
                    np.hypot(error[k], iid_error[k]),
                    np.nan,
                )
            )
            for k in ("visible", "none", "mean_count", "snr_median", "amp_excess", "face_on", "z_std", "slot_snr")
        }
        print(
            f"band {band}: {windows:,} stratified windows, {seconds:.0f} s ({iid_seconds:.0f} s iid);"
            f" visible {value['visible']:.5g} ± {error['visible']:.2g} (iid {iid_value['visible']:.5g} ± {iid_error['visible']:.2g}),"
            f" none {value['none']:.5g} ± {error['none']:.2g}; largest pulls {({k: round(float(v), 1) for k, v in pulls.items()})}",
            flush=True,
        )
    out = out_dir / "f0-fdot-amplitude.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
