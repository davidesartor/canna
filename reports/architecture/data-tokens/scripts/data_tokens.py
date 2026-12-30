"""What the data stream sees: STFT patch tokens per subband, and where each source's power lands among them."""

import argparse
import json
import math
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from einops import rearrange
from jaxtyping import Array, Float

from canna.lisa import config
from canna.lisa.network import stft_tokens
from canna.lisa.physics import (
    ANTENNA_HARMONICS,
    EARTH_ORBIT_SPEED,
    SPEED_OF_LIGHT,
    YEAR,
    FDOT_STD,
    equatorial_to_galactic,
    log10_fdot_mean,
)
from canna.lisa.problem import (
    LisaGB,
    subband_problems,
    window_power,
    window_start,
)
from canna.lisa.simulator import (
    add_noise,
    preprocess,
    sample_galaxies,
    sample_physical,
    sample_scene,
    sample_window,
    source_segments,
    window_quantile,
)

REPORT = Path(__file__).parents[1]
OBLIQUITY = math.radians(23.4392911)
PATCH = 16
# the loudest sources of an example window that the page marks
MARKED = 4
# the analytic curve's fdot, this many FDOT_STDs above the prior's mean: a report convention, src applies no fdot cut
FDOT_SIGMAS = 5.0
# independent blocks for the standard errors, waveforms simulated at once, f0 bins of the span quantiles
BLOCKS, CHUNK_WAVEFORMS, F0_BINS = 20, 16384, 48
# fine histograms of the continuous quantities: range and bin count
FINE = dict(
    own_share=(1.0, 4096),
    top_share=(1.0, 4096),
    guard_share=(1.0, 4096),
    cos_beta=(1.0, 20000),
    ratio=(3.0, 6000),
)
MEASURES = ("tokens99", "tokens90", "greedy99", "greedy90")
QS = (0.05, 0.5, 0.95)


def ecliptic_latitude(
    ra: Float[Array, "..."], dec: Float[Array, "..."]
) -> Float[Array, "..."]:
    """Ecliptic latitude of an equatorial (ICRS) direction [rad]."""
    sin_beta = jnp.sin(dec) * math.cos(OBLIQUITY) - jnp.cos(dec) * math.sin(
        OBLIQUITY
    ) * jnp.sin(ra)
    return jnp.arcsin(jnp.clip(sin_beta, -1, 1))


def central(cum: np.ndarray, lo: float, hi: float) -> tuple[int, int]:
    """First and last bin of the central interval holding cum's [lo, hi] share."""
    return int(np.searchsorted(cum, lo)), int(np.searchsorted(cum, hi))


def population(problem: LisaGB, n_windows: int, key) -> list[dict]:
    """One random inferred source per window: its snr² per bin, summarised as the bins and tokens that hold it."""
    patch, n_bins, guard = PATCH, problem.window_bins, problem.f0_bins[0]

    def one(key):
        key_f, key_p = jr.split(key)
        f = sample_window(problem, key_f)
        p = sample_physical(problem, key_p, f)
        idx, seg = source_segments(problem, p, f)
        rho2 = 2 * jnp.sum(
            jnp.abs(seg) ** 2 / window_power(problem, f)[jnp.clip(idx, 0, n_bins - 1)],
            -1,
        )
        return f, p, idx, rho2, window_start(problem, f)

    f, p, idx, rho2, start = jax.device_get(
        jax.lax.map(jax.jit(one), jr.split(key, n_windows), batch_size=16)
    )
    beta = np.asarray(ecliptic_latitude(p[..., 3], p[..., 4]))
    gal_l, gal_b = (np.asarray(a) for a in equatorial_to_galactic(p[..., 3], p[..., 4]))
    fdot = np.asarray(p[..., 1])
    rows = []
    # one source per window, so that the rows are independent and spread over the subband
    slots = np.random.default_rng(0).integers(0, problem.n_sources, n_windows)
    for w, s in enumerate(slots):
        r2, bins = rho2[w, s], idx[w, s]
        assert (
            bins.min() >= 0 and bins.max() < n_bins
        ), "a response leaves the window"
        cum = np.cumsum(r2) / r2.sum()
        f0_pos = p[w, s, 0] * problem.t_obs - start[w]
        token_power = (
            np.bincount(bins // patch, weights=r2, minlength=n_bins // patch)
            / r2.sum()
        )
        greedy = np.sort(token_power)[::-1].cumsum()
        row = dict(
            f=float(f[w]),
            f0=float(p[w, s, 0]),
            f0_bin=float(f0_pos),
            snr=float(np.sqrt(r2.sum())),
            fdot=float(fdot[w, s]),
            beta=float(beta[w, s]),
            gal_l=float(gal_l[w, s]),
            gal_b=float(gal_b[w, s]),
            doppler=float(
                p[w, s, 0]
                * EARTH_ORBIT_SPEED
                / SPEED_OF_LIGHT
                * abs(math.cos(beta[w, s]))
                * problem.t_obs
            ),
            drift=float(fdot[w, s] * problem.t_obs**2),
            own_share=float(token_power[int(f0_pos // patch)]),
            top_share=float(token_power.max()),
            greedy99=int(np.searchsorted(greedy, 0.99) + 1),
            greedy90=int(np.searchsorted(greedy, 0.90) + 1),
            guard_share=float(
                r2[(bins < guard) | (bins >= n_bins - guard)].sum() / r2.sum()
            ),
        )
        for level, (lo, hi) in (("99", (0.005, 0.995)), ("90", (0.05, 0.95))):
            a, b = central(cum, lo, hi)
            row[f"lo{level}"], row[f"hi{level}"] = int(bins[a]), int(bins[b])
            row[f"tokens{level}"] = int(bins[b] // patch - bins[a] // patch + 1)
            row[f"width{level}"] = int(bins[b] - bins[a] + 1)
        rows.append(row)
    return rows


def token_channels(tokens: Float[Array, "N Q"], patch: int) -> dict:
    """asinh|z| and the phase angle per channel, as [channel][token][time] ×100 integers."""
    amp, re, im = jnp.split(tokens, 3, axis=-1)
    split = lambda a: rearrange(a, "n (p c) -> c n p", p=patch)
    to_int = lambda a: np.rint(100 * np.asarray(a, np.float64)).astype(int).tolist()
    return dict(amp=to_int(split(amp)), phase=to_int(split(jnp.arctan2(im, re))))


def observations(problem: LisaGB, n_obs: int, key) -> list[dict]:
    """A few drawn windows, the galaxy's faint sources included: tokens with and without noise, whitened magnitudes, the loudest sources."""
    out = []
    key, key_g = jr.split(key)
    galaxies = sample_galaxies(problem, key_g, n=1)
    for k in jr.split(key, n_obs):
        key_f, key_p, key_o = jr.split(k, 3)
        f = sample_window(problem, key_f)
        scene = sample_scene(problem, key_p, f, galaxies)
        p = scene.p[:MARKED]
        y = preprocess(problem, add_noise(problem, key_o, scene.signal, f), f)
        y_signal = preprocess(problem, scene.signal, f)
        start = int(window_start(problem, f))
        idx, seg = source_segments(problem, p, f)
        rho2 = 2 * jnp.sum(jnp.abs(seg) ** 2 / window_power(problem, f)[idx], -1)
        sources = []
        for s in range(p.shape[0]):
            cum = np.cumsum(np.asarray(rho2[s])) / float(rho2[s].sum())
            a, b = central(cum, 0.005, 0.995)
            sources.append(
                dict(
                    f0_bin=float(p[s, 0] * problem.t_obs - start),
                    lo99=int(idx[s, a]),
                    hi99=int(idx[s, b]),
                    snr=float(jnp.sqrt(rho2[s].sum())),
                    beta=float(ecliptic_latitude(p[s, 3], p[s, 4])),
                )
            )
        magnitude = lambda v: jnp.arcsinh(jnp.sqrt(jnp.sum(jnp.square(v), -1) / 3))
        out.append(
            dict(
                f=float(f),
                start=start,
                data=token_channels(stft_tokens(y, PATCH), PATCH),
                signal=token_channels(stft_tokens(y_signal, PATCH), PATCH),
                bin_data=np.rint(100 * np.asarray(magnitude(y), np.float64))
                .astype(int)
                .tolist(),
                bin_signal=np.rint(100 * np.asarray(magnitude(y_signal), np.float64))
                .astype(int)
                .tolist(),
                sources=sources,
            )
        )
    return out


def f0_edges(problem: LisaGB) -> np.ndarray:
    """Log-spaced f0 bins over every f0 a window of the subband can infer."""
    reach = problem.response_points / 2 / problem.t_obs
    low, high = problem.centre_range
    return np.geomspace(low - reach, high + reach, F0_BINS + 1)


def window_stats(problem: LisaGB, key, f: Float[Array, ""]) -> dict:
    """The quantities of `population`, for the inferred sources of one window, on the device."""
    n_bins, guard = problem.window_bins, problem.f0_bins[0]
    n_tokens = n_bins // PATCH
    p = sample_physical(problem, key, f)
    idx, seg = source_segments(problem, p, f)
    power = window_power(problem, f)[jnp.clip(idx, 0, n_bins - 1)]
    rho2 = 2 * jnp.sum(jnp.abs(seg) ** 2 / power, -1)
    share = rho2 / rho2.sum(-1, keepdims=True)
    cum = jnp.cumsum(share, -1)
    token_power = jax.vmap(lambda b, v: jnp.zeros(n_tokens).at[b // PATCH].add(v))(
        idx, share
    )
    greedy = jnp.cumsum(-jnp.sort(-token_power, -1), -1)
    f0_token = ((p[:, 0] * problem.t_obs - window_start(problem, f)) // PATCH).astype(int)
    out = dict(
        f0=p[:, 0],
        snr=jnp.sqrt(rho2.sum(-1)),
        outside=jnp.any((idx < 0) | (idx >= n_bins), -1),
        own_share=jnp.take_along_axis(token_power, f0_token[:, None], 1)[:, 0],
        top_share=token_power.max(-1),
        guard_share=jnp.sum(
            jnp.where((idx < guard) | (idx >= n_bins - guard), share, 0), -1
        ),
        cos_beta=jnp.abs(jnp.cos(ecliptic_latitude(p[:, 3], p[:, 4]))),
    )
    for level, ends in (("99", (0.005, 0.995)), ("90", (0.05, 0.95))):
        first, last = (
            jnp.take_along_axis(
                idx,
                jnp.minimum(jnp.sum(cum < q, -1), idx.shape[1] - 1)[:, None],
                1,
            )[:, 0]
            for q in ends
        )
        out[f"tokens{level}"] = last // PATCH - first // PATCH + 1
        out[f"width{level}"] = last - first + 1
        out[f"greedy{level}"] = jnp.minimum(
            jnp.sum(greedy < int(level) / 100, -1) + 1, n_tokens
        )
    doppler = p[:, 0] * EARTH_ORBIT_SPEED / SPEED_OF_LIGHT * out["cos_beta"] * problem.t_obs
    drift = p[:, 1] * problem.t_obs**2
    antenna = ANTENNA_HARMONICS * problem.t_obs / YEAR
    out["ratio"] = out["width99"] / (2 * (doppler + drift + antenna))
    return out


@partial(jax.jit, static_argnames=("problem", "n_windows"))
def chunk_counts(
    problem: LisaGB, key, first: int, block_windows: int, n_windows: int
) -> dict:
    """Histograms of one chunk of windows, their centres stratified over the block."""
    key_u, key_p = jr.split(key)
    u = (first + jnp.arange(n_windows) + jr.uniform(key_u, (n_windows,))) / block_windows
    f = jax.vmap(partial(window_quantile, problem))(u)
    s = jax.vmap(partial(window_stats, problem))(jr.split(key_p, n_windows), f)
    s = {k: v.ravel() for k, v in s.items()}

    n_tokens = problem.window_bins // PATCH
    edges = jnp.asarray(f0_edges(problem))
    f0_bin = jnp.clip(jnp.searchsorted(edges, s["f0"]) - 1, 0, F0_BINS - 1)
    zeros = lambda *shape: jnp.zeros(shape, jnp.int64)
    counts = {
        k: zeros(F0_BINS, n_tokens + 1).at[f0_bin, s[k]].add(1) for k in MEASURES
    }
    counts["width99"] = zeros(problem.window_bins + 1).at[s["width99"]].add(1)
    for k, (top, bins) in FINE.items():
        slot = jnp.clip((s[k] / top * bins).astype(int), 0, bins - 1)
        counts[k] = zeros(bins).at[slot].add(1)
    low, high = problem.f0_range
    for k, rows, measure in (
        ("tokens99_bottom", s["f0"] <= low * (high / low) ** 0.1, "tokens99"),
        ("tokens99_top", s["f0"] >= low * (high / low) ** 0.9, "tokens99"),
        ("greedy99_loud", s["snr"] >= 100, "greedy99"),
    ):
        counts[k] = zeros(n_tokens + 1).at[s[measure]].add(rows.astype(jnp.int64))
    counts["guard_1pct"] = jnp.sum(s["guard_share"] > 0.01)
    counts["own_below_half"] = jnp.sum(s["own_share"] < 0.5)
    counts["outside"] = jnp.sum(s["outside"])
    counts["guard_share_max"] = s["guard_share"].max()
    return counts


def merge_counts(a: dict, b: dict) -> dict:
    """Two sets of histograms as one."""
    return {
        k: np.maximum(a[k], b[k]) if k.endswith("_max") else a[k] + b[k] for k in a
    }


def int_quantile(hist: np.ndarray, q: float) -> int | None:
    """The smallest value with more than a share q of the counts at or below it."""
    total = hist.sum()
    if not total:
        return None
    return int(np.searchsorted(np.cumsum(hist), q * total, side="right"))


def fine_quantile(hist: np.ndarray, top: float, q: float) -> float:
    """The q-quantile of a histogram over [0, top], linear within a bin."""
    cdf = np.concatenate([[0], np.cumsum(hist)]) / hist.sum()
    i = int(np.clip(np.searchsorted(cdf, q), 1, len(hist)))
    inside = (q - cdf[i - 1]) / max(cdf[i] - cdf[i - 1], 1e-300)
    return float((i - 1 + inside) * top / len(hist))


def summarise(counts: dict, problem: LisaGB) -> dict:
    """The numbers the tiles and the README quote, from histograms."""
    marginal = {k: counts[k].sum(0) for k in MEASURES}
    n = int(marginal["tokens99"].sum())
    out = {k: [int_quantile(marginal[k], q) for q in QS] for k in MEASURES}
    out["width99"] = [int_quantile(counts["width99"], q) for q in QS]
    for k, name in (
        ("own_share", "own_share"),
        ("top_share", "top_share"),
        ("cos_beta", "cos_beta"),
        ("ratio", "measured_over_analytic"),
    ):
        out[name] = [fine_quantile(counts[k], FINE[k][0], q) for q in QS]
    out.update(
        tokens99_p999=int_quantile(marginal["tokens99"], 0.999),
        tokens99_max=int(np.nonzero(marginal["tokens99"])[0][-1]),
        guard_share_p999=fine_quantile(counts["guard_share"], 1.0, 0.999),
        guard_share_max=float(counts["guard_share_max"]),
        guard_1pct=float(counts["guard_1pct"] / n),
        own_below_half=float(counts["own_below_half"] / n),
        tokens99_top=int_quantile(counts["tokens99_top"], 0.5),
        tokens99_bottom=int_quantile(counts["tokens99_bottom"], 0.5),
        greedy99_loud=int_quantile(counts["greedy99_loud"], 0.5),
        sample_days=problem.t_obs / PATCH / 86400,
        token_nhz=PATCH / problem.t_obs * 1e9,
        drawable_tokens=(problem.window_bins - 2 * problem.f0_bins[0]) // PATCH,
        guard_tokens=problem.f0_bins[0] / PATCH,
    )
    return out


def standard_error(values: list):
    """The standard error of the mean over independent blocks, elementwise; None where a block has no value."""
    if isinstance(values[0], list):
        return [standard_error(list(v)) for v in zip(*values)]
    if any(v is None for v in values):
        return None
    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def accumulate(
    problem: LisaGB, budget: float, blocks: int, key
) -> tuple[dict, dict, int]:
    """Histograms over independent blocks filling `budget` seconds: the total, the errors, the sources."""
    # a window simulates about 9 waveforms per inferred source
    n_windows = max(1, CHUNK_WAVEFORMS // (9 * problem.n_sources))
    run = lambda k, first, block_windows: jax.device_get(
        chunk_counts(problem, k, first, block_windows, n_windows)
    )
    # compile, then time one chunk
    run(key, 0, n_windows)
    start = time.time()
    run(key, 0, n_windows)
    seconds = time.time() - start
    chunks = max(1, int(budget / blocks / seconds))
    print(f"  {n_windows} windows per chunk in {seconds:.3f} s, {chunks} chunks per block", flush=True)

    per_block = []
    for block in range(blocks):
        total = None
        for c in range(chunks):
            out = run(
                jr.fold_in(jr.fold_in(key, block + 1), c),
                c * n_windows,
                chunks * n_windows,
            )
            total = out if total is None else merge_counts(total, out)
        per_block.append(total)
    total = per_block[0]
    for other in per_block[1:]:
        total = merge_counts(total, other)
    assert total["outside"] == 0, "a response leaves the window"
    summaries = [summarise(c, problem) for c in per_block]
    error = {
        k: standard_error([s[k] for s in summaries])
        for k in summaries[0]
        if not k.endswith("_max")
    }
    return total, error, int(total["tokens99"].sum())


def distributions(counts: dict, problem: LisaGB) -> dict:
    """What the page draws from the histograms: span quantiles per f0 bin and the share CDFs."""
    edges = f0_edges(problem)
    # bins too thin for a 5th and 95th percentile are left out
    kept = np.nonzero(counts["tokens99"].sum(1) >= 2000)[0]
    spans = {
        k: [[int_quantile(counts[k][i], q) for i in kept] for q in QS]
        for k in MEASURES
    }
    shares = {}
    for k in ("own_share", "top_share"):
        cdf = np.concatenate([[0], np.cumsum(counts[k].reshape(512, -1).sum(1))])
        shares[k] = np.round(cdf / counts[k].sum(), 6).tolist()
    f0 = np.sqrt(edges[:-1] * edges[1:])[kept].tolist()
    return dict(f0=f0, spans=spans, share_cdf=shares)


def subsample_check(rows: list[dict], summary: dict, antenna: float) -> dict:
    """z-scores of the per-source subsample's shares below the large run's quantiles (binomial errors)."""
    col = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    col["cos_beta"] = np.abs(np.cos(col["beta"]))
    col["measured_over_analytic"] = col["width99"] / (
        2 * (col["doppler"] + col["drift"] + antenna)
    )
    z = lambda hit, p: float(
        (np.mean(hit) - p) / math.sqrt(max(p * (1 - p), 1e-12) / len(rows))
    )
    out = {
        f"{k}_q50": z(col[k] <= summary[k][1], 0.5)
        for k in ("own_share", "top_share", "cos_beta", "measured_over_analytic")
    }
    out["guard_1pct"] = z(col["guard_share"] > 0.01, summary["guard_1pct"])
    out["own_below_half"] = z(col["own_share"] < 0.5, summary["own_below_half"])
    return out


def band_record(
    problem: LisaGB, band: str, n_sources: int, n_obs: int, budget: float, blocks: int
) -> dict:
    n_tokens, guard = problem.window_bins // PATCH, problem.f0_bins[0]

    # the analytic half-width of the response across the subband: doppler at |cos beta| = 1, fdot FDOT_SIGMAS above its mean, the antenna sidebands
    f0_grid = np.geomspace(*problem.f0_range, 64)
    fdot_hi = 10.0 ** (np.asarray(log10_fdot_mean(f0_grid)) + FDOT_SIGMAS * FDOT_STD)
    curve = dict(
        f0=f0_grid.tolist(),
        doppler=(f0_grid * EARTH_ORBIT_SPEED / SPEED_OF_LIGHT * problem.t_obs).tolist(),
        drift=(fdot_hi * problem.t_obs**2).tolist(),
        antenna=ANTENNA_HARMONICS * problem.t_obs / YEAR,
    )
    print(
        f"{band}: {problem.window_bins} bins, patch {PATCH}, {n_tokens} tokens, guard {guard} bins",
        flush=True,
    )
    started = time.time()
    counts, error, sources = accumulate(problem, budget, blocks, jr.key(3))
    summary = summarise(counts, problem)
    print(f"{band}: {sources:.3e} sources in {time.time() - started:.0f} s", flush=True)
    rows = population(problem, n_sources, jr.key(1))
    check = subsample_check(rows, summary, curve["antenna"])
    print(f"{band}: summary {json.dumps(summary)}")
    print(f"{band}: error {json.dumps(error)}")
    print(f"{band}: subsample z {json.dumps({k: round(v, 2) for k, v in check.items()})}", flush=True)
    return dict(
        band=band,
        t_obs=problem.t_obs,
        f0_range=list(problem.f0_range),
        overlap=list(problem.overlap),
        response_points=problem.response_points,
        window_bins=problem.window_bins,
        patch=PATCH,
        tokens=n_tokens,
        guard=guard,
        features=9 * PATCH,
        n_sources=problem.n_sources,
        curve=curve,
        draws=sources,
        blocks=blocks,
        summary=summary,
        error=error,
        subsample_z=check,
        dist=distributions(counts, problem),
        population=rows,
        observations=observations(problem, n_obs, jr.key(2)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--budget", type=float, default=300.0, help="seconds of accumulation, all subbands")
    args = parser.parse_args()
    # sources kept one by one for the page's points (one per window), and example windows
    n_sources, n_obs = (64, 2) if args.smoke else (1024, 6)
    budget, blocks = (10.0, 4) if args.smoke else (args.budget, BLOCKS)
    print(f"devices: {jax.devices()}", flush=True)
    assert jax.default_backend() == "gpu", "no GPU: bad node, resubmit with -x"
    cfg = config.load("B")
    problems = subband_problems(cfg.n_sources, **cfg.problem)
    record = dict(
        bands={
            f"band{i}": band_record(
                problem, f"band{i}", n_sources, n_obs, budget / len(problems), blocks
            )
            for i, problem in problems.items()
        }
    )
    out = REPORT / "data" / ("smoke/tokens.json" if args.smoke else "tokens.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(record, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
