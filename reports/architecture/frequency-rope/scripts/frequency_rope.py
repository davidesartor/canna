"""RoPE on the shared frequency axis: the positions, the periods and the attention kernel they give, against what f0 needs."""

import argparse
import json
import math
import subprocess
import time
import warnings
from functools import partial
from pathlib import Path
from unittest import mock

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array, Float, Int

from canna.lisa import config
from canna.lisa.chart import flow_to_physical, physical_to_flow, sample_flow
from canna.lisa.injections import scaled_inverse
from canna.lisa.network import (
    FREQ_FINEST_PERIOD,
    STFT_GROUP,
    LisaFlow,
)
from canna.lisa.physics import (
    ANTENNA_HARMONICS,
    EARTH_ORBIT_SPEED,
    FDOT_STD,
    SPEED_OF_LIGHT,
    YEAR,
    log10_fdot_mean,
)
from canna.lisa.problem import (
    LisaGB,
    subband_problems,
    window_centre,
    window_power,
    window_start,
)
from canna.lisa.simulator import (
    sample_physical,
    sample_window,
    source_segments,
    source_snrs,
    window_quantile,
)
from canna.networks.one_way import OneWayMMDiT, rotate

REPORT = Path(__file__).parents[1]
SIZES = tuple(config.SIZES)
f32, bf16 = jnp.float32, jnp.bfloat16
# the half width's fdot, this many FDOT_STDs above the prior's mean: a report convention, src applies no fdot cut
FDOT_SIGMAS = 5.0
VISIBLE_SNR = 7.0
# independent blocks for the standard errors, and the windows each draws at once
BLOCKS, CHUNK_WINDOWS = 16, 64
# fine histograms: log10 sigma_f0 and log10 path error [bins], and the snr bins of the conditional quantiles
LOG_SIGMA = np.linspace(-4.0, 3.0, 2801)
LOG_ERROR = np.linspace(-8.0, 3.0, 5501)
LOG_SNR = np.linspace(-1.0, 4.0, 26)
LOG_SNR_FINE = np.linspace(-3.0, 5.0, 1601)
ONE_MINUS_S = np.logspace(-6, 0, 25)
# base draws per chunk for the path error, shared among its sources
PATH_DRAWS = 1 << 16


def rope_angles(
    bins: Float[Array, " T"], periods: tuple[float, ...]
) -> tuple[Float[Array, "T P"], Float[Array, "T P"]]:
    """The network's RoPE (cos, sin): turns in float64, cast to float32."""
    angles = 2 * jnp.pi * jnp.mod(bins[:, None] / jnp.asarray(periods), 1.0).astype(f32)
    return jnp.cos(angles), jnp.sin(angles)


def rope_bins(problem: LisaGB, flow: LisaFlow) -> tuple[float, ...]:
    """The network's RoPE periods (Hz) in bins."""
    return tuple(p * problem.t_obs for p in flow.rope_periods)


def captured_positions(problem: LisaGB, flow: LisaFlow, key) -> dict:
    """The (cos, sin) LisaFlow hands its backbone for data and source tokens, against rope_angles of the exact frequencies."""
    key_f, key_x = jr.split(key)
    f = sample_window(problem, key_f)
    x = sample_flow(problem, key_x, f)
    @eqx.filter_jit
    def capture(flow, x, f):
        seen = {}

        def backbone(self, tokens, c_y, c_x, rope_y, rope_x):
            seen["data"], seen["source"] = rope_y, rope_x
            _, registers, sources, _ = tokens
            return registers, sources

        with mock.patch.object(OneWayMMDiT, "__call__", backbone):
            # at t = 1 the network's guess of x1 is the noisy point itself
            flow(problem, x, jnp.asarray(1.0), jnp.zeros((problem.window_bins, STFT_GROUP)), f)
        return seen

    seen = capture(flow, x, f)

    # absolute position in Hz: window start plus the token's bins, over t_obs
    start = window_start(problem, f)
    data_bins = (
        flow.patch * np.arange(problem.window_bins // flow.patch) + (flow.patch - 1) / 2
    )
    source_bins = np.asarray(flow.source_bins(problem, x[:, 0], f))
    exact = np.asarray(
        flow_to_physical(problem, x, f)[:, 0] * problem.t_obs - start
    )
    periods = jnp.asarray(flow.rope_periods)
    expected = lambda bins: np.cos(
        2 * np.pi * np.asarray(jnp.mod((start + jnp.asarray(bins))[:, None] / problem.t_obs / periods[None], 1.0), np.float32)
    )
    return dict(
        f=float(f),
        data_bins=data_bins.tolist(),
        source_bins=exact.round(3).tolist(),
        source_bins_code=source_bins.tolist(),
        source_bins_exact=exact.tolist(),
        data_angle_err=float(np.abs(np.asarray(seen["data"][0]) - expected(data_bins)).max()),
        source_angle_err=float(np.abs(np.asarray(seen["source"][0]) - expected(exact)).max()),
    )


def source_bins_accuracy(problem: LisaGB, flow: LisaFlow) -> dict:
    """source_bins against flow_to_physical's f0 T - start, over windows and x_f, in float64; and float32 x_f's step."""
    fs = np.unique(
        np.asarray(
            jax.vmap(lambda f: window_centre(problem, f))(
                jnp.geomspace(*problem.f0_range, 64)
            )
        )
    )
    x_f = jnp.linspace(-1.0, 1.0, 2001)

    def one(f):
        x = jnp.zeros((x_f.size, 8)).at[:, 0].set(x_f)
        exact = flow_to_physical(problem, x, f)[:, 0] * problem.t_obs - window_start(
            problem, f
        )
        code = flow.source_bins(problem, x_f, f)
        x32 = x_f.astype(f32)
        step = flow.source_bins(
            problem, jnp.nextafter(x32, jnp.inf).astype(jnp.float64), f
        ) - flow.source_bins(problem, x32.astype(jnp.float64), f)
        slope = (
            flow.source_bins(problem, x_f + 1e-6, f)
            - flow.source_bins(problem, x_f - 1e-6, f)
        ) / 2e-6
        return (
            jnp.abs(code - exact).max(),
            jnp.abs(step).max(),
            slope.max(),
            code.min(),
            code.max(),
        )

    err, step, slope, low, high = (
        np.asarray(a) for a in jax.lax.map(jax.jit(one), jnp.asarray(fs))
    )
    return dict(
        windows=len(fs),
        max_err=float(err.max()),
        f32_step=float(step.max()),
        max_slope=float(slope.max()),
        drawable_low=float(low.min()),
        drawable_high=float(high.max()),
    )


def path_error(problem: LisaGB, flow: LisaFlow, n: int, key) -> dict:
    """|source_bins(guess) - source_bins(x1)| along the path x_t = (1 - t) z0 + t x1, the guess the network makes from x_t."""
    one_minus_s = np.logspace(-6, 0, 25)

    def one(key):
        key_f, key_0, key_1 = jr.split(key, 3)
        f = sample_window(problem, key_f)
        x1 = sample_flow(problem, key_1, f)[:, 0]
        z0 = jr.normal(key_0, x1.shape)
        rest = jnp.asarray(one_minus_s)[:, None]
        t = 1 - rest
        guess = t * (rest * z0 + t * x1) / (jnp.square(t) + jnp.square(rest))
        return jnp.abs(
            flow.source_bins(problem, guess, f) - flow.source_bins(problem, x1, f)[None]
        )

    err = np.asarray(jax.lax.map(jax.jit(one), jr.split(key, n), batch_size=64))
    err = np.moveaxis(err, 1, 0).reshape(one_minus_s.size, -1)
    return dict(
        one_minus_s=one_minus_s.tolist(),
        **{f"q{q}": np.percentile(err, q, axis=1).tolist() for q in (50, 90, 99)},
    )


def aligned_kernel(problem: LisaGB, flow: LisaFlow, deltas: np.ndarray) -> np.ndarray:
    """q = k = ones through the code's rotate: the score is the mean over pairs of cos(2 pi delta / period)."""
    d, periods = 2 * len(flow.rope_periods), rope_bins(problem, flow)
    ones = jnp.ones((deltas.size, 1, d), f32)
    q = rotate(ones, rope_angles(jnp.asarray(deltas), periods))
    k = rotate(ones[:1], rope_angles(jnp.zeros(1), periods))
    return np.asarray(jnp.einsum("thd,hd->t", q, k[0]) / d, np.float64)


def kernel_record(problem: LisaGB, flow: LisaFlow) -> dict:
    """The aligned kernel's shape, its sidelobes over the window and the margin of a source's own token."""
    n_bins = problem.window_bins
    dense = np.arange(0, n_bins + 0.125, 0.125)
    kern = aligned_kernel(problem, flow, dense)
    below = lambda level: (
        float(dense[np.argmax(kern < level)]) if (kern < level).any() else None
    )
    first_zero = below(0.0)
    beyond = dense >= (first_zero or n_bins)
    side = int(np.argmax(np.where(beyond, kern, -np.inf)))

    # a source u bins off its own token's centre, against the best other token in the window
    patch, centres = (
        flow.patch,
        flow.patch * np.arange(n_bins // flow.patch) + (flow.patch - 1) / 2,
    )
    own = n_bins // flow.patch // 2
    u = np.arange(-patch / 2, patch / 2 + 1e-9, 1 / 16)
    offsets = np.abs(centres[own] + u[:, None] - centres[None])
    scores = aligned_kernel(problem, flow, offsets.ravel()).reshape(offsets.shape)
    other = np.delete(scores, own, axis=1).max(1)

    fine = np.arange(0, 64 + 1e-9, 1 / 16)
    coarse = np.unique(
        np.concatenate(
            [
                np.geomspace(0.01, n_bins, 600),
                np.arange(0, n_bins + 1, max(n_bins // 1024, 1)),
            ]
        )
    )
    return dict(
        fine=dict(delta=fine.tolist(), k=aligned_kernel(problem, flow, fine).round(5).tolist()),
        coarse=dict(
            delta=coarse.round(4).tolist(),
            k=aligned_kernel(problem, flow, coarse).round(5).tolist(),
        ),
        hwhm=below(0.5),
        first_zero=first_zero,
        min_k=float(kern.min()),
        min_at=float(dense[np.argmin(kern)]),
        sidelobe=float(kern[side]),
        sidelobe_at=float(dense[side]),
        at={
            str(d): float(aligned_kernel(problem, flow, np.array([d]))[0])
            for d in (1, 2, 4, 8, 16, 32, 64, 128)
        },
        margin=dict(
            u=u.tolist(),
            own=scores[:, own].round(5).tolist(),
            other=other.round(5).tolist(),
            min=float((scores[:, own] - other).min()),
        ),
    )


def bf16_noise_block(problem: LisaGB, flow: LisaFlow, n: int, key) -> dict:
    """Logit error as position noise: one_way.rotate on bf16 q, k (eager and jit), rounding after a float32 rotation, and float32."""
    d, periods = 2 * len(flow.rope_periods), rope_bins(problem, flow)
    n_bins = problem.window_bins
    key_q, key_k, key_x = jr.split(key, 3)
    rms = lambda z: z * jax.lax.rsqrt(jnp.mean(z**2, -1, keepdims=True))
    q = rms(jr.normal(key_q, (n, 1, d))).astype(bf16)
    k = rms(jr.normal(key_k, (n, 1, d))).astype(bf16)
    xq, xk = (jr.uniform(kk, (n,), minval=0.0, maxval=n_bins) for kk in jr.split(key_x))

    def dot(qr, kr):
        return np.asarray(jnp.einsum("nhd,nhd->n", qr, kr, preferred_element_type=f32) * d**-0.5, np.float64)

    def logit(q, k, xq, xk, dtype, turn=rotate):
        """As the backbone does: q, k in `dtype` through one_way.rotate, which casts cos and sin to it."""
        return dot(*(turn(z.astype(dtype), rope_angles(x, periods)) for z, x in ((q, xq), (k, xk))))

    def logit_after(q, k, xq, xk):
        """Rotated in float32, then rounded to bf16."""
        return dot(*(rotate(z.astype(f32), rope_angles(x, periods)).astype(bf16) for z, x in ((q, xq), (k, xk))))

    def logit64(q, k, xq, xk):
        def rot(z, x):
            a = 2 * jnp.pi * x[:, None] / jnp.asarray(periods)
            z1, z2 = jnp.split(z[:, 0].astype(jnp.float64), 2, -1)
            return jnp.concatenate([z1 * jnp.cos(a) - z2 * jnp.sin(a), z1 * jnp.sin(a) + z2 * jnp.cos(a)], -1)

        return np.asarray(jnp.sum(rot(q, xq) * rot(k, xk), -1) * d**-0.5)

    h = 1e-3
    slope = (logit64(q, k, xq + h, xk) - logit64(q, k, xq - h, xk)) / (2 * h)
    exact = logit64(q, k, xq, xk)
    errors = dict(
        bf16=logit(q, k, xq, xk, bf16),
        bf16_jit=logit(q, k, xq, xk, bf16, jax.jit(rotate)),
        bf16_after=logit_after(q, k, xq, xk),
        f32=logit(q, k, xq, xk, f32),
    )
    errors = {name: value - exact for name, value in errors.items()}
    mean_square = lambda z: float(np.mean(z**2))

    # one (q, k) pair: the logit against a sub-bin shift of the query
    delta = np.linspace(-0.01, 0.01, 401)
    qs, ks = jnp.repeat(q[:1], delta.size, 0), jnp.repeat(k[:1], delta.size, 0)
    xs_q, xs_k = jnp.asarray(n_bins / 2 + 0.3 + delta), jnp.full(delta.size, n_bins / 4 + 0.7)
    return dict(
        squares=dict(logit=mean_square(exact), slope=mean_square(slope), **{n: mean_square(e) for n, e in errors.items()}),
        stair=dict(
            delta=delta.tolist(),
            f32=logit(qs, ks, xs_q, xs_k, f32).round(7).tolist(),
            bf16=logit(qs, ks, xs_q, xs_k, bf16).round(7).tolist(),
            exact=logit64(qs, ks, xs_q, xs_k).round(7).tolist(),
        ),
    )


def bf16_noise(problem: LisaGB, flow: LisaFlow, n: int, key) -> dict:
    """bf16_noise_block over BLOCKS independent blocks of n pairs, with standard errors."""
    blocks = [bf16_noise_block(problem, flow, n, k) for k in jr.split(key, BLOCKS)]
    squares = {name: np.array([b["squares"][name] for b in blocks]) for name in blocks[0]["squares"]}
    record = dict(
        pairs=BLOCKS * n,
        logit_rms=float(np.sqrt(squares["logit"].mean())),
        slope_rms=float(np.sqrt(squares["slope"].mean())),
        stair=blocks[0]["stair"],
    )
    for name in ("bf16", "bf16_jit", "bf16_after", "f32"):
        noise = np.sqrt(squares[name] / squares["slope"])
        record[f"err_{name}"] = float(np.sqrt(squares[name].mean()))
        record[f"noise_{name}"] = float(np.sqrt(squares[name].mean() / squares["slope"].mean()))
        record[f"noise_{name}_se"] = float(noise.std(ddof=1) / math.sqrt(BLOCKS))
    return record


def source_widths(
    problem: LisaGB, f: Float[Array, ""], p: Float[Array, " 8"]
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
    """A source's f0 std in bins, marginal and f0 alone, and its log fdot std, from the Fisher matrix of its response."""
    t_obs = problem.t_obs
    prior = jnp.diag(
        jnp.concatenate(
            [
                jnp.array([0.0, 1 / (FDOT_STD * math.log(10)) ** 2, 0.0]),
                jnp.full(5, 1 / jnp.pi**2),
            ]
        )
    )

    def to_physical(theta):
        return jnp.concatenate([theta[:1] / t_obs, jnp.exp(theta[1:3]), theta[3:]])

    theta = jnp.concatenate([p[:1] * t_obs, jnp.log(p[1:3]), p[3:]])
    idx, _ = source_segments(problem, p[None], f)
    power = window_power(problem, f)[idx[0]]

    def seg(theta):
        s = source_segments(problem, to_physical(theta)[None], f)[1][0]
        return jnp.stack([s.real, s.imag])

    jac = jax.jacfwd(seg)(theta)
    info = 2 * jnp.einsum("rnct,rncu,nc->tu", jac, jac, 1 / power)
    cov = scaled_inverse(info + prior)
    return jnp.sqrt(cov[0, 0]), 1 / jnp.sqrt(info[0, 0]), jnp.sqrt(jnp.diag(cov)[1])


def fisher(problem: LisaGB, n_windows: int, key) -> list[dict]:
    """Each prior source's marginal f0 std in bins, from the Fisher matrix of its own response (weak priors on fdot and angles)."""
    def one_window(key):
        key_f, key_p = jr.split(key)
        f = sample_window(problem, key_f)
        p = sample_physical(problem, key_p, f)
        sigma, conditional, sigma_fdot = jax.vmap(partial(source_widths, problem), in_axes=(None, 0))(f, p)
        return f, p, source_snrs(problem, p, f), sigma, conditional, sigma_fdot

    f, p, snr, sigma, conditional, sigma_fdot = (
        np.asarray(a)
        for a in jax.lax.map(
            jax.jit(one_window), jr.split(key, n_windows), batch_size=8
        )
    )
    return [
        dict(
            f0=float(p[w, s, 0]),
            snr=float(snr[w, s]),
            sigma=float(sigma[w, s]),
            conditional=float(conditional[w, s]),
            sigma_log_fdot=float(sigma_fdot[w, s]),
        )
        for w in range(n_windows)
        for s in range(problem.n_sources)
    ]


def histogram(index: Int[Array, "..."], weight: Float[Array, "..."], shape: tuple[int, ...]) -> Float[Array, "..."]:
    """Counts over `shape` of flat indices."""
    size = math.prod(shape)
    return jnp.bincount(index.ravel(), weight.ravel(), length=size).reshape(shape)


def bin_index(value: Float[Array, "..."], edges: np.ndarray) -> Int[Array, "..."]:
    """The bin of each value on a uniform grid of edges, the ends taking what falls outside."""
    n = edges.size - 1
    return jnp.clip(jnp.floor((value - edges[0]) / (edges[-1] - edges[0]) * n), 0, n - 1).astype(int)


def draw_chunk(problem: LisaGB, flow: LisaFlow, thresholds: Float[Array, " H"], key) -> dict:
    """Histograms of the Fisher widths and the path error over one stratified set of windows."""
    key_u, key_p, key_z = jr.split(key, 3)
    u = (jnp.arange(CHUNK_WINDOWS) + jr.uniform(key_u, (CHUNK_WINDOWS,))) / CHUNK_WINDOWS
    f = jax.vmap(partial(window_quantile, problem))(u)
    p = jax.vmap(partial(sample_physical, problem))(jr.split(key_p, CHUNK_WINDOWS), f)
    snr = jax.vmap(partial(source_snrs, problem))(p, f)
    per_window = jax.vmap(jax.vmap(partial(source_widths, problem), in_axes=(None, 0)))
    widths = jnp.stack(per_window(f, p)[:2])

    # widths by (kind, visible) and by (kind, snr bin); a non-finite width is counted apart
    finite = jnp.isfinite(widths) & (widths > 0)
    weight = finite.astype(jnp.float64)
    visible = jnp.broadcast_to(snr >= VISIBLE_SNR, widths.shape).astype(int)
    kind = jnp.broadcast_to(jnp.arange(2)[:, None, None], widths.shape)
    n_sigma, n_snr = LOG_SIGMA.size - 1, LOG_SNR.size - 1
    sigma_bin = bin_index(jnp.log10(jnp.where(finite, widths, 1.0)), LOG_SIGMA)
    snr_bin = jnp.broadcast_to(bin_index(jnp.log10(snr), LOG_SNR), widths.shape)
    by_visible = histogram((kind * 2 + visible) * n_sigma + sigma_bin, weight, (2, 2, n_sigma))
    by_snr = histogram((kind * n_snr + snr_bin) * n_sigma + sigma_bin, weight, (2, n_snr, n_sigma))
    below = (widths[..., None] < thresholds) * weight[..., None]
    below = jnp.stack([jnp.sum(below * (visible == v)[..., None], (1, 2)) for v in (0, 1)], 1)
    smallest = jnp.stack(
        [jnp.min(jnp.where(finite & (visible >= v), widths, jnp.inf), (1, 2)) for v in (0, 1)], 1
    )

    # |bins(guess) - bins(x1)| along x_t = (1 - t) z0 + t x1, the guess as LisaFlow.embed_sources makes it
    x1 = jax.vmap(partial(physical_to_flow, problem))(p, f)[..., 0]
    repeats = max(PATH_DRAWS // x1.size, 1)
    z0 = jr.normal(key_z, (*x1.shape, repeats))
    rest = jnp.asarray(ONE_MINUS_S)
    t = 1 - rest

    def window_error(f, x1, z0):
        guess = t * (rest * z0[..., None] + t * x1[:, None, None]) / (jnp.square(t) + jnp.square(rest))
        return jnp.abs(flow.source_bins(problem, guess, f) - flow.source_bins(problem, x1, f)[:, None, None])

    error = jax.vmap(window_error)(f, x1, z0)
    n_error = LOG_ERROR.size - 1
    error_bin = bin_index(jnp.log10(jnp.maximum(error, 1e-30)), LOG_ERROR)
    path = histogram(jnp.arange(t.size) * n_error + error_bin, jnp.ones(error.shape), (t.size, n_error))
    snr_fine = histogram(bin_index(jnp.log10(snr), LOG_SNR_FINE), jnp.ones(snr.shape), (LOG_SNR_FINE.size - 1,))
    return dict(
        snr=snr_fine,
        by_visible=by_visible,
        by_snr=by_snr,
        below=below,
        smallest=smallest,
        path=path,
        nonfinite=jnp.sum(~finite),
    )


def quantile(counts: np.ndarray, edges: np.ndarray, q: float) -> np.ndarray:
    """The q quantile of log-binned counts over the last axis, linear within a bin; nan where empty."""
    cumulative = np.cumsum(counts, -1)
    total = cumulative[..., -1:]
    target = q * total
    i = np.minimum((cumulative < target).sum(-1, keepdims=True), counts.shape[-1] - 1)
    inside = np.take_along_axis(counts, i, -1)
    before = np.take_along_axis(cumulative, i, -1) - inside
    with np.errstate(invalid="ignore", divide="ignore"):
        log = edges[i] + (target - before) / inside * (edges[1] - edges[0])
    return np.where(total > 0, 10.0**log, np.nan)[..., 0]


def estimate(blocks: np.ndarray, statistic) -> tuple[np.ndarray, np.ndarray]:
    """A statistic of the pooled blocks, and its standard error from its spread over the blocks."""
    per_block = np.stack([statistic(b) for b in blocks])
    # an empty block gives nan: the spread is over the others
    filled = np.isfinite(per_block).sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        spread = np.nanstd(per_block, 0, ddof=1) / np.sqrt(filled)
    return statistic(blocks.sum(0)), spread


def finite_list(a: np.ndarray, digits: int = 6) -> list | float | None:
    """Significant digits for the record, None for what is not finite."""
    a = np.asarray(a)
    if a.ndim:
        return [finite_list(v, digits) for v in a]
    return float(f"{float(a):.{digits}g}") if np.isfinite(a) else None


def sampled(problem: LisaGB, flow: LisaFlow, thresholds: dict, seconds: float, key) -> tuple[dict, dict]:
    """The Fisher width statistics and the path error from as many windows as `seconds` draws."""
    step = jax.jit(partial(draw_chunk, problem, flow, jnp.asarray(list(thresholds.values()))))
    totals, start, rounds = [None] * BLOCKS, time.monotonic(), 0
    while rounds == 0 or time.monotonic() - start < seconds:
        for block in range(BLOCKS):
            key, key_chunk = jr.split(key)
            out = jax.tree.map(np.asarray, step(key_chunk))
            if totals[block] is None:
                totals[block] = out
            else:
                smallest = np.minimum(totals[block]["smallest"], out["smallest"])
                totals[block] = jax.tree.map(np.add, totals[block], out) | dict(smallest=smallest)
        rounds += 1
    blocks = {name: np.stack([t[name] for t in totals]) for name in totals[0]}

    windows = rounds * BLOCKS * CHUNK_WINDOWS
    record = dict(
        windows=windows,
        sources=windows * problem.n_sources,
        blocks=BLOCKS,
        nonfinite=int(blocks["nonfinite"].sum()),
    )
    share, share_se = estimate(blocks["by_visible"][:, 0], lambda h: h[1].sum() / h.sum())
    record["visible_share"] = finite_list([share, share_se])
    record["snr_median"] = finite_list(estimate(blocks["snr"], lambda h: quantile(h, LOG_SNR_FINE, 0.5)))
    counts = blocks["by_visible"].sum(0)
    for i, kind in enumerate(("sigma", "conditional")):
        record[kind] = {}
        for name, keep in (("visible", slice(1, 2)), ("all", slice(0, 2))):
            hist = blocks["by_visible"][:, i, keep].sum(1)
            q, se = estimate(hist, lambda h: np.stack([quantile(h, LOG_SIGMA, level) for level in (0.05, 0.5, 0.95)]))
            entry = dict(
                n=int(counts[i, keep].sum()),
                q=finite_list(q),
                se=finite_list(se, 3),
                min=finite_list(blocks["smallest"][:, i, int(name == "visible")].min()),
                below={},
            )
            if entry["n"]:
                for j, threshold in enumerate(thresholds):
                    pairs = np.stack([blocks["below"][:, i, keep, j].sum(1), hist.sum(1)], 1)
                    value, error = estimate(pairs, lambda c: c[0] / c[1])
                    entry["below"][threshold] = finite_list([value, error])
                    entry["below"][threshold].append(int(pairs[:, 0].sum()))
            record[kind][name] = entry
        # quantiles against snr, where a bin holds enough sources
        hist = blocks["by_snr"][:, i]
        q, se = estimate(hist, lambda h: np.stack([quantile(h, LOG_SIGMA, level) for level in (0.05, 0.5, 0.95)]))
        filled = hist.sum((0, 2)) >= 1000
        record[kind]["by_snr"] = dict(
            snr=finite_list(10 ** ((LOG_SNR[1:] + LOG_SNR[:-1]) / 2)[filled]),
            n=hist.sum((0, 2))[filled].astype(int).tolist(),
            q=finite_list(q[:, filled], 4),
            se=finite_list(se[:, filled], 2),
        )

    path = dict(one_minus_s=ONE_MINUS_S.tolist(), draws=int(blocks["path"].sum(0)[0].sum()))
    for level in (50, 90, 99):
        q, se = estimate(blocks["path"], lambda h: quantile(h, LOG_ERROR, level / 100))
        path[f"q{level}"], path[f"se{level}"] = finite_list(q), finite_list(se, 3)
    return record, path


def band_record(
    problem: LisaGB,
    band: str,
    flows: dict[str, LisaFlow],
    xs: LisaFlow,
    n_path: int,
    n_fisher: int,
    n_noise: int,
    seconds: float,
) -> dict:
    flow = flows["B"]
    for size, other in flows.items():
        for name in ("rope_periods", "freq_periods", "c_periods"):
            assert getattr(other, name) == getattr(
                flow, name
            ), f"{size} has other {name}"
    n_bins, patch = problem.window_bins, flow.patch
    f_lo, f_hi = problem.f0_range
    half_width = (
        lambda f0: f0 * EARTH_ORBIT_SPEED / SPEED_OF_LIGHT * problem.t_obs
        + 10.0 ** (float(log10_fdot_mean(f0)) + FDOT_SIGMAS * FDOT_STD) * problem.t_obs**2
        + ANTENNA_HARMONICS * problem.t_obs / YEAR
    )
    periods = rope_bins(problem, flow)
    lattice = [abs(patch / p - round(patch / p)) for p in periods]
    print(
        f"{band}: {n_bins} bins, rope {periods[0]:.3g}..{periods[-1]:.4g}",
        flush=True,
    )
    record = dict(
        band=band,
        t_obs=problem.t_obs,
        f0_range=[f_lo, f_hi],
        window_bins=n_bins,
        patch=patch,
        guard=problem.f0_bins[0],
        n_sources=problem.n_sources,
        sizes={
            s: dict(
                head_dim=config.load(s).network["hidden_dim"]
                // config.load(s).network["num_heads"],
                pairs=len(f.rope_periods),
            )
            for s, f in flows.items()
        },
        # RoPE periods (Hz in the network) in bins, positions absolute in Hz
        rope_periods=list(periods),
        lattice_alias=lattice,
        # f0's and the data tokens' frequency features, Hz periods in bins
        freq_periods=[p * problem.t_obs for p in flow.freq_periods],
        freq_finest=FREQ_FINEST_PERIOD,
        half_width=dict(low=half_width(f_lo), high=half_width(f_hi)),
    )
    clock = time.monotonic()
    lap = lambda stage: print(f"{band}: {stage} done at {time.monotonic() - clock:.0f} s", flush=True)
    # deterministic quantities and bf16 rounding on CPU: this card only emulates bf16
    with jax.default_device(jax.devices("cpu")[0]):
        record["positions"] = captured_positions(problem, xs, jr.key(3))
        lap("positions")
        record["source_bins"] = source_bins_accuracy(problem, flow)
        lap("source bins")
        record["kernel"] = kernel_record(problem, flow)
        lap("kernel")
        record["bf16"] = bf16_noise(problem, flow, n_noise, jr.key(5))
    lap("bf16")
    on_device = bf16_noise_block(problem, flow, n_noise, jr.split(jr.key(5), BLOCKS)[0])["squares"]
    with jax.default_device(jax.devices("cpu")[0]):
        on_cpu_block = bf16_noise_block(problem, flow, n_noise, jr.split(jr.key(5), BLOCKS)[0])["squares"]
    record["bf16"]["device_check"] = {
        name: [math.sqrt(on_cpu_block[name] / on_cpu_block["slope"]), math.sqrt(on_device[name] / on_device["slope"])]
        for name in ("bf16", "bf16_jit", "bf16_after", "f32")
    }
    print(f"{band}: bf16 noise cpu/device {record['bf16']['device_check']}", flush=True)
    print(
        f"{band}: kernel hwhm {record['kernel']['hwhm']}, zero {record['kernel']['first_zero']}, min {record['kernel']['min_k']:.3f}; bf16 noise {record['bf16']['noise_bf16']:.2e} bins",
        flush=True,
    )
    # the 64-window draw plotted source by source, and the plain path estimator it is checked against
    record["fisher"] = fisher(problem, n_fisher, jr.key(6))
    lap("plotted fisher")
    record["path_check"] = path_error(problem, flow, n_path, jr.key(4))
    lap("path check")
    thresholds = dict(
        kernel=record["kernel"]["hwhm"],
        finest=FREQ_FINEST_PERIOD,
        bf16=record["bf16"]["noise_bf16"],
    )
    record["fisher_stats"], record["path"] = sampled(problem, flow, thresholds, seconds, jr.key(7))
    lap("sampling")
    stats = record["fisher_stats"]
    print(
        f"{band}: {stats['windows']} windows, {stats['sources']} sources, {record['path']['draws']} path draws, "
        f"visible share {stats['visible_share']}, sigma visible {stats['sigma']['visible']['q']} +- {stats['sigma']['visible']['se']}",
        flush=True,
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seconds", type=float, default=60.0, help="sampling time per subband")
    args = parser.parse_args()
    print(f"devices: {jax.devices()}", flush=True)
    assert jax.default_backend() == "gpu", "expected a GPU: on a CPU node, resubmit elsewhere"
    n_path, n_fisher, n_noise = (64, 2, 256) if args.smoke else (512, 64, 1 << 13)
    seconds = 2.0 if args.smoke else args.seconds
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    src_dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], capture_output=True, text=True).stdout.strip())
    cfg = config.load("B")
    problems = subband_problems(cfg.n_sources, **cfg.problem)
    # one network serves every subband, sized by the one with the most sources
    widest = max(problems.values(), key=lambda problem: problem.n_sources)
    flows = {
        size: eqx.filter_eval_shape(
            lambda key, s=size: LisaFlow(
                widest, **config.load(s).network, key=key
            ),
            jr.key(0),
        )
        for size in SIZES
    }
    xs = LisaFlow(widest, **config.load("XS").network, key=jr.key(0))
    record = dict(
        commit=commit,
        src_dirty=src_dirty,
        device=jax.devices()[0].device_kind,
        bands={
            f"band{i}": band_record(
                problem, f"band{i}", flows, xs, n_path, n_fisher, n_noise, seconds
            )
            for i, problem in problems.items()
        },
    )
    out = REPORT / "data" / ("smoke/rope.json" if args.smoke else "rope.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, separators=(",", ":")))
    for band, r in record["bands"].items():
        sig = np.array([s["sigma"] for s in r["fisher"]])
        print(
            f"{band}: sigma_f0 bins 5/50/95% {np.percentile(sig, [5, 50, 95]).round(5).tolist()}, source_bins max err {r['source_bins']['max_err']:.2e}, captured angle err {r['positions']['data_angle_err']:.1e}/{r['positions']['source_angle_err']:.1e}"
        )
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
