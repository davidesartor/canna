"""The forward model's three checks: jaxgb's TDI X against Babak et al.'s, the sky-averaged sensitivity's slope, the noise generator.

Run from the repo root (JAX: a job, not the login node); a second argument `smoke` cuts the counts:
    sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 \
        reports/diagnostics/forward-model/scripts/forward-model.sbatch [smoke]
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
import numpy as np
from einops import rearrange
from jaxgb.jaxgb import JaxGB
from jaxtyping import Array, Complex, Float, Key
from scipy import stats
from scipy.stats import qmc

from canna.lisa.physics import SPEED_OF_LIGHT
from canna.lisa.problem import (
    SUBBANDS,
    LisaGB,
    noise_psd,
    single_link_noise,
    subband_problems,
    window_power,
)
from canna.lisa.simulator import sample_observation, sample_physical, sample_window

SMOKE = len(sys.argv) > 2 and sys.argv[2] == "smoke"

TDI_SEED = 0
# windows per subband, and the loudest sources compared in each
TDI_WINDOWS = 2048 if SMOKE else 4096
TDI_SOURCES = 4
TDI_CHUNK = 256
TDI_LOW = 3e-3  # [Hz]
TDI_HIGH = (9e-3, 11e-3)  # [Hz]
TDI_STORED = 2048  # sources per subband kept in tdi.npz
TDI_F_BINS = 48
# independent blocks of windows behind every batch-means standard error
BLOCKS = 32
QUANTILES = dict(p90=0.9, p99=0.99, p999=0.999, p9999=0.9999)

SKY_SEED = 0
# scrambled-Sobol sky directions: independent scrambles give the standard error
SKY_REPLICATES = 16
SKY_DRAWS = SKY_REPLICATES * (256 if SMOKE else 4096)
SKY_CHUNK = 4096
# psi enters a linear polarisation as cos 2psi, sin 2psi: these two average it exactly
SKY_PSI = (0.0, np.pi / 4)
SKY_GRID = np.logspace(np.log10(2e-4), np.log10(3e-2), 16)
SKY_FIT_POINTS = 8
SKY_FLAT_BELOW = 4e-3  # [Hz]

NOISE_SEED = 0
NOISE_DRAWS = 20_000 if SMOKE else 1_000_000
NOISE_CHUNK = 1000
NOISE_BLOCKS = 20 if SMOKE else 100
# histogram of the whitened real part for the KS test, fine enough that binning stays below D's noise
NOISE_HIST_BINS = 2**22
NOISE_HIST_HALF = 4.5
NOISE_F = 1.40457e-3  # [Hz]
NOISE_PROBLEM = dict(n_sources=1, response_points=256, f0_range=(1.0e-3, 2.0e-3))

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
start_time = time.time()
commit = subprocess.run(
    ["git", "rev-parse", "HEAD"], capture_output=True, text=True
).stdout.strip()
src_dirty = bool(
    subprocess.run(
        ["git", "status", "--porcelain", "src"], capture_output=True, text=True
    ).stdout.strip()
)
record = dict(
    commit=commit,
    src_dirty=src_dirty,
    jax_version=jax.__version__,
    device=jax.devices()[0].device_kind,
    smoke=SMOKE,
)
print("device", jax.devices(), "commit", commit, "src dirty", src_dirty)


def batch_se(statistic, *columns: np.ndarray) -> float:
    """Batch-means standard error of a statistic over BLOCKS equal blocks of the rows."""
    split = [np.array_split(c, BLOCKS) for c in columns]
    values = [statistic(*block) for block in zip(*split)]
    return float(np.std(values, ddof=1) / np.sqrt(BLOCKS))

problems = subband_problems(dict.fromkeys(SUBBANDS, TDI_SOURCES))
# the sky average reads the A, E response at one frequency at a time: any subband's will do
problem = problems[3]
response = problem.response
f_star = float(np.mean(response.fstar))
arm_length = float(np.mean(response.arm_length))
print(f"f* {f_star * 1e3:.3f} mHz")


def tdi_x(response: JaxGB, params: Float[Array, "N 8"]) -> tuple[Complex[Array, "N R"], ...]:
    """jaxgb's X as get_tdi returns it, rebuilt by hand, and Babak et al.'s eq. 14 X, on the same link envelopes."""
    gs = response._get_gs(params)
    x = (params[:, 0:1] + params[:, 1:2] * response.tm) / f_star
    delay = jnp.exp(-1j * x)
    one_minus_d2 = 1.0 - delay**2
    g12, g23, g31, g13, g32, g21 = rearrange(gs, "n l t -> l n t")
    jaxgb_x = -one_minus_d2 * ((g21 - g31) + delay * (g12 - g13))
    babak_x = one_minus_d2 * ((g13 - g12) + delay * (g31 - g21))
    spectra = (
        jnp.fft.fftshift(jnp.fft.fft(jnp.stack([jaxgb_x, babak_x]), axis=-1), axes=-1)
        * 0.5
        * response.dtm
    )
    return response.get_tdi(params, 1.5, "XYZ")[0], spectra[0], spectra[1]


def tdi_compare(response: JaxGB, params: Float[Array, "N 8"]) -> Float[Array, "3 N"]:
    """Per source: relative L2 difference Babak - jaxgb, power ratio - 1, and the rebuild's error."""
    reference, jaxgb_x, babak_x = tdi_x(response, params)
    norm = partial(jnp.linalg.norm, axis=-1)
    return jnp.stack(
        [
            norm(babak_x - jaxgb_x) / norm(jaxgb_x),
            (norm(babak_x) / norm(jaxgb_x)) ** 2 - 1.0,
            norm(jaxgb_x - reference) / norm(reference),
        ]
    )


# TDI: the same number of windows per subband, centres from sample_window, every source on its own response
def tdi_check(problem: LisaGB, key: Key[Array, ""]) -> Float[Array, "4 N"]:
    """Per source of one subband's windows: its f0, then tdi_compare's three."""
    key_f, key_p = jr.split(key)
    fs = jax.vmap(partial(sample_window, problem))(jr.split(key_f, TDI_WINDOWS))
    p = jax.lax.map(
        lambda kf: sample_physical(problem, kf[0], kf[1]),
        (jr.split(key_p, TDI_WINDOWS), fs),
        batch_size=64,
    )
    p = rearrange(p, "w s d -> (w s) d")
    p = p.at[:, 6].set(jnp.pi / 2 - p[:, 6])
    checks = jax.lax.map(
        partial(tdi_compare, problem.response),
        rearrange(p, "(c n) d -> c n d", n=TDI_CHUNK),
    )
    return jnp.concat([p[None, :, 0], rearrange(checks, "c k n -> k (c n)")])


keys = jr.split(jr.key(TDI_SEED), len(problems))
per_band = [
    np.asarray(jax.jit(partial(tdi_check, q))(k))
    for q, k in zip(problems.values(), keys)
]
# rows are ordered by block of windows, each block holding every subband
per_band = [np.array_split(c, BLOCKS, axis=1) for c in per_band]
f0, rel, power_dev, reimpl = np.concat(
    [band[i] for i in range(BLOCKS) for band in per_band], axis=1
)
in_low = lambda f: f <= TDI_LOW
in_high = lambda f: (f >= TDI_HIGH[0]) & (f <= TDI_HIGH[1])
low, high = in_low(f0), in_high(f0)
loglog_slope = lambda f, r: np.polyfit(np.log(f), np.log(r), 1)[0]
slope = loglog_slope(f0, rel)
record |= dict(
    tdi_seed=TDI_SEED,
    tdi_windows=TDI_WINDOWS * len(problems),
    tdi_response_points=[p.response_points for p in problems.values()],
    tdi_sources=int(f0.size),
    tdi_low_hz=TDI_LOW,
    tdi_high_lo_hz=TDI_HIGH[0],
    tdi_high_hi_hz=TDI_HIGH[1],
    tdi_sources_low=int(low.sum()),
    tdi_sources_high=int(high.sum()),
    tdi_rel_max_low=float(rel[low].max()),
    tdi_rel_median_low=float(np.median(rel[low])),
    tdi_rel_median_low_se=batch_se(lambda f, r: np.median(r[in_low(f)]), f0, rel),
    tdi_rel_max_high=float(rel[high].max()),
    tdi_rel_median_high=float(np.median(rel[high])),
    tdi_rel_median_high_se=batch_se(lambda f, r: np.median(r[in_high(f)]), f0, rel),
    tdi_rel_max=float(rel.max()),
    tdi_rel_loglog_slope=float(slope),
    tdi_rel_loglog_slope_se=batch_se(loglog_slope, f0, rel),
    tdi_power_dev_max_low=float(np.abs(power_dev[low]).max()),
    tdi_power_dev_median_high=float(np.median(np.abs(power_dev[high]))),
    tdi_power_dev_median_high_se=batch_se(
        lambda f, d: np.median(np.abs(d[in_high(f)])), f0, power_dev
    ),
    tdi_power_dev_max_high=float(np.abs(power_dev[high]).max()),
    tdi_power_dev_max=float(np.abs(power_dev).max()),
    tdi_jaxgb_reimpl_max=float(reimpl.max()),
)
for quantity, values in (("rel", rel), ("power_dev", np.abs(power_dev))):
    for part, keep, select in (
        ("low", low, in_low),
        ("high", high, in_high),
        ("all", slice(None), lambda f: slice(None)),
    ):
        for label, q in QUANTILES.items():
            name = f"tdi_{quantity}_{label}_{part}"
            record[name] = float(np.quantile(values[keep], q))
            record[f"{name}_se"] = batch_se(
                lambda f, v: np.quantile(v[select(f)], q), f0, values
            )
# conditional quantiles of the error over log-f0 bins, from every source
f_edges = np.geomspace(f0.min(), f0.max(), TDI_F_BINS + 1)
f_bin = np.clip(np.digitize(f0, f_edges) - 1, 0, TDI_F_BINS - 1)
rel_q = np.array([np.quantile(rel[f_bin == i], [0.16, 0.5, 0.84]) for i in range(TDI_F_BINS)])
stored = slice(None, None, max(1, f0.size // (TDI_STORED * len(problems))))
np.savez(
    out_dir / "tdi.npz",
    f0=f0[stored],
    rel=rel[stored],
    power_dev=power_dev[stored],
    f_star=f_star,
    f_edges=f_edges,
    rel_q=rel_q.T,
    bin_sources=np.bincount(f_bin, minlength=TDI_F_BINS),
)
print(
    f"TDI over {f0.size} sources: rel max {rel[low].max():.3e} / median"
    f" {np.median(rel[low]):.3e} up to 3 mHz, median {np.median(rel[high]):.3e} /"
    f" max {rel[high].max():.3e} at 10 mHz ({high.sum()}), slope {slope:.3f};"
    f" |power - 1| max {np.abs(power_dev).max():.3e}; rebuilt vs get_tdi {reimpl.max():.1e};"
    f" {time.time() - start_time:.0f} s"
)

# sky-averaged sensitivity from the quasi-Monte-Carlo A, E response of plus-polarised unit sources
def sky_directions(seed: int) -> np.ndarray:
    """(lon, lat) of SKY_DRAWS isotropic directions, one scrambled Sobol set per replicate."""
    u = np.stack(
        [
            qmc.Sobol(2, scramble=True, rng=rng).random(SKY_DRAWS // SKY_REPLICATES)
            for rng in np.random.default_rng(seed).spawn(SKY_REPLICATES)
        ]
    )
    return np.stack([2 * np.pi * u[..., 0], np.arcsin(2 * u[..., 1] - 1)], axis=-1)


def response_power_sum(response: JaxGB, f: Float[Array, ""], sky: Float[Array, "N 2"]) -> Float[Array, "3"]:
    """A, E, T power of unit sources at f, summed over directions, averaged over psi."""
    ones = jnp.ones(sky.shape[0])
    total = 0.0
    for psi in SKY_PSI:
        params = jnp.stack(
            [f * ones, 0 * ones, ones, sky[:, 0], sky[:, 1], psi * ones, jnp.pi / 2 * ones, 0 * ones],
            axis=-1,
        )
        aet = jnp.stack(response.get_tdi(params, 1.5, "AET"), axis=1)
        total += jnp.sum(jnp.abs(aet) ** 2, axis=(0, -1))
    return total / len(SKY_PSI)


def mean_response_power(response: JaxGB, sky: np.ndarray) -> np.ndarray:
    """Sky-averaged A, E, T response power, per replicate and frequency."""
    power_sum = jax.jit(partial(response_power_sum, response))
    totals = [
        [
            sum(
                np.asarray(power_sum(f_c, chunk))
                for chunk in np.split(replicate, max(1, len(replicate) // SKY_CHUNK))
            )
            for f_c in SKY_GRID
        ]
        for replicate in sky
    ]
    return 8.0 * np.asarray(totals) / sky.shape[1] / problem.t_obs**2


sky = sky_directions(SKY_SEED)
replicate_power = mean_response_power(response, sky)
# the response's time grid, doubled, on one replicate
fine_response = JaxGB(response.orbits, t_obs=problem.t_obs, n=2 * response.n)
grid_error = np.abs(
    mean_response_power(fine_response, sky[:1])[0, :, :2] / replicate_power[0, :, :2] - 1
).max()
psd = np.asarray(noise_psd(problem, jnp.asarray(SKY_GRID)))
x = 2 * np.pi * SKY_GRID * arm_length / SPEED_OF_LIGHT
p_oms, p_acc = (
    np.asarray(v) for v in single_link_noise(problem, jnp.asarray(SKY_GRID))
)
s_robson = (
    10.0
    / (3.0 * arm_length**2)
    * (
        p_oms
        + 2.0
        * (1.0 + np.cos(SKY_GRID / f_star) ** 2)
        * p_acc
        / (2 * np.pi * SKY_GRID) ** 4
    )
    * (1.0 + 0.6 * (SKY_GRID / f_star) ** 2)
)
log_f = np.log(SKY_GRID)
fit = slice(0, SKY_FIT_POINTS)
flat = SKY_GRID < SKY_FLAT_BELOW


def sky_summary(response_power: np.ndarray) -> tuple[dict, dict]:
    """The ratio curves over Robson and their summary numbers, for one sky average."""
    s_sky = 1.0 / np.sum(response_power[:, :2] / psd[:, :2], axis=-1)
    s_sky_aet = 1.0 / np.sum(response_power / psd, axis=-1)
    s_sky_length = 1.0 / np.sum(
        response_power[:, :2] / (psd[:, :2] / (4 * x[:, None] ** 2)), axis=-1
    )
    ratio, ratio_aet, ratio_length = (
        s / s_robson for s in (s_sky, s_sky_aet, s_sky_length)
    )
    curves = dict(ratio=ratio, ratio_aet=ratio_aet, ratio_length=ratio_length)
    loglog_slope = lambda r, rows: np.polyfit(log_f[rows], np.log(r[rows]), 1)[0]
    numbers = dict(
        sky_slope=loglog_slope(ratio, fit),
        sky_slope_below_4mHz=loglog_slope(ratio, flat),
        sky_slope_aet=loglog_slope(ratio_aet, fit),
        sky_slope_length=loglog_slope(ratio_length, fit),
        sky_ratio_min_below_4mHz=ratio[flat].min(),
        sky_ratio_max_below_4mHz=ratio[flat].max(),
        sky_ratio_mean_below_4mHz=ratio[flat].mean(),
    )
    return curves, {k: float(v) for k, v in numbers.items()}


curves, numbers = sky_summary(replicate_power.mean(axis=0))
replicates = [sky_summary(p) for p in replicate_power]
replicate_se = lambda values: np.std(values, axis=0, ddof=1) / np.sqrt(SKY_REPLICATES)
ratio = curves["ratio"]
record |= dict(
    sky_seed=SKY_SEED,
    sky_draws=SKY_DRAWS,
    sky_replicates=SKY_REPLICATES,
    sky_time_grid_error=float(grid_error),
    sky_grid_points=SKY_GRID.size,
    sky_grid_lo_hz=float(SKY_GRID[0]),
    sky_grid_hi_hz=float(SKY_GRID[-1]),
    sky_fit_points=SKY_FIT_POINTS,
    sky_fit_hi_hz=float(SKY_GRID[SKY_FIT_POINTS - 1]),
    **numbers,
)
record |= {
    f"{k}_se": float(replicate_se([n[k] for _, n in replicates])) for k in numbers
}
np.savez(
    out_dir / "sky.npz",
    f=SKY_GRID,
    **curves,
    **{f"{k}_se": replicate_se([c[k] for c, _ in replicates]) for k in curves},
)
print("sky-averaged S / Robson:", np.array2string(ratio, precision=6))
print(
    f"  slope {record['sky_slope']:+.6f} +- {record['sky_slope_se']:.1e} (first {SKY_FIT_POINTS}),"
    f" {record['sky_slope_below_4mHz']:+.6f} (< 4 mHz), A+E+T {record['sky_slope_aet']:+.6f},"
    f" fractional length {record['sky_slope_length']:+.6f}; time grid {grid_error:.1e};"
    f" {time.time() - start_time:.0f} s"
)

# noise generator: pure-noise windows whitened by window_power, accumulated block by block
noise_problem = LisaGB(**NOISE_PROBLEM)
f_window = jnp.asarray(NOISE_F)
silent = jnp.array([[NOISE_F, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
power = window_power(noise_problem, f_window)
bins = noise_problem.window_bins


def moments(a: Float[Array, "..."], b: Float[Array, "..."]) -> Float[Array, "6"]:
    """The sums a correlation needs: count, a, b, a^2, b^2, ab."""
    return jnp.stack(
        [jnp.asarray(a.size, a.dtype), a.sum(), b.sum(), (a**2).sum(), (b**2).sum(), (a * b).sum()]
    )


def correlation(m: np.ndarray) -> float:
    n, a, b, aa, bb, ab = m
    return float((ab / n - a * b / n**2) / np.sqrt((aa / n - (a / n) ** 2) * (bb / n - (b / n) ** 2)))


def noise_chunk(histogram: Array, keys: Key[Array, " W"]) -> tuple[Array, tuple]:
    noise = jax.vmap(lambda k: sample_observation(noise_problem, k, silent, f_window))(keys)
    whitened = noise / jnp.sqrt(power)
    re, im = whitened.real, whitened.imag
    index = jnp.clip(
        ((re[..., 0] + NOISE_HIST_HALF) * (NOISE_HIST_BINS / (2 * NOISE_HIST_HALF))).astype(int),
        0,
        NOISE_HIST_BINS - 1,
    )
    sums = dict(
        re_im=moments(re, im),
        adjacent=moments(re[:, :-1, 0], re[:, 1:, 0]),
        a_e=moments(re[..., 0], re[..., 1]),
        a_t=moments(re[..., 0], re[..., 2]),
        seeds=moments(re[:-1, :, 0], re[1:, :, 0]),
        abs2=(jnp.abs(whitened) ** 2).sum(axis=0),
    )
    nn = 2.0 * jnp.sum(jnp.abs(noise[:, :, :2]) ** 2 / power[:, :2], axis=(-2, -1))
    return histogram.at[index.ravel()].add(1), (sums, nn)


@jax.jit
def noise_block(histogram: Array, keys: Key[Array, "C W"]) -> tuple[Array, tuple]:
    histogram, (sums, nn) = jax.lax.scan(noise_chunk, histogram, keys)
    return histogram, (jax.tree.map(lambda s: s.sum(axis=0), sums), nn.ravel())


noise_keys = jr.split(jr.key(NOISE_SEED), NOISE_DRAWS).reshape(NOISE_BLOCKS, -1, NOISE_CHUNK)
histogram = jnp.zeros(NOISE_HIST_BINS, jnp.int64)
print(f"noise: start at {time.time() - start_time:.0f} s")
blocks, nn_blocks = [], []
for block_keys in noise_keys:
    histogram, (sums, nn) = noise_block(histogram, block_keys)
    blocks.append(jax.tree.map(np.asarray, sums))
    nn_blocks.append(np.asarray(nn))
nn = np.concat(nn_blocks)


def noise_numbers(sums: dict, windows: int) -> dict:
    """The noise moments of the windows behind these sums."""
    n, re, im, re2, im2, _ = sums["re_im"]
    psd_ratio = sums["abs2"] / windows
    half = bins // 2
    tilt = np.abs(psd_ratio[half:].mean(axis=0) - psd_ratio[:half].mean(axis=0))
    return dict(
        noise_mean_re=re / n,
        noise_mean_im=im / n,
        noise_var_re=re2 / n - (re / n) ** 2,
        noise_var_im=im2 / n - (im / n) ** 2,
        noise_corr_re_im=correlation(sums["re_im"]),
        noise_abs2=psd_ratio.mean(),
        **{f"noise_abs2_{c}": psd_ratio[:, i].mean() for i, c in enumerate("aet")},
        noise_corr_adjacent=correlation(sums["adjacent"]),
        noise_corr_a_e=correlation(sums["a_e"]),
        noise_corr_a_t=correlation(sums["a_t"]),
        noise_corr_seeds=correlation(sums["seeds"]),
        **{f"noise_psd_ratio_mean_{c}": psd_ratio[:, i].mean() for i, c in enumerate("aet")},
        **{f"noise_psd_tilt_{c}": tilt[i] for i, c in enumerate("aet")},
    )


total = jax.tree.map(lambda *s: sum(s), *blocks)
numbers = noise_numbers(total, NOISE_DRAWS)
per_block = [noise_numbers(b, NOISE_DRAWS // NOISE_BLOCKS) for b in blocks]
block_se = lambda values: float(np.std(values, ddof=1) / np.sqrt(len(values)))

# Kolmogorov-Smirnov on every bin of channel A, from the histogram's cdf at its edges
counts = np.asarray(histogram)
edges = np.linspace(-NOISE_HIST_HALF, NOISE_HIST_HALF, NOISE_HIST_BINS + 1)[1:-1]
ks_samples = int(counts.sum())
ks_distance = np.abs(
    np.cumsum(counts)[:-1] / ks_samples - stats.norm(0, np.sqrt(0.5)).cdf(edges)
).max()

dof = 2 * bins * 2
record |= dict(
    noise_seed=NOISE_SEED,
    noise_draws=NOISE_DRAWS,
    noise_blocks=NOISE_BLOCKS,
    noise_window_bins=bins,
    noise_response_points=noise_problem.response_points,
    noise_f_hz=NOISE_F,
    noise_t_obs=noise_problem.t_obs,
    **{k: float(v) for k, v in numbers.items()},
    **{f"{k}_se": block_se([b[k] for b in per_block]) for k in numbers},
    noise_corr_floor=float(1 / np.sqrt(NOISE_DRAWS * bins)),
    noise_ks_re_distance=float(ks_distance),
    noise_ks_re_samples=ks_samples,
    noise_ks_re_p=float(stats.kstwo.sf(ks_distance, ks_samples)),
    noise_psd_tilt_floor=float(2 / np.sqrt(NOISE_DRAWS * bins)),
    noise_nn_dof=dof,
    noise_nn_mean=float(nn.mean()),
    noise_nn_mean_se=block_se([b.mean() for b in nn_blocks]),
    noise_nn_var=float(nn.var()),
    noise_nn_var_se=block_se([b.var() for b in nn_blocks]),
    noise_nn_ks_p=float(stats.kstest(nn, stats.chi2(dof).cdf).pvalue),
)
print(
    f"noise, {NOISE_DRAWS} windows of {bins} bins:"
    + "".join(f"\n  {k} {record[k]:.8g} +- {record[k + '_se']:.2g}" for k in numbers)
    + f"\n  <n|n> mean {nn.mean():.3f} var {nn.var():.1f} (dof {dof}), KS p {record['noise_nn_ks_p']:.3f},"
    f" Re KS p {record['noise_ks_re_p']:.3f}"
)

record["wall_seconds"] = time.time() - start_time
(out_dir / "forward-model.json").write_text(json.dumps(record, indent=2) + "\n")
print(f"wrote {out_dir / 'forward-model.json'} in {record['wall_seconds']:.0f} s")
