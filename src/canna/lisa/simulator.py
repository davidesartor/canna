"""The sources of a window, their jaxgb A/E/T response in it, and the noisy, whitened data."""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array, Bool, Complex, Float, Int, Key
from scipy.special import ndtr

from .physics import (
    FDOT_STD,
    SKY_CATALOGUE_SOURCES,
    SOURCE_COVARIANCE,
    SOURCE_MEAN,
    inverse_cdf,
    log10_f0_density,
    log10_fdot_mean,
    sample_catalogue,
    sample_sky,
)
from .problem import (
    F0_BAND,
    LisaGB,
    amplitude_unit,
    noise_psd,
    window_centre,
    window_power,
    window_start,
)

# a window simulates its own loud sources, on average at most this many per inferred one, over an amplitude cut;
# the rest of the galaxy comes from a bank (sample_galaxies)
LOUD_PER_SLOT = 2
# a source is resolved when its snr over the instrument and the unresolved sources reaches this
RESOLVED_SNR = 7.0
# cells of the source density: over one window, and per window over a subband's galaxy
DENSITY_CELLS, GALAXY_CELLS = 128, 4
# cells of the window centres' density over a subband
CENTRE_CELLS = 512
# galaxies in the bank, and the waveforms drawn at once to make them
N_GALAXIES, GALAXY_CHUNK = 16, 65536


def source_segments(
    problem: LisaGB, p: Float[Array, "S 8"], f: Float[Array, ""]
) -> tuple[Int[Array, "S N"], Complex[Array, "S N 3"]]:
    """Each source's own `response_points` A, E, T bins and their indices in the window."""
    # jaxgb wants iota as colatitude
    p = p.at[..., 6].set(jnp.pi / 2 - p[..., 6])
    segments = jnp.stack(
        problem.response.get_tdi(p, tdi_generation=1.5, tdi_combination="AET"), axis=-1
    )
    start = problem.response.get_kmin(p[:, 0]) - window_start(problem, f)
    return start[:, None] + jnp.arange(problem.response_points), segments


def add_segments(
    n_bins: int, idxs: Int[Array, "S N"], segments: Complex[Array, "S N 3"]
) -> Complex[Array, "F 3"]:
    """The sum of the segments over n_bins bins, dropping what falls outside."""
    # out-of-range writes are dropped, but a negative index would wrap
    idxs = jnp.where(idxs < 0, n_bins, idxs)
    total = jnp.zeros((n_bins, 3), dtype=segments.dtype)
    return total.at[idxs].add(segments, mode="drop")


def clean_signal(
    problem: LisaGB, p: Float[Array, "... S 8"], f: Float[Array, ""]
) -> Complex[Array, "... F 3"]:
    def combine(sources: Float[Array, "S 8"]) -> Complex[Array, "F 3"]:
        return add_segments(problem.window_bins, *source_segments(problem, sources, f))

    return jnp.vectorize(combine, signature="(s,d)->(f,c)")(p)


def snr(
    problem: LisaGB, p: Float[Array, "... S 8"], f: Float[Array, ""]
) -> Float[Array, "..."]:
    """Matched-filter snr, rho = sqrt(<h|h>) = sqrt(2 sum |h|^2 / power), over the instrument's noise alone."""
    integrand = (
        2.0 * jnp.abs(clean_signal(problem, p, f)) ** 2 / window_power(problem, f)
    )
    return jnp.sqrt(jnp.sum(integrand, axis=(-2, -1)))


def source_snrs(
    problem: LisaGB, p: Float[Array, "... S 8"], f: Float[Array, ""]
) -> Float[Array, "... S"]:
    """Each source's own matched-filter snr, as if it were alone in the window."""
    return snr(problem, p[..., :, None, :], f)


def sources_per_bin(problem: LisaGB, f0: Float[Array, "..."]) -> Float[Array, "..."]:
    """The galaxy's mean number of sources per frequency bin at f0."""
    z = (np.log10(F0_BAND) - SOURCE_MEAN[0]) / np.sqrt(SOURCE_COVARIANCE[0, 0])
    in_band = SKY_CATALOGUE_SOURCES / (ndtr(z[1]) - ndtr(z[0]))
    return in_band * log10_f0_density(f0) / (f0 * math.log(10) * problem.t_obs)


def loud_share(problem: LisaGB, f0: Float[Array, "..."]) -> Float[Array, "..."]:
    """The share of the sources at f0 each window simulates itself, the loudest: 1 where the galaxy is sparse."""
    low, high = problem.f0_bins
    in_window = sources_per_bin(problem, f0) * (high - low)
    return jnp.minimum(1.0, LOUD_PER_SLOT * problem.n_sources / in_window)


def snr_over_unresolved(
    problem: LisaGB,
    snrs: Float[Array, " N"],
    first_bin: Int[Array, " N"],
    drawn: Bool[Array, " N"],
    faint: Float[Array, " N"],
) -> Float[Array, " N"]:
    """Each source's snr over the instrument and the unresolved sources, the resolved set grown from none.

    snrs are over the instrument alone, `faint` the faint sources' power over its, averaged over each response.
    """
    R = problem.response_points
    # each source's power over the instrument's, spread evenly over its R bins of A and E, averaged over another's bins
    overlap = jnp.maximum(1 - jnp.abs(first_bin[:, None] - first_bin) / R, 0)
    power = overlap * (1 - jnp.eye(len(snrs))) * drawn * snrs**2 / (4 * R)

    def over(resolved: Bool[Array, " N"]) -> Float[Array, " N"]:
        return snrs / jnp.sqrt(1 + faint + power @ (1.0 - resolved))

    def grow(state: tuple) -> tuple:
        resolved, rho = state
        resolved = resolved | (rho >= RESOLVED_SNR)
        return resolved, over(resolved)

    nothing = jnp.zeros(len(snrs), bool)
    any_new = lambda state: jnp.any(~state[0] & (state[1] >= RESOLVED_SNR))
    return jax.lax.while_loop(any_new, grow, (nothing, over(nothing)))[1]


class Scene(NamedTuple):
    """A window: the sources to infer, by falling snr over the instrument and the unresolved sources, and the noiseless signal of all there are."""

    p: Float[Array, "S 8"]
    snr: Float[Array, " S"]
    signal: Complex[Array, "F 3"]


def sample_scene(
    problem: LisaGB,
    key: Key[Array, ""],
    f: Float[Array, ""],
    galaxies: Complex[Array, "G B 3"] | None = None,
) -> Scene:
    """The galaxy in the window at f: its loud sources drawn afresh over a slice of `galaxies`, the faint ones.

    A window with fewer than n_sources of its own is filled up with faint ones, A below amplitude_unit (about snr 1).
    """
    keys = jr.split(key, 8)
    n, R = problem.n_sources, problem.response_points
    start = window_start(problem, f)

    # the loud sources whose response reaches the window: a Poisson process over it and R / 2 bins on each side
    edges = jnp.linspace(start - R / 2, start + problem.window_bins + R / 2, DENSITY_CELLS + 1)
    middle = (edges[1:] + edges[:-1]) / 2 / problem.t_obs
    density = sources_per_bin(problem, middle) * loud_share(problem, middle)
    # f0 is drawn a response beyond the bins it is inferred over; room for 6 sigma above the largest mean count
    most = LOUD_PER_SLOT * n * (problem.window_bins + R) / (problem.window_bins - R)
    slots = math.ceil(most + 6 * math.sqrt(most))
    count = jr.poisson(keys[0], jnp.sum(density * jnp.diff(edges)))
    f0 = inverse_cdf(jr.uniform(keys[1], (slots,)), edges, density) / problem.t_obs
    loud = sample_catalogue(keys[2], f0, loud_share(problem, f0), loud=True)
    low, high = problem.f0_bins
    bins = f0 * problem.t_obs - start
    drawn = jnp.arange(slots) < count
    inside = drawn & (low <= bins) & (bins < high)

    # the faint fill-ins, isotropic and on the galactic sky like the rest
    u = jr.uniform(keys[3], (5, n))
    fill_f0 = (start + low + (high - low) * u[0]) / problem.t_obs
    sky = jax.vmap(sample_sky)(jr.split(keys[4], n))
    fill = jnp.stack(
        [
            fill_f0,
            10.0 ** (log10_fdot_mean(fill_f0) + FDOT_STD * jr.normal(keys[5], (n,))),
            amplitude_unit(problem, f) * (1.0 - u[1]),
            sky[:, 0],
            sky[:, 1],
            2 * jnp.pi * u[2],
            jnp.arcsin(2 * u[3] - 1),
            2 * jnp.pi * u[4],
        ],
        axis=-1,
    )

    # one waveform per source, for its snr and for the sum
    p = jnp.concat([loud, fill])
    idxs, segments = source_segments(problem, p, f)
    power = noise_psd(problem, (start + idxs) / problem.t_obs) * problem.t_obs / 2
    snrs = jnp.sqrt(jnp.sum(2 * jnp.abs(segments) ** 2 / power, axis=(-2, -1)))

    # the faint sources' signal, and their power over the instrument's across each source's bins of the window
    faint, faint_power = jnp.zeros((problem.window_bins, 3), segments.dtype), jnp.zeros(slots + n)
    if galaxies is not None:
        which = jr.randint(keys[6], (), 0, galaxies.shape[0])
        offset = start - galaxy_bins(problem)[0]
        faint = jax.lax.dynamic_slice_in_dim(galaxies[which], offset, problem.window_bins)
        faint = faint * jnp.exp(1j * jr.uniform(keys[7], maxval=2 * jnp.pi))
        ratio = jnp.mean((jnp.abs(faint) ** 2 / window_power(problem, f))[:, :2], axis=-1)
        in_window = (idxs >= 0) & (idxs < problem.window_bins)
        summed = jnp.sum(in_window * ratio[jnp.clip(idxs, 0, problem.window_bins - 1)], axis=-1)
        faint_power = summed / jnp.maximum(jnp.sum(in_window, axis=-1), 1)
    in_galaxy = jnp.concat([drawn, jnp.zeros(n, bool)])
    snrs = snr_over_unresolved(problem, snrs, idxs[:, 0], in_galaxy, faint_power)

    # the n of highest snr inside; a fill-in only takes a slot no source of the galaxy can
    ranked = jnp.where(jnp.concat([inside, jnp.zeros(n, bool)]), snrs, -jnp.inf)
    rank, n_inside = jnp.arange(n), jnp.sum(inside)
    chosen = jnp.where(
        rank < n_inside, jnp.argsort(-ranked)[:n], slots + rank - n_inside
    )
    chosen = chosen[jnp.argsort(-snrs[chosen])]

    present = in_galaxy.at[chosen].set(True)
    signal = add_segments(problem.window_bins, idxs, segments * present[:, None, None])
    return Scene(p[chosen], snrs[chosen], signal + faint)


def sample_physical(
    problem: LisaGB, key: Key[Array, ""], f: Float[Array, ""]
) -> Float[Array, "S 8"]:
    """The window's sources to infer, [f0, fdot, A, lon, lat, psi, iota, phi0], in their slots' order."""
    return sample_scene(problem, key, f).p


def galaxy_bins(problem: LisaGB) -> tuple[int, int]:
    """The first and past-the-last bin any of the subband's windows covers."""
    lo, hi = (f * problem.t_obs for f in problem.centre_range)
    half = problem.window_bins // 2
    return math.floor(lo) - half - 2, math.ceil(hi) + half + 2


def sample_galaxies(
    problem: LisaGB, key: Key[Array, ""], n: int = N_GALAXIES
) -> Complex[Array, "n B 3"] | None:
    """The subband's faint sources, those no window simulates itself, as n galaxies' summed signals; None if there are none."""
    first, last = galaxy_bins(problem)
    R = problem.response_points
    cells = GALAXY_CELLS * math.ceil((last - first) / problem.window_bins)
    edges = np.linspace(first - R / 2, last + R / 2, cells + 1)
    middle = (edges[1:] + edges[:-1]) / 2 / problem.t_obs
    density = np.asarray(sources_per_bin(problem, middle) * (1 - loud_share(problem, middle)))
    count = round(float(np.sum(density * np.diff(edges))))
    if count == 0:
        return None

    def chunk(total: Complex[Array, "B 3"], step: tuple) -> tuple[Array, None]:
        key, i = step
        key_f0, key_p = jr.split(key)
        f0 = inverse_cdf(jr.uniform(key_f0, (GALAXY_CHUNK,)), edges, density) / problem.t_obs
        p = sample_catalogue(key_p, f0, loud_share(problem, f0), loud=False)
        present = i * GALAXY_CHUNK + jnp.arange(GALAXY_CHUNK) < count
        f = jnp.asarray(problem.f0_range[0])
        idxs, segments = source_segments(problem, p, f)
        idxs = idxs + window_start(problem, f) - first
        faint = add_segments(last - first, idxs, segments * present[:, None, None])
        return total + faint.astype(total.dtype), None

    @jax.jit
    def galaxy(key: Key[Array, ""]) -> Complex[Array, "B 3"]:
        chunks = math.ceil(count / GALAXY_CHUNK)
        zeros = jnp.zeros((last - first, 3), jnp.complex64)
        return jax.lax.scan(chunk, zeros, (jr.split(key, chunks), jnp.arange(chunks)))[0]

    return jnp.stack([galaxy(k) for k in jr.split(key, n)])


def sample_window(problem: LisaGB, key: Key[Array, ""]) -> Float[Array, ""]:
    """The centre of one of the subband's windows."""
    return window_quantile(problem, jr.uniform(key))


def window_density(problem: LisaGB) -> tuple[Float[np.ndarray, " C+1"], Float[np.ndarray, " C"]]:
    """The subband's part of the centres' power law, in cells of log f: over an overlap, neighbours split it linearly."""
    low, high = np.log(problem.f0_range)
    below, above = np.log(problem.overlap)
    ramps = [low - below, low + below, high - above, high + above]
    edges = np.linspace(ramps[0], ramps[-1], CENTRE_CELLS + 1)
    middle = (edges[1:] + edges[:-1]) / 2
    peak, below_width, above_width = problem.window_f0
    offset = middle - np.log(peak)
    law = np.exp(-np.abs(offset) / np.where(offset < 0, below_width, above_width))
    return edges, law * np.interp(middle, ramps, [0.0, 1.0, 1.0, 0.0])


def window_quantile(problem: LisaGB, u: Float[Array, ""]) -> Float[Array, ""]:
    """The centre a share u of the subband's windows lies below."""
    return window_centre(problem, jnp.exp(inverse_cdf(u, *window_density(problem))))


def subband_shares(problems: dict[int, LisaGB]) -> Float[np.ndarray, " N"]:
    """The share of the windows each subband holds, for centres drawn from the power law over all of them."""
    held = [np.sum(density * np.diff(edges)) for edges, density in map(window_density, problems.values())]
    return np.array(held) / np.sum(held)


def add_noise(
    problem: LisaGB,
    key: Key[Array, ""],
    signal: Complex[Array, "... F 3"],
    f: Float[Array, ""],
) -> Complex[Array, "... F 3"]:
    real, imag = jr.normal(key, (2, *signal.shape)) * jax.lax.rsqrt(2.0)
    return signal + jnp.sqrt(window_power(problem, f)) * (real + 1j * imag)


def sample_observation(
    problem: LisaGB,
    key: Key[Array, ""],
    p: Float[Array, "... S 8"],
    f: Float[Array, ""],
) -> Complex[Array, "... F 3"]:
    """The sources p alone over the instrument's noise."""
    return add_noise(problem, key, clean_signal(problem, p, f), f)


def log_likelihood(
    problem: LisaGB,
    p: Float[Array, "... S 8"],
    o: Complex[Array, "... F 3"],
    f: Float[Array, ""],
) -> Float[Array, "..."]:
    residual = o - clean_signal(problem, p, f)
    return -jnp.sum(jnp.abs(residual) ** 2 / window_power(problem, f), axis=(-2, -1))


def preprocess(
    problem: LisaGB, o: Complex[Array, "... F 3"], f: Float[Array, ""]
) -> Float[Array, "... F 6"]:
    """The whitened window, unit noise variance per part: real and imaginary A, E, T."""
    o = o * jax.lax.rsqrt(window_power(problem, f) / 2.0)
    return jnp.concat([o.real, o.imag], axis=-1)
