"""Everything the simulator gives the figures, drawn once into data/figures/*.npz, so restyling a figure never needs JAX.

    window      one window of the middle subband: its inferred sources, the rest of the Galaxy, the noise
    catalogue   sources of the whole Galaxy with their SNR
    slots       per subband, the inferred sources of many windows: SNR by slot, f0, flow coordinates
    truncation  per subband, what cutting a response to R points costs, against a REFERENCE-point one
    sampler     the width returned for an exactly known Gaussian, by sample_posterior and by uniform steps

Runs all of them, or those named on the command line.
"""

import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array, Float

import style
from canna.lisa import chart, config, simulator
from canna.lisa.network import COORDS, Z90, path_angle, reference_frame
from canna.lisa.physics import inverse_cdf, log10_f0_density, sample_catalogue
from canna.lisa.sample import ODE_STEPS, sample_posterior
from canna.lisa.problem import F0_BAND, LisaGB, noise_psd, subband_problems, window_power, window_start

OUT = style.PAPER / "data/figures"
WINDOW_BAND, WINDOW_SEED = 3, 0
CATALOGUE_SOURCES, CHUNK = 1 << 20, 1 << 14
SLOT_WINDOWS = 4096
TRUNCATION_SOURCES, REFERENCE = 4096, 1024

problems = subband_problems(config.load().n_sources)


def save(name: str, **arrays) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", **{k: np.asarray(v) for k, v in arrays.items()})
    print(f"wrote {name}.npz", flush=True)


def segments_and_snr(problem: LisaGB, p):
    """Each source's response, its absolute bins, and its own SNR over the instrument's noise."""
    f = jnp.asarray(problem.f0_range[0])
    idxs, segments = simulator.source_segments(problem, p, f)
    bins = idxs + window_start(problem, f)
    power = noise_psd(problem, bins / problem.t_obs) * problem.t_obs / 2
    return bins, segments, jnp.sqrt(jnp.sum(2 * jnp.abs(segments) ** 2 / power, axis=(-2, -1)))


def draw_window() -> None:
    problem = problems[WINDOW_BAND]
    key_scene, key_galaxy, key_noise = jr.split(jr.key(WINDOW_SEED), 3)
    f = jnp.asarray(2.6e-3)
    galaxies = simulator.sample_galaxies(problem, key_galaxy, n=1)
    scene = simulator.sample_scene(problem, key_scene, f, galaxies)
    each = simulator.clean_signal(problem, scene.p[:, None, :], f)
    data = simulator.add_noise(problem, key_noise, scene.signal, f)
    save(
        "window", p=scene.p, snr=simulator.source_snrs(problem, scene.p, f), each=each, signal=scene.signal, data=data,
        power=window_power(problem, f), start=window_start(problem, f), f=f, t_obs=problem.t_obs,
        f0_bins=problem.f0_bins,
    )


def draw_catalogue() -> None:
    edges = jnp.geomspace(*F0_BAND, 4097)
    middle = jnp.sqrt(edges[1:] * edges[:-1])
    density = log10_f0_density(middle) / middle
    sources, snrs = [], []

    @jax.jit
    def chunk(key):
        key_f0, key_p = jr.split(key)
        f0 = inverse_cdf(jr.uniform(key_f0, (CHUNK,)), edges, density)
        p = sample_catalogue(key_p, f0, jnp.ones(CHUNK), loud=True)
        # the lowest subband's response serves the sources below the subbands too
        snr = segments_and_snr(problems[1], p)[2]
        for problem in problems.values():
            low, high = problem.f0_range
            snr = jnp.where((f0 >= low) & (f0 <= high), segments_and_snr(problem, p)[2], snr)
        return p, snr

    for key in jr.split(jr.key(1), CATALOGUE_SOURCES // CHUNK):
        p, snr = chunk(key)
        sources.append(np.asarray(p))
        snrs.append(np.asarray(snr))
    save("catalogue", p=np.concatenate(sources), snr=np.concatenate(snrs), f0_range=F0_BAND)


def draw_slots() -> None:
    out = {}
    for band, problem in problems.items():

        def one(key):
            key_f, key_scene = jr.split(key)
            f = simulator.sample_window(problem, key_f)
            scene = simulator.sample_scene(problem, key_scene, f)
            bins = scene.p[:, 0] * problem.t_obs - window_start(problem, f)
            # the slots fall in SNR over the unresolved sources too; visible means over the instrument alone
            snr = simulator.source_snrs(problem, scene.p, f)
            return f, snr, bins, chart.physical_to_flow(problem, scene.p, f)

        f, snr, bins, x = jax.lax.map(one, jr.split(jr.key(band), SLOT_WINDOWS), batch_size=64)
        out |= {f"f{band}": f, f"snr{band}": snr, f"bins{band}": bins, f"x{band}": x}
    save("slots", **out)


def draw_truncation() -> None:
    out = {}
    slots = np.load(OUT / "slots.npz")
    for band, problem in problems.items():
        wide = LisaGB(f0_range=problem.f0_range, response_points=REFERENCE)
        # the loudest inferred source of each window
        f, x = (jnp.asarray(slots[f"{k}{band}"][:TRUNCATION_SOURCES]) for k in ("f", "x"))
        p = jax.vmap(lambda x, f: chart.flow_to_physical(problem, x, f))(x, f)[:, 0]

        def one(p):
            bins, segments, _ = segments_and_snr(problem, p[None])
            wide_bins, wide_segments, _ = segments_and_snr(wide, p[None])
            at = bins[0] - wide_bins[0, 0]
            whole = wide_segments[0]
            error = whole.at[at].add(-segments[0])
            return jnp.linalg.norm(error) / jnp.linalg.norm(whole)

        error = jax.lax.map(one, p, batch_size=32)
        offset = p[:, 0] * problem.t_obs
        out |= {f"error{band}": error, f"offset{band}": offset - jnp.rint(offset), f"f0{band}": p[:, 0]}
    save("truncation", reference=REFERENCE, **out)


class GaussianFlow(eqx.Module):
    """The exact mean of the target for a N(0, sigma^2) x1, as a LisaFlow whose frame is half_width wide, or the prior's."""

    sigma: Float[Array, ""]
    half_width: Float[Array, ""] | None

    def __call__(self, problem, xt, t, y, f):
        delta = jnp.zeros((problem.n_sources, 2 * COORDS))
        if self.half_width is not None:
            _, prior_log_half_width = reference_frame(problem, delta, f)
            delta = delta.at[:, COORDS:].set(jnp.log(self.half_width) - prior_log_half_width)
        mu, log_sigma = reference_frame(problem, delta, f)
        w = (xt - t * mu) / jnp.hypot(jnp.exp(log_sigma) * t, 1 - t)
        theta, r2 = path_angle(log_sigma, t), (self.sigma / jnp.exp(log_sigma)) ** 2
        variance = r2 * jnp.sin(theta) ** 2 + jnp.cos(theta) ** 2
        m = w * jnp.sin(theta) * jnp.cos(theta) * (r2 - 1) / variance
        return delta, m


def uniform_midpoint(sigma: Float[np.ndarray, " W"], steps: int) -> Float[np.ndarray, " W"]:
    """The width uniform midpoint steps return from a N(0, 1) base on the exact velocity, linear in x, over the true width."""
    slope = lambda t: (t * sigma**2 - (1 - t)) / ((1 - t) ** 2 + t**2 * sigma**2)
    gain, dt = np.ones_like(sigma), 1 / steps
    for t in np.arange(steps) * dt:
        gain = gain * (1 + dt * slope(t + dt / 2) * (1 + dt / 2 * slope(t)))
    return np.abs(gain) / sigma


def draw_sampler(n: int = 1 << 10) -> None:
    problem = problems[WINDOW_BAND]
    f = jnp.asarray(2.6e-3)
    z = jr.normal(jr.key(0), (n, problem.n_sources, COORDS))
    true = np.logspace(-6, 1, 29)

    def ratio(width: float, steps: int, data_frame: bool) -> float:
        width = jnp.asarray(width)
        flow = GaussianFlow(width, Z90 * width if data_frame else None)
        x = sample_posterior(problem, flow, z, jnp.zeros(()), f, steps)
        # past f0 the prior's mean is 0: no cancellation in the frame. The draws' own scatter divides out
        return float(jnp.std(x[..., 1:]) / jnp.std(z[..., 1:]) / width)

    more = 4 * ODE_STEPS
    save(
        "sampler", true=true, steps=(ODE_STEPS, more),
        uniform=[uniform_midpoint(true, steps) for steps in (ODE_STEPS, more)],
        prior_frame=[[ratio(w, steps, False) for w in true] for steps in (ODE_STEPS, more)],
        data_frame=[ratio(w, ODE_STEPS, True) for w in true],
    )


DRAWS = dict(
    window=draw_window, catalogue=draw_catalogue, slots=draw_slots, truncation=draw_truncation, sampler=draw_sampler
)

if __name__ == "__main__":
    for name in sys.argv[1:] or DRAWS:
        DRAWS[name]()
