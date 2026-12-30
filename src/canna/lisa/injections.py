"""A subband's eval injections, one per window, and their Fisher forecasts."""

from functools import partial
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from einops import rearrange
from jaxtyping import Array, Complex, Float, Key

from .problem import LisaGB
from .simulator import (
    log_likelihood,
    sample_galaxies,
    sample_observation,
    sample_physical,
    sample_scene,
    sample_window,
    snr_over_unresolved,
    source_snrs,
    window_quantile,
)

N_POSTERIOR = 1024
N_INJECTIONS = 128
# the eval's own galaxies, unseen in training
N_EVAL_GALAXIES = 4
N_PRIOR_DRAWS = 1024
N_FISHER_DRAWS = 32


def scaled_inverse(m: Array) -> Array:
    """Inverse of a symmetric matrix, taken in its unit-diagonal frame (the diagonal spans ~45 decades)."""
    d = jnp.sqrt(jnp.abs(jnp.diag(m)))
    return jnp.linalg.inv(m / jnp.outer(d, d)) / jnp.outer(d, d)


def fisher_draws(
    key: Array, mean: Array, precision: Array, prior_precision: Array, n: int
) -> Array:
    """n Gaussian draws with the given precision, each eigendirection held at least at the prior's."""
    precision = (precision + precision.T) / 2
    d = jnp.sqrt(jnp.abs(jnp.diag(precision)))
    w, v = jnp.linalg.eigh(precision / jnp.outer(d, d))
    prior_w = jnp.einsum("ik,ij,jk->k", v, prior_precision / jnp.outer(d, d), v)
    w = jnp.maximum(w, prior_w)
    z = jr.normal(key, (n, mean.size), mean.dtype)
    return mean + (z / jnp.sqrt(w)) @ v.T / d


def eval_galaxies(problem: LisaGB, seed: int) -> Complex[Array, "G B 3"] | None:
    """The faint sources of the eval, scorecard and validation windows."""
    return sample_galaxies(problem, jr.fold_in(jr.key(seed), 6), N_EVAL_GALAXIES)


class Injections(NamedTuple):
    """The eval's windows: the sources to infer in their slots' order, their snrs over the instrument and the
    unresolved sources, the whole noiseless signal and a noise key."""

    p: Float[Array, "J S 8"]
    f: Float[Array, " J"]
    snr: Float[Array, "J S"]
    signal: Complex[Array, "J F 3"]
    noise_key: Key[Array, " J"]


@eqx.filter_jit
def sort_by_snr(
    problem: LisaGB, p: Float[Array, "N S 8"], f: Float[Array, ""]
) -> Float[Array, "N S 8"]:
    """Each draw's sources in their slots' order, for draws without slots (MCMC) that hold all the window's sources."""

    def order(q: Float[Array, "S 8"]) -> Float[Array, "S 8"]:
        S = len(q)
        first_bin = problem.response.get_kmin(q[:, 0])
        snrs = snr_over_unresolved(
            problem, source_snrs(problem, q, f), first_bin, jnp.ones(S, bool), jnp.zeros(S)
        )
        return q[jnp.argsort(-snrs)]

    return jax.lax.map(order, p, batch_size=64)


def eval_injections(problem: LisaGB, seed: int) -> Injections:
    """N_INJECTIONS windows spread evenly over the subband's window distribution, lowest f first, one scene each."""
    # the seed's stream 3: training splits it in three, and fold_in(key, i) is split(key, n)[i]
    key_scene, key_window, key_noise = jr.split(jr.fold_in(jr.key(seed), 3), 3)
    # one draw in each of N_INJECTIONS equal shares of the windows
    u = (jnp.arange(N_INJECTIONS) + jr.uniform(key_window, (N_INJECTIONS,))) / N_INJECTIONS
    f = jax.vmap(partial(window_quantile, problem))(u)
    galaxies = eval_galaxies(problem, seed)
    scene = jax.vmap(lambda key, f: sample_scene(problem, key, f, galaxies))(
        jr.split(key_scene, N_INJECTIONS), f
    )
    return Injections(
        scene.p, f, scene.snr, scene.signal, jr.split(key_noise, N_INJECTIONS)
    )


def prior_precision(problem: LisaGB, seed: int) -> Float[Array, "D D"]:
    """The Gaussian-approximate prior precision of a window's sources, in physical units, from plain prior draws."""
    key_window, key_p = jr.split(jr.fold_in(jr.key(seed), 7))
    f = jax.vmap(partial(sample_window, problem))(jr.split(key_window, N_PRIOR_DRAWS))
    p = jax.vmap(partial(sample_physical, problem))(jr.split(key_p, N_PRIOR_DRAWS), f)
    return scaled_inverse(jnp.cov(rearrange(p, "n s p -> (s p) n")))


def fisher_samples(
    problem: LisaGB, latent: Array, f: Array, key_n: Array, prior_prec_p: Array
) -> np.ndarray:
    """Fisher forecast draws [N_POSTERIOR, S, 8]: the nll Hessian averaged over noise realisations, plus the prior.

    Drawn in log fdot (the Jacobian taken at the truth), so the chirp stays positive.
    """
    p0 = latent.reshape(-1)
    nll = lambda p, o: -log_likelihood(problem, p.reshape(latent.shape), o, f)
    # a stream of its own beside eval's noise (key_n) and base draws (fold_in(key_n, 1))
    key_replicas, key_draws = jr.split(jr.fold_in(key_n, N_POSTERIOR), 2)
    replicas = jax.vmap(partial(sample_observation, problem), in_axes=(0, None, None))(
        jr.split(key_replicas, N_FISHER_DRAWS), latent, f
    )
    prec_p = (
        jax.lax.map(lambda o: jax.hessian(nll)(p0, o), replicas).mean(0) + prior_prec_p
    )

    # dp/dq at the truth, q being p with log fdot in place of fdot
    jac = jnp.ones_like(latent).at[..., 1].set(latent[..., 1]).reshape(-1)
    q0 = latent.at[..., 1].set(jnp.log(latent[..., 1])).reshape(-1)
    draws = fisher_draws(
        key_draws,
        q0,
        prec_p * jnp.outer(jac, jac),
        prior_prec_p * jnp.outer(jac, jac),
        N_POSTERIOR,
    ).reshape(N_POSTERIOR, *latent.shape)
    draws = draws.at[..., 1].set(jnp.exp(draws[..., 1]))
    return np.asarray(draws)
