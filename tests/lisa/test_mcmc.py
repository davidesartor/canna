"""The joint MCMC's prior holds every source to its box, and a source's segments rebuild the window."""

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from canna.lisa.injections import eval_injections, prior_precision
from canna.lisa.mcmc import (
    ANGLES,
    chained_sources,
    log_prior,
    make_window,
    to_physical,
    to_sampler,
)
from canna.lisa.problem import subband_problems
from canna.lisa.simulator import clean_signal, sample_physical, source_segments

# the sparse subband, where a window's loud sources are few enough to chain
PROBLEM = subband_problems(dict.fromkeys(range(1, 6), 4))[5]


@pytest.fixture(scope="module")
def injections():
    return eval_injections(PROBLEM, 0)


@pytest.fixture(scope="module")
def window(injections):
    n_sources = chained_sources(PROBLEM, injections)
    j = int(np.argmax(n_sources))
    assert n_sources[j] > 0
    return make_window(PROBLEM, injections, j, n_sources[j], prior_precision(PROBLEM, 0))


def truth_theta(window):
    return np.stack([to_sampler(p, c) for p, c in zip(window.truth, window.centres)])


def test_prior_is_finite_at_the_truth_and_not_outside_a_box(window):
    t0 = truth_theta(window)
    assert np.isfinite(float(log_prior(window, jnp.asarray(t0.ravel()))))
    out = t0.copy()
    out[0, 4] = window.upper[0, 4] + 0.1
    assert float(log_prior(window, jnp.asarray(out.ravel()))) == -np.inf


def test_source_segments_rebuild_clean_signal(injections):
    problem = PROBLEM
    f = injections.f[0]
    p = sample_physical(problem, jr.key(3), f)
    idxs, segments = source_segments(problem, p, f)
    full = jnp.zeros((problem.window_bins, 3), segments.dtype).at[idxs].add(segments)
    assert jnp.allclose(full, clean_signal(problem, p, f))


def test_sampler_coordinates_round_trip(injections):
    problem = PROBLEM
    f = injections.f[0]
    p = np.asarray(sample_physical(problem, jr.key(4), f))[0]
    centres = np.zeros(8)
    centres[ANGLES] = p[ANGLES]
    back = np.asarray(to_physical(jnp.asarray(to_sampler(p, centres))))
    assert np.allclose(back[[0, 1, 2, 4, 6]], p[[0, 1, 2, 4, 6]], rtol=1e-12)
    assert np.allclose(np.angle(np.exp(1j * (back[ANGLES] - p[ANGLES]))), 0, atol=1e-12)
