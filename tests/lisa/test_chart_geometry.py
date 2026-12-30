"""Whitening round trip and the flat per-source chart: the sky as galactic (l, b) whitened by the prior, its moments."""

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr

from canna.lisa.chart import (
    SKY,
    flow_to_physical,
    physical_to_flow,
    prior_moments,
    sample_flow,
)
from canna.lisa.physics import sample_catalogue
from canna.lisa.problem import LisaGB, f0_window
from canna.lisa.simulator import loud_share, sample_physical
from canna.lisa.train import train_sample
from ._helpers import window


def test_chart_roundtrip_recovers_physical_parameters():
    problem = LisaGB(n_sources=2)
    p = sample_physical(problem, jr.key(1), window(problem))
    x = physical_to_flow(problem, p, window(problem))
    p_back = flow_to_physical(problem, x, window(problem))
    # (psi, phi0) come back as some copy under the likelihood's symmetries, so they are checked through the chart
    others = jnp.asarray([0, 1, 2, 3, 4, 6])
    assert jnp.allclose(p_back[:, others], p[:, others], atol=1e-4, rtol=1e-4)
    assert jnp.allclose(
        physical_to_flow(problem, p_back, window(problem)), x, atol=1e-6
    )


def test_physical_to_flow_maps_eight_to_eight_per_source():
    problem = LisaGB(n_sources=2)
    p = sample_physical(problem, jr.key(2), window(problem))
    assert p.shape == (2, 8) and physical_to_flow(
        problem, p, window(problem)
    ).shape == (2, 8)


def test_physical_to_flow_equivariant_to_source_permutation():
    problem = LisaGB(n_sources=3)
    p = sample_physical(problem, jr.key(3), window(problem))
    perm = jnp.array([2, 0, 1])
    x = physical_to_flow(problem, p, window(problem))
    x_of_permuted = physical_to_flow(problem, p[perm], window(problem))
    assert jnp.allclose(x_of_permuted, x[perm], atol=1e-6, rtol=1e-6)


def test_flow_draws_whiten_the_sky():
    # the whole catalogue: keeping a window's loudest sources favours the sky the antenna sees best
    problem = LisaGB()
    f = window(problem)
    p = sample_catalogue(jr.key(0), jnp.full(16384, f), jnp.ones(16384), loud=True)
    x = physical_to_flow(problem, p, f)[:, SKY]
    assert jnp.allclose(jnp.mean(x, axis=0), 0.0, atol=0.1)
    assert jnp.allclose(jnp.std(x, axis=0), 1.0, atol=0.1)


def test_train_sample_is_finite():
    problem = LisaGB(n_sources=2)
    sample = eqx.filter_jit(train_sample)(problem, jr.key(0), jnp.array([0.5]))
    assert all(bool(jnp.all(jnp.isfinite(a))) for a in sample)


def test_prior_moments_match_the_loud_sources():
    """The frame starts at these: the mean and std of a source above the window's cut, against 8192 draws."""
    problem = LisaGB()
    f = window(problem)
    lo, hi = f0_window(problem, f)
    f0 = jr.uniform(jr.key(1), (8192,), minval=lo, maxval=hi)
    p = sample_catalogue(jr.key(2), f0, loud_share(problem, f0), loud=True)
    x = physical_to_flow(problem, p, f)
    mean, std = prior_moments(problem, f)
    # within 0.1 std and 10%: f0 is only near flat in x_f, z± from quadrature at the window centre
    assert jnp.allclose(jnp.mean(x, axis=0), mean, atol=0.1 * std)
    assert jnp.allclose(jnp.std(x, axis=0), std, rtol=0.1)


def test_sample_flow_is_the_charted_prior_draw_of_the_same_key():
    problem = LisaGB(n_sources=2)
    f = window(problem)
    key = jr.key(13)
    x = sample_flow(problem, key, f)
    p = sample_physical(problem, key, f)
    assert jnp.allclose(x, physical_to_flow(problem, p, f), rtol=1e-10, atol=1e-10)
