"""The sliding window covers the f0 it draws from, and response_points covers a source."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from canna.lisa.physics import log10_fdot_mean
from canna.lisa.problem import (
    OVERLAP,
    SUBBANDS,
    WINDOW_F0,
    WINDOW_STRIDE,
    LisaGB,
    f0_window,
    subband_problems,
    window_start,
)
from canna.lisa.simulator import (
    clean_signal,
    galaxy_bins,
    preprocess,
    sample_window,
    subband_shares,
    window_density,
    window_quantile,
)
from ._helpers import window


jax.config.update("jax_enable_x64", True)

MONTH = 2592000.0
YEAR = 31557600.0
TWO_YEARS = 2 * YEAR
V_OVER_C = 29785.0 / 299792458.0
FDOT = 1e-17  # a typical double white dwarf's chirp at a few mHz [Hz/s]


def test_the_loudest_pixel_sits_at_the_injected_frequency():
    problem = LisaGB(n_sources=1, t_obs=MONTH)
    low, high = f0_window(problem, window(problem))
    f0 = float(jnp.sqrt(low * high))
    signal = clean_signal(
        problem,
        jnp.array([[f0, FDOT, 1e-22, 1.0, 0.3, 2.0, 0.5, 0.0]]),
        window(problem),
    )

    # preprocess keeps one row per rfft bin of the window; A's power peaks at f0
    stream = preprocess(problem, signal, window(problem))
    bin_ = f0 * problem.t_obs - int(window_start(problem, window(problem)))
    loudest = int(jnp.argmax(stream[:, 0] ** 2 + stream[:, 3] ** 2))
    assert abs(loudest - bin_) < 2


def test_no_signal_energy_lives_outside_the_sources_response_segment():
    problem = LisaGB(n_sources=1, t_obs=MONTH)
    low, high = f0_window(problem, window(problem))
    f0 = float(jnp.sqrt(low * high))
    signal = clean_signal(
        problem,
        jnp.array([[f0, FDOT, 1e-22, 1.0, 0.3, 2.0, 0.5, 0.0]]),
        window(problem),
    )
    power = jnp.abs(signal[:, 0]) ** 2
    start = int(
        problem.response.get_kmin(jnp.array([f0]))[0]
        - window_start(problem, window(problem))
    )
    inside = power[start : start + problem.response_points].sum()
    assert float((power.sum() - inside) / power.sum()) < 1e-12


def test_a_source_at_either_window_edge_keeps_its_response_inside_the_window():
    # f0_window pads the window by response_points/2 at both ends, so a source at either
    # edge of what the prior can draw lands its whole response_points-wide segment inside
    # the window instead of having power silently clipped by the scatter add
    problem = LisaGB(n_sources=1, t_obs=MONTH)
    for edge in f0_window(problem, window(problem)):
        kmin_edge = int(problem.response.get_kmin(jnp.atleast_1d(edge))[0])
        start = kmin_edge - int(window_start(problem, window(problem)))
        assert start >= 0
        assert start + problem.response_points <= problem.window_bins


def test_the_guard_bands_take_at_most_half_of_the_window():
    # the two response_points/2 guards are the only part of the window no source can be
    # drawn at; keep them bounded. The window is 2 response_points wide
    # (WINDOW_RESPONSES), so the guards take exactly half of it
    problem = LisaGB(n_sources=1, t_obs=MONTH)
    assert problem.response_points / problem.window_bins <= 0.5


def test_sample_window_snaps_to_a_window_start_that_window_start_recovers():
    problem = LisaGB(n_sources=1, t_obs=TWO_YEARS)
    f = jax.vmap(lambda k: sample_window(problem, k))(jr.split(jr.key(0), 512))
    start = jax.vmap(lambda f: window_start(problem, f))(f)
    lo, hi = (bound * problem.t_obs for bound in problem.f0_range)
    centre = start + problem.window_bins / 2
    assert np.all(start % WINDOW_STRIDE == 0)
    assert np.all((centre >= lo - WINDOW_STRIDE) & (centre <= hi + WINDOW_STRIDE))
    np.testing.assert_array_equal(f, (start + problem.window_bins / 2) / problem.t_obs)
    # a rounding nudge on f lands on the same window
    nudged = jax.vmap(lambda f: window_start(problem, f))(f * (1 + 1e-12))
    np.testing.assert_array_equal(nudged, start)


@pytest.mark.parametrize("band", SUBBANDS)
def test_neighbouring_subbands_blend_across_their_edge(band):
    """The windows reach into the overlap, inside the galaxy bank."""
    problem = subband_problems(dict.fromkeys(SUBBANDS, 1))[band]
    f = np.asarray(jax.vmap(lambda u: window_quantile(problem, u))(jnp.linspace(0, 1, 20_001)))
    lowest, highest = problem.centre_range
    snap = WINDOW_STRIDE / problem.t_obs
    assert f.min() >= lowest - snap and f.max() <= highest + snap
    assert problem.overlap == (OVERLAP if band > 1 else 1.0, OVERLAP if band < 5 else 1.0)

    first, last = galaxy_bins(problem)
    start = np.round(f * problem.t_obs - problem.window_bins / 2)
    assert start.min() >= first and start.max() + problem.window_bins <= last


def test_the_subbands_windows_add_up_to_the_power_law():
    """Drawing a subband by its share, then a centre in it, is drawing the centre and then its subband."""
    problems = subband_problems(dict.fromkeys(SUBBANDS, 1))
    log_f = np.linspace(np.log(0.4e-3), np.log(16e-3), 4001)[1:-1]
    peak, below, above = WINDOW_F0
    densities = {}
    for band, problem in problems.items():
        edges, density = window_density(problem)
        middle = (edges[1:] + edges[:-1]) / 2
        densities[band] = np.interp(log_f, middle, density, left=0.0, right=0.0)
    law = np.where(log_f < np.log(peak), np.exp((log_f - np.log(peak)) / below), np.exp((np.log(peak) - log_f) / above))
    np.testing.assert_allclose(sum(densities.values()), law, atol=0.01)

    # an edge belongs to its two subbands equally
    edge = np.argmin(np.abs(log_f - np.log(SUBBANDS[3][0][1])))
    np.testing.assert_allclose(densities[3][edge], densities[4][edge], rtol=0.05)

    held = np.array([d.sum() for d in densities.values()])
    np.testing.assert_allclose(subband_shares(problems), held / held.sum(), atol=2e-3)


def test_a_narrow_power_law_holds_the_windows_in_a_slice():
    problem = subband_problems(dict.fromkeys(SUBBANDS, 1), window_f0=[2.0e-3, 0.01, 0.01])[3]
    u = jnp.linspace(0, 1, 20001)[1:-1]
    log_f = np.log(jax.vmap(lambda u: window_quantile(problem, u))(u))
    np.testing.assert_allclose(np.median(log_f), np.log(2.0e-3), atol=1e-3)
    np.testing.assert_allclose(np.std(log_f), 0.01 * np.sqrt(2), rtol=0.03)


@pytest.mark.parametrize("band", SUBBANDS)
def test_a_subbands_response_holds_a_source(band):
    """The power R bins lose of a mean chirp at the subband's centre, against a 1024-bin response."""
    f0 = float(np.sqrt(np.prod(SUBBANDS[band][0])))
    p = jnp.array([[f0, 10.0 ** log10_fdot_mean(f0), 1e-22, 1.0, 0.3, 2.0, 0.5, 0.0]])

    def power(response_points: int) -> float:
        problem = LisaGB(n_sources=1, t_obs=TWO_YEARS, response_points=response_points)
        tdi = problem.response.get_tdi(p, tdi_generation=1.5, tdi_combination="AET")
        return float(jnp.sum(jnp.square(jnp.abs(jnp.stack(tdi)))))

    # leakage off the untapered two years: 4-5% at R = 16, 1% or less above
    assert 1 - power(SUBBANDS[band][1]) / power(1024) < (0.06 if band == 1 else 0.02)


def test_the_frequency_channel_width_resolves_the_annual_doppler_shift():
    # the doppler track across a year is what localises a source on the sky, so the
    # frequency resolution has to be finer than its amplitude
    problem = LisaGB(n_sources=1, t_obs=TWO_YEARS, f0_range=(3.0e-3, 12.0e-3))
    channel_width = 1 / problem.t_obs
    assert channel_width < float(f0_window(problem, window(problem))[0]) * V_OVER_C


def test_the_channel_width_does_not_resolve_the_doppler_shift_over_a_month():
    # a month spans ~1/12 of the orbit, so the doppler track is not resolvable at this
    # baseline -- as expected
    problem = LisaGB(n_sources=1, t_obs=MONTH)
    channel_width = 1 / problem.t_obs
    assert channel_width > float(f0_window(problem, window(problem))[1]) * V_OVER_C
