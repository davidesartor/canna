"""The catalogue: the (f0, fdot, A) Gaussian in log10, its loud and faint parts, and the scenes drawn from it."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from scipy import stats

from canna.lisa.physics import (
    SKY_CATALOGUE_SOURCES,
    SOURCE_COVARIANCE,
    SOURCE_MEAN,
    SOURCE_RESIDUAL,
    log10_amplitude_mean,
    log10_fdot_mean,
    log10_inclination_gain,
    sample_catalogue,
    source_log_density,
)
from canna.lisa.problem import (
    F0_BAND,
    LisaGB,
    amplitude_unit,
    f0_window,
    subband_problems,
    window_centre,
)
from canna.lisa.simulator import (
    clean_signal,
    galaxy_bins,
    sample_galaxies,
    sample_scene,
    snr_over_unresolved,
    source_snrs,
    sources_per_bin,
)

jax.config.update("jax_enable_x64", True)

DRAWS = 200_000

EIGHT_SOURCES = dict.fromkeys(range(1, 6), 8)


def catalogue(key, f0, share, loud):
    return np.asarray(
        sample_catalogue(jr.key(key), jnp.full(DRAWS, f0), jnp.full(DRAWS, share), loud)
    )


def residuals(p):
    """log10 fdot and log10 A, minus their mean at f0."""
    return np.stack(
        [
            np.log10(p[:, 1]) - log10_fdot_mean(p[:, 0]),
            np.log10(p[:, 2]) - log10_amplitude_mean(p[:, 0]),
        ]
    )


def loudness(p):
    """log10(A gain), from the mean log10 A at f0, in dex."""
    return residuals(p)[1] + np.asarray(log10_inclination_gain(jnp.sin(p[:, 6])))


def test_the_whole_catalogue_is_the_conditional_gaussian_at_f0():
    p = catalogue(0, 3e-3, 1.0, True)
    np.testing.assert_allclose(residuals(p).mean(1), 0.0, atol=0.01)
    np.testing.assert_allclose(np.cov(residuals(p)), SOURCE_RESIDUAL, rtol=0.03, atol=2e-3)
    assert stats.kstest(np.sin(p[:, 6]), stats.uniform(-1, 2).cdf).pvalue > 1e-3


def test_the_loud_and_the_faint_share_split_the_catalogue():
    share = 0.1
    whole = loudness(catalogue(1, 2e-3, 1.0, True))
    loud = catalogue(2, 2e-3, share, True)
    faint = catalogue(3, 2e-3, share, False)
    # float slack around a cut that every loud source is over and every faint one under;
    # the inclination gain is read on a grid
    assert loudness(loud).min() > loudness(faint).max() - 1e-3
    assert abs(np.mean(whole > loudness(loud).min()) - share) < 0.005
    # mixed back in proportion, they are the catalogue
    n = int(share * DRAWS)
    mixed = np.concatenate([loud[:n], faint[: DRAWS - n]])
    np.testing.assert_allclose(residuals(mixed).mean(1), 0.0, atol=0.01)
    np.testing.assert_allclose(np.cov(residuals(mixed)), SOURCE_RESIDUAL, rtol=0.03, atol=2e-3)
    assert stats.kstest(np.sin(mixed[:, 6]), stats.uniform(-1, 2).cdf).pvalue > 1e-3


def test_the_band_holds_the_catalogues_sources():
    problem = LisaGB()
    edges = np.geomspace(*F0_BAND, 20_001)
    per_bin = np.asarray(sources_per_bin(problem, np.sqrt(edges[1:] * edges[:-1])))
    total = np.sum(per_bin * np.diff(edges) * problem.t_obs)
    np.testing.assert_allclose(total, SKY_CATALOGUE_SOURCES, rtol=1e-4)


@pytest.mark.parametrize("band", (3, 5))
def test_a_scene_infers_its_sources_of_highest_snr_inside_the_window(band):
    """Band 3 has more sources than slots, band 5 fewer: there faint fill-ins complete the slots."""
    problem = subband_problems(EIGHT_SOURCES)[band]
    f = window_centre(problem, jnp.asarray(problem.f0_range[1]))
    scenes = jax.vmap(sample_scene, in_axes=(None, 0, None))(problem, jr.split(jr.key(5), 64), f)
    low, high = f0_window(problem, f)
    assert np.all((scenes.p[..., 0] >= low) & (scenes.p[..., 0] <= high))
    assert np.all(np.diff(scenes.snr, axis=-1) <= 0)
    # over the unresolved sources too, so never above the snr over the instrument alone
    alone = np.asarray(source_snrs(problem, scenes.p, f))
    assert np.all(scenes.snr <= alone * (1 + 1e-6))
    assert np.any(scenes.snr < 0.9 * alone) if band == 3 else np.median(scenes.snr / alone) > 0.99
    filled = np.asarray(scenes.p[..., 2] <= amplitude_unit(problem, f))
    assert filled.mean() > 0.5 if band == 5 else filled.mean() < 0.5


def test_a_scenes_signal_holds_its_sources_and_the_faint_ones():
    """Band 5 has no faint rest, so a scene's signal there is its own sources plus those off the window's edge."""
    problem = subband_problems(EIGHT_SOURCES)[5]
    assert sample_galaxies(problem, jr.key(0), 1) is None
    f = window_centre(problem, jnp.asarray(problem.f0_range[1]))
    scenes = jax.vmap(sample_scene, in_axes=(None, 0, None))(problem, jr.split(jr.key(6), 32), f)
    left = jnp.abs(scenes.signal - clean_signal(problem, scenes.p, f)).max((1, 2))
    whole = jnp.abs(scenes.signal).max((1, 2))
    # most windows have no neighbour reaching in from outside
    assert np.mean(np.asarray(left < 1e-9 * whole)) > 0.8


def test_the_faint_bank_adds_power_to_the_signal():
    problem = subband_problems(EIGHT_SOURCES)[4]
    galaxies = sample_galaxies(problem, jr.key(0), 1)
    first, last = galaxy_bins(problem)
    assert galaxies.shape == (1, last - first, 3)
    f = window_centre(problem, jnp.asarray(problem.f0_range[0]))
    alone = sample_scene(problem, jr.key(7), f)
    scene = sample_scene(problem, jr.key(7), f, galaxies)
    # more confusion: fewer resolved sources and lower snrs
    assert np.all(scene.snr < alone.snr)
    assert float(jnp.abs(scene.signal - alone.signal).max()) > 0


def test_the_resolved_set_grows_until_no_source_reaches_the_threshold():
    problem = LisaGB()
    R = problem.response_points
    # the loudest hides the second until it is resolved; the third stays, a response away from both
    snrs = jnp.array([100.0, 9.0, 5.0])
    first_bin = jnp.array([0, 0, R])
    drawn, faint = jnp.ones(3, bool), jnp.zeros(3)
    assert 9 / np.sqrt(1 + 100**2 / (4 * R)) < 7
    got = snr_over_unresolved(problem, snrs, first_bin, drawn, faint)
    np.testing.assert_allclose(got, snrs)

    # two equal sources over the same bins hide each other for good, though each alone would be resolved
    pair = jnp.array([7.2, 7.2, 5.0])
    got = snr_over_unresolved(problem, pair, first_bin, drawn, faint)
    np.testing.assert_allclose(got, [7.2 / np.sqrt(1 + 7.2**2 / (4 * R))] * 2 + [5.0])
    assert got[0] < 7
    # the faint sources add to the noise of all
    got = snr_over_unresolved(problem, snrs, first_bin, drawn, faint + 0.21)
    np.testing.assert_allclose(got, snrs / 1.1)


def test_the_log_density_is_the_parent_gaussian():
    rng = np.random.default_rng(4)
    x = rng.multivariate_normal(SOURCE_MEAN, SOURCE_COVARIANCE, 64)
    log_p = np.asarray(source_log_density(jnp.asarray(x)))
    exact = stats.multivariate_normal(SOURCE_MEAN, SOURCE_COVARIANCE).logpdf(x)
    np.testing.assert_allclose(log_p - exact, (log_p - exact)[0], atol=1e-9)
