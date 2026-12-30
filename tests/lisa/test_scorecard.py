"""The scorecard bookkeeping: snr ordering, widths in bins, and calibration flags."""

import jax.random as jr
import numpy as np
import pytest

from canna.lisa.injections import sort_by_snr
from canna.lisa.problem import LisaGB
from canna.lisa.scorecard import score, summary
from canna.lisa.simulator import sample_scene, sample_window


@pytest.fixture(scope="module")
def setup():
    problem = LisaGB(n_sources=5)
    f = sample_window(problem, jr.key(0))
    scene = sample_scene(problem, jr.key(1), f)
    return problem, f, np.asarray(scene.p), np.asarray(scene.snr)


def draws_around(truth, n, f0_sigma_bins, t_obs, shift_bins=0.0, seed=0):
    """Draws scattered in f0 around the truth."""
    rng = np.random.default_rng(seed)
    d = np.repeat(truth[None], n, axis=0)
    d[..., 0] += (shift_bins + f0_sigma_bins * rng.standard_normal(d.shape[:2])) / t_obs
    return d


def test_snr_sorting_undoes_any_relabelling(setup):
    problem, f, truth, _ = setup
    rng = np.random.default_rng(0)
    shuffled = np.stack([rng.permutation(truth) for _ in range(64)])
    ordered = np.asarray(sort_by_snr(problem, truth[None], f))
    assert np.array_equal(sort_by_snr(problem, shuffled, f), np.repeat(ordered, 64, 0))


def test_a_calibrated_gaussian_scores_as_calibrated(setup):
    problem, f, truth, snr = setup
    fisher = draws_around(truth, 20_000, 0.05, problem.t_obs, seed=1)
    rows = score(problem, draws_around(truth, 20_000, 0.2, problem.t_obs), fisher, truth, snr, f)
    assert np.allclose(rows["width"], 0.2, rtol=0.05)
    assert np.all(np.abs(rows["offset"]) < 0.02)
    assert np.all(np.abs(rows["rank"] - 0.5) < 0.05)
    assert rows["in68"].all() and rows["in95"].all()
    assert np.all(rows["snr"] > 0) and np.allclose(rows["ideal"], 0.05, rtol=0.05)


def test_a_shifted_posterior_shows_in_the_offset_rank_and_coverage(setup):
    problem, f, truth, snr = setup
    fisher = draws_around(truth, 20_000, 0.05, problem.t_obs, seed=1)
    # draws centred 3 widths low: the truth sits above almost all of them
    rows = score(problem, draws_around(truth, 20_000, 0.1, problem.t_obs, shift_bins=-0.3), fisher, truth, snr, f)
    assert np.allclose(rows["offset"], -0.3, atol=0.01)
    assert np.all(rows["rank"] > 0.99)
    assert not rows["in68"].any() and not rows["in95"].any()


def test_the_summary_prints_every_snr_band_it_has(setup, capsys):
    problem, f, truth, snr = setup
    fisher = draws_around(truth, 20_000, 0.05, problem.t_obs, seed=1)
    summary(score(problem, draws_around(truth, 64, 0.1, problem.t_obs), fisher, truth, snr, f), "test")
    out = capsys.readouterr().out
    assert "SNR" in out and "all" in out
