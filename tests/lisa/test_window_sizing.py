"""clean_signal's F axis is exactly the sliding window, and preprocess keeps it: one row
of six channels per rfft bin."""

import jax.random as jr
import pytest

from canna.lisa.problem import (
    SUBBANDS,
    WINDOW_RESPONSES,
    LisaGB,
    subband_problems,
    window_freqs,
)
from canna.lisa.simulator import clean_signal, preprocess, sample_physical
from ._helpers import window

# the bottom of the f0 prior is what limits how short a baseline can be: the response
# has to fit above DC (kmin >= 0), which a 1e-4 Hz source cannot do over a day
BAND = (3.0e-3, 12.0e-3)


def test_clean_signal_f_axis_is_the_window_width():
    problem = LisaGB(n_sources=1, t_obs=86400.0, f0_range=BAND)
    p = sample_physical(problem, jr.key(70), window(problem))
    o = clean_signal(problem, p, window(problem))
    assert o.shape[-2] == problem.window_bins
    assert problem.window_bins == WINDOW_RESPONSES * problem.response_points


def test_clean_signal_f_axis_does_not_move_with_the_baseline():
    # the window is a fixed bin count, so t_obs only changes which frequencies it covers
    day = LisaGB(n_sources=1, t_obs=86400.0, f0_range=BAND)
    week = LisaGB(n_sources=1, t_obs=7 * 86400.0, f0_range=BAND)
    p = sample_physical(day, jr.key(71), window(day))
    assert (
        clean_signal(day, p, window(day)).shape
        == clean_signal(week, p, window(week)).shape
    )
    assert float(window_freqs(day, window(day))[0]) != float(
        window_freqs(week, window(week))[0]
    )


def test_stream_shape_invariants_hold_across_a_range_of_observation_baselines():
    # preprocess consumes the whole window, so the stream is window_bins x 6 whether
    # t_obs is a day, the shipped 30-day baseline, or two years
    p_key = jr.key(69)
    for t_obs in (86400.0, 2592000.0, 2 * 365.25 * 24 * 60 * 60):
        problem = LisaGB(n_sources=1, t_obs=t_obs, f0_range=BAND)
        p = sample_physical(problem, p_key, window(problem))
        stream = preprocess(
            problem, clean_signal(problem, p, window(problem)), window(problem)
        )
        assert stream.shape == (problem.window_bins, 6)


@pytest.mark.parametrize("band", SUBBANDS)
def test_each_subband_window_is_two_responses_of_a_source(band):
    f0_range, response_points = SUBBANDS[band]
    problem = subband_problems(dict.fromkeys(SUBBANDS, 1))[band]
    p = sample_physical(problem, jr.key(60), window(problem))
    o = clean_signal(problem, p, window(problem))
    assert problem.f0_range == f0_range
    assert o.shape == (2 * response_points, 3)
    assert preprocess(problem, o, window(problem)).shape == (2 * response_points, 6)
