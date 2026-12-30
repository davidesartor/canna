"""Per f0 bin the share of sources louder than each SNR, from the source-count report's data."""

import sys
from pathlib import Path

import numpy as np
from jaxtyping import Float
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).parents[2] / "source-count" / "scripts"))
import rates  # noqa: E402

LOG_SNR_STEP = 0.05
LOG_SNR = np.round(np.arange(-3, 3 + LOG_SNR_STEP / 2, LOG_SNR_STEP), 2)
# the draws are binned this finely in mean log10 snr before the amplitude's scatter is added
FINE = 0.005
FINE_LOG_SNR = np.arange(-7, 5, FINE)
# a threshold sets the noise factor only where the drawn galaxies hold this many sources above it
WELL_COUNTED = 30


def alone_fine() -> Float[np.ndarray, "B L"]:
    """The share louder than each of FINE_LOG_SNR against the instrument alone, the amplitude integrated out."""
    with np.load(rates.DATA / "source-count.npz") as draws:
        mean = draws["mean_log_a"] + np.log10(draws["snr_unit"])
        bins = np.digitize(np.log10(draws["f0"]), rates.LOG_F0_EDGES[1:-1])
        weight = draws["f0_weight"]
    assert FINE_LOG_SNR[0] < mean.min() and mean.max() < FINE_LOG_SNR[-1]
    column = np.rint((mean - FINE_LOG_SNR[0]) / FINE).astype(np.int64)
    n = len(FINE_LOG_SNR)
    drawn = np.bincount(bins * n + column, weight, rates.F0_BINS * n).reshape(rates.F0_BINS, n)
    drawn /= drawn.sum(1, keepdims=True)
    # one row of the scatter's cdf per threshold
    return drawn @ ndtr((FINE_LOG_SNR[:, None] - FINE_LOG_SNR) / rates.record["amp_std"])


def noise_factor(alone: Float[np.ndarray, "B L"]) -> tuple[Float[np.ndarray, "B T"], np.ndarray]:
    """log10 of how much every other source raises a source's noise, by f0 bin and threshold, and where it is well counted."""
    paths = rates.galaxies()
    louder = sum(np.load(path)["everything"] for path in paths)[1:].T
    over_all = rates.reaching_among_sources("everything", paths)[1:].T
    steps = np.log10(rates.SNR_STEPS[1:])
    # the threshold alone that as many sources reach
    matched = np.stack([np.interp(-share, -row, FINE_LOG_SNR) for share, row in zip(over_all, alone)])
    return matched - steps, louder >= WELL_COUNTED


def over_everything(alone: Float[np.ndarray, "B L"]) -> Float[np.ndarray, "B L"]:
    """`alone` at LOG_SNR with every other source in the noise; the factor is held past the thresholds that measure it."""
    factor, counted = noise_factor(alone)
    steps = np.log10(rates.SNR_STEPS[1:])
    measured = np.flatnonzero(counted.any(1))
    curves = np.stack([np.interp(LOG_SNR, steps[counted[b]], factor[b][counted[b]]) for b in measured])
    # bins without a loud enough source take the nearest measured one's
    nearest = np.abs(np.arange(rates.F0_BINS)[:, None] - measured).argmin(1)
    return np.stack([np.interp(LOG_SNR + np.maximum(curves[i], 0), FINE_LOG_SNR, row) for i, row in zip(nearest, alone)])
