"""How many of the Galaxy's sources reaching an SNR a window holds, from data/ (shared by build_page.py and the paper's scripts)."""

import json
import math
import os
from pathlib import Path

import numpy as np
from jaxtyping import Float
from scipy.special import ndtr
from scipy.stats import poisson

from canna.lisa.physics import SKY_CATALOGUE_SOURCES, SOURCE_COVARIANCE, SOURCE_MEAN
from canna.lisa.problem import SUBBANDS, WINDOW_RESPONSES

# SOURCE_COUNT_DATA points a smoke test elsewhere
DATA = Path(os.environ.get("SOURCE_COUNT_DATA", Path(__file__).parents[1] / "data"))
VISIBLE_SNR = 7.0
F0_BINS = 96
SIMPSON = np.r_[1, np.tile([4, 2], 3), 4, 1] / 24
# the thresholds the page offers and the drawn galaxies are counted at
SNR_STEP = 0.5
SNR_STEPS = np.arange(0.0, 30.0 + SNR_STEP / 2, SNR_STEP)
# points of a subband's frequency grid
CENTRES = 200

record = json.loads((DATA / "source-count.json").read_text())
T_OBS = record["t_obs"]
F0_BAND = tuple(record["f0_range"])
LOG_F0_EDGES = np.linspace(*np.log10(F0_BAND), F0_BINS + 1)
LOG_F0 = (LOG_F0_EDGES[:-1] + LOG_F0_EDGES[1:]) / 2
LOG_F0_MEAN, LOG_F0_STD = SOURCE_MEAN[0], math.sqrt(SOURCE_COVARIANCE[0, 0])
# the catalogue's log10 f0 density is this times exp(-z²/2), its sources counted over the whole band
_in_band = np.diff(ndtr((np.log10(F0_BAND) - LOG_F0_MEAN) / LOG_F0_STD))[0]
PEAK_PER_DEX = SKY_CATALOGUE_SOURCES / (_in_band * LOG_F0_STD * math.sqrt(2 * math.pi))


def reaching(snr: float, drop: int | None = None) -> Float[np.ndarray, "B"]:
    """Per log-f0 bin, the share of its sources that reach the SNR alone, the amplitude integrated out.
    At one of SNR_STEPS, from all the draws (`drop` leaves out one of their blocks); elsewhere from the stored ones."""
    if snr == 0:
        return np.ones(F0_BINS)
    with np.load(DATA / "source-count.npz") as draws:
        step = np.flatnonzero(np.isclose(draws["snr_steps"], snr))
        if len(step):
            sums, weights = draws["reach_sum"], draws["weight_sum"]
            if drop is not None:
                sums, weights = np.delete(sums, drop, 0), np.delete(weights, drop, 0)
            return sums.sum(0)[step[0]] / weights.sum(0)
        reach = ndtr((draws["mean_log_a"] - np.log10(snr / draws["snr_unit"])) / record["amp_std"])
        bins = np.clip(np.digitize(np.log10(draws["f0"]), LOG_F0_EDGES) - 1, 0, F0_BINS - 1)
        weight = draws["f0_weight"]
    return np.bincount(bins, weight * reach, F0_BINS) / np.bincount(bins, weight, F0_BINS)


def reaching_among_sources(noise: str, paths: list[Path] | None = None, drop: int | None = None) -> Float[np.ndarray, "T B"]:
    """`reaching` at each of SNR_STEPS with other sources in the noise: "resolved" (only the unresolved ones) or "everything", from fixed_point.py's galaxies."""
    share = np.stack([reaching(snr, drop) for snr in SNR_STEPS])
    return share * surviving(noise, galaxies() if paths is None else paths)


def surviving(noise: str, paths: list[Path]) -> Float[np.ndarray, "T B"]:
    """Per threshold and bin, the share of the sources visible alone that stay visible in these galaxies under this noise."""
    loaded = [np.load(path) for path in paths]
    alone, among = (sum(g["grown" if name == "resolved" else name] for g in loaded) for name in ("instrument", noise))
    # the galaxies give the loss only, as the draws give the share alone with less scatter
    kept = np.divide(among, alone, out=np.zeros(among.shape), where=alone > 0)
    kept[0] = 1
    return kept


def galaxies() -> list[Path]:
    """The galaxies fixed_point.py drew and split."""
    return sorted(DATA.glob("resolved-*.npz"))


def mean_count(
    f: Float[np.ndarray, "..."], bins: Float[np.ndarray, "..."], share: Float[np.ndarray, "B"], log_f0: Float[np.ndarray, "B"] = LOG_F0
) -> Float[np.ndarray, "..."]:
    """The mean number of sources, thinned to `share`, with f0 in the `bins` bins around f."""
    f, half = np.broadcast_arrays(f, np.asarray(bins) / (2 * T_OBS))
    low, high = np.log10(f - half), np.log10(f + half)
    x = low[..., None] + np.linspace(0, 1, SIMPSON.size) * (high - low)[..., None]
    density = PEAK_PER_DEX * np.exp(-0.5 * ((x - LOG_F0_MEAN) / LOG_F0_STD) ** 2)
    return (density * np.interp(x, log_f0, share)) @ SIMPSON * (high - low)


def interior(band: int) -> int:
    """The bins of a subband's window whose sources it infers."""
    return (WINDOW_RESPONSES - 1) * SUBBANDS[band][1]


def centres(band: int) -> Float[np.ndarray, "C"]:
    """Window centres [Hz] on a log grid between the subband's edges, for curves and sums over f (not training's window law)."""
    return np.geomspace(*SUBBANDS[band][0], CENTRES)


def below_subbands(share: Float[np.ndarray, "B"]) -> float:
    """The mean number of sources, thinned to `share`, between the catalogue's lowest f0 and the lowest subband."""
    edges = np.geomspace(F0_BAND[0], next(iter(SUBBANDS.values()))[0][0], CENTRES)
    return float(mean_count((edges[:-1] + edges[1:]) / 2, np.diff(edges) * T_OBS, share).sum())


def inferred(mean: Float[np.ndarray, "..."], slots: int) -> Float[np.ndarray, "..."]:
    """The mean number of sources that fit in the slots, E[min(n, S)] of a Poisson n."""
    return poisson.sf(np.arange(slots), np.asarray(mean)[..., None]).sum(-1)


def subband_total(band: int, per_window: Float[np.ndarray, "C"]) -> float:
    """The sum over the windows whose interiors tile the subband, of a number given at its centres."""
    return float(np.trapezoid(per_window * T_OBS / interior(band), centres(band)))
