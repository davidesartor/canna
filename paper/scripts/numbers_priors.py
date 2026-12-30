"""Numbers of appendix/priors.tex: the source prior, its symmetries and the training batch."""

import json
import math

import numpy as np

import style

from canna.lisa.config import Config
from canna.lisa.network import COORDS
from canna.lisa.physics import (
    AMP_STD,
    SKY_WEIGHTS,
    SOURCE_COVARIANCE,
    SOURCE_INTERCEPT,
    SOURCE_MEAN,
    SOURCE_SLOPE,
    equatorial_to_galactic,
)
from canna.lisa.problem import F0_BAND, WINDOW_STRIDE, LisaGB

PLANE_DEG = 10
VISIBLE_SNR = 7
FOUR_SOURCES = 4
FACE_ON = 0.75
WORDS = ("One", "Two", "Three", "Four", "Five")


def two_figures(x: float) -> str:
    """x to two significant figures, without an exponent; $<$0.01 below that."""
    if x < 0.01:
        return "$<$0.01"
    digits = 1 - math.floor(math.log10(x))
    return f"{round(x, digits):.{max(0, digits)}f}"


config = Config()
catalogue = np.load(style.PAPER / "data/figures/catalogue.npz")["p"]
drift_bins = catalogue[:, 1] * LisaGB().t_obs ** 2
latitude = np.degrees(np.asarray(equatorial_to_galactic(catalogue[:, 3], catalogue[:, 4])[1]))

numbers = {
    "PriorsMeanF": f"{SOURCE_MEAN[0]:.2f}",
    "PriorsMeanFdot": f"{SOURCE_MEAN[1]:.2f}",
    "PriorsMeanAmp": f"{SOURCE_MEAN[2]:.2f}",
    "PriorsStdF": f"{math.sqrt(SOURCE_COVARIANCE[0, 0]):.2f}",
    "PriorsSlopeAmp": f"{SOURCE_SLOPE[1]:.2f}",
    "PriorsInterceptAmp": f"{SOURCE_INTERCEPT[1]:.2f}",
    "PriorsResidualAmp": f"{AMP_STD:.2f}",
    "PriorsCovFF": f"{SOURCE_COVARIANCE[0, 0]:.3f}",
    "PriorsCovFdotFdot": f"{SOURCE_COVARIANCE[1, 1]:.3f}",
    "PriorsCovAmpAmp": f"{SOURCE_COVARIANCE[2, 2]:.3f}",
    "PriorsCovFFdot": f"{SOURCE_COVARIANCE[0, 1]:.3f}",
    "PriorsCovFAmp": f"{SOURCE_COVARIANCE[0, 2]:.3f}",
    "PriorsCovFdotAmp": f"{SOURCE_COVARIANCE[1, 2]:.3f}",
    "PriorsCatalogueCutMhz": f"{F0_BAND[0] * 1e3:g}",
    "PriorsVisibleSnr": f"{VISIBLE_SNR}",
    "PriorsDriftMedian": f"{np.median(drift_bins):.1g}",
    "PriorsDriftOver": f"{100 * np.mean(drift_bins > 1):.2g}",
    "PriorsBulgeWeight": f"{100 * SKY_WEIGHTS[0]:.0f}",
    "PriorsThickWeight": f"{100 * SKY_WEIGHTS[1]:.0f}",
    "PriorsThinWeight": f"{100 * SKY_WEIGHTS[2]:.0f}",
    "PriorsFloorWeight": f"{100 * SKY_WEIGHTS[3]:.1f}",
    "PriorsPlaneDeg": f"{PLANE_DEG}",
    "PriorsPlaneShare": f"{100 * np.mean(np.abs(latitude) < PLANE_DEG):.0f}",
    "PriorsCoords": f"{COORDS}",
    "PriorsStride": f"{WINDOW_STRIDE}",
    "PriorsCopies": f"{math.factorial(FOUR_SOURCES) * 4**FOUR_SOURCES}",
    "PriorsBatch": f"{config.batch_size}",
    "PriorsDraws": f"{config.draws}",
    "PriorsObservationsPerStep": f"{config.batch_size // config.draws}",
}
# the sources in the slots, ranked by snr (reports/prior/f0-fdot-amplitude)
report = json.loads((style.REPO / "reports/prior/f0-fdot-amplitude/data/f0-fdot-amplitude.json").read_text())
slots = {word: report["bands"][f"band{i}"]["stats"] for i, word in enumerate(WORDS, 1)}
amplitude_std = [std for stats in slots.values() for std in stats["z_std"][4:]]
numbers |= {
    "PriorsFaceOn": f"{FACE_ON:g}",
    "PriorsFaceOnIsotropic": f"{100 * (1 - FACE_ON):.0f}",
    "PriorsAmpStdMin": f"{min(amplitude_std):.2f}",
    "PriorsAmpStdMax": f"{max(amplitude_std):.2f}",
}
for word, stats in slots.items():
    numbers |= {
        f"Priors{word}SlotShare": two_figures(100 * stats["visible"]),
        f"Priors{word}None": two_figures(100 * stats["none"]),
        f"Priors{word}FaceOn": f"{100 * stats['face_on']:.0f}",
        f"Priors{word}Drift": two_figures(stats["drift_median"]),
        f"Priors{word}DriftOver": two_figures(100 * stats["drift_over"]),
    }
for name, value in numbers.items():
    print(f"{name} = {value}")
style.save_numbers("priors", numbers)
