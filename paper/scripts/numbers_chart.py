"""The numbers in appendix/chart.tex, from the lisa chart, physics and the f0-fdot-amplitude report's draws."""

import json
import math

import numpy as np

import style
from canna.lisa.chart import GALACTIC_SCALE
from canna.lisa.network import COORDS
from canna.lisa.physics import (
    BULGE_SCALES,
    FDOT_STD,
    SKY_WEIGHTS,
    SOURCE_SLOPE,
    THICK_DISK_SCALES,
    THIN_DISK_SCALES,
)

EDGE_DEG = 10.0
REPORT = style.REPO / "reports/prior/f0-fdot-amplitude/data"
SHOWN, TOP = 3, 5  # the subband of panels a and b, and the one where the response is no longer flat


def marginal_mass(axis: int, inside: float) -> float:
    """Prior mass of the sky mixture's (l, sin b) marginal on axis beyond |x| > inside."""
    half_width = (math.pi, 1.0)[axis]
    x = np.linspace(-half_width, half_width, 400001)
    bulge = np.exp(-0.5 * (x / BULGE_SCALES[axis]) ** 2) / (
        np.sqrt(2 * np.pi) * BULGE_SCALES[axis]
    )
    thick, thin = (
        np.exp(-np.abs(x) / s) / (2 * s * (1 - np.exp(-half_width / s)))
        for s in (THICK_DISK_SCALES[axis], THIN_DISK_SCALES[axis])
    )
    floor = np.full_like(x, 1 / (2 * half_width))
    density = SKY_WEIGHTS @ np.stack([bulge, thick, thin, floor])
    return float(np.trapezoid(np.where(np.abs(x) > inside, density, 0.0), x))


def kappa(band: int) -> tuple[np.ndarray, np.ndarray]:
    """cos iota and the SNR per unit amplitude of a subband's drawn sources."""
    draws = np.load(REPORT / f"band{band}.npz")
    return draws["sin_iota"].ravel(), (draws["snr"] / 10 ** draws["log_a_unit"]).ravel()


edge = math.radians(EDGE_DEG)
report = json.loads((REPORT / "f0-fdot-amplitude.json").read_text())
sky_constant = report["sky_average"]["galactic"]["C_low"]
cos_iota, kappa_shown = kappa(SHOWN)
kappa_law = np.sqrt(sky_constant * (1 + 6 * cos_iota**2 + cos_iota**4) / 3.2)
low, high = np.quantile(kappa_shown, [0.01, 0.99])
top_low, top_high = np.quantile(kappa(TOP)[1], [0.01, 0.99])

numbers = {
    "ChartCoords": f"{COORDS}",
    "ChartFdotSlope": f"{SOURCE_SLOPE[0]:.2f}",
    "ChartFdotStd": f"{FDOT_STD:.2f}",
    "ChartSigmaL": f"{GALACTIC_SCALE[0]:.3f}",
    "ChartSigmaB": f"{GALACTIC_SCALE[1]:.3f}",
    "ChartSigmaLDeg": f"{math.degrees(GALACTIC_SCALE[0]):.0f}",
    "ChartSigmaBDeg": f"{math.degrees(GALACTIC_SCALE[1]):.1f}",
    "ChartSeamX": f"{math.pi / GALACTIC_SCALE[0]:.1f}",
    "ChartPoleX": f"{math.pi / 2 / GALACTIC_SCALE[1]:.1f}",
    "ChartEdgeDeg": f"{EDGE_DEG:g}",
    "ChartSeamMass": f"{100 * marginal_mass(0, math.pi - edge):.2f}",
    "ChartPoleMass": f"{100 * marginal_mass(1, math.cos(edge)):.2f}",
    "ChartKappaLow": f"{low:.2f}",
    "ChartKappaHigh": f"{high:.2f}",
    "ChartKappaTopLow": f"{top_low:.2f}",
    "ChartKappaTopHigh": f"{top_high:.2f}",
    "ChartKappaLawRms": f"{100 * np.sqrt(np.mean((kappa_shown / kappa_law - 1) ** 2)):.0f}",
}
for key, value in numbers.items():
    print(f"{key:28s} {value}")
style.save_numbers("chart", numbers)
