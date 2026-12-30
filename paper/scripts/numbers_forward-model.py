"""The numbers in appendix/forward-model.tex that the lisa problem and physics fix."""

import json
import math

import numpy as np

import style
from canna.lisa.physics import ANTENNA_HARMONICS, EARTH_ORBIT_SPEED, SPEED_OF_LIGHT, YEAR
from canna.lisa.problem import WINDOW_STRIDE, LisaGB

problem = LisaGB()
arm_seconds = problem.response.arm_length / SPEED_OF_LIGHT
truncation = np.load(style.PAPER / "data/figures/truncation.npz")
numbers = {
    "ForwardModelVelocity": f"{EARTH_ORBIT_SPEED / 1e3:.1f}",
    "ForwardModelArmGm": f"{problem.response.arm_length / 1e9:.1f}",
    "ForwardModelFStar": f"{1e3 / (2 * math.pi * arm_seconds):.1f}",
    "ForwardModelTobsYears": f"{problem.t_obs / YEAR:g}",
    "ForwardModelWindowStride": f"{WINDOW_STRIDE}",
    "ForwardModelAntennaHarmonics": f"{ANTENNA_HARMONICS}",
    "ForwardModelReferencePoints": f"{truncation['reference']}",
}
# the checks of reports/diagnostics/forward-model
report = json.loads((style.REPO / "reports/diagnostics/forward-model/data/forward-model.json").read_text())
numbers |= {
    "ForwardModelTdiMaxLow": f"{report['tdi_rel_max_low']:.1e}",
    "ForwardModelTdiMedianHigh": f"{report['tdi_rel_median_high']:.1e}",
    "ForwardModelTdiLowMhz": f"{report['tdi_low_hz'] * 1e3:g}",
    "ForwardModelTdiHighLoMhz": f"{report['tdi_high_lo_hz'] * 1e3:g}",
    "ForwardModelTdiHighHiMhz": f"{report['tdi_high_hi_hz'] * 1e3:g}",
}
residual = json.loads((style.REPO / "reports/diagnostics/forward-model/data/response-points.json").read_text())
for i, word in enumerate(("One", "Two", "Three", "Four", "Five"), 1):
    numbers[f"ForwardModel{word}Residual"] = f"{100 * residual[f'band{i}_rho_res_over_1']:.0f}"
style.save_numbers("forward-model", numbers)
