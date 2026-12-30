"""The noise numbers of the appendices, from the lisa problem and the prior, forward-model and strub-source reports."""

import json
import math

import jax.numpy as jnp
import numpy as np

import style
from canna.lisa.physics import SPEED_OF_LIGHT
from canna.lisa.problem import F0_BAND, LisaGB, noise_psd, single_link_noise, sky_averaged_sensitivity


def report(path: str) -> dict:
    return json.loads((style.REPO / "reports" / path).read_text())


def sci(value: float, digits: int = 1) -> str:
    exponent = math.floor(math.log10(abs(value)))
    return f"{value / 10**exponent:.{digits}f}e{exponent}"


problem = LisaGB()
arm_length = problem.response.arm_length
f_star = SPEED_OF_LIGHT / (2 * math.pi * arm_length)
f = jnp.geomspace(*F0_BAND, 4001)
psd = noise_psd(problem, f)

# Robson et al. eq. 13's acceleration factor 2 (1 + cos^2(f/f*)) against the 4 of their eq. 1, over the band
p_oms, p_acc = single_link_noise(problem, f)
robson_13 = (
    (10 / (3 * arm_length**2))
    * (p_oms + 2 * (1 + jnp.cos(f / f_star) ** 2) * p_acc / (2 * math.pi * f) ** 4)
    * (1 + 0.6 * (f / f_star) ** 2)
)
robson_gap = float(jnp.max(jnp.abs(robson_13 / sky_averaged_sensitivity(problem, f) - 1)))

sky_average = report("prior/f0-fdot-amplitude/data/f0-fdot-amplitude.json")["sky_average"]
isotropic, galactic = sky_average["isotropic"], sky_average["galactic"]
f0_grid, ratio = np.array(sky_average["f0"]), np.array(isotropic["ratio"])
flat = f0_grid < sky_average["flat_below"]
forward = report("diagnostics/forward-model/data/forward-model.json")
strub = report("diagnostics/strub-source/data/strub_source.json")

numbers = {
    "NoiseOms": f"{problem.oms_noise:g}",
    "NoiseAcc": f"{problem.acceleration_noise:g}",
    "NoiseBandLow": f"{F0_BAND[0] * 1e3:g}",
    "NoiseBandHigh": f"{F0_BAND[1] * 1e3:g}",
    "NoiseTOverALow": sci(float(psd[0, 2] / psd[0, 0])),
    "NoiseRobsonPower": f"{100 * robson_gap:.1f}",
    "NoiseRobsonAmplitude": f"{100 * (math.sqrt(1 + robson_gap) - 1):.1f}",
    "NoiseC": f"{isotropic['C_low']:.2f}",
    "NoiseCError": f"{isotropic['C_low_se']:.2f}",
    "NoiseCGalactic": f"{galactic['C_low']:.2f}",
    "NoiseCFlat": f"{math.ceil(1000 * np.abs(ratio[flat] - 1).max()) / 10:.1f}",
    "NoiseCFlatBelow": f"{sky_average['flat_below'] * 1e3:.1f}",
    "NoiseCRise": f"{100 * (ratio[-1] - 1):.0f}",
    "NoiseCTop": f"{f0_grid[-1] * 1e3:g}",
    "NoiseCSources": f"{sky_average['sources']}",
    "NoiseSqrtC": f"{math.sqrt(isotropic['C_low']):.1f}",
    "NoiseGeneratorWindows": f"{forward['noise_draws']}",
    "NoiseGeneratorBins": f"{forward['noise_window_bins']}",
    "NoiseGeneratorDof": f"{forward['noise_nn_dof']}",
    "NoiseGeneratorKs": f"{forward['noise_nn_ks_p']:.2f}",
    "NoiseStrubSnr": f"{strub['snr']:.3f}",
    "NoiseStrubSnrTheirs": f"{strub['snr_strub']:g}",
}
style.save_numbers("noise", numbers)
