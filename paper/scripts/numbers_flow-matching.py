"""The numbers in appendix/flow-matching.tex: the lisa config and sampler, and the Gaussian model of one coordinate."""

import json
import math
from fractions import Fraction

import numpy as np

import style
from canna.lisa import config
from canna.lisa.network import LOSS_TIME_BINS, LOSS_TIME_DECADES, TIME_DECADES

cfg = config.load("B")
steps = cfg.ode_steps
# the ridge of the frame's loss in the earlier configuration, whose code is no longer in src
EARLIER_FRAME_RIDGE = 1e-3
# where the reports count a source visible
SNR_VISIBLE = 7.0
FLOW_DRAWS = 256
# the model's width over the posterior's in fig_warp.py
MODEL_RATIO = 100


def tfrac(x: float) -> str:
    fraction = Fraction(x).limit_denominator(64)
    assert abs(float(fraction) - x) < 1e-12, x
    return rf"\tfrac{{{fraction.numerator}}}{{{fraction.denominator}}}"


def marginal(eps, w):
    """x_s's variance m^2 and the optimal field's slope g of a N(0, 1) base and a N(0, w^2) posterior."""
    s = 1 - eps
    m2 = eps**2 + s**2 * w**2
    return m2, (s * w**2 - eps) / m2


def excess_velocity(eps, w, w_m):
    """Excess velocity MSE at 1 - s = eps of a N(0, w_m^2) model of a N(0, w^2) posterior."""
    m2, g = marginal(eps, w)
    return m2 * (marginal(eps, w_m)[1] - g) ** 2


def excess_flow(eps, w, w_m):
    """Excess MSE of the flow's target at 1 - s = eps of the same model, in a frame of half-width w."""
    return excess_velocity(eps, w, w_m) * (eps**2 + (1 - eps) ** 2 * w**2) / w**2


def uniform_times(density, w, w_m):
    """Quadrature in z = -ln(1 - s) of the excess under uniform s."""
    z = np.linspace(0, 60, 600_001)
    eps = np.exp(-z)
    return np.trapezoid(density(eps, w, w_m) * eps, z)


def log_uniform_times(density, w, w_m):
    """The same with 1 - s log-uniform over the decades training draws."""
    z = np.linspace(0, TIME_DECADES * math.log(10), 600_001)
    return np.trapezoid(density(np.exp(-z), w, w_m), z) / z[-1]


# the asymptotes against quadrature, for a true posterior far narrower than the model
kl = lambda w, w_m: math.log(w_m / w) - 0.5 + w**2 / (2 * w_m**2)
check_uniform = uniform_times(excess_velocity, 1e-7, 1e-3) / (math.pi / 4 * 1e-3)
check_log = log_uniform_times(excess_velocity, 1e-5, 1e-3) * TIME_DECADES * math.log(10) / kl(1e-5, 1e-3)
check_flow = log_uniform_times(excess_flow, 1e-5, 1e-3) * 2 * TIME_DECADES * math.log(10) / (1e2 - 1e-2) ** 2

# the sampler on the exact Gaussian (draw_figure_data.py): uniform steps at w = 0.1
sampler = np.load(style.PAPER / "data/figures/sampler.npz")
assert sampler["steps"][0] == steps
at_tenth = np.argmin(np.abs(np.log10(sampler["true"]) + 1))
assert math.isclose(sampler["true"][at_tenth], 0.1)
width_wide = sampler["uniform"][0][at_tenth]

# the earlier configuration's sampling cost, measured in reports/benchmarks/sampling-cost
lines = (style.REPO / "reports/benchmarks/sampling-cost/data/a100.jsonl").read_text().splitlines()
records = [json.loads(line) for line in lines]
cost = {(r["config"], r["draws"]): r["best_s"] for r in records if r["ode_steps"] == 32}

numbers = {
    "FlowMatchingDraws": f"{cfg.draws}",
    "FlowMatchingWindows": f"{cfg.batch_size // cfg.draws}",
    "FlowMatchingBatch": f"{cfg.batch_size}",
    "FlowMatchingLossBins": f"{LOSS_TIME_BINS}",
    "FlowMatchingLossDecades": f"{-LOSS_TIME_DECADES:g}",
    "FlowMatchingTimeDecades": f"{-TIME_DECADES:g}",
    "FlowMatchingDecades": f"{TIME_DECADES:g}",
    "FlowMatchingOdeSteps": f"{steps}",
    "FlowMatchingOdeStepsMore": f"{sampler['steps'][1]}",
    "FlowMatchingEvaluations": f"{2 * steps}",
    "FlowMatchingLastMid": tfrac(1 / (2 * steps)),
    "FlowMatchingCheckUniform": f"{check_uniform:.3f}",
    "FlowMatchingCheckFlow": f"{check_flow:.3f}",
    "FlowMatchingCheckLog": f"{check_log:.3f}",
    "FlowMatchingModelRatio": f"{MODEL_RATIO:g}",
    "FlowMatchingSnrLow": f"{SNR_VISIBLE:g}",
    "FlowMatchingWidthWide": f"{width_wide:.2f}",
    "FlowMatchingFrameDecay": f"{EARLIER_FRAME_RIDGE:g}",
    "FlowMatchingCostDraws": f"{FLOW_DRAWS}",
    "FlowMatchingCostDrawsMore": f"{4 * FLOW_DRAWS}",
    "FlowMatchingCostNarrow": f"{cost['narrow-B', FLOW_DRAWS]:.2f}",
    "FlowMatchingCostFull": f"{cost['full-B', FLOW_DRAWS]:.2f}",
    "FlowMatchingCostFullMore": f"{cost['full-B', 4 * FLOW_DRAWS]:.2f}",
    "FlowMatchingCostSmallest": f"{min(cost['narrow-XS', FLOW_DRAWS], cost['full-XS', FLOW_DRAWS]):.2f}",
    "FlowMatchingCostLargest": f"{cost['full-XL', FLOW_DRAWS]:.2f}",
}
style.save_numbers("flow-matching", numbers)
