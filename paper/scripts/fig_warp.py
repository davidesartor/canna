"""Figure: what the velocity MSE and the MSE of the flow's target pay for a too-wide model, and what samplers return.

1-D Gaussian model of one coordinate: base N(0, 1), posterior N(0, sigma^2).
(a) the excess loss of a N(0, sigma_m^2) model under each loss and law of times, quadrature against the asymptotes;
(b) the width returned for an exactly known Gaussian, by uniform steps and by canna.lisa.sample.sample_posterior.
Bars: each subband's ideal f0 widths.
"""

import math

import numpy as np

import style
from canna.lisa.network import TIME_DECADES
from style import plt

style.setup()
S0 = 1.0  # the base's width
TIME_LOG_RANGE = TIME_DECADES * math.log(10)
# the model's width over the posterior's in (a)
MODEL_RATIO = 100
RESPONSE_POINTS = (16, 32, 64, 128, 256)
catalogue = np.load(style.PAPER / "data/figures/catalogue.npz")
EDGES_MHZ = (0.4, 0.76, 1.6, 3.1, 7.5, 16)


def ideal_range(band: int) -> tuple[float, float]:
    """The subband's ideal f0 widths over s0, at the 99.9% quantile of its visible SNRs and at SNR 7."""
    f0, snr = catalogue["p"][:, 0] * 1e3, catalogue["snr"]
    snr = snr[(f0 >= EDGES_MHZ[band]) & (f0 < EDGES_MHZ[band + 1]) & (snr >= 7)]
    # one unit of x_f is half the window's interior of R bins
    ideal = lambda snr: math.sqrt(3) / (math.pi * snr) / (0.5 * RESPONSE_POINTS[band]) / S0
    return ideal(np.quantile(snr, 0.999)), ideal(7.0)


def subband_bars(ax) -> None:
    """Each subband's ideal-width range as a bar along the bottom of the panel."""
    for band, color in enumerate(style.SUBBANDS):
        height = 0.05 + 0.055 * band
        ax.plot(ideal_range(band), [height] * 2, color=color, lw=2.2, transform=ax.get_xaxis_transform(),
                solid_capstyle="butt", zorder=2)
        style.direct_label(ax, ideal_range(band)[1], height, str(band + 1), dx=2, fontsize=5.6,
                           xycoords=ax.get_xaxis_transform())


def marginal(eps, sigma, s0=S0):
    s = 1 - eps
    m2 = eps**2 * s0**2 + s**2 * sigma**2
    return m2, (s * sigma**2 - eps * s0**2) / m2


def excess(sigma_m, sigma, log_uniform: bool, in_frame: bool, s0=S0):
    """Quadrature in z = -ln(1 - s) of a N(0, sigma_m^2) model's excess loss, in a frame of half-width sigma or none."""
    z = np.linspace(0, TIME_LOG_RANGE if log_uniform else 60, 600_001)
    eps = np.exp(-z)
    m2, g = marginal(eps, sigma, s0)
    density = m2 * (marginal(eps, sigma_m, s0)[1] - g) ** 2
    if in_frame:
        density = density * m2 / (s0 * sigma) ** 2
    return np.trapezoid(density / TIME_LOG_RANGE if log_uniform else density * eps, z)


fig, axes = plt.subplots(1, 2, figsize=(style.FULL, 2.0), layout="constrained")

# (a) the excess loss of a model sigma_m wide, the true posterior MODEL_RATIO times narrower
ax = axes[0]
widths = np.logspace(-3.5, -0.5, 7)
fine = np.logspace(-3.7, -0.4, 100)
kl = math.log(MODEL_RATIO) - 0.5 + 0.5 / MODEL_RATIO**2
in_frame = (MODEL_RATIO - 1 / MODEL_RATIO) ** 2 / 2
# name: color, log-uniform times, in the frame, asymptote
LOSSES = {
    "velocity, uniform times": (style.MUTED, False, False, math.pi / 4 * S0 * fine),
    "velocity, log-uniform": (style.wash(style.MUTED, 0.55), True, False, np.full_like(fine, kl / TIME_LOG_RANGE)),
    "ours": (style.SOURCE, True, True, np.full_like(fine, in_frame / TIME_LOG_RANGE)),
}
for name, (color, log_uniform, framed, asymptote) in LOSSES.items():
    quadrature = [excess(w * S0, w * S0 / MODEL_RATIO, log_uniform, framed) for w in widths]
    ax.loglog(fine, asymptote, color=color, lw=0.9)
    ax.loglog(widths, quadrature, ls="none", marker="o", ms=3.4, mfc="none", mec=color, mew=0.8)
    style.direct_label(ax, 3e-3, asymptote[np.searchsorted(fine, 3e-3)], name, dx=-2, dy=4, ha="right", va="bottom", color=color)
style.direct_label(
    ax,
    0.98,
    0.03,
    "rings: quadrature\nlines: asymptotes",
    dx=0,
    ha="right",
    va="bottom",
    xycoords="axes fraction",
)
subband_bars(ax)
ax.set(xlabel=r"model width $w_m/s_0$", ylabel=r"excess loss $\Delta L$", ylim=(1e-6, 1e4))
ax.set_title("What a too-wide model costs")
style.panel_label(ax, "a")

# (b) the width each sampler returns for an exactly known Gaussian
ax = axes[1]
sampler = np.load(style.PAPER / "data/figures/sampler.npz")
ax.axhline(1, **style.GUIDE)
few, more = sampler["steps"]
for steps, ratio, alpha in zip((few, more), sampler["uniform"], (0.55, 1.0)):
    ax.semilogx(sampler["true"], ratio, color=style.wash(style.MUTED, alpha), lw=style.LINE)
    at = np.searchsorted(ratio, 0.5)
    style.direct_label(ax, sampler["true"][at], ratio[at], f"{steps} uniform", dx=4, color=style.MUTED)
for steps, ratio, color in zip((few, more), sampler["prior_frame"], (style.SOURCE, style.BLUE_RAMP[5])):
    ax.semilogx(sampler["true"], ratio, color=color, lw=style.STRONG, label=f"ours, prior's frame, {steps} steps")
ax.semilogx(sampler["true"], sampler["data_frame"], color=style.FRAME, lw=style.LINE,
            label=f"ours, posterior's frame, {few} steps")
ax.legend(loc="upper left", fontsize=5.6)
subband_bars(ax)
ax.set(
    xlabel=r"true width $w/s_0$",
    ylabel="sampled / true width",
    xlim=(1e-6, 10),
    ylim=(0, 1.55),
)
ax.set_title("What the sampler returns")
style.panel_label(ax, "b")

style.save(fig, "warp")
