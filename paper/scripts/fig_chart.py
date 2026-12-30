"""figures/chart.pdf: where the chart puts the inclinations, the SNR law it rests on, and the inferred sources in it."""

import json

import numpy as np
from matplotlib.ticker import MaxNLocator

import style
from style import plt

LABELS = [
    r"$x_f$",
    r"$x_{\dot{f}}$",
    r"$x_l$",
    r"$x_b$",
    r"Re $z_+$",
    r"Im $z_+$",
    r"Re $z_-$",
    r"Im $z_-$",
]

SHOWN = "band3"  # the subband of panels a and b, where most visible sources are
prior = {
    name: json.loads((style.REPO / f"reports/prior/{name}/data/{name}.json").read_text())
    for name in ("f0-fdot-amplitude", "polarization")
}
slots = np.load(style.PAPER / "data/figures/slots.npz")
scatter = {k: np.asarray(v) for k, v in prior["polarization"]["bands"][SHOWN]["scatter"].items()}

# chart radii of the recorded sources; cos(iota) is the stored sin of the complement
cos_iota = scatter["sin_iota"]
z_plus, z_minus = scatter["rp"], scatter["rm"]
kappa = scatter["snr"] / 10 ** scatter["log_amp"]

style.setup()
fig = plt.figure(figsize=(style.FULL, 2.35), layout="constrained")
left, right = fig.subfigures(1, 2, width_ratios=[1.5, 1.0])
ax_radii, ax_kappa = left.subplots(1, 2)

# (a) the sources in the chart's warped helicity radii, coloured by inclination
order = np.argsort(np.abs(cos_iota))
mappable = ax_radii.scatter(
    z_plus[order],
    z_minus[order],
    c=np.abs(cos_iota)[order],
    cmap=style.SEQUENTIAL_CMAP,
    vmin=0,
    vmax=1,
    s=2.5,
    lw=0,
    rasterized=True,
)
low = min(np.quantile(z_plus, 0.001), np.quantile(z_minus, 0.001)) / 1.5
reach = max(z_plus.max(), z_minus.max()) * 1.5
ax_radii.plot([low, reach], [low, reach], **style.GUIDE)
ax_radii.set(
    xscale="log",
    yscale="log",
    xlim=(low, reach),
    ylim=(low, reach),
    xlabel=r"$|z_+| = \mathrm{asinh}|\zeta_+|$",
    ylabel=r"$|z_-|$",
)
left.colorbar(mappable, ax=ax_radii, label=r"$|\cos\iota|$", shrink=0.8, aspect=25, pad=0.02)
ax_radii.set_title("Helicity radii")
style.panel_label(ax_radii, "a")

# (b) SNR per unit amplitude against inclination, with the sky-averaged law
grid = np.linspace(-1, 1, 201)
sky_constant = prior["f0-fdot-amplitude"]["sky_average"]["galactic"]["C_low"]
law = np.sqrt(sky_constant * (1 + 6 * grid**2 + grid**4) / 3.2)
ax_kappa.scatter(cos_iota, kappa, color=style.SOURCE, alpha=0.35, s=2.5, lw=0, rasterized=True)
ax_kappa.plot(grid, law, color=style.INK, lw=style.LINE)
ax_kappa.set(
    xlabel=r"$\cos\iota$",
    ylabel=r"$\kappa = \rho\,u(f_w)/\mathcal{A}$",
    xlim=(-1.02, 1.02),
    ylim=(0, None),
)
ax_kappa.set_title("SNR per unit amplitude")
style.panel_label(ax_kappa, "b")

# (c) the inferred sources' marginal of each flow coordinate, per subband; the helicity parts on a log scale
marginal_axes = right.subplots(2, 4)
for j, ax in enumerate(marginal_axes.flat):
    if j in (0, 2, 3):
        reach = 1.0
    else:
        reach = max(np.quantile(np.abs(slots[f"x{band}"][..., j]), 0.9995) for band in range(1, 6))
    edges = np.linspace(-reach, reach, 41)
    peak = 0.0
    for band, color in enumerate(style.SUBBANDS, 1):
        height = np.histogram(slots[f"x{band}"][..., j], edges)[0] / slots[f"x{band}"][..., j].size / (edges[1] - edges[0])
        ax.stairs(height, edges, color=color, lw=0.7)
        peak = max(peak, height.max())
    if j < 4:
        ax.set_ylim(0, 1.15 * peak)
    else:
        ax.set(yscale="log", ylim=(1e-4 * peak, 3 * peak))
    ax.set_yticks([])
    ax.set_yticks([], minor=True)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    # 8 pt keeps the dot of the drift subscript visible
    ax.set_xlabel(LABELS[j], labelpad=1.5, fontsize=8)
    ax.tick_params(axis="x", labelsize=6)
    ax.xaxis.set_major_locator(MaxNLocator(3, symmetric=True))
marginal_axes[0, 0].set_xticks([-1, 0, 1])
right.legend(
    [plt.Line2D([], [], color=c, lw=style.LINE) for c in style.SUBBANDS],
    ["subband 1", *"2345"],
    loc="outside upper center",
    ncol=5,
    handlelength=1.0,
)
marginal_axes[0, 0].set_title("Inferred sources")
style.panel_label(marginal_axes[0, 0], "c", x=-0.1, y=1.1)

style.save(fig, "chart")
