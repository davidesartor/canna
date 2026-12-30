"""figures/source-count.pdf: the visible sources of a window, against its centre (a) and against centre and length (b)."""

import sys

import numpy as np
from matplotlib.colors import LogNorm
from scipy.stats import poisson

import style
from style import plt

sys.path.insert(0, str(style.REPO / "reports/prior/source-count/scripts"))
import rates

from canna.lisa.config import Config
from canna.lisa.problem import SUBBANDS, WINDOW_RESPONSES

visible = rates.reaching(rates.VISIBLE_SNR)
slots = Config().n_sources
edges = [SUBBANDS[band][0][0] * 1e3 for band in SUBBANDS] + [SUBBANDS[5][0][1] * 1e3]

# where a subband's S is written, clear of its curve: frequency, side, points above its line
LABEL_AT = {2: (edges[1], "left", 2), 3: (np.sqrt(edges[2] * edges[3]), "center", 2), 4: (edges[4], "right", 2)}

style.setup()
fig, (ax, grid) = plt.subplots(1, 2, figsize=(style.FULL, 2.2), layout="constrained", width_ratios=[1.1, 1])

# (a) each subband at its own window: the median and 10-90% range of the count, and its slots
for (band, _), color in zip(SUBBANDS.items(), style.SUBBANDS):
    f = rates.centres(band)
    lo, mid, hi = poisson.ppf(np.array([[0.1], [0.5], [0.9]]), rates.mean_count(f, rates.interior(band), visible))
    ax.fill_between(f * 1e3, lo, hi, color=style.wash(color, 0.22), lw=0, step="mid", zorder=2)
    ax.step(f * 1e3, mid, where="mid", color=color, lw=style.STRONG, zorder=2.2)
    ax.plot(f[[0, -1]] * 1e3, [slots[band]] * 2, color=style.INK, lw=style.LINE, ls=(0, (4, 2.5)), zorder=3)
    x, side, lift = LABEL_AT.get(band, (np.sqrt(f[0] * f[-1]) * 1e3, "center", 2))
    ax.annotate(f"$S={slots[band]}$", (x, slots[band]), xytext=(0, lift), textcoords="offset points",
                ha=side, va="bottom" if lift > 0 else "top", fontsize=6.3, color=style.INK, zorder=4)
    ax.annotate(f"{band}", (np.sqrt(f[0] * f[-1]) * 1e3, 1), xycoords=("data", "axes fraction"), xytext=(0, 3),
                textcoords="offset points", ha="center", color=color, fontweight="semibold", annotation_clip=False)
ax.set_yscale("symlog", linthresh=1, linscale=0.4)
ax.set(xscale="log", xlim=(edges[0], edges[-1]), ylim=(0, 200), yticks=[0, 1, 10, 100], yticklabels=["0", "1", "10", "100"],
       ylabel="visible sources in the window")
style.panel_label(ax, "a")

# (b) the mean count at any centre and length, and the lengths the subbands use
f = np.geomspace(edges[0], edges[-1], 300) * 1e-3
length = np.geomspace(16, 4096, 200)
mean = rates.mean_count(f, length[:, None] * (WINDOW_RESPONSES - 1) / WINDOW_RESPONSES, visible)
image = grid.pcolormesh(f * 1e3, length, np.clip(mean, 0.1, None), norm=LogNorm(0.1, 3000), cmap=style.SEQUENTIAL_CMAP,
                        rasterized=True, zorder=1)
lines = grid.contour(f * 1e3, length, mean, levels=[1, 10, 100], colors=style.INK, linewidths=0.5, zorder=2)
grid.clabel(lines, fmt="%g", fontsize=6)
for band, (_, r) in SUBBANDS.items():
    at, own = np.array(edges[band - 1 : band + 1]), WINDOW_RESPONSES * r
    grid.plot(at, [own] * 2, color="white", lw=style.STRONG + 2, solid_capstyle="butt", zorder=3)
    grid.plot(at, [own] * 2, color=style.INK, lw=style.STRONG, solid_capstyle="butt", zorder=3.1)
    grid.annotate(str(band), (np.sqrt(at.prod()), own), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.3,
                  fontweight="semibold", color=style.INK if band in (1, 5) else "white", zorder=4)
grid.set(xscale="log", yscale="log", xlim=(edges[0], edges[-1]), ylim=(16, 4096), ylabel="window length $K$ [bins]")
grid.set_yticks([16, 64, 256, 1024, 4096], ["16", "64", "256", "1024", "4096"])
grid.minorticks_off()
grid.grid(False)
fig.colorbar(image, ax=grid, label="mean visible sources", extend="min", pad=0.02)
style.panel_label(grid, "b")
for panel in (ax, grid):
    panel.set_xticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    panel.set_xlabel("window centre [mHz]")
style.save(fig, "source-count")
