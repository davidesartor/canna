"""One window of the middle subband: the data, the inferred sources one row per slot with their SNR, and everything else."""

import matplotlib.pyplot as plt
import numpy as np

import style

style.setup()
d = np.load(style.PAPER / "data/figures/window.npz")
sigma = np.sqrt(d["power"][:, 0])
each = np.abs(d["each"][:, :, 0]) / sigma
rest = np.abs(d["signal"] - d["each"].sum(axis=0))[:, 0] / sigma
data = np.abs(d["data"][:, 0]) / sigma
bins = np.arange(sigma.size)

fig, (top, ax, bottom) = plt.subplots(
    3, 1, figsize=(style.COLUMN, 2.75), layout="constrained", sharex=True, height_ratios=[1, 3.7, 1]
)
for panel in (top, ax, bottom):
    for low, high in ((0, d["f0_bins"][0]), (d["f0_bins"][1], sigma.size)):
        panel.axvspan(low, high, color=style.FILL, lw=0, zorder=0)
    panel.grid(False)
for panel, amplitude, name in ((top, data, "data"), (bottom, rest, "all other sources")):
    panel.fill_between(bins, 0, amplitude, step="mid", color=style.wash(style.MUTED, 0.3), lw=0)
    panel.step(bins, amplitude, where="mid", color=style.MUTED, lw=0.4)
    panel.axhline(1, color=style.THRESHOLD, lw=0.7, ls=(0, (4, 2.5)), zorder=3)
    panel.set(ylim=(0, 1.25 * data.max()), yticks=[0, 10])
    panel.set_title(name, fontweight="normal", fontsize=6.3, color=style.INK2, pad=2)
top.annotate("noise rms", (sigma.size, 1), xytext=(2, 0), textcoords="offset points", fontsize=6, va="center",
             color=style.THRESHOLD, annotation_clip=False)

# one row per slot, all on one scale, the loudest on top
N_SLOTS = len(each)
PITCH, LABELLED = 0.12 * each.max(), (1, 16, 32, 48, 64)
assert LABELLED[-1] == N_SLOTS
for slot in reversed(range(N_SLOTS)):
    base = (N_SLOTS - 1 - slot) * PITCH
    lit = np.where(each[slot] > 0)[0]
    x, y = bins[lit], base + each[slot, lit]
    z = 2 + 0.1 * slot
    ax.fill_between(x, base, y, step="mid", color=style.wash(style.SOURCE, 0.22), lw=0, zorder=z)
    ax.axhline(base, color=style.GRID, lw=0.4, zorder=1)
    ax.step(x, y, where="mid", color=style.SOURCE, lw=0.4, zorder=z)
    if slot + 1 in LABELLED:
        ax.annotate(f"{d['snr'][slot]:.0f}", (sigma.size, base), xytext=(3, 0), textcoords="offset points",
                    fontsize=6.3, va="center", color=style.INK2, annotation_clip=False)
ax.annotate("SNR", (sigma.size, (N_SLOTS - 1) * PITCH), xytext=(3, 7), textcoords="offset points", fontsize=6.3, va="bottom",
            color=style.INK2, annotation_clip=False)
ax.set(yticks=[(N_SLOTS - 1 - s) * PITCH for s in np.array(LABELLED) - 1], yticklabels=LABELLED, ylim=(-0.05 * PITCH, (N_SLOTS - 1) * PITCH + 1.08 * each[0].max()))
ax.set_ylabel("slot")
ax.set_title(f"the {N_SLOTS} loudest sources, inferred", fontweight="normal", fontsize=6.3, color=style.SOURCE, pad=2)
top.set_ylabel("ampl. / rms")
bottom.set(xlim=(0, sigma.size), xlabel="frequency bin in the window", xticks=[0, 32, 64, 96, 128])
style.save(fig, "training-window")
