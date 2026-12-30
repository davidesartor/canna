"""Figures: one corner per band and source count (corner-<band>-<n>.pdf), flow, joint MCMC and Fisher on the closest loud
pair of one eval window (axes: 2-98% of flow and MCMC), from data/corners/<band>-<n>.npz (import_corners.py). Offsets from the truth, sources relabelled by
f0 order for display; f0, ln A and right ascension of both sources. Flow a wash, MCMC solid, Fisher dashed; 68% and 95%."""

import numpy as np
from matplotlib.lines import Line2D

import style
from style import plt

DATA = style.PAPER / "data/corners"
CONFIGS = [("narrow", 2), ("narrow", 4), ("narrow", 8), ("full", 4), ("full", 8), ("full", 16)]
COLUMNS = [0, 2, 3]  # of mcmc.COLUMNS: f0 [bins], log A, lon (equatorial)
NAMES = [r"\Delta f_0", r"\Delta\ln\mathcal{A}", r"\Delta\alpha"]
UNITS = [" [bins]", "", " [rad]"]
SHARES = (0.95, 0.68)
BINS = 36
SETS = [("flow", style.SOURCE, "-"), ("mcmc", style.REFERENCE, "-"), ("fisher", style.MUTED, "--")]


def extent_of(sets, c):
    """The 2-98% range of the flow and the MCMC together: a few far-tail draws (a neighbour's mode) fall outside."""
    lo = min(np.quantile(s[:, c], 0.02) for s in sets)
    hi = max(np.quantile(s[:, c], 0.98) for s in sets)
    pad = 0.05 * (hi - lo) or 1e-6
    return lo - pad, hi + pad


style.setup()
for band, n in CONFIGS:
    if not (DATA / f"{band}-{n}.npz").is_file():
        # the e64 model has not landed (full S=4): a placeholder, so no older model's corner stays in the paper
        fig = plt.figure(figsize=(style.FULL, 1.2))
        fig.text(0.5, 0.5, f"{band} band, S = {n}: 64-epoch model pending", ha="center", va="center",
                 color=style.MUTED)
        style.save(fig, f"corner-{band}-{n}")
        continue
    d = np.load(DATA / f"{band}-{n}.npz")
    dims = [s * 8 + c for s in (0, 1) for c in COLUMNS]
    labels = [rf"${NAMES[i]}^{{({s + 1})}}${UNITS[i]}" for s in (0, 1) for i in range(len(COLUMNS))]
    sets = {name: d[name][:, dims] for name, *_ in SETS}
    k = len(dims)
    fig, axes = plt.subplots(k, k, figsize=(style.FULL, style.FULL * 0.86), layout="constrained")
    ext = [extent_of([sets["flow"], sets["mcmc"]], c) for c in range(k)]
    for r in range(k):
        for c in range(k):
            ax = axes[r, c]
            if c > r:
                ax.axis("off")
                continue
            if r == c:
                for name, color, ls in SETS:
                    height, edges = np.histogram(sets[name][:, c], bins=BINS, range=ext[c], density=True)
                    if name == "flow":
                        style.area(ax, edges, height, color)
                    else:
                        ax.stairs(height, edges, color=color, lw=style.OUTLINE + 0.15, ls=ls, zorder=2.5)
                ax.set_yticks([])
                ax.axvline(0, **style.GUIDE)
            else:
                for name, color, ls in SETS:
                    style.region(ax, sets[name][:, c], sets[name][:, r], color, [ext[c], ext[r]], bins=BINS, passes=2,
                                 shares=SHARES, fill=name == "flow", linestyles=ls)
                ax.axvline(0, **style.GUIDE)
                ax.axhline(0, **style.GUIDE)
                ax.set_ylim(ext[r])
            ax.set_xlim(ext[c])
            ax.tick_params(labelsize=6, length=2, pad=1)
            if r < k - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[c], fontsize=7)
            if c > 0 or r == 0:
                ax.set_yticklabels([]) if r != c else None
            else:
                ax.set_ylabel(labels[r], fontsize=7)
    snr = d["snr"]
    fig.legend(
        handles=[style.key(style.SOURCE, "flow"), *(Line2D([], [], color=color, lw=style.LINE, ls=ls) for _, color, ls in SETS[1:])],
        labels=["flow", "joint MCMC", "Fisher"], loc="upper right", frameon=False, fontsize=7,
        title=(f"{band} band, S = {n}: injection {int(d['injection'])}\n"
               f"sources at SNR {snr[0]:.0f} and {snr[1]:.0f}, {float(d['sep_bins']):.2f} bins apart"),
        title_fontsize=7, bbox_to_anchor=(0.98, 0.98),
    )
    style.save(fig, f"corner-{band}-{n}")
    plt.close(fig)
    print(f"corner-{band}-{n}.pdf")
