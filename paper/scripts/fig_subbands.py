"""The five subbands: the response points a visible source needs, where the visible sources are, and where the training windows are."""

import json
import math
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

import style

from canna.lisa.problem import SUBBANDS, subband_problems
from canna.lisa.simulator import window_density

sys.path.insert(0, str(style.REPO / "reports/prior/source-count/scripts"))
import rates  # noqa: E402

SPAN = style.REPO / "reports/prior/response-span/data"
F0_BINS = 40

style.setup()
cut = json.loads((SPAN / "cut-snr.json").read_text())
span = json.loads((SPAN / "response-span.json").read_text())
z = np.load(SPAN / "response-span.npz")
bands = cut["subbands"]

# A integrated out in closed form: a source weighs its chance to be visible, as in the report's cut_snr.py
log_a_visible = np.log10(cut["visible_snr"] / z["snr_unit"])
visible = z["f0_weight"] * ndtr((z["mean_log_a"] - log_a_visible) / span["amp_std"])

# the R, interpolated in log R, past which a source loses at most the allowed snr²
lost = np.clip(np.square(z["cut_snr_unit"] / z["snr_unit"][:, None]), 1e-12, 1)
log_r, log_lost, target = np.log2(span["powers"]), np.log(lost), math.log(cut["lost"])
last = lost.shape[1] - 1 - np.argmax((lost > cut["lost"])[:, ::-1], axis=1)
last = np.where((lost > cut["lost"]).any(axis=1), np.minimum(last, lost.shape[1] - 2), 0)
rows = np.arange(last.size)
fraction = (log_lost[rows, last] - target) / (log_lost[rows, last] - log_lost[rows, last + 1])
need = log_r[last] + np.clip(fraction, 0, 1) * (log_r[last + 1] - log_r[last])

fig, (ax_need, ax_share, ax_windows) = plt.subplots(
    3, 1, figsize=(style.COLUMN, 4.75), sharex=True, height_ratios=(1.35, 1, 0.85), layout="constrained"
)
log_f0 = np.log10(z["f0"] * 1e3)
limits = [(-1.0, math.log10(16)), (2.5, 8.6)]

style.region(ax_need, log_f0, need, style.SOURCE, limits, bins=(90, 70), passes=2, shares=(0.99, 0.5), weights=visible)
for band, color in zip(bands, style.SUBBANDS):
    low, high = (math.log10(f * 1e3) for f in band["f0_range"])
    r = math.log2(band["response_points"])
    ax_need.plot([low, high], [r, r], color=color, lw=style.STRONG + 0.5, solid_capstyle="butt", zorder=4)
    ax_need.fill_between([low, high], limits[1][0], r, color=style.wash(color, 0.07), lw=0, zorder=0.5)
    style.direct_label(ax_need, (low + high) / 2, r, f"$R={band['response_points']}$", dx=0, dy=3, ha="center", va="bottom", color=style.INK)
ax_need.set(ylim=limits[1], ylabel="response points needed")
ax_need.set_yticks(range(3, 9), [str(2**k) for k in range(3, 9)])
ax_need.set_title("Response points per source")
style.panel_label(ax_need, "a")

edges = np.linspace(*limits[0], F0_BINS + 1)
dex = edges[1] - edges[0]
catalogue = np.histogram(log_f0, edges, weights=z["f0_weight"])[0]
share = np.histogram(log_f0, edges, weights=visible)[0]
catalogue, share = (h / h.sum() / dex for h in (catalogue, share))
ax_share.stairs(catalogue, edges, color=style.MUTED, lw=style.LINE, zorder=1.8)
fine = np.linspace(*limits[0], 1200)
height = share[np.clip(np.digitize(fine, edges) - 1, 0, F0_BINS - 1)]
top = 1.45 * share.max()
for number, (band, color) in enumerate(zip(bands, style.SUBBANDS), 1):
    low, high = (math.log10(f * 1e3) for f in band["f0_range"])
    inside = (fine >= low) & (fine <= high)
    ax_share.fill_between(fine[inside], height[inside], color=style.wash(color, 0.3), lw=0, zorder=2)
    ax_share.plot(fine[inside], height[inside], color=color, lw=style.LINE, solid_capstyle="butt", zorder=2.5)
    ax_share.axvspan(low, high, color=style.wash(color, 0.07), lw=0, zorder=0.5)
    ax_share.annotate(
        f"{100 * band['visible_share']:.2g}%", ((low + high) / 2, 0.86), xycoords=("data", "axes fraction"),
        ha="center", va="top", fontsize=6.3, color=style.INK2,
    )
    ax_share.annotate(
        str(number), ((low + high) / 2, 0.97), xycoords=("data", "axes fraction"),
        ha="center", va="top", fontsize=7, fontweight="semibold", color=color,
    )
low, high = limits[0][0], math.log10(bands[0]["f0_range"][0] * 1e3)
for ax in (ax_need, ax_share, ax_windows):
    ax.axvspan(low, high, color=style.FILL, lw=0, zorder=0.5)
ax_share.annotate(
    "0", ((low + high) / 2, 0.97), xycoords=("data", "axes fraction"),
    ha="center", va="top", fontsize=7, fontweight="semibold", color=style.MUTED,
)
style.direct_label(ax_share, -0.62, catalogue.max(), "whole Galaxy", dx=0, dy=4, ha="center", va="bottom")
peak = int(np.argmax(share))
style.direct_label(ax_share, edges[peak + 3], 0.62 * share[peak], rf"SNR $\geq$ {cut['visible_snr']:.0f}", dx=4)
ticks = (0.1, 0.3, 1, 3, 10)
ax_share.set(xlim=limits[0], ylim=(0, top), ylabel="share per dex")
ax_share.set_xticks(np.log10(ticks), [str(t) for t in ticks])
ax_share.set_title("Where the visible sources are")
style.panel_label(ax_share, "b")

# the power law of window centres, each subband's part stacked, against the sources resolved above every unresolved one
problems = subband_problems(dict.fromkeys(SUBBANDS, 1))
parts = [window_density(problem) for problem in problems.values()]
total = sum(np.sum(density * np.diff(log_f)) for log_f, density in parts)
centre = np.linspace(parts[0][0][0], parts[-1][0][-1], 2000)
heights = [
    np.interp(centre, (log_f[1:] + log_f[:-1]) / 2, density, left=0, right=0) * math.log(10) / total
    for log_f, density in parts
]
centre = centre / math.log(10) + 3
base = np.zeros(centre.size)
for height, color in zip(heights, style.SUBBANDS):
    ax_windows.fill_between(centre, base, base + height, color=style.wash(color, 0.3), lw=0, zorder=2)
    base = base + height
ax_windows.plot(centre, base, color=style.INK2, lw=style.LINE, zorder=2.5)
at_visible = int(np.flatnonzero(np.isclose(rates.SNR_STEPS, rates.VISIBLE_SNR))[0])
resolved = sum(np.load(path)["grown"][at_visible] for path in rates.galaxies())
resolved = resolved / resolved.sum() / np.diff(rates.LOG_F0_EDGES)
ax_windows.stairs(resolved, rates.LOG_F0_EDGES + 3, color=style.THRESHOLD, lw=style.LINE, zorder=3)
peak = int(np.argmax(resolved))
style.direct_label(ax_windows, rates.LOG_F0_EDGES[peak + 4] + 3, 0.85 * resolved[peak], "resolved\nsources", dx=5)
style.direct_label(ax_windows, math.log10(2.6), np.interp(math.log10(2.6), centre, base), "training\nwindows", dx=-5, dy=5)
ax_windows.set(ylim=(0, 1.12 * resolved.max()), xlabel=r"$f_0$, $f_w$ [mHz]", ylabel="share per dex")
ax_windows.set_title("Where the training windows are")
style.panel_label(ax_windows, "c")
for ax in (ax_need, ax_share, ax_windows):
    ax.grid(axis="x", visible=False)

style.save(fig, "subbands")
