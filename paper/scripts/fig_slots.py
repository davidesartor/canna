"""figures/slots.pdf: who fills the slots of a window, per subband, and how close in f0 the inferred sources sit.

(a) The SNR over the instrument of the inferred sources by slot, over many windows of each subband: median, 10-90% range, SNR 7.
(b) The closest pair of visible inferred sources in a window, against the pairs of Delmond et al. 2026.
"""

import numpy as np

import style
from style import plt

VISIBLE_SNR = 7.0
YEAR = 365.25 * 86400
# Delmond et al. 2026: two sources at 1 yr, close to MCMC at 0.5 uHz, broad and biased at 0.2 uHz
DELMOND_PAIRS = {"broad, biased": 0.2e-6 * YEAR, "close to MCMC": 0.5e-6 * YEAR}

# where each curve of (b) carries its subband number
LABEL_AT = {2: (0.06, 0.5), 3: (0.55, 0.62), 4: (3.6, 0.45), 5: (110, 0.45)}

style.setup()
d = np.load(style.PAPER / "data/figures/slots.npz")
fig = plt.figure(figsize=(style.FULL, 1.95), layout="constrained")
left, right = fig.subfigures(1, 2, width_ratios=[1.75, 1])
rows = left.subplots(1, 5, sharey=True)
ax = right.subplots()

for band, color in enumerate(style.SUBBANDS, 1):
    panel = rows[band - 1]
    n_slots = d[f"snr{band}"].shape[1]
    slot = np.arange(1, n_slots + 1)
    lo, mid, hi = np.quantile(d[f"snr{band}"], [0.1, 0.5, 0.9], axis=0)
    panel.fill_between(slot, lo, hi, color=style.wash(color, 0.22), lw=0, zorder=2)
    panel.plot(slot, lo, color=color, lw=style.OUTLINE, zorder=2.1)
    panel.plot(slot, hi, color=color, lw=style.OUTLINE, zorder=2.1)
    panel.plot(slot, mid, color=color, lw=style.STRONG, zorder=2.2)
    panel.axhline(VISIBLE_SNR, color=style.THRESHOLD, lw=style.LINE, ls=(0, (4, 2.5)), zorder=3)
    panel.set(yscale="log", ylim=(0.02, 2e3), xlim=(1, n_slots), xticks=[1, n_slots // 2, n_slots])
    panel.set_title(f"subband {band}", color=color, pad=3)
    panel.grid(axis="x", visible=False)

    # the closest pair of visible sources in each window that has two
    f0, seen = d[f"bins{band}"], d[f"snr{band}"] >= VISIBLE_SNR
    order = np.argsort(np.where(seen, f0, np.inf), axis=1)
    ordered = np.take_along_axis(np.where(seen, f0, np.inf), order, axis=1)[seen.sum(axis=1) >= 2]
    gaps = np.where(np.isfinite(ordered[:, 1:]), ordered[:, 1:], np.inf) - np.where(np.isfinite(ordered[:, :-1]), ordered[:, :-1], 0)
    closest = np.sort(gaps.min(axis=1))
    print(f"subband {band}: {closest.size} of {len(f0)} windows hold two visible sources, median gap {np.median(closest):.2f} bins")
    if closest.size >= 100:
        ax.step(closest, np.arange(1, closest.size + 1) / closest.size, where="post", color=color, lw=style.STRONG)
        style.direct_label(ax, *LABEL_AT[band], str(band), dx=0, color=color, ha="center", fontweight="semibold")
rows[0].set_ylabel("SNR of the slot's source")
rows[2].set_xlabel("slot")
rows[0].annotate("SNR 7", (d["snr1"].shape[1], VISIBLE_SNR), xytext=(0, 2), textcoords="offset points", ha="right", va="bottom",
                 fontsize=6.3, color=style.THRESHOLD)
style.panel_label(rows[0], "a")

ax.axvspan(1e-3, 1, color=style.FILL, lw=0, zorder=0)
for (label, bins), ls in zip(DELMOND_PAIRS.items(), ((0, (1, 1.5)), (0, (4, 2.5)))):
    ax.axvline(bins, color=style.INK, lw=0.7, ls=ls, zorder=1.8)
    near = label.startswith("broad")
    ax.annotate(label, (bins, 1), xycoords=("data", "axes fraction"), xytext=(2 if near else -2, 3), textcoords="offset points",
                ha="right" if near else "left", va="bottom", fontsize=6.3, color=style.INK2, annotation_clip=False)
ax.set(xscale="log", xlim=(0.02, 300), ylim=(0, 1), xlabel=r"closest pair of visible sources [bins of $1/T_{\rm obs}$]",
       ylabel="fraction of windows")
style.panel_label(ax, "b")
style.save(fig, "slots")
