"""figures/forward-model.pdf: what keeping R points of a response costs in each subband.

(a) Each source's relative error at its subband's R against its offset from the nearest bin.
(b) The share of its squared SNR that 99% of the visible sources stay below losing, against R; the chosen R filled.
"""

import json

import numpy as np

import style
from style import plt

SHOWN = 700
CUT = json.loads((style.REPO / "reports/prior/response-span/data/cut-snr.json").read_text())

style.setup()
d = np.load(style.PAPER / "data/figures/truncation.npz")
fig, (ax_offset, ax_ladder) = plt.subplots(1, 2, figsize=(0.8 * style.FULL, 2.2), layout="constrained")

for band, color in enumerate(style.SUBBANDS, 1):
    ax_offset.plot(d[f"offset{band}"][:SHOWN], d[f"error{band}"][:SHOWN], color=color, marker="o", ms=1.7, mew=0,
                   alpha=0.45, ls="none", rasterized=True)
ax_offset.set(yscale="log", xlim=(-0.5, 0.5), xlabel=r"offset of $f_0$ from the nearest bin [bins]",
              ylabel="relative error of the response")
ax_offset.set_title("Error at the chosen $R$")
style.panel_label(ax_offset, "a")

at = CUT["quantiles"].index(CUT["share"])
for row, color in zip(CUT["subbands"], style.SUBBANDS):
    points = sorted(map(int, row["lost"]))
    lost = [row["lost"][str(r)][at] for r in points]
    ax_ladder.plot(points, lost, color=color, marker="o", mfc=style.wash(color, 0.22), mec=color, mew=0.7, ms=3.4)
    ax_ladder.plot(row["response_points"], row["lost"][str(row["response_points"])][at], color=color, marker="o", ms=4.6,
                   label=f"subband {row['band']}, $R = {row['response_points']}$", ls="none")
ax_ladder.axhline(CUT["lost"], color=style.THRESHOLD, lw=style.LINE, ls=(0, (4, 2.5)))
ax_ladder.set(xscale="log", yscale="log", xlabel="response points $R$", ylabel="share of SNR$^2$ lost, 99% of sources")
ticks = sorted({int(r) for row in CUT["subbands"] for r in row["lost"]})
ax_ladder.set_xticks(ticks, ticks)
ax_ladder.set_xticks([], minor=True)
ax_ladder.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=1)
ax_ladder.set_title("SNR lost against $R$")
style.panel_label(ax_ladder, "b")
style.save(fig, "forward-model")
