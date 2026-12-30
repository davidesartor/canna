"""The visible sources of a window against its centre and length (reports/prior/source-count), for sections/subbands.tex."""

import json
import math
import sys

import numpy as np
from scipy.stats import poisson

import style

sys.path.insert(0, str(style.REPO / "reports/prior/source-count/scripts"))
import rates

from canna.lisa.config import Config
from canna.lisa.physics import SKY_CATALOGUE_SOURCES
from canna.lisa.problem import SUBBANDS

visible = rates.reaching(rates.VISIBLE_SNR)
slots = Config().n_sources
f = {band: rates.centres(band) for band in SUBBANDS}
mean = {band: rates.mean_count(f[band], rates.interior(band), visible) for band in SUBBANDS}

# the most crowded window
peak = max(SUBBANDS, key=lambda band: mean[band].max())
at = int(np.argmax(mean[peak]))
top = mean[peak][at]
lo, hi = poisson.ppf([0.1, 0.9], top)
numbers = {
    "RatesCatalogue": f"{SKY_CATALOGUE_SOURCES:.0e}".replace("e+0", "e"),
    "RatesVisibleSnr": f"{rates.VISIBLE_SNR:g}",
    "RatesPeakMhz": f"{f[peak][at] * 1e3:.1f}",
    "RatesPeakMean": f"{top:.0f}",
    "RatesPeakLo": f"{lo:.0f}",
    "RatesPeakHi": f"{hi:.0f}",
    "RatesPeakResponse": f"{SUBBANDS[peak][1]}",
}
over = {band: 100 * poisson.sf(slots[band], mean[band]).mean() for band in SUBBANDS}
numbers["RatesOverMost"] = f"{math.ceil(100 * max(over.values())) / 100:g}"
for band in SUBBANDS:
    print(f"subband {band}: mean visible {mean[band].min():.3g} to {mean[band].max():.3g}, {over[band]:.3g}% of windows over {slots[band]}")
# the self-consistent resolved set, grown from none and shrunk from everything
split = json.loads((style.REPO / "reports/prior/source-count/data/errors.json").read_text())["split"]
numbers["RatesResolvedGrown"] = f"{round(split['grown'][0], -2):.0f}"
numbers["RatesResolvedShrunk"] = f"{round(split['shrunk'][0], -2):.0f}"
style.save_numbers("rates", numbers)
