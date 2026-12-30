"""The numbers of the five subbands: R and what it loses (reports/prior/response-span), the sources of a window
(reports/prior/source-count) and the slots they fill (scripts/draw_figure_data.py slots)."""

import json
import math
import sys

import numpy as np

import style

sys.path.insert(0, str(style.REPO / "reports/prior/source-count/scripts"))
import rates

from canna.lisa.config import Config
from canna.lisa.problem import F0_BAND, OVERLAP, SUBBANDS, WINDOW_RESPONSES
from canna.lisa.simulator import LOUD_PER_SLOT, N_GALAXIES

SPAN = style.REPO / "reports/prior/response-span/data"
WORDS = ("One", "Two", "Three", "Four", "Five")
SLOTS, VISIBLE_SNR = Config().n_sources, rates.VISIBLE_SNR
PATCH = 16


def two_figures(x: float) -> str:
    """x to two significant figures, without an exponent; 0 below 0.01."""
    if x < 0.01:
        return "0"
    digits = 1 - math.floor(math.log10(x))
    return f"{round(x, digits):.{max(0, digits)}f}"


cut = json.loads((SPAN / "cut-snr.json").read_text())
span = np.load(SPAN / "response-span.npz")
drawn = np.load(style.PAPER / "data/figures/slots.npz")
catalogue = span["f0_weight"] / span["f0_weight"].sum()
at_99 = cut["quantiles"].index(0.99)

shares = np.ones(rates.F0_BINS), rates.reaching(VISIBLE_SNR)

numbers = {
    "BandVisibleSnr": f"{VISIBLE_SNR:g}",
    "BandSlotsMin": f"{min(SLOTS.values())}",
    "BandSlotsMax": f"{max(SLOTS.values())}",
    "BandKeepPercent": f"{100 * (1 - cut['lost']):g}",
    "BandLostPercent": f"{100 * cut['lost']:g}",
    "BandSharePercent": f"{100 * cut['share']:g}",
    "BandWindowResponses": f"{WINDOW_RESPONSES}",
    "BandLoudPerSlot": f"{LOUD_PER_SLOT}",
    "BandGalaxies": f"{N_GALAXIES}",
    "BandSlotWindows": f"{drawn['f1'].size}",
    "BandOverlapPercent": f"{100 * (OVERLAP - 1):.0f}",
    "BandOverlap": f"{OVERLAP:g}",
}

# subband 0: the sources between the catalogue's lowest f0 and the lowest subband, never simulated
zero_low, zero_high = F0_BAND[0], SUBBANDS[1][0][0]
numbers |= {
    "BandZeroLow": f"{zero_low * 1e3:g}",
    "BandZeroHigh": f"{zero_high * 1e3:g}",
    "BandZeroCatalogue": f"{100 * catalogue[(span['f0'] >= zero_low) & (span['f0'] < zero_high)].sum():.2g}",
    "BandZeroVisible": two_figures(100 * rates.below_subbands(shares[1]) / rates.below_subbands(shares[0])),
}
assert cut["visible_snr"] == VISIBLE_SNR
fitted = everything = 0.0
for word, (band, ((lo, hi), r)), row in zip(WORDS, SUBBANDS.items(), cut["subbands"]):
    assert row["band"] == band and row["response_points"] == r
    # a window infers the sources of its interior and the interiors tile the subband
    f, interior = rates.centres(band), rates.interior(band)
    mean_all, mean_visible = (rates.mean_count(f, interior, share) for share in shares)
    fitted_here = rates.subband_total(band, rates.inferred(mean_visible, SLOTS[band]))
    visible_here = rates.subband_total(band, mean_visible)
    fitted, everything = fitted + fitted_here, everything + visible_here

    snr = drawn[f"snr{band}"]
    assert snr.shape[1] == SLOTS[band]
    in_band = (span["f0"] >= lo) & (span["f0"] < hi)
    numbers |= {
        f"Band{word}Low": f"{lo * 1e3:g}",
        f"Band{word}High": f"{hi * 1e3:g}",
        f"Band{word}R": f"{r}",
        f"Band{word}Window": f"{WINDOW_RESPONSES * r}",
        f"Band{word}Slots": f"{SLOTS[band]}",
        f"Band{word}Fitted": f"{100 * fitted_here / visible_here:.0f}",
        f"Band{word}Tokens": f"{WINDOW_RESPONSES * r // PATCH}",
        f"Band{word}Lost": two_figures(100 * row["lost"][str(r)][at_99]),
        f"Band{word}LostHalf": two_figures(100 * row["lost"][str(r // 2)][at_99]),
        f"Band{word}Catalogue": f"{100 * catalogue[in_band].sum():.2g}",
        f"Band{word}Visible": f"{100 * row['visible_share']:.2g}",
        f"Band{word}Windows": f"{(hi - lo) * rates.T_OBS / interior:.0f}",
        f"Band{word}AllLo": two_figures(mean_all.min()),
        f"Band{word}AllHi": two_figures(mean_all.max()),
        f"Band{word}VisibleLo": two_figures(mean_visible.min()),
        f"Band{word}VisibleHi": two_figures(mean_visible.max()),
        f"Band{word}First": two_figures(np.median(snr[:, 0])),
        f"Band{word}Last": two_figures(np.median(snr[:, -1])),
        f"Band{word}SlotsVisible": two_figures((snr >= VISIBLE_SNR).sum(1).mean()),
        f"Band{word}Pairs": f"{100 * ((snr >= VISIBLE_SNR).sum(1) >= 2).mean():.0f}",
    }
numbers |= {
    "BandVisibleTotal": f"{round(everything, -2):.0f}",
    "BandUnslotted": f"{everything - fitted:.1g}",
}
style.save_numbers("subbands", numbers)
