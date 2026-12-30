"""Numbers of appendix/related-work.tex: this work's problem size, and how close the visible sources of a window sit."""

import numpy as np

import style

YEAR = 365.25 * 86400
SNR_VISIBLE = 7.0
F0_RANGE_MHZ, TOBS_YEARS, PATCH = (0.1, 16), 2, 16
# Delmond et al. 2026: two sources at 1 yr, close to MCMC at 0.5 uHz, broad and biased at 0.2 uHz
DELMOND_TOBS = YEAR
DELMOND_HARDEST_DF0, DELMOND_EASIEST_DF0 = 0.2e-6, 0.5e-6
WORDS = {2: "Two", 3: "Three", 4: "Four", 5: "Five"}

hardest = DELMOND_HARDEST_DF0 * DELMOND_TOBS
# visible sources span snr 7 to the catalogue's 99.99% quantile
prior_snr = np.load(style.PAPER / "data/figures/catalogue.npz")["snr"]
numbers = {
    "RelatedWorkTobs": f"{TOBS_YEARS}",
    "RelatedWorkDelmondTobs": f"{DELMOND_TOBS / YEAR:.0f}",
    "RelatedWorkPatch": f"{PATCH}",
    "RelatedWorkFzeroLow": f"{F0_RANGE_MHZ[0]}",
    "RelatedWorkFzeroHigh": f"{F0_RANGE_MHZ[1]}",
    "RelatedWorkSnrLow": f"{SNR_VISIBLE:g}",
    "RelatedWorkSnrHigh": f"{np.quantile(prior_snr, 0.9999):.0f}",
    "RelatedWorkVisibleShare": f"{100 * np.mean(prior_snr >= SNR_VISIBLE):.2f}",
    "RelatedWorkDelmondHardest": f"{hardest:.1f}",
    "RelatedWorkDelmondEasiest": f"{DELMOND_EASIEST_DF0 * DELMOND_TOBS:.1f}",
}

# the closest pair of visible inferred sources, over the windows that hold two
slots = np.load(style.PAPER / "data/figures/slots.npz")
for band, word in WORDS.items():
    f0_bins = np.sort(np.where(slots[f"snr{band}"] >= SNR_VISIBLE, slots[f"bins{band}"], np.nan), axis=1)
    gaps = np.diff(f0_bins, axis=1)
    closest = np.nanmin(gaps[np.isfinite(gaps).any(axis=1)], axis=1)
    numbers[f"RelatedWorkClosest{word}"] = f"{float(f'{np.median(closest):.2g}'):g}"
    numbers[f"RelatedWorkCloser{word}"] = f"{100 * np.mean(closest < hardest):.0f}"
    numbers[f"RelatedWorkSubBin{word}"] = f"{100 * np.mean(closest < 1):.0f}"
style.save_numbers("related-work", numbers)
