# The LisaGB prior: f₀, ḟ and A (2026-12-29, five subbands)

(log₁₀ f₀, log₁₀ ḟ, log₁₀ A) is one Gaussian fitted to the double white dwarfs of a galaxy catalogue.
A window holds every source of a 9,000,000-source galaxy that falls near it; the flow infers the loudest
S = 4 / 32 / 64 / 32 / 4 of its interior (subbands 1 to 5, edges 0.4 / 0.76 / 1.6 / 3.1 / 7.5 / 16 mHz),
ranked by SNR over the instrument and the unresolved sources, and the rest stay in the data. Every SNR quoted
here is over the instrument alone. Window centres follow one broken power law in f₀
(peak at 3.2 mHz, falling by e over 0.15 in ln f below and 0.3 above), shared linearly between neighbours over a ×1.1 overlap.

## Takeaways

| subband | S | share of windows [%] | slots at SNR ≥ 7 [%] | windows with none [%] | median SNR of a slot | mean log₁₀ A at fixed f₀, against the galaxy's [scatters] |
|---|---|---|---|---|---|---|
| 1 | 4 | 0.002 | 0.553 ± 0.001 | 97.849 ± 0.005 | 2.836 | +2.511 |
| 2 | 32 | 0.35 | 45.00 ± 0.02 | 1.75 ± 0.02 | 6.693 | +1.106 |
| 3 | 64 | 28.0 | 27.62 ± 0.02 | 0.004 ± 0.002 | 1.327 | −3.480 |
| 4 | 32 | 67.9 | 29.72 ± 0.03 | 6.55 ± 0.05 | 1.199 | −4.352 ± 0.002 |
| 5 | 4 | 3.7 | 5.77 ± 0.02 | 80.75 ± 0.06 | 0.876 | −6.828 ± 0.003 |

± is one standard error. All quoted shares of slots and windows are good to ±0.07 percentage points, the mean
offsets to ±0.003 scatters, the z stds to ±0.004, and the median SNR to ±0.001. The share
of windows is computed, not sampled.

- **Most windows are in subbands 3 and 4.** Subband 1 gets 1 window in 41,000.
- **What the flow must infer changes from subband to subband.** Subband 3 almost always holds visible sources
  (17.68 ± 0.01 per window on average). In subbands 1 and 5 most windows hold none, so the best answer there is
  the prior over the loudest sources.
- **The inferred sources are not a fair draw of the galaxy.**
  - Picking the loudest of many raises A, and ḟ with it: +1.80 / +0.80 / +0.02 / 0.00 / 0.00 scatters.
  - In subbands 3 to 5 there are too few loud sources, so faint ones fill the remaining slots: 63.7%, 68.2%
    and 94.2% of all slots have A below the amplitude unit, about SNR 1.
- **Ranking by SNR picks poles.** |sin ι| > 0.75 for 73.7 / 48.8 / 25.4 / 25.0 / 25.0% of the slots, against
  25% of the galaxy.
- **z is not a unit normal in the prior's frame.** The std of the four z± coordinates is 1.10 (1), 1.18 (2),
  0.63 (3), 0.57 (4) and 0.26 (5); the other four stay within 0.93–1.05. The 99.99% quantile of |z| is
  10.7 to 11.0 (±0.1).
- **ḟ matters in the upper subbands.** 0 / 0 / 0.0054 / 20.6 / 99.99% of the slots drift by more than a bin
  over the observation. 99.9% of full responses span at most 28 / 40 / 60 / 128 / 450 bins; R cuts their faint
  edges, and the [response-span report](../response-span/README.md) measures the SNR² that costs.

## The prior

- A maximum-likelihood fit to `wdwd_cat_lam_0p0_alpha_1p0_zerotides_MultiCGalaxy`, truncated at the
  catalogue's cut f₀ ≥ 0.1 mHz.
- Mean (−3.742, −20.574, −23.268); std (0.390, 1.368, 0.313).
  - corr(f₀, ḟ) = 0.991, corr(f₀, A) = 0.600, corr(ḟ, A) = 0.670.
- Given log₁₀ f₀:
  - log₁₀ ḟ has slope 3.481 per dex and residual std 0.180;
  - log₁₀ A has slope 0.481 and residual std 0.250;
  - the two residuals correlate at r = 0.720.
- 17.9 / 6.35 / 0.91 / 0.10 / 0.0022% of the galaxy lies in subbands 1 to 5.
- `physics.SOURCE_MEAN` and `SOURCE_COVARIANCE` hold the fit.

## What the page shows

[f0-fdot-amplitude.html](f0-fdot-amplitude.html), hand-written JS with a subband picker (hash state
`#band=band3`). The nav links the other prior pages. Hovers and tiles carry the standard errors.

- **The sources the flow infers, against the galaxy:** a corner of the three log parameters, as densities
  outlined at 1σ and 2σ. Dashed: galaxy sources at the same f₀. The visible sources are dots.
- **How many of the inferred sources do the data see?** Against the window centre; good to ±8.1 percentage
  points per bin (the worst is a sparse bin of subband 3).
- **What the flow is given:** z = (x − μ) / σ of each chart coordinate in the prior's frame
  (`chart.prior_moments`), against N(0, 1).
- **What ranking by SNR selects:** the SNR of each slot and sin ι.
- **What this means:** the takeaways, computed from the data.

## Method

- [`draw_f0_fdot_amplitude.py`](scripts/draw_f0_fdot_amplitude.py) draws windows with `window_quantile` at
  stratified quantiles, then `sample_scene`, which draws the galaxy around the window and returns its loudest
  S. Counts and sums are accumulated on the GPU: 3,670,016 / 360,448 / 114,688 / 114,688 / 303,104 windows in
  subbands 1 to 5.
- The standard errors are batch means over 32 independent groups of windows. Quantiles are read from fine
  histograms (0.005 dex for SNR).
- The slot SNR quantiles are good to ±4.3% (medians to ±2.7%). The noisiest are in subband 4, where a slot is
  loud in some windows and faint in the rest, so a quantile can fall between the two modes.
- As a check, 8192 independent windows per subband (`jr.split(jr.key(0), 8192)`, saved source by source)
  agree with the stratified ones: the slot quantiles differ by at most 3.5 standard errors, every other
  statistic by at most 3.5.
- The galaxy's contours integrate the fitted Gaussian over (ḟ, A) at the f₀ of the inferred sources.
- The sky average C(f₀) = ⟨ρ²⟩ at A = `amplitude_unit`(f₀), for the paper's noise and chart appendices, uses
  65,536 orientations, the same at each of 32 log-spaced f₀, each source alone and monochromatic in the window
  centred on it, under an isotropic and the galactic sky. Its low-f₀ value is 3.205 ± 0.008 (isotropic) and
  3.378 ± 0.008 (galactic); it rises to 1.261 and 1.258 times that (±0.0001) at 16 mHz.
- The draws ran in job 4127180 on one GTX 1080 Ti, 12 min, at `f54696c` plus the SNR over the instrument alone.

## How to rebuild

From the repo root:

```bash
# redraw and rebuild (one GTX 1080 Ti, about 10 min)
sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/prior/f0-fdot-amplitude/scripts/f0-fdot-amplitude.sbatch
# rebuild the page only (login node is fine)
uv run --frozen python reports/prior/f0-fdot-amplitude/scripts/build_page.py
```

## Data

`data/` (gitignored):

- `band1.npz` to `band5.npz`: 8192 windows per subband, per slot the parameters, SNR, z, drift, span and
  window centre;
- `band1-counts.npz` to `band5-counts.npz`: the histograms and sums of the stratified windows, per batch, and a
  sample of visible sources;
- `f0-fdot-amplitude.json`: the prior, its curves, the subbands, every quoted statistic with its standard
  error, each subband's share of the windows, and the sky average C(f₀);
- `narrow*.npz` and `full*.npz`: draws of the two retired bands, which some paper scripts still read.
