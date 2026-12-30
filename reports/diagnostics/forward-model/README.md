# The LisaGB forward model: is the simulator right?

## Takeaways

Errors are one standard error. Maxima grow with the number of draws, so quantiles carry the tails.

- **TDI.** JaxGB's TDI-1.5 X matches Babak et al.'s equal-arm X, and the gap grows as f₀^3.0034
  (± 0.0003). Relative difference over 81,920 sources:

  | f₀ | median | 99% | 99.9% | max |
  |---|---|---|---|---|
  | ≤ 3 mHz | (1.50 ± 0.01) × 10⁻⁵ | (1.420 ± 0.005) × 10⁻⁴ | (1.504 ± 0.005) × 10⁻⁴ | 1.8 × 10⁻⁴ |
  | 9–11 mHz | (4.88 ± 0.04) × 10⁻³ | (7.49 ± 0.06) × 10⁻³ | (8.14 ± 0.08) × 10⁻³ | 8.8 × 10⁻³ |
  | all subbands | – | (8.2 ± 0.2) × 10⁻³ | (1.53 ± 0.06) × 10⁻² | 2.4 × 10⁻² |

  The powers differ by at most (0.32 ± 0.01)% at the 99.9% quantile, 0.74% at worst. "All
  subbands" counts each subband equally.
- **Units.** The sky-averaged sensitivity over Robson et al.'s curve is flat at 1/2 below 4 mHz:
  0.496153 to 0.499986 (± 0.000001), log-log slope −0.001278 (± 0.000001) over 0.2–2.1 mHz.
- **Noise.** Over 10⁶ pure-noise windows, Var Re z = 0.50001 ± 0.00002 and E|z|² = 1.00004 ±
  0.00002. ⟨n|n⟩ against χ²(2048) gives KS p = 0.12, Re z against N(0, 1/2) p = 0.16. The largest
  deviation is a correlation of adjacent bins of (1.4 ± 0.4) × 10⁻⁴, 3.2 standard errors among
  some twenty statistics; an independent seed gives (−0.5 ± 0.4) × 10⁻⁴.
- **Response truncation.** `response_points` keeps each source's SNR (to 1.4 × 10⁻⁴ at worst)
  but not its spectrum's shape, most coarsely in the low subbands.

  | subband (R) | error, median | error, 99% | residual SNR, median | residual SNR > 1 |
  |---|---|---|---|---|
  | 1 (16) | 28.78 ± 0.02% | 38.00 ± 0.04% | 0.889 ± 0.002 | 38.0 ± 0.2% |
  | 2 (32) | 10.63 ± 0.02% | 18.30 ± 0.05% | 0.689 ± 0.004 | 24.1 ± 0.2% |
  | 3 (64) | 6.18 ± 0.01% | 11.97 ± 0.02% | 0.143 ± 0.005 | 12.1 ± 0.1% |
  | 4 (128) | 4.241 ± 0.009% | 8.40 ± 0.02% | 0.0416 ± 0.0004 | 9.2 ± 0.1% |
  | 5 (256) | 2.979 ± 0.007% | 6.12 ± 0.07% | 0.0215 ± 0.0001 | 3.85 ± 0.06% |

  The median error falls roughly as R^−0.55 to R^−0.61. Training, injections and the MCMC
  reference share this response, so it bounds realism, not the flow-vs-MCMC comparison.

## What the page shows

[`forward-model.html`](forward-model.html) is one self-contained page (no CDN, works from
`file://`). Every card has a question as its title; the subband picker lives in the URL hash, and
a red banner shows any script error.

- **Does jaxgb's TDI match the standard equal-arm X?** The relative difference and power ratio
  per source against f₀, with binned quantiles and a table of tail quantiles.
- **Are the sensitivity's units right?** The sky-averaged sensitivity over Robson's curve, per
  frequency.
- **What does truncating the response cost?** Per subband, each source's error against its bin
  offset, the ladder in R, and a table over all subbands.
- **Is the noise the Gaussian the likelihood assumes?** The noise generator's moments,
  cross-correlations, PSD tilt and KS tests.
- **What this means.** The takeaways above, computed from the same data.

## Method

- [`scripts/forward_model.py`](scripts/forward_model.py) records three checks:
  - **TDI.** jaxgb's X against Babak et al. 2021 eq. 14, built from the same link envelopes, for
    the 4 loudest sources of 4,096 windows per subband. Errors are batch means over 32 blocks of
    windows.
  - **Sky average.** 65,536 scrambled-Sobol sky directions at 16 frequencies, ψ averaged exactly,
    over Robson et al. 2019 eq. 13. Errors are the scatter of 16 independent scrambles.
  - **Noise generator.** 10⁶ pure-noise windows of 512 bins. Errors are batch means over 100 blocks.
- [`scripts/response_points.py`](scripts/response_points.py) draws 131,072 prior sources per
  subband, in windows from `sample_window`, and compares the subband's R-bin response with a
  16,384-point one. The first 8,192 repeat that on a ladder R = 2⁴ … 2¹³. Errors are batch means
  over 32 blocks.
- [`scripts/build_forward_model.py`](scripts/build_forward_model.py) needs only numpy: it
  summarizes `data/` into the page.

## How to rebuild

From the repo root, on Unity. The records are GPU jobs, the page is not:

```bash
# forward-model.json, tdi.npz, sky.npz (about 3 min)
sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/diagnostics/forward-model/scripts/forward-model.sbatch
# response-points.{json,npz} (about 9 min)
sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/diagnostics/forward-model/scripts/response-points.sbatch
uv run --frozen python reports/diagnostics/forward-model/scripts/build_forward_model.py
```

`smoke` as the first argument of either sbatch cuts the counts and writes to `data/smoke/`.

## Data

Both records were written at commit `9f9ffdd` with `src/` clean, on a GTX 1080 Ti (jobs 4098361
and 4098362).

| file | written by | holds |
|---|---|---|
| `data/forward-model.json` | `forward_model.py` | the TDI, sky-average and noise-generator numbers with their standard errors, the commit, seeds and counts |
| `data/tdi.npz` | `forward_model.py` | a subsample of per-source f₀, TDI relative difference and power ratio; binned quantiles over all sources |
| `data/sky.npz` | `forward_model.py` | the sky-averaged sensitivity over Robson's curve, per frequency, with errors |
| `data/response-points.json` | `response_points.py` | the truncation summary per subband (`band{b}_…`) with standard errors, the commit and seed |
| `data/response-points.npz` | `response_points.py` | 4,096 sources per subband (f₀, ḟ, bin offset, ρ, residual ρ, relative error, outside power), error quantiles against bin offset, and 256 ladder sources |
