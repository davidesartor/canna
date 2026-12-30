# Data tokens: what the data stream sees (2026-12-29, five subbands)

## Takeaways

A window is 2R bins, cut into tokens of 16 bins. Sources are drawn with f₀ in the middle R bins, which leaves a
guard of R/2 bins on each side. Window centres follow one broken power law in f₀ (peak at 3.2 mHz, falling by e over
0.15 in ln f below and 0.3 above), split between neighbouring subbands over ×1.1 on each side of their edge. Each window infers its loudest 4 / 32 / 64 / 32 / 4
sources in subbands 1 to 5, ranked by SNR over the instrument and the unresolved sources. The statistics are over 6.6 / 5.8 / 3.9 / 2.2 /
1.0 million inferred sources in subbands 1 to 5. Ranges are 5–95% over sources.

All quoted shares have a standard error of at most 0.1 percentage points, |cos β| and the width ratios of at most
0.001, and median widths of at most 0.1 bins (batch means over 20 blocks of windows).

| subband | window [tokens] | guard per side [tokens] | tokens for 99% of SNR² | 99.9th percentile | 99% width, median [bins] | SNR² in the source's own token, median |
|---|---|---|---|---|---|---|
| 1 | 2 | 0.5 | 2 (1–2) | 2 | 16 | 85.4% |
| 2 | 4 | 1 | 3 (2–3) | 3 | 28 | 71.4% |
| 3 | 8 | 2 | 4 (3–4) | 5 | 43 | 48.4% |
| 4 | 16 | 4 | 4 (3–6) | 8 | 55 | 37.0% |
| 5 | 32 | 8 | 8 (6–13) | 17 | 117 | 16.1% |

- **A source spreads over more tokens as f₀ grows.** The token at f₀ holds less than half of the SNR² for
  4.3 / 3.8 / 59.8 / 96.4 / >99.9% of the sources in subbands 1 to 5.
- **Guard tokens carry real signal.** More than 1% of a source's SNR² falls in the guard for
  89.2 / 74.4 / 59.5 / 41.4 / 46.7% of the sources, and one source in a thousand has more than
  71 / 59 / 55 / 54 / 66% of it there. The guard must stay in the network's input.
- **The analytic width is an upper estimate.** The measured 99% width is a median 0.64 / 0.82 / 0.87 / 0.88 /
  0.83 of 2 × (f₀ v/c |cos β| T + ḟT² + 4 T/yr), and 0.59–0.93 at 5–95%.
- **Sky position barely matters; f₀ sets the width.** The sources lie near the ecliptic, with median
  |cos β| = 0.987–0.988, so the Doppler band is near its maximum for most of them.
- **A token has 144 features:** asinh|z| and the gated phase (Re, Im) for 16 time samples and the A, E and T
  channels.

## What the page shows

[`data-tokens.html`](data-tokens.html) is self-contained and opens from file://. A picker selects the subband
(hash state `#band=band3`).

- **How a window becomes tokens:** the window to scale, with the token grid, the guard and the median span.
- **A drawn window's tokens:** six windows per subband, data or signal only, for one channel and one feature.
  Above the heatmap, the whitened magnitude per bin, with the four loudest sources marked.
- **Tokens per source against f₀**, with the analytic span.
- **Measured against analytic width.**
- **Power concentration:** the SNR² share of the token at f₀ and of the loudest token.
- **What this means.**

The window bin by bin is in [the window viewer](../../diagnostics/window-viewer/window-viewer.html).

## Method

[`data_tokens.py`](scripts/data_tokens.py) runs the `canna.lisa` code on one GTX 1080 Ti for the five subbands
(job 4127363, the code at `7529aa6`; 14 min, of which 75 to 86 s of sampling per subband).

- **Token geometry:** read from a shape-only `LisaFlow`.
- **Windows:** centres from `window_quantile` at stratified quantiles, so they follow the law of `sample_window`.
- **Per source:** the SNR² per bin of its own response, 2|h̃|² / `window_power`. The central 99% interval of its
  cumulative sum gives the span; the guard share is what falls outside the middle R bins.
- **Statistics:** every inferred source of every window goes into histograms on the GPU. Standard errors are batch
  means over 20 independent blocks; the maxima have none.
- **Points on the page:** 1024 sources per subband, one from each of 1024 windows. Their quantiles agree with the
  histograms' within binomial error (the largest of 30 deviations is 2.3σ).
- **Analytic width:** Doppler, drift and `ANTENNA_HARMONICS` sidebands. On the page's analytic curve ḟ sits 5σ
  above the prior's mean at f₀, a plotting convention.
- **Drawn windows:** six per subband from `sample_window` and `sample_scene`, a realistic galaxy around the window
  with the loudest S inferred, through `preprocess` and `stft_tokens`.

## How to rebuild

From the repo root:

```bash
# redraw and rebuild (one 1080 Ti, about 15 min); --smoke writes data/smoke/tokens.json and its page instead
sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/architecture/data-tokens/scripts/data_tokens.sbatch
# rebuild the page only (login node is fine)
uv run --frozen python reports/architecture/data-tokens/scripts/build_page.py
```

## Data

`data/tokens.json` has one entry per subband (`bands.band1` to `bands.band5`):

- the geometry (with the `overlap` factors), the analytic `curve` and the drawn `observations`;
- `draws`, `blocks`, `summary` and `error`: the sources counted, and each statistic with its standard error;
- `dist`: span quantiles in f₀ bins and the share CDFs;
- `population`: one row per page point; `subsample_z`: their deviation from `summary`.
