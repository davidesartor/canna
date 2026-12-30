# The LisaGB window viewer: the sources and noise of one window, 2026-12-29

## Takeaways

- **Sources share response bins, so the flow must separate them, not just find one.**
- **What the page draws is what canna computes.** The page's JavaScript port agrees with canna to
  4.3 × 10⁻¹⁰ on the whitened window and 9.5 × 10⁻¹⁰ on the tokens at worst, over whole windows.

## What the page shows

`window-viewer.html` is one self-contained page (about 1.9 MB, no CDN, works from `file://`),
written by the sbatch below. Every card has a question as its title. The state (band, window,
source, every picker) lives in the URL hash, and a red banner shows any script error. One source
and how each of its parameters moves the signal is the
[source viewer](../source-viewer/README.md); each page links to the other at the same source.

The side panel picks:

- the subband (1 to 5: windows of 32 / 64 / 128 / 256 / 512 bins, twice R);
- one of 32 prior windows per subband, with ‹ › and random;
- the source in that window, among the 4 / 32 / 64 / 32 / 4 inferred ones, ranked by SNR over the
  instrument and the unresolved sources. Every SNR shown is over the instrument alone.

A top row picks the channel, the token patch, the source/window view and the noise (off, or a
seeded draw with "New draw"). Tiles give the window, each source's SNR, the window's SNR against
√Σρ², the shared bins, the noise draw and the token shape.

The cards:

- **Which sources share this window, and where do they overlap?** Each source's response bins
  and the bins holding 99% of its ρ², with overlaps shaded; clicking a row picks that source.
  Below, the whitened amplitude of each source alone and of the data, against the noise level.
- **How do the sources and the noise add up to the data?** One channel of the whitened window
  (`preprocess`) as strips: each source alone, their sum, the noise draw and the data.
- **How loud is each source, alone and in the data?** Each source's `source_snrs`, the window's
  `snr` against √Σρ², and each source's matched-filter SNR on the data.
- **What do the tokens of the whole window hold?** The `stft_tokens` of the data for the chosen
  patch: asinh|z| and the gated phase, one column per token.
- **Does the page's port agree with canna?** The port check's worst disagreement per quantity.
- **What this means.** The takeaways above.

## Method

[`scripts/build_window_viewer.py`](scripts/build_window_viewer.py) loads the five
subbands' problems from the `B` config. It inlines the per-subband constants, jaxgb's orbit, a
JavaScript port and each subband's bank of windows.

**The port.** It covers:

- jaxgb's `JaxGB.get_tdi` (FastGB slow response, FFT, TDI 1.5, AET);
- canna's window placement, `noise_psd`, `preprocess`, `snr`, `source_snrs` and `stft_tokens`.

**The bank.** The page's 32 windows per subband are the first 32 of `jr.split(jr.key(0), 8192)`, keyed as the
[prior reports](../../prior/README.md) draw them: `sample_window`, then `sample_scene`. So window i is draw i of
their data, with its S inferred sources in training's order, by SNR over the instrument and
the unresolved sources.

**The port check.** Before writing, the build runs the port under node and checks it against
canna on four whole bank windows per subband. It compares each window's start, its sum of the
whitened sources, its joint SNR, its per-source SNRs and its tokens at patches 4 and 16. It stops
without writing if anything exceeds its tolerance. The single-source quantities and the φ₀ and ι
checks are the source viewer's.

## How to rebuild

From the repo root, on Unity:

```bash
sbatch --partition=cpu,cpu-preempt --account=pi_mehuber_umass_edu --qos=normal --constraint=avx512 reports/diagnostics/window-viewer/scripts/window-viewer.sbatch
```

`window-viewer.sbatch` loads Unity's `nodejs` module (avx512 nodes only) and clears stray
`LISA_*` variables. `--no-check` skips the port check, and `--out page.html` writes the page
elsewhere.

## Data

None: the page draws its windows from the same keys as the prior reports and holds everything it
plots.
