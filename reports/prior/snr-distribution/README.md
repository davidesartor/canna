# SNR distribution: how loud a window's sources are (2026-12-29, five subbands)

[The page](snr-distribution.html) has sliders for the window's centre (0.4–16 mHz) and width (16–4096 bins).

## Takeaways

- **The centre sets the shape.** The median SNR of a source, alone against the instrument's noise, is 1.3 at
  1 mHz, 19 at 3.4 mHz and 43 at 10 mHz.
- **The width sets the number.** From 16 to 4096 bins the median SNR moves by at most 0.4%, while the count grows
  with the width. The loudest source gets louder, because it is picked from more.
- **At one centre the SNRs spread over less than a decade**: 80% lie between 8.1 and 45 at 3.4 mHz.
- **The other sources lower the SNRs several times over at 1 to 4 mHz, and little at 10 mHz.** With all of them as
  noise the median falls 3.8× to 0.33 at 1 mHz (extrapolated), 5.0× to 3.8 at 3.4 mHz and 1.1× to 39 at 10 mHz.

## Method

The page integrates the catalogue's f₀ density over the window, times the share of sources louder than each SNR in
96 bins of log f₀. The shares come from the [source count](../source-count/README.md) report's data.

- **Alone**: its single-source draws, with the amplitude's scatter integrated out.
- **Every other source as noise**: its 133 drawn galaxies count SNRs from 0.5 to 30. In each f₀ bin they give the
  factor by which the other sources lower an SNR. Where they hold fewer than 30 louder sources, and below SNR 0.5
  (dashed on the page), the factor is held at the nearest measured one.
- **Resolvable**: the same galaxies, with the resolvable sources taken out of the noise. Who is resolvable depends
  on the threshold, so this is a count against the threshold, not a distribution of SNRs.

The totals at SNR 7 over the subbands are 62,237 alone, 4,619 with every other source as noise and 12,113
resolvable, against 62,188, 4,612 and 12,113 in the source count report.

## Rebuild

Needs `../source-count/data/`. From the repo root (under a minute, 1 GB):

    PYTHONPATH=src JAX_PLATFORMS=cpu uv run --frozen python reports/prior/snr-distribution/scripts/build_page.py
