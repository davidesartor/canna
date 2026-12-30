# The LisaGB prior: polarization (2026-12-29, five subbands)

The orientation of a source is (sin ι, ψ, φ₀). The flow predicts z± instead, the two circular components of its
polarization ellipse: z± = A(1 ∓ sin ι)²/4 · e^{i(φ₀ ± 2ψ)}.

## Takeaways

The sources are the inferred ones, the loudest S of each window by SNR over the instrument and the
unresolved sources. Errors are one standard error: all shares are good to
±0.04 points, median axis ratios to ±0.0005 and z± stds to ±0.0015.

| subband | sources drawn | share with abs(sin ι) > 0.75 | median axis ratio | std of the four z± coordinates (±) | 99.9% of abs(Re, Im z±) | largest |
|---|---|---|---|---|---|---|
| 1 | 7.0 M | 73.76 ± 0.02% | 0.98940 ± 0.00001 | 0.450 (0.0002) | 1.545 ± 0.001 | 2.98 |
| 2 | 10.8 M | 48.80 ± 0.01% | 0.95717 ± 0.00003 | 0.844–0.845 (0.0002) | 2.690 ± 0.001 | 4.14 |
| 3 | 5.9 M | 25.43 ± 0.02% | 0.8059 ± 0.0002 | 0.708 (0.0005) | 3.445 ± 0.002 | 5.35 |
| 4 | 3.7 M | 25.05 ± 0.02% | 0.8005 ± 0.0003 | 0.816–0.817 (0.0007) | 3.857 ± 0.002 | 5.59 |
| 5 | 1.1 M | 24.98 ± 0.04% | 0.7997 ± 0.0005 | 0.464–0.465 (0.0015) | 3.927 ± 0.006 | 5.81 |

- **Ranking by SNR favours the poles of ι in the lower subbands.** The galaxy has 25% of its sources at
  abs(sin ι) > 0.75. Subbands 4 and 5 are within 0.05 points of that. Both signs of sin ι stay equally likely
  (0.500, good to ±0.0005).
- **ψ is not exactly uniform after the ranking, φ₀ is.** Among 48 bins, ψ departs from flat by up to
  1.1 ± 0.25% in subband 1 and 1.6 ± 0.2% in subband 2; in subbands 3–5 no bin is more than 3 errors off. φ₀ is flat
  within noise everywhere.
- **The angles are singular at the poles, z± are not.** One example source per subband, at
  abs(sin ι) = 0.99999: the Fisher condition number in (ln A, sin ι, ψ, φ₀) is at least 2e15 (near the limit of
  float64), while in z it is 1.01–1.18 at any inclination and in the flow's warped coordinates at most 12.
- **Four angle choices are one signal.** (ψ + kπ/2, φ₀ + (k mod 2)π) agree to 5e-14, against 1.41 for a wrong
  step. `flow_to_physical` returns each branch 25% of the time.
- **The round trip is good to the float.** physical → flow → physical changes the signal of 99.9% of windows by
  at most 1.0e-9 in float64 (max 6e-7, in subband 5). With the flow's output rounded to float32 the max is
  2.7e-5. Rare exception: jaxgb centres a response on rint(f0 T), so rounding can move it by one bin and
  raise the mismatch well above these: 1 of 81,920 windows in this draw (float32, subband 3), with 2.2e-3.
- **The phase is taken at mid-observation.** With the other parameters held, that cuts corr(f₀, φ) from 0.87 to
  0.002–0.031 (±0.0006). With all parameters free the median correlation goes from 0.03–0.21 to −0.02 to −0.09
  (±0.006). The median σ(φ) ratio start/middle is 1.0002–1.0026 in subbands 1–3, 1.0050 ± 0.0002 in subband 4
  and 1.022 ± 0.001 in subband 5. In float32 the shift to the start would be rounded by up to 0.58 rad.

## What the page shows

[polarization.html](polarization.html), hand-written JS with a subband picker; the state lives in the URL hash
(e.g. `#band=band3`). The nav links the other prior pages.

- **Which angles do the inferred sources have?** Against the galaxy's prior.
- **How does jaxgb turn them into h₊ and h×?** The formulas and a table of every check.
- **What do the ellipses look like?** A gallery of single sources; clicking a cell loads it into the explorer.
- **Explorer:** sliders in physical, Cartesian or polar coordinates, the ellipse, z₊ and z₋, and h₊/h×.
- **What polarization does the prior give?** Axis ratio, V/I, |z₊|/|z₋|, |z±| and arg z±.
- **How do the coordinate systems compare?** Marginals, correlations and a scatter in three systems.
- **What scale do the flow coordinates have?**
- **Where are the angles singular?**
- **Which branch does flow_to_physical return?**
- **How exact is the round trip?**
- **Why reference the phase at the middle?**
- **What this means.**

## Method

[`draw_polarization.py`](scripts/draw_polarization.py), on one GTX 1080 Ti in float64 (job 4127365, 16 min, `src/`
at `7529aa6`).

- **Distributions:** about 80 s per subband of windows from `sample_window`'s law (one broken power law in f0 times the
  overlap ramps), stratified in the window quantile: 1.76 M, 338 k, 92 k, 115 k and 264 k windows in subbands 1–5.
  Each block of 2048 windows is one independent stratified replicate; errors are batch means over these
  blocks (45–857 per subband). The z± stds are over the coordinates the flow is given, before the prior's frame is taken out.
- **Check:** 16,384 independent windows per subband give the round trip, the branches, the phase reference and the
  scatter; their shares and stds agree with the stratified ones within their own errors.
- **Largest values** (last table column, round-trip max) are sample maxima, so they grow with the number drawn.
- **Fisher matrices near the poles:** one source per subband, over a grid of sin ι, unit-diagonal. These are
  examples, not distributions.
- **Phase reference:** a source whose matrix is singular in float64 (7–19 of 16,384) has no marginal correlation or
  σ(φ) and is left out.
- **Ports:** the page's Python and JS versions of the chart are checked against 12 test vectors. The page shows a
  banner if the JS check fails.

## How to rebuild

From the repo root:

```bash
# redraw and rebuild (one 1080 Ti, about 16 min); append `1024 5` (windows, seconds) for a smoke test into data/smoke/
sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/prior/polarization/scripts/polarization.sbatch
# rebuild the page only (login node is fine)
uv run --frozen python reports/prior/polarization/scripts/build_page.py
```

## Data

`data/polarization.json` (gitignored) has one entry per subband, `bands.band1` to `bands.band5`: the orientation
and z± histograms (with per-bin `se`), the three coordinate systems and their correlations, the round trip, the four
branches, the phase reference (with `se`), the Fisher rows and the test vectors. `stratified` holds the quoted
scalars, their errors and the same from the check windows; `windows` and `sources` of a band count the stratified
draws, the top-level `windows` the check windows.
