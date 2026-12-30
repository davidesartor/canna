# Frequency RoPE: positions on the shared frequency axis (2026-12-29, five subbands)

Source and data tokens are rotated by their frequency, so attention can match a source to the bins it occupies.
The rotation encodes frequency only. A source's SNR rank is not in it.

## Takeaways

| subband | S | visible (SNR ≥ 7) | median SNR | σ(f₀) of the visible, median (5–95%) [bins] | lowest kernel value | path error at 1−t = 1e-3, median (99%) [bins] |
|---|---|---|---|---|---|---|
| 1 | 4 | 0.55% | 2.84 | 0.074 (0.054–0.082) | 0.090 | 0.0054 (0.021) |
| 2 | 32 | 45.0% | 6.69 | 0.064 (0.034–0.082) | −0.044 | 0.011 (0.041) |
| 3 | 64 | 27.6% | 1.33 | 0.053 (0.031–0.082) | −0.209 | 0.022 (0.082) |
| 4 | 32 | 29.7% | 1.20 | 0.062 (0.036–0.101) | −0.342 | 0.043 (0.16) |
| 5 | 4 | 5.8% | 0.87 | 0.067 (0.022–0.19) | −0.380 | 0.086 (0.33) |

Standard errors, over 16 independent blocks: visible shares ±0.06 points; median SNR ±0.2%; σ(f₀) medians ±0.0004
bins; σ(f₀) 5% and 95% points ±0.0005 bins, except subband 5's 95% point, ±0.002; path errors ±0.1%.

- **Attention resolves a source to about one token.** The aligned kernel, the cosine similarity of a source
  query and a data token at an offset, has a half width of 4.4 bins and a first zero at 42.9 bins. It is the same
  in every subband, because all five share the same 32 periods, 2 to 1024 bins.
- **The posteriors are far narrower.** The Fisher σ(f₀) of all 1.48 million visible sources drawn is below the
  kernel's half width, and the smallest is 0.0050 bins. The fine f₀ comes from the Fourier features, whose finest
  period is 0.0156 bins. A few visible sources are narrower than that: none in subband 1, then 0.016%, 0.009%,
  0.10% and 1.7% (±0.1 points or better).
- **With the other parameters known, f₀ would be narrower still.** In subband 5, 88.2 ± 0.2% of the visible
  conditional widths are below the finest period and 20.0 ± 0.3% below the bf16 noise (subband 4: 59.9% and
  3.6%, ±0.1 points).
- **A source's own token wins, and ties only at the token edge.** The margin over the best other token is 0.70 at
  the token centre (0.76 in subband 1) and 0 at the edge, by symmetry.
- **Many rope pairs are shorter than a token.** 11 of 32 have a period under one token and 14 under two. Two
  cannot tell data tokens apart.
- **Source positions come from the noisy point x_t, so they carry a path error.** At 1−t = 1e-3 its median
  exceeds the visible sources' median σ(f₀) only in subband 5. The targets are the loudest sources of drawn windows.
- **Position arithmetic is not a limit.** `source_bins` matches a float64 reference to 1.3e-9 bins and the cosines
  of a real forward pass match to 6e-8. bf16 adds 0.0040 bins of noise (±0.00002), because `one_way.rotate`
  rotates in bf16; that is below every marginal width drawn.

## What the page shows

[`frequency-rope.html`](frequency-rope.html) is self-contained and opens from file://, with pickers for the
subband, the kernel's scale and the type of width.

- Which position each stream's token gets.
- Where the periods sit against the scales f₀ lives on.
- What the kernel resolves and where it aliases.
- Whether a source's own token wins.
- Which pairs can tell data tokens apart.
- How finely bf16 resolves a position.
- How narrow the posteriors are, marginal or conditional.
- How far the source position is from the target along the path.
- What this means. Companion: [data tokens](../data-tokens/data-tokens.html).

## Method

[`frequency_rope.py`](scripts/frequency_rope.py) runs the `canna.lisa` code for the five subbands on one GTX 1080 Ti
(job 4127364, 13 min, `src/` at `7529aa6`).

- **Windows:** centres from `window_quantile`, so each subband follows its part of the broken power law in f₀
  (peak at 3.2 mHz, falling by e over 0.15 in ln f below and 0.3 above) with the overlap ramps. The sources are `sample_physical`'s: the S loudest of the window's
  galaxy draw, ranked by SNR over the instrument and the unresolved sources. The SNRs quoted are over the instrument alone.
- **Draws:** the widths and the path error use stratified windows: 201,728 / 62,464 / 20,480 / 21,504 / 49,152
  in subbands 1 to 5, and 21 to 207 million path draws. The dots on the page are a separate 64 windows.
- **Periods and positions:** read from the flow. The (cos, sin) of a real forward pass are captured and compared
  with the exact absolute frequency.
- **Kernel:** a query at offset 0 against a key at offset Δ, through `one_way.rotate` in float32.
- **bf16 noise:** 131,072 random q, k pairs through `rotate` in bf16, on CPU. The card only emulates bf16: under
  `jit` it keeps extra precision and gives 0.0031 bins, so the CPU value is quoted.
- **Fisher width:** `jacfwd` of each source's response, marginal or conditional on the other parameters, in float64.
  It is a local Gaussian width, a scale to compare with rather than the posterior's width.
- **Path error:** the distance between `source_bins` of the target and of the network's guess of it from
  x_t = (1 − t) z₀ + t x₁, x̂ = t x_t / (t² + (1 − t)²).

## How to rebuild

From the repo root:

```bash
# redraw and rebuild (one 1080 Ti, about 13 min); --smoke writes a small data/smoke/rope.json instead
sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/architecture/frequency-rope/scripts/frequency_rope.sbatch
# rebuild the page only (login node is fine)
uv run --frozen python reports/architecture/frequency-rope/scripts/build_page.py
```

## Data

`data/rope.json` holds the commit and device, then one entry per subband:

- the geometry and periods, the kernel and its margin, the `source_bins` and forward-pass checks;
- `bf16`: the rounding noise with standard errors, and `device_check` (CPU and GPU values);
- `fisher_stats`: visible share, median SNR, width quantiles (all and visible, and against SNR), shares below the
  kernel half width, finest period and bf16 noise, each with its standard error;
- `path`: path-error quantiles against 1−t with standard errors; `path_check`: the same from 512 plain draws;
- `fisher`: the width of each source in the 64 plotted windows.
