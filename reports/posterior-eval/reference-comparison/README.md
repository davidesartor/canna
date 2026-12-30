# Reference comparison: how close the flow gets to joint MCMC

Six trained flows, one per band and number of sources S, against joint MCMC on the same 128 simulated windows each.
Open [`reference-comparison.html`](reference-comparison.html); it is standalone and works from `file://`.

## Takeaways

- **Two sources, narrow band: the flow matches MCMC.** Every parameter is within 1.00-1.17x of the MCMC width at SNR 7-40.
- **The full band is far too wide for loud sources.** At SNR >= 40 the median f0 width is 6.6x MCMC's at S = 4, 11x at S = 8
  and 24x at S = 16.
- **That failure sits above 10 mHz.** There the share of loud sources found (f0 narrower than one bin) falls from 63% at S = 4
  to 6% at S = 16; below 10 mHz it stays at 82-97%. The flow narrows its data-only frame 14-17x below 10 mHz and only 2-4x above.
- **In the narrow band, overlap is what costs precision.** With S = 8, f0 is 3.3x too wide when the nearest source is within
  3 bins and 1.3x beyond 10.
- **Coverage does not show any of this.** Pooled 68% coverage is 0.67-0.68 for all six models.

## What the page shows

1. **How much wider than MCMC is the flow?** Width ratio against S, one line per SNR range, for any of six parameters.
2. **Does the flow pin down each source?** Share of sources found, and share of f0 draws far from the MCMC median.
3. **Where does the full band fail?** Frame and flow f0 widths below and above 10 mHz.
4. **What makes the narrow band harder?** f0 width ratio against the distance to the nearest source.
5. **Would a calibration check have caught this?** 68% coverage against the f0 width ratio.

A table at the bottom has every number.

## Definitions

- **Width**: 1.4826 MAD of the draws, sources matched to the truth and (psi, phi0) folded. Ratios are flow over joint MCMC,
  median over the sources in an SNR range.
- **Found**: f0 width below one frequency bin.
- **Draws in the wrong place**: f0 draws at SNR >= 15 farther from the MCMC median than max(0.5 bin, 5 MCMC widths).
- **Coverage**: share of true coordinates inside the central 68%, pooled over the eight coordinates.
- **Frame**: the Gaussian per source that the network reads from the data once, before the flow runs. The narrowing is a
  median per source, so it is not exactly the ratio of the two median widths.

## Caveats

- Full band, S = 16: its MCMC reference is probably too narrow at SNR 7-20, so the ratios there are upper bounds.
- Full band, S = 4 was finished with a Student-t loss, so its difference from S = 8 is not only the source count.
- One training seed per model. The narrow band has only 1, 5 and 12 sources at SNR >= 40 (S = 2, 4, 8).
- Below SNR 7 is left out: those sources are barely constrained, and the references for narrow S = 8 and full S = 16 are not
  reliable there.

## Source and rebuild

`scripts/build_page.py` (stdlib only) reads `paper/numbers/results.tex`, the generated numbers of the paper's results
appendix, and fails if one is missing. Re-run it when that file changes; the numbers in this README are copied from it:

```bash
uv run --frozen --no-sync python reports/posterior-eval/reference-comparison/scripts/build_page.py
```

These are summary numbers, so the page has no per-source points or corner plots. Those need the draws and chains of the
`261103-*` runs.

## The mock records

`data/mock-*.json` are not on the page. They hold known-answer flows from [mock-flows](../mock-flows/) compared with the
narrow-band chains, and `paper/scripts/numbers_evaluation.py` reads them. They show the width comparison works: a flow
built 3x too wide reads 2.7-3.1x, one built at half width 0.46-0.52x, and the near-exact Gaussian 0.91-1.03x.
`data/dusty-otter-narrow-XS-32.json` is an early pipeline test and says nothing about the method.

All of them predate f0-sorted sources and the joint-only reference (per-source chains, windows 2, 5, 7, 9).
`scripts/reference_probe.py` (with `record.py`) writes such records and `scripts/reference.sbatch` runs it. The narrow-band
problem has changed since, so a rebuild needs mocks and chains made for the current one.
