# Response span: how much SNR² each R loses (five subbands from 0.4 mHz)

A source's signal is computed on R frequency bins centred on f₀. This report measures the share of SNR² that
falls outside them, over the sources the data can see (SNR ≥ 7).

## Takeaways

| subband | f₀ [mHz] | R | SNR² lost at R | at R, blended range | at R/2 | share of the visible sources | catalogue sources that reach SNR 7 |
|---|---|---|---|---|---|---|---|
| 1 | 0.4–0.76 | 16 | 5.565 ± 0.008% | 6.821 ± 0.006% | 40.73 ± 0.01% | 0.01202 ± 0.00004% | 4.63e-4 ± 0.02e-4% |
| 2 | 0.76–1.6 | 32 | 0.988 ± 0.002% | 1.325 ± 0.002% | 25.49 ± 0.01% | 21.11 ± 0.02% | 2.289 ± 0.004% |
| 3 | 1.6–3.1 | 64 | 0.3796 ± 0.0005% | 0.3875 ± 0.0006% | 16.64 ± 0.01% | 64.55 ± 0.02% | 48.66 ± 0.05% |
| 4 | 3.1–7.5 | 128 | 0.1910 ± 0.0002% | 0.1897 ± 0.0002% | 22.99 ± 0.01% | 14.011 ± 0.007% | 95.12 ± 0.01% |
| 5 | 7.5–16 | 256 | 1.12 ± 0.01% | 0.197 ± 0.002% | 32.82 ± 0.01% | 0.3161 ± 0.0001% | 99.628 ± 0.002% |

The loss is its 99% quantile over the visible sources. The blended range is where a subband's window centres are
drawn from: 10% past each inner edge. The errors are sampling errors; float32 and the 4096-point reference add up
to 2% of a loss (of its value, not percentage points).

- **R meets the 2% target in subbands 2 to 5, and half of it never does.** The target is at most 2% of SNR²
  lost for 99% of the visible sources.
- **Subband 1 misses the target.** It would need R = 32. The loss there is the leakage of an untapered
  observation (median 3.9%), and the subband holds 0.012% of the visible sources, so R stays 16.
- **R must grow with f₀.** R = 128 meets the target over all visible sources together, but the top subband
  alone needs 256.
- **Blending does not change which R passes.** The wider ranges lose more in subbands 1 to 3 (subband 2 reaches
  1.33%, still under 2%), about the same in subband 4, and much less in subband 5, where sources from below
  7.5 mHz outnumber its own.
- **Few sources are visible at all.** 0.6872 ± 0.0008% of the catalogue reaches SNR 7.

## What the page shows

[response-span.html](response-span.html), hand-written JS with a subband picker (hash state `#band=band3`, or
all of them). Hovering gives each number with its standard error.

- **How much SNR² does each R lose?** The share of the picked subband's visible sources that lose more than x.
- **Which R does each f₀ need?** The 99% loss per f₀ bin, one line per R, and where the sources lie.
- **The five subbands:** the table above, with median, 99.9% and the smallest R.
- **What this means**, and how each quantity is measured.

## Method

- [`draw_span.py`](scripts/draw_span.py) draws single sources against the response on 4096 points, in A, E
  and T, in float32 on a GPU. ḟ, sky and orientation follow the prior; ḟ is not cut.
  - 9.3 million sources give every number here, kept as histograms of the loss. f₀ is stratified in log f₀
    with more draws inside the subbands. Below 3.1 mHz half of them favour face-on orbits and a high ḟ, where
    the visible sources are. Weights undo all of it.
  - 131,072 sources are stored one by one for the paper scripts, log f₀ uniform over 0.1–16 mHz.
- The loss counts the power below the noise too. It does not depend on A, so A is integrated out: a source
  weighs its probability of reaching SNR 7.
- [`cut_snr.py`](scripts/cut_snr.py) takes shares, quantiles and curves from the histograms. Standard errors
  are over 16 independent blocks.
- An f₀ bin with fewer than 100 effective draws is left out of the curves.

Checks, run with every redraw and saved in `data/response-span.json`:

- **float32 against float64**, 16,384 sources: single losses differ by 1% at the median at R = 128 and 2% at
  R = 256, from rounding of f₀T. The quantiles at R move by at most 1.8% of their value.
- **4096 against 16,384 reference points:** quantiles at R move by under 0.8%. Single losses at R = 1024 and
  2048 are off by 5% and 20%, so read those lines of the page as approximate.
- **Proposal against none**, 1.6 million sources: visible shares and 99% losses agree within errors in
  subbands 2 to 5. Subband 1 has too few visible draws there to test its quantile; a separate run of 7.1
  million untilted draws gave 5.56 ± 0.08% against 5.565 ± 0.008% (`data/check-band1.json`).

## How to rebuild

From the repo root:

```bash
# redraw, measure and rebuild the page (one GTX 1080 Ti, about 7 min)
sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/prior/response-span/scripts/span.sbatch
# rebuild the page only (login node is fine)
uv run --frozen python reports/prior/response-span/scripts/build_page.py
```

## Data

`data/` (gitignored, about 150 MB):

- `response-span.npz`: the stored sources, with their weights and the share each R loses.
- `span-hist.npz`: the loss histograms per block, f₀ bin and R.
- `cut-snr.json`: the summary per subband and f₀ bin, with errors.
- `response-span.json`: run settings and checks.
- `span-check.npz`: the losses of the check sources.
