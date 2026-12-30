# Source count: how many visible sources a window holds (2026-12-29, five subbands)

## Takeaways

Counts are for a window's interior (R bins of its K = 2R), with the Galaxy's 9,000,000 sources over
0.1–16 mHz. A source is visible at SNR ≥ 7 alone against the instrument's noise, and resolvable at SNR ≥ 7 over
the instrument and every source that is not itself resolvable. ± is one standard error.

- **Most of the sources visible against the instrument are not resolvable.** Sources at SNR ≥ 7 in the whole
  subbands, per Galaxy:

  | noise | subband 1 | 2 | 3 | 4 | 5 | all subbands |
  |---|---|---|---|---|---|---|
  | the instrument | 8.3 ± 0.3 | 13,282 ± 37 | 40,017 ± 29 | 8,684 ± 1 | 196.04 ± 0.01 | 62,188 ± 61 |
  | + all other sources | 0 | 10.6 ± 0.2 | 1,050 ± 2 | 3,358 ± 3 | 192.9 ± 0.2 | 4,612 ± 3 |
  | + other sources, resolved ones excluded | 0 | 10.8 ± 0.2 | 3,366 ± 8 | 8,540 ± 2 | 196.04 ± 0.01 | 12,113 ± 9 |

  The loss is below about 3 mHz. Above it nearly every visible source is resolvable. From one Galaxy to the next
  the resolvable total scatters by 128 (1%). The instrument row also carries a binning error in subbands 1 and 2
  (see Method).
- **Subband 1 is practically empty, and training rarely draws it.** None of the 133 drawn Galaxies has a
  resolvable source below 0.76 mHz, and the subband gets 0.002% of the training windows.
- **Training windows are mostly in subbands 3 and 4.** Their centres follow a broken power law in f₀ (peak at
  3.2 mHz, falling by e over 0.15 in ln f below and 0.3 above), so subbands 1 to 5 get 0.002%, 0.35%, 28%, 68%
  and 3.7% of them (exact).
- **The slots cover practically every resolvable source.** Over the windows each subband trains on, overlaps with
  its neighbours included:

  | subband | S | mean resolvable, over centres between the edges | median | 99% of windows hold at most | windows with more than S | resolvable sources with a slot |
  |---|---|---|---|---|---|---|
  | 1 | 4 | 0 | 0 | 0 | ~0 | – |
  | 2 | 32 | 0–0.031 | 0 | 1 | ~0 | 100% |
  | 3 | 64 | 0.063–8.72 (± 0.02) | 4 | 14 | ~0 | 100% |
  | 4 | 32 | 0.262–18.09 (± 0.02) | 8 | 24 | 0.0091 ± 0.0002% | 99.998% |
  | 5 | 4 | 0.0052–0.525 | 0 | 2 | 0.0073% | 99.965% |

  Of all training windows 0.0064 ± 0.0001% hold more resolvable sources than their S. Against the instrument
  alone it is 0.217 ± 0.001% (subband 4: 0.318 ± 0.002%). Subband 3's 64 slots are for that count, which averages up to 40.6.
- **The visible count peaks near 1.75 mHz**, with 40.6 ± 0.1 sources in subband 3's window on average, 33 to 49
  in 80% of the windows there.
- **A slot is not a resolved source.** At that peak, about 41 visible sources share the 64 bins that one response
  spans (R = 64). A shorter window needs fewer slots, but it does not separate the sources.
- **The resolved set is not unique.** Growing it from nothing gives 12,079 ± 11 per Galaxy. Dropping what fails
  from everything gives 14,613 ± 16. The page counts the grown one.
- **The waveforms agree to 2%.** Summing them resolves 12,296 ± 32 sources (24 Galaxies), 1.8% more than the
  12,079 ± 11 of the fast split, mostly in subband 3.

## The question

How many slots does a window need, as a function of its centre and its length? The sources are a Poisson
process, so the number that reach SNR t in the w bins around f is Poisson with mean

μ(f, w) = N ∫_w prior(f₀) P(SNR ≥ t | f₀) df₀.

t = 0 counts every source. One mean gives the whole distribution at a given centre and length; the
distribution over a subband's training windows is a mixture of these over its centres. The centres have density
in ln f proportional to a broken power law (`WINDOW_F0`) times the subband's ramp: 1 inside, linear across the overlap
from edge ÷ 1.1 to edge × 1.1. Each batch takes a subband as often as it holds windows.

## What the page shows

[source-count.html](source-count.html), hand-written JS (auto light/dark, hash state `#noise=…&snr=…&w=…`).
The controls set what counts as noise (the instrument, all other sources, or the unresolved ones), the SNR
threshold, and the window length: each subband's own, or one of 32…2048 bins for all. The cards are:

- **Which subband a training window comes from:** each subband's share at a centre, the density of the training
  windows by subband, and each subband's share of all windows.
- **By centre frequency:** the count's distribution along the band, with each subband's S.
- **By centre frequency and window length:** a map of the mean count, with the subbands' own lengths.
- **By subband:** the share of training windows holding more than k sources, one curve per subband.
- **The subbands at their own windows:** counts, slots and the count per drawn Galaxy (mean ± scatter).
- **What this means:** the takeaways, computed from the data.

## Method

- `scripts/draw_count.py` (`count.sbatch`, GTX 1080 Ti, 7 min) draws 8,388,608 sources, one per equal slice of
  log f₀ in each chunk, weighted back to the catalogue's f₀ marginal. Each gets its SNR at A = 1 against a
  4096-point jaxgb reference (A, E, T) and the mean of log₁₀ A given (f₀, ḟ). log₁₀ A is Gaussian given those, so
  P(SNR ≥ t) = Φ((μ_A − log₁₀(t / SNR₁)) / σ_A) is exact per source.
- `scripts/rates.py` turns the draws into counts: the f₀-weighted P(SNR ≥ t | f₀) in 96 log-f₀ bins, and a 9-point
  Simpson rule over each window. The paper's scripts (`numbers_rates.py`, `numbers_subbands.py`,
  `fig_source-count.py`) share it.
- `scripts/fixed_point.py` (`fixed_point.sbatch`, 4 array tasks of 4 cores, 8 min, 133 Galaxies) puts the other
  sources in the noise.
  - It draws the 9,000,000 sources with their SNR alone and spreads each one's power evenly over its R bins. A
    source's SNR over a set of others is its SNR alone over √(1 + their power / the instrument's), averaged over
    its response.
  - A source is resolved when it reaches the threshold over every source that is not resolved. Adding every source
    that passes converges to the smallest such set, dropping every one that fails to the largest. Both are solved
    at each of the page's thresholds.
  - The page scales P(SNR ≥ t | f₀) by the share of sources that survive in these Galaxies, per f₀ bin. The counts
    per window stay Poisson.
  - Resolved sources are subtracted perfectly, also where they overlap.
- `scripts/resolve_galaxy.py` (`resolve.sbatch`, 4 array tasks on a 1080 Ti, 8 min, 24 Galaxies) is the check with
  the waveforms summed, so with interference and line shapes.
- `scripts/build_page.py` (`build.sbatch`) writes the page and `data/errors.json`.

### Errors

The standard errors are jackknives over 16 blocks of draws and, under the two noises with other sources, over 16
groups of Galaxies. They do not include the 96 f₀ bins. Bins four times finer change the instrument-only counts as
follows, which matters in subbands 1 and 2:

| subband | total | largest mean | largest change at one centre |
|---|---|---|---|
| 1 | −11% | −7% | 16% |
| 2 | −0.9% | +0.3% | 19% |
| 3 | +0.14% | +0.9% | 1.4% |
| 4 | +0.05% | +0.11% | 0.23% |
| 5 | +0.002% | +0.009% | 0.03% |

(Changes at one centre are relative to the larger of the count and 0.1.) Counted directly in the drawn Galaxies,
without f₀ bins, the instrument's totals in subbands 1 and 2 are 7.7 ± 0.2 and 13,118 ± 11.

## How to rebuild

From the repo root:

```bash
# draw the sources (GPU, 7 min)
sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/prior/source-count/scripts/count.sbatch
# draw and split the Galaxies (CPU, 4 x 8 min)
sbatch -p cpu,cpu-preempt --account=pi_mehuber_umass_edu --qos=normal reports/prior/source-count/scripts/fixed_point.sbatch
# the waveform check (GPU, 4 x 8 min)
sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 --array=0-3 reports/prior/source-count/scripts/resolve.sbatch
# the page and data/errors.json (CPU, 1 min)
sbatch -p cpu,cpu-preempt --account=pi_mehuber_umass_edu --qos=normal reports/prior/source-count/scripts/build.sbatch
```

The draws are jobs 4096959 (sources), 4097766 (split) and 4096960 (waveforms) at `5a9abbc`; they cover the whole
band and do not depend on the window law. The page is built on `9f9ffdd`. Changing S or the window law needs the
page rebuilt only; changing R or a subband's edges needs the Galaxies redrawn too; changing the prior or the noise
needs everything.

## Data

`data/` (gitignored):

- `source-count.npz`, by `draw_count.py`: the first 4,194,304 sources' f₀, f₀ weight, SNR at A = 1 and mean of
  log₁₀ A; `snr_steps`, `reach_sum` and `weight_sum` (per block, threshold and f₀ bin, over all the draws);
  `fine_reach_sum` and `fine_weight_sum` (384 bins, at SNR 7).
- `source-count.json`: the commit, the source counts, A's conditional std, T, the band and the reference length.
- `resolved-<seed>.npz`, by `fixed_point.py`: per Galaxy, the sources reaching each threshold per log-f₀ bin
  (`instrument`, `everything`, `grown`, `shrunk`) and per subband (`subband_*`, the first column below 0.4 mHz).
- `waveform-<seed>.json`, by `resolve_galaxy.py`: the waveform check's counts per Galaxy.
- `errors.json`, by `build_page.py`: every quoted number with its standard error, the binning changes, the
  subbands' shares of the windows and the waveform check.
