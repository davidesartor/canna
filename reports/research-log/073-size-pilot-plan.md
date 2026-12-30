# F73 (2026-12-29): plan of the size pilot, XS to XL at one budget of 614M samples; wave 1 was submitted and cancelled the same day

**Status.** Wave 1 was cancelled within ten minutes of its first start, to change the window centres' distribution
first: its runs and their evaluation catalog are pinned to log-uniform centres. The batch then went
from 2048 to 1024 (below), so wave 1 has to be created again; the run names at the end hold no results.

**Questions.** Does the learning rate tuned on XS transfer to the larger sizes, how does the loss fall with model
size at a fixed budget, and how should the rate shift for a budget 8 times larger?

**Every run.** `<size>` on all five subbands, batch 1024 (64 observations x 16 draws), Muon and AdamW at the same
XS-width rate, 1 - sqrt cooldown over the last 20%, all on one commit, set when wave 1 is resubmitted, except the control in wave 2. A full run is
600,000 steps (614M samples, about 23 h on B) with 12,500 of warmup.

**Why batch 1024.** In 24 h on B it makes 615k updates on 630M samples, against 359k on 736M at 2048: 1.7 times the
updates for 14% fewer samples. Which of the two limits training is not measured. XL's peak memory falls from 34.4 to
28.8 GiB, so it may fit a 40 GB card; that needs a test.

**Scaling rules, changed 2026-12-30.** XS is the same under the old and the new rules.

| | old | new |
|---|---|---|
| Muon's rate | 1 / width | 1 / sqrt(width) |
| residual branches | no factor | 4 / blocks |

- **Width.** muP keeps the spectral norm of the update fixed. Muon's update here has a fixed RMS, so its spectral norm
  grows as sqrt(width) and the rate must fall as 1 / sqrt(width) (arXiv 2512.05620). From width 128 to 512, the
  spectral norm of one MLP matrix's learned change went from 0.096 to 0.048 under 1 / width and from 0.068 to 0.066
  under 1 / sqrt(width).
- **Depth.** The blocks' learned updates add up along the stream, and the zero-init gates don't prevent it (CompleteP,
  arXiv 2505.01618). From 4 to 16 blocks, what the blocks add to the source tokens, relative to what enters, went from
  0.057 to 0.214 without a factor and from 0.057 to 0.051 with 1 / blocks.
- Both measurements are LisaFlow after 10 steps on synthetic data.
  [AutoP](https://github.com/shikaiqiu/automatic-parameterization) gives both rules on small Muon blocks; it could not
  solve the full LisaFlow.
- **Not tested:** the final loss at a real budget. One study (arXiv 2612.32809) found that 1 / width without a depth
  factor transfers best in runs of 1,000 steps, a lead gone by 4,000.

**First, spot checks.** An XS run learns windows around one frequency: the same training with a narrow law of the
window centres (0.01 in ln f), at the budget of a full pilot run: 600,000 steps with 12,500 of warmup at the default
rate 2e-4. If XS cannot master this, the same budget on the whole band is unlikely to help. Judge it by calibration
and by posterior widths against MCMC.
- Six checks at a tenth of that budget (60,000 steps; 1.1, 2.0, 2.2, 4.8, 6.0 and 11 mHz) all failed: the truth's
  likelihood beat every draw's in 42 to 100% of the windows, where an exact posterior gives 1%.
- One source of SNR 20 to 100 per window at 6 mHz, 240,000 steps: 29%, median f0 widths 1.13 to 1.17 times the full
  Fisher's. Network and loss can do it, so several sources per window or too few steps cause the failures.
- All six again at the full budget:

  | mHz | run | job |
  |---|---|---|
  | 1.1 | 261230-fancy-crane-XS | 4210009 |
  | 2.0 | 261230-agile-valley-XS | 4210010 |
  | 2.2 | 261230-tiny-prairie-XS | 4210013 |
  | 4.8 | 261230-royal-delta-XS | 4210014 |
  | 6.0 | 261230-shiny-cove-XS | 4209759 |
  | 11 | 261230-mighty-eclipse-XS | 4210015 |

| wave | runs | rate (1e-4) | A100 time |
|---|---|---|---|
| 1a | XS x 5, full length | 0.5, 1, 2, 4, 8 | 30 h |
| 1b | XS x 5, 1/8 length: 75,000 steps, 1,560 of warmup, weight decay 0.283 | 1, 2, 4, 8, 16 | 4 h |
| 2 | XS second seed, S, B | best of 1a | 43 h |
| 2 | B control on the old rules, from commit `d42d2a6` | best of 1a | 24 h |
| 3 | L, XL | best of 1a, under the rules wave 2 supports | 190 h |

Times are the steps alone, from [step-time-memory](../benchmarks/step-time-memory/). XL needs an 80 GB card
unless the 40 GB test passes.

**How each wave is read.**
- **Best rate:** the lowest final frame + flow loss on the fixed evaluation catalog. If it sits at an end of the
  grid, extend the grid before wave 2. The second seed says which differences between rates are noise.
- **1b against 1a:** Complete(d)P (arXiv 2512.22382, a preprint) divides the rate and the weight decay by sqrt(k) for
  k times the steps, so the best rate should be sqrt(8) = 2.8 times higher in 1b than in 1a. The grids are a factor
  of 2 apart, so this tells a shift from no shift, not its exact size.
- **B control:** the same run from commit `d42d2a6`, the network just before the fix. It tests both changes
  at once, so it cannot say which one matters. At B, Muon's rate differs by sqrt(2) and the branches by 2; at XL by 2 and 4. B decides
  before L and XL start.

**After it.** The same at 8 times the budget if the pilot looks sound. At these speeds that is 8 days for B, 21 for
L and 42 for XL on one card, so L and XL need several cards or a smaller budget.

**Cancelled wave 1 runs** (`outputs/runs/`).

| wave | rate (1e-4) | run | job |
|---|---|---|---|
| 1a | 0.5 | 261229-gentle-cactus-core-XS | 4095901 |
| 1a | 1 | 261229-dreamy-finch-core-XS | 4095902 |
| 1a | 2 | 261229-shiny-heron-core-XS | 4095903 |
| 1a | 4 | 261229-mighty-walrus-core-XS | 4095904 |
| 1a | 8 | 261229-breezy-ember-core-XS | 4095905 |
| 1b | 1 | 261229-airy-river-core-XS | 4095906 |
| 1b | 2 | 261229-ruby-koala-core-XS | 4095907 |
| 1b | 4 | 261229-mossy-coral-core-XS | 4095908 |
| 1b | 8 | 261229-mossy-delta-core-XS | 4095909 |
| 1b | 16 | 261229-witty-moth-core-XS | 4095910 |
