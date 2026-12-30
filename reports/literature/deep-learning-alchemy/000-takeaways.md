# Course takeaways for canna.lisa

What Stanford's CS 312, [Deep Learning Alchemy](https://deep-learning-alchemy.github.io/), and the
papers behind it say about our training recipe. The code is `optimizer(config)` in
[optim.py](../../../src/canna/lisa/optim.py), the defaults in
[config.py](../../../src/canna/lisa/config.py) and the block in
[one_way.py](../../../src/canna/networks/one_way.py). Two other summaries cover the recipe's own
sources: [../optimizers-schedules/000-takeaways.md](../optimizers-schedules/000-takeaways.md) and
[../network-architecture/000-takeaways.md](../network-architecture/000-takeaways.md).

| File | Covers |
|---|---|
| [001](001-hyperparameters-and-scaling-laws.md) | tuning, scaling laws, seed noise |
| [002](002-optimizers-mup-muon.md) | optimizer theory, weight decay, muP, Muon |
| [003](003-loss-landscape-and-schedules.md) | loss landscape, cooldown, averaging, edge of stability |
| [004](004-signal-propagation-and-attention.md) | residuals, norms, attention sinks, gating |
| [005](005-capacity-depth-and-width.md) | depth against width, MoE, output bottlenecks |
| [006](006-generalization-and-data.md) | repeated data, ensembles, distribution shift |
| [007](007-reinforcement-learning.md) | reinforcement learning |

## The answer in short

- **The course supports most of the recipe:** the cooldown to zero, constant lr × decay across
  width, pre-norm blocks with zero-init gates, normalised queries and keys, and our aspect ratio.
- **Two rules changed on 2026-12-30.** Muon's lr now falls as 1/√width instead of 1/width, and every
  residual branch is multiplied by 4/blocks. Both follow from the theory. The only test with our decay rule
  favours the old pair in runs of 1,000 steps, a lead gone by 4,000. Neither is tested at our run
  length; a B run against the old rules is planned.
- **Tune on XS over the full run, cooldown included.** The best lr falls as runs get longer, and an
  lr that is too high early on can look better before the cooldown and end up worse.
- **Nothing here tests flow matching or regression.** The evidence is language models and image
  classifiers. It tells us what to check, not which values to use.

## How much to trust each source

- **A, established:** ≥ 100 citations, or peer-reviewed with ≥ 30 citations/yr.
- **B, credible:** peer-reviewed at a recognised venue, or a preprint with ≥ 20 citations.
- **C, unvetted:** the rest. A C claim is written "X report ..." and never alone justifies a choice.
- **Class:** the instructors' own runs, mostly a 35M-parameter language model (8 blocks, width 512,
  AdamW, 9,375 steps) with one to three seeds. Unpublished, so we weigh it like C.

## What we use

| Piece | Our setting | Evidence | Verdict |
|---|---|---|---|
| Cooldown | 1−√ to zero over the last 20% | [Hägele+24](https://arxiv.org/abs/2405.18392) (A): beats linear, gains level off near 20%. Class: 20% comes within 0.02 of a full linear decay. | Keep. |
| No weight averaging | the raw weights after the cooldown | [Hägele+24](https://arxiv.org/abs/2405.18392) (A): averaging at constant lr helps a lot but does not reach the cooldown. Class, fresh data: it closes 73% of the gap to linear decay, and slightly hurts after a decay to zero. Class, repeated data: averaging wins. We simulate fresh data. | Keep. |
| Decay across width | lr × decay the same at every width | [Kosson+25](https://arxiv.org/abs/2510.19093) (B): this does most of the late stabilising, with AdamW. [Qiu+25](https://arxiv.org/abs/2512.05620) (B), with Muon: decay per step ∝ 1/width is best when training tokens grow with the model, constant at a fixed compute budget. | Keep: our run length is the same at every size. |
| Muon's lr across width | ∝ 1/√width, update RMS 0.2·lr | [Qiu+25](https://arxiv.org/abs/2512.05620) (B) for; [Tarlton 26](https://arxiv.org/abs/2612.32809) (C) against, in short runs. | Changed 2026-12-30 from 1/width, see below. |
| AdamW's lr across width | ∝ 1/width on weights that read the hidden width, constant on the rest | [Yang+22](https://arxiv.org/abs/2203.03466) (A), [Everett+24](https://arxiv.org/abs/2407.05872) (A) | Keep. We hold Adam's ε at 1e-8. Both warn that a fixed ε breaks the scaling once gradients get that small; we have not checked ours. |
| Depth | every residual branch × 4/blocks, no lr correction | [Dey+25](https://arxiv.org/abs/2505.01618) (A, CompleteP) for: 1/depth on the branches keeps the learned updates from adding up. [Tarlton 26](https://arxiv.org/abs/2612.32809) (C) report the lowest loss with it from 4 blocks up, by 0.004–0.013 at 32 blocks. [Wortsman+23](https://arxiv.org/abs/2309.14322) (A): lr sensitivity grows faster with depth than with width. | Changed 2026-12-30 from no factor. |
| Block | pre-norm, identity skip, zero-init shift, scale and gate | [He+16](https://arxiv.org/abs/1603.05027) (A) for the skip, [De+20](https://arxiv.org/abs/2002.10444) (B) for scales that start at zero. Class: post-norm costs 0.22 in loss. | Keep. |
| Queries and keys | RMS-normalised per head, with a learned gain | [Wortsman+23](https://arxiv.org/abs/2309.14322) (A): stops the attention logits growing at high lr. | Keep. |
| Aspect ratio | width / depth = 64 | [Kaplan+20](https://arxiv.org/abs/2001.08361) (A): loss changes by a few percent over a 40× range of shapes. Class: 16 to 256 fall on nearly one curve. | Keep. |
| Sinks | 4 tokens, read by the sources only | [Gu+25](https://arxiv.org/abs/2410.10781) (A): a sink token takes over the sink at equal loss. | Keep; not worth tuning. |

## Muon's lr across width

Both rules keep lr × decay constant and give the same lr at XS (width 256), so they only matter
once XS's lr is transferred.

| Size | Width | Muon lr with 1/√width (now) | with 1/width (before) | Ratio |
|---|---|---|---|---|
| XS | 256 | 1 | 1 | 1 |
| S | 384 | 0.82 | 0.67 | 1.2 |
| B | 512 | 0.71 | 0.50 | 1.4 |
| L | 768 | 0.58 | 0.33 | 1.7 |
| XL | 1024 | 0.50 | 0.25 | 2 |

- **For 1/√width.** [Qiu+25](https://arxiv.org/abs/2512.05620) (B) derive it: Muon's raw orthogonal
  update needs a constant lr on square matrices, and scaling it to a fixed RMS multiplies it by
  √width. They test our combination, fixed RMS with 1/width, and the best lr does not transfer. That
  test is also short, about 1,500 steps, and has no weight decay.
- **For 1/width.** [Tarlton 26](https://arxiv.org/abs/2612.32809) (C) report that it transfers best
  at 1,000 steps for widths 128–1024, with lr × decay constant as we have it. The two rules tie at
  4,000 steps, and 1/√width leads by at most 0.01 in loss at 8,000–11,000, mostly within seed noise.
  The author calls that reversal "suggestive rather than established".
- **For our runs.** We train for 240,000 steps, over 20 times longer than either test. Between
  1,000 and 4,000 steps the best lr moves towards 1/√width. Beyond that only two narrow widths were
  compared and no trend shows, so neither rule can be extrapolated to us. Constant lr × decay may
  soften the difference: once a normalised weight's norm settles, its relative step depends on that
  product and not on the lr alone.

**Choice:** 1/√width, for the derivation and because the evidence against it comes from short runs. The
B control in the [size pilot](../../research-log/073-size-pilot-plan.md) runs the old rules; it tests
the width and depth changes together.

## How to tune on XS

1. **Run each lr for the full 240,000 steps, cooldown included.**
   [Tarlton 26](https://arxiv.org/abs/2612.32809) (C) report that the best lr falls by almost half
   per doubling of the run, up to 11,000 steps. A class run that spent its first 40% at a 4× too
   high lr was ahead before the cooldown and ended 0.035 behind.
2. **Use a grid of factors of 2, then fit a parabola** in log lr through the best point and its two
   neighbours. The loss is close to quadratic there, and class runs found even a 3× grid enough. If
   the best point is at an edge, extend the grid.
3. **Remember that this also sweeps the decay.** At fixed λ, the weights forget their past over
   1/(lr·λ) steps:

   | Muon lr at XS | 0.5e-4 | 1e-4 | 2e-4 | 4e-4 | 8e-4 |
   |---|---|---|---|---|---|
   | 1/(lr·λ) with λ = 0.1, steps | 200,000 | 100,000 | 50,000 | 25,000 | 12,500 |
   | share of the run | 83% | 42% | 21% | 10% | 5% |

   The class model's defaults sit at 36%. At the lowest lr the weight norms barely settle before the
   run ends. In class runs the product mattered more than either factor.
4. **Measure the seed noise.** Repeat the best lr with a second seed and score every run on the
   same evaluation examples. In class, seeds moved the final loss by 0.003. Ours is unknown.
   With our kind of schedule (20% cooldown) the class optimum was flat over a factor of 2 in lr, and
   an lr 4× too low cost 0.028 against 0.077 for 4× too high. So if two neighbouring lrs tie within
   seed noise, take the lower one.
5. **Check the transfer at B** with the best lr of XS, once under the current rules and once under the
   old ones. Small models can rank recipes differently from large ones, so this step also guards
   against XS misleading us.

## What we leave out

- **Weight averaging and ensembles of seeds' weights.** Averaging loses to a cooldown on fresh data,
  and averaging two seeds' weights gives a useless network (loss 7.8 against 2.9). Averaging
  *predictions* of several networks does help
  ([Lakshminarayanan+17](https://arxiv.org/abs/1612.01474) (A)), at several times the cost.
- **Dropout, SAM and very large weight decay.** Their gains come from repeated data.
- **Decay ∝ lr² in the cooldown (AdamC).** [Defazio 25](https://arxiv.org/abs/2506.02285) (B) report
  2.457 against 2.461 in loss.
- **Mixture of experts, looped blocks, larger output heads.** They address costs or bottlenecks that
  we don't have.
- **Hyper-connections and attention residuals.** Gains at billions of parameters, for more code.

## Candidates after a B run works

One change each, simplest first:
- **Log the largest activations.** Pre-norm blocks can build up a few values about 10,000 times
  the median ([Sun+24](https://arxiv.org/abs/2402.17762) (B), LLaMA-2-7B), and our body runs in bf16.
  Look at the sink tokens first: a learned sink token carries such values too
  ([Gu+25](https://arxiv.org/abs/2410.10781) (A)).
- **A larger β₂ during the cooldown.** It tended to help in one study
  ([arXiv:2508.01483](https://arxiv.org/abs/2508.01483) (B)).
- **A gate on each head's attention output, computed from the token.**
  [Qiu+25b](https://arxiv.org/abs/2505.06708) (A): lower loss, fewer sinks, and stable training at a
  higher lr. Our gate depends on the conditioning only and acts after the heads are mixed; the
  variants closest to it gained little there.

## Choices resting only on C or class evidence

| Choice | Rests on | Cheapest test |
|---|---|---|
| λ = 0.1 in long runs | borrowed from language models | after the lr sweep, XS at the best lr with half and twice the decay |

## What is missing

One recording on the course's playlist, the 19th entry, is private. Four references could not be
downloaded: Hochreiter's flat-minima paper and 1991 thesis, a link labelled He 2015 on a dead page,
and a blog post on kexue.fm. Several papers were read only in part or in abstract; each file's table
says which. Citation counts are Semantic Scholar's on 2026-12-28, and some could not be checked, so
those tiers rest on the venue.

The claims in this file about our recipe were checked against the original papers and the class's own
answer sheets, not only the notes in 001–007. The "what we leave out" list was checked only for
averaging and AdamC.
