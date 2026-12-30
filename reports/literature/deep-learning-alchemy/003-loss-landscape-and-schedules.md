# Loss landscapes, river valleys, edge of stability, schedules and averaging

Sources: Stanford CS 312 "Deep Learning Alchemy" (Hashimoto, Kotha): L5
([slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf),
[video](https://www.youtube.com/watch?v=yYdwC786e1A)), L6
([slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf),
[video](https://www.youtube.com/watch?v=Om_E0KNlXrE)), quiz review QR
([video](https://www.youtube.com/watch?v=EIxxGpRHZHQ)),
[assignment A3](https://deep-learning-alchemy.github.io/assets/assignments/a3_optimization2.pdf),
[quiz answers](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)
(Quiz), [quiz solutions](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_solutions.pdf)
(Quiz sol). "L6 s12" is PDF page 12; "L6 7:00" is video time.

## Main points

- Separate runs do not average. Midpoint loss is 5.5-5.7 (shared init) or 7.6-8.2 (different seeds)
  against endpoints near 2.93. Forks of a trunk do better the later they split (Quiz sol p3-4).
- A decay to zero already removes the across-valley noise. Averaging then adds little. On a constant
  rate, EMA closed about 73% of the gap to linear decay at the middle rate, not all (Quiz sol p8-9).
- A 1-sqrt cooldown over about 20% of steps beats linear and beats cosine ending at 10% of peak.
  Cosine decayed lower catches up with it (2405.18392).
- A learning-rate (LR) mistake fixed too late is worse than never fixing it. A short LR sweep with
  no cooldown can rank runs wrongly (Quiz sol p5-7).
- Full-batch GD raises sharpness to about 2/eta and stays there. Momentum, batch size, Adam and
  RMSProp move this threshold. For full-batch Adam with beta1=0.9 it is 38/eta (2207.14484).
- Gradient norm can rise late in training because of weight decay, normalization and the schedule
  alone; instability is not needed (2506.02285, preprint).
- Sharpness numbers depend on parameterisation. Decaying norm gains as well cut final top Hessian
  eigenvalue to about 0.7x with the same loss (Quiz sol p15-16).
- Sharpness predicts generalization poorly in large and recent settings (2302.07011).

## 1. Basins: interpolation and weight averaging (L5)

The argument: if a straight line between two solutions stays low, they share a basin.
Midpoint barrier: `B = L((w1+w2)/2) - (L(w1)+L(w2))/2`, with `L` the loss and `w` the weights.
A3 calls the pair connected if `B <= 0.01` (A3 p3).

- Loss surfaces depend on architecture; skips smooth them (1712.09913) (L5 s4).
- Two small models from seeds 42 and 43 had loss 2.942 and 2.939; their 50/50 average had 7.795
  (instructors, L5 s12, 8:16).
- Fine-tunes of one pretrained model do average. WiSE-FT averages with the initial model and helps
  in and out of distribution (2109.01903). Model soups average many fine-tunes (2203.05482).
  Ensembling is slightly better in distribution, soups slightly better out of it (L5 s14-21).
- An ensemble almost always helps and says nothing about a shared basin (L5 14:22).
- Permuting units to align two networks (Git Re-Basin, OT fusion) has mixed evidence. Feature
  matching still stays below ensembling (L5 s25-26, 20:30-22:02).
- Monotonic loss along the init-to-final line holds for SGD but often fails for Adam (Lucas et al.
  2021, figure on L5 s27).
- Minimal one-hidden-layer MLP: test error barrier 0.06% with low-LR Adam, 2.86% with high-LR Adam,
  0.23% with high LR plus warmup; SGD stays near 0 (2312.09832 Table 2, on Quiz p5).
- After an early chaotic phase, forks of one trunk average well (2010.15110; L5 22:32-23:34).
- When it fails: independent initialisations; and curved low-loss paths exist even when the straight
  line is bad (1802.10026).

## 2. River valleys, decay and averaging (L5)

The argument: the loss looks like a narrow valley with a slowly falling floor (the river). At a high
LR the iterate bounces between the walls while moving downstream. Lowering the LR drops it to the
floor (L5 s43-45; 2410.05192).

- At constant LR, noise leaves a steady-state risk. Two classical fixes: shrink the step, or average
  the iterates (Polyak) (L5 s40-41, 39:06-40:38). Noisy quadratic, per direction with curvature `h`,
  LR `a`, noise `c`, batch `B`: `E l(t) = (1-ah)^(2t) E l(0) + (1-(1-ah)^(2t)) a c / (2B(2-ah))`.
  The second term is the floor, about proportional to `a/B` (L5 s40).
- Cosine of successive updates is near -1 for GD and near 0 for SGD (1802.08770; L5 40:38-42:11).
- Warmup-stable-decay (WSD): the loss stays high in the stable phase and drops at cooldown. A noisy
  quadratic model predicts the same. The lecture says both views are compatible (L5 s44, 43:42).
- EMA of weights estimates the performance "on the river" (L5 s46). But WiSE-FT interpolation with
  the init beats EMA, so basin and river views are not the same (L5 s47, 46:21-47:52).
- Several horizons: share the stable phase and branch several cooldowns (MiniCPM, 2404.06395). The
  best peak LR depends on the horizon. Horizon-free options: decaying peak (1/sqrt step), cyclic,
  Polyak averaging (L5 s48-51). In the figure on L5 s50, the horizon-free WSqD schedule ends a
  little below WSD at all four horizons.
- Second-order context: Newton or Gauss-Newton preconditioning helps on noisy quadratics (L5
  s33-37). Full Gauss-Newton is reported far faster than SOAP (2510.09378); the lecturer doubts the
  size of that gain (L5 37:30).
- Critical points: in high dimension most are saddles, and noisy GD escapes strict saddles. The
  lecture's advice is not to worry about them (L5 s56-64).

## 3. Cooldown length and shape, and why decay helps (papers the lectures lean on)

1-sqrt cooldown from 2405.18392, with `eta` the constant LR, `n` the step, `N` total steps and `N_d`
cooldown steps: `eta_n = eta * (1 - sqrt((n - (N - N_d)) / N_d))`.

- 1-sqrt beats linear, more so for longer runs. Cooldown beats cosine (floor 10% of peak) with
  10-20% of steps; gains level off near 20% and stop when cooldown is most of the run (2405.18392,
  124M-210M models). Lowering the cosine floor matches 1-sqrt, but annealing to zero hurt some
  downstream benchmarks, so peak and final LR should be set separately.
- On their 20B-token run, a 5% 1-sqrt cooldown nearly matched cosine. So length may be set partly by
  absolute steps (2405.18392). The best peak LR with cooldown was about half that for cosine.
- Cooldown-only study (210M params): shapes trade bias against variance over data orders. "sqrt" and
  "lowered linear 0.7" (LR drops to 0.7x at once, then linearly) were the best. AdamW settings
  matter about as much as shape. Larger beta2 than the base 0.95 during cooldown tended to help,
  with surprisingly large values best (the figure marks 0.999995) (2508.01483).
- Convex theory: constant plus cooldown removes a log T term from the constant-LR bound, and the
  gain comes during cooldown. When the horizon grows, lower the base LR. The bound gives ratios
  0.525 for 2x and 0.375 for 4x the horizon at 20% cooldown (simulated, not fitted to LLM runs);
  using the theory improved 124M and 210M runs (2501.18965). In its simplified bound with a fully
  tuned base rate, the best cooldown fraction is 1, i.e. linear decay.
- A quadratic Taylor model predicts 5-10% windows of LLM training after the early phase. As cosine
  decay lowers the LR, runs leave the edge of stability and curvature grows again (2607.21716).

## 4. Edge of stability (L6, first part)

On a quadratic `(1/2) S x^2`, GD diverges if the sharpness `S > 2/eta` (L6 s4-5). `S` is the top
Hessian eigenvalue and `eta` the LR.

- Full-batch GD: sharpness rises (progressive sharpening), crosses 2/eta, the iterate oscillates
  along the top eigenvector, sharpness falls back. It then hovers near 2/eta while loss still falls,
  non-monotonically (2103.00065; L6 s6-12, 3:37-7:43).
- Self-stabilization: a third-order term makes oscillation of size `x` act as gradient descent on
  the sharpness with effective step `(1/2) eta x^2` (2209.15594; L6 s14-15, 8:43-10:48).
- Central flow (2410.24206; L6 s17-28): `dw/dt = -eta [grad L + (1/2) sigma^2(t) grad S]`. `sigma^2`
  is the oscillation variance, chosen so that `dS/dt = 0`, which gives `sigma^2 = 2 <-grad L, grad
  S> / |grad S|^2` (L6 s22). It predicts the time-averaged loss and sharpness, where plain gradient
  flow is wrong. Adding the oscillation back recovers loss and gradient norm (L6 24:49-25:19).
- Lower LR shrinks the oscillation but raises 2/eta, so sharpness grows further. The cause of
  progressive sharpening is unknown (L6 26:57-29:33). Empirically, under gradient flow it is
  stronger in narrower and deeper networks and on larger datasets (2103.00065 App. D; Quiz p31).
- When it fails: cross-entropy (sharpness drops late), stochastic training, AdamW and other
  optimizers, very high LR (L6 s56, 55:37-56:39; 2103.00065). Central flows cover deterministic
  training only.

### Momentum and batch size

- Full batch with momentum `beta`: threshold `2(1+beta)/eta` (L6 s30-31; 2103.00065).
- Small batch: the lecture argues gradients are near independent, momentum adds noise, and the
  threshold becomes `2(1-beta)/eta` (L6 s32-33, 33:42-36:23). SGD with momentum shows plateaus at
  `2(1-beta)/eta` (small batch) and `2(1+beta)/eta` (large batch) on 8k-image CIFAR tasks with MSE
  (2604.14108).
- Note: slide 32 writes the accumulated variance as `Var(g)/(1-beta)`. Independent terms with
  weights `beta^k` would give `Var(g)/(1-beta^2)`.
- In a 150M transformer, small batches trained near a stochastic stability edge (within a factor of
  2), large batches near the deterministic one (2607.21716).

### RMSProp and Adam: the role of beta2

- Scalar RMSProp: step `eta/sqrt(nu)`, `nu` an EMA (rate beta2) of squared gradient norm. It
  oscillates when `S > 2 sqrt(nu)/eta`, so effective sharpness `eta S / sqrt(nu)` settles at 2
  (L6 s34-39, 36:23-42:41).
- Two ways to restore stability: `S` falls, or `nu` grows. High beta2 makes `nu` slow, so more of
  the work is real sharpness reduction, ending lower in both (L6 40:35-42:10).
- Adaptivity means tracking `2/S`. Implicit sharpness reduction is part of why it is fast: removing
  it slows the loss. Larger `eta` means more sharpness regularisation (L6 s40-46, 42:41-49:27).
- Full RMSProp: preconditioner `diag(sqrt(nu)/eta)`, effective Hessian held at 2 (L6 s47-54).
- Full-batch Adam: top eigenvalue of the preconditioned Hessian sits at
  `(2+2 beta1)/((1-beta1) eta) = 38/eta` at beta1=0.9. Raw sharpness can keep rising. Small `eta` or
  small beta2 lets Adam enter sharper regions (2207.14484).

## 5. Sharpness, generalization and SAM (L6, second part)

- Older view: large batches find sharp minima that generalize worse (1609.04836). Objection:
  rescaling can make an equivalent minimum arbitrarily sharp (1703.04933).
- Large measure study, 2187 models: the best sharpness-based measure scored 0.516, path-norm over
  margin 0.305, cross-entropy 0.147, parameter count -0.15 (1912.02178; L6 s59-61).
- Later tests on transformers and large tasks find weak, often negative correlation (2302.07011).
  Rank correlation of adaptive sharpness with test error on L6 s62: 0.30 and 0.18 for ResNet-18
  (clean, corrupted), -0.20 and -0.23 for ViTs.
- SAM (min over weights of the worst loss in a small ball) improves generalization, more under label
  noise, and more with a smaller sharpness batch `m` (2010.01412; L6 s64-67). At batch size 1 it
  reduces average-case sharpness, not worst-case (2211.05729). WRN-28-10, basic augmentation, test
  error SAM vs SGD: 2.7 vs 3.5% on CIFAR-10, 16.5 vs 18.8% on CIFAR-100 (L6 s66).
- Flatter pretraining (SAM, larger LR, shorter decay): slightly worse pretrain loss, less forgetting
  after fine-tuning or quantization (2605.02105; L6 s68, 66:22-68:26). On OLMo, SAM cut forgetting
  by about 22-35% on three post-training sets, 40% after 4-bit quantization, 0% on MusicPile.

## 6. Why gradients grow at the end of training

This topic is from papers and quizzes more than the lectures. For a normalized layer with weight
`x`, gradient `g`, weight decay `lambda` and LR `gamma_t`, the balance of decay and gradient growth
gives `|g|/|x| = sqrt(2 lambda / gamma_t)` in steady state (2506.02285).

- Lowering `gamma_t` raises the ratio. The actual ratio lags: burn-in, steady state, then a tail
  blow-up. In a 120M LLM run the gradient norm more than doubled. The authors say 10B tokens is too
  short to show it; their test run has 200B.
- AdamW obeys a preconditioner-weighted form of the law; Adam with L2 does not.
- SGD with momentum uses effective rate `gamma/(1-beta)`.
- The proposed fix scales the decay by the schedule too (AdamC: `gamma_t^2/gamma_max * lambda` on
  normalized layers). The rise is "largely" removed. The measured gains are small: LLM loss 2.457
  vs 2.461 (one run each shown); ImageNet accuracy 77.07 vs 76.95 (+-0.1-0.14, 5 seeds), where a
  slower upward drift of the gradient norm remains.
- Related: weight decay drives each neuron to a "rotational equilibrium" that sets its effective
  rate (2305.17212; Quiz p11). The course's norm transient has timescale `1/(eta * wd)`.

## Quiz and assignment results

All are the instructors' class-scale runs. Default: 8 layers, width 512, about 35M params, 9,375
updates on fresh tokens, AdamW (0.9, 0.95), linear decay, 1% warmup, peak LR 0.003, batch 64,
weight decay 0.1 (not on embeddings or norm gains), clip 1.0. Seed noise is about 0.003.

| Question | Measured answer | Wrong intuition |
|---|---|---|
| Q1a constant LR 0.01 vs 0.003: average two forks | Ensemble beats the best fork by 0.08-0.10 everywhere. Grid cells where the average wins by >=0.01 fall from 19 to 17 (Quiz sol p3) | Higher LR does not widen the connected region |
| Q1b fork at update x | Average minus best end: +2.6/+2.8 at x=0, +0.9 at 100, +0.36 at 250, +0.057 at 1000, -0.004 at 4000 (p3-4) | Shared init does not keep runs in one basin |
| Q1b permutation matching | About 80% of MLP units permuted; barrier only 2.51 to 2.30. Unit correlation 0.04, 0.13 after matching (p4) | The seeds learned different features, not relabelled ones |
| Q2a LR 4x too high, fixed at update 3,750 | Final regret +0.035 (never fixed: +0.078). Ahead by 0.022 at update 5,000, then ends behind (p5) | A short run without cooldown would rank it above the correct one |
| Q2b LR 4x too low, fixed at 1,875 / 3,750 / 5,625 | Regret +0.003 / +0.018 / +0.041; never fixed +0.028 (p6-7) | A late fix is not better than none |
| Q3a constant LR 0.0015/0.003/0.006, EMA 0.999 | EMA gain 0.098/0.126/0.156; still behind linear decay by 0.014/0.046/0.087 (p8-9) | EMA does not replace decay |
| Q3b EMA during cooldown | EMA still ahead at 0.15x peak LR; raw weights ahead for good from 0.075x (p9) | EMA can hurt near the end |
| Q4a deep short LR dip vs shallow long, same area | Loss trough -0.118 vs -0.070; later overshoot and final regret about equal (p10, p12) | Trough follows depth, overshoot follows area |
| Q4b cool then jump back vs slow rewarm | Regret +0.004 vs +0.015; the slow one lost about 938 more LR-updates (p10-12) | Slow rewarming is not safer |
| Q5a full batch, 256 sequences | Median `eta*lambda_max` about 4.7 at eta=0.2, 3.7 at 0.1, 2.6 at 0.01; no divergence. Doubling eta: lambda_max 256 to 193 in 25 updates (p14) | 2 is exact only for quadratics |
| Q5b depth 4/8/16 | `eta*lambda_max > 2` first at updates 575/375/225 (p14) | Deeper nets are not "lazier"; they also fit faster and start sharper (17/22/32) |
| Q6a also decay norm gains | Final lambda_max 4.30/3.27/3.08 vs 5.97/4.81/4.55, same probe loss (p15-16) | Curvature can move without function change |
| Q6b weight decay and `eta*wd` | wd 0/0.1/0.3 give lambda_max about 2.5/6/15. At fixed `eta*wd`, lambda_max still differs widely (p15-16; Quiz p33) | `eta*wd` sets forgetting time, not sharpness |
| Q7 AdamW on gradient projected to top-10 Hessian directions | Loss goes 3.32 to 6.86; the full update reaches 3.28. With momentum SGD, removing those 10 costs nothing (p17-18) | Top-curvature directions do not carry progress |

A3 asks students to map mode connectivity (p3), compare schedules and EMA (p5-6), track AdamW
preconditioned sharpness (p7) and dissect the Hessian (p9-11). Across 3 default seeds, final top
eigenvalue was 4.5-6.0 with validation loss 2.925-2.931.

The solutions add that loss recovery after a temporary LR dip costs roughly `4e-5` regret per
peak-LR update of removed area, fades by e-fold in about 3,000 updates, and about half survives the
cooldown (Quiz sol p6-7).

## Papers

Citations: Semantic Scholar, 2026-12-28. "abs" means only the abstract was read; others were read in
part. The claims taken from 2405.18392, 2508.01483, 2506.02285 and 2501.18965 come from their full
text.

| Paper | Course use | What the paper shows | Tier (cites) |
|---|---|---|---|
| [1802.10026](https://arxiv.org/abs/1802.10026) | mode connectivity | Separately trained optima joined by simple curves; fast ensembles | A (1067) |
| [1712.09913](https://arxiv.org/abs/1712.09913) | landscape plots | Filter-normalised plots; skips smooth the surface (abs) | A (2567) |
| [2203.05482](https://arxiv.org/abs/2203.05482) | model soups | Averaged fine-tunes; 90.94% ImageNet (abs) | A (2153) |
| [2109.01903](https://arxiv.org/abs/2109.01903) | WiSE-FT | Interpolating with zero-shot weights helps robustness (abs) | A (1249) |
| [1803.05407](https://arxiv.org/abs/1803.05407) | averaging | SWA over constant or cyclic LR finds flatter, better solutions (abs) | A (2394) |
| [2010.15110](https://arxiv.org/abs/2010.15110) | forks | Early chaotic phase fixes the final basin (abs) | A (271) |
| [2209.04836](https://arxiv.org/abs/2209.04836) | permutations | Zero-barrier merging after alignment in some settings (abs) | A (678) |
| [1910.05653](https://arxiv.org/abs/1910.05653) | OT fusion | Aligned averaging beats plain averaging (abs) | A (374) |
| [2104.11044](https://arxiv.org/abs/2104.11044) | init-to-end line | X report monotonic interpolation can be broken by moving far (abs) | B (33) |
| [2410.05192](https://arxiv.org/abs/2410.05192) | river valley | Valley conjecture; WSD-S beats WSD and cyclic cosine, 0.1-1.2B | A (102) |
| [1802.08770](https://arxiv.org/abs/1802.08770) | SGD walk | SGD bounces between walls; LR sets height, batch adds noise (abs) | A (157) |
| [2404.06395](https://arxiv.org/abs/2404.06395) | WSD | Introduces WSD for small LMs (abs) | A (945) |
| [2405.18392](https://arxiv.org/abs/2405.18392) | cooldown | 1-sqrt cooldown; SWA helps (EMA worse) but does not reach cooldown | A (232) |
| [2501.18965](https://arxiv.org/abs/2501.18965) | WSD theory | Convex bounds for cooldown; matching LLM runs | B (46) |
| [2508.01483](https://arxiv.org/abs/2508.01483) | cooldown shapes | Bias-variance by shape; beta2 matters; see below | B (18) |
| [2607.21716](https://arxiv.org/abs/2607.21716) | quadratic model | X report Taylor quadratics track LLM training over short windows | C (15) |
| [2103.00065](https://arxiv.org/abs/2103.00065) | EoS | Progressive sharpening and edge of stability, full batch | A (587) |
| [2209.15594](https://arxiv.org/abs/2209.15594) | self-stabilization | Cubic-term mechanism and predictions (abs) | A (204) |
| [2410.24206](https://arxiv.org/abs/2410.24206) | central flows | Time-averaged ODE for GD, RMSProp; deterministic only | A (88, ICLR 2025) |
| [1807.05031](https://arxiv.org/abs/1807.05031) | SGD sharpness | LR and batch size cap the sharpness reached (abs) | A (160) |
| [2207.14484](https://arxiv.org/abs/2207.14484) | Adam EoS | Adaptive edge of stability at 38/eta | A (121) |
| [2604.14108](https://arxiv.org/abs/2604.14108) | momentum EoS | X report batch-dependent plateaus for momentum SGD | C (12) |
| [1812.04754](https://arxiv.org/abs/1812.04754) | Hessian subspace | Gradient concentrates in a few top directions (classification) | A (370) |
| [2506.02285](https://arxiv.org/abs/2506.02285) | grad growth | Weight-decay equilibrium explains late rise; corrected decay | B (27) |
| [2305.17212](https://arxiv.org/abs/2305.17212) | norm transient | Weight decay balances rotation across layers (abs) | B (81) |
| [2312.09832](https://arxiv.org/abs/2312.09832) | LR and LMC | X report what breaks linear connectivity (abs; Table 2 seen on Quiz p5) | C (11) |
| [2408.11029](https://arxiv.org/abs/2408.11029) | Quiz p22 | Scaling law with LR annealing (not opened beyond title) | B (47) |
| [2510.09378](https://arxiv.org/abs/2510.09378) | second order | Full Gauss-Newton needs 5.4x fewer steps than SOAP, Muon (abs) | B (24) |
| [1609.04836](https://arxiv.org/abs/1609.04836) | sharp minima | Large batch reaches sharper minima, worse test (abs) | A (3772) |
| [1703.04933](https://arxiv.org/abs/1703.04933) | reparameterisation | Sharp minima can generalize (abs) | A (1030) |
| [1912.02178](https://arxiv.org/abs/1912.02178) | measures | Large study of generalization measures (abs) | A (790) |
| [2302.07011](https://arxiv.org/abs/2302.07011) | sharpness | Weak correlation; tracks LR (abs) | A (121) |
| [2010.01412](https://arxiv.org/abs/2010.01412) | SAM | Better generalization and label-noise robustness (abs) | A (2320) |
| [2211.05729](https://arxiv.org/abs/2211.05729) | SAM theory | X report which sharpness SAM really reduces (abs) | B (85) |
| [2605.02105](https://arxiv.org/abs/2605.02105) | forgetting | X report flatter pretraining forgets less (abs) | C (17) |

The averaging result of 2508.01483: models from one trunk with different data orders, cooled and
then averaged. High-variance shapes gave the best averages, but one longer run beat every average.

## Where the course and the papers disagree or stay open

- River, basin or noisy quadratic: each predicts the cooldown drop. The lecture calls them
  compatible but not identical (L5 s44, s47). 2405.18392 reads cooldown as a smooth move into a
  connected basin.
- Why sharpness increases at all is unknown (L6 26:57-29:33).
- Best cooldown fraction: about 20% in experiments (2405.18392), but 1 in a tuned convex bound
  (2501.18965). The quizzes use linear decay as default and it was best at LR 0.003.
- Averaging: SWA on top of cosine helps in 2405.18392. In the quizzes, a decay to zero left little
  to average. Cosine there ends at 10% of peak, so these are different end states.
- The clean threshold of 2 did not appear in the class runs: `eta*lambda_max` sat near 2.6-4.7 and
  depended on LR and batch (Quiz sol p14). These runs use a finite batch or cross-entropy.
- Momentum at small batch: it lowers the threshold in 2604.14108 and the lecture, unlike full batch.
  Evidence is SGD on small vision tasks; no matching Adam law for minibatches is given.
- Gradient concentration in top directions (1812.04754) did not mean progress happens there: the
  course's projection test found the opposite for AdamW and momentum SGD (Quiz sol p17-18).
- Sharpness and generalization: positive in 1912.02178, weak or negative in 2302.07011. SAM still
  helps. All of this is about limited data, not single-pass training (L6 s59-69).
