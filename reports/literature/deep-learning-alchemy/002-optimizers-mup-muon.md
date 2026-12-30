# Anatomy of an optimizer and scaling limits (noisy quadratics, norms, µP, Muon)

Sources: lectures 3 and 4 ([slides 3](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf),
[video](https://www.youtube.com/watch?v=wdjnAOrS7f8),
[slides 4](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf),
[video](https://www.youtube.com/watch?v=bZCbIoeY1fQ)), Quiz 2
[questions](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_prediction_quiz.pdf),
[answers](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf),
[video](https://www.youtube.com/watch?v=hpkd9OYyrXU), assignments
[A2](https://deep-learning-alchemy.github.io/assets/assignments/a2_hyperparameter_scaling.pdf) and
[A3](https://deep-learning-alchemy.github.io/assets/assignments/a3_optimization2.pdf), and the blogs
[Muon](https://kellerjordan.github.io/posts/muon/), "Weight Norm Theory" (wd2) and "SDE scaling
rules". Citations: (L4 s12) is slide 12, (L4 23:10) video time, (Ans p7) quiz answer slides.

## Main points

- Larger batches allow a proportionally larger learning rate only up to a critical batch size.
  Momentum and preconditioning mostly pay off at large batch (L3 s20-29).
- Width, Adam: with full update alignment, hidden matrices take lr ∝ 1/width, embeddings lr ∝ 1,
  and the readout changes by ∝ 1/width per step. Measured alignment is between none and full
  (about 0.5 to 1.0), and moves during training (L4 s23-32).
- Width, Muon: the lectures give no exponent and never say whether Muon needs µP. A NeurIPS 2025
  paper derives lr ∝ sqrt(fan-out/fan-in) for Muon's raw orthogonal update: constant for square
  hidden matrices (Qiu et al). Scaling Muon like AdamW did worse there.
- Depth: scale each residual branch by 1/L and keep block lr for Adam (CompleteP). The course's own
  5-step test ranked depth-µP (1/sqrt(L)) lower in loss, while the quiz key says CompleteP.
- With normalised weights, weight decay sets the effective lr. For AdamW and Muon the equilibrium
  relative step is about sqrt(2 η λ (1−β1)/(1+β1)), independent of layer size (wd2).
- Constant decay plus an lr schedule makes the effective lr lag the schedule. Hyperball (fixed
  Frobenius norm) removes norm drift and drifts less in best lr across size.
- One-pass batch scaling in A2: the best weight decay grows in proportion to batch. The best lr stops
  rising and then falls (at batch 256 here).
- Momentum is nearly free to drop at batch 8 (cost about 0.03 in loss) and costly at batch 256
  (about 0.25) (Ans p21-24).

## 1. The noisy quadratic model (L3 s18-21)

Loss L = ½ θᵀHθ, gradient g = Hθ + ε, ε ~ N(0, C), with C diagonal in the same basis as H. A batch
of B gives noise C/B. Each eigen-direction i (curvature h_i, noise c_i) evolves alone under SGD with
lr α: θ_i(t+1) = (1 − α h_i) θ_i + α sqrt(c_i/B) ε. So the expected loss is

E l(θ_i(t)) = (1−α h_i)^{2t} E l(θ_i(0)) + [1 − (1−α h_i)^{2t}] · α c_i / (2B (2 − α h_i)).

The first term is convergence, the second a noise floor. It is stable only for α < 2/h_max. So the
best lr rises linearly with B while noise dominates, then saturates at the stability limit (L3 s20,
29:38-30:39). A2 p9 states the same as η*(B) ∝ B^p, with p = 1 for SGD at a fixed example budget.
Lowering the lr late reduces the noise floor, so the model predicts that schedules help (L3
53:57-55:00).

It fails on real losses in places: at high lr with full batch the loss is jagged, which quadratics
do not show (L3 s31, 50:21). It would also never suggest Muon (L4 68:28).

## 2. Momentum, preconditioning, batch (L3 s22-29)

- Momentum is under- or over-damped per direction. Over-damped momentum behaves like SGD with a
  rescaled lr. It lets the effective lr go beyond what SGD can stably take (s22-25).
- In the noise-dominated small-batch regime momentum does not help. At large batch a large momentum
  helps (41:00-41:32). On a 1-billion-word language model, heavy ball and Adam differ from SGD only
  at large batch (s26, 41:32-43:07).
- Preconditioner P = H^p, p in [0, 1]: larger p converges faster but raises the noise floor, so it
  pays off at large batch (s28, 46:11-48:48). Measured: Adam beats SGD only at large batch (s29).
- Batch size 1 with SGD can match an AdamW baseline curve (43:07-44:39; Marek et al).

Batch scaling rules from SDE approximations (Malladi's blog, not lectured): for batch × κ, SGD takes
lr × κ. Adam takes lr × sqrt(κ), β → 1 − κ(1 − β) for both betas, and ε / sqrt(κ). Tested on
RoBERTa and GPT-2; it breaks at very large batch.

## 3. Norms, weight decay, effective lr (L3 s33-49)

AdamW (s10): U = m̂/(sqrt(v̂)+ε), W ← W − ηU − ηλW. So the decay per step is ηλ.

**Invariance.** After a normalisation, the loss does not change when the weight matrix is rescaled
(s34). Then the gradient is tangent to the sphere, each step grows the norm, and decay pulls it back
(s35). The update on the direction has effective size η/||θ||² for plain gradients (s37, Zhang et al
2019). The equilibrium norm scales as sqrt(η/λ) and the effective angular step as sqrt(ηλ) (figure
on s35). The lecture's toy value is ||θ|| = (η G² / (2λ))^{1/4} for gradient scale G (62:34).

**Why one cares** (s37): without control the norm drifts and the effective lr decays on its own.
Under an lr schedule the norm lags its equilibrium, so the effective lr is below the intended one
(61:04-62:04). Defazio (s39) argues the gradient-to-weight ratio settles at Θ(sqrt(2λ/α)) for lr α,
and proposes λ_t = λ α_t / α_max (AdamC).

**Evidence** (s40): van Laarhoven 2017; Zhang et al 2019; D'Angelo et al 2024, where copying the
effective-lr sequence of a run with decay into a run without it reproduces the loss (67:16-68:21).
Decay has other effects too, such as regularising the Jacobian norm.

**The wd2 table** (assumes noise-dominated i.i.d. Gaussian gradients; α = 1 − ηλ):

| Optimizer | Update Frobenius norm | Equilibrium ||W||_F |
|---|---|---|
| AdamW | sqrt((1−β1)/(1+β1) · din·dout) | η · (that) · sqrt((1+αβ1)/((1−α²)(1−αβ1))) |
| Muon | sqrt(dout) | η sqrt(dout) · sqrt((1+αβ1)/((1−α²)(1−αβ1))) |

The ratio, the relative step, is η_eff = sqrt((1−α²)(1−β1²))/(1+αβ1) ≈ sqrt(2ηλ(1−β1)/(1+β1)). It
has no din or dout. Reported consequences: the norm follows the lr warmup and decay; gradient norm
rises as weights shrink; at fixed ηλ the loss curves coincide while norms scale with η; runs with
decay start worse and end better; transfer depends on how decay is scaled, not on the init scale.

**Hyperball** (s41-43, Wen et al 2026): û = u/||u||_F, W̃ = W − η R û, W ← R W̃/||W̃||_F, with
R = ||W_0||_F by default. No weight decay, so η is a relative step length. Apply it only to matrices
sitting between normalisations: not the output head, not RMSNorm gains, maybe not embeddings
(69:23-70:24). Lecture figures: MuonH/AdamH beat MuonW/AdamW at 130M to 1.2B, and keep the value
projection norm fixed where AdamW's grows about 7-fold in an 8B model (s45). Size transfer is better
but "still not perfect" (s46). An independent EPFL paper finds the Frobenius sphere works best (s47).

## 4. µP and scaling limits (L4 s7-34)

Width n → ∞ with depth, steps, input size and loss gradients O(1). Goal: activations Θ(1) and logits
O(1) throughout (stable), and logits changing by Ω(1) (nontrivial) (s12). Each weight has forward
multiplier n^{−a}, init N(0, n^{−2b}) and lr ∝ n^{−c} (the "abc" form, s16).

**Init** (s17-19): input a+b = 0, hidden a+b = ½, readout a+b ≥ ½.

**One hidden layer after a step** (s22-25). z_l = n^{−a}(W_0+ΔW)(z_0+Δz). Three new terms:
W_0 Δz (alignment exponent ω), ΔW z_0 (α) and ΔW Δz (u). Exponents run from ½ (random) to 1
(aligned). For Adam ΔW = O(n^{−c}), since Adam acts like sign descent. With r_{l−1} the exponent of
the incoming feature change, stability needs ½ + r − ω ≥ 0, a + c − α ≥ 0, a + c + r − u ≥ 0.

So with a = 0: hidden c = α, that is lr ∝ 1/n under full alignment and 1/sqrt(n) with none. Input
layers need c ≥ 0 (lr ∝ 1). The readout needs a + c ≥ α, and one of its terms must be Θ(1) (s28).

**Adam, full alignment, lr exponents** (s30 table; "multiplier" is the forward scale):

| Parameterisation | layer | init var | multiplier | Adam lr |
|---|---|---|---|---|
| Standard | embedding / hidden / readout | 1 / (1/n) / (1/n) | 1 / 1 / 1 | 1 / (1/n) / (1/n) |
| µP | embedding / hidden / readout | 1/n / (1/n) / (1/n) | sqrt(n) / 1 / (1/sqrt(n)) | (1/sqrt(n)) / (1/n) / (1/sqrt(n)) |

The effective step is multiplier × lr, so both rows take the same steps. They differ in the readout
init: effective variance 1/n² under µP against 1/n. A2 writes µP another
way (A2 p16-18), with m = n/n_0: embedding var 1, hidden var 1/fan-in, readout var 1/n_0 with
multiplier 1/m; lr η for embedding, readout and norms, η/m for hidden matrices. Heads stay at 64
dimensions, so more width means more heads.

**Measured** (s32-34, Everett et al): alignment starts at 0.5, rises in warmup, peaks and partly
falls; it differs by layer and parameterisation, with the readout highest. Per-layer lrs beat one
global lr (Adam standard parameterisation: 2.625 global, 2.576 per-layer, 2.572 with tuned
constants). Once per-layer lrs are right, the parameterisations are close, and µP is not always best
(47:15-47:45).

**Weight decay is part of µP.** Kosson et al 2025 (not lectured) find for AdamW that µP's alignment
assumption holds only early. Later, decay that is independent of η (ηλ held constant across width)
does the stabilising. Standard lr-coupled decay with µP transfers poorly on long runs, and µP acts
largely as an implicit warmup. They tested LLaMA up to width 2048 (1B parameters), 20B tokens.

## 5. Muon (L4 s36-47)

**Argument.** µP fixes feature change through init and lr. "Another view" is to choose updates that
keep it fixed (s36). One term, n^{−a} ΔW z, is controlled if ΔW is an isometry (s38):
ΔW = argmin over ||ΔW||_op ≤ ρ of <G, ΔW>, giving ΔW = −ρ U Vᵀ for G = U S Vᵀ. It controls only
that one of the three terms (51:23).

**Recipe.** Momentum buffer M; orthogonalise M by Newton-Schulz with a tuned quintic (coefficients
3.4445, −4.7750, 2.0315, 5 steps, bfloat16; singular values in [0.7, 1.3] are fine); W ← W − η O.
The blog applies it to hidden matrices only. Input and output layers and vector parameters stay on
AdamW, which it calls empirically important. Q, K and V are orthogonalised separately. Momentum is
needed; Nesterov is a bit better.

**Kimi's patches** (s44, Liu et al): add AdamW-style decoupled decay; scale the update by
sqrt(max(A, B)) for consistent RMS across shapes, times 0.2 to match AdamW's step size:
W ← W − η (0.2 · O · sqrt(max(A,B)) + λW). Their K2 adds QK-clip. Claimed about 2x compute
efficiency over AdamW; the slide's scaling law shows 0.519x the FLOPs (s43).

**Why it works** (s45-47): the leading idea is that raw updates are nearly low-rank and Muon lifts
small directions. The exact flat spectrum does not matter: power ½ of the singular values does
slightly better than 0, and random or inverted spectra match Muon.

**Width scaling of Muon** (not in the lectures). Qiu et al apply the µP condition to Muon with the
raw orthogonal update (spectral norm Θ(1), no sqrt(max(A,B)) factor):

- η_l = Θ(sqrt(dout/din)). Square hidden matrices: constant. Fan-in fixed, fan-out n (embedding):
  ∝ sqrt(n). Fan-in n, fan-out fixed (readout): ∝ 1/sqrt(n). Init is the usual µP init. The ε in
  the gradient normalisation also scales, as sqrt(din/dout). (Their §3.2 lists exponents with the
  opposite sign convention for embedding and readout; the formula here is their eq. 89.)
- With 1/L on every residual branch, the Muon lr needs no depth correction (App. C).
- Momentum and batch are ignored in the derivation (rank-1 gradient, one step).
- Two alternatives did not transfer (App. G, up to width 4096, 100M tokens or about 1,500 steps, no
  weight decay): multiplying by Kimi's
  0.2 sqrt(max(A,B)) (with or without a further 1/n on top), and using Adam's µP exponent 1/n.
- Optimal independent weight decay came out ∝ 1/width under compute-optimal training (tokens grow
  with size), where µP theory says constant. At a fixed FLOP budget they keep it constant (App. H.5).
- Muon with µP and 1/width decay keeps about a 1.4x compute gain over AdamW from 190M to 1.4B.
  Scaling both lr and decay as 1/width drops below 1.1x at 1.4B. In their tuned runs embedding
  and readout are on Adam.
- With finite width, explicit spectral normalisation of the update transfers as well or better than
  µP. RMS-normalised updates (AdaMuon, grafted Shampoo) lose spectral size late in training, and
  their best lr drifts up with width.

## 6. Depth (A2, Quiz Q1, papers)

Blocks are x ← x + c_L · f(x), with r = L/2 relative to depth 2. Under Adam (A2 p18):

| Prescription | c_L | block lr | block Adam ε |
|---|---|---|---|
| standard µP | 1 | η | 1e-8 |
| depth-µP | r^{−1/2} | η r^{−1/2} | 1e-8 r^{−1/2} |
| CompleteP | r^{−1} | η | 1e-8 r^{−1} |

Embedding, readout and final norm are unchanged. Depth-µP (Yang et al) is shown optimal only for
one-layer blocks. CompleteP (Dey et al) keeps Θ(1) feature change in every block. At 300M tokens and
depth 2 to 128, only CompleteP kept a stable best lr and improved with depth. Hyperball/MuonH at
d = 128, depth 4 to 512: best-lr drift about 1.4x, against about 3x AdamW and 4x MuonW (L3 s46).

## Quiz and assignment results (class scale, instructors' runs)

Quiz 2 base model: 8 layers, width 512, about 35M parameters, AdamW (0.9, 0.95), linear decay, 1%
warmup, peak lr .003, batch 64 × 1024, decay .1 on matrices, clip 1 (Quiz p1).

| Question | Measured answer | Intuition that fails |
|---|---|---|
| 1a: depth 1000, one block shared 500 times vs independent: residual RMS ratio | standard µP 32x, depth-µP 29x, CompleteP 1.56x (Ans p7) | the same ratio for all: branch sums all grow about 32-43x, but under CompleteP the embedding dominates |
| 1b: lowest 5-step loss with the shared block | key: CompleteP, "full alignment is exactly block copying" (Ans p10) | A2 with independent blocks ranked depth-µP first (Ans p9) |
| 2: lr × decay grid, cosine, 1.23B tokens | loss follows the product ηλ: excess ≈ 0.0074 (log2 of product ratio)²; 4x the best product costs about 0.03 (Ans p16) | lr and decay are not two free knobs |
| 3: best Hyperball lr at 2.46B tokens | about .008: extend the power law (falls with tokens). AdamW's best lr rose then fell (Ans p18) | AdamW's trend does not extrapolate |
| 4: β1 in {0, .9, .98} | batch 8: .98 < .9 < 0 (2.926, 2.937, 2.964). Batch 256: .9 < .98 < 0 (2.968, 3.018, 3.219) (Ans p22) | momentum matters little at small batch, a lot at large |
| 5: µP embedding and hidden but standard readout, width 512 to 1024 | best lr ratio in [0.8, 1.25); transfer penalty .01-.06 (Ans p27-28) | one wrong layer does not ruin transfer |
| 6: Hyperball, standard parameterisation, width 128-1024 | best lr ∝ about n^{−1/2}; alignment about 0.75; penalty .02-.08 (Ans p30-32) | fixed norm does not remove width scaling |
| 7: batch 64 → 512 (8x fewer steps) | best: decay × 8, lr unchanged (Ans p35). Keeping both costs about 0.08-0.13 | linear lr scaling: at batch 256 it cost +0.13 (Ans p34) |

- Width sweep (Ans p30): best AdamW lr, standard parameterisation: .0087, .0041, .0023 at widths 128,
  256, 512 (about 1/n). µP: .0021, .0020, .0023. µP's loss at each tuned width was not lower.
- Batch sweep, decay .1 (Ans p34): best lr about .001, .002, .003, .0035, .004, .0025 at batch 8 to
  256. Best decay at lr .0015: about .06, .09, .22, .48, .9, 2.0.
- Copying a model k times wider (A2 p22, p24): hidden and readout lr ∝ 1/k, embedding and norms 1.
- Doubling batch mid-run: changing nothing (2.93867) beat lr × sqrt(2) (2.94538) and the other
  compensations (A2 p24). Applying decay every 2 or 4 steps instead: no difference.
- Muon under µP is an optional exercise in A2; no results are given.
- A3 / Quiz 3: after an lr change the transient lasts about 1/(ηλ) = 3,333 updates at (.003, .1). A
  run with too high an early lr ended with up to 2x the weight norm, so a lower effective lr, like an
  early cooldown (Quiz 3 answer slides p9-11). At constant lr, an EMA of weights closes about 73% of
  the gap to linear decay; decay to zero is better (same, p15). Sharpness λmax: 2.55, 5.95, 14.9 at
  decay 0, .1, .3.

## Papers

Tier A: 100+ citations, or peer-reviewed with 30+/yr. B: peer-reviewed venue, or preprint with 20+.
C: the rest. "Read" says how much I opened.

| Paper | Course use | What it shows | Tier (cites) | Read |
|---|---|---|---|---|
| [Zhang, NQM](https://arxiv.org/abs/1907.04164) | L3, A2 | preconditioning raises critical batch; momentum helps at large batch | A (206) | parts |
| [McCandlish](https://arxiv.org/abs/1812.06162) | batch | gradient noise scale predicts largest useful batch; it grows as loss falls | A (507) | parts |
| [van Laarhoven](https://arxiv.org/abs/1706.05350) | L3 | with normalisation, L2 only changes effective lr | A (376) | intro |
| [Zhang, three mechanisms](https://arxiv.org/abs/1810.12281) | L3 | decay raises effective lr, regularises the Jacobian, or cuts damping | B (ICLR 2019, count not checked) | abstract |
| [D'Angelo](https://arxiv.org/abs/2310.04415) | L3 | decay helps one-pass LM training by stabilising, not regularising | C (count not checked) | abstract |
| [Defazio](https://arxiv.org/abs/2506.02285) | L3 | decay × schedule makes gradient norm rise late; AdamC fixes it | B (27) | intro |
| [Kosson, rotational equilibrium](https://arxiv.org/abs/2305.17212) | Quiz 3 | decay equalises angular update rates and reduces warmup need | B (81) | intro |
| [Balles and Hennig](https://arxiv.org/abs/1705.07774) | L3, A2 | Adam is sign of gradient times a magnitude | A (272) | intro |
| [Wen, Hyperball](https://arxiv.org/abs/2606.16899) | L3, A2 | 20-30% token speedup over AdamW up to 1.2B; best-lr drift about 1.4x in depth and width | B (35) | parts |
| [Hägele, MD decoupling](https://arxiv.org/abs/2606.25971) | L3 s47 | fixed-norm direction plus gains: matrix lr flat over width 512-2048, no warmup or decay | B (TMLR 2026, count not checked) | parts |
| [Everett](https://arxiv.org/abs/2407.05872) | L4, A2 | all parameterisations transfer with per-layer lrs; Adam ε must scale | A (109) | parts |
| [Yang, µP](https://arxiv.org/abs/2203.03466) | L4 | tune on 40M, use at 6.7B, for 7% of pretraining cost | A (379) | parts |
| [Yang, depth-µP](https://arxiv.org/abs/2310.02244) | A2 | 1/sqrt(L) branches; fails for blocks of depth 2+ | A (132) | parts |
| [Dey, CompleteP](https://arxiv.org/abs/2505.01618) | A2 | 1/L branches; best depth transfer | A (105) | parts |
| [Liu, Muon is scalable](https://arxiv.org/abs/2502.16982) | L4 | decay and RMS scaling; Moonlight 3B/16B | C (preprint, count not checked) | parts |
| [Qiu, matrix optimizers](https://arxiv.org/abs/2512.05620) | not cited | µP exponents for Muon, SOAP, Shampoo | B (NeurIPS 2025, count not checked) | parts |
| [Tarlton, Muon lr across width](https://arxiv.org/abs/2612.32809) | not cited | X report lr ∝ 1/width transfers for RMS-scaled Muon in short runs, and drifts towards 1/sqrt(width) as runs lengthen | C (preprint, December 2026) | parts |
| [Kosson, weight decay vs µP](https://arxiv.org/abs/2510.19093) | not cited | decay matters more than µP's lr scaling for AdamW | B (ICLR 2026, count not checked) | parts |
| [Qi, Muon and beyond](https://arxiv.org/abs/2602.04669) | L4 s47 | X report Muon does not consistently beat Adam | C (count not checked) | abstract |
| [Shumaylov, Muon not special](https://arxiv.org/abs/2605.11181) | L4 s47 | X report random spectra match Muon | C (count not checked) | abstract |
| [Bergsma, Power Lines](https://arxiv.org/abs/2505.13738) | A2 | best AdamW decay ∝ batch at fixed model and data | B (57) | parts |
| [Marek, small batch](https://arxiv.org/abs/2507.07101) | L3 | batch 1 is stable; hold β2 half-life in tokens | B (58) | parts |
| [Wortsman, small proxies](https://arxiv.org/abs/2309.14322) | scaling | QK-norm, warmup, decay, µParam cut lr sensitivity | A (240) | abstract |
| [Abreu, Gauss-Newton](https://arxiv.org/abs/2510.09378) | preconditioning | full GN needs 16x fewer steps than Muon (small models) | B (24) | parts |
| [Li, Muon vs AdamW](https://arxiv.org/abs/2611.03633) | optimizers | X report Muon wins pretraining but can lose after fine-tuning | C (2) | abstract |

## Where the course and the papers disagree or stay open

- **Muon and width.** The lecture frames Muon as an alternative route to µP's goal. Qiu et al show it
  still needs per-layer µP exponents. Kosson (2510.19093, §9) only speculates that Muon-like updates
  keep alignment steady enough to replace µP. Hyperball and MD decoupling report constant matrix lr
  across width, but Quiz Q6 found n^{−1/2} for Hyperball under the standard parameterisation (Adam
  direction, different init). Kimi's RMS scaling is what L4 teaches, and Qiu et al report it does
  not transfer; Kimi also changed batch, steps and depth with width, so the comparison is not clean.
- **Muon's exponent is unsettled.** For RMS-scaled Muon, Qiu et al derive and measure
  lr ∝ 1/sqrt(width), with 1/width undershooting. Tarlton (C) reports the opposite at 1k steps, with
  widths 128-1024 and ηλ constant, a tie at 4k, and 1/sqrt(width) ahead by at most 0.01 in loss at
  8k-11k. Its shift with run length shows from 1k to 4k only; beyond that two widths were compared
  and no trend shows. Qiu et al's own transfer test is about 1,500 steps. No source goes to hundreds
  of thousands of steps.
- **Weight decay across width.** µP theory: constant independent decay. Qiu et al: 1/width when
  tokens grow with size. Bergsma and Qiu at fixed budget: constant. CompleteP's table: decay × width
  in AdamW's lr-coupled form, so ηλ constant.
- **Depth.** CompleteP wins in its paper; in A2's 5-step test depth-µP had the lowest loss (Ans p9).
- **Does µP matter at all?** Everett: per-layer lrs matter, µP itself is not always best. Kosson: for
  AdamW decay matters more; µP's lr scaling is mostly a warmup effect. Quiz Q5-Q6 show modest
  penalties (0.01-0.08) for getting it partly wrong, at widths up to 1024.
- **Alignment** is neither none nor full, changes during training, and breaks when the batch is large
  relative to width (Kosson). No fixed exponent is exactly right.
- **Batch scaling.** SDE rules scale lr and betas; A2 and Power Lines scale decay and leave lr past
  the critical batch. These use different budgets and schedules and are not reconciled.
- **Nothing here studies** regression or generative objectives. The evidence is language models.
