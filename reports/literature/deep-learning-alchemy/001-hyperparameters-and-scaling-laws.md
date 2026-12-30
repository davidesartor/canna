# Hyperparameters, scaling laws, stochasticity

Sources. Lecture 1: [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf),
[video](https://www.youtube.com/watch?v=JLcCYvUawsM). Lecture 2:
[slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf),
[video](https://www.youtube.com/watch?v=tc5AVfyWkVs). Quiz review:
[video](https://www.youtube.com/watch?v=GaUI0MqNx-Q). Assignments:
[A1](https://deep-learning-alchemy.github.io/assets/assignments/a1_basics.pdf),
[A2](https://deep-learning-alchemy.github.io/assets/assignments/a2_hyperparameter_scaling.pdf).
Quiz answers: [basics](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)
(BQ), [hyperparameter scaling](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)
(HQ). The llms_101 slides and handout were skimmed: introductory, nothing extra used here.

Class testbed, unless said otherwise: a Llama-style language model, 8 layers, width 512, about 35M
parameters, AdamW (0.9, 0.95), batch 64, 1% warmup, linear decay, peak LR 0.003, weight decay (WD)
0.1, about 10 minutes on one H100 (L1 s43; A2 p2). Class numbers are the instructors' own small-model
experiments, not published results.

## Main points

- Learning rate (LR) matters most. Final loss is roughly quadratic in log LR and log batch size, with
  a broad optimum (L2 s15-17; A2 p5).
- Seed-to-seed std of final validation loss in the class setup is 0.0028 (10 paired seeds). A gap of
  0.003 means nothing; 0.02 is probably real (BQ p6; quiz video 6:41).
- One random source alone (init or data order) gives about the same spread as all of them. Variances
  do not add (BQ p7; L2 s38).
- Warmup and decay change the optimal LR. At a short horizon, 20-30% warmup beat 1% and moved the
  best LR from about 0.003 to about 0.006 (BQ p27-31).
- The decay can be short: 20% cooldown was within 0.02 of full linear decay, without retuning the LR
  (BQ p20-24).
- With AdamW, the product LR x WD is what matters most near the optimum (A2 p6-7; HQ p12-15).
- At 8x larger batch, scaling WD by 8 beat scaling the LR by 8 or by sqrt(8), in all 3 seeds. All
  were still worse than batch 64 (HQ p35).
- Width transfer: baseline AdamW optimal LR falls about as 1/width; muP keeps it nearly flat
  (HQ p27, p31).
- Small-scale fits can rank recipes correctly and still miss absolute losses (BQ p42). The Marin
  project's first scaling law looked clean and then diverged 30x past the data.

## 1. Tuning as a search problem (L1, L2 s8-19, A1)

A single training run gives one outcome number, so attribution is hard (L2 video 6:15). About 21
settings are listed in A1; the search works because defaults are good and most settings are nearly
decoupled (L2 s13, 15:04). A1's rules: change one thing at a time, work at the smallest scale that
shows the effect, know the run-to-run variation, interpolate from a known good config (A1 p2-3;
L2 s56).

Case studies from the instructors' own work (L2 s8-12, video 8:51-14:34): differentially private
fine-tuning needed LR and batch far from usual values ("almost 100x off"); with repeated data, a
well tuned larger WD changed the loss curve qualitatively; optimizer comparisons (Mars, Lion against
AdamW) were confounded by an untuned baseline.

Class sweep of six LRs: best near 3e-3, loss about 2.93 (L1 video 48:53). A grid spaced by 3x is
reasonable (59:43). Pretraining is studied because its validation loss has low noise and small runs
predict large ones (L1 s36). Sample quiz: without pre-norm the model failed at the default LR but
trained at a 3x lower one; without residuals nothing trained (L1 s57-63).

## 2. The loss as a function of LR and batch size (L2 s14-19)

The course leans on StepFun's study (3,700 runs). Terminal loss is roughly quadratic in log LR and
log batch. The best LR shifts with batch size. With more data D, both best batch and best LR move.
With larger model N the best LR moves, while the best batch depends mainly on D (L2 s15-17, 16:07 to
22:20). A default of 1e-3 never diverges but leaves performance on the table. Published fits of the
optimal LR and batch from different labs disagree with each other (L2 video 37:16-39:20).
Practical aids: batch several small runs with vmap, and tune at smaller scale (L2 s19, 22:20-25:21).
If compute is fixed, compare at matched compute, including tuning cost (L2 video 7:49).

A2's sweep-and-extrapolate procedure (A2 p4-7):

1. At each token budget, take the best sampled LR and its two neighbours.
2. Fit a quadratic in log LR; its vertex is eta*(D).
3. Fit a power law eta*(D) = c D^p, once over 3 budgets and once over 6, and test on a new budget.
4. For LR and WD jointly, fit a 2D quadratic in (log eta, log lambda), then check whether the product
   eta*lambda follows a simpler law than either factor.

A1's naive scaling recipe: tokens grow as C^0.5 (C = compute), depth and width as C^(1/6), peak LR as
C^(-1/6); so depth 4, 8, 16 use LR 0.006, 0.003, 0.0015 (A1 p12).

## 3. Scaling laws for the loss (L2 s21-32)

History: learning curves at Bell Labs in 1993, then Hestness 2017: a sigmoid on a log axis gives a
power-law tail (L2 33:05). Joint model-data forms (L2 s29), with m and n the model and data sizes:
Rosenfeld: error = n^-alpha + m^-beta + C. Kaplan: error = [m^-alpha + n^-1]^beta.
Kaplan reports exponents 0.076 (parameters) and 0.095 (tokens). Chinchilla fits
L(N, D) = E + A/N^0.34 + B/D^0.28 with E = 1.69, and finds N and D should both grow as C^0.5.

Failure modes (L2 s30-31, 35:10-37:47):

- The fit looks good and the biggest run blows up (Marin's Delphi).
- Optimal hyperparameters change with scale, so a ladder run at fixed settings bends.
- What counts as a parameter or a FLOP matters (embeddings); the slide shows the same curves giving
  exponents 0.51 or 0.78 depending on the choice (L2 s31).

Delphi, from the blog: attempt 1 missed a held-out run by 2.5%; the likely cause was too high an LR
for large batches and long runs. Attempt 2 added a token-horizon LR factor (T0/T)^0.3 and a
norm-constrained optimizer that removes WD from the search; it predicted a run about 300x past the ladder within
0.2%, smaller held-out runs within 0.5% over several seeds.

## 4. Randomness (L2 s34-44)

Sources: data order (major), initialisation, stochastic regularisation, GPU nondeterminism (L2 s37,
40:29-54:58). On CIFAR-10, Keller Jordan finds each source alone gives similar variance. Std is
1.33% accuracy at 1 epoch, with single sources giving 25-40% less variance; by 64 epochs any one
source gives as much as all three (L2 s38; BQ p7). Training is chaotic: a tiny perturbation grows to
the full seed spread (L2 46:09-47:40). Full-batch gradient descent at high LR spikes (edge of
stability).

Paired tests (L2 s43, 51:21-53:58): overlapping error bars often hide a significant difference,
because much of the variation comes from which test examples are hard, not from training. Compare
methods on the same examples. The verdict is "be vigilant but often OK" (54:58). The lecturer gave no
toy-problem seed std on purpose (49:41): measure your own.

Nondeterminism blog (about inference): 1000 temperature-0 completions gave 80 distinct outputs. The
cause is that kernels change their summation order with batch size; batch-invariant kernels gave
1000 identical outputs at a cost (26 s to 42 s with improved attention, 55 s unoptimised).

## 5. Diagnostics and schedules (L2 s45-56)

The loss curve carries the imprint of the LR schedule. A 1 - sqrt cooldown anneals better than cosine
or linear (L2 s48-49, 60:41-61:44). Raising the LR again brings the loss back up. Prenorm keeps
gradient norms flat; without QK-norm the maximum attention logit blows up before the loss does
(L2 s52). Growing gated-attention norms in Marin were fixed by light WD (L2 s54-55). Know your
invariances before reading a norm.

## 6. Parameterisations across width and depth (A2 p16-18)

muP (maximal update parameterisation) sets init variance, forward multiplier and LR per layer type so
that one base LR eta transfers across width m. With n0 the input size: input layer init variance
1/fan_in, LR eta/m; hidden layers the same; readout forward multiplier 1/m, init variance 1/n0, LR
eta. For depth, with r the depth ratio, each residual branch is multiplied by c_L: standard muP
c_L = 1; Depth-muP c_L = r^-1/2 (block LR r^-1/2); CompleteP c_L = r^-1 (block LR 1). The Adam
epsilon is scaled by the same power (A2 p18).

## Quiz and assignment results

Basics quiz (class setup, 8 layers, 614.4M tokens):

- Seed noise. Val loss std 0.0028 over 10 paired seeds; about the same varying only init or only
  data (BQ p6-7). Mini-batch train loss jitters by about 0.04, far more than val (BQ p8-9).
- Jitter scales as 1/sqrt(batch): 2x at batch 16, 0.5x at 256. LR barely affects it (BQ p13-14).
- No warmup costs +0.106 loss (5 seeds) and spikes activation norms (BQ p17-18).
- Smallest decay fraction within 0.02 of full linear decay: 20%. The instructor had guessed 10%. LR
  was not retuned per schedule, which the answers flag as a confounder (BQ p20-24; video 13:19).
- Warmup x LR. Longer warmup raises both the best LR and the tolerance to high LR. Best warmup was
  20-30%, against the 1% default; similar at depth 4 and 12, so model size plays little role here.
  The optimum looks more like a number of steps than a fraction (BQ p27-31). The intuition that 1% is
  enough was wrong at this short horizon.
- Extrapolating depth ladders. Power-law fits (L = a N^-b + c, N in millions) through depths 4-9
  rank four recipes at depth 16 correctly but not exactly; b runs from 0.16 to 0.51 between recipes
  (BQ p42). The gap to baseline grows with size for constant LR and a too high LR (0.03), and shrinks
  for dropout 0.2: small-scale rankings change.
- Going from depth 4 to 9 gains 0.41 at baseline, 0.23 with 8 epochs on a small set, and loses 0.57
  at LR 0.006 without QK-norm (BQ p44). Bigger models tolerate fewer epochs and less instability.
- One changed token. At LR 0.003 the final val loss moved by 0.0001 to about 0.0023, under the seed
  std; at LR 0.009 by about 0.003 to 0.013 (BQ p49). The answers report that a one-bit init change
  elsewhere reproduces nearly all seed variance; here the effect is smaller (BQ p51).

Hyperparameter-scaling quiz and A2:

- LR vs budget (norm-constrained "Hyperball" optimizer): slope about -0.14 in log-log over 4 budgets
  predicts 0.0096 at 2.4576B tokens; measured 0.0088, with other seeds at 0.0089 and 0.0088. The
  answer is to follow the trend line (HQ p19).
- LR x WD product: the fitted product falls with token budget. Excess loss is about k (log2 of the
  product error)^2 with k = 0.024, 0.008, 0.009, 0.007 at .15, .31, .61, 1.23B tokens (HQ p15). So
  the penalty is sharper on short runs.
- Momentum. Val loss for beta1 = 0, 0.9, 0.98: batch 8 gives 2.964, 2.937, 2.926; batch 256 gives
  3.219, 2.968, 3.018 (HQ p22). Momentum matters little at small batch, a lot at large batch.
- Width, AdamW. Fitted best LR at width 1024 over that at 512: baseline 0.44, muP 0.96, muP without
  its readout rule 0.87 (HQ p27). Reusing the 512 LR costs about 0.127 loss for baseline, near zero
  for muP in A2, 0.01-0.06 in the quiz's noisier fits (HQ p28, p32).
- Width, Hyperball without muP. eta* ~ width^p with p = -0.56, -0.38, -0.37 in three seeds, between
  muP's 0 and AdamW's -0.96 (HQ p31). Reusing the 512 LR at 1024 costs 0.033-0.050 (HQ p32). Note how
  much the fitted exponent moves with the seed.
- Batch 512 (8x fewer steps), from the batch-64 pair LR .003, WD .2. Scaling WD x8 was best in all
  seeds (3.08-3.18); keeping the pair cost 0.07-0.11; LR x8 or LR x sqrt(8) were worse than keeping
  it. The batch-64 reference was 2.92 (HQ p35-36). Seed spread here is about 0.1, far above the
  0.003 of the tuned default.
- A shared block repeated 1000 times: output RMS grows 32x (standard muP), 29x (Depth-muP), 1.6x
  (CompleteP) over independent blocks (HQ p7). The quiz finds CompleteP best for the tied case
  (HQ p10); A2 finds Depth-muP best at large depth (A2 p9).
- A2 example answers: applying WD every 2nd or 4th step changes little (3.21 vs 3.209); doubling the
  batch mid-run with nothing else changed beat the alternative (2.9387 vs 2.9454) (A2 p24).
- A2's noisy quadratic model predicts LR proportional to batch size when steps are small, with
  momentum helping at large batch (A2 p9).

## Papers

Read depth: most were read in targeted parts, "(abs)" means abstract or introduction only. Citations
from Semantic Scholar, 2026-12-28.

| Paper | Course uses it for | What the paper shows | Tier (cites) |
|---|---|---|---|
| [Step Law](https://arxiv.org/abs/2503.04715) | LR/batch surface, fits | eta = 1.79 N^-0.713 D^0.307, B = 0.58 D^0.571; 3,700 runs; 0.094% from grid optimum; batch independent of N; an LR/10 floor shifts the optimum to lower LR | B (43) |
| [Kaplan](https://arxiv.org/abs/2001.08361) | joint law | power laws in N, D, compute; critical batch grows as loss falls; seed variation about 0.02 | A (10219) |
| [Chinchilla](https://arxiv.org/abs/2203.15556) | compute-optimal, accounting | LR schedule must match run length; cosine to 1/10, little different from to 0; overshooting the cycle by >25% hurts | A (4399) |
| [Hestness](https://arxiv.org/abs/1712.00409) (abs) | early scaling laws | power laws in 4 domains; architecture shifts the curve, not the exponent | A (1167) |
| [Rosenfeld](https://arxiv.org/abs/1909.12673) (abs) | joint form | one functional form predicts large from small | B (count not checked; ICLR 2020) |
| [DeepSeek LLM](https://arxiv.org/abs/2401.02954) (abs) | batch and LR vs compute figures | scaling-law study for 7B and 67B | C (count not checked) |
| [Summers & Dineen](https://arxiv.org/abs/2103.04514) | seed noise | ResNet-14, CIFAR-10, 100 runs: every source gives similar std (acc 0.21-0.26%); a one-bit change in one weight gives the same effect | B (96) |
| [Jordan](https://arxiv.org/abs/2304.01910) | seed noise | accuracy std 1.87, 0.56, 0.19, 0.15% over increasing durations (60,000 runs each); at full training, true quality differences between seeds are tiny (0.033%), most spread is test-set sampling | B (27) |
| [Edge of stability](https://arxiv.org/abs/2103.00065) (abs) | instability | GD sharpness hovers near 2/LR | A (587) |
| [McCandlish](https://arxiv.org/abs/1812.06162) (abs) | large batch | gradient noise scale predicts the useful batch; it grows as loss falls | A (507) |
| [Noisy quadratic](https://arxiv.org/abs/1907.04164) (abs) | A2 NQM | Adam and K-FAC have far larger critical batch than SGD with momentum | A (206) |
| [Power Lines](https://arxiv.org/abs/2505.13738) | batch/WD scaling | timescale B/(eta lambda D) is a power law in tokens per parameter; optimal WD proportional to batch; best batch 0.0306 D^0.383 | A (57) |
| [Wortsman](https://arxiv.org/abs/2309.14322) | warmup, stability | longer warmup, QK-norm, muP and WD reduce LR sensitivity in small proxies | A (240) |
| [Hägele](https://arxiv.org/abs/2405.18392) | cooldown shape | constant LR + 20% linear cooldown matches cosine; 1 - sqrt beats linear; longer cooldowns lower loss | A (232) |
| [Schaipp](https://arxiv.org/abs/2501.18965) (abs) | schedules | optimal LR can be transferred between schedules using a convex bound | A (46) |
| [WSD river valley](https://arxiv.org/abs/2410.05192) (abs) | schedules | loss stays high at constant LR and drops in decay | A (102) |
| [Tissue](https://arxiv.org/abs/2408.11029) (abs) | loss vs LR schedule | L(s) = L0 + A S1^-alpha - C S2, S1 area under LR curve, S2 annealing area | B (47) |
| [van Laarhoven](https://arxiv.org/abs/1706.05350) (abs) | norms and WD | with normalisation, L2 acts through the effective LR | A (376) |
| [Infinite compute](https://arxiv.org/abs/2509.14786) (abs) | epochs vs size | with repeated data, best WD is 30x usual; ensembles reach lower asymptote | A (45) |
| [Everett](https://arxiv.org/abs/2407.05872) (abs) | A2 muP | per-layer LRs let standard parameterisation transfer and beat muP; Adam epsilon must scale | A (109) |
| [CompleteP](https://arxiv.org/abs/2505.01618) (abs) | A2 depth | depth-wise transfer with non-lazy layers | A (105) |
| [Hyperball](https://arxiv.org/abs/2606.16899) (abs) | A2, Delphi | fixed weight norm and update norm replace WD | B (35) |
| [Bahri](https://arxiv.org/abs/2102.06701) (abs) | later lecture (L10) | four regimes: variance- and resolution-limited, in width and data | A (580) |
| [Vocabulary](https://arxiv.org/abs/2407.13623) (abs) | later lecture (L11) | optimal vocabulary grows with compute | A (158) |
| [Beyond Chinchilla](https://arxiv.org/abs/2401.00448) (abs) | later lecture (L10) | counting inference favours smaller, longer-trained models | A (213) |
| [Symmetry](https://arxiv.org/abs/2510.09768) (abs) | later lecture (L11) | in interatomic potentials, equivariance changes the scaling exponent | B (8) |
| [Computational depth](https://arxiv.org/abs/2609.19107) (abs) | later lecture (L11) | X report that usable depth (looping, boundary ops) raises the scaling exponent | C (11) |
| [Delphi blog](https://openathena.ai/blog/delphi/) | L2 pitfalls | see section 3 | blog |
| [Nondeterminism blog](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) | GPU noise | see section 4 | blog |

## Where the course and the papers disagree or stay open

- Batch scaling of LR and WD. Common advice is LR proportional to sqrt(batch) (Delphi attempt 1
  followed it and failed). The class and Power Lines say to move WD with batch. A2's quadratic model
  predicts LR proportional to batch in the small-step regime.
- Best LR against training length. The class (fixed model, batch 64) and Delphi find it falls as
  runs get longer. Step Law finds it rises with data size (D^0.307), but there the batch is
  re-optimised too and grows as D^0.571, so the two are not the same measurement.
- Step Law's text says the best LR rises with model size N, while its own fitted exponent on N is
  -0.713. The sentence and the formula cannot both hold as written.
- How much is seed noise? 0.003 in the class setup, about 0.02 in Kaplan, about 0.1 across seeds for
  the off-optimum batch-512 runs (HQ p35). It depends on task, horizon and how well tuned the run is.
- One source vs all. The class and Summers & Dineen find them equal; Jordan finds single sources
  give less variance when training is very short.
- Warmup. The class optimum of 20-30% is for under 10k steps; StepFun uses a fixed 2,000 steps.
- Cooldown length. Class and Hägele use about 20%; DeepSeek-V2 used 60%, MiniCPM 10% (quiz video
  14:52). No LR retuning was done per cooldown length in the class.
- Final LR. Chinchilla finds decay to 1/10 slightly better than to 0; StepFun finds an LR/10 floor
  hurts at high peak LR and uses 1e-5.
- muP is not the only route: Everett reports per-layer LRs in standard parameterisation do better.
- The LR x WD product rule comes from AdamW sweeps. It has no meaning for norm-constrained optimizers
  without WD.
- The optimum-vs-scale fits use a few budgets and 3-point parabolas. Fitted exponents move with the
  seed (HQ p31), and no error bars are given on published laws in the pages read here.
