# Capacity: depth vs width, looped transformers, MoE, softmax and attention bottlenecks

Sources (Stanford CS312, Deep Learning Alchemy):
[lecture 9 slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf),
[video 13](https://www.youtube.com/watch?v=yKqgZnT3OSk),
[quiz review video 14](https://www.youtube.com/watch?v=EtQ5aZvzEew),
[assignment A5](https://deep-learning-alchemy.github.io/assets/assignments/a5_capacity.pdf),
[quiz answers](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf).
Cites: (L9 s12) slide = PDF page, (V13 23:10), (V14 5:00), (Quiz p7), (A5 p3).

## Main points

- At fixed parameter count, language-model pretraining loss depends weakly on depth/width, except
  at the extremes. Kaplan reports a few percent over a 40x range of aspect ratio.
- The class sweep agrees: width/depth 16 to 256 falls almost on one curve. Going too wide costs
  more than going too deep (Quiz p4).
- Theory gives exponential depth separations, but they need finely tuned weights. At init, and
  through MNIST training, ReLU nets have linear regions roughly linear in neuron count (L9 s27-29).
- A low-rank output head slows training of the whole network. A 2B-model study reports 95-99% of
  logit-gradient norm discarded by pretrained LLM heads (L9 s37).
- A mixture-of-softmaxes or plug-in head helps at small rank in the class runs. A sigsoftmax
  nonlinearity does nothing (Quiz p13-16).
- Attention heads that are too small lose expressivity. Fixed head size beats d/h splitting.
- MoE adds parameters at equal FLOPs and beats dense per FLOP. A learned router is not needed to
  get most of the gain at small scale.
- Looping a shared core loses about 0.02 nats per extra loop against a dense net of equal unique
  parameters in the class runs (Quiz p39).

## Universal approximation and depth separation

- One hidden layer approximates any continuous function on a compact set. The grid construction
  needs (L/eps)^d units for Lipschitz constant L, error eps, dimension d (L9 s5-7). Yarotsky's
  lower bound is of order eps^(-d/2) weights.
- Telgarsky: there is a ReLU net of depth 2k^3+8 and width 3 that no net of depth <= k and width
  < 2^k approximates to better than 1/64 in L1 (L9 s10). Semi-algebraic gates are covered.
- Mechanism (L9 s11-12). The tent map f(z) = s(2 s(z) - 4 s(z - 0.5)), s = ReLU, composed k times
  has 2^(k-1) teeth using 2k ReLUs. A net with l layers and m ReLUs has at most about
  2 (2m/l)^l crossings. One hidden layer needs width >= 2^k to draw the same teeth.
- Related: Montufar et al. count regions exponential in depth (L9 s13). Eldan and Shamir give a
  radial function where 2 layers need width exponential in d and 3 layers do not (L9 s14).
- When it fails: it is an existence statement. The paper itself says such functions are a modest
  population.

## What training actually builds

- The sawtooth is fragile (L9 s26). Each tent has slope 2, so noise at layer j is amplified by
  2^(k-j). Error is about 2^k sigma, so weight noise sigma must be below about 2^(-k).
- Hanin and Rolnick: along a 1-D segment I, expected number of regions at init is about
  |I| x (number of neurons) x C_grad x C_bias (L9 s27). The constants come from gradient norms and
  bias density. Depth does not enter exponentially.
- Measured on random He-init ReLU nets (slide figure, read by eye): about 200 regions at 256
  neurons for depth 1-2, about 150 at depth 8. All sit under one region per neuron (L9 s28).
- During up to 20 MNIST epochs the count stays within a small constant of its init value. It dips
  early and rebounds. The lecturer cautions about external validity (V13 33:00-43:00).
- Rahaman et al.: gradient descent learns low frequencies first. Higher frequencies are easier
  when the data manifold is more complex (L9 s30).

## Depth vs width in practice

- Kaplan: at fixed non-embedding parameters, loss varies by a few percent across shapes. Aspect
  ratio d_model/n_layer can vary by a factor 40. Only 0 or 1 layer is destructive (L9 s15;
  V13 19:07-20:00). The slide figure (50M, 274M, 1.5B) is flat from about 10 to about 300 and
  rises clearly outside that range.
- Vision differs. Wide ResNets: WRN-40-4 (8.9M, CIFAR-10 error 4.53%) beats ResNet-1001 (10.2M,
  4.92%, 4.64% at batch 64) and trains 8x faster (L9 s16). At fixed widening, going from 28 to 40
  layers can reduce accuracy. EfficientNet scales depth, width and resolution together. The slide
  concludes that fixed-aspect-ratio scaling beats depth or width alone: ImageNet top-1 for
  EfficientNet-B0 is 81.1 compound against 79.0, 78.9, 79.1 for depth, width, resolution only.
- Downstream transfer differs. Tay et al.: pretraining loss follows size, but fine-tuned quality
  depends on shape, and deep-narrow is preferred. Gains from depth shrink and level off around
  32-36 layers (L9 s17; V13 22:20). The lecturer calls these results noisy.
- MobileLLM: below 1B parameters, deeper and thinner beats wider on downstream tasks at about 125M
  and 350M (L9 s18). It also shares embeddings and repeats blocks. In the slide's ablation, "deep
  and thin" moves accuracy from 43.9 to 44.8 at about 135M; the slide calls depth a minor factor.

## Mixture of experts

- A sparse top-k gate routes each token to a few expert MLPs. Parameters grow, FLOPs do not
  (L9 s19-22). Standard practice puts MoE only on the MLPs (V13 25:00-32:00).
- Switch uses top-1 routing and an auxiliary balance loss alpha N sum_i f_i P_i, with N experts,
  f_i the fraction of tokens sent to expert i and P_i its mean router probability. The gradient
  with respect to p_i(x) is alpha N / T^2 times the count of tokens whose argmax is i, T tokens.
- Switch: up to 7x faster pretraining than T5-base at equal budget. bf16 diverged until the router
  softmax was computed in fp32. A 10x smaller init scale stabilised training (3 seeds).
- Roller et al.: fixed random hash routing is about as good as balanced routing and often beats
  learned Switch at equal size. It does not always: 5x16 with balance loss beats hash there. In the
  same table a 22-layer dense model (ppl 22.72) beats a wider one (23.32) at 755M, with more compute.
- Fan et al. (124M dense base, 4 experts, one seed): a frozen router matches a learned one and both
  beat random. The balance loss made almost no difference with sequence-level routing.
- Tian et al.: define efficiency leverage EL = C_dense / C_moe at equal loss. EL grows as the
  activation ratio falls and as the compute budget grows. Ling-mini-beta (0.85B active, 17.5B
  total) matched a 6.1B dense model on 1T tokens with over 7x less compute. Best expert
  granularity is 8-12. MoE needs its own hyperparameters.

## Softmax bottleneck and output heads

- Logits W h with h in R^d have rank at most d, so log-probabilities over V words span rank at
  most d+1. With d=512 and V=4096 most targets are out of reach (L9 s34-36).
- Yang et al. call softmax LM a low-rank matrix factorisation and propose a mixture of softmaxes
  (MoS). On PTB, AWD-LSTM-MoS reaches 54.44 test perplexity against 57.3. Small LSTMs.
- Kanai et al. replace exp(z) by exp(z) x sigmoid(z) (sigsoftmax). It raises the measured rank of
  log-outputs (402 to 4640 on PTB) but the perplexity gains are small (test 58.8 to 58.4).
- "A representation bottleneck is a gradient bottleneck" (L9 s37; Godey and Artzi). With a
  rank-D head W, the part of the logit gradient in ker(W^T) never reaches the network. In
  pretrained GPT-2, Pythia, Llama 3, OLMo 2 and Qwen 3, 95-99% of the gradient norm is lost.
  The measure is a norm ratio. What survives has cosine about 0.1-0.3 with the original.
- Their 2B-scale runs (d=4096, 6 layers, D from 32 to 4096, about 11B tokens): loss improves
  monotonically with D. D=4096 reaches the final loss of D=32 16x sooner (L9 s38; V13 55:00-56:50).
  Parameter count also moves a little (1.8-2.0B).
- Nonlinear and mixture heads raise expressivity but do not remove the gradient bottleneck, since
  the Jacobian rank stays <= D. Three fixes tried (orthogonality penalty, auxiliary alignment loss,
  feedback alignment) all trained slower.
- When it matters less: D >= 2 already allows the correct top-1. Returns diminish with D because
  data have limited implied rank (V13 57:53-59:00).

## Attention bottleneck

- Attention scores Q K^T have rank at most the head size d_head (L9 s34).
- Bhojanapalli et al.: a head smaller than the sequence length cannot represent every attention
  matrix. BERT-large (d=1024, 336M, head size d/h) SQuAD F1: 8 heads 90.89, 16 heads 90.61,
  32 heads 90.45 (L9 s39-40).
- At fixed d_head=128 and d=512, more heads help: 8 heads 89.6 (168M), 12 heads 90.25 (193M),
  16 heads 90.43 (218M), 32 heads 90.95 (319M). Parameters grow too.
- A near one-hot row over n=128 positions needs only d_head of about 16. A diffuse random row
  needs d_head >= n (L9 s41; V13 59:30-62:40).

## Architecture-level limits: algorithms, automata, circuits

- Attention averages a q-sparse set with attention rank about q log N, while an RNN needs Omega(N)
  bits (Sanford et al.). Two-layer transformers copy strings far longer than state-space models
  can (Jelassi et al.) (L9 s43-44).
- Liu et al.: transformers with o(T) layers can simulate automata over T steps, O(log T) always
  and O(1) for solvable ones. Trained nets get over 99% in-distribution on all 19 semiautomata at
  T=100, reported as best of 20 runs with unstable training (L9 s45-48).
- The shortcuts fail off distribution. Parity by counting breaks on longer or differently biased
  inputs. LSTMs keep generalising.
- Merrill and Sabharwal place fixed-depth transformers low in the circuit hierarchy. Chain of
  thought substitutes for depth: O(log n) steps stay within L, O(n) steps cover all regular
  languages, poly(n) steps give exactly P (L9 s49-50; V13 62:40-78:40). Li et al. get a related
  result: constant depth alone gives AC0, with T CoT steps it solves circuits of size T.

## Quiz and assignment results

Reference model d8: 8 layers, width 512, vocabulary 4096, context 1024, 614.4M training tokens,
batch 64, peak lr .003, 1% warmup and linear decay, seed 42 (A5 p1-3). The instructors count gaps
below .02 NLL as ties (.01 for routers). These are single-seed, small-model class runs.

- Q1, shapes near 35M parameters. Super wide 1x1280, 8x-wide 2x960, 2x 5x640, normal 8x512,
  1/2x 13x416, 1/8x 34x256, super narrow 62x192. Result: super narrow beats super wide, 2x ties
  1/2x, 1/8x (deep) beats 8x (wide), and normal beats super narrow. Across 1M-1000M parameters
  W/D = 16 to 256 lie on nearly one curve, about 3.95 to 2.68 nats. Conclusion on the slide: less
  regret from deeper than from wider. In the review the penalty for width starts beyond W/D=64
  (V14 0:05-1:37).
- Q2, looping. Running more loops than in training does not generalise; fewer loops is much worse.
  Growing a looped model into a dense one ends closer to dense: final NLL about 2.94 dense, 2.98
  switch halfway, 3.06 looped throughout (Quiz p7-10, read by eye).
- Q3, head rank 32 to 512 (read by eye). Softmax and sigsoftmax: about 3.265, 3.105, 3.02, 2.96,
  2.93. Mixture of 4: about 3.08, 3.01, 2.96, 2.935, 2.92. Plug-in (copy) head CPLM: about 3.04,
  2.935, 2.91 at ranks 64, 256, 512. Wrong intuition: a nonlinearity on the logits does not lift
  the bottleneck. MoS-4 at rank 64 is worth about rank 128, so 4 heads give 2x, not 4x. At rank
  1280 MoS stops helping while CPLM still does (V14 5:14-8:50).
- Q4a, routers. Loss order: frozen = learned < dense < random. The slide calls learned = frozen
  the main surprise. A random router also splits gradient 1/4 to each expert (V14 9:21).
- Q4b, router fixes over a router-lr sweep (28 runs, best points): load-balance loss 2.869,
  quantile 2.894, cloned experts 2.914, unit combine weights 2.945. Unit weights are worse than no
  fix (Quiz p27; V14 10:55-12:59).
- Q5, plain learned top-1 router. Load is badly unbalanced on every layer with no depth trend
  (expert-load CV 0.15 to 1.73). Router entropy falls with depth, from about 0.6-0.8 to about 0.13
  at layer 8 (Quiz p30-34).
- Q6, equal compute or unique parameters. Dense wins. Looping penalty with R loops: 0.04 (R=2),
  about 0.066 (R=3), 0.13 (R=6), near 0.02 per loop. Four experts give -0.040 (2.932 dense 34.6M
  to 2.892 MoE with 100.7M stored), about 0.02 per doubling of experts (Quiz p39-40).
- The review adds, as an illustration from Tian et al.'s activation ratio law, that matching an
  MoE can take a dense baseline 4x the compute, and that MoE efficiency grows with budget
  (V14 17:16-21:24).

## Papers

Tier A: >= 100 citations, or peer-reviewed with >= 30 per year. B: peer-reviewed at a recognised
venue, or preprint with >= 20. C: the rest. Counts from Semantic Scholar, 2026-12-28.

| Paper | Course uses it for | What the paper shows | Tier (cites) |
|---|---|---|---|
| [Telgarsky 2016](https://arxiv.org/abs/1602.04485) | depth separation | existence of deep nets no shallow small net approximates | A (769) |
| [Montufar 2014](https://arxiv.org/abs/1402.1869) | region counts | regions can grow exponentially in depth (abstract) | A (1526) |
| [Eldan, Shamir 2016](https://arxiv.org/abs/1512.03965) | 2 vs 3 layers | exponential width separation (abstract) | A (836) |
| [Yarotsky 2017](https://arxiv.org/abs/1610.01145) | lower bounds | deep ReLU nets approximate smooth functions more efficiently (abstract, intro) | A (1690) |
| [Hanin, Rolnick 2019](https://arxiv.org/abs/1901.09021) | regions in practice | regions linear in neurons at init and nearly so after MNIST training | A (310) |
| [Rahaman 2019](https://arxiv.org/abs/1806.08734) | spectral bias | low frequencies learned first (abstract, selected lines) | A (3153) |
| [Kaplan 2020](https://arxiv.org/abs/2001.08361) | shape is flat | few percent change across shapes at fixed size | A (10219) |
| [Zagoruyko 2016](https://arxiv.org/abs/1605.07146) | wide nets | wide shallow ResNets match or beat very deep ones | A (9599) |
| [Tan, Le 2019](https://arxiv.org/abs/1905.11946) | compound scaling | scale depth, width, resolution together (abstract) | A (29099) |
| [Tay 2022](https://arxiv.org/abs/2109.10686) | depth downstream | shape matters for transfer, deep-narrow preferred | A (171) |
| [MobileLLM 2024](https://arxiv.org/abs/2402.14905) | small deep LMs | deeper beats wider below 1B (selected sections) | A (431) |
| [Switch 2022](https://arxiv.org/abs/2101.03961) | MoE routing | top-1 MoE speedups; precision and init stability fixes | A (5917) |
| [Roller 2021](https://arxiv.org/abs/2106.04426) | hash routing | fixed routing competitive with learned | A (350) |
| [Fan 2024](https://arxiv.org/abs/2402.13089) | frozen router | X report frozen matches learned on GPT2-small scale | B (24) |
| [DeepSeekMoE 2024](https://arxiv.org/abs/2401.06066) | expert design | fine-grained plus shared experts (abstract) | A (1463) |
| [Tian 2025](https://arxiv.org/abs/2507.17702) | MoE efficiency | efficiency leverage laws over 300+ models | A (52) |
| [Yang 2018](https://arxiv.org/abs/1711.03953) | softmax bottleneck | MoS improves LSTM language models | A (461) |
| [Kanai 2018](https://arxiv.org/abs/1805.10829) | sigsoftmax | higher output rank, small gains | B (83) |
| [Godey, Artzi 2026](https://arxiv.org/abs/2603.10145) | gradient bottleneck | X report low-rank heads lose most gradient and train slower | B (12) |
| [Bhojanapalli 2020](https://arxiv.org/abs/2002.07028) | head rank | small heads limit attention; fixed head size helps | A (171) |
| [Sanford 2023](https://arxiv.org/abs/2306.02896) | sparse averaging | transformers logarithmic, RNNs polynomial (abstract) | A (184) |
| [Jelassi 2024](https://arxiv.org/abs/2402.01032) | copying | 2-layer transformers copy long strings (abstract) | A (304) |
| [Liu 2023](https://arxiv.org/abs/2210.10749) | automata shortcuts | shallow shortcuts exist, fail off distribution | A (345) |
| [Li 2024](https://arxiv.org/abs/2402.12875) | CoT power | CoT adds circuit depth (abstract) | A (370) |

Not opened: the Merrill and Sabharwal papers, and the classic universal approximation papers
(Cybenko, Hornik, Leshno, Pinkus), which the slides cite by name.

## Where the course and the papers disagree or stay open

- Depth vs width. Kaplan finds shape barely matters for pretraining loss. Tay and MobileLLM find
  depth helps downstream and in small models. WRN finds width better in vision. The class sweep
  finds extra width costs more than extra depth, only at the extremes.
- Theory vs practice. Depth can give exponentially many regions, but measured nets give about one
  per neuron. No result here says when training can reach the deep construction.
- Routers. The class expected learned routing to beat frozen and found them equal. Fan finds the
  balance loss irrelevant under sequence-level routing; the class finds it the best fix. Roller
  finds hash routing ahead at 1x64 and 1x128 and behind at 5x16. Frozen-router evidence is all small scale.
- Heads. Kanai reports small gains from sigsoftmax with LSTMs; the class finds none. The gradient
  bottleneck is measured for vocabularies far larger than the rank, and its depth effect is noted
  as a possible confound.
- Automata. Liu's accuracies are best of 20 runs, so they show reachability, not reliability.
- Class results are single seed, one data set and one schedule, under 1B parameters.
