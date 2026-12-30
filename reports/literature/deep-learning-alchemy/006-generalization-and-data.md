# Generalization and data

Sources: lecture 10 ([slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf),
[video](https://www.youtube.com/watch?v=cCh44Igvlro)), lecture 11
([slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf),
[video](https://www.youtube.com/watch?v=OonbF37KGXA)), quiz review
([video](https://www.youtube.com/watch?v=PNyhoHuoVSo)),
[assignment 6](https://deep-learning-alchemy.github.io/assets/assignments/a6_generalization.pdf),
quiz [answers](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)
and [prediction](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_prediction_quiz.pdf),
blog hinton93-mdl.

"Quiz" numbers are class-scale runs on DNA (small models, 30.72M training tokens, repeated data).
They are not published results. L10 40:36 means lecture 10 video at that time; s is a slide.

## Main points

- With unlimited fresh data, train loss equals test loss and there is nothing to overfit (L10 s6).
  Most of the lecture's measured gains are for the other case: a fixed corpus, repeated.
- Data-limited, the best recipe uses weight decay about 3.2, over 30x the usual 0.1. With ensembling
  it reaches an asymptotic loss of 3.17, against 3.43 (decay alone) and about 3.75 (standard) (L10).
- Ensembling lowers the asymptote. Averaging members that differ only in data order gives almost all
  of the gain. Distilling 8 members into one model keeps most of it (L10 s52, s79).
- In the quiz, EMA of weights with a constant LR gave the lowest loss of the schedule study
  (1.2529), below every tuned decay schedule (1.2565) (Quiz p45, p50).
- Tuned LR changes the schedule answer: only a short decay (about 5% of steps) is then needed, and a
  constant LR barely overfits as epochs grow (Quiz p30, video 12:37).
- The lowest pretraining loss does not give the best model after fine-tuning (L10 s106-107).
- Forgetting during fine-tuning is mostly removed by replaying old or self-generated data (L10 s109).
- In-distribution and shifted accuracy are usually strongly correlated, with exceptions (L10 s88).
- Parameter count is a poor measure of complexity. Sharpness-based measures did best in one large
  study, but later work disputes how far that holds (L11 s51, s68, s80).

## 1. Data limits and classical theory (L10)

- Text grows about 3% per year, pretraining compute about 5x per year (s8-9).
- Five levers: regularisation, sharpness, description length, less related data, more data (s12-13).
- Linear regression y = w'x + eps, with p features and n samples. OLS is w = (X'X)^-1 X'y for p < n.
  For p > n, gradient descent finds the minimum-norm interpolator. Risk blows up near p = n and falls
  again beyond it: double descent (s15-22, 15:19-17:51).
- Ridge w = (X'X + (sigma²/tau²) I)^-1 X'y is the posterior mean under a prior N(0, tau² I), with
  noise variance sigma². Tuned ridge makes the loss fall monotonically with model size (s23-24).
- When it fails: monotonicity is proven for isotropic linear regression only. Nakkiran et al. give a
  non-Gaussian counterexample, so it is not universal.

## 2. Data-constrained pretraining (L10)

- Setup: 200M DCLM tokens, AdamW, default model 300M (30x over the Chinchilla ratio) (s28).
- Loss falls up to about 8 epochs (about 5.0 to 3.8), then rises, back to about 5.0 at 128 (s31).
  Adding parameters with tuned epochs barely helps (s32).
- Tuning everything jointly moves the best weight decay to about 3.2 (s36-38, 26:04).
- Fit: L(N) = 0.05 / N^1.02 + 3.43, with N the parameter count. Chinchilla's parameter exponent is
  0.34. An exponent of 1 was predicted by Bahri et al. (s39-42).
- Open: the instructor asks whether this large decay is regularisation or only faster optimisation
  through the LR and decay tradeoff (s45, 28:45-29:47).

## 3. Ensembles, dropout, distillation (L10)

- Average logits of members with different init and data order (s47). At fixed total parameters,
  five small models beat one 5x larger, only when over-parameterised; at 150M they did not (s48).
- Ensemble loss follows a power law in the member count K, towards a lower asymptote (s49).
- Why: "multi-view" data. Each run learns some of the useful features; averaging keeps more (s50).
- Hyperparameters tuned for the ensemble use more epochs and less decay (32 and 0.8, asymptote
  3.27, against 16 and 1.6, 3.34) (s51).
- Data-order seed alone gives almost the whole benefit (fitted asymptote 3.34, both seeds 3.32);
  init seed alone gives less (3.38) (s52). Dropout is a cheap surrogate (s53).
- K to infinity then N to infinity: 3.17 against 3.43 (s55-59). The baseline needs about 5x more
  data to match ensembling at 200M, a similar factor at four data scales (s74-75).
- Distillation: an 8-ensemble into one 300M model keeps most of the gain (paper: 83%). So the gain is
  not only capacity (s79-80).
- Self-distillation beats its teacher (3.43 against 3.71; the best single regularised model is
  3.59), with about 1 real to 3 synthetic tokens. Iterating stops helping
  after about 3 rounds (untuned). It is about as good as a 2-ensemble and does not add to an infinite
  ensemble (s82-85, 45:17-50:27). Rephrasing data lowers the asymptote too (47:48).

## 4. Shift and fine-tuning (L10)

- ID and OOD scores lie on one line across many models (Recht 2019, Miller 2021). Validation loss
  tracks ARC Easy, PiQA and SciQ, but benchmarks still move when loss has levelled (s88-89).
- Exception: iWildCam, where pretrained models sit on a different line. Diversity of pretraining data
  matters most there (s111-114).
- A pretrained model acts like a mixture f(y|x) = sum_i alpha_i(x) f_i(y|x) over sources i, with
  input-dependent weights alpha_i. Fine-tuning reweights it (s93-97).
- Text pretraining multiplies Python fine-tuning data by about 1000x when Python data are tiny. The
  factor vanishes as target data grow (s99). A better base model improves the fine-tuning slope
  (s100). Data-efficiency tricks also apply: an 8-ensemble on 4B tokens averages 40.6% on three math
  benchmarks, against 39.2% for standard training on 73B and 30.6% on 4B (s101).
- Schedules: under one decay over both stages, stage-2 data are seen at tiny LR, so put them early
  (s103). With warmup-stable-decay (WSD), most progress comes in the decay, so put target data there
  (s104). Released models are already decayed and lack optimiser state: rewarm and decay again, at a
  small price (s105, 70:35-71:05).
- Fine-tunability: higher pretraining LR gives flatter models that fine-tune better, at a "huge
  price" in pretraining loss (s106; about 3.41 to 3.47 for fine-tuning loss about 2.59 to 2.50, by
  eye). Muon reaches lower pretraining loss, but past a data budget (9.6B tokens up in the figure)
  AdamW checkpoints give the better learning-forgetting front (s107).
- Forgetting: replaying original or self-generated data mostly removes it (s108-109). Slide 110 says
  forgetting is mostly induced by capacity. The video (73:43) stresses optimisation instead.

## 5. Description length and architecture (L11)

- Shannon: H(P) <= E|code(x)| <= H(P) + 1. A wrong model Q costs H(P,Q) - H(P) = KL (s16-22).
- K(x) is the shortest program printing x, and H(P) <= E K(x) <= H(P) + K(P) + O(1) (s27-35).
- Solomonoff is Bayes over programs h with prior 2^-K(h). Its excess loss per sample is about K(P)/n
  for n samples. That is much faster than measured exponents (about 0.23, so halving error needs 16x
  data). It is not computable (s42-45, 28:56).
- MDL: minimise H(P,Q_h) + K(Q_h). With a Gaussian code this is loss plus weights²/2, i.e. weight
  decay (s46-48). Hinton and van Camp: only the ratio of noise to weight variance matters; choose it
  on validation. Noisy weights cost KL(Q||P). On their tiny task: relative error 0.286, against 0.967
  unpenalised and 0.317 for the best decay. They note that their shortest code was a useless
  near-constant predictor.
- Maximise computation at fixed description length, e.g. by looping layers (s52-53). Looping hurts
  with one pass over data (class runs: +0.04 NLL for 2 loops, +0.13 for 6); with repeated data the
  best loop count grows with compute, a 2.2x compute gain in Chen et al. (s55-57).
- MoE goes the other way: it helped in one pass (-0.04 NLL, class run) but tolerates repeated data
  worse than dense (s58-60). The instructor calls
  the evidence limited.
- With little data: smaller vocabulary, pause tokens, chain of thought (s63-65). Mostly predictions.

## 6. Sharpness (L11)

- Correlations with generalisation (Jiang et al.): sharpness magnitude 0.516, Frobenius norm over
  margin 0.381, PAC-Bayes 0.360, path norm 0.305, gradient noise 0.292, cross-entropy 0.147,
  parameter count -0.15 (s68).
- Argument: a flat minimum needs fewer bits to describe (s69-73).
- Ways to flatten: small batch, high LR, SAM (s74). Small batch also helps in one-pass and infinite
  compute regimes; tune Adam beta2; too small can hurt (s75-77). Gradient descent holds sharpness
  near 2/eta, with eta the LR (54:36).
- When it fails: SAM's worst-case sharpness differs from what stochastic SAM penalises (s79, Wen).
  Rescaling weights changes sharpness without changing the function (Dinh). Andriushchenko et al.
  find weak or negative correlations (s80).

## 7. Data filtering and augmentation (L11)

- Data-limited, keep everything. CLIP on a 128M pool: after about 450M samples seen, no filtering
  beats LAION filtering repeated (about 40 against 36 at 640M, by eye). For LMs on a 670M-token
  pool, the unfiltered pool wins for models of 330M and up after many epochs (s83-84).
- Augmentation adds no information, yet helps. So networks are not optimal compressors (s86-87).
  It allows much longer training without overfitting; mixup, AutoAugment, invariances (s88-93).
- A spectral contrastive loss equals a low-rank approximation of the augmentation graph (s94-102).

## Quiz and assignment results

Assignment 6: DNA, 19-token vocabulary, 1,000 validation chunks, 8 blocks of width 512, AdamW peak
LR 0.003, decay 3.2, batch 64, linear decay to 0, 32 epochs (A6 p1-2). Validation is reused for
selection, so numbers are optimistic. Ties are differences below 0.001 NLL (Quiz p2).

- Do MoE experts help? No, the dense model (1 expert) was best without extra regularisation. Full
  attention residuals helped (p3-8).
- Does attention dropout 0.05 help? For one model yes (gain about 0.0027), for a 10-ensemble no
  (0.0005). Fits: 1.25282 + 0.0092 K^-1.02 without, 1.25255 + 0.0068 K^-1.01 with (p10).
  Averaging several dropout masks at inference only tied (p9-14).
- Stochastic depth 0.05 helped one model by about 0.0018 and added nothing to dropout or a
  5-ensemble (p15-17). Intuition "regularisers stack" was wrong.
- Fine-tuning source (LR 0.003, 16 passes): at 30 samples, nucleotide noise (1.399) beat scratch
  (1.682) and text pretraining DCLM (2.416). At 30,000 samples, scratch (1.2636) edged noise
  (1.2676) and DCLM (1.2649). Related DNA favoured the lowest LR, 1e-5 (p19-23). Lower pretraining
  loss did not mean lower fine-tuning loss.
- Schedule at default LR 0.003, best by epochs: 16 and 32 linear, 64 WSD 50%, 128 WSD 20%, 256 WSD
  10-20% (p26). WSD % is the share of post-warmup steps spent decaying. Linear at 256 epochs: 1.38
  against about 1.265. Constant was worst at short horizons (about 1.30 at 16 epochs).
- Schedule with tuned LR: constant or 5-20% decay won, all within about 1.256-1.273; tuned linear is
  about 1.273 at 256 epochs, not 1.38 (p30). Decay causes late overfitting here, but a little decay
  reaches lower loss (video 12:37-13:39).
- Batch size (LR and decay scaled by sqrt(B/64), 32 epochs): about 1.262 at 16 and 64, 1.270 at
  256, 1.296 at 1024, 1.39 at 4096 (p32). Beta2 was not tuned. The literature figure (p33, also
  L11 s77) has Muon lowest and most tolerant of large batch.
- Optimisers, tuned LR: Muon 1.2602, SAM 1.2637, AdamH (hyperball, no decay) 1.2718, against
  AdamW 1.2618 (p35, p50). AdamW with decay 0.1 gave 1.406 and with 3.2 gave 1.263: in this
  repeated-data setting decay mattered far more than the optimiser (p36).
- EMA (beta 0.99, bias-corrected, evaluation only), constant and EMA LR tuned (all chose 3e-4), 3
  seeds; linear rows from p30 (p40-46):

| Run (tuned LR) | Loss | Top eigenvalue at 32 epochs (LR 0.003) |
|---|---|---|
| Constant, 32 epochs | 1.2632 | 15,467 |
| Constant, 256 epochs | 1.2627 | |
| Linear, 32 epochs | 1.2608 | 100,962 |
| Linear, 256 epochs | about 1.273 | |
| EMA, 32 epochs | 1.2554 | 6,832 |
| EMA, 256 epochs | 1.2529 | |

  The instructor believes EMA beating all WSD configurations is not a known literature result
  (video 20:49-21:19).
- Summary ranking (p50): related DNA then fine-tune 1.2295, EMA 1.2529, WSD 5% 1.2565, attention
  dropout 1.2594, Muon 1.2602, dense baseline 1.2618. More related data beat every trick.

## Papers

Citations: Semantic Scholar, 2026-12-28. Tier A: 100+ citations, or peer-reviewed with 30+ a year.
B: peer-reviewed with recognised venue, or preprint with 20+. C: the rest.

| Paper | Course use | What the paper shows | Tier (cit.) |
|---|---|---|---|
| [Hastie](https://arxiv.org/abs/1903.08560) | double descent theory | Min-norm risk diverges at p/n = 1; optimal ridge smooths it (abstract, intro) | A (973) |
| [Kim](https://arxiv.org/abs/2509.14786) | main L10 results | Decay up to 3.2; asymptote 3.43, 3.17 with ensembles; 17.5x on math | A (45, ICLR) |
| [Hernandez](https://arxiv.org/abs/2102.01293) | transfer | About 1000x data multiplier at 3e5 chars, 40M model; shrinks with data; pretraining can "ossify" weights | A (372) |
| [Muennighoff](https://arxiv.org/abs/2305.16264) | repetition | Up to 4 epochs is near fresh data; value of repeats decays to zero; 400+ runs | A (572) |
| [Belkin](https://arxiv.org/abs/1812.11118) | double descent | Curve for random features, nets, forests (abstract, intro) | A (2315) |
| [Nakkiran](https://arxiv.org/abs/2003.01897) | tuned ridge | Monotone for isotropic linear regression, not in general; helps CNNs empirically | A (164) |
| [Jiang](https://arxiv.org/abs/1912.02178) | measures | 10,000+ CNNs, 40 measures; sharpness and optimisation measures best; spectral bounds anti-correlated | A (790) |
| [Dziugaite, Roy](https://arxiv.org/abs/1703.11008) | PAC-Bayes | Non-vacuous bounds on binary MNIST (0.161-0.223); vacuous (1.352) on random labels | A (1020) |
| [Miller](https://arxiv.org/abs/2107.04649) | ID-OOD line | Linear relation on probit scale, also during training; weaker on some shifts | A (388) |
| [Wortsman, WiSE-FT](https://arxiv.org/abs/2109.01903) | shift | Interpolating zero-shot and fine-tuned weights: +4 to 6 points under shift, +1.6 on ImageNet; EMA also reaches that frontier | A (1249) |
| [Lakshminarayanan](https://arxiv.org/abs/1612.01474) | ensembles | Deep ensembles are well calibrated and more uncertain off-distribution; M = 5 recommended | A (10079) |
| [Allen-Zhu, Li](https://arxiv.org/abs/2012.09816) | multi-view | CIFAR-100 WRN-28-10: 81.5 single, 84.7 ensemble, 83.8 distilled, 83.6 self-distilled | A (512) |
| [Gerstgrasser](https://arxiv.org/abs/2404.01413) | synthetic data | Replacing data each generation collapses; accumulating real plus synthetic does not | A (245) |
| [Dohmatob](https://arxiv.org/abs/2410.04840) | synthetic data | In regression theory even 1% synthetic data can cause "strong collapse" | A (90, ICLR) |
| [Marek](https://arxiv.org/abs/2605.26097) | forgetting | Marek et al. report replay nearly removes forgetting; it persists near capacity; high pretrain and low fine-tune LR help | C (15) |
| [Watts](https://arxiv.org/abs/2605.02105) | flatness | Watts et al. report SAM, higher LR, short decay trade pretrain loss for less forgetting (SAM up to 80% less) | C (17) |
| [Li](https://arxiv.org/abs/2611.03633) | Muon vs Adam | Li et al. report Muon's fine-tuning edge reverses past a data budget, earlier in larger models (abstract, intro) | C (2) |
| [Jha](https://arxiv.org/abs/2609.11917) | MoE | Jha et al. report MoE degrades at 4x repeats, dense at 8x; dropout and masking help, decay barely | C (4) |
| [Shen](https://arxiv.org/abs/2607.16097) | base model slope | Shen et al. report RL slope rises about linearly with pretraining tokens, chess (abstract) | C (7) |
| [Han](https://arxiv.org/abs/2603.23562) | synthetic data | Han et al. report log-linear gains from synthetic QA plus documents (abstract) | B (2, EMNLP) |
| [Mohri](https://arxiv.org/abs/2605.19407) | filtering | Mohri et al. report that with enough compute no filter is best (abstract) | C (10) |
| [Goyal](https://arxiv.org/abs/2404.07177) | filtering | Curation depends on compute; repeated clean data loses value (abstract) | A (112) |
| [Chen](https://arxiv.org/abs/2609.19107) | looping | Chen et al. report looping regularises with repeated data (abstract) | C (11) |
| [Andriushchenko](https://arxiv.org/abs/2302.07011) | sharpness | Adaptive sharpness correlates poorly, sometimes negatively with OOD error (abstract) | A (121) |
| [Hinton dropout](https://arxiv.org/abs/1207.0580) | dropout | 50% dropout: MNIST errors 160 to about 130; TIMIT 22.7% to 19.7% | count not checked |
| [Wen](https://arxiv.org/abs/2211.05729) | SAM | Worst, ascent and average sharpness differ; stochastic SAM penalises the average one (abstract) | count not checked |

## Where the course and the papers disagree or stay open

- Is large weight decay regularisation or faster optimisation? The instructor leaves it open (L10 s45).
- Decay versus constant LR: the lecture favours decay (s104), the quiz's best runs are constant LR
  with EMA. The quiz is small, data-limited, three seeds. On fresh data the order reverses: EMA at
  constant LR ends 0.014-0.087 behind linear decay
  ([003](003-loss-landscape-and-schedules.md), Q3a).
- Repeats: Muennighoff's law never turns down with more epochs; Kim sees loss rise past about 8 and
  dropped overfit runs from the fit of that law.
- Capacity: slide 110 says forgetting is mostly capacity; the video stresses optimisation. Marek
  reports both: replay nearly removes it, and it persists when capacity is tight.
- Synthetic data: self-distillation helps (Kim) and accumulation is safe (Gerstgrasser), yet
  Dohmatob proves collapse for any fixed synthetic share. The settings differ.
- Sharpness predicts generalisation in Jiang, poorly in Andriushchenko; Dinh shows it depends on
  parameterisation. In the quiz, EMA was flattest and best, but linear was sharper than constant at
  similar loss.
- Ensembling gains are measured in the over-epoched regime. Part of their benchmark advantage may
  come from that (L10 55:36). The course gives no fresh-data measurement
  of ensembles.
