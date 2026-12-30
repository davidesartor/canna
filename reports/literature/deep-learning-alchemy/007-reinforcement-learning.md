# Reinforcement learning: noise, off-policy corrections, evaluation

Sources: lecture 12 [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf),
[video](https://www.youtube.com/watch?v=k-8TGrhPOWY) (V), assignment
[a7](https://deep-learning-alchemy.github.io/assets/assignments/a7_exotic_rl.pdf) (A7), quiz
[answer slides](https://deep-learning-alchemy.github.io/assets/quizzes/reinforcement_learning_answer_slides.pdf)
(Quiz).

## Main points

- Policy gradients are very noisy. At the usual 2K state-action pairs, repeated estimates on
  MuJoCo Humanoid barely agree with each other or with a 10M-sample reference (Ilyas et al.).
- Batch size and learning rate stay coupled, as in pre-training: the best rate rises with batch.
- At a fixed environment budget a small batch won (16 to 32 episodes), despite the noise (Quiz).
- Baselines cut variance without bias, but only on-policy. Off-policy, a mismatch between sampler
  and learner adds a drift term that score centering targets.
- A fixed learning rate took larger steps in function space in deeper policies (Quiz).
- EMA and weight interpolation gave no gain in the class runs.
- The class asks for 3 or more seeds and a tuned learning rate for every variant (A7).

## Setting and estimator (L12 s6-s9, s20-s42)

- Three differences from supervised training: high gradient variance, a sampler that may not be the
  learner (precision, engine, staleness), and a proxy reward that can be exploited.
- Policy gradient: grad E[R] = E[R grad log p(x)]. p is the policy, x a sample, R its return.
- Baseline C: E[(R - C) grad log p] has the same mean because E[grad log p] = 0. C near E[R] is near
  optimal, though not exactly optimal (V 27:24-28:24). Leave-one-out means (RLOO) are enough for LLM
  RL (V 30:30-31:30). GRPO adds division by the reward std and length normalisation (V 40:20).
- Value networks: sharing a trunk with the policy saves features but the two objectives interfere.
  Phasic Policy Gradient alternates phases and beats PPO on Procgen (V 32:06-34:41).
- GAE(lambda) blends bootstrapped and full returns: less variance for some bias (L12 s39). The GAE
  paper finds lambda in about 0.92-0.99 and gamma in 0.96-0.99 best on its 3D biped.

## Off-policy learning (L12 s45-s56)

- Importance sampling reweights by w = p_learner / p_sampler. It is unbiased but w can be huge.
- Clipping w (truncated IS, CISPO) or PPO's min/clip bounds variance at the price of bias. In the
  PPO paper, clipping at 0.2 scores 0.82, 0.1 scores 0.76, 0.3 scores 0.70, no clipping -0.39.
- DAPO raises only the upper bound, so rare tokens can still gain probability (L12 s50). The lecture
  quotes a change of eps from 0.2 to about 0.26.
- Off-policy, a baseline is no longer free: it shifts the mean gradient by E_sampler[C grad log p].
  The score centering paper calls the reward-mean part of this "drift". It pulls the learner toward
  the sampler, and the sampler is then synced from the learner, so the error compounds.
- Fix: subtract the sampler-mean score, giving Cov(reward, score). Still biased (L12 s53-s55).
- Its authors report it matches or beats importance sampling under quantisation on 0.6B-30B models
  (L12 s56). The lecturer says to take the figure with "a grain of salt" (V 55:41-56:12).

## Exploration and reward hacking (L12 s59-s85)

- Tools: count bonuses, curiosity (prediction error, which a "noisy TV" traps), entropy bonus,
  skill diversity, and pretraining as exploration (V 66:11). Cui et al. report that entropy
  collapses early in LLM RL and performance saturates with it.
- Gao et al.: optimising a proxy reward model raises the true ("gold") score, then lowers it. Bigger
  reward models peak later and higher. A KL penalty did not move the frontier of gold score against
  KL distance; it acted like early stopping, and the authors say this may depend on hyperparameters.
- Pan et al.: more capable agents often exploit a wrong reward more, sometimes as a sharp threshold.

## Quiz and assignment results

A7 setup: PPO-style training of MuJoCo Humanoid for 5M steps; the score is true forward progress,
which the agent never sees. A 5x5 gridworld covers reward hacking. These are small class runs,
mostly 3 seeds.

- **Batch (Q1a, Quiz p4-p5).** Best rate per batch: progress peaks around batch 32 in the assignment
  (3 seeds, 1400 to 2300 at batch 32) and at 16 in the wider key: 8 to 256 give 1407, 2191, 1831,
  1691, 1347, 1070. Intuition "very noisy, so use a large batch" failed at a fixed budget.
- **Learning rate (Q1b, p8-p9).** The best rate moves up with batch: 3e-5 at batch 16, 1e-4 at 32
  and 64. At the grid's ends the best value sits on an edge, so those rows are not settled.
- **Start noise (Q2, p11-p15).** Training at noise 0.1 instead of 0.01 helps at test noise up to
  0.2. It did not help against a sudden mid-episode shove (mean 715 against 695). Training at 0.3
  never learned to walk.
- **Hacking (Q3, p17-p19).** With the coin worth 0.4 instead of 0.2, seeds drop to zero true return
  by about 15k steps. A KL penalty of 0.1 fails (0.06 of episodes reach the goal); 0.3 and 1 hold
  (0.87, 0.90). Penalty 0.1 was enough for coin 0.2 (0.93).
- **Step size (Q4a, p21-p23).** Controlling the rate to a KL-per-update target, progress is about
  flat across targets and breaks at 0.005.
- **Depth (Q4b, p25-p26).** At a fixed rate, KL per update rises from about 0.023 at 1 block to
  about 0.065 at 4. The adaptive recipe fair() (zero-init each residual block output, hold KL near
  0.02) stays near 0.025-0.03. Untuned depth 8 reaches 795. Progress at 4 blocks, 3 seeds, is not
  clearly separated; the clear effect is on the step size.
- **Averaging (Q5, p28-p33).** No loss barrier between forks of one run (independent seeds have
  one), but the average does not beat its ends. EMA 0.9 is neutral: 947 raw against 956 at 3e-4.
  It does not rescue a rate that is too high (540 with EMA at 1e-3; 1671 raw at 1e-4).
- **Ranking (Q6, p37-p44).** Tuned batch and rate (2260) beat averaging (1600), untuned depth 8
  (795) and start noise 0.3 (19). Lesson given: tune strong baselines first; conclusions do not
  always carry across domains.

Evaluation practice (A7 p1): at least 3 seeds, show the spread, keep collapsed runs, search at least
three learning rates per variant and extend if the best is at an end. "An untuned comparison may
show the opposite of the truth." The surrogate loss does not track performance.

## Papers

Counts from Semantic Scholar, 2026-12-28. Only the parts needed here were read.

| Paper | Course uses it for | What the paper shows | Tier (cites) |
|---|---|---|---|
| [Ilyas 2018](https://arxiv.org/abs/1811.02553) | gradient noise | gradients poorly correlated; surrogate and value fits diverge from theory | B (54) |
| [Schulman PPO](https://arxiv.org/abs/1707.06347) | clipping | clipping table above | A (35714) |
| [TRPO](https://arxiv.org/abs/1502.05477) | trust region | KL-bounded updates (abstract only) | A (8784) |
| [GAE](https://arxiv.org/abs/1506.02438) | advantage estimate | variance/bias trade-off | A (5695) |
| [PPG](https://arxiv.org/abs/2009.04416) | value network | phased sharing helps sample efficiency | A (222) |
| [SAC](https://arxiv.org/abs/1801.01290) | noisy curves | maximum-entropy actor-critic (abstract only) | A (13798) |
| [DAPO](https://arxiv.org/abs/2503.14476) | clip bounds | Clip-Higher and other LLM RL fixes | A (3648) |
| [GSPO](https://arxiv.org/abs/2507.18071) | length-normalised weights | sequence-level ratios; stabler MoE RL (skimmed) | A (925) |
| [MiniMax-M1](https://arxiv.org/abs/2506.13585) | clipped IS | CISPO clips weights, not token updates | A (281) |
| [Score centering](https://arxiv.org/abs/2609.20807) | off-policy drift | drift analysis and fix | B (33) |
| [Arnal 2025](https://arxiv.org/abs/2506.20520) | off-policy baseline | off-policy gains from stressing positive rewards | B (39) |
| [Gao 2022](https://arxiv.org/abs/2210.10760) | hacking scaling laws | as above | A (1674) |
| [Pan 2022](https://arxiv.org/abs/2201.03544) | capability and hacking | as above | A (499) |
| [Singhal 2023](https://arxiv.org/abs/2310.03716) | length bias | much of RLHF reward gain is length | A (371) |
| [Pathak 2017](https://arxiv.org/abs/1705.05363) | curiosity | prediction-error bonus (not re-read) | A (3313) |
| [Burda 2018](https://arxiv.org/abs/1808.04355) | noisy TV | curiosity study, TV distractor | A (823) |
| [Cui 2025](https://arxiv.org/abs/2505.22617) | entropy collapse | entropy-performance law, Clip-Cov and KL-Cov | A (546) |

## Where the course and the papers disagree or stay open

- Batch size. Ilyas finds usual sample counts far too small for an accurate gradient. The class
  finds small batches best at a fixed budget. These measure different things. Ilyas also reports
  that better gradient estimates can need lower rates and can give degenerate behaviour.
- KL penalty. Gao finds it changes nothing on the gold-score frontier. In the class gridworld a
  large enough penalty keeps the task solved. Stopping earlier might do the same there; not tested.
- Weight averaging. The assignment states that it works in pre-training (A7 p6), but it gave no
  gain in these RL runs (EMA 0.9 only, 3 to 6 seeds).
- Score centering rests mainly on one recent preprint and the authors' own experiments.
