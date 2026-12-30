# Signal propagation, residuals, normalisation and time mixing

Sources: L7 "Signal propagation and residual connections"
([slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf),
[video](https://www.youtube.com/watch?v=QLb1KU19C0Y)), L8 "Time mixing: LSTMs, attention and SSMs"
([slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf),
[video](https://www.youtube.com/watch?v=9lrkGaHZbJk)), stability quiz
([questions](https://deep-learning-alchemy.github.io/assets/quizzes/stability_prediction_quiz.pdf),
[answers](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf),
[review video](https://www.youtube.com/watch?v=k5J1pvMsSdQ)),
[A4](https://deep-learning-alchemy.github.io/assets/assignments/a4_architecture1.pdf).

Citations: (L7 s12) is slide 12 of lecture 7, (L7 23:10) is the video, (Quiz p7) is the answer
slides, (QV 4:00) the review video, (A4 p2) the assignment.

## Main points

- Keep the skip path a clean identity. Scaling or gating it broke CIFAR ResNet-110; pre-activation
  took a 1001-layer ResNet from 7.61% to 4.92% error (L7 s10-11; He et al. 2016).
- Pre-norm is the safe default. Post-norm gives small early-layer gradients at init and hurt the
  course's small transformer by about 0.22 in loss (L7 s28-29; Quiz p5, p11).
- Without normalisation or scaling the residual variance grows like 2^l. A branch scale of
  1/sqrt(depth), or a learnable scale starting at 0, trains 1000-layer image nets (L7 s25-27).
- Deep LLMs use depth unevenly: past layer ~18, dropping any one layer barely moves MMLU (L7 s17).
- Softmax attention forms sinks because each row must sum to one. Unnormalised sigmoid attention
  has a 0.4-2.5% sink against 18-45% for softmax, at about the same loss (L8 s34; Gu et al.).
- A sigmoid gate on the attention output cuts sinks and massive activations, gives lower loss at
  scale and tolerates a higher lr (Qiu et al. 2025).
- QK-norm stops attention-logit growth and allows training over three orders of magnitude of lr.
  It does not remove the other sources of lr sensitivity (Wortsman et al. 2023).
- In recurrence, gates must depend on the input. A fixed write gate lost 0.2 in loss to the GRU's
  learned gate (Quiz p38).

## Residual connections
**Argument (L7 s7-10; 5:14-10:52).** Deeper plain nets had higher *training* error (34 vs 18
layers). He et al. say this is neither overfitting nor obviously vanishing gradients. The fix is
x_{l+1} = x_l + F(x_l). Then x_L = x_l + sum_i F(x_i), so signal and gradient have a direct path.
ResNet-34 reaches 25.0% top-1 error against 27.9% for ResNet-18 (L7 s8).

**Touching the skip (L7 s11; 11:53-13:24).** A constant scale lambda on the skip multiplies the
identity path by lambda^(L-l). CIFAR-10 error of ResNet-110, baseline 6.61:

| change | error % |
|---|---|
| skip x0.5 | fails |
| skip x0.5 and branch x0.5 | 12.35 |
| exclusive gate, bias -6 / -7 | 8.70 / 9.81 (bias 0 to -5 fails) |
| gate on skip only, bias 0 / -6 | 12.86 / 6.91 |
| 1x1 convolution on skip | 12.22 |
| dropout 0.5 on skip | fails |
Gating works only when it starts almost as the identity.

**Course's own transformer (L7 s12; 13:24-14:56), a small class-scale run.** Validation loss at
peak lr 0.003 / 0.03: baseline 2.93 / 3.02; skip x0.5 3.23 / 3.18; skip x2 2.95 / 3.00; Gaussian
noise std 1 on the residual path 2.97 / 3.00. Scaling the skip down hurts most. The effects are
much weaker than in He et al., and noise barely matters.

**Short paths (L7 s14-17; 17:59-22:37).** A residual net behaves like an ensemble of paths. Most
gradient flows through paths of 5-15 blocks (Veit et al.). In DeepSeek-7B, Qwen3-8B and
LLaMA2-13B, removing one late layer barely changes MMLU. The lecturer calls it the "curse of depth".

**Stream norm (QV 17:17-18:30; Quiz p23, p25).** Residual RMS grows with depth in transformers and
RNNs alike (layer 4 over layer 1: 1.95x and 2.29x; Quiz p8). Fixing the RMS halfway through
training changed the loss by 0.0043. Fixing it at its init values from step 0 stopped training
(loss 6.87 against 2.93).

## Normalisation, branch scaling and initialisation
**Mean field (L7 s21-24; 27:11-38:11).** Push random inputs through a wide random net and follow
their correlation. A slope chi_1 < 1 at correlation one is the ordered phase (gradients vanish);
chi_1 > 1 is chaotic (gradients explode). Init at chi_1 = 1. The depth scale is
xi_c = -1 / log chi_1, and networks train when depth is below about 6 xi_c (Schoenholz et al., MNIST
and CIFAR). Dropout destroys the critical point.

**Variance in a residual stack (L7 s25-26; 40:43-47:54).** With branch scale alpha and unit-gain
branches, Var(x_l) = (1 + alpha^2)^l:
- alpha = 1 with no norm: 2^l.
- norm on the branch input: 1 + l (linear), so later blocks contribute relatively less.
- alpha = 1/sqrt(L): (1 + 1/L)^l, at most about e.
De and Smith, CIFAR-10 test accuracy at depth 16 / 100 / 1000, with tuned hyperparameters:

| residual block | 16 | 100 | 1000 |
|---|---|---|---|
| batch norm | 93.5 | 94.7 | 94.6 |
| no norm, alpha = 1/sqrt(d) | 93.0 | 94.2 | 94.2 |
| no norm, learnable alpha from 0 (SkipInit) | 93.3 | 94.2 | 94.3 |
| no norm, alpha = 1 | 93.0 | fail | fail |
| no norm, alpha = 1/sqrt(2) | 92.4 | 88.9 | fail |
SkipInit without L2 regularisation drops to 89.8 / 91.7 / 92.1 (De and Smith, Table 1).

**Zero-initialised variants (L7 s27, s32; 53:33-54:36).** ReZero is x + a F(x) with a = 0 at init.
Fixup zero-initialises the branch's last layer, adds scalars and shrinks the other layers with depth.
Both are reported to be competitive with normalisation. Not all evidence agrees for transformer LMs:
see the last section.

**Batch norm (L7 s13; Ioffe and Szegedy).** Placement matters. The paper reaches Inception's 72.2%
ImageNet accuracy in 14x fewer steps and ends at 74.8% with a higher lr.

## Pre-norm, post-norm and both
**Forward (L7 s28; 48:25-51:00).** Pre-LN, x + F(LN x), keeps a clean identity; variance grows
like l. Post-LN, LN(x + F), multiplies the identity path by ||x_l|| / ||x_l + F|| at every block,
about 1/sqrt(1 + Var F). Early signal is attenuated again and again.

**Backward (L7 s29-30; 51:32-53:33).** At init, post-LN gradients are far larger in the last layers
than in the first; pre-LN gradients are fairly flat, slightly larger early. Xiong et al. link this
to the need for warmup. In a 130M LLaMA trained by Sun et al., post-LN makes early layers
redundant and pre-LN makes late layers redundant.

**Both (L7 s31; 56:09-58:17).** OLMo 2 and Gemma put norms before and after the branch. The lecturer
says pre against post is "not clearly resolved", and that QK-norm makes post-norm blow up less
readily, though it is still generally worse.

**Measured in the quiz (Quiz p3, p5, p11), 8 small blocks.**
- Activation RMS: flat at 1 with post-norm; grows with no pre-norm (about 0.05 to 0.4); grows to
  about 400 with no residual.
- Activation gradient: post-norm smallest at early layers; no pre-norm largest at early layers; no
  residual about 1e-20 at block 1.
- Loss gain (positive is better): pre-norm +0.105 for the transformer and -0.034 for the RNN;
  post-norm -0.216 and +0.004; RoPE +0.139 and -0.050.
The course's practical rule: add norms where they improve stability, drop them otherwise (QV 26:46).

## Going without skips

With tanh and orthogonal init a 10,000-layer ConvNet trains, but gains nothing past about 1,200
layers and starts close to linear (L7 s40-41; 59:49-67:37). ReLU spreads the Jacobian's singular
values (L7 s39). A 36-block transformer without skips goes from untrainable (loss ~7.5) to 2.79 on
WikiText-103 with E-SPA; the skip baseline is under 2 in the figure. It needs about 5x the
iterations to match pre-LN (L7 s46-47).

## Hyper-connections and attention residuals
**Hyper-connections (L7 s49-56; 72:41-76:46).** Keep n residual streams with a learned n x n mixing
matrix:
x_{l+1} = H_res x_l + H_post^T F(H_pre x_l),
started at the plain pre-norm ResNet. On OLMoE-1B-7B with n = 4: 1.8x faster to the same loss and
0.027 lower training loss at 500B tokens. More streams help more; on OLMo-1B, one stream was slightly
worse than the baseline (L7 s52). Products of unconstrained H_res can reach gains of thousands
(L7 s53; Xie et al.). mHC forces H_res to be doubly stochastic (largest eigenvalue 1). On 27B it is
stable and improves MMLU from 59.0 (baseline) and 63.0 (HC) to 63.4, at 6.7% time overhead.

**Attention residuals (L7 s57-58; L8 0:37-4:17).** Each layer attends over all earlier layer outputs
with a learned query, initialised to uniform weights. It costs memory unless done block-wise. In
the quiz model the final read puts somewhat more weight on later layers (Quiz p29). The course says
the signal theory does not fully predict these designs (L7 s59).

## Recurrence and gating
**Argument (L8 s11-12; 12:38-17:17).** For h_t = tanh(W_x x_t + W_h h_{t-1}),
||dh_t/dh_k|| <= (gamma sigma_max(W_h))^{t-k}, with gamma the bound on the tanh slope. Gradients
vanish or explode. Clipping g -> c g / ||g|| handles explosion only (Pascanu et al., who report low
sensitivity to c). The lecturer calls clipping "sketchy": clipped bad gradients can still give a
loss plateau.

**LSTM and GRU (L8 s13-19; 17:17-30:14).** c_t = f_t * c_{t-1} + i_t * g_t, with forget gate f and
input gate i. Without f the state variance grows. Large sweeps: coupling gates or dropping
peepholes changes nothing; dropping the forget gate or the output tanh hurts a lot (Greff et al.).

**Init alone is not enough (L8 s16; 25:32-26:05).** Orthogonal, unitary and edge-of-chaos inits
solve toy tasks over 784-1,000+ steps but give no language-model gain (PTB 89.9 vs 83.8 for
critical init). LSTM language models use about 200 tokens of context (L8 s21).

**Linear attention and DeltaNet (L8 s36-41; 53:01-65:29).** Linear attention stores
S_t = S_{t-1} + v_t k_t^T; keys that are not orthogonal interfere. DeltaNet writes
S_t = S_{t-1} - beta_t (S_{t-1} k_t - v_t) k_t^T, one SGD step on ||S k - v||^2 / 2. Gated DeltaNet
adds decay. At 1.3B, needle in a haystack at 8K: Mamba-2 30.4%, DeltaNet 98.8%, Gated DeltaNet
91.8%. In essays DeltaNet falls to 45.6% at 2K where Gated DeltaNet keeps 99.8%.

**Capacity (L8 s46-52; 69:32-76:48).** About one number remembered per state unit. With d_k = 64
random pairs, pairs that fit: outer product ~64, best linear or ReLU MLP ~128, softmax attention
~1.2M (setup from a 2026 blog). On multi-query recall, attention trains at almost any lr while
Mamba and Hyena work only in a narrow window (L8 s52, Okpekpe and Orvieto).

## Attention sinks and massive activations
**What is seen (L8 s27-33; 39:01-45:46).** Attention needs to retrieve sharply, average, or do
nothing. Softmax is bad at doing nothing. BERT heads dump weight on [SEP]; GPT-style heads past
the first two layers put it on the first token, whose value is near zero. A few hidden dimensions
there become huge (about 100,000x others in Sun et al.). Zeroing four of them in LLaMA-2-7B gives
infinite perplexity; setting them to their mean does no harm, so they act as constant biases.
Evicting the first token from a sliding-window cache gives perplexity 5,158 (L8 s32).

**What creates sinks (Gu et al.).** Small LMs, AdamW, share of heads with a sink (threshold-based):
- They appear only after enough optimisation on enough data. At lr 1e-4, 20k steps: 2.9%; at 8e-4,
  20k steps: 32%. Batch size and positional encoding type matter little.
- Weight decay 0.5-1 raises the share to about 40%. At 5 it vanishes, with much worse loss.
- Sinks act as key biases. A sink token or a learned K bias moves the sink onto itself at equal
  loss. A V bias does not.
- Removing the sum-to-one constraint removes them (L8 s34):

| attention weights | sink | val. loss |
|---|---|---|
| softmax | 18.2% | 3.73 |
| sigmoid, divided by the sum | 30.2% | 3.74 |
| sigmoid, no normalisation | 0.4% | 3.70 |
| softmax, 1B | 45.1% | 3.07 |
| sigmoid, no normalisation, 1B | 2.5% | 3.10 |

**Fixes (L8 s35; 47:53-48:55).** Extra mass in the denominator (gpt-oss), a learnable sink token
with zero value, sigmoid attention, or a gate on the attention output.

**Gated attention (Qiu et al., production-scale runs).** A sigmoid gate, computed from the query
input, multiplies each head's attention output.
- 15B MoE at 400B tokens: perplexity 6.03 to 5.76, MMLU 58.8 to 60.8. A dense-output gate after
  the heads are mixed gives nothing (6.02).
- 48-layer 1.7B: baseline fails at peak lr 8e-3 (9.20; 7.42 at 4e-3); the gated model trains (7.33),
  and so does a sandwich-norm model (7.41).
- Largest activation 1053 to 94, first-token attention 0.47 to 0.05. An input-independent gate does
  far less (471, 0.36).
- Massive activations are not needed for sinks. They come from the FFN early on, pre-norm carries
  them along, and sandwich norm prevents them.

**Do sinks matter?** The lecturer is not sure they cost performance; as far as he has seen they are
not performance-critical (L8 46:19-52:00). They matter for cache eviction and quantisation.

## QK-norm and instabilities at scale

Wortsman et al. (the course lists QK-norm in A4 and discusses it briefly at L7 48:25-51:00; the
numbers here are from the paper, AdamW pre-norm transformers):
- At high lr, query and key norms grow, so attention logits grow. Maximum logits near 1e3 went with
  worse loss and above 1e4 with divergence. Small models at high lr predicted the 4.8B divergence.
- Per-head LayerNorm on q and k lets a 1.2B model train even at lr 0.3. LR sensitivity still grows
  with size, faster with depth than with width.
- Longer warmup and decoupled weight decay reduce sensitivity. muP keeps the best lr stable but
  does not improve loss or sensitivity and does not replace QK-norm.
- Gradient RMS falls with size towards AdamW's eps of 1e-8. Eps 1e-15 helped the 4.8B model at
  high lr.

## Quiz and assignment results

Setup: width 512, context 1024, 614M tokens (9,375 updates), AdamW with linear decay, clip 1; an
8-block pre-norm transformer with QK-norm, RoPE and SwiGLU, against a 4-block tanh RNN. Course
experiment at small scale, single seed (42).

| question | measured | intuition it corrects |
|---|---|---|
| norms vs activations and gradients (p3, p5) | see above | |
| depth growth, RNN vs transformer (p8) | comparable | growth is not specific to attention |
| plain RNN, no MLP or residual (p9) | RMS stops growing after layer 2 | |
| pre-norm, post-norm, RoPE by family (p11) | help or harm mainly the transformer | |
| which model loses most without context (p16) | transformer, then GRU, then RNN | |
| RNN gradient to earlier tokens (p18) | last-token loss: exponential decay; full loss: flat | a flat full-loss curve hides vanishing |
| first token (p20) | about 10x larger gradient | |
| pin stream RMS mid-training / at init (p23, p25) | +0.0043 / does not train | growth matters early, not late |
| one skip per block, not two (p27) | +0.10 loss | it still trains |
| attention residual weights (p29) | slightly more on later layers | |
| RNN time updates (p32) | GRU 3.18, RNN 3.52, normed residual 3.56, residual 5.48 | a time residual needs a gate |
| fixed vs learned write gate (p38, p40) | 0.198 worse; ~40% of gates below 0.1 or above 0.9 | the mean gate value is not enough |

A4 (due Oct 29, ungraded) asks for the same kind of ablations on a causal LM (no residual, no
pre-norm, no QK-norm, no RoPE, no final norm, post-norm, gating). It leaves init and norm
constraints out of scope, and its PDF reports no results.

## Papers

Citations from Semantic Scholar, 2026-12-28. "Unchecked" means the API refused the request; the
tier then rests on the venue only (ReZero and Veit: venue not checked).

| paper | course use | what it shows | tier, citations |
|---|---|---|---|
| [He 2015](https://arxiv.org/abs/1512.03385) | degradation, skips | plain-34 worse than plain-18; ResNet fixes it | A, 254696 |
| [He 2016](https://arxiv.org/abs/1603.05027) | identity path | ablation above; pre-activation | A, 11893 |
| [Srivastava 2015](https://arxiv.org/abs/1505.00387) | gating | highway with negative gate bias trains 100+ layers | A, 1979 |
| [Ioffe 2015](https://arxiv.org/abs/1502.03167) | batch norm | 14x fewer steps | A, 49548 |
| [Schoenholz 2017](https://arxiv.org/abs/1611.01232) | mean field | depth scale bounds trainability | A, 481 |
| [Pascanu 2012](https://arxiv.org/abs/1211.5063) | RNN gradients | conditions, norm clipping | A, 6440 |
| [Wortsman 2023](https://arxiv.org/abs/2309.14322) | QK-norm | logit growth, small-scale proxies | A, 240 |
| [Gu 2025](https://arxiv.org/abs/2410.10781) | sink causes | tables above | A, 294 |
| [Qiu 2025](https://arxiv.org/abs/2505.06708) | gated attention | tables above | A, 476 |
| [Xie 2025](https://arxiv.org/abs/2512.24880) | mHC | stable hyper-connections | A, 157 |
| [De 2020](https://arxiv.org/abs/2002.10444) | SkipInit, 1/sqrt(d) | table above | B, unchecked |
| [Sun 2024](https://arxiv.org/abs/2402.17762) | massive activations | constant-bias role (read in part) | B, unchecked |
| [Xiao 2023](https://arxiv.org/abs/2309.17453) | StreamingLLM | learnable sink token at pretraining (read in part) | B, unchecked |
| [Sun 2025](https://arxiv.org/abs/2502.05795) | curse of depth | scale LN by 1/sqrt(layer) (abstract, tables) | B, unchecked |
| [Xiong 2020](https://arxiv.org/abs/2002.04745) | pre vs post | post-LN needs warmup (abstract) | B, unchecked |
| [Bachlechner 2020](https://arxiv.org/abs/2003.04887) | ReZero | 12-layer LM converges 56% faster (abstract) | C, unchecked |
| [Zhang 2019](https://arxiv.org/abs/1901.09321) | Fixup | 10,000 layers without norm (abstract) | B, unchecked |
| [Veit 2016](https://arxiv.org/abs/1605.06431) | short paths | gradient from 10-34 of 110 layers (abstract) | C, unchecked |
| [Xiao 2018](https://arxiv.org/abs/1806.05393) | 10k layers | orthogonal init (abstract) | B, unchecked |
| [He 2023](https://arxiv.org/abs/2302.10322) | skipless transformer | 5x iterations (abstract) | B, unchecked |
| [Zhu 2025](https://arxiv.org/abs/2409.19606) | hyper-connections | OLMoE result (abstract, figure 1) | B, unchecked |
| [Yang 2025](https://arxiv.org/abs/2412.06464) | Gated DeltaNet | beats Mamba-2 and DeltaNet (abstract) | B, unchecked |

Also read: Songlin Yang's DeltaNet blog (Part I) and LeCun et al., "Efficient BackProp" (1998):
centre and decorrelate inputs, use 1.7159 tanh(2x/3), init weights with std 1/sqrt(fan-in).

## Where the course and the papers disagree or stay open

- **Small learnable scales.** The course says they work even without batch norm (L7 s27). For LMs,
  Sun et al. report pre-LN perplexity 26.7 / 21.9 (130M / 250M) against 27.4 / 22.3 with SkipInit and
  27.9 / 23.5 with LayerScale. Their own 1/sqrt(layer) scaling of LN output gives 25.8 / 20.4. The
  SkipInit evidence is CIFAR and ImageNet, and depends on regularisation.
- **muP and depth.** Wortsman et al. find depth scaling raises lr sensitivity faster than width; the
  muP they test corrects for width only.
- **Sinks and performance.** Sigmoid attention has equal loss at small scale but slightly worse at
  1B (3.10 vs 3.07). Gated attention gains at scale, but Qiu et al. change both the sink and the
  added non-linearity, so the gain is not proof that sinks cost performance.
- **Pre vs post norm.** Unresolved in general. The quiz result is one small model and one lr grid.
- **Why norms help.** Pinning the stream norm late changes nothing, pinning it from init is fatal
  (Quiz p23-25). The course offers a guess that input-dependent norm changes matter (Quiz p36).
- **Architectures beyond theory.** Hyper-connections and attention residuals are not fully predicted
  by the signal-propagation arguments (L7 s59).
