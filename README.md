# CANNA

**Inverse problems with conditional flow matching**: given an observation `y`, sample the
posterior `p(x | y)` over the parameters that produced it. A network learns a velocity field
that carries a base sample to a posterior sample along a geodesic (a straight line where the
chart is flat). JAX + equinox.

## Layout

Each problem is a **self-contained package** with its own configs: `point/` and
`sinusoid/` (toy problems) and `lisa/` (galactic binaries). There is no shared problem base
or trainer; a new problem is a new package, copied and edited. Only `networks/` (the `eqx`
blocks and the `MLP`, joint `MMDiT` and one-way `OneWayMMDiT` backbones) is shared.

- **The problem** — an `eqx.Module` with the priors, the simulator and the preprocessing
  that turns an observation into a network input.
- **The training draw** (`train.py`) — `train_sample(problem, key)` draws `(p, o)`, forms
  `y`, walks from a base point to the whitened parameters and returns the point and the
  velocity to match.
- **The chart** (`physical_to_flow` / `flow_to_physical`) — the only bridge between physical
  parameters and flow coordinates, so the physics keeps its own units.
- **The geometry** (`sinusoid/geometries.py` only) — `log_map` / `exp_map` for parameters on
  a manifold: angles on a circle, sky on a sphere, interchangeable sources as a `Set`. It is
  meant to follow from the priors (uniform on a sphere ⟹ lives on one). `point` and `lisa`
  are flat and have none.

Around the code: `slurm/` (job scripts), `reports/` (literature, research log, benchmarks,
diagnostics; one folder each, with its scripts and data) and `paper/`.

## Usage

```bash
uv run python -m canna.<problem>.train --config <name>   # point/sinusoid: writes outputs/<problem>-<name>/
uv run python -m canna.<problem>.eval  --config <name>   # corner plots from that checkpoint
LISA_CONFIG=<size> uv run python -m canna.lisa.train   # a new lisa run
LISA_RUN=<run> uv run python -m canna.lisa.{train,eval}   # resume or evaluate it
LISA_RUN=<run> uv run python -m canna.lisa.mcmc {run,status,report}
uv run python -m canna.lisa.plots <run dir, eval dir or .npz>   # figures from saved data
```

`point`/`sinusoid` configs are `XS` or `B`, and every CLI flag overrides them. `lisa` reads
the network size off the config's name (default `B`), then any
`LISA_<FIELD>=value` env var (`LISA_TOTAL_STEPS=1000000`, `LISA_BF16=none`,
`LISA_OUTPUT_DIR=…`) over a field of `canna.lisa.config.Config`.

A `lisa` run is named `<yymmdd>-<adjective>-<noun>-<config>`, so runs sort by date, and addressed by `LISA_RUN`. Its
`config.yaml` is the source of truth: the resolved config and the commit it trained at.
Training refuses uncommitted changes to `src/`; later jobs may change only the eval fields
(`ode_steps`, `n_validation`, `weights`, `bf16`) and run on the run's commit
(`source slurm/run-src.sh` puts a worktree of it, under `outputs/src/`, on `PYTHONPATH`).
Jobs write only data; `canna.lisa.plots` draws the figures.

```
outputs/runs/<run>/
  config.yaml
  history.npz                                # losses (latest and averaged weights), frame and flow errors per bin
  checkpoints/<epoch>/                       # the latest epoch
  best/<epoch>/                              # the lowest eval-catalog volume + flow MSE
  snapshots/<epoch>/                         # every 24k steps, for LISA_CONTINUE_FROM=<run>/<epoch>
  run.html                                   # plots: the same, as one page
  eval/<epoch>-<weights>-<ode_steps>/
    eval.yaml                                # the settings it was evaluated with
    band<b>/                                 # one per subband the run trained on
      draws.npz                              # the flow's and Fisher draws on the eval injections
      scorecard.npz                          # their f0 scorecard (card_*), validation samples and scores
                                             # plots: corner.html, validation.html
```

To keep runs small, the draws in `draws.npz` and `scorecard.npz` are
stored as float16 offsets from the truth in units of their robust width (`canna.lisa.samples`,
~1e-3 of a width); read them with `samples.load`, which also reads plain files.

## The LISA problem (`canna.lisa`)

Galactic binaries in simulated LISA data: each frequency window holds a realistic galaxy (9 million
sources over 0.1–16 mHz), and the flow returns the joint posterior of its loudest sources over
frequency, its derivative ḟ, amplitude, sky, inclination and the two circular-mode phases φ₀ ± 2ψ,
marginalised over all the others. Why the code is the way it is lives in
[`reports/research-log/`](reports/research-log/000-takeaways.md).

| module | holds |
|---|---|
| `config.py` | `Config`, `load()` (defaults, size, `LISA_*`), `load_run()`, run names |
| `physics.py` | constants, the (f₀, ḟ, A) and galactic sky priors |
| `problem.py` | `LisaGB` (pure configuration), the five subbands, the frequency window, the noise PSD |
| `simulator.py` | the galaxy in a window, signal, noise, SNR, likelihood, whitening |
| `chart.py` | the 8 flat flow coordinates per source |
| `network.py` | `LisaFlow` and its STFT tokens |
| `optim.py` | Muon/AdamW and the warmup–constant–1−√ cooldown schedule |
| `train.py` | training draw, loss, step, orbax checkpoints, `main` |
| `sample.py` | the posterior sampler: Heun steps in the frame's coordinate |
| `injections.py` | eval injections and their Fisher draws |
| `plots.py` | every page: a run's `run.html`, an eval's `corner.html` and `validation.html` (each page inline) |
| `eval.py` | the evaluation: draws, the f₀ scorecard (`scorecard.py`) and SBC/TARP (`validate.py`) |
| `mcmc.py` | the reference MCMC |

**Subbands and sizes.** A config is a size. Every run trains one network on all five subbands. The
centres of all windows follow one broken power law: it peaks at 3.2 mHz and falls by e over 0.15 in ln f
below and 0.3 above, a little wider than the resolvable sources' f₀. Each batch is drawn from one subband,
as often as it holds windows: 0.002% of the batches come from subband 1 and 3.7% from subband 5.
`LISA_PROBLEM='{window_f0: [2.0e-3, 0.01, 0.01]}'` trains on a slice instead; subbands it never reaches are not compiled. R is the
bins a source's response is computed on: it keeps 98% of the SNR² of 99% of the visible sources
(`reports/prior/response-span/scripts/cut_snr.py`). A window is 2R bins, and its sources' f₀ lie in
the middle R. Neighbouring subbands overlap by a factor 1.1 in f₀ on each side of their shared edge:
over it, the density of one's window centres ramps down and the other's up, so the flow learns both
window sizes there. A window has a slot for practically every source resolvable at SNR 7
(`reports/prior/source-count`); subband 1 has none.

| subband | f₀ [mHz] | R | window | tokens (16 bins each) | inferred sources | share of the resolvable |
|---|---|---|---|---|---|---|
| 1 | 0.4–0.76 | 16 | 32 bins | 2 | 4 | 0% |
| 2 | 0.76–1.6 | 32 | 64 bins | 4 | 32 | 0.1% |
| 3 | 1.6–3.1 | 64 | 128 bins | 8 | 64 | 27.3% |
| 4 | 3.1–7.5 | 128 | 256 bins | 16 | 32 | 71.0% |
| 5 | 7.5–16 | 256 | 512 bins | 32 | 4 | 1.6% |

| size | width × blocks | heads | parameters |
|---|---|---|---|
| `XS` | 256 × 4 | 4 | 18M |
| `S` | 384 × 6 | 6 | 59M |
| `B` | 512 × 8 | 8 | 138M |
| `L` | 768 × 12 | 12 | 460M |
| `XL` | 1024 × 16 | 16 | 1086M |

The trained `B` models are from the retired `narrow` and `full` bands: read those runs, and the
report and paper scripts about them, on their own commit. On the five subbands only `XS` has
trained, on narrow slices.

**Recipe** (research log F32, F39–F44, F56).

- **Data tokens.** The whitened rfft window (A, E, T, real and imaginary), 16 bins per token,
  each token as its band's 16 time samples (a critically sampled STFT), fed as asinh|z| and
  the gated phase z / √(1 + |z|²) (F50, F51).
- **Sources.** Slots by falling SNR, each with its own embedding in the frame. 8 flat coordinates
  per source, `[f0, fdot, l, b, Re z+, Im z+, Re z−, Im z−]`: log f₀ over the window,
  log₁₀ ḟ standardised by the prior's conditional mean and std at f₀, the sky in galactic
  (l, b) divided by the galactic-mixture prior's stds, and the helicity amplitudes
  z± = A (1 ∓ sin ι)²/4 · e^{i(φ₀ ± 2ψ)} in units of SNR ≈ 1, radius warped by asinh. Phases
  are referenced to the middle of the observation.
- **Prior.** (log₁₀ f₀, log₁₀ ḟ, log₁₀ A) is a Gaussian fitted to a WD–WD galaxy catalogue
  (`physics.SOURCE_MEAN`, `SOURCE_COVARIANCE`). Each window draws its own loud sources, those
  above a cut in A times the inclination's gain that leaves on average at most 2 per inferred
  source. The fainter rest comes from a bank of 16 galaxies simulated once per run (`simulator.sample_galaxies`).
- **Embeddings.** Values go through piecewise-linear encodings in float32; time, window
  frequency and positions go in as sinusoids and an MLP. Each source also carries
  |z| cos kφ, |z| sin kφ for k = 2–6 and Fourier features of its f₀ bin.
- **Attention.** One masked attention per block over four streams with their own weights: the data,
  one register per source, the sources, and 4 attention sinks. The data and the registers read
  each other only, conditioned on the window frequency; the sources and the sinks read everything,
  conditioned on t, log₁₀(1 − t) and the window. The attention is split along its mask, so a vmap
  over the draws (16 in training) computes the data once. A source and its register carry the same
  slot embedding, their place in the SNR order. RoPE in frequency places each source at its f₀ and
  each data token at its centre bin (F44).
- **Objective.** From the data alone, the frame gives each coordinate a centre μ and half-width σ,
  trained by pinball losses to put its 10% and 90% quantiles at μ ∓ σ. The network never sees
  the frame: from the noisy point (1 − t) z₀ + t x₁ it fits k cos θ − z₀ sin θ, with
  k = (x₁ − μ)/σ and θ = atan2(σt, 1 − t), by a plain MSE. 1 − t is
  log-uniform over 6 decades and stratified over the batch; the frame takes no gradient from
  this loss. The sampler takes Heun steps along dw = m dθ.
- **Optimiser.** Muon (lr 2e-4, momentum 0.95 Nesterov, update RMS 0.2·lr, decoupled decay
  0.1) for the backbone and the output modulations, and AdamW (lr 2e-4, b2 0.95, no decay)
  for the embeddings, conditioning MLPs and heads, on gradients clipped to norm 1. The lrs are
  XS's and scale so that they carry over to the other sizes. Across width (muP), on the weights
  that read the hidden width, AdamW takes lr · 256/width and Muon lr · √(256/width), because the
  spectral norm of its fixed-RMS update grows as √width; Muon's decay per step is held fixed.
  Across depth (CompleteP), every residual branch is multiplied by 4/blocks. Both lrs
  warm up linearly over 5k steps, hold, then cool to 0 as 1 − √ over the last 20% (Hägele+24).
  Besides the latest checkpoint, `best/` keeps the epoch with the lowest eval-catalog
  volume + flow MSE (`LISA_WEIGHTS=best`). An average of the weights (mean age 5% of the steps so
  far) is evaluated every 120 steps, on a fresh batch per subband and on the eval catalog: it
  previews the cooldown while the lr is still high, and is never used as the result.
- **Precision.** Everything but the embeddings and the frame's output layer runs in bf16 by
  default (`bf16: backbone`), with flash attention on a GPU (Ampere or newer); `none` is
  float32 throughout. A float32 backbone on a GPU needs
  `XLA_FLAGS=--xla_gpu_autotune_level=0 JAX_DEFAULT_MATMUL_PRECISION=highest` (XLA's autotuner
  picks wrong kernels); the slurm scripts set this. Evaluate in the precision the run trained in.

Dropped variants (patch tokens, `psi_phi0` orientation, residual-template and Fisher-loss
inputs, AdamW decay) are at commit 641d9ed and before; the WDM-input runs at tag `wdm-r1`.

**Where it stands.** No model has trained on all five subbands yet; the checks on narrow slices are in
[F73](reports/research-log/073-size-pilot-plan.md). On the retired bands, at mid SNR, the B models were
within 1–2× of the MCMC in every parameter but φ₀. The loudest sources were still far off: φ₋ ~100× and sky ~20× the MCMC width (F56,
F58); see the takeaways for the rest.

**Evaluation.** Per subband, `eval` draws the flow on 128 eval injections, beside Fisher forecasts;
`plots` turns them into one page, `corner.html`: every injection's corners per source (its
draws matched onto the injected sources) or pooled, against the Fisher draws and the MCMC,
in physical coordinates (sky in ecliptic λ, β) or the flow's own, with the flow/reference
widths. It scores every source of those injections (f₀ width against the full Fisher forecast, detection, offset,
68%/95% coverage), then runs the SBC/TARP validation over `n_validation` prior injections, all into
`scorecard.npz`; `plots` puts those and the comparison with the problem's MCMC reference on
`validation.html`. To evaluate a run kept elsewhere, point
`LISA_OUTPUT_DIR` at the folder holding its `runs/<run>`.

**Reference MCMC.** `canna.lisa.mcmc` samples an eval injection's loud sources jointly, for the
injections where those few are all the window holds: in practice subband 5, since a crowded window
has no likelihood for the sources the flow marginalises over. The chains depend only on the problem, so
they are cached per problem in `outputs/mcmc/eval-<id>/` (untracked) and shared by every run.
`mcmc pack`, once per problem, writes the tracked reference `reports/mcmc/data/eval-<id>.npz`
(1024 draws per source, packed, with R-hat, ESS and the MCMC's own SBC scores) and its two pages,
`reports/mcmc/eval-<id>-corner.html` and `-validation.html`; every run's corner and validation
pages read it from there. Needs jexplore (Python 3.13, pinned).

## On a Slurm cluster

Submit from the repo root after sourcing the cluster's flags (`slurm/unity.env` or
`slurm/trex.env`, which set `$CANNA_SBATCH_GPU` and `$CANNA_SBATCH_CPU`). Each script does
one thing; chain them by hand (`--dependency`). Trailing `LISA_<FIELD>=value` pairs are
exported to the module.

```bash
source slurm/unity.env
sbatch $CANNA_SBATCH_GPU slurm/lisa.sbatch <config>                    # train; requeues itself near the time limit
sbatch $CANNA_SBATCH_GPU slurm/lisa.sbatch <config> LISA_RUN=<run>     # resume
sbatch $CANNA_SBATCH_GPU slurm/lisa-post.sbatch <run>                  # evaluate
sbatch $CANNA_SBATCH_CPU --array=0-<n-1> slurm/lisa-mcmc.sbatch <config>  # reference MCMC; n from `mcmc status --count`
```

The scripts carry only resources (L and XL need `--mem=64G`); partition, account and QOS
come from the `.env`, so another cluster needs only its own. Unity holds a job after 5
requeues: 6 × 24 h, enough for XL's 4–5 days.
