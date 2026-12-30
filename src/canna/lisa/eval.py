"""Evaluate a run per subband: band<b>/draws.npz (the flow's and Fisher draws on the eval injections, packed) and
band<b>/scorecard.npz (their f0 scorecard as card_*, and the validation on prior injections)."""

from functools import partial
from pathlib import Path

import jax
import jax.random as jr
import numpy as np

from . import config as run_config
from . import validate
from .chart import flow_to_physical
from .injections import (
    N_POSTERIOR,
    eval_injections,
    fisher_samples,
    prior_precision,
)
from .network import LisaFlow
from .problem import LisaGB
from .sample import sample_posterior
from .samples import pack_draws, pack_validation, unpack
from .scorecard import score, summary
from .simulator import add_noise, preprocess
from .train import load_trained, print_peak_memory


def evaluate(
    config: run_config.Config, problem: LisaGB, flow: LisaFlow, epoch: int, out_dir: Path
) -> None:
    """Sample one subband's eval injections, score them, and validate the flow on n_validation prior injections."""
    injections = eval_injections(problem, config.seed)
    prior_prec_p = prior_precision(problem, config.seed)
    truth, snr = np.asarray(injections.p), np.asarray(injections.snr)

    draws, fisher, cards = [], [], []
    for j, key_n in enumerate(injections.noise_key):
        latent, f = injections.p[j], injections.f[j]

        # add the noise, sample the flow, and map back to physical units: [draw, source, param]
        y = preprocess(problem, add_noise(problem, key_n, injections.signal[j], f), f)
        # the base draws: their own stream beside the noise's key_n
        z0 = jr.normal(jr.fold_in(key_n, 1), (N_POSTERIOR, *latent.shape))
        post = sample_posterior(problem, flow, z0, y, f, config.ode_steps)
        physical = jax.vmap(partial(flow_to_physical, problem), in_axes=(0, None))(post, f)
        draws.append(np.asarray(physical))
        fisher.append(fisher_samples(problem, latent, f, key_n, prior_prec_p))
        cards.append(score(problem, draws[-1], fisher[-1], truth[j], snr[j], f))
        print(
            f"[{j + 1}/{len(snr)}] f {float(f) * 1e3:.3f} mHz, loudest SNR {snr[j, 0]:.1f} sampled",
            flush=True,
        )
    np.savez(
        out_dir / "draws.npz",
        **pack_draws(
            dict(
                draws=np.stack(draws),
                fisher=np.stack(fisher),
                truth=truth,
                f=np.asarray(injections.f),
                snr=snr[:, 0],
                source_snr=snr,
                epoch=epoch,
            )
        ),
    )

    settings = f"epoch {epoch}, {config.ode_steps} ODE steps"
    card = {k: np.concatenate([row[k] for row in cards]) for k in cards[0]}
    card["injection"] = np.repeat(np.arange(len(snr)), problem.n_sources)
    summary(card, f"{len(snr)} eval injections ({settings})")
    validation = {}
    if config.n_validation:
        validation = pack_validation(validate.sample(config, problem, flow))
        validation |= validate.summarise(
            unpack(validation), config.seed, f"{config.n_validation} prior injections ({settings})"
        )
    np.savez(
        out_dir / "scorecard.npz",
        epoch=epoch,
        ode_steps=config.ode_steps,
        t_obs=problem.t_obs,
        **{f"card_{k}": v for k, v in card.items()},
        **validation,
    )
    print(f"\nsaved {out_dir}/draws.npz and scorecard.npz", flush=True)


def main() -> None:
    config = run_config.load_run()
    problems, flow, epoch = load_trained(config)
    out_dir = run_config.eval_dir(
        config, epoch, n_validation=config.n_validation, backend=jax.default_backend()
    )
    print(f"run {config.run}, epoch {epoch} -> {out_dir}", flush=True)
    for band, problem in problems.items():
        print(f"\nsubband {band}", flush=True)
        evaluate(config, problem, flow, epoch, run_config.band_dir(out_dir, band))
    print_peak_memory()


if __name__ == "__main__":
    main()
