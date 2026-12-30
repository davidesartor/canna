"""Numbers of appendix/training.tex: the recipe, read off canna.lisa's config and optimiser."""

import inspect
import math
import re

import style

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from canna.lisa import config
from canna.lisa.network import BASE_WIDTH, LisaFlow
from canna.lisa.optim import (
    ADAM_B1,
    ADAM_B2,
    CLIP_NORM,
    MUON_FIELDS,
    MUON_MOMENTUM,
    MUON_RMS,
    is_muon,
    optimizer,
)
from canna.lisa.problem import WINDOW_F0, subband_problems
from canna.lisa.simulator import subband_shares

WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
SIZES = ("XS", "S", "B", "L", "XL")


def sci(x: float) -> str:
    mantissa, exponent = f"{x:e}".split("e")
    assert math.isclose(float(mantissa), round(float(mantissa))), x
    return f"{float(mantissa):.0f}e{int(exponent)}"


def muon_percent(cfg: config.Config) -> float:
    """Percent of the network's parameters that Muon updates."""
    problems = subband_problems(cfg.n_sources, **cfg.problem)
    problem = max(problems.values(), key=lambda p: p.n_sources)
    flow = eqx.filter_eval_shape(
        lambda: LisaFlow(
            problem,
            **cfg.network,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            key=jr.key(0),
        )
    )
    leaves = [
        (path, math.prod(leaf.shape))
        for path, leaf in jax.tree_util.tree_leaves_with_path(flow)
        if hasattr(leaf, "shape")
    ]
    muon = sum(size for path, size in leaves if is_muon(path, None))
    return 100 * muon / sum(size for _, size in leaves)


# every size shares the recipe, so the text can quote one value
configs = {size: config.load(size) for size in SIZES}
cfg = configs["B"]
for field in ("batch_size", "draws", "learning_rate", "adam_learning_rate"):
    assert len({getattr(c, field) for c in configs.values()}) == 1, field
for field in ("weight_decay", "warmup_steps", "total_steps", "cooldown_frac", "log_interval"):
    assert len({getattr(c, field) for c in configs.values()}) == 1, field
assert cfg.bf16 == "backbone" and cfg.weights == "last"
assert cfg.total_steps % cfg.log_interval == 0

source = inspect.getsource(optimizer)
assert "nesterov=True" in source and "ns_steps" not in source
newton_schulz_steps = inspect.signature(optax.contrib.muon).parameters["ns_steps"].default
adam_eps = float(re.search(r"optax\.adamw\(.*?eps=([0-9.e+-]+)", source, re.S).group(1))

window_peak, window_below, window_above = WINDOW_F0

numbers = {
    "TrainingClipNorm": f"{CLIP_NORM:g}",
    "TrainingMuonRate": sci(cfg.learning_rate),
    "TrainingAdamRate": sci(cfg.adam_learning_rate),
    "TrainingBaseWidth": f"{BASE_WIDTH}",
    "TrainingBRate": sci(cfg.learning_rate * BASE_WIDTH / cfg.network["hidden_dim"]),
    "TrainingWindowPeak": f"{1e3 * window_peak:g}",
    "TrainingWindowRise": f"{1 / window_below:.1f}",
    "TrainingWindowFall": f"{1 / window_above:.1f}",
    "TrainingMuonRms": f"{MUON_RMS:g}",
    "TrainingMomentum": f"{MUON_MOMENTUM:g}",
    "TrainingBetaOne": f"{ADAM_B1:g}",
    "TrainingBetaTwo": f"{ADAM_B2:g}",
    "TrainingWeightDecay": f"{cfg.weight_decay:g}",
    "TrainingNewtonSchulzSteps": f"{newton_schulz_steps}",
    "TrainingNewtonSchulzWord": WORDS[newton_schulz_steps],
    "TrainingAdamEps": sci(adam_eps),
    "TrainingMuonFieldCount": WORDS[len(MUON_FIELDS)],
    "TrainingBatch": f"{cfg.batch_size}",
    "TrainingObservations": f"{cfg.batch_size // cfg.draws}",
    "TrainingDraws": f"{cfg.draws}",
    "TrainingEpochSteps": f"{cfg.log_interval}",
    "TrainingEpochs": f"{cfg.total_steps // cfg.log_interval}",
    "TrainingSteps": f"{cfg.total_steps}",
    "TrainingWarmup": f"{cfg.warmup_steps}",
    "TrainingCooldownPercent": f"{100 * cfg.cooldown_frac:g}",
}
# each subband's share of the training windows
problems = subband_problems(cfg.n_sources, **cfg.problem)
for band, share in zip(problems, subband_shares(problems)):
    numbers[f"TrainingShare{WORDS[band].capitalize()}"] = f"{100 * float(share):.2g}"
muon_share = min(muon_percent(c) for c in configs.values())
numbers["TrainingMuonShareFloor"] = f"{math.floor(muon_share)}"
style.save_numbers("training", numbers)
