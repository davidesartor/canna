"""Muon on the matrices, AdamW on the rest; linear warmup, a constant lr, then a 1 - sqrt cooldown to 0."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from .config import Config
from .network import BASE_WIDTH, LisaFlow

CLIP_NORM = 1.0
# Muon's update RMS per unit lr, the AdamW-matching scale
MUON_RMS = 0.2
MUON_MOMENTUM = 0.95
ADAM_B1, ADAM_B2 = 0.9, 0.95

# Muon takes the matrices of these fields, AdamW the embeddings, the conditioning MLPs and the heads
MUON_FIELDS = ("backbone", "x_modulation", "frame_modulation")


def leaf_names(path) -> list[str]:
    """The field names along a parameter's path."""
    return [k.name for k in path if isinstance(k, jax.tree_util.GetAttrKey)]


def is_muon(path, leaf) -> bool:
    """Whether Muon takes this parameter: a Linear weight of a MUON_FIELDS module."""
    names = leaf_names(path)
    return names[-1] == "weight" and names[0] in MUON_FIELDS


def group(path, leaf) -> str:
    """The leaf's optimizer: muon, or adam on a weight that reads the hidden width, or adam_input on the rest."""
    names = leaf_names(path)
    if is_muon(path, leaf):
        return "muon"
    reads_width = names[0] in ("x_unembed", "frame_unembed") or names[-2:-1] == ["linear2"]
    return "adam" if names[-1] == "weight" and reads_width else "adam_input"


def schedule(config: Config, peak: float) -> optax.Schedule:
    """Linear warmup to peak, constant, then 1 - sqrt to 0 over the last cooldown_frac of the run (Hägele+24).

    Without a cooldown the lr stays at peak past total_steps, so the run can be extended.
    """
    cooldown_steps = round(config.cooldown_frac * config.total_steps)
    cooldown_start = config.total_steps - cooldown_steps

    def lr(step):
        warm = jnp.minimum(step / max(config.warmup_steps, 1), 1.0)
        if not cooldown_steps:
            return peak * warm
        cooled = jnp.clip((step - cooldown_start) / cooldown_steps, 0.0, 1.0)
        return peak * warm * (1.0 - jnp.sqrt(cooled))

    return lr


def optimizer(config: Config) -> optax.GradientTransformation:
    """Muon with decoupled decay on its matrices (Moonlight), AdamW without decay on the rest (F48), on clipped gradients.

    muP, so XS's best lrs hold at every size: on a weight that reads the hidden width, AdamW's lr falls as 1 / width and
    Muon's as 1 / sqrt(width), since the spectral norm of its fixed-RMS update grows as sqrt(width).
    """
    width = config.network["hidden_dim"] / BASE_WIDTH
    muon_width = math.sqrt(width)
    # a float32 first moment: bf16 drops a smooth gradient's small increments
    adam = lambda peak: optax.adamw(
        schedule(config, peak),
        b1=ADAM_B1,
        b2=ADAM_B2,
        eps=1e-8,
        weight_decay=0.0,
        mu_dtype=jnp.float32,
    )
    return optax.chain(
        optax.clip_by_global_norm(CLIP_NORM),
        # Muon's gradients and momentum in bf16, so Newton-Schulz runs in it as in the reference Muon
        optax.stateless(
            lambda updates, params: jax.tree_util.tree_map_with_path(
                lambda path, u: u.astype(jnp.bfloat16) if is_muon(path, u) else u,
                updates,
            )
        ),
        optax.partition(
            dict(
                muon=optax.contrib.muon(
                    schedule(config, config.learning_rate / muon_width),
                    beta=MUON_MOMENTUM,
                    # the decay per step, lr * weight_decay, is the same at every width
                    weight_decay=config.weight_decay * muon_width,
                    mu_dtype=jnp.bfloat16,
                    nesterov=True,
                    consistent_rms=MUON_RMS,
                    # Muon's matrix axes, (out, in) last; leading axes are batch axes
                    muon_weight_dimension_numbers=lambda params: jax.tree.map(
                        lambda leaf: optax.contrib.MuonDimensionNumbers(
                            reduction_axis=leaf.ndim - 1, output_axis=leaf.ndim - 2
                        ),
                        params,
                    ),
                ),
                adam=adam(config.adam_learning_rate / width),
                adam_input=adam(config.adam_learning_rate),
            ),
            lambda params: jax.tree_util.tree_map_with_path(group, params),
        ),
    )


def routing_report(flow: LisaFlow) -> str:
    """How many parameters Muon and AdamW each take; Muon must have the backbone but its qk gains."""
    params = eqx.filter(flow, eqx.is_inexact_array)
    split = lambda muon: jax.tree_util.tree_map_with_path(
        lambda path, a: a.size * (is_muon(path, a) == muon), params
    )
    muon, adam = (
        sum(jax.tree.leaves(split(True))),
        sum(jax.tree.leaves(split(False))),
    )
    stray = jax.tree_util.tree_map_with_path(
        lambda path, a: a.size * (not is_muon(path, a) and path[-1].name != "qk_gain"),
        params,
    )
    assert (
        sum(jax.tree.leaves(stray.backbone)) == 0
    ), "a backbone parameter is not on Muon"
    return (
        f"[optimizer] Muon {muon / 1e6:.2f}M of {(muon + adam) / 1e6:.2f}M parameters"
        f" ({muon / (muon + adam):.1%}), AdamW the other {adam / 1e6:.2f}M"
    )
