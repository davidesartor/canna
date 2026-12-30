"""Numbers of appendix/network.tex: LisaFlow's constants, sizes, parameter counts and matmul FLOPs, from canna.lisa."""

import json
import math

import numpy as np

import style

import equinox as eqx
import jax
import jax.extend.core
import jax.numpy as jnp
import jax.random as jr
from canna.lisa import config, network
from canna.lisa.network import LisaFlow
from canna.lisa.problem import subband_problems

WORDS = {4: "four", 8: "eight", 16: "sixteen"}
SIZES = ("XS", "S", "B", "L", "XL")
# subbands with few and with many data tokens
COST_BANDS = {"Two": 2, "Four": 4}
# the loudest sources: the 99.99% quantile of the prior's source snr over the whole band
SNR_QUANTILE = 0.9999
count = lambda tree: sum(
    math.prod(a.shape) for a in jax.tree.leaves(tree) if hasattr(a, "shape")
)


def matmul_flops(jaxpr) -> int:
    """2mnk over every dot_general, a scan's body times its length."""
    total = 0
    for eqn in jaxpr.eqns:
        assert eqn.primitive.name not in ("while", "cond"), eqn.primitive.name
        if eqn.primitive.name == "dot_general":
            (contract, _), _ = eqn.params["dimension_numbers"]
            k = math.prod(eqn.invars[0].aval.shape[i] for i in contract)
            total += 2 * k * math.prod(eqn.outvars[0].aval.shape)
        inner = sum(matmul_flops(j) for j in jax.extend.core.jaxprs_in_params(eqn.params))
        total += inner * eqn.params.get("length", 1)
    return total


def abstract_call(fn, *args):
    """The jaxpr of fn on abstract arrays (modules included) and its output shapes."""
    dynamic, static = eqx.partition(args, lambda a: isinstance(a, jax.ShapeDtypeStruct))
    return jax.make_jaxpr(lambda d: fn(*eqx.combine(d, static)), return_shape=True)(
        dynamic
    )


# every size, built abstractly (shapes only) from its config
cfg = config.load("B")
problems = subband_problems(cfg.n_sources, **cfg.problem)
# the subband with the most sources sizes the slots
problem = max(problems.values(), key=lambda p: p.n_sources)
configs, flows = {}, {}
for size in SIZES:
    cfg = configs[size] = config.load(size)
    build = lambda p: eqx.filter_eval_shape(
        lambda: LisaFlow(
            p,
            **cfg.network,
            dtype=jnp.bfloat16,
            param_dtype=jnp.float32,
            key=jr.key(cfg.seed),
        )
    )
    flows[size] = build(problem)

numbers = {}
for size in SIZES:
    cfg = configs[size]
    d, h, n = (cfg.network[k] for k in ("hidden_dim", "num_heads", "num_blocks"))
    backbone = count(flows[size].backbone)
    # 16 D^2 per stream (data, sources, sinks, frame registers) per block, H query gains
    assert backbone == n * (64 * d**2 + h), (size, backbone)
    key = size.capitalize()
    numbers |= {
        f"Network{key}Width": f"{d}",
        f"Network{key}Heads": f"{h}",
        f"Network{key}Blocks": f"{n}",
        f"Network{key}Backbone": str(backbone),
        f"Network{key}Total": str(count(flows[size])),
    }

# what every size shares, read off B
flow, cfg = flows["B"], configs["B"]
head_dims = {
    cfg.network["hidden_dim"] // cfg.network["num_heads"] for cfg in configs.values()
}
assert len(head_dims) == 1
head_dim = head_dims.pop()
assert len(flow.rope_periods) * 2 == head_dim
rope_bins = [period * problem.t_obs for period in flow.rope_periods]
assert math.isclose(rope_bins[0], 2.0) and math.isclose(rope_bins[-1], 2.0 * network.WIDEST_WINDOW)
sinks, sources = flow.sink_slot.shape[0], problem.n_sources
assert flow.y_embed.in_features == 3 * flow.patch * 3
assert flow.x_unembed.linear2.out_features == network.COORDS
assert flow.frame_unembed.out_features == 2 * network.COORDS
assert flow.frame_slot.shape[0] == sources

# the backbone's FF width, read off the built block
expand = flow.backbone.blocks.sources.mlp.linear2.weight.shape[-1] // cfg.network["hidden_dim"]

# bf16 keeps nmant + 1 significant bits: rounding moves v by up to 2^-(nmant + 1) |v|, past one unit of whitened noise above 2^(nmant + 1)
bf16_bits = jnp.finfo(jnp.bfloat16).nmant + 1

catalogue = np.load(style.PAPER / "data/figures/catalogue.npz")
snr_top = float(np.quantile(catalogue["snr"], SNR_QUANTILE))

numbers |= {
    "NetworkHeadDim": f"{head_dim}",
    "NetworkRopeWidest": f"{2 * network.WIDEST_WINDOW}",
    "NetworkFreqPeriods": f"{len(flow.freq_periods)}",
    "NetworkRopePairs": f"{head_dim // 2}",
    "NetworkPatch": f"{flow.patch}",
    "NetworkTokenScalars": f"{3 * flow.patch * 3}",
    "NetworkAmplitudeScalars": f"{3 * flow.patch}",
    "NetworkPhaseScalars": f"{2 * 3 * flow.patch}",
    "NetworkSinksWord": WORDS[sinks],
    "NetworkCoords": f"{network.COORDS}",
    "NetworkCoordsWord": WORDS[network.COORDS],
    "NetworkHeadOutputs": f"{flow.x_unembed.linear2.out_features}",
    "NetworkFrameOutputs": f"{flow.frame_unembed.out_features}",
    "NetworkExpand": f"{expand}",
    "NetworkHarmonics": f"{network.HARMONICS}",
    "NetworkHarmonicScalars": f"{4 * (network.HARMONICS - 1)}",
    "NetworkSourceScalars": f"{flow.x_embed.in_features}",
    "NetworkFreqFinest": f"1/{1 / network.FREQ_FINEST_PERIOD:.0f}",
    "NetworkTimeDecades": f"{network.TIME_DECADES:.0f}",
    "NetworkSinusoidFreqs": f"{network.SINUSOID_FREQS}",
    "NetworkSinusoidDecades": f"{network.SINUSOID_DECADES:.0f}",
    "NetworkDraws": f"{cfg.draws}",
    "NetworkBfBits": f"{bf16_bits}",
    "NetworkBfUnity": f"{2**bf16_bits}",
    "NetworkSnrTop": f"{snr_top:.0f}",
    "NetworkSnrQuantile": f"{100 * SNR_QUANTILE:g}",
}

# how a source meets the tokens and the rotation (reports/architecture)
reports = style.REPO / "reports/architecture"
rope = json.loads((reports / "frequency-rope/data/rope.json").read_text())["bands"]
tokens = json.loads((reports / "data-tokens/data/tokens.json").read_text())["bands"]
sigma_f = [band["fisher_stats"]["sigma"]["visible"]["q"][1] for band in rope.values()]
half_widths = {band["kernel"]["hwhm"] for band in rope.values()}
assert len(half_widths) == 1
numbers |= {
    "NetworkRopeHalfWidth": f"{half_widths.pop():.1f}",
    "NetworkSigmaFMin": f"{min(sigma_f):.2f}",
    "NetworkSigmaFMax": f"{max(sigma_f):.2f}",
}
for i, word in enumerate(("One", "Two", "Three", "Four", "Five"), 1):
    summary = tokens[f"band{i}"]["summary"]
    numbers |= {
        f"Network{word}Span": f"{summary['tokens99'][1]:.0f}",
        f"Network{word}Own": f"{100 * summary['own_share'][1]:.0f}",
    }

# the data are processed once for all points of a window: a second point adds the source side alone
sds = lambda *shape, dtype=jnp.float32: jax.ShapeDtypeStruct(shape, dtype)


def window_flops(p, points: int) -> int:
    over_points = lambda m, xt, t, y, f: jax.vmap(
        lambda xt, t: m(p, xt, t, y, f), out_axes=(None, 0)
    )(xt, t)
    jaxpr, _ = abstract_call(
        over_points,
        flow,
        sds(points, p.n_sources, network.COORDS),
        sds(points, dtype=jnp.float64),
        sds(p.window_bins, 6),
        sds(dtype=jnp.float64),
    )
    return matmul_flops(jaxpr.jaxpr)


for key, band in COST_BANDS.items():
    one, two = (window_flops(problems[band], points) for points in (1, 2))
    source_side, data_side = two - one, 2 * one - two
    print(band, data_side, source_side)
    numbers |= {
        f"NetworkEncodeGflop{key}": f"{data_side / 1e9:.2g}",
        f"NetworkDecodeGflop{key}": f"{source_side / 1e9:.2g}",
    }
style.save_numbers("network", numbers)
