"""LisaFlow's anatomy per subband x size: stage shapes, parameter leaves and FLOPs per part, all abstract.

XLA's cost analysis of each part lowered alone gives the per-block split; a jaxpr walk that multiplies
scans by their length gives the matmul FLOPs of the whole forward, sampler and training step.
A CPU job (anatomy.sbatch beside this file); from the repo root:
    JAX_PLATFORMS=cpu uv run --frozen python reports/architecture/network-anatomy/scripts/anatomy.py [config ...]
"""

import argparse
import json
import math
import subprocess
import time
import warnings
from functools import partial

warnings.filterwarnings("ignore")
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from canna.lisa import config
from canna.lisa.injections import N_POSTERIOR
from canna.lisa.network import LisaFlow, reference_frame, stft_tokens
from canna.lisa.optim import is_muon
from canna.lisa.problem import SUBBANDS, LisaGB, subband_problems
from canna.lisa.sample import CHUNK, ODE_STEPS, sample_posterior
from canna.lisa.train import losses, train_sample
from canna.networks.one_way import attention, modulate, rotate
from canna.networks.utils import project

REPORT = Path(__file__).parents[1]
OUT = REPORT / "data" / "anatomy.jsonl"
CONFIGS = [f"band{b}-{s}" for b in SUBBANDS for s in config.SIZES]


def is_abstract(a) -> bool:
    return isinstance(a, jax.ShapeDtypeStruct)


def sds(*shape: int, dtype=jnp.float32) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(tuple(shape), dtype)


def traced(fn, *args):
    """fn as a function of args' abstract leaves (modules included), and those leaves."""
    dynamic, static = eqx.partition(args, is_abstract)
    return (lambda d: fn(*eqx.combine(d, static))), dynamic


def shape_of(fn, *args):
    return jax.eval_shape(*traced(fn, *args))


def xla_flops(fn, *args) -> float:
    """XLA's flop count of fn(*args) on the lowered HLO (a loop body counts once)."""
    g, d = traced(fn, *args)
    cost = jax.jit(g).lower(d).cost_analysis()
    cost = cost[0] if isinstance(cost, list) else cost
    return float(cost["flops"])


def inner_jaxprs(params: dict):
    for value in params.values():
        for item in value if isinstance(value, (tuple, list)) else (value,):
            if hasattr(item, "eqns"):
                yield item
            elif hasattr(getattr(item, "jaxpr", None), "eqns"):
                yield item.jaxpr


def walk(jaxpr, branch=max) -> int:
    """2·m·n·k over every dot_general, a scan's body times its length, a cond by `branch` of its branches."""
    total = 0
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        if name == "dot_general":
            (contract, _), _ = eqn.params["dimension_numbers"]
            k = math.prod(eqn.invars[0].aval.shape[i] for i in contract)
            total += 2 * k * math.prod(eqn.outvars[0].aval.shape)
            continue
        assert name != "while", "a while loop has no static trip count"
        inner = [walk(j, branch) for j in inner_jaxprs(eqn.params)]
        if name == "cond":
            total += branch(inner)
        else:
            total += sum(inner) * (eqn.params["length"] if name == "scan" else 1)
    return total


def matmul_flops(fn, *args, branch=max) -> int:
    g, d = traced(fn, *args)
    return walk(jax.make_jaxpr(g)(d).jaxpr, branch)


def first_block(blocks):
    """One block of the stacked (scanned) blocks, abstract."""
    return jax.tree.map(
        lambda a: sds(*a.shape[1:], dtype=a.dtype) if is_abstract(a) else a, blocks
    )


def block_parts(block, D: int, H: int, M: int, S: int, Z: int) -> dict:
    """XLA flops of each part of one block, per stream; an attention core is what the block holds beside the parts.

    M data tokens, S sources (also the register count), Z sinks. The data and the registers share one softmax,
    counted under data; the sources and the sinks the other, under sources, with the residual adds.
    """
    K = D // H
    c = sds(D)
    rope = lambda T: (sds(T, K // 2), sds(T, K // 2))
    counts = dict(data=M, registers=S, sources=S, sinks=Z)

    def stream_parts(stream, n: int) -> dict:
        modulation = shape_of(lambda s, c: s.modulate_by(c), stream, c)
        maps = xla_flops(lambda s, c: s.modulate_by(c), stream, c)
        shift_scale = xla_flops(modulate, sds(n, D), c, c)
        heads = xla_flops(
            lambda s, z, m, g: s.heads(z, m, g), stream, sds(n, D), modulation, sds(H)
        )
        return dict(
            # shift and scale act twice, before the attention and before the MLP
            modulation=maps + 2 * shift_scale,
            qkv=heads - shift_scale,
            out=xla_flops(project, stream.out_proj, sds(n, D)),
            mlp=xla_flops(lambda m, z: m(z), stream.mlp, sds(n, D)),
        )

    parts = {name: stream_parts(getattr(block, name), n) for name, n in counts.items()}

    def core(q, k, v, rope):
        return attention(rotate(q, rope), rotate(k, rope), v)

    call = lambda block, *args: block(*args)
    tokens = tuple(sds(n, D) for n in counts.values())
    args = (block, tokens, c, c, rope(M + S), rope(S + Z))
    whole = xla_flops(call, *args)
    heads_y = sds(M + S, H, K)
    core_y = xla_flops(core, heads_y, heads_y, heads_y, rope(M + S))
    core_x = whole - core_y - sum(sum(part.values()) for part in parts.values())
    parts["data"]["core"], parts["sources"]["core"] = core_y, core_x
    return dict(parts=parts, xla=whole, matmul=matmul_flops(call, *args))


def anatomy(name: str, problem: LisaGB, slots: LisaGB) -> dict:
    """The network of `name`'s size, with the slots of the subband `slots`, on one window of `problem`."""
    cfg = config.load(name.split("-")[1])
    net = cfg.network
    D, H, L = net["hidden_dim"], net["num_heads"], net["num_blocks"]
    # FLOPs in float32 throughout
    flow = eqx.filter_eval_shape(
        lambda: LisaFlow(slots, **net, dtype=jnp.float32, param_dtype=jnp.float32, key=jr.key(cfg.seed))
    )
    batch = jax.eval_shape(
        lambda key: jax.vmap(lambda k: train_sample(problem, k, jnp.zeros(cfg.draws)))(
            jr.split(key, 1)
        ),
        jr.key(0),
    )
    y, f = (sds(*a.shape[1:], dtype=a.dtype) for a in (batch.y, batch.f))
    xt = sds(*batch.z0.shape[2:], dtype=batch.z0.dtype)
    t = sds(dtype=batch.t.dtype)
    draws_of = lambda a, n: sds(n, *a.shape, dtype=a.dtype)

    # shapes along the forward
    embed = lambda m, xt, t, y, f: m.embed(problem, xt, t, y, f)
    (tokens_y, registers, tokens_x, sinks), c_f, c, rope_y, rope_x = shape_of(embed, flow, xt, t, y, f)
    stft = shape_of(stft_tokens, y, flow.patch)
    delta, m = shape_of(lambda m, xt, t, y, f: m(problem, xt, t, y, f), flow, xt, t, y, f)
    frame = shape_of(partial(reference_frame, problem), delta, f)
    N, S, Z = tokens_y.shape[0], tokens_x.shape[0], sinks.shape[0]
    n_band, n_f0 = flow.band_mlp.linear1.in_features, flow.f0_mlp.linear1.in_features

    def row(name, shape, what, dtype="float32"):
        return dict(name=name, shape=list(shape), what=what, dtype=str(dtype))

    stages = [
        row("y", y.shape, "whitened rfft window: re A, E, T, im A, E, T", y.dtype),
        row("stft", stft.shape, "per token: asinh|z| and gated phase of its band's time samples", stft.dtype),
        row("tokens_y", tokens_y.shape, "data tokens: y_embed (linear) + band_mlp(features of the token's lowest and highest f)"),
        row("band", (n_band,), "cos and sin of the window's lowest and highest f0 over freq_periods, into band_mlp -> c_f [D]"),
        row("registers", registers.shape, "frame registers: c_f + the first S slots, one per source by falling SNR"),
        row("rope_y", rope_y[0].shape, "cos (and sin) of the data tokens' RoPE angles at their centre f; registers don't turn", rope_y[0].dtype),
        row("xt", xt.shape, "the noisy point (1 - t) z0 + t x1 in the chart's coordinates", xt.dtype),
        row("features_x", (S, flow.x_embed.in_features), "xt, the guess x of x1 from it, and x's helicity harmonics |z| cos kφ, |z| sin kφ (k = 2..6)"),
        row("f0_x", (S, n_f0), "cos and sin features of the guess's f0 in Hz, into f0_mlp"),
        row("tokens_x", tokens_x.shape, "source tokens: x_embed (linear) + f0_mlp + the same slots as the registers"),
        row("time", (flow.c_mlp.linear1.in_features,), "sinusoids of t and log10(1 - t), into c_mlp; c = c_mlp + c_f [D]"),
        row("sinks", sinks.shape, "attention sinks: c + sink_slot"),
        row("rope_x", rope_x[0].shape, "cos (and sin) of the source tokens' RoPE angles at the guess's f0; sinks don't turn", rope_x[0].dtype),
        row("keys_y", (N + S,), "keys each data or register query attends: data + registers"),
        row("keys_x", (N + S + S + Z,), "keys each source or sink query attends: all four streams"),
        row("delta", delta.shape, "frame head on the registers: (delta_mu, delta_s) per source", delta.dtype),
        row("frame", (2, *frame[0].shape), "centre mu and log half-width of x1's 10-90% interval: the prior's, moved by delta", frame[0].dtype),
        row("m", m.shape, "mean of the flow's target per source coordinate", m.dtype),
    ]
    leaves = [
        dict(
            path=jax.tree_util.keystr(path),
            shape=list(leaf.shape),
            muon=bool(is_muon(path, leaf)),
        )
        for path, leaf in jax.tree_util.tree_leaves_with_path(
            eqx.filter(
                flow, lambda a: is_abstract(a) and jnp.issubdtype(a.dtype, jnp.inexact)
            )
        )
    ]

    # per-part XLA flops: the embeddings, the heads and one block
    linear = lambda layer, n: xla_flops(project, layer, sds(n, layer.in_features))
    mlp = lambda layer, *n: xla_flops(lambda m, z: m(z), layer, sds(*n, layer.linear1.in_features))
    modulation = lambda layer: xla_flops(lambda m, z, c: m(z, c), layer, sds(S, D), sds(D))
    parts = dict(
        stft=xla_flops(stft_tokens, y, flow.patch),
        y_embed=linear(flow.y_embed, N),
        band_mlp=mlp(flow.band_mlp, N) + mlp(flow.band_mlp),
        frame_modulation=modulation(flow.frame_modulation),
        frame_unembed=linear(flow.frame_unembed, S),
        x_embed=linear(flow.x_embed, S),
        f0_mlp=mlp(flow.f0_mlp, S),
        c_mlp=mlp(flow.c_mlp),
        x_modulation=modulation(flow.x_modulation),
        x_unembed=mlp(flow.x_unembed, S),
    )

    # scan-aware matmul flops: the forward at 1 and 2 draws of one observation, the sampler, one training step
    def forward(m, xt, t, y, f):
        return jax.vmap(lambda xt, t: m(problem, xt, t, y, f), out_axes=(None, 0))(xt, t)

    def sample(m, z, y, f):
        return sample_posterior(problem, m, z, y, f)

    def objective(m, b):
        return losses(m, problem, b)[0][0]

    def grad(m, b):
        trained, fixed = eqx.partition(m, eqx.is_inexact_array)
        return jax.grad(lambda p: objective(eqx.combine(p, fixed), b))(trained)

    of_forward = lambda n: matmul_flops(forward, flow, draws_of(xt, n), draws_of(t, n), y, f)
    of_sampler = lambda n: matmul_flops(sample, flow, draws_of(xt, n), y, f)
    matmul = dict(
        forward_1=of_forward(1),
        forward_2=of_forward(2),
        sampler_1=of_sampler(1),
        sampler_2=of_sampler(2),
        sampler_all=of_sampler(N_POSTERIOR),
        train_forward=matmul_flops(objective, flow, batch),
        train_grad=matmul_flops(grad, flow, batch),
    )
    return dict(
        config=name,
        f0_range=problem.f0_range,
        hidden_dim=D,
        num_heads=H,
        num_blocks=L,
        head_dim=D // H,
        patch=flow.patch,
        window_bins=problem.window_bins,
        response_points=problem.response_points,
        data_tokens=N,
        sources=S,
        slots=slots.n_sources,
        sinks=Z,
        draws=cfg.draws,
        ode_steps=ODE_STEPS,
        chunk=CHUNK,
        posterior_draws=N_POSTERIOR,
        stages=stages,
        leaves=leaves,
        flops=dict(
            embed=parts,
            block=block_parts(first_block(flow.backbone.blocks), D, H, N, S, Z),
            matmul=matmul,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="*", default=CONFIGS)
    parser.add_argument("--out", type=Path, default=OUT)
    cli = parser.parse_args()
    done = set()
    if cli.out.exists():
        done = {
            json.loads(line)["config"]
            for line in cli.out.read_text().splitlines()
            if line.strip()
        }
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    # one network serves every subband: the one with the most sources sizes its slots
    whole = config.load("B")
    problems = subband_problems(whole.n_sources, **whole.problem)
    slots = max(problems.values(), key=lambda problem: problem.n_sources)
    for name in cli.configs:
        if name in done:
            print(f"{name}: already in {cli.out}", flush=True)
            continue
        start = time.perf_counter()
        band = name.split("-")[0]
        record = anatomy(name, problems[int(band[4:])], slots) | dict(
            commit=commit, seconds=round(time.perf_counter() - start, 1)
        )
        m, block = record["flops"]["matmul"], record["flops"]["block"]
        per_draw = m["forward_2"] - m["forward_1"]
        print(
            f"{name}: params {sum(math.prod(l['shape']) for l in record['leaves']):,} "
            f"per observation {m['forward_1'] - per_draw:.4g} per draw {per_draw:.4g} "
            f"block xla/matmul {block['xla'] / block['matmul']:.3f} ({record['seconds']} s)",
            flush=True,
        )
        cli.out.parent.mkdir(parents=True, exist_ok=True)
        with open(cli.out, "a") as file:
            file.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
