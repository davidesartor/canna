"""LisaFlow: shapes, permutation equivariance, the conditioning, the frame head, the draws that share their data and the attention sinks."""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from canna.lisa.network import LisaFlow
from canna.lisa.problem import WINDOW_RESPONSES, LisaGB

S, X, BINS, C, HIDDEN, HEADS = 4, 8, 64, 6, 16, 2
F, F_RANGE = 3.0e-3, (1.0e-4, 1.2e-2)


def rand(shape, seed: int = 0):
    return jax.random.normal(jax.random.key(seed), shape)


def close(a, b, atol=1e-4):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=atol, rtol=1e-4)


def differs(a, b, atol=1e-5):
    assert not np.allclose(np.asarray(a), np.asarray(b), atol=atol)


def layout(sources=S, bins=BINS):
    return LisaGB(n_sources=sources, response_points=bins // WINDOW_RESPONSES, f0_range=F_RANGE)


PROBLEM = layout()


def flow(
    sources=S,
    bins=BINS,
    hidden=HIDDEN,
    heads=HEADS,
    blocks=2,
    seed=0,
    dtype=jnp.float32,
):
    return LisaFlow(
        layout(sources, bins),
        hidden,
        heads,
        blocks,
        dtype=dtype,
        key=jax.random.key(seed),
    )


def perturbed(module, seed: int = 7, scale: float = 0.3):
    """Move every param off init: zero-init gates make a fresh network ignore its conditioning."""
    params, static = eqx.partition(module, eqx.is_inexact_array)
    leaves, treedef = jax.tree.flatten(params)
    keys = jax.random.split(jax.random.key(seed), len(leaves))
    noised = [
        p + scale * jax.random.normal(k, p.shape, p.dtype) for p, k in zip(leaves, keys)
    ]
    return eqx.combine(jax.tree.unflatten(treedef, noised), static)


def run(net, z, t, y, f):
    """The flow's mean m at z."""
    return net(PROBLEM, z, t, y, f)[1]


def frame(net, y, f, problem=PROBLEM):
    """The frame's delta, which no noisy point changes."""
    return net(problem, jnp.zeros((problem.n_sources, X)), jnp.zeros(()), y, f)[0]


def inputs(seed=1):
    return (
        rand((S, X), seed),
        jnp.asarray(0.3),
        rand((BINS, C), seed + 1),
        jnp.asarray(F),
    )


def test_output_shapes():
    assert [out.shape for out in flow()(PROBLEM, *inputs())] == [(S, 2 * X), (S, X)]


def test_a_subband_with_fewer_sources_takes_the_first_slots():
    net, few = perturbed(flow()), layout(sources=2)
    x, t, y, f = inputs()
    first = eqx.tree_at(lambda n: n.frame_slot, net, net.frame_slot[:2])
    outs = net(few, x[:2], t, y, f)
    assert [out.shape for out in outs] == [(2, 2 * X), (2, X)]
    for out, expected in zip(outs, first(few, x[:2], t, y, f)):
        close(out, expected)
    with pytest.raises(AssertionError, match="trained slots"):
        frame(net, y, f, layout(sources=S + 1))


def test_takes_one_example_and_vmaps():
    out = jax.vmap(partial(run, flow()))(
        rand((3, S, X), 1),
        rand((3,), 3),
        rand((3, BINS, C), 2),
        rand((3,), 4) * 1e-4 + F,
    )
    assert out.shape == (3, S, X)


def test_batch_rows_are_independent():
    net = perturbed(flow())
    x, t = rand((3, S, X), 1), rand((3,), 3)
    y, f = rand((3, BINS, C), 2), rand((3,), 4) * 1e-4 + F
    out = jax.vmap(partial(run, net))(x, t, y, f)
    # float32 inside, and the batch changes the summation order of the large perturbed sums
    close(out, jnp.stack([run(net, x[i], t[i], y[i], f[i]) for i in range(3)]), atol=2e-3)


@pytest.mark.parametrize("t", [0.0, 1.0])
def test_finite_at_the_time_endpoints(t):
    x, _, y, f = inputs()
    assert bool(jnp.all(jnp.isfinite(run(flow(), x, jnp.asarray(t), y, f))))


def test_draws_share_their_data_and_their_frame():
    net, (_, _, y, f) = perturbed(flow()), inputs()
    zs, ts = rand((3, S, X), 5), jnp.array([0.1, 0.5, 0.9])
    draws = jax.vmap(partial(net, PROBLEM), in_axes=(0, 0, None, None), out_axes=(None, 0))
    delta, out = draws(zs, ts, y, f)
    close(delta, frame(net, y, f), atol=2e-3)
    close(out, jnp.stack([run(net, z, t, y, f) for z, t in zip(zs, ts)]), atol=2e-3)


def test_sinks_change_the_flow_once_perturbed():
    net = perturbed(flow())
    moved = eqx.tree_at(lambda n: n.sink_slot, net, net.sink_slot + rand(net.sink_slot.shape, 5))
    differs(run(net, *inputs()), run(moved, *inputs()))


def test_the_flow_starts_at_mean_zero():
    """The head's last layer is zero-init: m is 0 at init, whatever the data and the point."""
    close(run(flow(), *inputs()), jnp.zeros((S, X)), atol=0.0)


def test_the_frame_starts_at_the_prior():
    """No bias on the frame head and a zero-init modulation: delta is 0 at init, whatever the data."""
    net = flow()
    assert net.frame_unembed.bias is None
    delta = frame(net, 10.0 * rand((BINS, C), 2), jnp.asarray(F))
    close(delta, jnp.zeros((S, 2 * X)), atol=0.0)


def test_the_frame_depends_on_y_once_perturbed():
    net, (_, _, y, f) = perturbed(flow()), inputs()
    differs(frame(net, y, f), frame(net, rand((BINS, C), 12), f))


def test_the_late_time_embedding_resolves_the_last_decades_once_perturbed():
    net, (x, _, y, f) = perturbed(flow()), inputs()
    late = lambda t: run(net, x, jnp.asarray(1 - t), y, f)
    differs(late(1e-4), late(1e-5))


def test_velocity_depends_on_t_once_perturbed():
    net, (x, _, y, f) = perturbed(flow()), inputs()
    differs(run(net, x, jnp.asarray(0.1), y, f), run(net, x, jnp.asarray(0.9), y, f))


def test_velocity_depends_on_y_once_perturbed():
    net, (x, t, _, f) = perturbed(flow()), inputs()
    differs(run(net, x, t, rand((BINS, C), 2), f), run(net, x, t, rand((BINS, C), 12), f))


def test_velocity_depends_on_where_the_signal_sits_once_perturbed():
    """The y tokens carry a learned position: moving a feature along the window matters."""
    net, (x, t, _, f) = perturbed(flow()), inputs()
    y = jnp.zeros((BINS, C)).at[2].set(5.0)
    differs(run(net, x, t, y, f), run(net, x, t, jnp.roll(y, 20, axis=0), f))


def test_data_tokens_know_their_frequency():
    """Identical tokens at different frequencies are different."""
    data = lambda f: flow().embed_data(PROBLEM, jnp.zeros((BINS, C)), jnp.asarray(f))[0]
    differs(data(F)[0], data(F)[1])
    differs(data(F), data(2 * F))


def test_velocity_depends_on_f_once_perturbed():
    """f is the window's centre frequency: the flow must know which band it is looking at"""
    net, (x, t, y, _) = perturbed(flow()), inputs()
    differs(run(net, x, t, y, jnp.asarray(1.0e-3)), run(net, x, t, y, jnp.asarray(9.0e-3)))


def test_permutation_equivariant_once_perturbed():
    """Reordering the sources with their slots reorders the output and nothing else; without their slots it changes it."""
    net = perturbed(flow())
    z, t, y, f = inputs()
    perm = jnp.array([2, 0, 3, 1])
    out = run(net, z, t, y, f)[perm]
    reordered = eqx.tree_at(lambda n: n.frame_slot, net, net.frame_slot[perm])
    close(run(reordered, z[perm], t, y, f), out, atol=2e-3)
    differs(run(net, z[perm], t, y, f), out, atol=1e-2)


def test_output_is_differentiable_in_z():
    net, (x, t, y, f) = perturbed(flow()), inputs()
    g = jax.jacobian(lambda z: run(net, z, t, y, f))(x)
    assert g.shape == (S, X, S, X) and bool(jnp.all(jnp.isfinite(g)))


def test_bf16_backbone_keeps_float32_params_and_output():
    net = flow(dtype=jnp.bfloat16)
    assert run(perturbed(net), *inputs()).dtype == jnp.float32
    assert all(
        p.dtype == jnp.float32 for p in jax.tree.leaves(eqx.filter(net, eqx.is_array))
    )


@pytest.mark.parametrize("blocks, scale", [(4, 1.0), (8, 0.5), (16, 0.25)])
def test_the_residual_branches_shrink_with_the_number_of_blocks(blocks, scale):
    assert flow(blocks=blocks).backbone.blocks.sources.branch_scale == scale


def test_no_biases_inside_the_blocks():
    assert flow().backbone.blocks.sources.mlp.linear1.bias is None
    assert flow().backbone.blocks.sources.modulation.bias is None


def test_rejects_a_window_the_patch_does_not_divide():
    with pytest.raises(AssertionError, match="not divisible by 16"):
        flow(bins=8)

