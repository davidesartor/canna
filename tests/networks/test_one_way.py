"""The one-way MMDiT: what each stream reads, the identity at init and the relative RoPE."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from canna.networks import OneWayMMDiT
from canna.networks.one_way import attention, one_way_attention, rotate

from ._helpers import close, differs, key, perturbed, rand

D, HEADS, K = 8, 2, 4
N, M, R, S = 4, 6, 3, 2
C, C_F = rand((D,), 3), rand((D,), 4)


def rope_at(positions):
    angles = 2 * jnp.pi * jnp.asarray(positions)[:, None] / jnp.array([2.0, 5.0])
    return jnp.cos(angles), jnp.sin(angles)


ROPE_X, ROPE_Y = rope_at(0.9 * jnp.arange(N)), rope_at(1.7 * jnp.arange(M))


def tokens():
    """Sources, data, registers and sinks."""
    return tuple(rand((n, D), seed) for seed, n in enumerate((N, M, R, S), 10))


def moved(z):
    """Other tokens: a uniform shift would vanish in the layer norm."""
    return z + rand(z.shape, 99)


def network(blocks=3, **kwargs):
    return OneWayMMDiT(D, HEADS, blocks, key=key(), **kwargs)


def both(net, x, y, r, s, c=C, rope_x=ROPE_X):
    """The registers and the sources; the encoded streams have another c, as in LisaFlow."""
    return net((y, r, x, s), C_F, c, ROPE_Y, rope_x)


def run(*args, **kwargs):
    return both(*args, **kwargs)[1]


def joint(net, x, y, r, s):
    """The network as one masked attention per block over the four streams."""
    encoded, decoded = jnp.arange(M + R + N + S) < M + R, jnp.arange(M + R + N + S) >= M + R
    mask = decoded[:, None] | encoded[None, :]
    still = lambda n: (jnp.ones((n, K // 2)), jnp.zeros((n, K // 2)))
    rope = tuple(map(jnp.concat, zip(ROPE_Y, still(R), ROPE_X, still(S))))
    tokens = (y, r, x, s)
    for i in range(net.blocks.qk_gain.shape[0]):
        block = jax.tree.map(lambda a: a[i] if eqx.is_array(a) else a, net.blocks)
        streams = (block.data, block.registers, block.sources, block.sinks)
        mods = [stream.modulate_by(c) for stream, c in zip(streams, (C_F, C_F, C, C))]
        heads = [a.heads(z, m, block.qk_gain) for a, z, m in zip(streams, tokens, mods)]
        q, k, v = map(jnp.concat, zip(*heads))
        h = jax.nn.dot_product_attention(rotate(q, rope), rotate(k, rope), v, mask=mask[None])
        h = jnp.split(h.reshape(-1, D), [M, M + R, M + R + N])
        tokens = tuple(a.update(z, h, m) for a, z, h, m in zip(streams, tokens, h, mods))
    return tokens[1], tokens[2]


@pytest.mark.parametrize("blocks", [1, 3])
def test_is_one_masked_attention_per_block_over_the_four_streams(blocks):
    x, y, r, s = tokens()
    net = perturbed(network(blocks))
    for out, expected in zip(both(net, x, y, r, s), joint(net, x, y, r, s)):
        close(out, expected)


def test_a_vmap_over_the_sources_computes_the_data_and_the_registers_once():
    x, y, r, s = tokens()
    net, xs, ss = perturbed(network()), rand((5, N, D), 20), rand((5, S, D), 21)
    draws = lambda x, s: both(net, x, y, r, s)
    # out_axes None is an error for an output that has a draw axis
    r_out, x_out = jax.vmap(draws, out_axes=(None, 0))(xs, ss)
    for i in range(5):
        close(r_out, draws(xs[i], ss[i])[0])
        close(x_out[i], draws(xs[i], ss[i])[1])


def test_is_the_identity_at_init():
    x, y, r, s = tokens()
    r_out, x_out = both(network(), x, y, r, s)
    close(x_out, x, atol=0.0)
    close(r_out, r, atol=0.0)


def test_the_branch_scale_multiplies_what_a_block_adds():
    x, y, r, s = tokens()

    def added(branch_scale):
        net = perturbed(network(1, branch_scale=branch_scale))
        # without the MLP, whose input holds the attention's update, the block is linear in the scale
        gates = lambda n: [
            getattr(n.blocks, name).modulation.weight
            for name in ("data", "registers", "sources", "sinks")
        ]
        net = eqx.tree_at(gates, net, replace_fn=lambda w: w.at[:, 5].set(0.0))
        r_out, x_out = both(net, x, y, r, s)
        return r_out - r, x_out - x

    for full, half in zip(added(1.0), added(0.5)):
        differs(full, jnp.zeros_like(full))
        close(half, 0.5 * full)


def test_the_branch_scale_multiplies_the_mlp_update():
    x, _, _, _ = tokens()

    def added(branch_scale):
        block = jax.tree.map(
            lambda a: a[0] if eqx.is_array(a) else a,
            perturbed(network(1, branch_scale=branch_scale)).blocks,
        )
        # no attention output, so the MLP reads the same tokens at every scale
        return block.sources.update(x, jnp.zeros_like(x), block.sources.modulate_by(C)) - x

    differs(added(1.0), jnp.zeros_like(x))
    close(added(0.5), 0.5 * added(1.0))


def test_the_sources_read_every_stream_once_perturbed():
    net = perturbed(network())
    x, y, r, s = tokens()
    out = run(net, x, y, r, s)
    differs(out[0], run(net, x.at[1:].set(moved(x[1:])), y, r, s)[0])
    differs(out, run(net, x, moved(y), r, s))
    differs(out, run(net, x, y, moved(r), s))
    differs(out, run(net, x, y, r, moved(s)))


def test_the_registers_read_the_data_and_nothing_per_draw_once_perturbed():
    net = perturbed(network())
    x, y, r, s = tokens()
    registers = lambda *args, **kwargs: both(net, *args, **kwargs)[0]
    differs(registers(x, y, r, s), registers(x, moved(y), r, s))
    differs(registers(x, y, r, s)[0], registers(x, y, r.at[1:].set(moved(r[1:])), s)[0])
    close(registers(moved(x), y, r, moved(s), c=2 * C), registers(x, y, r, s), atol=0.0)


def test_sources_are_permutation_equivariant():
    net = perturbed(network())
    x, y, r, s = tokens()
    perm = jnp.array([3, 1, 0, 2])
    permuted = run(net, x[perm], y, r, s, rope_x=tuple(a[perm] for a in ROPE_X))
    close(permuted, run(net, x, y, r, s)[perm])


def test_the_qk_gain_starts_as_the_plain_norm_and_scales_the_queries():
    data = jax.tree.map(lambda a: a[0], eqx.filter(network(1).blocks.data, eqx.is_array))
    data = eqx.combine(data, network(1).blocks.data)
    z, modulation = rand((M, D), 1), data.modulate_by(C)
    q, k, v = data.heads(z, modulation, jnp.ones(HEADS))
    close(jnp.mean(q**2, -1), jnp.ones((M, HEADS)))
    sharp, k_same, v_same = data.heads(z, modulation, jnp.array([1.0, 4.0]))
    close(sharp, q * jnp.array([1.0, 4.0])[:, None])
    close(k, k_same)
    close(v, v_same)


def test_positioned_attention_depends_on_relative_position_only():
    q, k, v = rand((N, HEADS, K), 1), rand((M, HEADS, K), 2), rand((M, HEADS, K), 3)
    attend = lambda px, py: attention(rotate(q, rope_at(px)), rotate(k, rope_at(py)), v)
    px, py = jnp.array([0.4, 3.0, 5.5, 8.0]), 1.7 * jnp.arange(M)
    out = attend(px, py)
    close(attend(px + 11.3, py + 11.3), out)
    differs(attend(px + 0.6, py), out)


def test_one_way_attention_is_one_softmax_with_a_mask():
    y, x = (tuple(rand((n, HEADS, K), 3 * n + i) for i in range(3)) for n in (M, N))
    q, k, v = map(jnp.concat, zip(y, x))
    is_y = jnp.arange(M + N) < M
    h = jax.nn.dot_product_attention(q, k, v, mask=(~is_y[:, None] | is_y[None])[None])
    close(jnp.concat(one_way_attention(y, x)), h.reshape(-1, D))


def test_every_parameter_has_a_gradient():
    net = perturbed(network())
    x, y, r, s = tokens()
    grads = eqx.filter_grad(lambda net: sum(jnp.sum(z**2) for z in both(net, x, y, r, s)))(net)
    leaves = jax.tree.leaves(eqx.filter(grads, eqx.is_inexact_array))
    assert all(jnp.all(jnp.isfinite(g)) and jnp.any(g != 0) for g in leaves)


def test_rejects_head_counts_that_do_not_divide_the_dim():
    with pytest.raises(AssertionError, match="divisible by num_heads"):
        OneWayMMDiT(9, 2, 1, key=key())
