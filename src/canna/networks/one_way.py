"""The one-way MMDiT: data, register, source and sink tokens in one masked attention per block, where the data and registers never read the rest."""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from einops import rearrange
from jaxtyping import Array, Float, Key

from .utils import FeedForward, apply_stacked, project, stacked_linear

# (cos, sin) of each token's RoPE angles
Rope = tuple[Float[Array, "T P"], Float[Array, "T P"]]
# the queries, keys and values of a group of tokens
Heads = tuple[Float[Array, "T H K"], Float[Array, "T H K"], Float[Array, "T H K"]]
# the data, register, source and sink tokens
Tokens = tuple[
    Float[Array, "M D"], Float[Array, "R D"], Float[Array, "N D"], Float[Array, "S D"]
]


def rotate(z: Float[Array, "T H K"], rope: Rope) -> Float[Array, "T H K"]:
    """Rotate each (first half, second half) pair of a head's dims by its token's angle."""
    a, b = jnp.split(z, 2, axis=-1)
    cos, sin = (rearrange(angle, "t p -> t 1 p").astype(z.dtype) for angle in rope)
    return jnp.concat([a * cos - b * sin, a * sin + b * cos], axis=-1)


def add_still(rope: Rope, n: int) -> Rope:
    """The rope with n more tokens, which have no position and turn by no angle."""
    cos, sin = rope
    zeros = jnp.zeros((n, cos.shape[1]), cos.dtype)
    return jnp.concat([cos, zeros + 1]), jnp.concat([sin, zeros])


def rms_norm(z: Float[Array, "T H K"]) -> Float[Array, "T H K"]:
    return z * jax.lax.rsqrt(jnp.mean(jnp.square(z), axis=-1, keepdims=True) + 1e-6)


def attention(
    q: Float[Array, "N H K"], k: Float[Array, "T H K"], v: Float[Array, "T H K"]
) -> Float[Array, "N D"]:
    """Flash attention for bf16 on a GPU, which needs Ampere or newer."""
    flash = jax.default_backend() == "gpu" and q.dtype == jnp.bfloat16
    h = jax.nn.dot_product_attention(q, k, v, implementation="cudnn" if flash else "xla")
    return rearrange(h, "n h k -> n (h k)")


def one_way_attention(
    y: Heads, x: Heads
) -> tuple[Float[Array, "M D"], Float[Array, "N D"]]:
    """One attention over the tokens of y and x, masked so that y never reads x.

    Split along its mask: under a vmap over x alone, y is computed once.
    """
    keys_values = (jnp.concat(pair) for pair in zip(y[1:], x[1:]))
    return attention(*y), attention(x[0], *keys_values)


def modulate(
    z: Float[Array, "T D"], shift: Float[Array, " D"], scale: Float[Array, " D"]
) -> Float[Array, "T D"]:
    return jax.nn.standardize(z, axis=-1) * (1 + scale) + shift


class Stream(eqx.Module):
    """One token stream's weights in a block: its modulation by c, its q, k and v, and its attention and MLP updates."""

    modulation: eqx.nn.Linear
    qkv_proj: eqx.nn.Linear
    out_proj: eqx.nn.Linear
    mlp: FeedForward
    branch_scale: float = eqx.field(static=True)

    def __init__(
        self, dim: int, expand: int, branch_scale: float = 1.0, *, key: Key[Array, ""], **kwargs
    ):
        self.branch_scale = branch_scale
        keys = jr.split(key, 4)
        # the shift, scale and gate of the attention, then of the MLP: zero-init, so every update starts as the identity
        self.modulation = jax.tree.map(
            jnp.zeros_like, stacked_linear(6, dim, dim, key=keys[0], **kwargs)
        )
        self.qkv_proj = stacked_linear(3, dim, dim, key=keys[1], **kwargs)
        self.out_proj = eqx.nn.Linear(dim, dim, key=keys[2], **kwargs)
        self.mlp = FeedForward(dim, expand * dim, dim, key=keys[3], **kwargs)

    def modulate_by(self, c: Float[Array, " D"]) -> tuple[Float[Array, " D"], ...]:
        """The attention's and the MLP's shift, scale and gate."""
        return apply_stacked(self.modulation, jax.nn.silu(c))

    def heads(
        self,
        z: Float[Array, "T D"],
        modulation: tuple[Float[Array, " D"], ...],
        qk_gain: Float[Array, " H"],
    ) -> Heads:
        """q, k and v, with q and k rms-normalised, and q times the per-head gain."""
        shift, scale, *_ = modulation
        split = lambda a: rearrange(a, "t (h k) -> t h k", h=qk_gain.shape[0])
        q, k, v = map(split, apply_stacked(self.qkv_proj, modulate(z, shift, scale)))
        return rms_norm(q) * qk_gain[:, None], rms_norm(k), v

    def update(
        self,
        z: Float[Array, "T D"],
        h: Float[Array, "T D"],
        modulation: tuple[Float[Array, " D"], ...],
    ) -> Float[Array, "T D"]:
        """The tokens after the attention output h and the MLP, each update times branch_scale."""
        _, _, gate, shift, scale, gate_mlp = modulation
        z = z + project(self.out_proj, h) * gate * self.branch_scale
        return z + self.mlp(modulate(z, shift, scale)) * gate_mlp * self.branch_scale


class OneWayBlock(eqx.Module):
    """One attention over four streams, each with its own weights: the data and the registers never read the sources and the sinks."""

    qk_gain: Float[Array, " H"]
    data: Stream
    registers: Stream
    sources: Stream
    sinks: Stream

    def __init__(
        self,
        dim: int,
        num_heads: int,
        expand: int,
        branch_scale: float = 1.0,
        *,
        key: Key[Array, ""],
        **kwargs,
    ):
        self.qk_gain = jnp.ones((num_heads,), kwargs.get("dtype", jnp.float32))
        self.data, self.registers, self.sources, self.sinks = (
            Stream(dim, expand, branch_scale, key=key, **kwargs) for key in jr.split(key, 4)
        )

    def __call__(
        self, tokens: Tokens, c_y: Float[Array, " D"], c_x: Float[Array, " D"], rope_y: Rope, rope_x: Rope
    ) -> Tokens:
        streams = (self.data, self.registers, self.sources, self.sinks)
        modulations = [a.modulate_by(c) for a, c in zip(streams, (c_y, c_y, c_x, c_x))]
        heads = [
            stream.heads(z, modulation, self.qk_gain)
            for stream, z, modulation in zip(streams, tokens, modulations)
        ]

        def positioned(heads: list[Heads], rope: Rope) -> Heads:
            q, k, v = map(jnp.concat, zip(*heads))
            return rotate(q, rope), rotate(k, rope), v

        y, _, x, _ = tokens
        h_y, h_x = one_way_attention(
            positioned(heads[:2], rope_y), positioned(heads[2:], rope_x)
        )
        h = jnp.split(h_y, [y.shape[0]]) + jnp.split(h_x, [x.shape[0]])
        return tuple(
            stream.update(z, h_z, modulation)
            for stream, z, h_z, modulation in zip(streams, tokens, h, modulations)
        )


class OneWayMMDiT(eqx.Module):
    """The four streams through every block. Under a vmap over the sources and the sinks alone, the data and the registers are computed once."""

    blocks: OneWayBlock

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_blocks: int,
        expand: int = 2,
        branch_scale: float = 1.0,
        *,
        key: Key[Array, ""],
        **kwargs,
    ):
        assert hidden_dim % num_heads == 0, "dim should be divisible by num_heads"
        # no biases: every parameter but the qk gain is a matrix Muon can take
        make = partial(
            OneWayBlock, hidden_dim, num_heads, expand, branch_scale, use_bias=False, **kwargs
        )
        self.blocks = eqx.filter_vmap(lambda key: make(key=key))(jr.split(key, num_blocks))

    def run(
        self, tokens: Tokens, c_y: Float[Array, " D"], c_x: Float[Array, " D"], rope_y: Rope, rope_x: Rope
    ) -> tuple[Tokens, Float[Array, "L 4"]]:
        """The streams after the last block, and each one's largest absolute entry after every block."""
        _, r, _, s = tokens
        rope_y, rope_x = add_still(rope_y, r.shape[0]), add_still(rope_x, s.shape[0])

        def step(tokens: Tokens, block: OneWayBlock) -> tuple[Tokens, Float[Array, "4"]]:
            tokens = block(tokens, c_y, c_x, rope_y, rope_x)
            return tokens, jnp.stack([jnp.max(jnp.abs(z)) for z in tokens])

        # the backward pass recomputes each block from its input tokens, the only activations kept;
        # inside a loop nothing can merge the two computations, so no barrier is needed
        return jax.lax.scan(jax.checkpoint(step, prevent_cse=False), tokens, self.blocks)

    def __call__(
        self, tokens: Tokens, c_y: Float[Array, " D"], c_x: Float[Array, " D"], rope_y: Rope, rope_x: Rope
    ) -> tuple[Float[Array, "R D"], Float[Array, "N D"]]:
        """The registers and the sources after the last block; c_y and rope_y are the data's, c_x and rope_x the sources'."""
        # nothing reads the data and the sinks after the last block, so its updates of them get no gradient
        (_, r, x, _), _ = self.run(tokens, c_y, c_x, rope_y, rope_x)
        return r, x
