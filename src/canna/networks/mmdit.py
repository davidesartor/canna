from jaxtyping import Array, Float, Key
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from einops import rearrange

from .utils import FeedForward, Modulation, apply_stacked, stacked_linear


class MultiStreamAttention(eqx.Module):
    """Two token streams attending jointly, each with its own projections."""

    num_heads: int = eqx.field(static=True)
    qkv_proj_x: eqx.nn.Linear
    qkv_proj_y: eqx.nn.Linear
    out_proj_x: eqx.nn.Linear
    out_proj_y: eqx.nn.Linear

    def __init__(
        self,
        dim: int,
        num_heads: int,
        use_bias: bool = False,
        *,
        key: Key[Array, ""],
        **kwargs,
    ):
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        keys = iter(jr.split(key, 4))
        kwargs = dict(use_bias=use_bias, **kwargs)
        self.num_heads = num_heads
        # q, k and v as three stacked maps, so Muon orthogonalises each on its own
        self.qkv_proj_x = stacked_linear(3, dim, dim, key=next(keys), **kwargs)
        self.qkv_proj_y = stacked_linear(3, dim, dim, key=next(keys), **kwargs)
        self.out_proj_x = eqx.nn.Linear(dim, dim, key=next(keys), **kwargs)
        self.out_proj_y = eqx.nn.Linear(dim, dim, key=next(keys), **kwargs)

    def heads(
        self, linear: eqx.nn.Linear, z: Float[Array, "T D"]
    ) -> tuple[Float[Array, "T H K"], Float[Array, "T H K"], Float[Array, "T H K"]]:
        """One stream's q, k and v, with q and k rms-normalised."""
        split = lambda a: rearrange(a, "n (h k) -> n h k", h=self.num_heads)
        q, k, v = map(split, apply_stacked(linear, z))
        rms_norm = lambda a: a * jax.lax.rsqrt(
            jnp.mean(jnp.square(a), axis=-1, keepdims=True) + 1e-6
        )
        return rms_norm(q), rms_norm(k), v

    def __call__(
        self, x: Float[Array, "N D"], y: Float[Array, "M D"]
    ) -> tuple[Float[Array, "N D"], Float[Array, "M D"]]:
        qkv_x, qkv_y = self.heads(self.qkv_proj_x, x), self.heads(self.qkv_proj_y, y)
        q, k, v = (jnp.concat([a, b]) for a, b in zip(qkv_x, qkv_y))
        # dot_product_attention wants a leading batch axis
        h = jax.nn.dot_product_attention(q[None], k[None], v[None])[0]
        x, y = jnp.split(rearrange(h, "n h k -> n (h k)"), [x.shape[0]])
        return jax.vmap(self.out_proj_x)(x), jax.vmap(self.out_proj_y)(y)


class MMDiTBlock(eqx.Module):
    mod_x_attn: Modulation
    mod_y_attn: Modulation
    mod_x_mlp: Modulation
    mod_y_mlp: Modulation
    attention: MultiStreamAttention
    mlp_x: FeedForward
    mlp_y: FeedForward

    def __init__(
        self, dim: int, num_heads: int, expand: int, *, key: Key[Array, ""], **kwargs
    ):
        keys = iter(jr.split(key, 7))
        self.mod_x_attn = Modulation(dim, key=next(keys), **kwargs)
        self.mod_y_attn = Modulation(dim, key=next(keys), **kwargs)
        self.mod_x_mlp = Modulation(dim, key=next(keys), **kwargs)
        self.mod_y_mlp = Modulation(dim, key=next(keys), **kwargs)
        self.attention = MultiStreamAttention(dim, num_heads, key=next(keys), **kwargs)
        self.mlp_x = FeedForward(dim, expand * dim, dim, key=next(keys), **kwargs)
        self.mlp_y = FeedForward(dim, expand * dim, dim, key=next(keys), **kwargs)

    def __call__(
        self, x: Float[Array, "N D"], y: Float[Array, "M D"], c: Float[Array, " D"]
    ) -> tuple[Float[Array, "N D"], Float[Array, "M D"]]:
        hx, gate_x = self.mod_x_attn(x, c)
        hy, gate_y = self.mod_y_attn(y, c)
        hx, hy = self.attention(hx, hy)
        x = x + hx * gate_x
        y = y + hy * gate_y

        hx, gate_x = self.mod_x_mlp(x, c)
        hy, gate_y = self.mod_y_mlp(y, c)
        x = x + jax.vmap(self.mlp_x)(hx) * gate_x
        y = y + jax.vmap(self.mlp_y)(hy) * gate_y
        return x, y


class MMDiT(eqx.Module):
    """Two token streams attending jointly through a stack of blocks, both gated by c."""

    blocks: MMDiTBlock

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_blocks: int,
        expand: int = 2,
        *,
        key: Key[Array, ""],
        **kwargs,
    ):
        make_block = lambda key: MMDiTBlock(
            hidden_dim, num_heads, expand, key=key, **kwargs
        )
        self.blocks = eqx.filter_vmap(make_block)(jr.split(key, num_blocks))

    def __call__(
        self, x: Float[Array, "N D"], y: Float[Array, "M D"], c: Float[Array, " D"]
    ) -> tuple[Float[Array, "N D"], Float[Array, "M D"]]:
        # one compiled block body, scanned over the stacked block params
        params, static = eqx.partition(self.blocks, eqx.is_array)

        @jax.checkpoint
        def scan_blocks(carry, block):
            return eqx.combine(block, static)(*carry, c), None

        (x, y), _ = jax.lax.scan(scan_blocks, (x, y), params)
        return x, y
