"""LisaFlow: a one-way MMDiT over source tokens, STFT data tokens, frame registers and attention sinks, with RoPE on a shared frequency axis."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from einops import rearrange
from jaxtyping import Array, Float, Key

from ..networks import FeedForward, Modulation, OneWayMMDiT
from ..networks.one_way import Rope, Tokens
from ..networks.utils import DType, project
from .chart import SKY, prior_moments
from .problem import F0_BAND, SUBBANDS, WINDOW_RESPONSES, LisaGB, f0_window, window_start

# channels per window: re A, E, T, im A, E, T
STFT_GROUP = 6
# per source: [f0, fdot, l, b, z+ (2), z- (2)]
COORDS = 8
# log10(1 - t) clipped to [-TIME_DECADES, 0]
TIME_DECADES = 6.0
# DiT-style sinusoids of each conditioning scalar: SINUSOID_FREQS periods, geometric over SINUSOID_DECADES down from twice its span
SINUSOID_FREQS, SINUSOID_DECADES = 64, 4.0
# |z| cos k phi and |z| sin k phi of both helicity amplitudes for k = 2..HARMONICS (k = 1 is the coordinate itself)
HARMONICS = 6
HELICITY = (slice(4, 6), slice(6, 8))
# XS, the size the lrs are tuned at: the init, the residual branches and the optimizer scale from it (muP, CompleteP)
BASE_WIDTH, BASE_BLOCKS = 256, 4
# the standard normal's 90% quantile: the frame's half-width reaches from the center to the 90% quantile
Z90 = 1.2816
# the finest period of the frequency features (f0, a data token's lowest and highest bin), in bins
FREQ_FINEST_PERIOD = 1 / 64
# the widest window of the subbands, in bins
WIDEST_WINDOW = WINDOW_RESPONSES * max(points for _, points in SUBBANDS.values())
# the training diagnostics, per coordinate group: the frame per (log10 window f0 bin over the subband, log10 true snr bin
# on LOSS_LOG10_SNR), the flow per (log10(1 - t) bin on [-LOSS_TIME_DECADES, 0], snr or f0 bin)
LOSS_SNR_BINS, LOSS_LOG10_SNR = 4, (-1.0, 3.0)
LOSS_F0_BINS = 4
LOSS_TIME_BINS, LOSS_TIME_DECADES = 16, 6.0
LOSS_GROUPS = (slice(0, 1), slice(1, 2), SKY) + HELICITY


def phases(
    x: Float[Array, "..."], periods: tuple | Float[Array, "... P"]
) -> Float[Array, "... P"]:
    """x as an angle over each period: turned in x's own precision, then float32."""
    turns = jnp.mod(x[..., None] / jnp.asarray(periods), 1.0)
    return 2 * jnp.pi * turns.astype(jnp.float32)


def sinusoids(
    x: Float[Array, "..."], periods: tuple | Float[Array, "... P"]
) -> Float[Array, "... 2*P"]:
    """cos and sin of the phases."""
    angles = phases(x, periods)
    return jnp.concat([jnp.cos(angles), jnp.sin(angles)], axis=-1)


def stft_tokens(y: Float[Array, "F 6"], patch: int) -> Float[Array, "N P"]:
    """Each token's `patch` bins as its band's time samples (orthonormal inverse DFT): asinh|z| and gated phase."""
    z = y[:, :3] + 1j * y[:, 3:]
    z = jnp.fft.ifft(rearrange(z, "(n p) c -> n p c", p=patch), axis=1, norm="ortho")
    phase = z * jax.lax.rsqrt(1.0 + jnp.square(jnp.abs(z)))
    flat = lambda a: rearrange(a, "n p c -> n (p c)")
    return jnp.concat(
        [flat(jnp.arcsinh(jnp.abs(z))), flat(phase.real), flat(phase.imag)], axis=-1
    ).astype(y.dtype)


def reference_frame(
    problem: LisaGB, delta: Float[Array, "S 16"], f: Float[Array, ""]
) -> tuple[Float[Array, "S 8"], Float[Array, "S 8"]]:
    """The frame per slot, the center and log half-width of x1's 10-90% interval: the prior's, moved by delta."""
    prior_mean, prior_std = prior_moments(problem, f)
    delta_mu, delta_s = jnp.split(delta, 2, axis=-1)
    prior_half_width = Z90 * prior_std
    return prior_mean + prior_half_width * delta_mu, jnp.log(prior_half_width) + delta_s


def path_angle(log_sigma: Float[Array, "*S"], t: Float[Array, "..."]) -> Float[Array, "*S"]:
    """theta = atan2(sigma t, 1 - t), from 0 at the base draw z0 to pi/2 at x1.

    With k = (x1 - mu) / sigma, the noisy point in the frame is w = k sin(theta) + z0 cos(theta), and it moves along
    dw/dtheta = k cos(theta) - z0 sin(theta), the flow's target: 0 on average when the posterior is the frame's normal.
    """
    return jnp.arctan2(jnp.exp(log_sigma) * t, 1 - t)


class LisaFlow(eqx.Module):
    """A frame per source from the data alone, and the mean m of the flow's target in it (path_angle).

    The source tokens see the noisy point in the chart's own coordinates, never the frame, which only scales the output.
    The sources are slots by falling snr over the unresolved sources: a source token and its frame register carry the same slot embedding. One
    network serves every subband: the window's size comes from the problem and y, its place from f. A subband with fewer
    sources than the network was built for takes the first slots, the loudest.
    """

    dtype: DType = eqx.field(static=True)
    patch: int = eqx.field(static=True)
    rope_periods: tuple[float, ...] = eqx.field(static=True)
    freq_periods: tuple[float, ...] = eqx.field(static=True)
    c_periods: tuple[tuple[float, ...], ...] = eqx.field(static=True)
    x_embed: eqx.nn.Linear
    f0_mlp: FeedForward
    y_embed: eqx.nn.Linear
    band_mlp: FeedForward
    c_mlp: FeedForward
    sink_slot: Float[Array, "N D"]
    backbone: OneWayMMDiT
    x_modulation: Modulation
    x_unembed: FeedForward
    frame_slot: Float[Array, "S D"]
    frame_modulation: Modulation
    frame_unembed: eqx.nn.Linear

    def __init__(
        self,
        problem: LisaGB,
        hidden_dim: int = 512,
        num_heads: int = 8,
        num_blocks: int = 8,
        patch: int = 16,
        sinks: int = 4,
        dtype: DType = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        *,
        key: Key[Array, ""],
    ):
        assert (
            problem.window_bins % patch == 0
        ), f"window of {problem.window_bins} bins is not divisible by {patch}"
        assert (
            hidden_dim // num_heads % 2 == 0
        ), "RoPE pairs a head's dims: head_dim must be even"
        # x64 is on, so a None dtype would mean float64
        assert (
            dtype is not None and param_dtype is not None
        ), "dtype and param_dtype must be explicit"
        self.dtype, self.patch = dtype, patch
        # RoPE periods in Hz, log-spaced from 2 bins to twice the widest window, one per head-dim pair
        pairs = hidden_dim // num_heads // 2
        self.rope_periods = tuple(
            float(2.0 * WIDEST_WINDOW ** (k / max(pairs - 1, 1))) / problem.t_obs
            for k in range(pairs)
        )
        # the frequency features' periods in Hz: octaves from FREQ_FINEST_PERIOD bins to past twice the band's top
        top_bin = F0_BAND[1] * problem.t_obs
        self.freq_periods = tuple(
            FREQ_FINEST_PERIOD * 2.0**k / problem.t_obs
            for k in range(math.ceil(math.log2(2 * top_bin / FREQ_FINEST_PERIOD)) + 1)
        )
        # the conditioning scalars t and log10(1 - t), each over its span
        spans = (1.0, TIME_DECADES)
        self.c_periods = tuple(
            tuple(
                2.0 * span * 10.0 ** (-SINUSOID_DECADES * k / (SINUSOID_FREQS - 1))
                for k in range(SINUSOID_FREQS)
            )
            for span in spans
        )

        # eqx.nn's dtype is the parameter dtype; the compute dtype is applied in __call__
        kwargs = dict(dtype=param_dtype)
        keys = iter(jr.split(key, 12))
        # the noisy point, the guess of x1 from it and the guess's helicity harmonics
        self.x_embed = eqx.nn.Linear(
            2 * COORDS + 4 * (HARMONICS - 1), hidden_dim, key=next(keys), **kwargs
        )
        # f0; and the lowest and highest frequency of a data token or of the window, whose c_f conditions the data stream
        n_freq = 2 * len(self.freq_periods)
        self.f0_mlp = FeedForward(
            n_freq, hidden_dim, hidden_dim, key=next(keys), **kwargs
        )
        self.y_embed = eqx.nn.Linear(
            3 * patch * 3, hidden_dim, key=next(keys), **kwargs
        )
        self.band_mlp = FeedForward(
            2 * n_freq, hidden_dim, hidden_dim, key=next(keys), **kwargs
        )
        # the conditioning scalars (t, log10(1 - t))
        self.c_mlp = FeedForward(
            2 * SINUSOID_FREQS * len(spans),
            hidden_dim,
            hidden_dim,
            key=next(keys),
            **kwargs,
        )

        # attention sinks: per-draw tokens that start from c, each with its own embedding
        self.sink_slot = 0.02 * jr.normal(next(keys), (sinks, hidden_dim), param_dtype)
        # the blocks' learned updates add up along the stream, so each shrinks as 1 / blocks
        self.backbone = OneWayMMDiT(
            hidden_dim,
            num_heads,
            num_blocks,
            branch_scale=BASE_BLOCKS / num_blocks,
            key=next(keys),
            **kwargs,
        )
        self.x_modulation = Modulation(hidden_dim, key=next(keys), **kwargs)
        # the mean of the target per coordinate, zero at init
        x_unembed = FeedForward(
            hidden_dim, hidden_dim, COORDS, key=next(keys), **kwargs
        )
        self.x_unembed = eqx.tree_at(
            lambda head: (head.linear2.weight, head.linear2.bias),
            x_unembed,
            replace_fn=jnp.zeros_like,
        )
        # the frame's (delta_mu, delta_s) per slot: no bias, so the zero-init modulation starts it at the prior
        self.frame_slot = 0.02 * jr.normal(
            next(keys), (problem.n_sources, hidden_dim), param_dtype
        )
        self.frame_modulation = Modulation(hidden_dim, key=next(keys), **kwargs)
        frame_unembed = eqx.nn.Linear(
            hidden_dim, 2 * COORDS, use_bias=False, key=next(keys), **kwargs
        )
        # an output layer's init std falls as 1 / width, not 1 / sqrt(width) (muP)
        self.frame_unembed = eqx.tree_at(
            lambda linear: linear.weight,
            frame_unembed,
            replace_fn=lambda w: w * math.sqrt(BASE_WIDTH / hidden_dim),
        )

    def embed_band(self, band: Float[Array, "... 2"]) -> Float[Array, "... D"]:
        """The embedding of a band's lowest and highest frequency in Hz, a data token's or the window's."""
        features = sinusoids(band, self.freq_periods)
        return self.band_mlp(rearrange(features, "... e p -> ... (e p)"))

    def source_bins(
        self, problem: LisaGB, x_f: Float[Array, "..."], f: Float[Array, ""]
    ) -> Float[Array, "..."]:
        """The bin of f0, from the window start, for the flow coordinate x_f (log f0 mapped onto [-1, 1])."""
        start, (low, high) = window_start(problem, f), problem.f0_bins
        # f0 = c exp(x_f h): c the geometric centre, h half the log span; c - start cancels start exactly
        half_log_span = 0.5 * jnp.log1p((high - low) / (start + low))
        centre = jnp.sqrt((start + low) * (start + high))
        centre_offset = (start * (low + high) + low * high) / (centre + start)
        return centre_offset + centre * jnp.expm1(x_f * half_log_span)

    def cast(self, module: eqx.Module) -> eqx.Module:
        """A module in the compute dtype; the stored params keep param_dtype."""
        params, static = eqx.partition(module, eqx.is_inexact_array)
        return eqx.combine(jax.tree.map(lambda p: p.astype(self.dtype), params), static)

    def embed_data(
        self, problem: LisaGB, y: Float[Array, "F 6"], f: Float[Array, ""]
    ) -> tuple[Float[Array, "N D"], Float[Array, "N P"]]:
        """The data tokens and their RoPE angles."""
        assert (
            y.shape[-1] == STFT_GROUP
        ), f"expected {STFT_GROUP} data channels, got {y.shape[-1]}"
        y = y.astype(jnp.float32)
        tokens_y = project(self.y_embed, stft_tokens(y, self.patch))

        # each data token's lowest and highest frequency in Hz for its embedding, their mean for RoPE
        start = window_start(problem, f)
        lowest = self.patch * jnp.arange(tokens_y.shape[0], dtype=jnp.float64)
        band = (
            jnp.stack([start + lowest, start + lowest + self.patch - 1], -1)
            / problem.t_obs
        )
        return tokens_y + self.embed_band(band), phases(band.mean(-1), self.rope_periods)

    def embed_sources(
        self,
        problem: LisaGB,
        xt: Float[Array, "S X"],
        t: Float[Array, ""],
        f: Float[Array, ""],
    ) -> tuple[Float[Array, "S D"], Float[Array, " D"], Float[Array, "S P"]]:
        """The source tokens, the embedding of t and the tokens' RoPE angles."""
        # x1's mean given xt under a standard normal prior: 0 at t = 0, xt at t = 1
        x = t * xt / (jnp.square(t) + jnp.square(1 - t))
        # t on its own and as log10(1 - t), resolving the last decades before the data
        late = jnp.log10(jnp.maximum(1 - t, 10.0**-TIME_DECADES))
        scalars = jnp.stack([t, late + TIME_DECADES])
        c = self.c_mlp(rearrange(sinusoids(scalars, self.c_periods), "s k -> (s k)"))

        # each helicity amplitude z = |z| e^{i phi} with its harmonics |z| e^{i k phi} beside it, which vanish with it
        # (no gradient at z = 0: fine while nothing differentiates the flow in x)
        first = HELICITY[0].start
        z = x[:, first::2] + 1j * x[:, first + 1 :: 2]
        k_phi = jnp.angle(z)[..., None] * jnp.arange(2, HARMONICS + 1)
        harmonics = rearrange(jnp.abs(z)[..., None] * jnp.exp(1j * k_phi), "s c k -> s (c k)")
        features = jnp.concat([xt, x, harmonics.real, harmonics.imag], axis=-1)
        tokens_x = project(self.x_embed, features.astype(jnp.float32))

        # f0 in Hz, before any cast, for its embedding and RoPE
        f0 = (
            window_start(problem, f) + self.source_bins(problem, x[:, 0], f)
        ) / problem.t_obs
        tokens_x = tokens_x + self.f0_mlp(sinusoids(f0, self.freq_periods))
        return tokens_x, c, phases(f0, self.rope_periods)

    def embed(
        self,
        problem: LisaGB,
        xt: Float[Array, "S X"],
        t: Float[Array, ""],
        y: Float[Array, "F 6"],
        f: Float[Array, ""],
    ) -> tuple[Tokens, Float[Array, " D"], Float[Array, " D"], Rope, Rope]:
        """The backbone's inputs in the compute dtype: the four streams, the data's and the sources' conditioning and RoPEs."""
        assert (
            problem.n_sources <= self.frame_slot.shape[0]
        ), f"{problem.n_sources} sources, but only {self.frame_slot.shape[0]} trained slots"
        slots = self.frame_slot[: problem.n_sources]
        c_f = self.embed_band(jnp.stack(f0_window(problem, f)))
        tokens_y, angles_y = self.embed_data(problem, y, f)
        tokens_x, c_t, angles_x = self.embed_sources(problem, xt, t, f)
        c = c_t + c_f

        tokens = (tokens_y, c_f + slots, tokens_x + slots, c + self.sink_slot)
        tokens, c_f, c = jax.tree.map(lambda a: a.astype(self.dtype), (tokens, c_f, c))
        rope = lambda angles: (jnp.cos(angles), jnp.sin(angles))
        return tokens, c_f, c, rope(angles_y), rope(angles_x)

    def largest_activations(self, *inputs) -> Float[Array, "4"]:
        """The largest absolute activation of the data, registers, sources and sinks over the blocks, at __call__'s inputs."""
        _, largest = self.cast(self.backbone).run(*self.embed(*inputs))
        return jnp.max(largest, axis=0).astype(jnp.float32)

    def __call__(
        self,
        problem: LisaGB,
        xt: Float[Array, "S X"],
        t: Float[Array, ""],
        y: Float[Array, "F 6"],
        f: Float[Array, ""],
    ) -> tuple[Float[Array, "S 16"], Float[Array, "S 8"]]:
        """The frame's (delta_mu, delta_s) per slot, and the mean m of the target at xt = (1 - t) z0 + t x1.

        The frame is a function of (y, f) alone: vmap over (xt, t) with out_axes (None, 0) and the data is processed once.
        """
        tokens, c_f, c, rope_y, rope_x = self.embed(problem, xt, t, y, f)
        # the network computes in self.dtype up to the frame's and the target's last projections
        frames, h = self.cast(self.backbone)(tokens, c_f, c, rope_y, rope_x)
        frames, gate = self.cast(self.frame_modulation)(frames, c_f)
        h, _ = self.cast(self.x_modulation)(h, c)
        delta = project(self.frame_unembed, (frames * gate).astype(jnp.float32))
        return delta, self.cast(self.x_unembed)(h).astype(jnp.float32)
