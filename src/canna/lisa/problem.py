"""The LisaGB problem, one of five subbands with its sliding frequency window, and the TDI noise."""

import equinox as eqx
import jax.numpy as jnp
import lisaorbits
from jaxgb import jaxgb
from jaxtyping import Array, Float, Int

from .physics import SPEED_OF_LIGHT

WINDOW_STRIDE = 2  # window starts snap to even bins
# the window spans 2 responses; f0 keeps half a response clear of each edge, so 1 is drawable
WINDOW_RESPONSES = 2
# the subbands: the window centres' f0 range [Hz] and a source's response bins, which keep 98% of the snr² of
# 99% of the visible sources (reports/prior/response-span); subband 1 holds no resolvable one (reports/prior/source-count)
SUBBANDS = {
    1: ((0.4e-3, 0.76e-3), 16),
    2: ((0.76e-3, 1.6e-3), 32),
    3: ((1.6e-3, 3.1e-3), 64),
    4: ((3.1e-3, 7.5e-3), 128),
    5: ((7.5e-3, 16e-3), 256),
}
# neighbouring subbands blend over this factor in f0 on each side of their shared edge
OVERLAP = 1.1
# the window centres' broken power law: the peak [Hz] and the e-folding widths in ln f below and above it.
# It follows the resolvable sources' f0 (3.14 mHz, 0.12 and 0.25, reports/prior/source-count), a little wider
WINDOW_F0 = (3.2e-3, 0.15, 0.3)
# the catalogue's band, over which its sources are counted: it starts below the subbands
F0_BAND = (0.1e-3, 16e-3)


class LisaGB(eqx.Module):
    """Galactic binaries seen by LISA in one sliding frequency window; the n_sources loudest are inferred."""

    n_sources: int = eqx.field(static=True, default=16)
    t_obs: float = eqx.field(static=True, default=2 * 365.25 * 24 * 60 * 60)  # 2yr [s]
    # a source's response bins
    response_points: int = eqx.field(static=True, default=SUBBANDS[3][1])
    oms_noise: float = eqx.field(static=True, default=15.0)
    acceleration_noise: float = eqx.field(static=True, default=3.0)
    # the subband's edges: sources follow the catalogue on both sides of them
    f0_range: tuple[float, float] = eqx.field(static=True, default=SUBBANDS[3][0])
    # the factors by which window centres reach past the lower and upper edge
    overlap: tuple[float, float] = eqx.field(static=True, default=(1.0, 1.0))
    # the window centres' broken power law; a narrow one trains on a slice of the band
    window_f0: tuple[float, float, float] = eqx.field(static=True, default=WINDOW_F0)
    response: jaxgb.JaxGB = eqx.field(init=False, static=True)

    def __post_init__(self):
        self.f0_range = tuple(self.f0_range)
        self.overlap = tuple(self.overlap)
        self.window_f0 = tuple(self.window_f0)
        assert (
            self.response_points & (self.response_points - 1) == 0
        ), f"response_points={self.response_points} is not a power of two"

        self.response = jaxgb.JaxGB(
            lisaorbits.EqualArmlengthOrbits(), t_obs=self.t_obs, n=self.response_points
        )
        # jaxgb does not fold the -f0 lobe in, so no source in reach may straddle DC
        lowest = self.centre_range[0] * self.t_obs - self.window_bins
        assert lowest > 0, f"f0_min={self.centre_range[0]:.1e}Hz straddles DC"

    @property
    def window_bins(self) -> int:
        return WINDOW_RESPONSES * self.response_points

    @property
    def centre_range(self) -> tuple[float, float]:
        """The lowest and highest window centre [Hz], overlaps included."""
        return self.f0_range[0] / self.overlap[0], self.f0_range[1] * self.overlap[1]

    @property
    def f0_bins(self) -> tuple[int, int]:
        """The bins of the window f0 is drawn from: where a source's whole response fits inside it."""
        guard = self.response_points // 2
        return guard, self.window_bins - guard


def subband_problems(n_sources: dict[int, int], **fields) -> dict[int, LisaGB]:
    """The LisaGB of each subband, with its own number of inferred sources; `fields` are shared by all."""
    return {
        band: LisaGB(
            n_sources=n_sources[band],
            f0_range=f0_range,
            # the outer edges have no neighbour to blend with
            overlap=tuple(OVERLAP if b in SUBBANDS else 1.0 for b in (band - 1, band + 1)),
            response_points=response_points,
            **fields,
        )
        for band, (f0_range, response_points) in SUBBANDS.items()
    }


def window_centre(problem: LisaGB, f_centre: Float[Array, ""]) -> Float[Array, ""]:
    """Centre frequency of the window on the stride grid nearest f_centre."""
    return (window_start(problem, f_centre) + problem.window_bins / 2) / problem.t_obs


def window_start(problem: LisaGB, f: Float[Array, ""]) -> Int[Array, ""]:
    """First rfft bin of the window centred at f."""
    index = jnp.round((f * problem.t_obs - problem.window_bins / 2) / WINDOW_STRIDE)
    return (index * WINDOW_STRIDE).astype(int)


def f0_window(
    problem: LisaGB, f: Float[Array, ""]
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """The f0 range [Hz] the window at f infers sources in."""
    start = window_start(problem, f)
    low, high = problem.f0_bins
    return (start + low) / problem.t_obs, (start + high) / problem.t_obs


def window_freqs(problem: LisaGB, f: Float[Array, ""]) -> Float[Array, " F"]:
    return (window_start(problem, f) + jnp.arange(problem.window_bins)) / problem.t_obs


def single_link_noise(
    problem: LisaGB, f: Float[Array, "..."]
) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
    """One link's optical-metrology [m^2/Hz] and test-mass-acceleration [m^2 s^-4/Hz] noise."""
    f = jnp.abs(f)
    optical_metrology = problem.oms_noise**2 * 1e-24 * (1.0 + (0.002 / f) ** 4)
    test_mass_acceleration = (
        problem.acceleration_noise**2
        * 1e-30
        * (1.0 + (0.0004 / f) ** 2)
        * (1.0 + (f / 0.008) ** 4)
    )
    return optical_metrology, test_mass_acceleration


def sky_averaged_sensitivity(
    problem: LisaGB, f: Float[Array, "..."]
) -> Float[Array, "..."]:
    """Sky-averaged strain sensitivity (arXiv:1803.01944 eq. 13), for the chart's amplitude unit only."""
    arm_length = problem.response.arm_length
    f = jnp.abs(f)
    f_star = SPEED_OF_LIGHT / (2.0 * jnp.pi * arm_length)
    p_oms, p_acc = single_link_noise(problem, f)
    return (
        (10.0 / (3.0 * arm_length**2))
        * (p_oms + 4.0 * p_acc / (2.0 * jnp.pi * f) ** 4)
        * (1.0 + 0.6 * (f / f_star) ** 2)
    )


def amplitude_unit(problem: LisaGB, f: Float[Array, ""]) -> Float[Array, ""]:
    """The helicity chart's amplitude unit at f, sqrt(sky-averaged sensitivity / t_obs): about snr 1."""
    return jnp.sqrt(sky_averaged_sensitivity(problem, f) / problem.t_obs)


def noise_psd(problem: LisaGB, f: Float[Array, "..."]) -> Float[Array, "... 3"]:
    """TDI 1.5 A/E/T noise PSD (arXiv:2108.01167), in fractional frequency like jaxgb's get_tdi."""
    arm_length = problem.response.arm_length
    f = jnp.abs(f)
    arm_phase = 2.0 * jnp.pi * arm_length / SPEED_OF_LIGHT * f
    transfer = jnp.cos(arm_phase)
    doppler = (2.0 * jnp.pi * f / SPEED_OF_LIGHT) ** 2
    p_oms, p_acc = single_link_noise(problem, f)
    optical_metrology = p_oms * doppler
    test_mass_acceleration = p_acc * doppler / (2.0 * jnp.pi * f) ** 4
    n_ae = 2.0 * test_mass_acceleration * (
        1.0 + transfer + transfer**2
    ) + 0.5 * optical_metrology * (2.0 + transfer)
    n_t = 2.0 * test_mass_acceleration * (1.0 - transfer) ** 2 + optical_metrology * (
        1.0 - transfer
    )
    n = jnp.stack([n_ae, n_ae, n_t], axis=-1)
    return n * (16.0 * jnp.sin(arm_phase) ** 2)[..., None]


def window_power(problem: LisaGB, f: Float[Array, ""]) -> Float[Array, "F 3"]:
    """Variance of each complex noise bin in the window, noise_psd * t_obs / 2."""
    return noise_psd(problem, window_freqs(problem, f)) * problem.t_obs / 2.0
