"""Posterior sampling: the data's frame, then base draws transported to x1 along the probability flow."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from .network import TIME_DECADES, LisaFlow, path_angle, reference_frame
from .problem import LisaGB

ODE_STEPS = 32
# draws pushed through the network at once: all 1024 on B need a 27 GiB buffer
CHUNK = 256


@eqx.filter_jit
def sample_posterior(
    problem: LisaGB,
    flow: LisaFlow,
    z: Array,
    y: Array,
    f: Array,
    ode_steps: int = ODE_STEPS,
    chunk: int = CHUNK,
) -> Array:
    """Heun steps of standard normal draws z along dw = m dtheta (path_angle), 1 - t falling geometrically and then to 0."""
    # the frame is a function of (y, f) alone: any noisy point gives it
    delta, _ = flow(problem, z[0], jnp.zeros(()), y, f)
    mu, log_sigma = reference_frame(problem, delta, f)
    remaining = 10.0 ** (-TIME_DECADES * jnp.arange(ode_steps) / (ode_steps - 1))
    times = jnp.append(1 - remaining, 1.0)

    def slope(w: Array, t: Array) -> Array:
        xt = t * mu + jnp.hypot(jnp.exp(log_sigma) * t, 1 - t) * w
        _, m = flow(problem, xt, t, y, f)
        return m

    def push(w: Array) -> Array:
        def step(w: Array, interval: tuple[Array, Array]) -> tuple[Array, None]:
            t, t_next = interval
            dtheta = path_angle(log_sigma, t_next) - path_angle(log_sigma, t)
            m = slope(w, t)
            return w + dtheta * (m + slope(w + dtheta * m, t_next)) / 2, None

        # scanned, not a python loop: unrolled, compile time grows with ode_steps
        return jax.lax.scan(step, w, (times[:-1], times[1:]))[0]

    return mu + jnp.exp(log_sigma) * jax.lax.map(push, z, batch_size=chunk)
