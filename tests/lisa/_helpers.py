"""Every LisaGB function needs the f that produced its window, so the tests derive one."""

import jax.numpy as jnp

from canna.lisa.problem import window_centre


def window(problem) -> jnp.ndarray:
    """Centre frequency of the lowest window."""
    return window_centre(problem, jnp.asarray(problem.f0_range[0]))
