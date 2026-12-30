"""The flow options and objective: mid-time phase chart, the frame and flow losses, the sampler in the frame."""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from canna.lisa.chart import flow_to_physical, physical_to_flow, prior_moments
from canna.lisa.problem import LisaGB
from canna.lisa.sample import sample_posterior
from canna.lisa.simulator import clean_signal, sample_physical
from canna.lisa.network import Z90, path_angle
from canna.lisa.train import interval_loss, losses, train_sample
from ._helpers import window


def test_mid_time_chart_round_trips():
    problem = LisaGB(n_sources=2)
    f = window(problem)
    p = sample_physical(problem, jr.key(1), f)
    p_back = flow_to_physical(problem, physical_to_flow(problem, p, f), f)
    # (psi, phi0) and (psi + pi/2, phi0 + pi) are the same signal: compare the two phases
    phases = lambda q: jnp.stack([q[:, 7] + 2 * q[:, 5], q[:, 7] - 2 * q[:, 5]])
    np.testing.assert_allclose(p_back[:, :5], p[:, :5], rtol=1e-6)
    np.testing.assert_allclose(p_back[:, 6], p[:, 6], atol=1e-5)
    np.testing.assert_allclose(
        jnp.exp(1j * phases(p_back)), jnp.exp(1j * phases(p)), atol=1e-6
    )


def test_mid_time_phase_holds_the_signal_when_f0_moves():
    problem = LisaGB(n_sources=1)
    f = window(problem)
    p = sample_physical(problem, jr.key(3), f)
    # a third of a bin up in f0, holding phi0 or holding the charted mid-time phase
    shifted = p.at[:, 0].add(0.3 / problem.t_obs)
    x = (
        physical_to_flow(problem, shifted, f)
        .at[:, 4:]
        .set(physical_to_flow(problem, p, f)[:, 4:])
    )
    held = flow_to_physical(problem, x, f)
    np.testing.assert_allclose(held[:, 0], shifted[:, 0], rtol=1e-12)
    h = clean_signal(problem, p, f)[:, :2]

    def overlap(q):
        g = clean_signal(problem, q, f)[:, :2]
        return jnp.vdot(h, g).real / jnp.sqrt(jnp.vdot(h, h).real * jnp.vdot(g, g).real)

    # sinc(0.3 pi) ~ 0.86 with the phase held mid-observation, against ~0.5 from the start
    assert overlap(held) > 0.8 and overlap(held) > overlap(shifted) + 0.2


class Oracle(eqx.Module):
    """A stand-in flow: its data are the frame's delta, and the target's mean is 0."""

    def __call__(self, problem, xt, t, y, f):
        return y, jnp.zeros_like(xt)


def centred_on(problem, x1, f, delta_s):
    """The delta whose frame has center x1 and log half-width the prior's plus delta_s."""
    mean, std = prior_moments(problem, f)
    return jnp.concat([(x1 - mean) / (Z90 * std), jnp.full_like(x1, delta_s)], axis=-1)


def test_sampler_draws_the_frames_normal_at_a_zero_mean(small_flow):
    problem, _, z0, y, f = small_flow
    x1 = sample_physical(problem, jr.key(9), f)
    x1 = physical_to_flow(problem, x1, f)
    out = sample_posterior(problem, Oracle(), z0, centred_on(problem, x1, f, -1.0), f, 8)
    # w never moves: the draw is mu + sigma z0
    sigma = np.exp(-1.0) * Z90 * prior_moments(problem, f)[1]
    np.testing.assert_allclose(out, x1 + sigma * z0, atol=1e-6)


def test_the_target_is_the_slope_along_the_path_and_its_width_the_volume():
    """At a fixed noisy point, a unit of the target is sigma cos(theta) of x1."""
    log_sigma, t, k, z0 = jnp.log(0.02), 0.97, 0.7, -0.4
    theta = path_angle(log_sigma, t)
    w = lambda theta: k * jnp.sin(theta) + z0 * jnp.cos(theta)
    target = k * jnp.cos(theta) - z0 * jnp.sin(theta)
    np.testing.assert_allclose(jax.grad(w)(theta), target, rtol=1e-6)

    def target_at(x1, xt=0.3):
        noise = (xt - t * x1) / (1 - t)
        return x1 * jnp.exp(-log_sigma) * jnp.cos(theta) - noise * jnp.sin(theta)

    np.testing.assert_allclose(
        jax.grad(target_at)(0.1), 1 / (jnp.exp(log_sigma) * jnp.cos(theta)), rtol=1e-6
    )


def test_losses_are_the_interval_loss_the_log_volume_and_the_flow_mse(small_flow):
    problem, _, _, _, _ = small_flow
    batch = eqx.filter_jit(jax.vmap(lambda k: train_sample(problem, k, jnp.array([0.5]))))(
        jr.split(jr.key(4), 8)
    )
    delta_s = -1.0
    delta = jax.vmap(partial(centred_on, problem, delta_s=delta_s))(batch.x1, batch.f)
    (total, volume, mse), _ = losses(Oracle(), problem, batch._replace(y=delta))
    # k = 0 in a frame centred on x1, so the target is -z0 sin(theta), against a mean of 0
    sigma = np.exp(delta_s) * Z90 * jax.vmap(partial(prior_moments, problem))(batch.f)[1]
    theta = np.arctan2(sigma, 1.0)[:, None]
    np.testing.assert_allclose(volume, np.mean(2 * (delta_s + np.log(np.cos(theta)))), rtol=1e-5)
    square = np.mean(np.square(batch.z0 * np.sin(theta)))
    # the float32 frame center over a small width leaves a few 1e-4
    np.testing.assert_allclose(mse, square, rtol=1e-3)
    # both quantiles a half-width away: 0.2 e^{delta_s} from the center's term, 0.2 from the width's
    np.testing.assert_allclose(total - mse, 0.2 * (np.exp(delta_s) + 1), atol=1e-5)


def test_interval_loss_gradients_do_not_depend_on_the_width():
    grad = jax.grad(
        lambda delta, x: interval_loss((x - delta[0]) * jnp.exp(-delta[1]), *delta)
    )
    for delta_s in (0.0, -4.0):
        half_width = np.exp(delta_s)
        for offset, expected in ((0.5, (0.0, 0.2)), (2.0, (-1.0, -0.8)), (-2.0, (1.0, -0.8))):
            got = grad(jnp.array([0.1, delta_s]), 0.1 + offset * half_width)
            np.testing.assert_allclose(got, expected, atol=1e-5)


def test_interval_loss_settles_on_the_quantiles():
    # a skewed target, whose 10% and 90% quantiles are not symmetric about its mean
    x = jnp.asarray(np.random.default_rng(0).exponential(size=20_000), jnp.float32)
    loss = lambda delta: jnp.mean(
        interval_loss((x - delta[0]) * jnp.exp(-delta[1]), delta[0], delta[1])
    )
    step = lambda i, delta: delta - 1.0 / (1 + i / 20) * jax.grad(loss)(delta)
    center, log_half = jax.lax.fori_loop(0, 4000, step, jnp.zeros(2))
    half = jnp.exp(log_half)
    np.testing.assert_allclose(
        [center - half, center + half], np.quantile(x, [0.1, 0.9]), rtol=0.05
    )


def test_continue_config_keeps_the_parent_config_but_the_env(tmp_path, monkeypatch):
    import yaml

    from canna.lisa import config as run_config
    from canna.lisa.train import continue_config

    parent = run_config.Config(
        name="B", run="parent", commit="old", output_dir=tmp_path,
        total_steps=64_000, log_interval=1000, eval_interval=100, warmup_steps=2000, snapshot_every=4,
    )
    (tmp_path / "runs" / "parent").mkdir(parents=True)
    run_config.save(parent, tmp_path / "runs" / "parent" / "config.yaml")
    monkeypatch.setenv("LISA_LEARNING_RATE", "3e-4")
    request = run_config.Config(output_dir=tmp_path, run="child", continue_from="parent/44")
    child = continue_config(request, "new")
    assert (child.run, child.commit, child.continue_from) == ("child", "new", "parent/44")
    assert (child.total_steps, child.warmup_steps, child.snapshot_every) == (64_000, 2000, 4)
    assert child.learning_rate == 3e-4
    with pytest.raises(AssertionError):
        continue_config(run_config.Config(output_dir=tmp_path, run="child", continue_from="parent/64"), "new")
    # an earlier cooldown, which must still start after the snapshot
    monkeypatch.setenv("LISA_TOTAL_STEPS", "55000")
    assert continue_config(request, "new").total_steps == 55_000
    monkeypatch.setenv("LISA_TOTAL_STEPS", "44000")
    with pytest.raises(AssertionError):
        continue_config(request, "new")
    assert yaml.safe_load((tmp_path / "runs" / "parent" / "config.yaml").read_text())["total_steps"] == 64_000
