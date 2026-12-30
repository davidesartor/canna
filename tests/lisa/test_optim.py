"""canna.lisa.optim: the warmup-constant-cooldown schedule, the Muon/AdamW split and the optimizer."""


import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from canna.lisa import config
from canna.lisa.problem import WINDOW_F0
from canna.lisa.optim import group, is_muon, leaf_names, routing_report, schedule
from canna.lisa.train import (
    compare_average,
    diagnostics,
    losses,
    setup,
    train_epoch,
    train_sample,
    train_times,
    update,
)


# windows around 2.2 mHz: only subband 3 is ever drawn
SLICE = dict(window_f0=[2.2e-3, 0.01, 0.01])


def small_config(hidden_dim=32, **overrides):
    network = dict(hidden_dim=hidden_dim, num_blocks=2, num_heads=2, patch=16)
    return config.load("B", bf16="none", problem=SLICE, network=network, **overrides)


def test_the_schedule_warms_up_holds_and_cools_to_zero():
    lr = schedule(small_config(warmup_steps=10, total_steps=100, cooldown_frac=0.2), 2.0)
    at = lambda step: float(lr(jnp.asarray(step)))
    assert at(0) == 0.0 and np.isclose(at(5), 1.0)
    assert at(10) == at(50) == at(80) == 2.0
    assert np.isclose(at(90), 2.0 * (1 - np.sqrt(0.5)))
    assert at(100) == at(200) == 0.0
    held = schedule(small_config(warmup_steps=10, total_steps=100, cooldown_frac=0.0), 2.0)
    assert float(held(jnp.asarray(200))) == 2.0


def test_weight_decay_shrinks_the_muon_matrices_only():
    """F48: decay reaches Muon's matrices, never an AdamW leaf, matrix or not."""
    _, tx, state = setup(small_config(warmup_steps=1, weight_decay=500.0))
    params = eqx.filter(state.flow, eqx.is_inexact_array)
    zeros = jax.tree.map(jnp.zeros_like, params)
    p, opt_state, update = params, state.opt_state, eqx.filter_jit(tx.update)
    for _ in range(3):
        u, opt_state = update(zeros, opt_state, p)
        p = optax.apply_updates(p, u)

    leaves = jax.tree_util.tree_leaves_with_path(params)
    name = lambda path: ".".join(leaf_names(path))
    muon = {name(path): is_muon(path, leaf) for path, leaf in leaves}
    assert muon["backbone.blocks.data.mlp.linear2.weight"]
    assert muon["frame_modulation.linear.weight"]
    # the 2-D AdamW leaves are what a bare ndim >= 2 rule would wrongly decay
    adamw = (
        "backbone.blocks.qk_gain",
        "x_embed.weight",
        "frame_slot",
        "sink_slot",
        "frame_unembed.weight",
        "c_mlp.linear2.weight",
        "x_unembed.linear1.weight",
        "x_unembed.linear2.weight",
        "x_unembed.linear2.bias",
    )
    assert not any(muon[n] for n in adamw)
    for (path, before), after in zip(leaves, jax.tree.leaves(p)):
        norm = lambda a: float(jnp.linalg.norm(a))
        if not is_muon(path, before):
            np.testing.assert_array_equal(after, before, err_msg=name(path))
        elif norm(before) > 0:
            assert norm(after) < 0.99 * norm(before), name(path)


def second_updates(hidden_dim):
    """Each leaf's group and update RMS at full lr, by name, for a constant random gradient."""
    cfg = small_config(hidden_dim, warmup_steps=1, weight_decay=0.0)
    _, tx, state = setup(cfg)
    params = eqx.filter(state.flow, eqx.is_inexact_array)
    leaves, treedef = jax.tree.flatten(params)
    keys = jr.split(jr.key(0), len(leaves))
    grads = jax.tree.unflatten(
        treedef, [jr.normal(k, p.shape, p.dtype) for p, k in zip(leaves, keys)]
    )
    update = eqx.filter_jit(tx.update)
    _, opt_state = update(grads, state.opt_state, params)
    updates, _ = update(grads, opt_state, params)
    rms = lambda u: float(jnp.sqrt(jnp.mean(jnp.square(u.astype(jnp.float32)))))
    return {
        ".".join(leaf_names(path)): (group(path, u), rms(u))
        for path, u in jax.tree_util.tree_leaves_with_path(updates)
    }


def test_only_the_weights_that_read_the_width_slow_down_with_it():
    """muP: doubling the width halves AdamW's updates of the weights that read it, divides Muon's by sqrt(2) and keeps the input layers'."""
    narrow, wide = second_updates(32), second_updates(64)
    assert {name for name, (kind, _) in narrow.items() if kind == "adam"} == {
        "c_mlp.linear2.weight",
        "f0_mlp.linear2.weight",
        "band_mlp.linear2.weight",
        "x_unembed.linear1.weight",
        "x_unembed.linear2.weight",
        "frame_unembed.weight",
    }
    ratios = dict(adam_input=1.0, adam=0.5, muon=np.sqrt(0.5))
    for name, (kind, before) in narrow.items():
        np.testing.assert_allclose(wide[name][1] / before, ratios[kind], rtol=0.1, err_msg=name)


def test_the_decay_per_step_is_the_same_at_every_width():
    def shrink(hidden_dim):
        cfg = small_config(hidden_dim, warmup_steps=1, weight_decay=500.0)
        _, tx, state = setup(cfg)
        params = eqx.filter(state.flow, eqx.is_inexact_array)
        zeros = jax.tree.map(jnp.zeros_like, params)
        _, opt_state = tx.update(zeros, state.opt_state, params)
        weight = lambda tree: tree.backbone.blocks.data.mlp.linear2.weight
        return weight(tx.update(zeros, opt_state, params)[0]) / weight(params)

    decay = 2e-4 * 500.0
    np.testing.assert_allclose(shrink(32), -decay, rtol=1e-3)
    np.testing.assert_allclose(shrink(64), -decay, rtol=1e-3)


def muon_decay_by_step(cfg, steps):
    """How much decay shrinks a Muon matrix at each of `steps` zero-gradient steps."""
    _, tx, state = setup(cfg)
    p = eqx.filter(state.flow, eqx.is_inexact_array)
    zeros = jax.tree.map(jnp.zeros_like, p)
    opt_state, norms, update = state.opt_state, [], eqx.filter_jit(tx.update)
    for _ in range(steps):
        u, opt_state = update(zeros, opt_state, p)
        p = optax.apply_updates(p, u)
        norms.append(float(jnp.linalg.norm(p.backbone.blocks.data.mlp.linear2.weight)))
    return np.diff(norms)


def test_no_cooldown_keeps_the_lr_past_total_steps_and_a_cooldown_stops_it():
    kwargs = dict(warmup_steps=1, weight_decay=1.0, total_steps=4)
    off = muon_decay_by_step(small_config(cooldown_frac=0.0, **kwargs), 8)
    on = muon_decay_by_step(small_config(cooldown_frac=0.5, **kwargs), 8)
    assert np.all(off < 0)
    assert np.all(on[:2] < 0) and np.all(on[4:] == 0)


def test_muon_and_adamw_moments_take_their_dtypes():
    _, _, state = setup(small_config())
    muon = [
        s for s in jax.tree.leaves(
            state.opt_state, is_leaf=lambda s: isinstance(s, optax.contrib.MuonState)
        )
        if isinstance(s, optax.contrib.MuonState)
    ]
    adam = [
        s for s in jax.tree.leaves(
            state.opt_state, is_leaf=lambda s: isinstance(s, optax.ScaleByAdamState)
        )
        if isinstance(s, optax.ScaleByAdamState)
    ]
    assert {a.dtype for s in muon for a in jax.tree.leaves(s.mu)} == {jnp.dtype(jnp.bfloat16)}
    assert {a.dtype for s in adam for a in jax.tree.leaves(s.mu)} == {jnp.dtype(jnp.float32)}


def test_muon_orthogonalises_each_stacked_block_on_its_own():
    """Turning one block's gradient leaves another block's update alone: the leading axis is a batch axis."""
    network = dict(hidden_dim=32, num_blocks=3, num_heads=2, patch=16)
    _, tx, state = setup(
        config.load("B", bf16="none", problem=SLICE, network=network, warmup_steps=1)
    )
    params = eqx.filter(state.flow, eqx.is_inexact_array)
    leaves, treedef = jax.tree.flatten(params)
    grads = jax.tree.unflatten(
        treedef,
        [1e-4 * jr.normal(k, p.shape, p.dtype) / np.sqrt(p.size) for p, k in zip(leaves, jr.split(jr.key(0), len(leaves)))],
    )
    weight = grads.backbone.blocks.data.mlp.linear2.weight
    turned = eqx.tree_at(
        lambda g: g.backbone.blocks.data.mlp.linear2.weight,
        grads,
        weight.at[1].set(jr.permutation(jr.key(1), weight[1].ravel()).reshape(weight[1].shape)),
    )

    @eqx.filter_jit
    def update(g):
        # the first step's lr is 0 under warmup: take the second
        opt_state = tx.update(g, state.opt_state, params)[1]
        return tx.update(g, opt_state, params)[0].backbone.blocks.data.mlp.linear2.weight

    before, after = update(grads), update(turned)
    np.testing.assert_allclose(after[0], before[0], rtol=1e-5, atol=1e-9)
    assert not np.allclose(after[1], before[1], rtol=1e-2)


def test_routing_report_counts_every_parameter_once():
    _, _, state = setup(small_config())
    params = jax.tree.leaves(eqx.filter(state.flow, eqx.is_inexact_array))
    total = sum(p.size for p in params)
    assert f"of {total / 1e6:.2f}M parameters" in routing_report(state.flow)


def test_the_optimizer_builds_and_steps():

    problems, tx, state = setup(small_config())
    state, losses = train_epoch(problems, {3: None}, tx, state, 4, 3, draws=2)
    assert losses.shape == (3, 3)
    assert np.all(np.isfinite(np.asarray(losses)))


def test_a_run_keeps_only_the_subbands_its_windows_reach():
    network = dict(hidden_dim=32, num_blocks=2, num_heads=2, patch=16)
    reached = lambda *window_f0: list(
        setup(config.load("B", network=network, problem=dict(window_f0=window_f0)))[0]
    )
    assert reached(2.2e-3, 0.01, 0.01) == [3]
    assert reached(3.1e-3, 0.01, 0.01) == [3, 4]
    assert reached(*WINDOW_F0) == [1, 2, 3, 4, 5]


def test_an_epoch_draws_its_subbands_each_with_its_own_number_of_sources():
    network = dict(hidden_dim=32, num_blocks=2, num_heads=2, patch=16)
    cfg = config.load("B", bf16="none", network=network, n_sources={1: 1, 2: 2, 3: 4, 4: 3, 5: 1})
    problems, tx, state = setup(cfg)
    assert [p.window_bins for p in problems.values()] == [32, 64, 128, 256, 512]
    assert [p.n_sources for p in problems.values()] == [1, 2, 4, 3, 1]
    assert state.flow.frame_slot.shape[0] == 4
    _, losses = train_epoch(
        problems, dict.fromkeys(problems), tx, state, 4, 6, draws=2
    )
    assert losses.shape == (6, 3) and np.all(np.isfinite(np.asarray(losses)))


def catalogs_of(problems):
    """One small batch per subband, two observations at two times."""
    times = jnp.array([[0.2, 0.9], [0.5, 0.99]])
    return {
        b: jax.vmap(lambda key, t: train_sample(problem, key, t))(jr.split(jr.key(b), 2), times)
        for b, problem in problems.items()
    }


def test_the_average_is_compared_with_the_weights_on_one_batch_and_on_the_catalog():
    problems, tx, state = setup(small_config())
    catalog = catalogs_of(problems)[3]
    t = train_times(jr.key(1), 2, 2)
    compare = lambda state: compare_average(problems[3], state, jr.key(0), t, None, catalog)
    same = compare(state)
    np.testing.assert_allclose(same[:2], same[2:4], rtol=1e-4, atol=1e-5)
    on_catalog = losses(state.average, problems[3], catalog)[0][1:]
    np.testing.assert_allclose(same[4:], on_catalog, rtol=1e-4, atol=1e-5)


def test_the_averages_age_is_a_fixed_share_of_the_run():
    _, _, state = setup(small_config())
    tx = optax.sgd(1.0)
    ones = jax.tree.map(jnp.ones_like, eqx.filter(state.flow, eqx.is_inexact_array))
    state = state._replace(opt_state=tx.init(ones))

    # a constant gradient moves the weights by 1 per step, so their distance is the average's age
    @eqx.filter_jit
    def run(state, n):
        arrays, static = eqx.partition(state, eqx.is_array)
        step = lambda _, s: eqx.filter(update(tx, eqx.combine(s, static), ones), eqx.is_array)
        return eqx.combine(jax.lax.fori_loop(0, n, step, arrays), static)

    state = run(state, 1000)
    age = state.average.sink_slot - state.flow.sink_slot
    np.testing.assert_allclose(age, 1000 * 0.05, rtol=0.1)


def test_diagnostics_report_every_streams_largest_activation():
    problems, _, state = setup(small_config())
    batch = catalogs_of(problems)[3]
    parts, _ = diagnostics(problems[3], state.flow, batch, jnp.ones(batch.x1.shape[:2]))
    assert parts.shape == (7,) and np.all(np.asarray(parts[3:]) > 0)
