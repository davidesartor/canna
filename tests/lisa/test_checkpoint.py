"""Orbax checkpoints round-trip through restore_checkpoint and load_trained, optimizer state and histories included."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from canna.lisa import config
from canna.lisa.optim import routing_report
from canna.lisa.train import (
    checkpoint_manager,
    empty_histories,
    load_trained,
    restore_checkpoint,
    save_checkpoint,
    setup,
    train_epoch,
)

# windows around 2.2 mHz: only subband 3 is ever drawn
SLICE = dict(window_f0=[2.2e-3, 0.01, 0.01])
NETWORK = dict(hidden_dim=32, num_blocks=2, num_heads=2, patch=16)
HISTORIES = {
    name: np.full_like(rows, i)
    for i, (name, rows) in enumerate(empty_histories(5, 4, 2, 1).items())
}


def small_config(**overrides):
    return config.load("B", bf16="none", problem=SLICE, network=NETWORK, **overrides)


def params(flow):
    return jax.tree.leaves(eqx.filter(flow, eqx.is_inexact_array))


def same(a, b):
    return all(jnp.array_equal(p, q) for p, q in zip(params(a), params(b)))


def moved_state(cfg):
    """A fresh state with the weights and the optimizer state moved off their initial values."""
    _, _, state = setup(cfg)
    return state._replace(
        flow=jax.tree.map(
            lambda p: p + 0.5 if eqx.is_inexact_array(p) else p, state.flow
        ),
        average=jax.tree.map(
            lambda p: p + 0.25 if eqx.is_inexact_array(p) else p, state.average
        ),
        opt_state=jax.tree.map(
            lambda a: a + 1.0 if eqx.is_inexact_array(a) else a, state.opt_state
        ),
        step=state.step + 7,
    )


def test_restore_brings_back_the_weights_the_optimizer_state_and_the_histories(
    tmp_path,
):
    cfg = small_config()
    state = moved_state(cfg)
    with checkpoint_manager(tmp_path) as checkpoints:
        assert checkpoints.latest_step() is None
        save_checkpoint(checkpoints, state, 3, HISTORIES)
    assert (tmp_path / "checkpoints" / "3").is_dir()

    with checkpoint_manager(tmp_path) as checkpoints:
        restored, epoch, histories = restore_checkpoint(
            checkpoints, setup(cfg)[2], tuple(HISTORIES)
        )
    assert epoch == 3 and histories.keys() == HISTORIES.keys()
    assert all(np.array_equal(histories[name], HISTORIES[name]) for name in HISTORIES)
    assert same(restored.flow, state.flow) and same(restored.average, state.average)
    assert restored.step == 7
    opt = lambda s: [a for a in jax.tree.leaves(s.opt_state) if eqx.is_inexact_array(a)]
    assert all(jnp.array_equal(a, b) for a, b in zip(opt(restored), opt(state)))


def test_load_trained_picks_the_last_or_the_best_checkpoint(tmp_path):
    cfg = small_config(output_dir=tmp_path, run="test-run")
    best_state = moved_state(cfg)
    last_state = best_state._replace(
        flow=jax.tree.map(
            lambda p: p + 0.5 if eqx.is_inexact_array(p) else p, best_state.flow
        )
    )
    with checkpoint_manager(cfg.run_dir, folder="best") as best:
        save_checkpoint(best, best_state, 2, {})
    with checkpoint_manager(cfg.run_dir) as checkpoints:
        save_checkpoint(checkpoints, last_state, 3, HISTORIES)

    _, last, last_epoch = load_trained(cfg)
    _, best, best_epoch = load_trained(
        small_config(output_dir=tmp_path, run="test-run", weights="best")
    )
    assert (last_epoch, best_epoch) == (3, 2)
    assert same(last, last_state.flow) and same(best, best_state.flow)


def test_a_resumed_run_takes_the_same_steps_as_an_unbroken_one(tmp_path):
    problems, tx, state = setup(small_config())
    epoch = lambda s: train_epoch(problems, {3: None}, tx, s, 4, 1, draws=2)[0]
    unbroken = epoch(epoch(state))
    with checkpoint_manager(tmp_path) as checkpoints:
        save_checkpoint(checkpoints, epoch(state), 1, HISTORIES)
    with checkpoint_manager(tmp_path) as checkpoints:
        restored, _, _ = restore_checkpoint(
            checkpoints, setup(small_config())[2], tuple(HISTORIES)
        )
    resumed = epoch(restored)
    assert same(resumed.flow, unbroken.flow) and same(resumed.average, unbroken.average)
    assert resumed.step == unbroken.step == 2
    assert jnp.array_equal(jax.random.key_data(resumed.key), jax.random.key_data(unbroken.key))


def test_only_the_latest_checkpoint_is_kept(tmp_path):
    state = moved_state(small_config())
    with checkpoint_manager(tmp_path) as checkpoints:
        for epoch in (1, 2):
            save_checkpoint(checkpoints, state, epoch, HISTORIES)
    assert [p.name for p in (tmp_path / "checkpoints").iterdir()] == ["2"]


def test_every_backbone_parameter_is_on_muon():
    _, _, state = setup(small_config())
    assert routing_report(state.flow).startswith("[optimizer] Muon")


def test_every_snapshot_is_kept(tmp_path):
    state = moved_state(small_config())
    with checkpoint_manager(tmp_path, folder="snapshots") as snapshots:
        for epoch in (1, 2, 3):
            save_checkpoint(snapshots, state, epoch, HISTORIES)
    assert sorted(p.name for p in (tmp_path / "snapshots").iterdir()) == ["1", "2", "3"]
