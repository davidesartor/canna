"""Where a trained LisaFlow's source tokens attend: per block and head, against path time t and SNR.

The backbone does not expose its attention weights, so it is swapped (in memory only) for a python
loop over the same blocks that recomputes each block's softmax for the source queries from the
block's own streams, then runs the real block. The recomputed weights are checked: the source tokens
they imply must match the block's. On fresh training observations at fixed t, one network call each.
One record per subband the run trained on, data/<tag>-band<b>.json; build_page.py makes the page.

Run from the repo root on the run's commit (slurm/run-src.sh), as attention_maps.sbatch does:
    LISA_RUN=<run> uv run --extra cuda --frozen python reports/architecture/attention-maps/scripts/attention_maps.py [tag]
"""

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from einops import rearrange, reduce
from jaxtyping import Array, Complex, Float, Key

from canna.lisa import config
from canna.lisa.network import LisaFlow
from canna.lisa.problem import LisaGB, window_power, window_start
from canna.lisa.simulator import (
    sample_galaxies,
    sample_scene,
    sample_window,
    source_segments,
    subband_shares,
)
from canna.lisa.train import load_trained, train_batch
from canna.networks.one_way import OneWayBlock, Rope, Tokens, add_still, rotate

REPORT = Path(__file__).parents[1]
T_GRID = (0.1, 0.5, 0.9, 0.99, 0.999, 0.9999)
SNR_EDGES = (0.0, 3.0, 10.0, 30.0, 100.0, 1000.0)
BAND_POWER = 0.95
BATCHES, BATCH = 4, 16
GALAXIES = 4
# a run's subbands holding less than this share of its windows are not probed
LEAST_SHARE = 0.05
# the example map shows at most this many of the slots
EXAMPLE_SLOTS = 16
# the example map's weights as integers in these units
EXAMPLE_UNIT = 1e-4

# each block's weights, appended while a tapped flow is traced
TAP: list = []


def block_attention(
    block: OneWayBlock,
    tokens: Tokens,
    c_y: Float[Array, " D"],
    c_x: Float[Array, " D"],
    rope_y: Rope,
    rope_x: Rope,
) -> tuple[Float[Array, "H S U"], Float[Array, "S D"]]:
    """The block's softmax of the source queries over its [data, registers, sources, sinks] keys, and the source tokens it implies."""
    streams = (block.data, block.registers, block.sources, block.sinks)
    modulations = [s.modulate_by(c) for s, c in zip(streams, (c_y, c_y, c_x, c_x))]
    heads = [
        s.heads(z, m, block.qk_gain) for s, z, m in zip(streams, tokens, modulations)
    ]
    rope = tuple(map(jnp.concat, zip(rope_y, rope_x)))
    x = tokens[2]
    k = rotate(jnp.concat([h[1] for h in heads]), rope)
    v = jnp.concat([h[2] for h in heads])
    q = rotate(heads[2][0], tuple(angle[: x.shape[0]] for angle in rope_x))
    logits = jnp.einsum("nhk,mhk->hnm", q, k, preferred_element_type=jnp.float32)
    weights = jax.nn.softmax(logits * q.shape[-1] ** -0.5, axis=-1)
    h = jnp.einsum("hnm,mhk->nhk", weights.astype(v.dtype), v)
    implied = block.sources.update(x, rearrange(h, "n h k -> n (h k)"), modulations[2])
    return weights, implied


class TappedMMDiT(eqx.Module):
    """OneWayMMDiT as a python loop over its blocks that records each block's source attention in TAP."""

    blocks: OneWayBlock

    def __call__(self, tokens, c_y, c_x, rope_y, rope_x):
        rope_y = add_still(rope_y, tokens[1].shape[0])
        rope_x = add_still(rope_x, tokens[3].shape[0])
        params, static = eqx.partition(self.blocks, eqx.is_array)
        for i in range(self.blocks.qk_gain.shape[0]):
            block = eqx.combine(jax.tree.map(lambda a: a[i], params), static)
            inputs = (tokens, c_y, c_x, rope_y, rope_x)
            weights, implied = block_attention(block, *inputs)
            tokens = block(*inputs)
            x = tokens[2].astype(jnp.float32)
            gap = jnp.max(jnp.abs(implied.astype(jnp.float32) - x))
            TAP.append((weights, gap / jnp.max(jnp.abs(x))))
        return tokens[1], tokens[2]


def tapped(
    flow: LisaFlow, plain: LisaFlow, *inputs
) -> tuple[Float[Array, "L H S U"], Float[Array, " L"], Float[Array, ""]]:
    """One network call: every block's source-query weights, the relative check per block, the relative output check."""
    TAP.clear()
    _, m = flow(*inputs)
    weights, checks = (jnp.stack(a) for a in zip(*TAP))
    TAP.clear()
    _, reference = plain(*inputs)
    return weights, checks, jnp.max(jnp.abs(m - reference)) / jnp.max(jnp.abs(reference))


def source_bands(
    problem: LisaGB, key: Key[Array, ""], galaxies: Complex[Array, "G B 3"] | None
) -> tuple[Float[Array, " S"], Float[Array, "S F"], Float[Array, " S"]]:
    """train_sample's sources for this key: their snr, whitened power per window bin and f0 bin."""
    key_c, key_p = jr.split(key, 4)[:2]
    f = sample_window(problem, key_c)
    scene = sample_scene(problem, key_p, f, galaxies)
    idxs, segments = source_segments(problem, scene.p, f)
    inside = (idxs >= 0) & (idxs < problem.window_bins)
    bins = jnp.clip(idxs, 0, problem.window_bins - 1)
    power = reduce(
        2 * jnp.abs(segments) ** 2 / window_power(problem, f)[bins], "s n c -> s n", "sum"
    )
    rows = jnp.arange(problem.n_sources)[:, None]
    dense = jnp.zeros((problem.n_sources, problem.window_bins))
    return (
        scene.snr,
        dense.at[rows, bins].add(power * inside),
        scene.p[:, 0] * problem.t_obs - window_start(problem, f),
    )


def band_masks(power: np.ndarray) -> np.ndarray:
    """[..., S, F] -> each source's smallest set of bins holding BAND_POWER of its power."""
    order = np.argsort(-power, axis=-1)
    sorted_power = np.take_along_axis(power, order, -1)
    before = np.cumsum(sorted_power, -1) - sorted_power
    keep = before < BAND_POWER * sorted_power.sum(-1, keepdims=True)
    mask = np.zeros_like(keep)
    np.put_along_axis(mask, order, keep, -1)
    return mask


def probe_subband(cfg: config.Config, band: int, problem: LisaGB, plain: LisaFlow) -> dict:
    """The record of one subband."""
    flow = eqx.tree_at(lambda m: m.backbone, plain, TappedMMDiT(plain.backbone.blocks))
    n_slots, patch = problem.n_sources, plain.patch
    n_sinks = plain.sink_slot.shape[0]
    n_tokens = problem.window_bins // patch
    started = time.perf_counter()

    galaxies = sample_galaxies(problem, jr.key(399), GALAXIES)
    draws = jax.jit(
        lambda key, t: train_batch(problem, key, jnp.full((BATCH, 1), t), galaxies)
    )
    # train_batch splits its key into the observations'
    bands = jax.jit(
        lambda key: jax.vmap(lambda k: source_bands(problem, k, galaxies))(
            jr.split(key, BATCH)
        )
    )

    @eqx.filter_jit
    def probe(flow, plain, xt, t, y, f):
        return jax.vmap(lambda xt, y, f: tapped(flow, plain, problem, xt, t, y, f))(
            xt, y, f
        )

    keys = [jr.key(400 + k) for k in range(BATCHES)]
    snr, power, f0_bin = (
        np.concatenate(a) for a in zip(*(map(np.asarray, bands(k)) for k in keys))
    )
    own_bins = band_masks(power)
    own = reduce(own_bins, "n s (m p) -> n s m", "max", p=patch)
    others = np.stack(
        [
            own[:, [j for j in range(n_slots) if j != s]].any(1) & ~own[:, s]
            for s in range(n_slots)
        ],
        1,
    )
    snr_bin = np.clip(np.digitize(snr, SNR_EDGES) - 1, 0, len(SNR_EDGES) - 2)
    shown = np.unique(np.linspace(0, n_slots - 1, min(n_slots, EXAMPLE_SLOTS)).round().astype(int))

    per_t, checks, outputs, centres = [], [], [], []
    for t in T_GRID:
        parts = []
        for key in keys:
            b = draws(key, t)
            xt = (1 - t) * b.z0[:, 0] + t * b.x1
            W, check, output = probe(flow, plain, xt, jnp.asarray(t), b.y, b.f)
            parts.append(np.asarray(W, np.float64))
            checks.append(np.asarray(check))
            outputs.append(np.asarray(output))
            centres.append(np.asarray(b.f))
        # W: [obs, block, head, slot, key] over keys [data tokens, registers, slots, sinks]
        W = np.concatenate(parts)
        eye = np.eye(n_slots, dtype=bool)
        data, registers, sources, sinks = np.split(
            W, np.cumsum([n_tokens, n_slots, n_slots]), axis=-1
        )
        data_mass = data.sum(-1)
        # the order of `parts` in build_page.py
        mass = np.stack(
            [
                (sources * eye).sum(-1),
                (sources * ~eye).sum(-1),
                (registers * eye).sum(-1),
                (registers * ~eye).sum(-1),
                sinks.sum(-1),
                data_mass,
            ],
            -1,
        )
        spread = lambda m: m[:, None, None]
        share = data / np.maximum(data_mass, 1e-30)[..., None]
        split = np.stack(
            [(share * spread(own)).sum(-1), (share * spread(others)).sum(-1)], -1
        )
        split = np.concatenate([split, 1 - split.sum(-1, keepdims=True)], -1)
        entropy = lambda p, n: -(p * np.log(np.maximum(p, 1e-30))).sum(-1) / np.log(n)
        # means over the observations and slots: [block, head, ...]
        average = lambda a: a.mean((0, 3)).round(5).tolist()
        per_t.append(
            dict(
                t=t,
                mass=average(mass),
                split=average(split),
                split_snr=[
                    (
                        rearrange(split[..., 0], "n l h s -> n s l h")[snr_bin == i]
                        .mean(0)
                        .round(5)
                        .tolist()
                        if (snr_bin == i).any()
                        else None
                    )
                    for i in range(len(SNR_EDGES) - 1)
                ],
                entropy=average(entropy(W, W.shape[-1])),
                data_entropy=average(entropy(share, n_tokens)),
                # one observation's data weights, mean over heads: [block, slot, token]
                example=np.rint(data[0].mean(1)[:, shown] / EXAMPLE_UNIT)
                .astype(int)
                .tolist(),
            )
        )
        print(f"t {t}: {time.perf_counter() - started:.0f} s", flush=True)

    baseline = np.stack([own.mean(-1), others.mean(-1)], -1)
    return dict(
        run=cfg.run,
        subband=band,
        f_mhz=float(np.median(centres)) * 1e3,
        config=cfg.name,
        commit=cfg.commit,
        total_steps=cfg.total_steps,
        weights=cfg.weights,
        bf16=cfg.bf16,
        device=jax.devices()[0].device_kind,
        seconds=round(time.perf_counter() - started),
        observations=len(snr),
        blocks=int(W.shape[1]),
        heads=int(W.shape[2]),
        slots=n_slots,
        sinks=n_sinks,
        tokens=n_tokens,
        patch=patch,
        t_grid=list(T_GRID),
        snr_edges=list(SNR_EDGES),
        band_power=BAND_POWER,
        example_unit=EXAMPLE_UNIT,
        # max |x| gap per block between the recomputed weights' x and decode's, and the tapped vs plain output, each over max |x|
        check_block=np.max(np.concatenate(checks), 0).tolist(),
        check_output=float(np.max(np.concatenate(outputs))),
        baseline=np.concatenate([baseline, 1 - baseline.sum(-1, keepdims=True)], -1)
        .mean((0, 1))
        .tolist(),
        per_t=per_t,
        example=dict(
            slots=shown.tolist(),
            snr=snr[0, shown].tolist(),
            f0_token=np.floor(f0_bin[0, shown] / patch).astype(int).tolist(),
            own=own[0, shown].astype(int).tolist(),
        ),
    )


def main(tag: str | None) -> None:
    cfg = config.load_run()
    problems, plain, epoch = load_trained(cfg)
    for (band, problem), held in zip(problems.items(), subband_shares(problems)):
        if held < LEAST_SHARE:
            continue
        record = probe_subband(cfg, band, problem, plain)
        record |= dict(epoch=epoch, steps=epoch * cfg.log_interval)
        out = REPORT / "data" / f"{tag or cfg.run}-band{band}.json"
        out.write_text(json.dumps(record))
        print(f"{cfg.name} {cfg.run} epoch {epoch} ({cfg.weights}), subband {band} -> {out}")
        print(
            f"check: block gap {np.round(record['check_block'], 5)}, output gap {record['check_output']:.2e}"
        )
        for r in record["per_t"]:
            rows = np.asarray(r["mass"]).mean(1)
            print(
                f"t {r['t']}: per block [self, others, own register, others', sinks, data] "
                + " | ".join(" ".join(f"{v:.2f}" for v in row) for row in rows)
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]).stem if len(sys.argv) > 1 else None)
