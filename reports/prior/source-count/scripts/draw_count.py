"""Per prior source its snr at A = 1 and the mean of its log10 A, so the share reaching any snr integrates A out exactly.

f0 is drawn log-uniform over the whole band and weighted back to the catalogue, so the visible top is sampled.

f0 is stratified: every chunk holds one source per equal slice of log f0. The shares are accumulated on the device
in independent blocks; the first STORED sources are also kept, for fixed_point.py to take responses from.

Run from the repo root (JAX: a job, not the login node):
    uv run --frozen python reports/prior/source-count/scripts/draw_count.py reports/prior/source-count/data [budget_s]
"""

import json
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import lisaorbits
import numpy as np
from jaxgb import jaxgb
from jax.scipy.special import ndtr
from jaxtyping import Array, Float

from canna.lisa.physics import (
    FDOT_STD,
    SOURCE_COVARIANCE,
    SOURCE_INTERCEPT,
    SOURCE_MEAN,
    SOURCE_RESIDUAL,
    SOURCE_SLOPE,
    sample_sky,
)
from canna.lisa.problem import F0_BAND, LisaGB, noise_psd

VISIBLE_SNR = 7.0

CHUNK = 4096
STORED = 2**22
BLOCKS = 16
# rates.SNR_STEPS and rates.F0_BINS, and a finer binning to bound the binning error
SNR_STEPS = np.arange(0.0, 30.25, 0.5)
F0_BINS, FINE = 96, 4
# wide enough that the fastest chirp's whole power lies inside
REFERENCE_POINTS = 4096
# log10 A given (log10 f0, log10 fdot): the prior's conditional Gaussian, as in physics.sample_sources
AMP_FDOT_SLOPE = SOURCE_RESIDUAL[0, 1] / SOURCE_RESIDUAL[0, 0]
AMP_STD = float(np.sqrt(SOURCE_RESIDUAL[1, 1] - AMP_FDOT_SLOPE * SOURCE_RESIDUAL[0, 1]))


def draw(
    log_f0: Float[Array, ""], key: jax.Array
) -> tuple[Float[Array, "8"], Float[Array, ""]]:
    """One source at A = 1 at this log f0, and the mean of its log10 A."""
    keys = jr.split(key, 6)
    residual_fdot = FDOT_STD * jr.normal(keys[0])
    fdot = 10.0 ** (SOURCE_INTERCEPT[0] + SOURCE_SLOPE[0] * log_f0 + residual_fdot)
    mean_log_a = (
        SOURCE_INTERCEPT[1] + SOURCE_SLOPE[1] * log_f0 + AMP_FDOT_SLOPE * residual_fdot
    )

    # a galactic sky, an isotropic orientation, as simulator.sample_physical
    sky = sample_sky(keys[1])
    psi = jr.uniform(keys[2], maxval=2 * jnp.pi)
    iota = jnp.arcsin(jr.uniform(keys[3], minval=-1.0, maxval=1.0))
    phi0 = jr.uniform(keys[4], maxval=2 * jnp.pi)
    p = jnp.concat(
        [jnp.stack([10.0**log_f0, fdot, 1.0]), sky, jnp.stack([psi, iota, phi0])]
    )
    return p, mean_log_a


def snr_unit(
    problem: LisaGB, reference: jaxgb.JaxGB, p: Float[Array, "N 8"]
) -> Float[Array, "N"]:
    """Per source its snr at A = 1 against the band's A, E, T noise."""
    p = p.at[:, 6].set(jnp.pi / 2 - p[:, 6])
    h = jnp.stack(reference.get_tdi(p, 1.5, "AET"), axis=-1)
    kmin = reference.get_kmin(p[:, 0])
    freqs = (kmin[:, None] + jnp.arange(REFERENCE_POINTS)) / problem.t_obs
    power = 2.0 * jnp.abs(h) ** 2 / (noise_psd(problem, freqs) * problem.t_obs / 2.0)
    return jnp.sqrt(jnp.sum(power, axis=(-2, -1)))


def shares(
    problem: LisaGB, reference: jaxgb.JaxGB, key: jax.Array
) -> tuple[dict[str, Float[Array, "..."]], dict[str, Float[Array, "C"]]]:
    """A chunk's prior-weighted sums per f0 bin of the share reaching each SNR, and its sources."""
    low, high = jnp.log10(jnp.asarray(F0_BAND))
    key_strata, key_sources = jr.split(key)
    u = (jnp.arange(CHUNK) + jr.uniform(key_strata, (CHUNK,))) / CHUNK
    log_f0 = low + (high - low) * u
    p, mean_log_a = jax.vmap(draw)(log_f0, jr.split(key_sources, CHUNK))
    snr = snr_unit(problem, reference, p)

    # the prior's f0 marginal over the log-uniform draw
    weight = jnp.exp(-0.5 * (log_f0 - SOURCE_MEAN[0]) ** 2 / SOURCE_COVARIANCE[0, 0])
    above = mean_log_a[:, None] - jnp.log10(jnp.asarray(SNR_STEPS[1:]) / snr[:, None])
    reach = jnp.concat([jnp.ones((CHUNK, 1)), ndtr(above / AMP_STD)], axis=1)
    fine = jnp.minimum((u * F0_BINS * FINE).astype(int), F0_BINS * FINE - 1)
    seven = int(np.flatnonzero(SNR_STEPS == VISIBLE_SNR)[0])
    sums = dict(
        reach_sum=jax.ops.segment_sum(weight[:, None] * reach, fine // FINE, F0_BINS).T,
        weight_sum=jax.ops.segment_sum(weight, fine // FINE, F0_BINS),
        fine_reach_sum=jax.ops.segment_sum(weight * reach[:, seven], fine, F0_BINS * FINE),
        fine_weight_sum=jax.ops.segment_sum(weight, fine, F0_BINS * FINE),
    )
    sources = dict(f0=p[:, 0], f0_weight=weight, snr_unit=snr, mean_log_a=mean_log_a)
    return sums, sources


def main(out_dir: Path, budget: float = 420) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = jax.devices()[0]
    print(f"device: {device.device_kind}  x64: {jax.config.jax_enable_x64}", flush=True)
    # only its noise and observation time are used, the same in every subband
    problem = LisaGB()
    reference = jaxgb.JaxGB(
        lisaorbits.EqualArmlengthOrbits(), t_obs=problem.t_obs, n=REFERENCE_POINTS
    )
    step = jax.jit(partial(shares, problem, reference))
    start = time.perf_counter()

    blocks: list[dict] = [{} for _ in range(BLOCKS)]
    kept, chunks, bad = [], 0, 0
    # whole rounds of blocks, so that all blocks hold as many sources
    while chunks % BLOCKS or chunks * CHUNK < STORED or time.perf_counter() - start < budget:
        sums, sources = step(jr.fold_in(jr.key(0), chunks))
        block = blocks[chunks % BLOCKS]
        for name, value in sums.items():
            block[name] = block.get(name, 0.0) + np.asarray(value, np.float64)
        if chunks * CHUNK < STORED:
            kept.append({k: np.asarray(v, np.float32) for k, v in sources.items()})
        bad += int(CHUNK - np.isfinite(np.asarray(sources["snr_unit"])).sum())
        chunks += 1
        if chunks % (64 * BLOCKS) == 0:
            print(f"{chunks * CHUNK} sources after {time.perf_counter() - start:.0f} s", flush=True)
    seconds = time.perf_counter() - start
    assert bad == 0, f"{bad} sources without a finite snr"

    stored = {k: np.concatenate([part[k] for part in kept]) for k in kept[0]}
    stored["f0_weight"] /= stored["f0_weight"].mean()
    np.savez(
        out_dir / "source-count.npz",
        snr_steps=SNR_STEPS,
        **stored,
        **{k: np.stack([b[k] for b in blocks]) for k in blocks[0]},
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "src"], capture_output=True, text=True
    ).stdout.strip()
    record = dict(
        commit=commit,
        src_dirty=bool(dirty),
        device=device.device_kind,
        sources=chunks * CHUNK,
        stored=len(stored["f0"]),
        blocks=BLOCKS,
        amp_std=AMP_STD,
        t_obs=problem.t_obs,
        f0_range=list(F0_BAND),
        reference_points=REFERENCE_POINTS,
        seconds=seconds,
    )
    (out_dir / "source-count.json").write_text(json.dumps(record, indent=1) + "\n")
    print(
        f"{chunks * CHUNK} sources in {seconds:.0f} s; median snr at A = 1 {np.median(stored['snr_unit']):.4g}",
        flush=True,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), *map(float, sys.argv[2:]))
