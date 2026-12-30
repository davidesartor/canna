"""Each subband's response_points against a 16384-point jaxgb reference: what a source's R-bin response misses.

Run from the repo root (JAX: a job, not the login node); a second argument `smoke` cuts the counts:
    sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 \
        reports/diagnostics/forward-model/scripts/response-points.sbatch [smoke]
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
from einops import rearrange
from jaxgb import jaxgb
from jaxtyping import Array, Complex, Float

from canna.lisa import config
from canna.lisa.problem import noise_psd, subband_problems
from canna.lisa.simulator import sample_physical, sample_window

SMOKE = len(sys.argv) > 2 and sys.argv[2] == "smoke"
SEED = 0
# prior sources per subband, whatever the number a window infers
SOURCES = 2**13 if SMOKE else 2**17
CHUNK = 64
# independent blocks of windows behind every batch-means standard error
BLOCKS = 32
# sources per subband kept in the npz
STORED = 4096
QUANTILES = dict(p90=0.9, p99=0.99, p999=0.999, p9999=0.9999)
OFFSET_BINS = 50
REFERENCE_POINTS = 16384
# response_points ladder on the first LADDER_SOURCES sources of each subband: how the error falls with R
LADDER = tuple(2**k for k in range(4, 14))
LADDER_SOURCES = 2**10 if SMOKE else 2**13
LADDER_STORED = 256

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
start_time = time.time()
commit = subprocess.run(
    ["git", "rev-parse", "HEAD"], capture_output=True, text=True
).stdout.strip()
src_dirty = bool(
    subprocess.run(
        ["git", "status", "--porcelain", "src"], capture_output=True, text=True
    ).stdout.strip()
)
record = dict(
    commit=commit,
    src_dirty=src_dirty,
    jax_version=jax.__version__,
    smoke=SMOKE,
    seed=SEED,
    reference_points=REFERENCE_POINTS,
    device=jax.devices()[0].device_kind,
    blocks=BLOCKS,
)
print("device", jax.devices(), "commit", commit, "src dirty", src_dirty)
arrays = {}


def tdi(response: jaxgb.JaxGB, params: Float[Array, "N 8"]) -> Complex[Array, "N R 3"]:
    return jnp.stack(response.get_tdi(params, 1.5, "AET"), axis=-1)


def batch_se(statistic, *columns: np.ndarray) -> Float[np.ndarray, "..."]:
    """Batch-means standard error of a statistic over BLOCKS equal blocks of the last axis."""
    split = [np.array_split(c, BLOCKS, axis=-1) for c in columns]
    values = [statistic(*block) for block in zip(*split)]
    return np.std(values, axis=0, ddof=1) / np.sqrt(BLOCKS)


def embed(segments: Complex[Array, "N R 3"]) -> Complex[Array, "N M 3"]:
    """An R-bin response on the reference's bins: both centre on rint(f0 T)."""
    offset = (REFERENCE_POINTS - segments.shape[1]) // 2
    padded = jnp.zeros((segments.shape[0], REFERENCE_POINTS, 3), segments.dtype)
    return padded.at[:, offset : offset + segments.shape[1]].set(segments)


problems = subband_problems(config.Config().n_sources)
# the smoke run times one subband
for band, problem in [list(problems.items())[2]] if SMOKE else problems.items():
    points = problem.response_points
    windows = SOURCES // problem.n_sources
    response = lambda n: jaxgb.JaxGB(
        lisaorbits.EqualArmlengthOrbits(), t_obs=problem.t_obs, n=n
    )
    reference = response(REFERENCE_POINTS)
    assert float(reference.arm_length) == float(problem.response.arm_length)
    offset = (REFERENCE_POINTS - points) // 2

    def compare(params: Float[Array, "N 8"]) -> Float[Array, "5 N"]:
        """Per source: rho, the residual's rho, relative L2 error, reference power outside the R bins, rho at R."""
        exact = tdi(reference, params)
        padded = embed(tdi(problem.response, params))
        kmin = reference.get_kmin(params[:, 0])
        freqs = (kmin[:, None] + jnp.arange(REFERENCE_POINTS)) / problem.t_obs
        # the reference's far bins may reach DC, where the psd is singular; they hold no power
        freqs = jnp.maximum(jnp.abs(freqs), problem.f0_range[0] / 2)
        power = noise_psd(problem, freqs) * problem.t_obs / 2.0
        rho = lambda h: jnp.sqrt(2.0 * jnp.sum(jnp.abs(h) ** 2 / power, axis=(-2, -1)))
        l2 = lambda h: jnp.sum(jnp.abs(h) ** 2, axis=(-2, -1))
        inside = l2(exact[:, offset : offset + points])
        return jnp.stack(
            [
                rho(exact),
                rho(padded - exact),
                jnp.sqrt(l2(padded - exact) / l2(exact)),
                1.0 - inside / l2(exact),
                rho(padded),
            ]
        )

    # the sources to infer in windows across the subband, every source compared on its own response
    key_f, key_p = jr.split(jr.key(SEED))
    draw = lambda kf: sample_physical(problem, kf[0], sample_window(problem, kf[1]))
    p = jax.lax.map(
        draw, (jr.split(key_p, windows), jr.split(key_f, windows)), batch_size=64
    )
    p = rearrange(p, "w s d -> (w s) d")
    fdot = np.asarray(p[:, 1])
    # jaxgb's parameters, as source_segments makes them
    p = p.at[:, 6].set(jnp.pi / 2 - p[:, 6])
    compare_chunk = jax.jit(compare)
    stage_start = time.time()
    chunks = rearrange(p, "(c n) d -> c n d", n=CHUNK)
    first = np.asarray(compare_chunk(chunks[0]))
    compiled = time.time()
    rho, rho_res, rel, outside, rho_r = np.concat(
        [first] + [np.asarray(compare_chunk(c)) for c in chunks[1:]], axis=1
    )
    print(
        f"band{band}: compare compile {compiled - stage_start:.1f} s,"
        f" {(time.time() - compiled) / (len(chunks) - 1):.3f} s per chunk of {CHUNK}"
    )
    f0 = np.asarray(p[:, 0])
    # f0's offset from its nearest bin: a boxcar leaks a sinc whose tails the R bins cut
    bin_offset = f0 * problem.t_obs - np.rint(f0 * problem.t_obs)
    on_bin = lambda offset: np.abs(offset) < 0.05
    off_bin = lambda offset: np.abs(offset) > 0.45

    # the same comparison at every R of the ladder, on the first sources
    def ladder_errors(n: int) -> np.ndarray:
        short = response(n)

        @jax.jit
        def errors(params: Float[Array, "N 8"]) -> Float[Array, " N"]:
            exact = tdi(reference, params)
            l2 = lambda h: jnp.sum(jnp.abs(h) ** 2, axis=(-2, -1))
            return jnp.sqrt(l2(embed(tdi(short, params)) - exact) / l2(exact))

        chunks = rearrange(p[:LADDER_SOURCES], "(c n) d -> c n d", n=CHUNK)
        return np.concat([np.asarray(errors(c)) for c in chunks])

    stage_start = time.time()
    ladder = np.stack([ladder_errors(n) for n in LADDER])
    print(f"band{band}: ladder of {ladder.shape[1]} sources in {time.time() - stage_start:.1f} s")
    ladder_median = np.median(ladder, axis=1)
    # the slope of log median error against log R, from the subband's R to a quarter of the reference
    above = (np.asarray(LADDER) >= points) & (np.asarray(LADDER) <= REFERENCE_POINTS // 4)
    log_slope = lambda medians: np.polyfit(
        np.log(np.asarray(LADDER)[above]), np.log(medians[above]), 1
    )[0]
    slope = log_slope(ladder_median)

    median = np.median
    statistics = dict(
        rel_median=(median, [rel]),
        rel_median_on_bin=(lambda v, o: median(v[on_bin(o)]), [rel, bin_offset]),
        rel_median_off_bin=(lambda v, o: median(v[off_bin(o)]), [rel, bin_offset]),
        outside_median=(median, [outside]),
        rho_res_median=(median, [rho_res]),
        rho_res_over_1=(lambda v: (v > 1.0).mean(), [rho_res]),
    )
    rho_dev = np.abs(rho_r / rho - 1.0)
    for quantity, values in dict(
        rel=rel, outside=outside, rho_res=rho_res, rho_ratio_dev=rho_dev
    ).items():
        for label, q in QUANTILES.items():
            statistics[f"{quantity}_{label}"] = (partial(np.quantile, q=q), [values])

    name = f"band{band}"
    record |= {
        f"{name}_response_points": points,
        f"{name}_f0_lo_hz": problem.f0_range[0],
        f"{name}_f0_hi_hz": problem.f0_range[1],
        f"{name}_n_sources": problem.n_sources,
        f"{name}_sources": int(f0.size),
        f"{name}_rel_max": float(rel.max()),
        f"{name}_outside_max": float(outside.max()),
        f"{name}_rho_res_max": float(rho_res.max()),
        f"{name}_rho_ratio_max_dev": float(rho_dev.max()),
        f"{name}_ladder_points": list(LADDER),
        f"{name}_ladder_sources": int(ladder.shape[1]),
        f"{name}_ladder_rel_median": ladder_median.tolist(),
        f"{name}_ladder_rel_median_se": batch_se(
            lambda e: median(e, axis=1), ladder
        ).tolist(),
        f"{name}_ladder_q": np.quantile(ladder, [0.16, 0.5, 0.84], axis=1).tolist(),
        f"{name}_ladder_slope": float(slope),
        f"{name}_ladder_slope_se": float(
            batch_se(lambda e: log_slope(median(e, axis=1)), ladder)
        ),
    }
    for key, (statistic, columns) in statistics.items():
        record[f"{name}_{key}"] = float(statistic(*columns))
        record[f"{name}_{key}_se"] = float(batch_se(statistic, *columns))
    # conditional quantiles of the error over the bin offset, from every source
    offset_bin = np.clip(((bin_offset + 0.5) * OFFSET_BINS).astype(int), 0, OFFSET_BINS - 1)
    offset_q = np.array(
        [np.quantile(rel[offset_bin == i], [0.16, 0.5, 0.84]) for i in range(OFFSET_BINS)]
    )
    arrays |= {
        f"{name}_f0": f0[:STORED],
        f"{name}_fdot": fdot[:STORED],
        f"{name}_bin_offset": bin_offset[:STORED],
        f"{name}_rho": rho[:STORED],
        f"{name}_rho_res": rho_res[:STORED],
        f"{name}_rel": rel[:STORED],
        f"{name}_outside": outside[:STORED],
        f"{name}_offset_q": offset_q.T,
        f"{name}_ladder_points": np.asarray(LADDER),
        f"{name}_ladder_rel": ladder[:, :LADDER_STORED],
    }
    print(
        f"{name}: R={points} vs {REFERENCE_POINTS}, {f0.size} sources:"
        + "".join(
            f"\n  {key} {record[f'{name}_{key}']:.4g} +- {record[f'{name}_{key}_se']:.2g}"
            for key in statistics
        )
        + f"\n  max rel {rel.max():.3g}, outside {outside.max():.3g}, rho_res {rho_res.max():.3g}"
        f"\n  ladder median {dict(zip(LADDER, np.round(ladder_median, 5)))}, slope {slope:.4f};"
        f" {time.time() - start_time:.0f} s",
    )


np.savez(out_dir / "response-points.npz", **arrays)
record["wall_seconds"] = time.time() - start_time
(out_dir / "response-points.json").write_text(json.dumps(record, indent=2) + "\n")
print(f"wrote {out_dir / 'response-points.json'} in {record['wall_seconds']:.0f} s")
