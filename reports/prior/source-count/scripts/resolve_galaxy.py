"""The check on fixed_point.py: whole Galaxies with their waveforms summed, the resolved sources grown the same way at the visible snr.

Run from the repo root (JAX: a job, not the login node); starts no new galaxy that would end past the budget:
    uv run --frozen python reports/prior/source-count/scripts/resolve_galaxy.py reports/prior/source-count/data [budget_s] [first_seed] [sources] [smoothing]
"""

import json
import math
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array, Complex, Float, Int
from scipy.special import ndtr, ndtri

import rates
from canna.lisa.physics import (
    SKY_CATALOGUE_SOURCES,
    SOURCE_COVARIANCE,
    SOURCE_MEAN,
    sample_catalogue,
)
from canna.lisa.problem import F0_BAND, SUBBANDS, LisaGB, noise_psd

VISIBLE_SNR = rates.VISIBLE_SNR
CHUNK_BINS, SNR_CHUNK = 2**20, 2048
MARGIN = 2048


def draw_f0(rng: np.random.Generator, n: int) -> Float[np.ndarray, "n"]:
    """The catalogue's f0 marginal, truncated to the band."""
    std = math.sqrt(SOURCE_COVARIANCE[0, 0])
    low, high = ndtr((np.log10(F0_BAND) - SOURCE_MEAN[0]) / std)
    return 10.0 ** (SOURCE_MEAN[0] + std * ndtri(rng.uniform(low, high, n)))


def tdi(problem: LisaGB, p: Float[Array, "n 8"]) -> Complex[Array, "n R 3"]:
    """A, E, T over each source's own bins, iota given as jaxgb's colatitude."""
    return jnp.stack(problem.response.get_tdi(p, tdi_generation=1.5, tdi_combination="AET"), axis=-1)


def simulate(
    problem: LisaGB, power: Array, key: Array, f0: Float[np.ndarray, "n"]
) -> tuple[Complex[np.ndarray, "B 3"], dict[str, np.ndarray]]:
    """The sources' summed signal over the band, and those visible alone with their segments."""
    R = problem.response_points
    size = CHUNK_BINS // R

    @partial(jax.jit, donate_argnums=0)
    def chunk(total: Array, key: Array, f0: Array, present: Array) -> tuple:
        p = sample_catalogue(key, f0, jnp.ones_like(f0), loud=True)
        p = p.at[:, 6].set(jnp.pi / 2 - p[:, 6])
        h = tdi(problem, p) * present[:, None, None]
        kmin = problem.response.get_kmin(f0)
        idxs = kmin[:, None] + jnp.arange(R)
        snr = jnp.sqrt(jnp.sum(2 * jnp.abs(h) ** 2 / power[idxs], axis=(-2, -1)))
        return total.at[idxs].add(h, mode="drop"), snr, kmin, h

    total = jnp.zeros(power.shape, jnp.complex128)
    kept = {"f0": [], "snr": [], "kmin": [], "h": []}
    for i, start in enumerate(range(0, len(f0), size)):
        part = f0[start : start + size]
        padded = np.pad(part, (0, size - len(part)), mode="edge")
        total, snr, kmin, h = chunk(total, jr.fold_in(key, i), padded, np.arange(size) < len(part))
        snr = np.asarray(snr)
        loud = np.flatnonzero(snr >= VISIBLE_SNR)
        if len(loud):
            for name, column in zip(kept, (padded, snr, kmin, h)):
                kept[name].append(np.asarray(column)[loud])
    empty = dict(f0=np.zeros(0), snr=np.zeros(0), kmin=np.zeros(0, np.int32), h=np.zeros((0, R, 3), complex))
    return np.asarray(total), {k: np.concatenate(v) if v else empty[k] for k, v in kept.items()}


def snr_over(
    residual: Complex[np.ndarray, "B 3"],
    power: Float[np.ndarray, "B 3"],
    kmin: Int[np.ndarray, "n"],
    h: Complex[np.ndarray, "n R 3"],
    width: int,
) -> Float[np.ndarray, "n"]:
    """Each source's snr over the noise and the residual without it, whose power is averaged over nearby bins."""
    R = h.shape[1]
    half = width // 2
    out = np.empty(len(h))
    for start in range(0, len(h), SNR_CHUNK):
        s = slice(start, start + SNR_CHUNK)
        idxs = kmin[s, None] + np.arange(-half, R + half)
        others = residual[idxs]
        others[:, half : half + R] -= h[s]
        cumulative = np.cumsum(others.real**2 + others.imag**2, axis=1)
        cumulative = np.concatenate([np.zeros_like(cumulative[:, :1]), cumulative], axis=1)
        span = 2 * half + 1
        confusion = (cumulative[:, span:] - cumulative[:, :-span]) / span
        noise = power[idxs[:, half : half + R]] + confusion
        out[s] = np.sqrt(np.sum(2 * np.abs(h[s]) ** 2 / noise, axis=(1, 2)))
    return out


def shift(residual: np.ndarray, source: dict[str, np.ndarray], chosen: np.ndarray, sign: int) -> None:
    """Adds the chosen sources to the residual, or takes them out."""
    idxs = source["kmin"][chosen, None] + np.arange(source["h"].shape[1])
    np.add.at(residual, idxs, sign * source["h"][chosen])


def subtract(
    total: Complex[np.ndarray, "B 3"],
    power: Float[np.ndarray, "B 3"],
    loud: dict[int, dict[str, np.ndarray]],
    widths: dict[int, int],
) -> tuple[dict, dict, int]:
    """Per subband the snr over everything else and the resolved sources, taking those out until none is new."""
    residual = total.copy()
    snr = {b: snr_over(residual, power, s["kmin"], s["h"], widths[b]) for b, s in loud.items()}
    everything = {b: v.copy() for b, v in snr.items()}
    resolved = {b: np.zeros(len(v), bool) for b, v in snr.items()}
    for rounds in range(1, 200):
        found = 0
        for b, s in loud.items():
            new = ~resolved[b] & (snr[b] >= VISIBLE_SNR)
            found += new.sum()
            resolved[b] |= new
            shift(residual, s, new, -1)
        if found == 0:
            return everything, resolved, rounds
        for b, s in loud.items():
            left = ~resolved[b]
            snr[b][left] = snr_over(residual, power, s["kmin"][left], s["h"][left], widths[b])
    raise RuntimeError("the resolved set did not settle")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def galaxy(seed: int, sources: int, smoothing: float, out_dir: Path) -> None:
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    problems = {b: LisaGB(n_sources=1, f0_range=edges, response_points=R) for b, (edges, R) in SUBBANDS.items()}
    widths = {b: max(2, round(smoothing * R)) for b, (_, R) in SUBBANDS.items()}
    lowest = min(problems)
    t_obs = problems[lowest].t_obs
    n_bins = math.ceil(F0_BAND[1] * t_obs) + MARGIN
    freqs = np.maximum(np.arange(n_bins), 1) / t_obs
    power = np.array(noise_psd(problems[lowest], jnp.asarray(freqs)) * t_obs / 2)

    f0 = draw_f0(rng, sources)
    total, loud = np.zeros((n_bins, 3), complex), {}
    for band, problem in problems.items():
        low, high = SUBBANDS[band][0]
        # the sources below the subbands are noise too, and count with the lowest one
        drawn = f0[((f0 >= low) | (band == lowest)) & (f0 < high)]
        signal, loud[band] = simulate(problem, jnp.asarray(power), jr.fold_in(jr.key(seed), band), drawn)
        total += signal
    everything, resolved, rounds = subtract(total, power, loud, widths)

    counts = {
        "instrument": [len(s["f0"]) for s in loud.values()],
        "everything": [int((snr >= VISIBLE_SNR).sum()) for snr in everything.values()],
        "resolved": [int(r.sum()) for r in resolved.values()],
    }
    for name, per_band in counts.items():
        print(f"  {name:10s} {per_band} = {sum(per_band)}")
    record = dict(
        commit=git("rev-parse", "HEAD"), src_dirty=bool(git("status", "--porcelain", "src")), device=jax.devices()[0].device_kind, seed=seed,
        sources=sources, smoothing=smoothing, snr=VISIBLE_SNR, rounds=rounds, seconds=time.perf_counter() - start, subbands=list(SUBBANDS), counts=counts,
    )
    name = f"waveform-{seed}" + ("" if sources == SKY_CATALOGUE_SOURCES else f"-{sources}") + ("" if smoothing == 1 else f"-smooth{smoothing:g}")
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"galaxy {seed} done in {record['seconds']:.0f} s", flush=True)


def main(out_dir: Path, budget: float = 540, seed: int = 0, sources: int = SKY_CATALOGUE_SOURCES, smoothing: float = 1) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {jax.devices()[0].device_kind}", flush=True)
    begin = time.perf_counter()
    longest = 0.0
    while time.perf_counter() - begin + longest < budget:
        start = time.perf_counter()
        galaxy(seed, sources, smoothing, out_dir)
        longest = max(longest, time.perf_counter() - start)
        seed += 1


if __name__ == "__main__":
    main(Path(sys.argv[1]), *(cast(v) for cast, v in zip((float, int, int, float), sys.argv[2:])))
