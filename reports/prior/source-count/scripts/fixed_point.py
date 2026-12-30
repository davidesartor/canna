"""Split drawn Galaxies into resolved and unresolved sources, a source being resolved when its snr over the unresolved ones reaches the threshold.

One process per core, each drawing Galaxies until the next would end past the budget.
Run from the repo root (numpy, ~5 GB a process: a CPU job, not the login node):
    uv run --frozen python reports/prior/source-count/scripts/fixed_point.py [array_task] [budget_s]
"""

import os
import sys
import time
from multiprocessing import get_context

import numpy as np
from jaxtyping import Float, Int
from scipy.special import ndtr, ndtri

import rates
from canna.lisa.physics import SKY_CATALOGUE_SOURCES
from canna.lisa.problem import SUBBANDS

# neighbours in f0 among the draws a source takes its response from
NEIGHBOURS = 64


def draw_galaxy(rng: np.random.Generator, n: int) -> tuple[Float[np.ndarray, "n"], Float[np.ndarray, "n"]]:
    """Each source's f0, sorted, and its snr alone against the instrument's noise."""
    low, high = ndtr((np.log10(rates.F0_BAND) - rates.LOG_F0_MEAN) / rates.LOG_F0_STD)
    log_f0 = np.sort(rates.LOG_F0_MEAN + rates.LOG_F0_STD * ndtri(rng.uniform(low, high, n)))
    draws = np.load(rates.DATA / "source-count.npz")
    order = np.argsort(draws["f0"])
    near = np.searchsorted(np.log10(draws["f0"][order]), log_f0) + rng.integers(-NEIGHBOURS // 2, NEIGHBOURS // 2, n)
    pick = order[np.clip(near, 0, len(order) - 1)]
    log_a = draws["mean_log_a"][pick] + rates.record["amp_std"] * rng.standard_normal(n)
    return 10**log_f0, draws["snr_unit"][pick] * 10**log_a


# the sources below the subbands are noise too, and count with the lowest one
LOWS = [rates.F0_BAND[0], *(low for (low, _), _ in list(SUBBANDS.values())[1:])]


class Confusion:
    """The power of a set of sources over the instrument's, each spread evenly over its response's R bins."""

    def __init__(self, f0: Float[np.ndarray, "n"], snr: Float[np.ndarray, "n"]) -> None:
        self.at = np.rint(f0 * rates.T_OBS).astype(np.int64)
        # snr² is 2|h|²/noise summed over the bins of A and E, which share it
        self.power = snr**2 / 4
        self.edges = np.searchsorted(f0, LOWS + [rates.F0_BAND[1]])
        self.edges[-1] = len(f0)
        self.n_bins = self.at[-1] + 1024
        self.all = self.spread(np.arange(len(f0)))

    def averaged(self, power: Float[np.ndarray, "B"], R: int) -> Float[np.ndarray, "B"]:
        """The mean over the R bins around each bin."""
        summed = np.cumsum(np.pad(power, (R // 2 + 1, R // 2)))
        return (summed[R:] - summed[:-R])[: len(power)] / R

    def bands(self, sources: Int[np.ndarray, "m"]) -> list[tuple[Int[np.ndarray, "k"], slice, int]]:
        """Of the sources, sorted, each subband's: with their positions, the bins they reach, and R."""
        cuts = np.searchsorted(sources, self.edges)
        out = []
        for low, ((_, high), R), i, j in zip(LOWS, SUBBANDS.values(), cuts[:-1], cuts[1:]):
            bins = slice(max(round(low * rates.T_OBS) - 2 * R, 0), min(round(high * rates.T_OBS) + 2 * R, self.n_bins))
            out.append((np.arange(i, j), bins, R))
        return out

    def spread(self, sources: Int[np.ndarray, "m"]) -> Float[np.ndarray, "B"]:
        total = np.zeros(self.n_bins)
        for rows, bins, R in self.bands(sources):
            chosen = sources[rows]
            deposit = np.bincount(self.at[chosen] - bins.start, self.power[chosen], bins.stop - bins.start)
            total[bins] += self.averaged(deposit, R)
        return total

    def over(self, resolved: Int[np.ndarray, "m"], sources: Int[np.ndarray, "k"]) -> Float[np.ndarray, "k"]:
        """At each of the sources, the power per bin of all but the resolved, averaged over its response, itself left out."""
        left = self.all - self.spread(resolved)
        own = ~np.isin(sources, resolved, assume_unique=True)
        out = np.empty(len(sources))
        for rows, bins, R in self.bands(sources):
            chosen = sources[rows]
            # the second term is what the two averages leave of the source itself
            out[rows] = self.averaged(left[bins], R)[self.at[chosen] - bins.start] - own[rows] * self.power[chosen] * (R - 1) / R**2
        return np.maximum(out, 0)


def settle(
    confusion: Confusion, snr: Float[np.ndarray, "n"], threshold: float, resolved: Int[np.ndarray, "m"], grow: bool
) -> tuple[Int[np.ndarray, "k"], int, int]:
    """The split reached from `resolved` by adding every source that passes (grow), or dropping every one that fails; its rounds, and the sources on the wrong side."""
    loud = np.flatnonzero(snr >= threshold)
    for rounds in range(1, 1000):
        passes = loud[snr[loud] >= threshold * np.sqrt(1 + confusion.over(resolved, loud))]
        new = np.union1d(resolved, passes) if grow else np.intersect1d(resolved, passes, assume_unique=True)
        if len(new) == len(resolved):
            return new, rounds, len(np.setxor1d(new, passes, assume_unique=True))
        resolved = new
    raise RuntimeError("the split did not settle")


def in_subbands(f0: Float[np.ndarray, "n"], chosen: np.ndarray) -> Int[np.ndarray, "b"]:
    edges = [rates.F0_BAND[0], *(low for (low, _), _ in SUBBANDS.values()), rates.F0_BAND[1]]
    return np.diff(np.searchsorted(f0[chosen], edges))


def reaching(f0: Float[np.ndarray, "n"], chosen: np.ndarray) -> Int[np.ndarray, "B"]:
    return np.histogram(np.log10(f0[chosen]), rates.LOG_F0_EDGES)[0]


def split(seed: int) -> None:
    """One Galaxy's sources reaching each threshold, per f0 bin and per subband."""
    begin = time.perf_counter()
    f0, snr = draw_galaxy(np.random.default_rng(seed), SKY_CATALOGUE_SOURCES)
    confusion = Confusion(f0, snr)
    over_all = snr / np.sqrt(1 + confusion.over(np.zeros(0, int), np.arange(len(f0))))
    shape = (len(rates.SNR_STEPS), rates.F0_BINS)
    reach = {name: np.zeros(shape, int) for name in ("instrument", "everything", "grown", "shrunk")}
    # below the subbands, then each subband
    per_subband = {name: np.zeros((shape[0], len(SUBBANDS) + 1), int) for name in reach}
    # a split at one threshold is a valid start for the next: smaller sets grow as it falls, larger ones shrink as it rises
    for name, steps in (("grown", range(shape[0] - 1, 0, -1)), ("shrunk", range(1, shape[0]))):
        resolved = np.zeros(0, int) if name == "grown" else np.flatnonzero(snr >= rates.SNR_STEPS[1])
        for step in steps:
            threshold = rates.SNR_STEPS[step]
            resolved, rounds, wrong = settle(confusion, snr, threshold, resolved, grow=name == "grown")
            reach[name][step] = reaching(f0, resolved)
            per_subband[name][step] = in_subbands(f0, resolved)
            if threshold == rates.VISIBLE_SNR:
                print(f"galaxy {seed} {name}: {per_subband[name][step]}, {rounds} rounds, {wrong} on the wrong side", flush=True)
    for step, threshold in enumerate(rates.SNR_STEPS):
        reach["instrument"][step] = reaching(f0, snr >= threshold)
        reach["everything"][step] = reaching(f0, over_all >= threshold)
        per_subband["instrument"][step] = in_subbands(f0, snr >= threshold)
        per_subband["everything"][step] = in_subbands(f0, over_all >= threshold)
    for name in ("grown", "shrunk"):
        reach[name][0] = reach["instrument"][0]
        per_subband[name][0] = per_subband["instrument"][0]
    seven = round(rates.VISIBLE_SNR / rates.SNR_STEP)
    print(f"galaxy {seed}: { {name: int(r[seven].sum()) for name, r in reach.items()} } in {time.perf_counter() - begin:.0f} s", flush=True)
    np.savez(rates.DATA / f"resolved-{seed}.npz", **reach, **{f"subband_{name}": c for name, c in per_subband.items()})


def work(slot: int, slots: int, budget: float) -> None:
    """The Galaxies of seeds slot, slot + slots, ... that fit in the budget."""
    begin, longest, seed = time.perf_counter(), 0.0, slot
    while time.perf_counter() - begin + longest < budget:
        start = time.perf_counter()
        split(seed)
        longest = max(longest, time.perf_counter() - start)
        seed += slots


def main(task: int = 0, budget: float = 480) -> None:
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    tasks = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
    with get_context("spawn").Pool(workers) as pool:
        pool.starmap(work, [(task * workers + i, tasks * workers, budget) for i in range(workers)])


if __name__ == "__main__":
    main(*(cast(v) for cast, v in zip((int, float), sys.argv[1:])))
