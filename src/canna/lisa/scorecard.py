"""The f0 scorecard: every eval source's width, offset and calibration in f0."""

import jax.numpy as jnp
import numpy as np

from .chart import physical_to_flow
from .problem import LisaGB, f0_window
from .samples import robust_width
from .validate import SNR_BANDS

FOUND_BINS = 1.0


def score(
    problem: LisaGB,
    draws: np.ndarray,
    fisher: np.ndarray,
    truth: np.ndarray,
    source_snr: np.ndarray,
    f,
) -> dict:
    """Per-source f0 width, offset and calibration of draws [N, S, 8] against the truth [S, 8] and its Fisher draws [N, S, 8]."""
    t_obs = problem.t_obs
    f0 = draws[..., 0] * t_obs  # in bins
    f0_true = truth[:, 0] * t_obs
    median = np.median(f0, axis=0)
    q = np.percentile(f0, [2.5, 16, 84, 97.5], axis=0)
    window = np.stack([np.asarray(edge) for edge in f0_window(problem, f)])
    return dict(
        f0=truth[:, 0],
        x_f=np.asarray(physical_to_flow(problem, jnp.asarray(truth), f))[:, 0],
        f0_window=np.broadcast_to(window, (len(truth), 2)),
        snr=source_snr,
        width=robust_width(f0, 0),
        # the full Fisher forecast: a free drift alone widens f0 4x over the monochromatic bound
        ideal=robust_width(fisher[..., 0] * t_obs, 0),
        offset=median - f0_true,
        rank=np.mean(f0 < f0_true, axis=0),
        in68=(q[1] <= f0_true) & (f0_true <= q[2]),
        in95=(q[0] <= f0_true) & (f0_true <= q[3]),
    )


def summary(rows: dict, title: str) -> None:
    """Print the rows' scores per SNR band."""
    print(f"\n{title}")
    print(
        f"{'SNR':>10} {'n':>4} {'found':>7} {'width':>7} {'x Fisher':>8}"
        f" {'offset':>8} {'in68':>6} {'in95':>6} {'rank':>6}"
    )
    for lo, hi in [*SNR_BANDS, (0, np.inf)]:
        m = (rows["snr"] >= lo) & (rows["snr"] < hi)
        if not m.any():
            continue
        found = m & (rows["width"] < FOUND_BINS)
        # widths and offsets mean something only for found sources; calibration is for all
        med = lambda v: np.median(v[found]) if found.any() else np.nan
        label = f"{lo:g}-{hi:g}" if np.isfinite(hi) else (f">={lo:g}" if lo else "all")
        print(
            f"{label:>10} {m.sum():4d} {found.sum() / m.sum():7.2f}"
            f" {med(rows['width']):7.3f} {med(rows['width'] / rows['ideal']):8.1f}"
            f" {med(rows['offset']):+8.3f} {rows['in68'][m].mean():6.2f}"
            f" {rows['in95'][m].mean():6.2f} {rows['rank'][m].mean():6.2f}"
        )
