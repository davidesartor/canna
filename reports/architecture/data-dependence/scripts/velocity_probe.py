"""What a trained LisaFlow moves: per flow coordinate, the velocity it predicts against the target.

On 1,024 fresh training samples per subband (one draw per observation) and each window's four
loudest slots, for the run's averaged weights or, with LISA_WEIGHTS=training, its training ones: the
predicted velocity's spread over the target's; its R^2 per band of path time t; the phi+/phi- error
of the x1 the flow implies next to x_t's own; the output head's last-layer row norms; and the
velocity's rms change when the whitened data are rotated by e^{i alpha} (which moves every phi0 by
-alpha and nothing else) or swapped for another sample's. One record per subband the run trained on,
data/velocity-probe/<tag>-band<b>.json, for the data-dependence page's velocity-probe card.

Run from the repo root on the run's commit (slurm/run-src.sh), as velocity_probe.sbatch does:
    LISA_RUN=<run> [LISA_OUTPUT_DIR=...] uv run --frozen python reports/architecture/data-dependence/scripts/velocity_probe.py [tag]
LISA_OUTPUT_DIR holds runs/<run>.
"""

import json
import sys
import warnings
from functools import partial

warnings.filterwarnings("ignore")
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from einops import rearrange

from canna.lisa import config
from canna.lisa.simulator import sample_galaxies, subband_shares
from canna.lisa.train import load_trained, train_batch, train_times
from data_dependence import COORDINATES, GALAXIES, LEAST_SHARE, REPORT, velocity

PHASES = {"φ+": 4, "φ-": 6}
T_BANDS = [(0.0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.0)]
ALPHAS = (0.3, np.pi / 2, np.pi)
BATCHES, BATCH = 16, 64
# the slots of falling snr each window is judged on
LOUDEST = 4


def rotate(y, alpha):
    """The whitened window times e^{i alpha}: [re A, E, T, im A, E, T] per bin."""
    z = rearrange(y, "... f (k c) -> ... f k c", k=2)
    re, im = z[..., 0, :], z[..., 1, :]
    rotated = jnp.stack(
        [
            re * jnp.cos(alpha) - im * jnp.sin(alpha),
            re * jnp.sin(alpha) + im * jnp.cos(alpha),
        ],
        axis=-2,
    )
    return rearrange(rotated, "... f k c -> ... f (k c)")


def angle(x, c):
    return np.arctan2(x[..., c + 1], x[..., c])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def probe_subband(cfg, problem, flow) -> dict:
    """The record of one subband."""
    galaxies = sample_galaxies(problem, jr.key(199), GALAXIES)

    @jax.jit
    def sample(key):
        key_t, key = jr.split(key)
        return train_batch(problem, key, train_times(key_t, BATCH, 1), galaxies)

    @eqx.filter_jit
    def predict(flow, xt, t, y, f):
        v, x1 = jax.vmap(partial(velocity, problem, flow))(xt, t, y, f)
        return v[:, :LOUDEST], x1[:, :LOUDEST]

    # same x_t, t, f: the data rotated, or another sample's data
    perturbations = {
        **{f"rotate {a:.2f}": partial(rotate, alpha=a) for a in ALPHAS},
        "other data": lambda y: jnp.roll(y, 1, axis=0),
    }
    parts = {k: [] for k in ("predicted", "implied", "target", "xt", "x1", "t")}
    changes = {name: [] for name in perturbations}
    for k in range(BATCHES):
        b = sample(jr.key(200 + k))
        z0, t = b.z0[:, 0], b.t[:, 0]
        xt = (1 - t)[:, None, None] * z0 + t[:, None, None] * b.x1
        predicted, implied = predict(flow, xt, t, b.y, b.f)
        loud = lambda a: a[:, :LOUDEST]
        measured = (predicted, implied, loud(b.x1 - z0), loud(xt), loud(b.x1), t)
        for name, v in zip(parts, measured):
            parts[name].append(np.asarray(v))
        for name, perturb in perturbations.items():
            change = predict(flow, xt, t, perturb(b.y), b.f)[0] - predicted
            changes[name].append(np.asarray(change).reshape(-1, len(COORDINATES)))
    P, X, D, XT, X1, T = (np.concatenate(v) for v in parts.values())
    target_sd = D.reshape(-1, len(COORDINATES)).std(0)

    bands = []
    for lo, hi in T_BANDS:
        m = (T >= lo) & (T < hi)
        p, t = P[m].reshape(-1, len(COORDINATES)), D[m].reshape(-1, len(COORDINATES))
        error = lambda x, c: float(
            np.median(np.abs(wrap(angle(x[m], c) - angle(X1[m], c))))
        )
        bands.append(
            dict(
                lo=lo,
                hi=hi,
                n=int(m.sum()),
                r2=(1 - ((p - t) ** 2).mean(0) / t.var(0)).tolist(),
                head_error={n: error(X, c) for n, c in PHASES.items()},
                xt_error={n: error(XT, c) for n, c in PHASES.items()},
            )
        )
    rows = np.linalg.norm(np.asarray(flow.x_unembed.linear2.weight), axis=-1)
    return dict(
        run=cfg.run,
        config=cfg.name,
        weights=cfg.weights,
        device=jax.devices()[0].device_kind,
        samples=len(T),
        slots=LOUDEST,
        coordinates=COORDINATES,
        spread=(P.reshape(-1, len(COORDINATES)).std(0) / target_sd).tolist(),
        bands=bands,
        head_rows=(rows / np.median(rows)).tolist(),
        changes={
            name: (np.sqrt((np.concatenate(v) ** 2).mean(0)) / target_sd).tolist()
            for name, v in changes.items()
        },
    )


def main(tag: str | None) -> None:
    cfg = config.load_run()
    problems, flow, epoch = load_trained(cfg)
    row = lambda label, values: print(
        f"{label:<20}" + " ".join(f"{v:8.3f}" for v in values)
    )
    for (band, problem), held in zip(problems.items(), subband_shares(problems)):
        if held < LEAST_SHARE:
            continue
        record = dict(subband=band, epoch=epoch, total_steps=cfg.total_steps)
        record |= probe_subband(cfg, problem, flow)
        out = REPORT / "data" / "velocity-probe" / f"{tag or cfg.run}-band{band}.json"
        out.write_text(json.dumps(record, indent=1))

        print(f"{cfg.name} epoch {epoch} ({cfg.weights} weights), subband {band} -> {out}")
        print(f"{'coordinate':<20}" + " ".join(f"{n:>8s}" for n in COORDINATES))
        row("predicted / target", record["spread"])
        for b in record["bands"]:
            row(f"R^2, t {b['lo']:.2f}-{b['hi']:.2f}", b["r2"])
        row("head row / median", record["head_rows"])
        print("rms velocity change / target sd")
        for name, values in record["changes"].items():
            row(f"  {name}", values)
        print("median phase error [rad], implied x1 / x_t")
        for b in record["bands"]:
            errors = (f"{n} {b['head_error'][n]:.3f} / {b['xt_error'][n]:.3f}" for n in PHASES)
            print(f"  t {b['lo']:.2f}-{b['hi']:.2f}  " + "  ".join(errors))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
