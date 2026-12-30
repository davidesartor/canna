"""Per-block and end-to-end error of each bf16 mode against a float32 forward pass on the same trained params, in posterior widths."""

import json
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from einops import rearrange
from jaxtyping import Array, Float

from canna.lisa import config as run_config
from canna.lisa.chart import physical_to_flow
from canna.lisa.injections import N_POSTERIOR, eval_injections, fisher_samples, prior_precision
from canna.lisa.network import LisaFlow, path_angle, reference_frame
from canna.lisa.problem import LisaGB
from canna.lisa.sample import sample_posterior
from canna.lisa.simulator import add_noise, preprocess, subband_shares
from canna.lisa.train import load_trained
from canna.networks.one_way import OneWayBlock, add_still

REPORT = Path(__file__).parents[1]
# the backbone's dtype per mode, as train.setup builds them; f64 checks the float32 reference's own floor
MODES = dict(none=jnp.float32, backbone=jnp.bfloat16, f64=jnp.float64)
REFERENCE = "none"
T_GRID = (0.0, 0.5, 0.9, 0.99, 0.999, 0.9999)
N_STATES = 16
N_DRAWS = 64
# of the eval's 128 injections per subband, evenly spaced in f
N_WINDOWS = 16
# a run's subbands holding less than this share of its windows are not probed
LEAST_SHARE = 0.05
MAD_SIGMA = 1.4826
STREAMS = ("data", "registers", "sources", "sinks")
TAP: list = []


class RecordingMMDiT(eqx.Module):
    """OneWayMMDiT that also puts every stream entering the first block and leaving each block in TAP."""

    blocks: OneWayBlock

    def __call__(self, tokens, c_y, c_x, rope_y, rope_x):
        rope_y = add_still(rope_y, tokens[1].shape[0])
        rope_x = add_still(rope_x, tokens[3].shape[0])

        def step(tokens, block):
            tokens = block(tokens, c_y, c_x, rope_y, rope_x)
            return tokens, tokens

        out, after = jax.lax.scan(step, tokens, self.blocks)
        states = jax.tree.map(lambda first, rest: jnp.concat([first[None], rest]), tokens, after)
        TAP.append({name: z.astype(jnp.float64) for name, z in zip(STREAMS, states)})
        return out[1], out[2]


@eqx.filter_jit
def recorded(flow: LisaFlow, problem: LisaGB, xt: Float[Array, "N S X"], t, y, f):
    """The target's mean m, the x1 it implies in the mode's own frame, the data and register streams, the source stream."""

    def one(xt):
        TAP.clear()
        delta, m = flow(problem, xt, t, y, f)
        states = TAP.pop()
        mu, log_sigma = reference_frame(problem, delta, f)
        sigma, theta = jnp.exp(log_sigma), path_angle(log_sigma, t)
        # w = k sin + z0 cos and m = E[k cos - z0 sin], so E[k] = w sin + m cos
        w = (xt - t * mu) / jnp.hypot(sigma * t, 1 - t)
        x1 = mu + sigma * (w * jnp.sin(theta) + m * jnp.cos(theta))
        return m, x1, {k: states[k] for k in ("data", "registers")}, states["sources"]

    return jax.vmap(one, out_axes=(0, 0, None, 0))(xt)


def as_mode(problem: LisaGB, cfg, flow: LisaFlow, dtype) -> LisaFlow:
    """The same trained params in another precision mode's (static) structure."""
    skeleton = LisaFlow(
        problem, **cfg.network, dtype=dtype, param_dtype=jnp.float32, key=jr.key(0)
    )
    return jax.tree.unflatten(jax.tree.structure(skeleton), jax.tree.leaves(flow))


def token_relative_error(h: np.ndarray, ref: np.ndarray, axes: str) -> np.ndarray:
    """‖h − ref‖ / ‖ref‖ per token, flattening the feature axes named in `axes`."""
    diff = rearrange(h - ref, axes)
    return np.linalg.norm(diff, axis=-1) / np.linalg.norm(rearrange(ref, axes), axis=-1)


def robust_width(draws: np.ndarray) -> np.ndarray:
    """1.4826 · median absolute deviation over the leading axis, ignoring NaN."""
    centre = np.nanmedian(draws, axis=0)
    return MAD_SIGMA * np.nanmedian(np.abs(draws - centre), axis=0)


def quantiles(a: np.ndarray, axis) -> list:
    """Median and 90th percentile over `axis`."""
    return np.stack(
        [np.median(a, axis=axis), np.quantile(a, 0.9, axis=axis)], -1
    ).tolist()


def probe_subband(cfg, problem: LisaGB, trained: LisaFlow) -> dict:
    """The record of one subband."""
    plain = {mode: as_mode(problem, cfg, trained, dtype) for mode, dtype in MODES.items()}
    recording = {
        mode: eqx.tree_at(lambda f: f.backbone, flow, RecordingMMDiT(flow.backbone.blocks))
        for mode, flow in plain.items()
    }
    injections = eval_injections(problem, cfg.seed)
    prior_prec_p = prior_precision(problem, cfg.seed)
    picked = np.linspace(0, len(injections.f) - 1, N_WINDOWS).round().astype(int)

    def observe(j):
        f = injections.f[j]
        o = add_noise(problem, injections.noise_key[j], injections.signal[j], f)
        return preprocess(problem, o, f), f

    # the recording network must reproduce the plain one
    y0, f0 = observe(picked[0])
    z_check = jr.normal(jr.key(0), injections.p[0].shape)
    half = jnp.asarray(0.5)
    expected = eqx.filter_jit(plain[REFERENCE])(problem, z_check, half, y0, f0)[1]
    # XLA may have no float64 path for the backbone on this device: then there is no floor to show
    try:
        recorded(recording["f64"], problem, z_check[None], half, y0, f0)
    except Exception as error:
        print(f"[precision] f64 mode dropped: {type(error).__name__}: {error}", flush=True)
        del plain["f64"], recording["f64"]
    found = recorded(recording[REFERENCE], problem, z_check[None], half, y0, f0)[0][0]
    patch_check = float(jnp.max(jnp.abs(found - expected)))
    print(f"[precision] recording vs plain forward: max |Δ| {patch_check:.2g}", flush=True)

    encode_err = {m: {k: [] for k in ("data", "registers")} for m in plain}
    decode_err, x1_err, velocity_err, e2e_disp, e2e_width = (
        {m: [] for m in plain} for _ in range(5)
    )
    widths, token_ratio, token_rounding = [], [], []

    for n, j in enumerate(picked):
        y, f = observe(j)
        latent, key_n = injections.p[j], injections.noise_key[j]
        x1 = physical_to_flow(problem, latent, f)
        fisher = jnp.asarray(fisher_samples(problem, latent, f, key_n, prior_prec_p))
        width = robust_width(np.asarray(physical_to_flow(problem, fisher, f)))
        widths.append(width)
        z0 = jr.normal(jr.fold_in(key_n, 1), (N_POSTERIOR, *latent.shape))[:N_DRAWS]

        # every stream and x1 at straight-path states between base draws and the truth
        dec_t, x1_t, vel_t = ({m: [] for m in plain} for _ in range(3))
        for i, t in enumerate(T_GRID):
            xt = (1 - t) * z0[:N_STATES] + t * x1
            outs = {
                m: jax.tree.map(
                    np.asarray, recorded(flow, problem, xt, jnp.asarray(t), y, f)
                )
                for m, flow in recording.items()
            }
            _, ref_x1, ref_streams, ref_x = outs[REFERENCE]
            for mode, (_, x1_mode, streams, x) in outs.items():
                dec_t[mode].append(token_relative_error(x, ref_x, "n l s d -> l (n s) d"))
                gap = x1_mode - ref_x1
                x1_t[mode].append(np.median(np.abs(gap), axis=0) / width)
                # both velocities are (x1 - xt) / (1 - t) at the same xt
                step = np.linalg.norm(ref_x1 - np.asarray(xt), axis=-1)
                vel_t[mode].append(np.median(np.linalg.norm(gap, axis=-1) / step))
                # the data and the registers never see t
                for name in streams if i == 0 else ():
                    encode_err[mode][name].append(
                        token_relative_error(
                            streams[name], ref_streams[name], "l m d -> l m d"
                        )
                    )
        for mode in plain:
            decode_err[mode].append(np.stack(dec_t[mode]))
            x1_err[mode].append(np.stack(x1_t[mode]))
            velocity_err[mode].append(np.stack(vel_t[mode]))

        # end to end: the default sampler from the same base draws in every mode
        draws = {
            m: np.asarray(sample_posterior(problem, flow, z0, y, f, cfg.ode_steps))
            for m, flow in plain.items()
        }
        for mode in plain:
            e2e_disp[mode].append(
                np.median(np.abs(draws[mode] - draws[REFERENCE]), axis=0) / width
            )
            e2e_width[mode].append(
                robust_width(draws[mode]) / robust_width(draws[REFERENCE])
            )

        # can a bf16 token resolve a 1σ move? the float32 source tokens at the truth, each coordinate moved by its width
        t = jnp.asarray(0.99)
        moves = x1 + jnp.asarray(width) * jnp.eye(x1.shape[-1])[:, None]
        points = t * jnp.concat([x1[None], moves])
        entering = np.asarray(recorded(recording[REFERENCE], problem, points, t, y, f)[3])[:, 0]
        base = entering[0]
        rounded = jnp.asarray(base, jnp.float32).astype(jnp.bfloat16).astype(jnp.float64)
        rounding = np.linalg.norm(base - np.asarray(rounded), axis=-1)
        moved = rearrange(np.linalg.norm(entering[1:] - base, axis=-1), "x s -> s x")
        token_ratio.append(moved / rounding[:, None])
        token_rounding.append(rounding / np.linalg.norm(base, axis=-1))
        print(
            f"[{n + 1}/{N_WINDOWS}] backbone Δx1/width (t=0.99) median {np.nanmedian(x1_err['backbone'][-1][3]):.3g}",
            flush=True,
        )

    stack = lambda d: {m: np.stack(v) for m, v in d.items()}
    return dict(
        run=cfg.run,
        config=cfg.name,
        commit=cfg.commit,
        total_steps=cfg.total_steps,
        weights=cfg.weights,
        run_bf16=cfg.bf16,
        device=jax.devices()[0].device_kind,
        platform=jax.default_backend(),
        matmul_precision=str(jax.config.jax_default_matmul_precision),
        modes=list(plain),
        reference=REFERENCE,
        t_grid=list(T_GRID),
        n_states=N_STATES,
        n_draws=N_DRAWS,
        ode_steps=cfg.ode_steps,
        patch_check=patch_check,
        f_mhz=(np.asarray(injections.f)[picked] * 1e3).round(4).tolist(),
        snr=nan_list(np.asarray(injections.snr)[picked]),
        width=nan_list(np.stack(widths)),
        encode=quantile_tree(
            {m: {k: np.stack(v) for k, v in d.items()} for m, d in encode_err.items()}
        ),
        decode={
            m: quantiles(rearrange(v, "o t l n -> t l (o n)"), -1)
            for m, v in stack(decode_err).items()
        },
        x1_over_width={m: nan_list(v) for m, v in stack(x1_err).items()},
        velocity={m: np.stack(v).tolist() for m, v in velocity_err.items()},
        e2e_displacement={m: nan_list(v) for m, v in stack(e2e_disp).items()},
        e2e_width_ratio={m: nan_list(v) for m, v in stack(e2e_width).items()},
        token_ratio=nan_list(np.stack(token_ratio)),
        token_rounding=np.stack(token_rounding).tolist(),
    )


def main(tag: str | None) -> None:
    cfg = run_config.load_run()
    problems, trained, epoch = load_trained(cfg)
    for (band, problem), held in zip(problems.items(), subband_shares(problems)):
        if held < LEAST_SHARE:
            continue
        record = dict(subband=band, epoch=int(epoch)) | probe_subband(cfg, problem, trained)
        name = f"{tag or cfg.run}-band{band}-{record['platform']}.json"
        (REPORT / "data").mkdir(exist_ok=True)
        (REPORT / "data" / name).write_text(json.dumps(record, allow_nan=False))
        print(f"[precision] wrote data/{name}", flush=True)


def quantile_tree(errors: dict) -> dict:
    """Per mode and tensor, the median and 90th percentile per block over observations and tokens."""
    return {
        m: {k: quantiles(rearrange(v, "o l m -> l (o m)"), -1) for k, v in d.items()}
        for m, d in errors.items()
    }


def nan_list(a: np.ndarray) -> list:
    """Rounded to 4 significant digits, NaN and inf as None, for JSON."""
    a = np.asarray(a, np.float64)
    rounded = np.where(
        np.isfinite(a),
        np.vectorize(lambda v: float(f"{v:.4g}"))(np.nan_to_num(a)),
        np.nan,
    )
    return (
        [nan_list(row) for row in rounded]
        if rounded.ndim > 1
        else [None if np.isnan(v) else float(v) for v in rounded]
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
