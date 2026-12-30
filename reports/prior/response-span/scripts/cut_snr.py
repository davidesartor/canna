"""R(f0) and the five subbands by the snr² a source loses outside R: at most LOST for SHARE of the visible sources.

Reads the stream's histograms (span-hist.npz): a source weighs its chance to be visible, A integrated out.
Standard errors are batch means over the stream's independent blocks. Light numpy:
    python reports/prior/response-span/scripts/cut_snr.py reports/prior/response-span/data
"""

import json
import sys
from pathlib import Path

import numpy as np
from jaxtyping import Float

from canna.lisa.problem import F0_BAND, SUBBANDS, subband_problems

LOST = 0.02
SHARE = 0.99
VISIBLE_SNR = 7.0
F0_BINS = 24
QUANTILES = (0.5, 0.99, 0.999)
# log10 of the lost share: the histograms' bins, and where the page draws its curves
LOSS_EDGES = np.linspace(-8.0, 0.0, 4001)
CURVE_X = np.linspace(-4.0, 0.0, 81)


def reach_ranges() -> dict[int, tuple[float, float]]:
    """The f0 each subband's window centres cover, blending included."""
    problems = subband_problems(dict.fromkeys(SUBBANDS, 1))
    return {band: problem.centre_range for band, problem in problems.items()}


def fine_edges() -> np.ndarray:
    """Every f0 edge a statistic is taken between."""
    edges = [*np.geomspace(*F0_BAND, F0_BINS + 1)]
    edges += [f for (low_high, _) in SUBBANDS.values() for f in low_high]
    edges += [f for low_high in reach_ranges().values() for f in low_high]
    edges = np.sort(np.asarray(edges, dtype=float))
    return edges[np.concatenate([[True], np.diff(np.log(edges)) > 1e-9])]


def cumulative_shares(hist: Float[np.ndarray, "R L"]) -> Float[np.ndarray, "R L+1"]:
    """Per R the share of the weight below each loss edge."""
    cumulative = np.concatenate([np.zeros((len(hist), 1)), np.cumsum(hist, axis=-1)], axis=-1)
    total = cumulative[:, -1:]
    return cumulative / np.where(total > 0, total, 1.0)


def over(hist: Float[np.ndarray, "R L"], log_x: np.ndarray) -> Float[np.ndarray, "R X"]:
    """Per R the share of the weight that loses more than 10**log_x."""
    return np.stack([1.0 - np.interp(log_x, LOSS_EDGES, c) for c in cumulative_shares(hist)])


def quantiles(hist: Float[np.ndarray, "R L"]) -> Float[np.ndarray, "R Q"]:
    """Per R the lost share with a share q in QUANTILES of the weight below it, interpolated in log inside a bin."""
    out = np.empty((len(hist), len(QUANTILES)))
    for r, c in enumerate(cumulative_shares(hist)):
        for i, q in enumerate(QUANTILES):
            at = min(max(np.searchsorted(c, q), 1), len(c) - 1)
            step = (q - c[at - 1]) / (c[at] - c[at - 1]) if c[at] > c[at - 1] else 1.0
            out[r, i] = 10.0 ** (LOSS_EDGES[at - 1] + step * (LOSS_EDGES[at] - LOSS_EDGES[at - 1]))
    return out


def standard_error(blocks: list) -> np.ndarray:
    return np.std(np.stack(blocks), axis=0, ddof=1) / np.sqrt(len(blocks))


def smallest_power(hist: Float[np.ndarray, "R L"], powers: list) -> int | None:
    """The smallest R meeting the target, as every wider one does."""
    meets = over(hist, np.array([np.log10(LOST)]))[:, 0] <= 1 - SHARE
    ok = np.logical_and.accumulate(meets[::-1])[::-1]
    return int(powers[ok.argmax()]) if ok.any() else None


def statistics(data: dict, inside: np.ndarray, powers: list) -> dict:
    """The visible sources of the f0 bins `inside`: their shares, loss quantiles and curves, with standard errors."""
    hist = data["hist"][:, inside].sum(axis=1)
    visible, prior = data["visible"][:, inside].sum(axis=1), data["prior"][:, inside].sum(axis=1)
    total_visible, total = data["visible"].sum(axis=1), hist.sum(axis=0)
    blocks = range(len(hist))
    log_lost = np.array([np.log10(LOST)])
    return dict(
        share=float(visible.sum() / total_visible.sum()),
        share_se=float(standard_error([visible[b] / total_visible[b] for b in blocks])),
        visible=float(visible.sum() / prior.sum()),
        visible_se=float(standard_error([visible[b] / prior[b] for b in blocks])),
        effective=float(visible.sum() ** 2 / data["visible_square"][:, inside].sum()),
        smallest=smallest_power(total, powers),
        smallest_blocks=[smallest_power(hist[b], powers) for b in blocks],
        over_lost=over(total, log_lost)[:, 0].tolist(),
        over_lost_se=standard_error([over(hist[b], log_lost)[:, 0] for b in blocks]).tolist(),
        quantiles=quantiles(total).tolist(),
        quantiles_se=standard_error([quantiles(hist[b]) for b in blocks]).tolist(),
        curve=over(total, CURVE_X).tolist(),
        curve_se=standard_error([over(hist[b], CURVE_X) for b in blocks]).tolist(),
    )


def main(out_dir: Path) -> None:
    record = json.loads((out_dir / "response-span.json").read_text())
    data = dict(np.load(out_dir / "span-hist.npz"))
    data["hist"] = data["hist"].astype(np.float64)
    powers = list(record["powers"])
    fine = data["f0_edges"]
    middle = np.sqrt(fine[1:] * fine[:-1])
    within = lambda low, high: (middle >= low) & (middle < high)
    at_share = QUANTILES.index(SHARE)

    # per f0 bin, the smallest R that keeps the snr, and the loss SHARE of its visible sources stay under
    edges = np.geomspace(*F0_BAND, F0_BINS + 1)
    bins = []
    for low, high in zip(edges[:-1], edges[1:]):
        stats = statistics(data, within(low, high), powers)
        # one effective source above the quantile at least
        enough = stats["effective"] * (1 - SHARE) >= 1
        bins.append(
            dict(
                smallest=stats["smallest"],
                agreeing_blocks=stats["smallest_blocks"].count(stats["smallest"]),
                effective=stats["effective"],
                q99=[q[at_share] for q in stats["quantiles"]] if enough else None,
                q99_se=[q[at_share] for q in stats["quantiles_se"]] if enough else None,
            )
        )
        print(f"{1e3 * low:6.2f}-{1e3 * high:5.2f} mHz  R = {stats['smallest']} ({bins[-1]['agreeing_blocks']} blocks agree, {stats['effective']:.0f} effective)")

    reach = reach_ranges()
    everything = statistics(data, within(*F0_BAND), powers)
    views = [dict(id="all", f0_range=list(F0_BAND), response_points=None, **everything)]
    subbands = []
    for band, ((low, high), response_points) in SUBBANDS.items():
        stats = statistics(data, within(low, high), powers)
        blended = statistics(data, within(*reach[band]), powers)
        views.append(dict(id=f"band{band}", f0_range=[low, high], response_points=response_points, **stats))
        at_r = {r: powers.index(r) for r in (response_points // 2, response_points)}
        subbands.append(
            dict(
                band=band,
                f0_range=(low, high),
                response_points=response_points,
                visible_share=stats["share"],
                visible_share_se=stats["share_se"],
                visible=stats["visible"],
                visible_se=stats["visible_se"],
                effective=stats["effective"],
                smallest=stats["smallest"],
                lost={r: stats["quantiles"][k] for r, k in at_r.items()},
                lost_se={r: stats["quantiles_se"][k] for r, k in at_r.items()},
                over={r: stats["over_lost"][k] for r, k in at_r.items()},
                over_se={r: stats["over_lost_se"][k] for r, k in at_r.items()},
                reach=dict(
                    f0_range=reach[band],
                    lost={r: blended["quantiles"][k] for r, k in at_r.items()},
                    lost_se={r: blended["quantiles_se"][k] for r, k in at_r.items()},
                    over={r: blended["over_lost"][k] for r, k in at_r.items()},
                    over_se={r: blended["over_lost_se"][k] for r, k in at_r.items()},
                ),
            )
        )
        print(f"subband {band}: share {stats['share']:.6g} ± {stats['share_se']:.2g}, visible {stats['visible']:.6g} ± {stats['visible_se']:.2g}, {stats['effective']:.0f} effective, smallest R {stats['smallest']}")
        for r, k in at_r.items():
            own = "  ".join(f"{v:.6f}±{e:.6f}" for v, e in zip(stats["quantiles"][k], stats["quantiles_se"][k]))
            blend = "  ".join(f"{v:.6f}±{e:.6f}" for v, e in zip(blended["quantiles"][k], blended["quantiles_se"][k]))
            print(f"  R = {r:4d}  {own}  | blended {blend}  | over {LOST}: {stats['over_lost'][k]:.6f}±{stats['over_lost_se'][k]:.6f}")

    print(f"all: visible {everything['visible']:.6g} ± {everything['visible_se']:.2g}, R = {everything['smallest']}")
    prior, visible = data["prior"], data["visible"]
    coarse = np.clip(np.digitize(middle, edges) - 1, 0, F0_BINS - 1)
    f0_share = lambda w: np.bincount(coarse, w / w.sum(), F0_BINS)
    out = dict(
        lost=LOST, share=SHARE, visible_snr=VISIBLE_SNR, quantiles=QUANTILES,
        f0_edges=edges.tolist(), response_points=[b["smallest"] for b in bins], subbands=subbands,
        curve_x=CURVE_X.tolist(), views=views, f0_bins=bins,
        f0_prior=f0_share(prior.sum(axis=0)).tolist(), f0_visible=f0_share(visible.sum(axis=0)).tolist(),
        f0_visible_se=standard_error([f0_share(v) for v in visible]).tolist(),
    )
    (out_dir / "cut-snr.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
