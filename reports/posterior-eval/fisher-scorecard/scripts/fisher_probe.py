"""Read each setting's scorecard.npz and draws.npz into data/<setting>.json: f0 width, pulls, coverage, flow-over-Fisher widths."""

import argparse
import json
from pathlib import Path

import numpy as np

from canna.lisa.samples import load as load_samples
from canna.lisa.samples import robust_width

REPORT = Path(__file__).parents[1]
ROOT = Path(__file__).parents[3].parent
MOCKS = REPORT.parent / "mock-flows" / "data"
SNR_BANDS = [(0, 15), (15, 40), (40, 100), (100, np.inf)]
PARAMS = ["f0", "fdot", "A", "lon", "lat", "psi", "iota", "phi0"]
PERIOD = {"lon": 2 * np.pi, "psi": 2 * np.pi, "phi0": 2 * np.pi}
FOUND_BINS = 1.0
# a mock keeps every k-th window, about this many sources: the page holds all of them
MOCK_SOURCES = 1024


def setting_of(path: Path) -> tuple[str, str, dict]:
    """Setting key, group and metadata from an eval dir (a real run's or a mock's)."""
    if MOCKS in path.parents:
        folder, mock = path.relative_to(MOCKS).parts
        band = int(folder.removeprefix("band"))
        return f"mock-band{band}-{mock}", "mock", dict(band=band, mock=mock)
    tag, run = path.parent.name, path.parents[2].name
    band = int(path.name.removeprefix("band"))
    return f"{run}-{tag}-band{band}", "run", dict(run=run, tag=tag, band=band)


def wrapped(x: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Draws [N, S, 8] minus truth [S, 8] with the angle coordinates wrapped to (-period/2, period/2]."""
    out = x - truth[None]
    for k, name in enumerate(PARAMS):
        if name in PERIOD:
            out[..., k] = (out[..., k] + PERIOD[name] / 2) % PERIOD[name] - PERIOD[name] / 2
    return out


def band_table(rows: dict) -> list[dict]:
    """Per SNR band: count, found fraction, width over Fisher, offset over width, coverage, mean rank."""
    out = []
    for lo, hi in SNR_BANDS:
        m = (rows["snr"] >= lo) & (rows["snr"] < hi)
        if not m.any():
            continue
        ok = m & (rows["width"] > 0)
        out.append(
            dict(
                lo=lo,
                hi=None if np.isinf(hi) else hi,
                n=int(m.sum()),
                found=float((rows["width"][m] < FOUND_BINS).mean()),
                ratio=float(np.median(rows["width"][ok] / rows["ideal"][ok])),
                pull=float(np.median(np.abs(rows["offset"][ok]) / rows["width"][ok])),
                in68=float(rows["in68"][m].mean()),
                in95=float(rows["in95"][m].mean()),
                rank=float(rows["rank"][m].mean()),
            )
        )
    return out


def width_ratios(d: dict) -> np.ndarray:
    """Flow width over Fisher width per window, source and parameter [J, S, 8]."""
    width = lambda draws: np.stack([robust_width(wrapped(m, t), 0) for m, t in zip(draws, d["truth"])])
    return width(d["draws"]) / width(d["fisher"])


def medians(ratio: np.ndarray, snr: np.ndarray) -> dict:
    """Each parameter's median ratio below SNR 100, from 100 up, and over all sources."""
    loud = snr >= 100
    median = lambda v: float(np.median(v)) if len(v) else None
    return {
        name: dict(low=median(ratio[~loud, k]), loud=median(ratio[loud, k]), all=median(ratio[..., k].ravel()))
        for k, name in enumerate(PARAMS)
    }


def probe(eval_dir: Path) -> None:
    eval_dir = eval_dir.resolve()
    key, group, meta = setting_of(eval_dir)
    d = load_samples(eval_dir / "draws.npz")
    with np.load(eval_dir / "scorecard.npz") as raw:
        card = {k.removeprefix("card_"): raw[k] for k in raw.files if k.startswith("card_")}
        epoch, ode_steps, t_obs = int(raw["epoch"]), int(raw["ode_steps"]), float(raw["t_obs"])
    # the full Fisher width, also for runs whose own scorecard still held the monochromatic bound
    card["ideal"] = robust_width(d["fisher"][..., 0] * t_obs, 1).ravel()
    windows, n_sources = d["source_snr"].shape
    stride = max(1, windows * n_sources // MOCK_SOURCES) if group == "mock" else 1
    kept = card["injection"] % stride == 0
    rows = {k: v[kept] for k, v in card.items()}
    ratio, snr = width_ratios({k: d[k][::stride] for k in ("draws", "fisher", "truth")}), d["source_snr"][::stride]
    digits = lambda v: float(f"{v:.3g}")
    record = dict(
        setting=key,
        group=group,
        **meta,
        epoch=epoch,
        ode_steps=ode_steps,
        n_sources=n_sources,
        n_windows=len(snr),
        source=str(eval_dir.relative_to(ROOT)) if ROOT in eval_dir.parents else str(eval_dir),
        rows={k: [digits(v) for v in rows[k]] for k in ["snr", "width", "ideal", "offset", "rank"]}
        | {k: [int(v) for v in rows[k]] for k in ["in68", "in95", "injection"]},
        bands=band_table(rows),
        fisher=dict(
            snr=[[digits(v) for v in window] for window in snr],
            ratio=[[[digits(v) for v in source] for source in window] for window in ratio],
            median_ratio=medians(ratio, snr),
        ),
    )
    path = REPORT / "data" / f"{key}.json"
    path.write_text(json.dumps(record, separators=(",", ":")))
    print(f"{key}: {len(rows['snr'])} sources -> {path}")
    for r in record["bands"]:
        hi = "inf" if r["hi"] is None else r["hi"]
        print(
            f"  snr {r['lo']}-{hi}: n={r['n']} found={r['found']:.2f} width/Fisher={r['ratio']:.3g}"
            f" |pull|={r['pull']:.2f} in68={r['in68']:.2f} in95={r['in95']:.2f}"
        )
    print("  flow/Fisher median:", {k: digits(v["all"]) for k, v in record["fisher"]["median_ratio"].items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("eval_dirs", nargs="*", type=Path, help="eval dirs; default: every mock")
    args = parser.parse_args()
    dirs = args.eval_dirs or sorted(MOCKS.glob("band*/*"))
    (REPORT / "data").mkdir(exist_ok=True)
    for eval_dir in dirs:
        probe(eval_dir)


if __name__ == "__main__":
    main()
