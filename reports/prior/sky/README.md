# Sky prior: the galactic mixture, its frames and its flow coordinates (2026-12-29, five subbands)

## Takeaways

Errors are standard errors over 32 independent blocks. Shares of the sky prior are good to ±0.012
points, shares of the inferred sources to ±0.05 points (single SNR ranks: ±0.10). Sources are ranked by SNR over the
instrument and the unresolved sources.

- **The prior traces the galactic plane, not a point.**
  - 95.40 / 95.28 / 95.12 / 95.14 / 95.14% of the inferred sources (subbands 1 to 5, ±0.03 or better)
    have |b| < 10°. All sources: 95.121%.
  - 80.25 / 78.97 / 77.63 / 77.59 / 77.56% (±0.03 or better) lie within 0.5 rad of the galactic
    centre. All sources: 77.576%.
  - The plane's density falls from 35.5 sr⁻¹ at the centre to 0.189 at l = 90° and 0.00595 at the
    anticentre (evaluated, not sampled). That is 9.6× the isotropic floor's 6.2e-4.
- **Each of the four parts does its own job.**
  - The weights are 25.15 / 15.59 / 58.48 / 0.78%, fitted to a 9M-source WD–WD catalogue. The
    drawn shares are 25.148 / 15.590 / 58.481 / 0.780% (±0.0014).
  - The bulge makes the central peak: 93.48% of it lies within 0.1 rad of the centre.
  - The thin disk (99.56% at |b| < 10°) and the thick disk (74.50%) make the band.
  - The isotropic floor carries 34.10% (±0.01) of b's second moment.
- **The frame changes the picture.**
  - Near-plane shares (|lat| < 10°) of the inferred sources, subbands 1 to 5: 54.75 / 53.60 / 52.46 /
    52.44 / 52.42% (±0.05) in the ecliptic frame and 9.01 / 9.04 / 9.02 / 9.01 / 9.04% (±0.03) in the
    equatorial frame, against 95.1–95.4% in the galactic frame.
  - The galactic plane is tilted 60.2° to the ecliptic and 62.9° to the equator.
  - The galactic centre sits at (λ, β) = (266.8°, −5.5°).
- **The frame matters to LISA through the ecliptic latitude β.**
  - β sets LISA's Doppler and antenna modulation. The SNR side of this is on
    [the f₀, ḟ, A page](../f0-fdot-amplitude/f0-fdot-amplitude.html).
  - The prior's median |β| is 9.30°, against 30° for an isotropic sky. 52.39% of sources have
    |β| < 10°, and the mean cos β is 0.931 (isotropic: 0.785).
  - Median |β| per part: bulge 5.53°, thin disk 12.89°, thick disk 21.76°, floor 30.01° (±0.01°).
- **Ranking by SNR shapes the sky in subbands 1 and 2.**
  - A source's SNR depends on its sky position, so where the slots are only the loudest of many, their
    sky is not the galaxy's.
  - Against all sources, subband 1's share within 0.5 rad is 2.7 points higher, subband 2's 1.4 and
    subband 3's 0.05. Subband 1 also has 2.4 points more sources within 10° of the ecliptic.
  - Its l and b are slightly anticorrelated: r = −0.032 (subband 1) and −0.017 (subband 2), ±0.001.
  - Subbands 3 to 5 match the galaxy within 0.1 points.
- **The draws match the density.**
  - This holds for the 1.66e9 draws of `sample_sky`, for each part and their sum: every share agrees
    with quadrature to 0.021 points.
  - χ²/dof of the marginals is 0.75–1.76, except the bulge's longitude in two frames (2.8 and 3.0 on
    5 and 6 dof, p ≈ 0.006 at worst, among 30 such tests).
  - The KS distance from the centre is below 1e-4, except 4.8e-4 for the floor (1.3e7 draws). The
    quadrature reference is itself only good to about 2e-4 in a share.
  - Every component integrates to 1 in the ecliptic and equatorial quadratures.
  - In the galactic frame the disks come out at 0.999987 (thick) and 0.999805 (thin). This is the
    midpoint rule's error on the Laplace cusp at b = 0, which predicts 0.9999873 and 0.9998046. It
    is not a bug.
- **The rotations are exact.**
  - `EQUATORIAL_TO_GALACTIC` is orthonormal: |MMᵀ − I| = 2.2e-16 and det = 1.
  - The round-trip error is ≤ 1.0e-15 rad.
  - The galactic centre is 0.022″ from Hipparcos. The galactic and ecliptic frames are 0.025″ and
    0.042″ from astropy.
  - The retired Gaussian proxy was centred 23.4° from the true centre.
- **l and b reach the flow whitened, and little mass sits near the l wrap.**
  - `GALACTIC_SCALE` = (0.53038, 0.10341) rad, the prior's own RMS, so over subbands 1 to 5 the flow
    sees std 0.928 / 0.962 / 0.999 / 1.000 / 1.001 (l, ±0.0012) and 0.974 / 0.985 / 0.999 / 0.998 /
    0.998 (b, ±0.0034).
  - Both are flat coordinates nothing clips.
  - l wraps at ±5.92 flow units. Only 0.048% of the mass lies within 0.1 rad of l = ±π, against
    3.18% for a uniform l.
  - l and b barely correlate with the other flow coordinates: in subbands 3 to 5 every |r| ≤ 0.0021,
    about its standard error.

## What the page shows

[sky.html](sky.html). The top bar picks the **frame** (galactic / ecliptic / equatorial) the
**part** (sum, bulge, thick disk, thin disk, isotropic floor) and the **subband** whose inferred sources are shown.

- **Tiles:** the near-plane share in each frame, the share within 0.5 rad of the centre, the flow std of l and b,
  the mass near the l wrap and the frame round-trip error.
- **Cards:**
  1. **Where on the sky does the prior put sources?** A Mollweide map of the chosen part's density
     in the chosen frame, on a log colour scale whose ramp bottoms out at the floor. It overlays the
     galactic plane, the ecliptic and the equator, and marks the galactic centre (plus, in
     equatorial, the old proxy's centre). Hovering shows each part's share of the density.
  2. **What does each part of the mixture contribute?** Weights, scales, drawn shares and each
     part's near-plane share per frame.
  3. **Do the draws match the density in every frame?** Latitude and longitude marginals against
     the quadrature, plus a χ²/dof table for every frame, part and coordinate. A source seg picks
     the sky draws (per part) or the subband's inferred sources.
  4. **How far from the galactic centre do sources sit?** The cumulative share within r of the
     centre per part, drawn against quadrature, with KS distances.
  5. **Why does the frame matter to LISA?** The |β| histogram against an isotropic sky, the tilts,
     the centre in ecliptic coordinates, and a link to the f₀, ḟ, A page.
  6. **Are the frame rotations and the mixture exact?** Orthonormality, round trips, Hipparcos and
     astropy checks; each component's integral per frame, with the cusp predictions.
  7. **What do l and b look like in the flow's coordinates?** The flow-unit marginals against the
     l wrap lines; per-part std and variance share; the mass near the
     wrap; stds by SNR rank; the correlations of l and b with the other flow coordinates.
  8. **What this means**: the takeaways, short.

The state lives in the URL hash, e.g. `#frame=ecliptic&part=thin&src=sky` (also `band=band3`,
carried to the sibling prior pages).

## Method

[`draw_sky.py`](scripts/draw_sky.py), run by [`sky.sbatch`](scripts/sky.sbatch) on a GTX 1080 Ti:
job 4127366 with `src/` at `7529aa6`, 9 min.

- **Draws and parts:** 1.66e9 draws of `physics.sample_sky` (35 s), counted on the device. Each
  draw's part is recovered from its key with the same split and choice that `sample_sky` makes
  (`component_of`), so the per-part histograms come from the real sampler.
- **Densities:** `sky_log_density` and its per-component terms, evaluated on a 480 × 240 map and a
  2880 × 1440 quadrature grid in each frame. The marginals and near-plane shares are integrated from
  that grid; the from-centre CDFs from a polar grid about the galactic centre.
- **Frames:** from `EQUATORIAL_TO_GALACTIC` and the J2000 obliquity. They are checked against
  Hipparcos' pole and centre, and against astropy (`Galactic`, `BarycentricMeanEcliptic`) on
  100,000 draws.
- **Inferred sources:** `sample_window` → `sample_scene` (the loudest S) → `physical_to_flow`, 55 s
  per subband: 2.49M / 305k / 83k / 92k / 284k windows, centred by the broken power law
  `WINDOW_F0` (peak at 3.2 mHz, e-folds 0.15 and 0.3 in ln f) cut to the subband and its overlap ramps. They give the flow-unit l and b, their stds
  by SNR rank and the correlations.
- **Errors:** standard error over 32 blocks of draws or windows; the quadrature's is how far a share
  moves on a grid of half the resolution.
- **Bulge clipping:** the untruncated bulge candidates are re-drawn (`bulge_candidate`) to count
  clips at |sin b| > 1 and |l| > π.

[`build_page.py`](scripts/build_page.py) uses only the standard library. It computes the χ²/dof
(over bins expecting ≥ 5 draws, dof = bins − 1), the KS distances, the cusp predictions and the old
proxy's offset, and it prints every number above with its standard error.

The mixture's catalogue fit itself cannot be redone here: the catalogue is not in the repo.

## How to rebuild

The page runs on a login node:

    uv run --frozen python reports/prior/sky/scripts/build_page.py

To redraw (JAX on a GPU, 9 min), submit from the repo root (append `smoke` for a short run into
`data/smoke/`):

    sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/prior/sky/scripts/sky.sbatch

## Data

`data/sky.json`, from job 4127366:

- **`sky`:** frames (`lon0`, `centre`, `integral`, base64 `map`, per-component integrals and
  near-plane shares), `components` (names, weights, scales, catalogue size), `galactic_scale`,
  `quadrature`.
- **`sky_draws`:** per frame and part, the marginals with quadrature reference counts, the
  near-plane shares, and the from-centre CDFs.
- **`checks`:** the rotation and mixture checks.
- **`lisa`:** tilts, the centre in (λ, β), and the |β| statistics per part.
- **`chart`:** `GALACTIC_SCALE`, the wrap, and per-part flow stds and variance shares; `near_wrap`, `plane_density`, `clip`.
- **`bands.{band1..band5}`:** `sky` (`marginals`, `abs_lat_below_10deg`, `within_rad_of_centre`),
  `flow` (l and b), `slots` (per SNR rank), `corr_l`, `corr_b` and `se` (standard errors of the above).
- **`blocks`, `sky_se`, `quadrature_error`:** the error block count, the sky draws' standard errors
  and the quadrature shares' half-grid change.

The `prior.json` key names are kept for everything carried over from the old sky page.
