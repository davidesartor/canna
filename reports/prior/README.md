# The LisaGB prior: what each window asks the flow to cover (2026-12-27, five subbands)

A training window sits in one of five subbands and holds a realistic galaxy. The flow infers its loudest
S sources, sorted by falling SNR:

| subband | f₀ [mHz] | R [bins] | window, 2R [bins] | S |
|---|---|---|---|---|
| 1 | 0.1–0.76 | 16 | 32 | 8 |
| 2 | 0.76–1.6 | 32 | 64 | 32 |
| 3 | 1.6–3.1 | 64 | 128 | 64 |
| 4 | 3.1–7.5 | 128 | 256 | 32 |
| 5 | 7.5–16 | 256 | 512 | 8 |

## Subreports

Each is a self-contained folder with its own page, README, data and scripts.

- [**f₀, ḟ, A**](f0-fdot-amplitude/README.md) ([page](f0-fdot-amplitude/f0-fdot-amplitude.html)): the Gaussian
  fitted to a white-dwarf catalogue, and the inferred sources against it.
  - 0.0061 / 20.8 / 45.1 / 16.2 / 1.5% of the slots reach SNR 7, by subband. The rest take faint sources.
  - Picking the loudest of many raises A and ḟ above the galaxy's, and picks poles of ι, in the lower subbands.
- [**sky**](sky/README.md) ([page](sky/sky.html)): the galactic mixture, its frames and the (l, b) flow
  coordinates.
  - The prior traces the galactic plane: 95.0–95.5% of the inferred sources have |b| < 10°.
  - Ranking by SNR distorts the sky in subbands 1 and 2, slightly in 3, and not in 4 and 5.
- [**polarization**](polarization/README.md) ([page](polarization/polarization.html)): the orientation angles,
  the z± chart and the phase reference.
  - The angles are singular at the poles of ι; z± are not.
  - Taking the phase at mid-observation removes most of its correlation with f₀.
- [**response span**](response-span/README.md) ([page](response-span/response-span.html)): how much SNR² each R
  loses, over the sources the data can see.
  - Each subband's R loses at most 1.1% for 99% of its visible sources, except subband 1 (5.2%).
  - Half of each R would lose 17–41%.
- [**source count**](source-count/README.md) ([page](source-count/source-count.html)): how many visible sources a
  window holds, as a function of its length and its centre.
  - The peak is near 1.7 mHz, at 41 per window on average.
  - The slots cover 62,495 of the 62,497 visible sources.
- [**SNR distribution**](snr-distribution/README.md) ([page](snr-distribution/snr-distribution.html)): the SNRs of
  the sources in a window, with sliders for its centre and width.
  - The centre sets the shape: the median SNR is 1.3 at 1 mHz, 19 at 3.4 mHz and 43 at 10 mHz.
  - The width sets the number of sources and barely moves the shape.

## Data

Each subreport writes `<name>/data/` (gitignored, minutes on CPU) with its own sbatch script. The three parameter
reports draw 8192 windows per subband from `jr.split(jr.key(0), 8192)`, so their windows are the same draws, and
the [viewers](../diagnostics/window-viewer/README.md) show the first 32 of them. Response span draws 65,536 single
sources with f₀ log-uniform, weighted back to the catalogue.
