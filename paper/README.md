# Paper draft (ICML 2026 template)

`main.tex` inputs the main text from `sections/*.tex` (abstract, introduction, background, problem, subbands, method, experiments, conclusions) and the appendices from `appendix/*.tex`.

## Numbers and figures

Never type a number by hand. `scripts/numbers_<appendix>.py` writes `numbers/<appendix>.tex`,
one macro per number (`\ChartMcMedian`-style, prefixed by the appendix), all of which
`main.tex` inputs in its preamble, so the abstract and any appendix can use them; `scripts/fig_<name>.py` writes `figures/<name>.pdf`. The
scripts read only `reports/*/data` and the lisa configs (`canna.lisa.config.load`).

`scripts/make_figures.sh [--pdf] [script ...]` runs every script (or the named ones) and
recompiles `figures/src/architecture.tex` (xelatex, Inter from `fonts/`) when it changed. The
scripts import JAX, so run it in a CPU job, from the repo root:

```bash
sbatch --partition=cpu,cpu-preempt --account=pi_mehuber_umass_edu --qos=normal \
    paper/scripts/make_figures.sbatch
```

Commit a script together with the figures and numbers it changed.

The report data under `reports/prior` and `reports/diagnostics/forward-model` is gitignored because it regenerates
in minutes, so on a fresh clone run those CPU jobs first (from the repo root, `source slurm/unity.env`):

```bash
for script in reports/prior/*/scripts/*.sbatch; do
    sbatch $CANNA_SBATCH_CPU $script
done
sbatch $CANNA_SBATCH_CPU reports/diagnostics/forward-model/scripts/forward-model.sbatch  # reports/diagnostics/forward-model/data/forward-model.json
```

The other `reports/*/data` the scripts read (benchmarks, mcmc, strub-source, test-power) are
committed.

## Building

`figures/` and `numbers/` are committed, so `cd paper && latexmk` needs only TeX; `.latexmkrc`
puts `main.pdf` and every build product in `build/` (ignored).

## Layout

| path | what |
|---|---|
| `main.tex` | the template, packages and `\input`s |
| `macros.tex` | notation, units, acronyms |
| `sections/` | the main text |
| `appendix/` | the appendices |
| `scripts/` | `fig_*.py`, `numbers_*.py`, `style.py` (paths, palette, `save`, `save_numbers`), `make_figures.sh`/`.sbatch` |
| `numbers/`, `figures/` | generated; `figures/src/` holds the TikZ source |
| `references.bib` | checked against arXiv and INSPIRE-HEP; the 2026-11-09 survey (DINGO line, Korsakova group, AI for GW workshop) is in `notes/literature-2026-11-09/` |
| `scripts/import_runs.py` | collects the source-count runs (`outputs/runs/261103-*`) into `data/runs/source-count.json` (local); run from a checkout at cc93fb2 with its `src` on `PYTHONPATH` |
| `scripts/numbers_results.py`, `fig_results.py` | `appendix/results.tex` from `data/runs/source-count.json` |
| `scripts/draw_figure_data.py` | simulates what `fig_forward-model`, `fig_chart`, `fig_warp`, `fig_slots` and `fig_subbands` draw, into `data/figures/` (local); run it in a CPU job before them |
| `scripts/numbers_subbands.py`, `numbers_drawn.py` | the five subbands (`numbers/subbands.tex`) and the numbers of the drawn figures (`numbers/drawn.tex`) |
| `numbers/earlier-compute.tex`, `evaluation.tex`, `amortisation.tex`, `results.tex` | measured on the earlier configuration (`appendix/earlier.tex`); frozen, their scripts need the commit 2bdd0ff where they read its configs |
| `scripts/numbers_rates.py` | sources per window (`appendix/priors.tex`), from `reports/prior/source-count/data` |
| `icml2026.*`, `algorithm*.sty`, `fancyhdr.sty`, `siunitx*` | style files: ICML's, and siunitx 3.3.10 vendored |
