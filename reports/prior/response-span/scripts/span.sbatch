#!/bin/bash -l
# The snr² each prior source loses outside R response bins, against a 4096-point jaxgb reference, on a 1080 Ti (scripts/draw_span.py, cut_snr.py).
# The record goes to reports/prior/response-span/data/; scripts/build_page.py then rebuilds the page.
# Optional arguments: stream seconds, stored sources, check sources, output folder, control seconds
# (defaults 300 131072 16384 data 60; a smoke test: 20 1024 256 data/smoke 5). Submit from the repo root:
#     sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/prior/response-span/scripts/span.sbatch

#SBATCH --job-name=canna-lisa-prior-response-span
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
DIR=reports/prior/response-span
mkdir -p .slurm-logs "$DIR/data"
export PYTHONUNBUFFERED=1
source slurm/gpu.sh
export JAX_DEFAULT_MATMUL_PRECISION=highest
# a stray LISA_* variable would change the config
for v in ${!LISA_@}; do unset "$v"; done
export PYTHONPATH="$PWD/src"
PYTHON="${PYTHON:-.venv/bin/python}"
echo "commit    : $(git rev-parse HEAD)"
echo "python    : $(command -v "$PYTHON") $("$PYTHON" --version)"
OUT="$DIR/${4:-data}"
"$PYTHON" "$DIR/scripts/draw_span.py" "$OUT" "${1:-300}" "${2:-131072}" "${3:-16384}" "${5:-60}"
"$PYTHON" "$DIR/scripts/cut_snr.py" "$OUT"
# the page of a test folder stays in that folder
if [[ "$OUT" == "$DIR/data" ]]; then
    "$PYTHON" "$DIR/scripts/build_page.py"
else
    "$PYTHON" "$DIR/scripts/build_page.py" "$OUT"
fi
