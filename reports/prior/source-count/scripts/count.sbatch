#!/bin/bash -l
# Per prior source its snr at A = 1 against a 4096-point jaxgb reference, on a 1080 Ti (scripts/draw_count.py).
# The record goes to reports/prior/source-count/data/ (OUT overrides); scripts/build_page.py then rebuilds the page.
# An optional argument sets the budget of the draw in seconds (default 420; a smoke test takes 20). Submit from the repo root:
#     sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/prior/source-count/scripts/count.sbatch [budget]

#SBATCH --job-name=canna-lisa-prior-source-count
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
DIR=reports/prior/source-count
mkdir -p .slurm-logs "$DIR/data"
OUT="${OUT:-$DIR/data}"
source slurm/gpu.sh
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src"
PYTHON="${PYTHON:-.venv/bin/python}"
echo "commit    : $(git rev-parse HEAD)"
echo "python    : $(command -v "$PYTHON") $("$PYTHON" --version)"
"$PYTHON" "$DIR/scripts/draw_count.py" "$OUT" "$@"
