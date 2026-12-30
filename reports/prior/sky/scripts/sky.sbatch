#!/bin/bash -l
# The sky page's draws on a 1080 Ti (~9 min). Submit from the repo root:
#   sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/prior/sky/scripts/sky.sbatch
# Smoke test into data/smoke/: append `smoke`
#SBATCH --job-name=canna-prior-sky
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail
DIR=reports/prior/sky
mkdir -p .slurm-logs "$DIR/data/smoke"
source slurm/gpu.sh
export PYTHONUNBUFFERED=1
for v in ${!LISA_@}; do unset "$v"; done
export PYTHONPATH="$PWD/src"
PYTHON="${PYTHON:-.venv/bin/python}"
OUT="$DIR/data/sky.json"
if [[ "${1:-}" == smoke ]]; then
    OUT="$DIR/data/smoke/sky.json"
    export SKY_DRAW_SECONDS=10 SKY_BAND_SECONDS=8
fi
echo "commit    : $(git rev-parse HEAD) ($(git status --porcelain -- src | wc -l) src files changed)"
echo "python    : $(command -v "$PYTHON") $("$PYTHON" --version)"
"$PYTHON" "$DIR/scripts/draw_sky.py" "$OUT"
