#!/bin/bash -l
# The waveform check: as many Galaxies as fit in 9 minutes, on a 1080 Ti or on CPU (scripts/resolve_galaxy.py).
# Optional arguments: budget in seconds, first seed, number of sources (default the whole Galaxy; a smoke test takes 300000),
# smoothing of the confusion noise in responses. An array task starts at seed 100 x its index; OUT overrides data/. Submit from the repo root:
#     sbatch --partition=gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/prior/source-count/scripts/resolve.sbatch [budget] [seed] [sources] [smoothing]

#SBATCH --job-name=canna-lisa-prior-resolve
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
source slurm/gpu.sh
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src"
PYTHON="${PYTHON:-.venv/bin/python}"
echo "python    : $(command -v "$PYTHON") $("$PYTHON" --version)"
echo "commit    : $(git rev-parse HEAD)"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then set -- "${1:-480}" "$((100 * SLURM_ARRAY_TASK_ID))"; fi
"$PYTHON" "$DIR/scripts/resolve_galaxy.py" "${OUT:-$DIR/data}" "$@"
