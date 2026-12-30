#!/bin/bash -l
# As many drawn Galaxies as 4 cores fit in 8 minutes per array task, split into resolved and unresolved sources (scripts/fixed_point.py). Submit from the repo root:
#     sbatch --partition=cpu,cpu-preempt --account=pi_mehuber_umass_edu --qos=normal reports/prior/source-count/scripts/fixed_point.sbatch

#SBATCH --job-name=canna-lisa-prior-split
#SBATCH --output=.slurm-logs/%x-%A_%a.out
#SBATCH --error=.slurm-logs/%x-%A_%a.err
#SBATCH --array=0-3
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
mkdir -p .slurm-logs
hostname; date
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD/src" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
PYTHON="${PYTHON:-.venv/bin/python}"
git rev-parse HEAD
"$PYTHON" --version
"$PYTHON" reports/prior/source-count/scripts/fixed_point.py "${SLURM_ARRAY_TASK_ID:-0}" "$@"
