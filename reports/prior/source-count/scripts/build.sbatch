#!/bin/bash -l
# The page, data/errors.json and the README's numbers from data/ (scripts/build_page.py), on CPU. Submit from the repo root:
#     sbatch -p cpu,cpu-preempt --account=pi_mehuber_umass_edu --qos=normal reports/prior/source-count/scripts/build.sbatch

#SBATCH --job-name=canna-lisa-prior-build
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G

set -euo pipefail
mkdir -p .slurm-logs
hostname; date; git rev-parse HEAD
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD/src" JAX_PLATFORMS=cpu
"${PYTHON:-.venv/bin/python}" reports/prior/source-count/scripts/build_page.py
