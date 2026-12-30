#!/bin/bash
# The core step and its data generation against the time draws per observation (bench_draws.py), on SRC's src (default: this checkout's):
#     sbatch --partition=gpu-highvram,gpu-preempt-highvram --account=pi_mehuber_umass_edu reports/benchmarks/step-time-memory/scripts/draws.sbatch

#SBATCH --job-name=canna-lisa-draws
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80g

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONPATH="${SRC:-$PWD}/src"
source slurm/gpu.sh
uv run --extra cuda --frozen python reports/benchmarks/step-time-memory/scripts/bench_draws.py ${SIZES:-XS B}
