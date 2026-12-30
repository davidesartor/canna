#!/bin/bash
# Step time against the batch for every size (bench_batch.py), one size a task, on SRC's src (default: this checkout's):
#     sbatch --partition=gpu-highvram,gpu-preempt-highvram --account=pi_mehuber_umass_edu reports/benchmarks/step-time-memory/scripts/batch.sbatch

#SBATCH --job-name=canna-lisa-batch
#SBATCH --output=.slurm-logs/%x-%A_%a.out
#SBATCH --error=.slurm-logs/%x-%A_%a.err
#SBATCH --array=0-4
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80g

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONPATH="${SRC:-$PWD}/src"
source slurm/gpu.sh
RUNS=("XS 1024 32768" "S 1024 32768" "B 512 8192" "L 256 8192" "XL 256 4096")
uv run --extra cuda --frozen python reports/benchmarks/step-time-memory/scripts/bench_batch.py ${RUNS[$SLURM_ARRAY_TASK_ID]}
