#!/bin/bash
# Evaluate a LISA run on the commit it trained at; LISA_<FIELD>=value pairs are exported (eval fields only):
#     sbatch $CANNA_SBATCH_GPU slurm/lisa-post.sbatch <run> [LISA_WEIGHTS=best ...]
# It reads the latest checkpoint, which a live training job can replace mid-read: if the restore fails, resubmit.

#SBATCH --job-name=canna-lisa-post
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1

set -euo pipefail
export LISA_RUN="$1"
shift
if (($#)); then export "$@"; fi
source slurm/run-src.sh
source slurm/gpu.sh
srun uv run --extra cuda --frozen python -m canna.lisa.eval
