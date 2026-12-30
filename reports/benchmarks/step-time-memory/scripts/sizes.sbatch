#!/bin/bash
# Every subband x size LISA training step at one batch, as the trainer runs it (gpu.sh's
# environment, one process per config so each peak is its own): bench_micro.py beside this file.
# Records go to data/<tag>.jsonl.
# Submit from the repo root after `source slurm/<cluster>.env` (unity or trex):
#     sbatch $CANNA_SBATCH_GPU --gres=gpu:a100:1 --export=ALL,LISA_BF16=backbone reports/benchmarks/step-time-memory/scripts/sizes.sbatch a100-subbands-b64
#     BANDS=band1 SIZES=XS sbatch ... sizes.sbatch smoke --steps 5     # smoke test
# BATCH (observations, default 64, the trainer's) and BENCH_SRC (a frozen copy of src/, default src) are read
# from the environment; flags after the tag go to bench_micro.py (default --steps 20).

#SBATCH --job-name=canna-lisa-sizes
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p .slurm-logs reports/benchmarks/step-time-memory/data
source slurm/gpu.sh
export PYTHONPATH="$PWD/${BENCH_SRC:-src}"
TAG="$1"
shift
(($#)) || set -- --steps 20
echo "src       : ${PYTHONPATH}"
echo "sweep     : bands ${BANDS:-band1 band2 band3 band4 band5}, sizes ${SIZES:-XS S B L XL}, batch ${BATCH:-64}, $*"

for band in ${BANDS:-band1 band2 band3 band4 band5}; do
    for size in ${SIZES:-XS S B L XL}; do
        srun uv run --extra cuda --frozen python \
            reports/benchmarks/step-time-memory/scripts/bench_micro.py \
            "reports/benchmarks/step-time-memory/data/$TAG.jsonl" "$band-$size" \
            --batch "${BATCH:-64}" "$@" || echo "$band-$size: failed"
    done
done
