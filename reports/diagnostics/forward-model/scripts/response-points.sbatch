#!/bin/bash -l
# Each subband's response_points against a 16384-point jaxgb reference (reports/diagnostics/forward-model/scripts/response_points.py).
# The record goes to reports/diagnostics/forward-model/data/response-points.{json,npz}. Submit from the repo root;
# a first argument `smoke` cuts the counts:
#     sbatch --partition=gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/diagnostics/forward-model/scripts/response-points.sbatch

#SBATCH --job-name=canna-response-points
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
DIR=reports/diagnostics/forward-model
# a smoke test keeps out of the record
OUT="$DIR/data${1:+/smoke}"
mkdir -p .slurm-logs "$OUT"
source slurm/gpu.sh
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export PYTHONPATH="$PWD/src"
# a stray LISA_* variable would change the config
for v in ${!LISA_@}; do unset "$v"; done
echo "commit    : $(git rev-parse HEAD)"
.venv/bin/python "$DIR/scripts/response_points.py" "$OUT" "${1:-}"
echo "done      : $(date)"
