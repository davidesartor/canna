#!/bin/bash -l
# The forward model's checks on a 1080 Ti (reports/diagnostics/forward-model/scripts/forward_model.py): jaxgb's TDI X
# against Babak et al.'s, the sky-averaged sensitivity's slope, and 10^6 pure-noise windows; scripts/build_forward_model.py then rebuilds the page.
# The record goes to reports/diagnostics/forward-model/data/forward-model.json. Submit from the repo root;
# a first argument `smoke` cuts the counts:
#     sbatch --partition=gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/diagnostics/forward-model/scripts/forward-model.sbatch

#SBATCH --job-name=canna-forward-model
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
.venv/bin/python "$DIR/scripts/forward_model.py" "$OUT" "${1:-}"
echo "done      : $(date)"
