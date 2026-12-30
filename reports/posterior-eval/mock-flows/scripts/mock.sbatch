#!/bin/bash
# Mock flows of one subband (mock_eval.py beside this file), then the page (build_page.py).
# Writes reports/posterior-eval/mock-flows/data/band<b>/<mock>/; CPU only, on the working tree's src/.
# From the repo root, after `source slurm/unity.env`:
#     sbatch $CANNA_SBATCH_CPU reports/posterior-eval/mock-flows/scripts/mock.sbatch <1-5> [--mocks a,b] [--n-validation N]

#SBATCH --job-name=canna-lisa-mocks
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G

set -euo pipefail
HERE=reports/posterior-eval/mock-flows
mkdir -p .slurm-logs
unset $(compgen -e LISA_) || true
export JAX_PLATFORMS=cpu
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1
echo "host      : $(hostname)"
echo "job       : ${SLURM_JOB_ID:-none}"
echo "date      : $(date)"
"${PYTHON:-.venv/bin/python}" "$HERE/scripts/mock_eval.py" "$@"
"${PYTHON:-.venv/bin/python}" "$HERE/scripts/build_page.py"
echo "date      : $(date)"
