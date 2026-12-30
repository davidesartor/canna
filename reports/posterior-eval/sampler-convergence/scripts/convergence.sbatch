#!/bin/bash
# Posterior widths against the ODE integrator (convergence_probe.py beside this file), then the page
# (build_page.py). The record goes to reports/posterior-eval/sampler-convergence/data/<run>-band<b>.json; it runs on
# the working tree's src (the model code is the run's commit's) with the run's eval settings (stray LISA_* cleared).
# Words after the run go to the probe (--band, required, --draws, --steps, --schedules, --euler). From the repo root, after
# `source slurm/<cluster>.env`; a B run wants a GPU for the full grid (~1.5k network calls per draw):
#     sbatch $CANNA_SBATCH_GPU --gres=gpu:1 reports/posterior-eval/sampler-convergence/scripts/convergence.sbatch <run> --band <b>
#     sbatch $CANNA_SBATCH_CPU reports/posterior-eval/sampler-convergence/scripts/convergence.sbatch <run> --band <b> --draws 32 --steps 4,8,16,32,64,128

#SBATCH --job-name=canna-lisa-sampler-convergence
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail
HERE=reports/posterior-eval/sampler-convergence
mkdir -p .slurm-logs "$HERE/data"
unset $(compgen -e LISA_) || true
export LISA_RUN="$1"
shift
export PYTHONPATH="$PWD/src"
export LISA_BF16="$(sed -n 's/^bf16: *//p' "outputs/runs/$LISA_RUN/config.yaml" | tr -d "'\"")"
PYTHON="${PYTHON:-.venv/bin/python}"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    source slurm/gpu.sh
else
    export JAX_PLATFORMS=cpu
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
fi
echo "host      : $(hostname)"
echo "job       : ${SLURM_JOB_ID:-none}"
echo "date      : $(date)"
"$PYTHON" --version
"$PYTHON" -u "$HERE/scripts/convergence_probe.py" "$@"
"$PYTHON" "$HERE/scripts/build_page.py"
