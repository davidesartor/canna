#!/bin/bash -l
# RoPE positions, periods, kernel, bf16 noise and Fisher f0 widths per band (frequency_rope.py beside this file), then the page
# (build_page.py). Writes reports/architecture/frequency-rope/data/rope.json; `--smoke` writes a small
# data/smoke/rope.json instead; `--seconds S` sets the sampling time per subband. Runs the working-tree src
# on a 1080 Ti. From the repo root:
#     sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/architecture/frequency-rope/scripts/frequency_rope.sbatch [--smoke]

#SBATCH --job-name=canna-frequency-rope
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
HERE=reports/architecture/frequency-rope
mkdir -p .slurm-logs "$HERE/data"
unset $(compgen -e LISA_) || true
source slurm/gpu.sh
export XLA_FLAGS="${XLA_FLAGS} --xla_gpu_autotune_level=0"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src"
PYTHON="${PYTHON:-.venv/bin/python}"
echo "python    : $(command -v "$PYTHON") $("$PYTHON" --version)"
echo "commit    : $(git rev-parse HEAD)"
"$PYTHON" "$HERE/scripts/frequency_rope.py" "$@"
[[ " $* " == *" --smoke "* ]] || "$PYTHON" "$HERE/scripts/build_page.py"
echo "done      : $(date)"
