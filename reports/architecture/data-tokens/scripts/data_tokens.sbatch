#!/bin/bash -l
# Token layout and source spans per band (data_tokens.py beside this file) on a 1080 Ti, then the page
# (build_page.py). Writes reports/architecture/data-tokens/data/tokens.json; `--smoke` writes
# data/smoke/tokens.json and its page instead. Runs the working-tree src. From the repo root:
#     sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/architecture/data-tokens/scripts/data_tokens.sbatch [--smoke | --budget seconds]

#SBATCH --job-name=canna-data-tokens
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=00:25:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail
HERE=reports/architecture/data-tokens
mkdir -p .slurm-logs "$HERE/data"
unset $(compgen -e LISA_) || true
source slurm/gpu.sh
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src"
echo "commit    : $(git rev-parse --short HEAD), $(git status --short src | wc -l) dirty src files"
.venv/bin/python "$HERE/scripts/data_tokens.py" "$@"
NAME=tokens.json
[[ "${1:-}" != "--smoke" ]] || NAME=smoke/tokens.json
.venv/bin/python "$HERE/scripts/build_page.py" "$NAME"
echo "done      : $(date)"
