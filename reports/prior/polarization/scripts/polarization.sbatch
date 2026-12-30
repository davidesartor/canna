#!/bin/bash -l
# The orientation prior and the helicity chart per band on a 1080 Ti (scripts/draw_polarization.py):
# angles, z±, round trips, the four-fold degeneracy, the mid-observation phase check and the
# Fisher matrix near the poles. The record goes to data/polarization.json; scripts/build_page.py
# then rebuilds the page. Arguments [windows seconds] make a smoke test into data/smoke/.
# Submit from the repo root:
#     sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/prior/polarization/scripts/polarization.sbatch [windows seconds]

#SBATCH --job-name=canna-lisa-polarization
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
DIR=reports/prior/polarization
mkdir -p .slurm-logs "$DIR/data/smoke"
source slurm/gpu.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
# a stray LISA_* variable would change the config
for v in ${!LISA_@}; do unset "$v"; done
export PYTHONPATH="$PWD/src"
PYTHON="${PYTHON:-.venv/bin/python}"
echo "python    : $(command -v "$PYTHON") $("$PYTHON" --version)"
echo "commit    : $(git rev-parse --short HEAD) $(git status --short src | wc -l) dirty src files"
OUT="$DIR/data/polarization.json"
[ $# -gt 0 ] && OUT="$DIR/data/smoke/polarization.json"
"$PYTHON" "$DIR/scripts/draw_polarization.py" "$OUT" "$@"
if [ $# -gt 0 ]; then
    "$PYTHON" "$DIR/scripts/build_page.py" "$OUT"
else
    "$PYTHON" "$DIR/scripts/build_page.py"
fi
