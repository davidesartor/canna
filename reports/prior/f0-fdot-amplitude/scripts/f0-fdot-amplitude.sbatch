#!/bin/bash -l
# LisaGB's (f0, fdot, A) prior drawn per subband on a GPU (scripts/draw_f0_fdot_amplitude.py), then the page rebuilt.
# Optional arguments: seconds for the stratified windows (default 390), output folder (default the report's data/;
# another one also gets the page, as for a smoke test). Submit from the repo root:
#     sbatch -p gpu,gpu-preempt --account=pi_mehuber_umass_edu --qos=normal --gres=gpu:1080_ti:1 reports/prior/f0-fdot-amplitude/scripts/f0-fdot-amplitude.sbatch [seconds] [folder]

#SBATCH --job-name=canna-lisa-prior-f0-fdot-amplitude
#SBATCH --output=.slurm-logs/%x-%j.out
#SBATCH --error=.slurm-logs/%x-%j.err
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
DIR=reports/prior/f0-fdot-amplitude
mkdir -p .slurm-logs "$DIR/data"
source slurm/gpu.sh
# a stray LISA_* variable would change the config
for v in ${!LISA_@}; do unset "$v"; done
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src"
PYTHON="${PYTHON:-.venv/bin/python}"
echo "python    : $(command -v "$PYTHON") $("$PYTHON" --version)"
"$PYTHON" "$DIR/scripts/draw_f0_fdot_amplitude.py" "${2:-$DIR/data}" "${1:-390}"
"$PYTHON" "$DIR/scripts/build_page.py" ${2:+"$2"}
