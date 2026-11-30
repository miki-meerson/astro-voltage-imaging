#!/bin/bash
#SBATCH -J ONEPTRACES
#SBATCH -N 1
#SBATCH -c 2
#SBATCH -t 0-01:00:00
#SBATCH --mem=32G

# Usage: sbatch --chdir=<repo>/cluster-code run_onep_roi_traces.sh <experiment folder> <run folder> <ROI run folder>
# The mean of the whole corrected movie of a 1P experiment over each ROI (tools/onep_roi_traces.py, run as a module from the repo root).

. ${HOME}/.bashrc
. ${HOME}/miniconda3/bin/activate caiman

REPO="$(cd "$PWD/.." && pwd)"  # the job starts in --chdir (= cluster-code)
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
python -u -m tools.onep_roi_traces --source-dir "$1" --output "$2" --roi-run "$3"
