#!/bin/bash
#SBATCH -J ONEPSTA
#SBATCH -N 1
#SBATCH -c 4
#SBATCH -t 0-02:00:00
#SBATCH --mem=64G

# Usage: sbatch --chdir=<repo>/cluster-code run_onep_sta.sh <experiment folder> <run folder> <pre seconds> <bin ms> <smooth px> <background percent> <detrend order> <window end seconds or auto>
# The stim-triggered average of a 1P experiment, with and without the background regressed out (tools/onep_sta.py, run as a module from the repo root).

. ${HOME}/.bashrc
. ${HOME}/miniconda3/bin/activate caiman

REPO="$(cd "$PWD/.." && pwd)"  # the job starts in --chdir (= cluster-code)
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
python -u -m tools.onep_sta --source-dir "$1" --output "$2" --pre-seconds "$3" --bin-ms "$4" --smooth-px "$5" --background-percent "$6" --detrend-order "$7" --end-seconds "${8:-auto}"
