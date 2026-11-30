#!/bin/bash
#SBATCH -J MC
#SBATCH -N 1
#SBATCH -c 16
#SBATCH -t 0-08:00:00
#SBATCH --mem=96G

# Usage: sbatch --chdir=<repo>/cluster-code --output=<log> run_suite2p_motion_correction.sh <experiment folder> [options of suite2p_motion_correction.py, e.g. --max-reg-shift 0.2 or --rigid]
# The motion-correction step of a 2P experiment with Suite2p's registration instead of CaImAn (see suite2p_motion_correction.py): the same files as the CaImAn step, the same last line.

. ${HOME}/.bashrc
. ${HOME}/miniconda3/bin/activate suite2p

REPO="$(cd "$PWD/.." && pwd)"  # the job starts in --chdir (= cluster-code)
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
python -u suite2p_motion_correction.py --source-dir "$@"
