#!/bin/bash
#SBATCH -J MOTREG
#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 0-12:00:00
#SBATCH --mem=64G

# Usage: sbatch --chdir=<repo>/cluster-code run_motion_regression.sh <experiment source folder> <motion regression run folder>
# Motion regression control (tools/motion_regression.py, run as a module from the repo root): every pixel of the astro movie is fitted on the motion traces; two variants.

. ${HOME}/.bashrc
. ${HOME}/miniconda3/bin/activate caiman

REPO="$(cd "$PWD/.." && pwd)"  # the job starts in --chdir (= cluster-code)
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
python -u -m tools.motion_regression --source-dir "$1" --output "$2"
