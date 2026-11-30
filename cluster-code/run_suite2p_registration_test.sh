#!/bin/bash
#SBATCH -J S2PREG
#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 0-03:00:00
#SBATCH --mem=64G

# Usage: sbatch --chdir=<repo>/cluster-code run_suite2p_registration_test.sh <experiment folder> <output folder> [more options of suite2p_registration_test.py, e.g. --n-frames 3000]
# A test of Suite2p's registration against the CaImAn motion correction of the app, on a block of frames of one 2P experiment (see suite2p_registration_test.py). Nothing of the app is changed.

. ${HOME}/.bashrc
. ${HOME}/miniconda3/bin/activate suite2p

SOURCE="$1"
OUTPUT="$2"
shift 2
python -u suite2p_registration_test.py --source-dir "$SOURCE" --output "$OUTPUT" "$@"
