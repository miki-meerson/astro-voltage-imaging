#!/bin/bash
#SBATCH -J MC1P
#SBATCH --constraint=avx
#SBATCH -N 1
#SBATCH -c 16
# the raw movie is written as a tif first (about 10 minutes for 57,500 frames of 332 x 156), a rigid correction takes about 15 minutes more
#SBATCH -t 0-4:00:00
#SBATCH --mem=128G
#SBATCH --mail-type=END

PARAMS_FILE=${1:-"None"}

. ${HOME}/.bashrc
echo "bashrc sourced"
. ${HOME}/miniconda3/bin/activate caiman
echo "caiman env activated"

# the job starts in --chdir (= preprocessing/source/pipeline_steps): the repo root, three folders up, holds the utils package
export PYTHONPATH="$(cd "$PWD/../../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
python -u motion_correction_1p.py "$PARAMS_FILE"
