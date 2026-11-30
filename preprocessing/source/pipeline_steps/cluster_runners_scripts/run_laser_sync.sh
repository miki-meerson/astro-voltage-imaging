#!/bin/bash
#SBATCH -J LASER
#SBATCH --constraint=avx
#SBATCH -N 1
#SBATCH -c 1
#SBATCH -t 0-0:30:00
#SBATCH --mem=16G
#SBATCH --mail-type=END

PARAMS_FILE=${1:-"None"}

. ${HOME}/.bashrc
echo "bashrc sourced"
. ${HOME}/miniconda3/bin/activate caiman
echo "caiman env activated"

# the job starts in --chdir (= preprocessing/source/pipeline_steps): the repo root, three folders up, holds the utils package
export PYTHONPATH="$(cd "$PWD/../../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
python -u laser_sync.py "$PARAMS_FILE"
