#!/bin/bash
#SBATCH -J PB1P
#SBATCH --constraint=avx
#SBATCH -N 1
#SBATCH -c 4
#SBATCH -t 0-1:00:00
#SBATCH --mem=64G
#SBATCH --mail-type=END

PARAMS_FILE=${1:-"None"}

. ${HOME}/.bashrc
echo "bashrc sourced"
. ${HOME}/miniconda3/bin/activate caiman
echo "caiman env activated"

# the job starts in --chdir (= preprocessing/source/pipeline_steps): the repo root, three folders up, holds the utils package
export PYTHONPATH="$(cd "$PWD/../../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
python -u photobleaching_correction_1p.py "$PARAMS_FILE"
