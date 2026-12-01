"""The motion regression step: submits the Slurm job that fits the astro movie of the experiment on its motion traces (utils/motion_regression.py)."""
from __future__ import annotations

from pathlib import Path

from app.pipelines.cluster_step import main
from utils.paths_utils import PathKind


def job_args(params: dict, out: Path, experiment: str) -> list:
    return [experiment, out]


if __name__ == "__main__":
    main("motion regression", PathKind.MOTION_REGRESSION_JOB_SCRIPT, job_args)
