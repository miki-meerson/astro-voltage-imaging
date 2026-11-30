"""The 1P STA step: submits the Slurm job that makes the stim-triggered average movies (utils/onep_sta.py) of a 1P experiment from the files in its folder."""
from __future__ import annotations

from pathlib import Path

from app.pipelines.cluster_step import main
from utils import globals_utils as g
from utils.onep_sta import DEFAULTS
from utils.paths_utils import PathKind, channel_file_name, path_for


def job_args(params: dict, out: Path, experiment: str) -> list:
    if not path_for(PathKind.PB_FILE, experiment, name=channel_file_name(None, g.PB_MOVIE)).exists():
        raise FileNotFoundError("The STA needs the photobleaching-corrected movie: run the preprocessing of this experiment first.")
    if not path_for(PathKind.LASER_WAVEFORMS, experiment).exists():
        raise FileNotFoundError("The STA needs the laser waveform synced to the movie: run the Laser sync preprocessing step first.")
    settings = {**DEFAULTS, **{key: params[key] for key in DEFAULTS if key in params}}
    return [experiment, out, *("auto" if settings[key] is None else settings[key] for key in DEFAULTS)]  # a setting that is not given (the window end) goes to the job as "auto"


if __name__ == "__main__":
    main("1P STA", PathKind.ONEP_STA_JOB_SCRIPT, job_args)
