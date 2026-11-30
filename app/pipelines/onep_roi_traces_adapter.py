"""The 1P ROI traces step: submits the Slurm job that takes the mean of the whole corrected movie over each ROI (utils/onep_roi_traces.py)."""
from __future__ import annotations

from pathlib import Path

from app.pipelines.cluster_step import main
from utils import globals_utils as g
from utils.paths_utils import PathKind, channel_file_name, path_for


def job_args(params: dict, out: Path, experiment: str) -> list:
    roi_run = params.get("roi_run")
    if not roi_run or not path_for(PathKind.ONEP_ROI_SUMMARY, roi_run).exists():
        raise FileNotFoundError("The traces are taken over the ROIs: find the ROIs first.")
    if not path_for(PathKind.PB_FILE, experiment, name=channel_file_name(None, g.PB_MOVIE)).exists():
        raise FileNotFoundError("The traces need the photobleaching-corrected movie: run the preprocessing of this experiment first.")
    if not path_for(PathKind.LASER_WAVEFORMS, experiment).exists():
        raise FileNotFoundError("The traces need the laser waveform synced to the movie: run the Laser sync preprocessing step first.")
    return [experiment, out, roi_run]


if __name__ == "__main__":
    main("1P ROI traces", PathKind.ONEP_TRACE_JOB_SCRIPT, job_args)
