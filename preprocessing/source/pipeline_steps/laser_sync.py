"""Laser sync of a 1P experiment: the blue laser waveform (analog and digital) on the time axis of the corrected movie (utils/onep_laser.py). Reads the laser channels ThorSync recorded
(else, when they are flat or missing, the LaserWaveform_*.mat of the experiment; the param `laser_choice` "matlab" asks for the file), the ThorSync episode and the `trimmed` frames of the photobleaching QC; writes pipeline_results/laser/laser_waveforms.npz and laser_summary.json.
The optional param `laser_offset_seconds` moves the laser later (earlier when negative) on the movie: the alignment entered by hand."""
import json
import os
import sys

from utils import globals_utils as g
from utils.movie_utils import read_onep_parameters
from utils.onep_laser import save_laser_sync, sync_laser_to_movie
from utils.paths_utils import PathKind, path_for

TRIMMED = "trimmed"  # key of the photobleaching QC json


def main(args):
    with open(args[1], "r") as fp:
        params = json.load(fp)
    home_dir = os.path.dirname(params[g.PARAM_RAW_VIDEO_PATH_LINUX])
    print("GUI TIME:", params[g.PARAM_GUI_TIME])
    qc_path = path_for(PathKind.ONEP_PB_QC_METRICS, home_dir)
    if not os.path.exists(qc_path):
        raise FileNotFoundError(f"The photobleaching QC {qc_path} is missing: the Photobleaching correction step writes it; the laser is synced to the movie it made.")
    with open(qc_path, "r") as fp:
        trimmed = int(json.load(fp)[TRIMMED])
    result = sync_laser_to_movie(home_dir, read_onep_parameters(home_dir)["fps"], trimmed, float(params.get(g.PARAM_LASER_OFFSET, 0.0)), params.get(g.PARAM_LASER_SOURCE))
    save_laser_sync(home_dir, result)
    for key, value in result["summary"].items():
        print(f"{key}: {value}")
    print(g.STEP_COMPLETED_MESSAGE)


if __name__ == "__main__":
    main(sys.argv)
