"""Photobleaching correction of a 1P experiment: the one motion-corrected movie, corrected like a channel of a 2P experiment (photobleaching_correction.py: a fitted exponential divided out,
the border the registration exposes blanked), with no channel prefix in the file names. `trimmed` (frames cut from the start) and the optional `pb_fit_end_frame` (the frame, counted from the
trimmed start, that ends the fit) come from the params json of the preprocessing run."""
import json
import os
import sys

from photobleaching_correction import TRIMMED, run_photobleaching_correction, save_pb_correct_data, save_pb_qc
from utils import globals_utils as g
from utils.border import motion_border_margins
from utils.movie_utils import read_onep_parameters
from utils.paths_utils import PathKind, channel_file_name, path_for

PB_FIT_END_FRAME = "pb_fit_end_frame"  # key of the params json


def main(args):
    with open(args[1], "r") as fp:
        params = json.load(fp)
    raw_path = params[g.PARAM_RAW_VIDEO_PATH_LINUX]
    home_dir = os.path.dirname(raw_path)
    print("GUI TIME:", params[g.PARAM_GUI_TIME])
    trimmed = int(params.get(TRIMMED, 0))
    end_frame = params.get(PB_FIT_END_FRAME)
    mc_path = path_for(PathKind.MC_FILE, home_dir, name=channel_file_name(None, g.MC_MOVIE))
    border_margins = motion_border_margins(home_dir, trimmed)
    print("Border blanked in the corrected movie (top, bottom, left, right px):", border_margins)
    print("Photobleaching correction (1P) on:", mc_path)
    result = run_photobleaching_correction(read_onep_parameters(home_dir)["fps"], start_frame=trimmed, stop_frame=None if end_frame is None else int(end_frame), mc_path=mc_path)
    save_pb_correct_data(home_dir, result, raw_path, channel_name=None, border_margins=border_margins)
    result["qc_metrics"]["border_margins_px"] = list(border_margins)
    save_pb_qc(home_dir, result, channel_name=None)
    print(g.STEP_COMPLETED_MESSAGE)


if __name__ == "__main__":
    main(sys.argv)
