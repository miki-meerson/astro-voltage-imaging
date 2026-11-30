"""Trim step of a 1P experiment (optional, after the laser sync): the first `trim_frames` frames of the movie are left out and the laser waveform is cut with them (utils/onep_laser.py
`trim_laser_start`: the waveform, the frame edges and the laser epochs are counted from the first frame that is kept). Writes pipeline_results/trimmed/{laser_waveforms.npz, laser_summary.json}.
The movie is not copied: the photobleaching-corrected movie stays as it is, and what reads it starts at frame `trim_frames` (`trimmed` of the summary counts all the frames cut from the
recording). The files of the earlier steps are not changed."""
import json
import os
import sys

from utils import globals_utils as g
from utils.onep_laser import load_laser_sync, save_laser_sync, trim_laser_start


def main(args):
    with open(args[1], "r") as fp:
        params = json.load(fp)
    home_dir = os.path.dirname(params[g.PARAM_RAW_VIDEO_PATH_LINUX])
    print("GUI TIME:", params[g.PARAM_GUI_TIME])
    frames = int(params[g.PARAM_TRIM_FRAMES])
    laser = trim_laser_start(load_laser_sync(home_dir), frames)  # checks the number of frames against the laser sync
    save_laser_sync(home_dir, laser, trimmed=True)
    print(f"The first {frames} frames are left out: {laser['summary']['n_frames']} frames and {laser['summary']['n_laser_epochs']} laser epochs are left.")
    print(g.STEP_COMPLETED_MESSAGE)


if __name__ == "__main__":
    main(sys.argv)
