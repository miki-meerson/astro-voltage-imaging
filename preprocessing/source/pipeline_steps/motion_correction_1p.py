"""Motion correction of a 1P experiment: one channel, the camera movie. The movie is first written as a tif (CaImAn cannot read .raw), then corrected like the neuron channel of a 2P experiment
(motion_correction.py: the same CaImAn call, rigid unless `pw_rigid` is set). Writes pipeline_results/raw_video.tif, motion_corrected/{motion_corrected.tif, mean_image.npy, shifts/...} and
qc/motion_correction_qc.json, with no channel prefix in the names. The params json is the one of the preprocessing run (app/services/preprocessing.py)."""
import gc
import json
import os
import sys

from motion_correction import CAIMAN_WORKSPACE_DIR, extract_mc_params, run_motion_correction, save_corrected_movie, save_mc_shifts, save_motion_qc_metrics
from utils import globals_utils as g
from utils.file_utils import make_shared_dir
from utils.movie_utils import get_signed_movie_dtype, raw_movie_to_tif, read_onep_parameters
from utils.paths_utils import PathKind, path_for


def main(args):
    with open(args[1], "r") as fp:
        params = json.load(fp)
    raw_path = params[g.PARAM_RAW_VIDEO_PATH_LINUX]
    home_dir = os.path.dirname(raw_path)
    print("GUI TIME:", params[g.PARAM_GUI_TIME])
    print("Motion correction (1P) on:", raw_path)
    camera = read_onep_parameters(home_dir)
    mc_params = extract_mc_params(params, camera["fps"])
    target_dtype = get_signed_movie_dtype(raw_path)

    tif_path = path_for(PathKind.ONEP_RAW_VIDEO, home_dir)
    make_shared_dir(tif_path.parent)
    print(f"Writing the raw movie as {tif_path}", flush=True)
    raw_movie_to_tif(raw_path, tif_path, camera["width"], camera["height"], target_dtype, log=lambda message: print(message, flush=True))

    workspace_root = path_for(PathKind.MOTION_CORRECTED_DIR, home_dir) / CAIMAN_WORKSPACE_DIR
    movie, shifts, patch_extent, mean_image, _ = run_motion_correction(tif_path, mc_params, workspace_root)
    save_corrected_movie(movie, home_dir, mean_image, target_dtype, channel_name=None)
    del movie
    gc.collect()
    save_mc_shifts(home_dir, shifts, patch_extent)
    save_motion_qc_metrics(home_dir, shifts, patch_extent)
    print(g.STEP_COMPLETED_MESSAGE)


if __name__ == "__main__":
    main(sys.argv)
