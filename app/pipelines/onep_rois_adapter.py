"""Local run of the PCA / ICA ROIs of a 1P experiment: `python -m app.pipelines.onep_rois_adapter --experiment ... --output ... --params-json ...`; params: `sta_run` (the folder of the STA run) and the settings of utils/onep_rois.py."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from utils.movie_utils import read_onep_parameters
from utils.onep_rois import DEFAULTS, run_onep_rois


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--params-json", default="{}")
    args = parser.parse_args(argv)
    params = json.loads(args.params_json)
    sta_run = params.get("sta_run")
    if not sta_run or not Path(sta_run).is_dir():
        raise FileNotFoundError("The ROIs need a completed STA run: run the STA first.")
    run_onep_rois(Path(sta_run), Path(args.output), read_onep_parameters(args.experiment)["pixel_um"], {key: params[key] for key in DEFAULTS if key in params})  # the Camera's pixel size, not the LSM's
    return 0


if __name__ == "__main__":
    sys.exit(main())
