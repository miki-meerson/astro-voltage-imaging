"""The motion-regressed twin of an STA step: the same STA job, with the same settings as the original run of the hypothesis, on the astro movie the motion regression made (the variant without the
astro registration quality). It leaves out what would write to the experiment folder or does not apply to another movie: the behavioral result type, the Fiji exports, the motion test (the
motion is what was taken out) and the group test. Its binned copies of the movie are cached in its own run folder."""
from __future__ import annotations

from pathlib import Path

from app.cluster import client
from app.pipelines import sta_adapter
from utils import globals_utils as g
from utils.paths_utils import PathKind, path_for


def twin_params(params: dict, out: Path) -> dict:
    regression_run = Path(params["motion_regression_run"]) if params.get("motion_regression_run") else None
    movie = None if regression_run is None else path_for(PathKind.MOTION_REGRESSION_MOVIE, regression_run, variant=g.MOTION_REGRESSION_TWIN_VARIANT)
    if movie is None or not movie.exists():
        raise FileNotFoundError("The motion-regressed STA needs the cleaned movie of a completed motion regression: run the motion regression for this experiment first.")
    cluster = params.get("cluster") or {}
    return {**params, "astro_movie_path": client.to_cluster_path(movie, cluster), "cache_home": client.to_cluster_path(out, cluster),
            "result_types": [kind for kind in sta_adapter.result_types(params) if kind != "behavioral"],
            "save_fiji_tifs": False, "motion_diagnostics": False, "run_group_test_after_sta": False}


if __name__ == "__main__":
    sta_adapter.main(twin_params)
