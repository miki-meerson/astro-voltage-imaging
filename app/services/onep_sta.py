"""The stim-triggered average of a 1P experiment for the pages (the 1P STA step, utils/onep_sta.py): the stims and their windows from the laser sync, starting the step, and what the newest completed
run saved, as plain numbers for the page to draw. A page only reads what the step saved."""
from __future__ import annotations

import numpy as np

from app.db import run_repository
from app.services.onep import decimate, onep_experiment
from app.services.runs import ACTIVE_STATUSES, create_run, launch_run, run_dir
from app.settings import Settings
from utils import globals_utils as g
from utils.file_utils import read_json
from utils.movie_utils import image_to_uint8, read_onep_parameters, to_base64
from utils.onep_sta import DEFAULTS, analysis_laser, find_stims, group_stims, plan_windows, window_end_frames
from utils.paths_utils import PathKind, path_for

PLOT_POINTS = 4000  # the traces of the background plot are cut to at most this many points
MAX_DETREND_ORDER = 6  # the highest order of the trend taken out of the pixels (a higher one starts to follow the responses)
LIMIT_PERCENTILE = 99.5  # the colour scale of the movies reaches this percentile of |dF/F| (the same for both movies)


def sta_settings(settings: Settings, overrides: dict | None = None) -> dict:
    """The settings of a run: the notebook's DEFAULTS, over them `defaults.onep_sta` of the configuration, over them `overrides` (the ones that are not None)."""
    return {**DEFAULTS, **{k: v for k, v in settings.defaults.get(g.ONEP_STA_STEP, {}).items() if k in DEFAULTS}, **{k: v for k, v in (overrides or {}).items() if k in DEFAULTS and v is not None}}


def stim_plan(settings: Settings, experiment_id: int, pre_seconds: float | None = None) -> dict:
    """The stims of the experiment and the windows a run would use: {trimmed, first_frame, laser_source, fps, n_frames, n_stims, skipped (epochs that are not stims, with the reason), settings,
    groups: [{group, duration_ms, n_stims, analog_min, analog_max, first_onset_s, gap_s (the usual time between two stims of the group, None for one), pre_seconds, post_seconds, n_used,
    dropped: [{stim, start_s, reason}]}]}. Raises FileNotFoundError naming the step when the laser sync is missing."""
    exp = onep_experiment(settings, experiment_id)
    laser = analysis_laser(exp["source_path"])
    fps, n_frames = float(laser["summary"]["fps_measured"]), int(laser["summary"]["n_frames"])
    cfg = sta_settings(settings, {"pre_seconds": pre_seconds})
    stims, skipped = find_stims(laser)
    groups = group_stims(stims)
    plans = plan_windows(stims, groups, max(1, int(round(float(cfg["pre_seconds"]) * fps))), n_frames, window_end_frames(cfg["end_seconds"], fps))
    rows = []
    for group, plan in zip(groups, plans):
        starts = [stims[i]["start_s"] for i in group["stims"]]
        rows.append({"group": group["group"], "duration_ms": group["duration_ms"], "n_stims": len(group["stims"]), "analog_min": group["analog_min"], "analog_max": group["analog_max"],
                     "first_onset_s": round(starts[0], 3), "gap_s": round(float(np.median(np.diff(starts))), 3) if len(starts) > 1 else None, "pre_seconds": round(plan["pre_frames"] / fps, 4),
                     "post_seconds": round(plan["post_frames"] / fps, 4), "n_used": len(plan["used"]), "dropped": [{**d, "start_s": round(stims[d["stim"]]["start_s"], 3)} for d in plan["dropped"]]})
    return {"trimmed": bool(laser["first_frame"]), "first_frame": laser["first_frame"], "laser_source": laser["summary"]["laser_source"], "fps": fps, "n_frames": n_frames, "n_stims": len(stims),
            "skipped": skipped, "settings": cfg, "groups": rows}


def start_onep_sta(settings: Settings, experiment_id: int, params: dict | None = None) -> int:
    """Start the 1P STA of an experiment on the cluster with `params` over the default settings; returns the run id. Raises ValueError for a setting out of range and while the step is running,
    FileNotFoundError naming the step when the laser sync or the corrected movie is missing."""
    exp = onep_experiment(settings, experiment_id)
    if g.ONEP_STA_STEP in run_repository.steps_with_status(settings, experiment_id, ACTIVE_STATUSES):
        raise ValueError("The STA is already running for this experiment: wait for it to finish.")
    cfg = {key: None if value is None else float(value) for key, value in sta_settings(settings, params).items()}
    if not (cfg["pre_seconds"] > 0 and cfg["bin_ms"] > 0 and cfg["smooth_px"] >= 0 and 0 < cfg["background_percent"] < 100 and cfg["detrend_order"] in range(MAX_DETREND_ORDER + 1)
            and (cfg["end_seconds"] is None or cfg["pre_seconds"] + cfg["end_seconds"] >= cfg["bin_ms"] / 1000)):
        raise ValueError(f"Settings out of range: the time before a stim and the bin must be positive, the smoothing zero or more, the background a percentage between 0 and 100, the trend order a whole number from 0 to {MAX_DETREND_ORDER}, and the window (from the time before a stim to its end) at least one bin long.")
    analysis_laser(exp["source_path"])
    run_id = create_run(settings, experiment_id, g.ONEP_STA_STEP, cfg, backend="cluster")
    launch_run(settings, run_id)
    return run_id


def _newest_completed(settings: Settings, experiment_id: int) -> tuple[dict, object]:
    """(the newest completed STA run, its folder). Raises FileNotFoundError telling the user to run the STA when there is none."""
    run = run_repository.latest_run(settings, int(experiment_id), g.ONEP_STA_STEP)
    if run is None:
        raise FileNotFoundError("The STA has not been run for this experiment: start it on this page.")
    return run, run_dir(settings, int(run["id"]), bool(run["is_test"]))


def sta_page(settings: Settings, experiment_id: int, pre_seconds: float | None = None) -> dict:
    """What the STA tab shows: {exp, camera, plan (see stim_plan; None with plan_error when the laser sync is missing), run (the newest run of the step or None), result_run (the newest
    completed one or None), summary (what that run saved, or None), active (a run is in progress), notes}."""
    exp = onep_experiment(settings, experiment_id)
    try:
        plan, plan_error = stim_plan(settings, experiment_id, pre_seconds), ""
    except FileNotFoundError as exc:
        plan, plan_error = None, str(exc)
    run = run_repository.latest_run(settings, experiment_id, g.ONEP_STA_STEP, status=None)
    try:
        result_run, folder = _newest_completed(settings, experiment_id)
        summary = read_json(path_for(PathKind.ONEP_STA_SUMMARY, folder), "The STA summary")
    except FileNotFoundError:
        result_run, summary = None, None
    return {"exp": exp, "camera": read_onep_parameters(exp["source_path"]), "plan": plan, "plan_error": plan_error, "run": run, "result_run": result_run, "summary": summary,
            "active": run is not None and run["status"] in ACTIVE_STATUSES}


def sta_group_data(settings: Settings, experiment_id: int, group: int) -> dict:
    """The averages of one group of stims from the newest completed run: {t (seconds from the stim, the bin centres), lim (the colour scale: dF/F values go from -lim to lim), frames, height, width,
    pb, reg (the movies as signed bytes, base64: dF/F / lim * 127), course_pb, course_reg (the mean over the tissue), duration_ms, n_used, onset_s}. Raises FileNotFoundError when there is no run
    or the group had no window."""
    onep_experiment(settings, experiment_id)
    run, folder = _newest_completed(settings, experiment_id)
    summary = read_json(path_for(PathKind.ONEP_STA_SUMMARY, folder), "The STA summary")
    entry = next((grp for grp in summary["groups"] if grp["group"] == int(group)), None)
    path = path_for(PathKind.ONEP_STA_GROUP, folder, group=int(group))
    if entry is None or not path.exists():
        raise FileNotFoundError(f"Group {group} has no average in run {run['id']}: none of its stims had room for a window.")
    with np.load(path) as data:
        t, pb, reg = data["sta_t"], data["sta_pb"], data["sta_reg"]
        course_pb, course_reg, onset_frames = data["course_pb"], data["course_reg"], data["onset_frames"]
    response = np.abs(np.concatenate([pb[t >= 0].ravel(), reg[t >= 0].ravel()]))
    lim = float(np.percentile(response, LIMIT_PERCENTILE)) if response.size else 0.0
    lim = lim if lim > 0 else 1.0

    def signed_bytes(movie: np.ndarray) -> str:
        return to_base64(np.clip(np.rint(movie / lim * 127), -127, 127).astype(np.int8))

    return {"run_id": int(run["id"]), "t": [round(float(v), 4) for v in t], "lim": lim, "frames": int(pb.shape[0]), "height": int(pb.shape[1]), "width": int(pb.shape[2]), "pb": signed_bytes(pb), "reg": signed_bytes(reg),
            "course_pb": [round(float(v), 6) for v in course_pb], "course_reg": [round(float(v), 6) for v in course_reg], "duration_ms": entry["duration_ms"], "n_used": entry["n_used"],
            "onset_s": [round(float(frame) / summary["fps"], 4) for frame in onset_frames]}


def sta_background_data(settings: Settings, experiment_id: int) -> dict:
    """The background of the newest completed run: {run_id, percent, n_pixels, height, width, mean_image (unsigned bytes, base64: the 1st to the 99th percentile), mask (bytes, 1 for a pixel of the
    background), time [s], background (its trace), mean_before, mean_after (the mean of the whole frame without and with the background regressed out), beta_mean, beta_std}. Raises
    FileNotFoundError when there is no run."""
    onep_experiment(settings, experiment_id)
    run, folder = _newest_completed(settings, experiment_id)
    summary = read_json(path_for(PathKind.ONEP_STA_SUMMARY, folder), "The STA summary")
    with np.load(path_for(PathKind.ONEP_STA_BACKGROUND, folder)) as data:
        image, mask, background, mean_trace, beta, time = data["mean_image"], data["mask"], data["background"], data["mean_trace"], data["beta"], data["frame_time"]
    after = mean_trace - (background - background.mean(dtype=np.float64)) * float(beta.mean())  # the mean of every pixel keeps its mean: the whole-frame mean loses beta.mean() times the background
    points = min(PLOT_POINTS, len(background))

    def cut(values: np.ndarray) -> list:
        return decimate(values, points, "mean").round(3).tolist()

    return {"run_id": int(run["id"]), "percent": summary["settings"]["background_percent"], "n_pixels": summary["background"]["n_pixels"], "height": int(image.shape[0]), "width": int(image.shape[1]),
            "mean_image": to_base64(image_to_uint8(image)), "mask": to_base64(mask.astype(np.uint8)),
            "time": cut(time), "background": cut(background), "mean_before": cut(mean_trace), "mean_after": cut(after), "beta_mean": summary["background"]["beta_mean"], "beta_std": summary["background"]["beta_std"]}
