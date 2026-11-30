"""The PCA / ICA ROIs of a 1P experiment for the pages (the 1P ROI step, utils/onep_rois.py): starting the step on the newest completed STA run, and what the newest completed run saved, as plain
numbers for the page to draw. A page only reads what the step saved."""
from __future__ import annotations

import numpy as np

from app.db import run_repository
from app.services.onep import PLOT_POINTS, decimate, laser_plot, onep_experiment
from app.services.runs import ACTIVE_STATUSES, create_run, launch_run, run_dir
from app.settings import Settings
from utils import globals_utils as g
from utils.file_utils import read_json
from utils.movie_utils import image_to_uint8, read_onep_parameters, to_base64
from utils.onep_roi_traces import stim_responses
from utils.onep_rois import DEFAULTS, SIGNIFICANCE, SOURCES
from utils.onep_sta import analysis_laser
from utils.paths_utils import PathKind, path_for

HISTOGRAM_BINS = 30


def rois_settings(settings: Settings, overrides: dict | None = None) -> dict:
    """The settings of a run: the DEFAULTS of utils/onep_rois.py, over them `defaults.onep_rois` of the configuration, over them `overrides` (the ones that are not None)."""
    return {**DEFAULTS, **{k: v for k, v in settings.defaults.get(g.ONEP_ROI_STEP, {}).items() if k in DEFAULTS}, **{k: v for k, v in (overrides or {}).items() if k in DEFAULTS and v is not None}}


def start_onep_rois(settings: Settings, experiment_id: int, params: dict | None = None) -> int:
    """Start the ROI step on the newest completed STA run of the experiment (a local run); returns the run id. Raises ValueError for a source that does not exist, a count that is not positive
    and while the step is running, FileNotFoundError telling to run the STA first."""
    onep_experiment(settings, experiment_id)
    if g.ONEP_ROI_STEP in run_repository.steps_with_status(settings, experiment_id, ACTIVE_STATUSES):
        raise ValueError("The ROIs are already being found for this experiment: wait for the run to finish.")
    sta_run = run_repository.latest_run(settings, experiment_id, g.ONEP_STA_STEP)
    if sta_run is None:
        raise FileNotFoundError("The ROIs are found in the STA movies: run the STA first.")
    end_seconds = read_json(path_for(PathKind.ONEP_STA_SUMMARY, run_dir(settings, int(sta_run["id"]), bool(sta_run["is_test"]))), "The STA summary")["settings"].get("end_seconds")
    if end_seconds is not None and end_seconds <= 0:
        raise ValueError(f"The newest STA run (run {sta_run['id']}) ends {end_seconds:g} s from the stim start: the ROIs compare the frames after the stim with those before it, so run the STA with a window that ends after the stim.")
    cfg = rois_settings(settings, params)
    if cfg["source"] not in SOURCES:
        raise ValueError(f"The STA movie to find the ROIs in is one of {', '.join(SOURCES)}, not {cfg['source']!r}.")
    if not (cfg["n_pcs"] >= 2 and cfg["n_ics"] >= 1 and cfg["n_ics"] <= cfg["n_pcs"] and cfg["permutations"] >= 100 and cfg["min_area_um2"] > 0):
        raise ValueError("Settings out of range: at least 2 PCs, at least 1 IC and no more ICs than PCs, at least 100 permutations, a minimum area above 0.")
    run_id = create_run(settings, experiment_id, g.ONEP_ROI_STEP, cfg, backend="local")
    launch_run(settings, run_id)
    return run_id


def _traces_of(settings: Settings, experiment_id: int):
    """(the newest completed ROI traces run, its npz) that were made over the ROIs of the newest completed ROI run, or (None, None) when there is none."""
    roi_run = run_repository.latest_run(settings, experiment_id, g.ONEP_ROI_STEP)
    run = run_repository.latest_run(settings, experiment_id, g.ONEP_TRACE_STEP)
    if roi_run is None or run is None:
        return None, None
    path = path_for(PathKind.ONEP_ROI_TRACES, run_dir(settings, int(run["id"]), bool(run["is_test"])))
    if not path.exists():
        return None, None
    with np.load(path) as data:
        same = str(data["roi_run_folder"]) == run_dir(settings, int(roi_run["id"]), bool(roi_run["is_test"])).name
    return (run, path) if same else (None, None)


def start_onep_roi_traces(settings: Settings, experiment_id: int) -> int:
    """Start the traces of the ROIs of the newest completed ROI run in the whole corrected movie on the cluster; returns the run id. Raises ValueError while the step is running,
    FileNotFoundError telling to find the ROIs first or naming the preprocessing step that is missing."""
    onep_experiment(settings, experiment_id)
    if g.ONEP_TRACE_STEP in run_repository.steps_with_status(settings, experiment_id, ACTIVE_STATUSES):
        raise ValueError("The movie traces are already being made for this experiment: wait for the run to finish.")
    if run_repository.latest_run(settings, experiment_id, g.ONEP_ROI_STEP) is None:
        raise FileNotFoundError("The traces are taken over the ROIs: find the ROIs first.")
    run_id = create_run(settings, experiment_id, g.ONEP_TRACE_STEP, {}, backend="cluster")
    launch_run(settings, run_id)
    return run_id


def roi_trace_data(settings: Settings, experiment_id: int, group: int, roi: int) -> dict:
    """The trace of ROI number `roi` (from 1) of a group in the whole corrected movie, with the laser waveforms on the same time axis: {run_id, group, roi, seconds (the movie duration), time,
    trace (the mean of the movie over the ROI), laser_time, digital, analog (or []), epochs [[start, stop] s]}; both are cut to PLOT_POINTS points. Raises FileNotFoundError when the traces
    were not made for the ROIs of the newest run, ValueError for a group or ROI that is not there."""
    exp = onep_experiment(settings, experiment_id)
    run, path = _traces_of(settings, experiment_id)
    if run is None:
        raise FileNotFoundError("The movie traces have not been made for these ROIs: start the step on this page.")
    with np.load(path) as data:
        key = f"traces_{int(group)}"
        if key not in data.files or not 1 <= int(roi) <= data[key].shape[1]:
            raise ValueError(f"Group {group} has no ROI {roi}.")
        trace = np.asarray(data[key][:, int(roi) - 1], dtype=np.float64)
    laser = analysis_laser(exp["source_path"])
    plot = laser_plot(settings, experiment_id, bool(laser["first_frame"]))
    arrays, rate = laser["arrays"], float(laser["summary"]["ts_rate_hz"])
    points = min(PLOT_POINTS, len(trace))
    size = len(trace) // points
    return {"run_id": int(run["id"]), "group": int(group), "roi": int(roi), "seconds": plot["seconds"], "time": (arrays["movie_frame_edges"][np.arange(points) * size] / rate).round(4).tolist(),
            "trace": decimate(trace, points, "mean").round(3).tolist(), "laser_time": plot["time"], "digital": plot["digital"], "analog": plot["analog"], "epochs": plot["epochs"]}


def rois_page(settings: Settings, experiment_id: int) -> dict:
    """What the ROIs tab shows: {exp, camera, sta_run (the newest completed STA run or None), run (the newest ROI run of any status or None), result_run (the newest completed one or None), summary
    (what that run saved, or None), settings (the defaults of the form), significance, active, traces_ready (the movie traces of these ROIs are made), trace_run (the newest
    traces run of any status or None), trace_active}."""
    exp = onep_experiment(settings, experiment_id)
    run = run_repository.latest_run(settings, experiment_id, g.ONEP_ROI_STEP, status=None)
    result_run = run_repository.latest_run(settings, experiment_id, g.ONEP_ROI_STEP)
    summary = read_json(path_for(PathKind.ONEP_ROI_SUMMARY, run_dir(settings, int(result_run["id"]), bool(result_run["is_test"]))), "The ROI summary") if result_run else None
    trace_run = run_repository.latest_run(settings, experiment_id, g.ONEP_TRACE_STEP, status=None)
    return {"exp": exp, "camera": read_onep_parameters(exp["source_path"]), "sta_run": run_repository.latest_run(settings, experiment_id, g.ONEP_STA_STEP), "run": run, "result_run": result_run,
            "summary": summary, "settings": rois_settings(settings), "sources": SOURCES, "significance": SIGNIFICANCE, "active": run is not None and run["status"] in ACTIVE_STATUSES,
            "traces_ready": _traces_of(settings, experiment_id)[0] is not None, "trace_run": trace_run, "trace_active": trace_run is not None and trace_run["status"] in ACTIVE_STATUSES}


def rois_reliable_data(settings: Settings, experiment_id: int, group: int) -> dict:
    """How reliably each ROI of a group responds to each stim, from the movie traces already saved (the whole movie is not read again) and the stim times and windows of the newest STA run:
    {run_id (ROIs), trace_run_id, n_stims, hit_rate_min, significance, effects ([ROI][stim], dF/F), hit_rate (the share of stims that go the way the mean does), direction (per ROI: 1 up,
    -1 down), mean, p (per ROI), reliable (per ROI: hit rate at least hit_rate_min and p below significance, up or down)}. Raises FileNotFoundError naming the step that is missing."""
    onep_experiment(settings, experiment_id)
    run, path = _traces_of(settings, experiment_id)
    if run is None:
        raise FileNotFoundError("The movie traces have not been made for these ROIs: start the step on this page.")
    sta = run_repository.latest_run(settings, experiment_id, g.ONEP_STA_STEP)
    if sta is None:
        raise FileNotFoundError("The stim times come from the STA: run the STA step first.")
    sta_dir = run_dir(settings, int(sta["id"]), bool(sta["is_test"]))
    summary = read_json(path_for(PathKind.ONEP_STA_SUMMARY, sta_dir), "The STA summary")
    entry = next((grp for grp in summary["groups"] if grp["group"] == int(group)), None)
    group_path = path_for(PathKind.ONEP_STA_GROUP, sta_dir, group=int(group))
    if entry is None or not group_path.exists():
        raise FileNotFoundError(f"Group {group} has no STA in run {sta['id']}: it has no stim in the windows.")
    with np.load(group_path) as data:
        onsets = [int(v) for v in data["onset_frames"]]
    with np.load(path) as data:
        key = f"traces_{int(group)}"
        if key not in data.files:
            raise FileNotFoundError(f"Group {group} has no ROIs in the movie traces of run {run['id']}.")
        result = stim_responses(np.asarray(data[key], dtype=np.float64), onsets, float(data["fps"]), entry["pre_seconds"], entry["post_seconds"], int(summary["settings"].get("detrend_order", 0)))
    up = result["mean"] >= 0
    agreement = np.where(up, result["hit_rate"], 1 - result["hit_rate"])  # the share of the stims that go the way the mean does: a ROI that goes down in every stim is as reliable as one that goes up
    reliable = (agreement >= g.ONEP_RELIABLE_HIT_RATE) & (result["p"] < SIGNIFICANCE)
    return {"run_id": int(run_repository.latest_run(settings, experiment_id, g.ONEP_ROI_STEP)["id"]), "trace_run_id": int(run["id"]), "n_stims": len(onsets), "hit_rate_min": g.ONEP_RELIABLE_HIT_RATE,
            "significance": SIGNIFICANCE, "effects": [[round(float(v), 6) for v in result["effects"][:, k]] for k in range(result["effects"].shape[1])],
            "hit_rate": [float(v) for v in agreement], "direction": [1 if v else -1 for v in up], "mean": [float(v) for v in result["mean"]], "p": [float(v) for v in result["p"]], "reliable": [bool(v) for v in reliable]}


def rois_stable_data(settings: Settings, experiment_id: int, group: int) -> dict:
    """The stable ROIs of one group from the newest completed run: those found in one half of the stims that are significant (p below SIGNIFICANCE) in the other half. {run_id, t, height, width,
    mean_image (unsigned bytes, base64), significance, directions: {a_to_b, b_to_a: {n_rois (found), labels (bytes, base64: 0 for no stable ROI, k for the k-th), tested (the trace of every
    stable ROI in the half it was tested in, [ROI][time]), found (in the half it was found in), p, signed, px}}}. Raises FileNotFoundError when there is no run, or the run has no split half for
    the group (the STA of that run was made without the halves)."""
    onep_experiment(settings, experiment_id)
    run = run_repository.latest_run(settings, int(experiment_id), g.ONEP_ROI_STEP)
    if run is None:
        raise FileNotFoundError("The ROIs have not been found for this experiment: start the step on this page.")
    path = path_for(PathKind.ONEP_ROI_SPLIT, run_dir(settings, int(run["id"]), bool(run["is_test"])), group=int(group))
    if not path.exists():
        raise FileNotFoundError(f"Group {group} has no split half in run {run['id']}: it has fewer than two stims, no ROI was found in either half, or the STA was made before the halves existed (run it again).")
    summary = read_json(path_for(PathKind.ONEP_ROI_SUMMARY, run_dir(settings, int(run["id"]), bool(run["is_test"]))), "The ROI summary")
    entry = next(grp for grp in summary["groups"] if grp["group"] == int(group))
    out = {}
    with np.load(path) as data:
        t, image = data["t"], data["mean_image"]
        for key, row in entry["split"].items():
            stable = np.flatnonzero(data[f"{key}_p"] < SIGNIFICANCE) if f"{key}_masks" in data.files else np.array([], dtype=int)
            labels = np.zeros(image.shape, dtype=np.uint8)
            if stable.size:
                for k, index in enumerate(stable, start=1):
                    labels[data[f"{key}_masks"][index]] = k
            out[key] = {"n_rois": row["n_rois"], "labels": to_base64(labels),
                        "tested": [[round(float(v), 6) for v in data[f"{key}_tested"][:, i]] for i in stable], "found": [[round(float(v), 6) for v in data[f"{key}_found"][:, i]] for i in stable],
                        "p": [float(data[f"{key}_p"][i]) for i in stable], "signed": [float(data[f"{key}_signed"][i]) for i in stable], "px": [int(data[f"{key}_masks"][i].sum()) for i in stable]}
    return {"run_id": int(run["id"]), "t": [round(float(v), 4) for v in t], "height": int(image.shape[0]), "width": int(image.shape[1]), "mean_image": to_base64(image_to_uint8(image)),
            "duration_ms": entry["duration_ms"], "significance": SIGNIFICANCE, "directions": out}


def rois_group_data(settings: Settings, experiment_id: int, group: int) -> dict:
    """The ROIs of one group of stims from the newest completed run: {run_id, t (seconds from the stim), height, width, mean_image (unsigned bytes, base64), labels (bytes, base64: 0 for no ROI,
    k for ROI k), traces ([ROI][time], the mean dF/F of each ROI), control (the trace of one random set of background pixels per ROI), effect (per ROI), p (per ROI), null_p95 (per ROI), area
    (pixels, per ROI), group_effect, p_group, histogram {edges, counts} of the mean effect of random sets, duration_ms, n_used}. Raises FileNotFoundError when there is no run or the group had no
    ROI."""
    onep_experiment(settings, experiment_id)
    run = run_repository.latest_run(settings, int(experiment_id), g.ONEP_ROI_STEP)
    if run is None:
        raise FileNotFoundError("The ROIs have not been found for this experiment: start the step on this page.")
    folder = run_dir(settings, int(run["id"]), bool(run["is_test"]))
    summary = read_json(path_for(PathKind.ONEP_ROI_SUMMARY, folder), "The ROI summary")
    entry = next((grp for grp in summary["groups"] if grp["group"] == int(group)), None)
    path = path_for(PathKind.ONEP_ROI_GROUP, folder, group=int(group))
    if entry is None or not path.exists():
        raise FileNotFoundError(f"Group {group} has no ROIs in run {run['id']}: no ROI of that group passed the filters.")
    with np.load(path) as data:
        masks, traces, t, image, control = data["roi_masks"], data["roi_traces"], data["t"], data["mean_image"], data["control_traces"]
        effect, p_roi, null_p95, areas, null_mean = data["roi_effect"], data["p_roi"], data["null_p95"], data["areas"], data["null_mean"]
    labels = np.zeros(masks.shape[1:], dtype=np.uint8)
    for k, mask in enumerate(masks, start=1):
        labels[mask] = k
    counts, edges = np.histogram(null_mean, bins=HISTOGRAM_BINS)
    return {"run_id": int(run["id"]), "t": [round(float(v), 4) for v in t], "height": int(image.shape[0]), "width": int(image.shape[1]),
            "mean_image": to_base64(image_to_uint8(image)), "labels": to_base64(labels),
            "traces": [[round(float(v), 6) for v in traces[:, k]] for k in range(traces.shape[1])], "control": [[round(float(v), 6) for v in control[:, k]] for k in range(control.shape[1])],
            "effect": [float(v) for v in effect], "p": [float(v) for v in p_roi], "null_p95": [float(v) for v in null_p95], "area": [int(v) for v in areas],
            "group_effect": entry["group_effect"], "p_group": entry["p_group"], "histogram": {"edges": [float(v) for v in edges], "counts": [int(v) for v in counts]},
            "duration_ms": entry["duration_ms"], "n_used": entry["n_used"], "significance": SIGNIFICANCE, "f0_rho": entry.get("f0_rho"), "kinetic_r": entry.get("kinetic_r")}
