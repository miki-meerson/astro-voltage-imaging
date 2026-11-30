"""1P experiments, a second type of experiment next to the two-photon ones: one channel recorded with the camera and a blue laser driven by a MATLAB script. They are registered, listed and
processed by their own pages (app/web/blueprints/onep.py) and do not appear anywhere in the two-photon part of the app. Their preprocessing is motion correction, photobleaching correction and
the sync of the laser waveform to the movie (utils/onep_laser.py); it runs on the same machinery as the two-photon preprocessing (app/services/preprocessing.py, the Slurm monitor), with its own
steps. There is no Suite2p step and no behavior: confirming the preprocessing makes the experiment ready for analysis."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np

from app.db import experiment_repository as repo, preprocessing_repository, run_repository
from app.services.experiments import DATE_BEHAVIOR_RE, ParsedExperiment
from app.services.preprocessing import ONEP_OPTIONAL_STEPS, ONEP_PREPROCESSING_STEPS, STEP_LABELS
from app.services.run_views import run_stderr, run_stdout, run_view
from app.services.runs import ACTIVE_STATUSES, create_run, launch_run, run_dir
from app.settings import Settings
from utils import globals_utils as g
from utils.file_utils import read_json
from utils.movie_utils import read_onep_parameters
from utils.onep_laser import load_laser_sync
from utils.paths_utils import PathKind, channel_file_name, laser_mat_file, onep_raw_movie, path_for
from utils.thorsync_utils import find_ts_h5_files, list_h5_datasets

Z_RE = re.compile(r"^z(?P<z>-?[^-\\/]+)-(?P<tag>.+)$", re.IGNORECASE)  # z-87-steps: the z plane and what was recorded there (steps, ramp, ...)
ID_PREFIX = "1p"  # canonical ids of 1P experiments start with it, so they never collide with a two-photon one
PLOT_POINTS = 4000  # the laser waveform is drawn with at most this many points
LOG_CHARS = 8000  # the part of the end of a step's log the page shows
MOTION_PARAMS = {"pw_rigid": False, "gSig_filt": 9, "max_shifts_x": 60, "max_shifts_y": 60, "strides_x": 96, "strides_y": 96, "overlaps_x": 32, "overlaps_y": 32, "max_deviation_rigid": 3}  # for the 1P camera
STEP_OUTPUTS = {  # the file whose existence says a step of a 1P experiment has been done
    g.ONEP_STEP_MOTION: (PathKind.MC_FILE, {"name": channel_file_name(None, g.MEAN_IMAGE_FILE)}),
    g.ONEP_STEP_PHOTOBLEACHING: (PathKind.PB_FILE, {"name": channel_file_name(None, g.PB_MOVIE)}),
    g.ONEP_STEP_LASER: (PathKind.LASER_WAVEFORMS, {}),
}


def parse_onep_path(path: str | Path) -> ParsedExperiment:
    """The metadata of a 1P experiment from its folder `<...>\\<cage>\\<mouse>\\<DD-MM-YYYY>-<state>\\FOV<k>\\z-<plane>-<what was recorded>`. A ValueError says what is wrong with the name."""
    p = Path(path)
    if len(p.parts) < 6:
        raise ValueError("Path is too short for the expected experiment hierarchy.")
    zm, dm = Z_RE.match(p.name), DATE_BEHAVIOR_RE.match(p.parts[-3])
    if not zm:
        raise ValueError("Final folder must look like z-<plane>-<what was recorded>, for example z-87-steps.")
    if not dm:
        raise ValueError("Date/behavior folder must look like DD-MM-YYYY_state or DD-MM-YYYY-state.")
    cage, mouse, fov = p.parts[-5], p.parts[-4], p.parts[-2]
    date, state, z, tag = dm.group("date"), dm.group("behavior"), zm.group("z"), zm.group("tag")
    return ParsedExperiment(cage, mouse, date, state, fov, z, tag, f"{ID_PREFIX}__{cage}__{mouse}__{date}_{state}__{fov}__z{z}__{tag}")


def done_steps(source_path: str | Path) -> list[str]:
    """The steps of a 1P experiment whose output is in its folder, in pipeline order (the photobleaching step also needs its QC: the laser sync reads `trimmed` from it)."""
    done = []
    for step in ONEP_PREPROCESSING_STEPS:
        kind, fields = STEP_OUTPUTS[step]
        exists = path_for(kind, source_path, **fields).exists() and (step != g.ONEP_STEP_PHOTOBLEACHING or path_for(PathKind.ONEP_PB_QC_METRICS, source_path).exists())
        if exists:
            done.append(step)
    return done


def trim_done(source_path: str | Path) -> bool:
    """Whether the optional trim step has been done: the laser waveform of the trimmed movie is in the folder (the movie itself is not copied: it is the corrected movie from frame `trim_frames` on)."""
    return path_for(PathKind.TRIMMED_LASER_WAVEFORMS, source_path).exists() and path_for(PathKind.TRIMMED_LASER_SUMMARY, source_path).exists()


def steps_to_run(source_path: str | Path) -> list[str]:
    """The steps a run has to do: from the first one whose output is missing to the last (a step reads what the one before wrote, so a missing one makes the later ones stale)."""
    done = done_steps(source_path)
    first = next((i for i, step in enumerate(ONEP_PREPROCESSING_STEPS) if step not in done), len(ONEP_PREPROCESSING_STEPS))
    return list(ONEP_PREPROCESSING_STEPS[first:])


def validate_onep_experiment(path: str | Path) -> tuple[ParsedExperiment, dict]:
    """(parsed name, validation report) of a 1P experiment folder. Raises ValueError saying what is missing: the folder name, Experiment.xml with the camera and frame rate, exactly one
    Image_*.raw movie, exactly one ThorSync episode. The report also says where the laser waveform comes from (the ThorSync laser channel, else the MATLAB file; the laser sync step checks that the channel is not flat) and which steps are already done."""
    p = Path(path)
    parsed = parse_onep_path(p)
    if not p.is_dir():
        raise ValueError(f"{p} is not a folder.")
    camera = read_onep_parameters(p)
    raw = onep_raw_movie(p)
    h5_files = find_ts_h5_files(p)
    if len(h5_files) != 1:
        raise ValueError(f"A 1P experiment needs exactly one ThorSync Episode .h5 file (in a TS folder of {p}); found {len(h5_files)}.")
    mat = laser_mat_file(p)
    datasets = {item["key"].split("/")[-1] for item in list_h5_datasets(h5_files[0])}
    recorded = [name for name in g.LASER_DIGITAL_CHANNEL_NAMES if name in datasets]
    laser = {"source": g.LASER_FROM_THORSYNC, "channel": recorded[0]} if recorded else ({"source": g.LASER_FROM_MATLAB_FILE, "path": str(mat)} if mat is not None else {"source": None})
    done = done_steps(p)
    report = {
        "state": "valid" if len(done) == len(ONEP_PREPROCESSING_STEPS) else "needs_preprocessing", "analysis_ready": len(done) == len(ONEP_PREPROCESSING_STEPS), "camera": camera,
        "raw_movie": str(raw), "thorsync_file": str(h5_files[0]), "laser": laser, "steps_done": done,
    }
    if laser["source"] is None:
        report["warning"] = f"No {g.LASER_MAT_GLOB} next to the experiment or in the folder above it, and the ThorSync file has no digital laser channel: the laser sync step will fail."
    return parsed, report


def add_onep_experiment(path: str | Path, settings: Settings) -> int:
    """Register a 1P experiment (validated, see `validate_onep_experiment`) and return its id; an experiment that is registered already gives its id. One that all steps are done for is
    ready for analysis at once; any other waits for its preprocessing. Raises ValueError for a bad folder or for an experiment that was removed from the registry."""
    p = Path(path)
    parsed, report = validate_onep_experiment(p)
    if repo.is_removed_from_registry(settings, str(p), parsed.canonical_id):
        raise ValueError("This experiment was removed from the registry and is blocked from being added again.")
    existing = repo.registered_experiment_id(settings, str(p), parsed.canonical_id)
    if existing is not None:
        return existing
    ready = bool(report["analysis_ready"])
    review = repo.REVIEW_CONFIRMED if ready else repo.REVIEW_UNREVIEWED
    fields = {"canonical_id": parsed.canonical_id, "source_path": str(p), "cage": parsed.cage, "mouse_name": parsed.mouse_name, "recording_date": parsed.recording_date,
              "behavior": parsed.behavior, "fov": parsed.fov, "z_plane": parsed.z_plane, "zoom": parsed.zoom}
    return repo.insert_experiment(settings, fields, report, repo.STAGE_ANALYSIS_READY if ready else repo.STAGE_PREPROCESSING_PENDING, review, review, [], kind=g.KIND_ONE_PHOTON)


def onep_experiment(settings: Settings, experiment_id: int) -> dict:
    """The experiments row of a 1P experiment. Raises ValueError when there is no such 1P experiment (a two-photon experiment is not one)."""
    exp = repo.experiment_row(settings, experiment_id)
    if exp is None or exp["kind"] != g.KIND_ONE_PHOTON:
        raise ValueError("1P experiment not found.")
    return exp


def start_onep_preprocessing(settings: Settings, experiment_id: int, steps: list[str] | None = None, params: dict | None = None) -> int:
    """Start a preprocessing run of a 1P experiment on the cluster and return its id. `steps` default to those that still have to be done (`steps_to_run`); `params` change the defaults
    (`defaults.onep_preprocessing` of the config over MOTION_PARAMS). A run replaces the files of the steps it does. Raises ValueError for another type of experiment, while a preprocessing
    run is in progress (two runs would write the same files) and when there is nothing to do."""
    exp = onep_experiment(settings, experiment_id)
    if g.PREPROCESSING_STEP in run_repository.steps_with_status(settings, experiment_id, ACTIVE_STATUSES):
        raise ValueError("Preprocessing is already running for this experiment: wait for it to finish (a second run would write the same files).")
    source = exp["source_path"]
    chosen = list(steps) if steps is not None else steps_to_run(source)
    unknown = [step for step in chosen if step not in (*ONEP_PREPROCESSING_STEPS, *ONEP_OPTIONAL_STEPS)]
    if unknown or not chosen:
        raise ValueError(f"Unknown preprocessing steps: {unknown}" if unknown else "Every preprocessing step of this experiment is done already: choose a step to run again.")
    if chosen[0] in ONEP_OPTIONAL_STEPS:  # the trim step runs alone, after a laser sync, for a number of frames from 1 to one less than the movie has
        if len(chosen) != 1:
            raise ValueError("The trim step is optional and runs alone: choose it without the other steps.")
        if g.ONEP_STEP_LASER not in done_steps(source):
            raise ValueError("The movie can only be trimmed after the laser sync, which the trimmed laser waveform is made from: run the preprocessing first.")
        frames, total = int((params or {}).get(g.PARAM_TRIM_FRAMES, 0)), int(read_json(path_for(PathKind.LASER_SUMMARY, source), "The laser summary")["n_frames"])
        if not 1 <= frames < total:
            raise ValueError(f"Choose how many frames to cut from the start: from 1 to {total - 1} (the movie has {total}).")
    else:
        chosen = list(ONEP_PREPROCESSING_STEPS[ONEP_PREPROCESSING_STEPS.index(chosen[0]):])  # a step reads what the one before wrote: running one runs the rest after it
        if trim_done(source):  # the trimmed laser waveform was made from files that are about to change
            shutil.rmtree(path_for(PathKind.TRIMMED_DIR, source))
    run_params = {**MOTION_PARAMS, "trimmed": 0, **settings.defaults.get(g.ONEP_PREPROCESSING_CONFIG_KEY, {}), **(params or {}), "steps": chosen, "raw_video_path": str(onep_raw_movie(source))}
    run_id = create_run(settings, experiment_id, g.PREPROCESSING_STEP, run_params, backend="cluster")
    launch_run(settings, run_id)
    return run_id


def confirm_onep_preprocessing(settings: Settings, experiment_id: int) -> None:
    """The user looked at the preprocessing and accepts it: the experiment is ready for analysis. Raises ValueError unless every step is done and the experiment waits for the review."""
    exp = onep_experiment(settings, experiment_id)
    if exp["workflow_stage"] != repo.STAGE_PREPROCESSING_REVIEW:
        raise ValueError("Only an experiment whose preprocessing has just finished can be confirmed.")
    done = done_steps(exp["source_path"])
    missing = [STEP_LABELS[step] for step in ONEP_PREPROCESSING_STEPS if step not in done]
    if missing:
        raise ValueError(f"These steps have no output yet: {', '.join(missing)}.")
    repo.confirm_preprocessing(settings, experiment_id, repo.STAGE_ANALYSIS_READY)
    repo.save_validation(settings, experiment_id, "valid", {**json.loads(exp["validation_report"] or "{}"), "state": "valid", "analysis_ready": True, "steps_done": done})


def onep_list(settings: Settings, favorites_only: bool = False) -> tuple[list[dict], dict | None]:
    """(the 1P experiments, newest recording first, with the steps whose output is in their folder now; the newest scan-history row or None)."""
    experiments, last = repo.experiment_list(settings, favorites_only, g.KIND_ONE_PHOTON)
    return [{**e, "steps_done": done_steps(e["source_path"])} for e in experiments], last


def onep_page(settings: Settings, experiment_id: int) -> dict:
    """What the page of a 1P experiment shows: {exp, camera, steps: [{name, label, status, job_id, message, done (its output exists)}], run (newest preprocessing run or None), qc {motion,
    photobleaching, laser: the saved numbers or None}, notes}. The step statuses are those of the newest preprocessing run that has the step; a step without a run is 'not run'."""
    exp = onep_experiment(settings, experiment_id)
    data = preprocessing_repository.preprocessing_page_data(settings, experiment_id)
    run = next((r for r in data["runs"] if r["step"] == g.PREPROCESSING_STEP and not r["is_test"]), None)
    newest = {}
    for row in sorted(data["steps"], key=lambda r: r["run_id"]):  # oldest first, so the newest run of a step wins
        newest[row["step_name"]] = row
    source = exp["source_path"]
    done = done_steps(source)
    trimmed = trim_done(source)
    steps = [{"name": s, "label": STEP_LABELS[s] + (" (optional)" if s in ONEP_OPTIONAL_STEPS else ""), "optional": s in ONEP_OPTIONAL_STEPS, "status": newest.get(s, {}).get("status", "not run"),
              "job_id": newest.get(s, {}).get("slurm_job_id", ""), "message": newest.get(s, {}).get("message", ""), "done": trimmed if s in ONEP_OPTIONAL_STEPS else s in done}
             for s in (*ONEP_PREPROCESSING_STEPS, *ONEP_OPTIONAL_STEPS)]
    kind, fields = STEP_OUTPUTS[g.ONEP_STEP_PHOTOBLEACHING]
    pb_movie = path_for(kind, source, **fields)
    plot = path_for(PathKind.ONEP_PB_QC_PLOT, source)
    qc = {"motion": read_json(path_for(PathKind.QC_FILE, source, name=g.MC_QC_FILE), "The motion correction QC", default=None),
          "photobleaching": read_json(path_for(PathKind.ONEP_PB_QC_METRICS, source), "The photobleaching QC", default=None),
          "laser": read_json(path_for(PathKind.LASER_SUMMARY, source), "The laser summary", default=None),
          "trim": read_json(path_for(PathKind.TRIMMED_LASER_SUMMARY, source), "The trim summary", default=None) if trimmed else None}
    onep_defaults = {**MOTION_PARAMS, **settings.defaults.get(g.ONEP_PREPROCESSING_CONFIG_KEY, {})}
    return {"exp": exp, "camera": read_onep_parameters(source), "steps": steps, "run": run, "qc": qc, "notes": data["notes"], "report": json.loads(exp["validation_report"] or "{}"),
            "show_intensity": False, "pb_available": pb_movie.exists(), "pb_review_available": pb_movie.exists() or plot.exists(), "default_pw_rigid": bool(onep_defaults["pw_rigid"]), "default_trimmed": int(onep_defaults.get("trimmed", 0)),
            "movie_kinds": [{"kind": g.ONEP_MOVIE_KIND, "title": "Camera", "note": "as recorded: the sign is not flipped"}]  # the shared review of the corrected movie (_corrected_movie_review.html)
            + ([{"kind": g.ONEP_TRIM_KIND, "title": "Trimmed camera", "note": f"without the first {qc['trim'][g.PARAM_TRIM_FRAMES]} frames"}] if trimmed else []), "trimmed": trimmed,
            "pb_qc_plots": [{"kind": g.ONEP_MOVIE_KIND, "label": "Camera", "available": plot.exists()}]}  # the blueprint adds each plot's url


def step_log(settings: Settings, experiment_id: int, step_name: str) -> dict:
    """{text}: the end of the Slurm log of a step of the newest preprocessing run (the monitor copies it next to the run while the job runs). Raises ValueError for a step a 1P experiment does not
    have and FileNotFoundError when there is no log yet."""
    onep_experiment(settings, experiment_id)
    if step_name not in ONEP_PREPROCESSING_STEPS:
        raise ValueError(f"Unknown preprocessing step: {step_name}")
    run = run_repository.latest_run(settings, experiment_id, g.PREPROCESSING_STEP, status=None)
    path = None if run is None else path_for(PathKind.PREPROCESSING_STEP_LOG, run_dir(settings, int(run["id"]), bool(run["is_test"])), step=step_name)
    if path is None or not path.exists():
        raise FileNotFoundError("There is no log of this step yet: the cluster job has not started, or the app has not copied its log yet (it does while the job runs).")
    return {"text": path.read_text(encoding="utf-8", errors="replace")[-LOG_CHARS:]}


def onep_runs_page(settings: Settings, experiment_id: int) -> dict:
    """What the Runs tab shows: {exp, camera, runs (every real run of the experiment, newest first, as the run pages show them), active (a run is in progress), notes}."""
    exp = onep_experiment(settings, experiment_id)
    data = preprocessing_repository.preprocessing_page_data(settings, experiment_id)
    runs = [run_view(r, settings) for r in data["runs"] if not r["is_test"]]
    return {"exp": exp, "camera": read_onep_parameters(exp["source_path"]), "runs": runs, "active": any(r["status"] in ACTIVE_STATUSES for r in runs), "notes": data["notes"]}


def onep_run_page(settings: Settings, experiment_id: int, run_id: int) -> dict:
    """What the page of one run shows: the Runs tab data plus {run (as the run pages show it), stdout, stderr (their ends), steps (the Slurm job of each preprocessing step of the run)}.
    Raises ValueError when the run is not one of this 1P experiment."""
    page = onep_runs_page(settings, experiment_id)
    run = next((r for r in page["runs"] if int(r["id"]) == int(run_id)), None)
    if run is None:
        raise ValueError("This run does not belong to this experiment.")
    steps = [s for s in preprocessing_repository.preprocessing_page_data(settings, experiment_id)["steps"] if int(s["run_id"]) == int(run_id)]
    return {**page, "run": run, "active": run["status"] in ACTIVE_STATUSES, "stdout": run_stdout(run), "stderr": run_stderr(run), "steps": [{**s, "label": STEP_LABELS.get(s["step_name"], s["step_name"])} for s in steps]}


def decimate(values: np.ndarray, points: int, reduce: str) -> np.ndarray:
    """`values` cut into `points` equal stretches with the maximum or the mean of each (the whole array when it is shorter)."""
    if len(values) <= points:
        return np.asarray(values, dtype=np.float64)
    size = len(values) // points
    blocks = np.asarray(values[:size * points], dtype=np.float64).reshape(points, size)
    return blocks.max(axis=1) if reduce == "max" else blocks.mean(axis=1)


def laser_plot(settings: Settings, experiment_id: int, trimmed: bool = False, per_frame: bool = False) -> dict:
    """The laser waveform and the movie's mean intensity on one time axis, for the plot of the page: {seconds (movie duration), summary (laser_summary.json), time [s], digital, analog (or []),
    epochs [[start, stop] s], movie_time [s], movie_mean (the photobleaching-corrected mean of every frame; [] with a `warning` when the photobleaching QC trace is missing)}. Everything is
    read from the files of the laser sync and photobleaching steps (`trimmed`: of the trimmed movie and its laser waveform); the waveforms are cut to PLOT_POINTS points. Raises FileNotFoundError naming the
    step when the laser sync (the trim step) is missing. With `per_frame` the plot that moves the laser by hand gets every frame and nothing cut: also fps, frame_time [s], frame_digital and
    frame_analog (or []), and the movie's mean of every frame."""
    exp = onep_experiment(settings, experiment_id)
    source = exp["source_path"]
    laser = load_laser_sync(source, trimmed)
    arrays, summary = laser["arrays"], laser["summary"]
    rate = float(summary["ts_rate_hz"])
    n = len(arrays["digital"])
    points = min(PLOT_POINTS, n)
    out = {"seconds": summary["movie_seconds"], "summary": summary, "time": (np.arange(points) * (n // points) / rate).round(4).tolist(), "digital": decimate(arrays["digital"], points, "max").round(4).tolist(),
           "analog": decimate(arrays["analog"], points, "mean").round(4).tolist() if len(arrays["analog"]) else [],
           "epochs": [[round(float(a) / rate, 4), round(float(b) / rate, 4)] for a, b in zip(arrays["on_starts"], arrays["on_stops"])], "movie_time": [], "movie_mean": []}
    if per_frame:
        out.update(fps=summary["fps_measured"], frame_time=(arrays["movie_frame_edges"] / rate).round(5).tolist(), frame_digital=arrays["frame_digital"].round(3).tolist(),
                   frame_analog=arrays["frame_analog"].round(3).tolist() if len(arrays["frame_analog"]) else [])
    trace_path = path_for(PathKind.ONEP_PB_QC_TRACE, source)
    if not trace_path.exists():
        out["warning"] = f"The photobleaching QC trace ({trace_path.name}) is missing, so the intensity of the movie is not drawn: run the Photobleaching correction step again to write it."
        return out
    with np.load(trace_path) as trace:
        frames = np.asarray(trace["frame_idx"], dtype=np.int64) - int(summary["trimmed"])
        mean = np.asarray(trace["corrected_mean"], dtype=np.float64)
    mean, frames = mean[frames >= 0], frames[frames >= 0]  # the frames cut by the trim step are not in the movie
    step = 1 if per_frame else max(1, len(frames) // PLOT_POINTS)
    out["movie_time"] = (arrays["movie_frame_edges"][frames[::step]] / rate).round(4).tolist()
    out["movie_mean"] = mean[::step].round(3).tolist()
    return out
