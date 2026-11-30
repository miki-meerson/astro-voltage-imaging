"""The pages of the 1P experiments (app/services/onep.py): their list, add and browse, the page of one experiment with its preprocessing, and the laser waveform data. Everything lives under
/onep: nothing of the two-photon pages is used or changed."""
from __future__ import annotations

from pathlib import Path

from flask import jsonify, redirect, render_template, request, send_file, url_for

from app.db import experiment_repository as repo
from app.services.experiments import remove_experiment_from_registry
from app.services.onep import add_onep_experiment, confirm_onep_preprocessing, laser_plot, onep_experiment as find_onep_experiment, onep_list, onep_page, onep_run_page, onep_runs_page, start_onep_preprocessing, step_log, steps_to_run
from app.services.onep_rois import roi_trace_data, rois_group_data, rois_page, rois_reliable_data, rois_stable_data, start_onep_roi_traces, start_onep_rois
from app.services.onep_slm import slm_data, slm_spots
from app.services.onep_sta import sta_background_data, sta_group_data, sta_page, start_onep_sta
from app.services.runs import ACTIVE_STATUSES
from app.web.common import FlatBlueprint, get_settings, json_payload, movie_chunk_response, movie_meta_response
from app.web.security import browse_roots
from utils import globals_utils as g
from utils.file_utils import path_within
from utils.movie_utils import read_onep_parameters
from utils.onep_rois import DEFAULTS as ROI_SETTINGS
from utils.onep_sta import DEFAULTS as STA_SETTINGS
from utils.paths_utils import PathKind, path_for

bp = FlatBlueprint("onep", __name__, url_prefix="/onep")


def _error(title: str, exc: Exception, status: int = 400):
    return render_template("error.html", title=title, message=str(exc)), status


@bp.get("")
def onep_index():
    favorites_only = request.args.get("favorites") == "1"
    experiments, _ = onep_list(get_settings(), favorites_only)
    return render_template("onep_index.html", experiments=experiments, favorites_only=favorites_only, active=any(e["workflow_stage"] == repo.STAGE_PREPROCESSING_RUNNING for e in experiments), scan_parent=get_settings().scan_parent)


@bp.get("/browse")
def onep_browse():
    settings = get_settings()
    roots = [*settings.onep_roots, *browse_roots(settings)]
    if not request.args.get("path") and settings.onep_roots:  # no folder chosen yet: the data folders of the 1P experiments to start from
        return render_template("onep_browse.html", current=None, parent=None, dirs=settings.onep_roots)
    current = Path(request.args.get("path") or settings.scan_parent)
    if not path_within(current, *roots):
        return _error("Browse Failed", ValueError("This folder is outside the configured data roots."), 403)
    if not current.exists():
        current = settings.scan_parent
    if current.is_file():
        current = current.parent
    try:
        dirs = sorted([p for p in current.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    except OSError as exc:
        return _error("Browse Failed", exc)
    parent = current.parent if current.parent != current and path_within(current.parent, *roots) else None  # no ".." above the data roots
    return render_template("onep_browse.html", current=current, parent=parent, dirs=dirs)


@bp.post("/add")
def onep_add():
    settings = get_settings()
    try:
        onep_id = add_onep_experiment(request.form["path"].strip().strip('"'), settings)
        if request.form.get("run") == "1" and steps_to_run(onep_page(settings, onep_id)["exp"]["source_path"]):
            start_onep_preprocessing(settings, onep_id)
        return redirect(url_for("onep_experiment", onep_id=onep_id))
    except (ValueError, OSError) as exc:
        return _error("Add Failed", exc)


@bp.get("/<int:onep_id>")
def onep_experiment(onep_id):
    try:
        page = onep_page(get_settings(), onep_id)
    except ValueError as exc:
        return _error("Missing Experiment", exc, 404)
    active = page["run"] is not None and page["run"]["status"] in ACTIVE_STATUSES
    page["pb_qc_plots"] = [{**plot, "url": url_for("onep_photobleaching_plot", onep_id=onep_id)} for plot in page["pb_qc_plots"]]
    return render_template("onep_experiment.html", **page, active=active, missing_steps=steps_to_run(page["exp"]["source_path"]), notice=request.args.get("notice"))


@bp.get("/<int:onep_id>/runs")
def onep_runs(onep_id):
    try:
        page = onep_runs_page(get_settings(), onep_id)
    except ValueError as exc:
        return _error("Missing Experiment", exc, 404)
    return render_template("onep_runs.html", **page, status_filter=request.args.get("status", ""))


@bp.get("/<int:onep_id>/runs/<int:run_id>")
def onep_run_detail(onep_id, run_id):
    try:
        page = onep_run_page(get_settings(), onep_id, run_id)
    except ValueError as exc:
        return _error("Missing Run", exc, 404)
    return render_template("onep_run.html", **page)


@bp.get("/<int:onep_id>/sta")
def onep_sta_tab(onep_id):
    try:
        page = sta_page(get_settings(), onep_id, request.args.get("pre", type=float))
    except ValueError as exc:
        return _error("Missing Experiment", exc, 404)
    return render_template("onep_sta.html", **page, notice=request.args.get("notice"))


@bp.post("/<int:onep_id>/sta/run")
def onep_sta_run(onep_id):
    try:
        start_onep_sta(get_settings(), onep_id, {key: float(request.form[key]) for key in STA_SETTINGS if request.form.get(key) not in {None, ""}})
        return redirect(url_for("onep_sta_tab", onep_id=onep_id, notice="started"))
    except (ValueError, OSError) as exc:
        return _error("STA Failed", exc)


@bp.get("/<int:onep_id>/sta/group/<int:group>.json")
def onep_sta_group(onep_id, group):
    return json_payload(lambda: sta_group_data(get_settings(), onep_id, group))


@bp.get("/<int:onep_id>/sta/background.json")
def onep_sta_background(onep_id):
    return json_payload(lambda: sta_background_data(get_settings(), onep_id))


@bp.get("/<int:onep_id>/rois")
def onep_rois_tab(onep_id):
    try:
        page = rois_page(get_settings(), onep_id)
    except ValueError as exc:
        return _error("Missing Experiment", exc, 404)
    return render_template("onep_rois.html", **page, notice=request.args.get("notice"))


@bp.post("/<int:onep_id>/rois/run")
def onep_rois_run(onep_id):
    try:
        params = {key: request.form[key] if key == "source" else float(request.form[key]) for key in ROI_SETTINGS if request.form.get(key) not in {None, ""} and key in request.form}
        start_onep_rois(get_settings(), onep_id, params)
        return redirect(url_for("onep_rois_tab", onep_id=onep_id, notice="started"))
    except (ValueError, OSError) as exc:
        return _error("ROIs Failed", exc)


@bp.post("/<int:onep_id>/rois/traces/run")
def onep_roi_traces_run(onep_id):
    try:
        start_onep_roi_traces(get_settings(), onep_id)
        return redirect(url_for("onep_rois_tab", onep_id=onep_id, notice="traces"))
    except (ValueError, OSError) as exc:
        return _error("Traces Failed", exc)


@bp.get("/<int:onep_id>/rois/trace/<int:group>/<int:roi>.json")
def onep_roi_trace(onep_id, group, roi):
    return json_payload(lambda: roi_trace_data(get_settings(), onep_id, group, roi))


@bp.get("/<int:onep_id>/rois/reliable/<int:group>.json")
def onep_rois_reliable(onep_id, group):
    return json_payload(lambda: rois_reliable_data(get_settings(), onep_id, group))


@bp.get("/<int:onep_id>/rois/stable/<int:group>.json")
def onep_rois_stable(onep_id, group):
    return json_payload(lambda: rois_stable_data(get_settings(), onep_id, group))


@bp.get("/<int:onep_id>/rois/group/<int:group>.json")
def onep_rois_group(onep_id, group):
    return json_payload(lambda: rois_group_data(get_settings(), onep_id, group))


@bp.get("/<int:onep_id>/slm")
def onep_slm_tab(onep_id):
    try:
        exp = find_onep_experiment(get_settings(), onep_id)
        camera = read_onep_parameters(exp["source_path"])
    except ValueError as exc:
        return _error("Missing Experiment", exc, 404)
    return render_template("onep_slm.html", exp=exp, camera=camera, active=False)


@bp.get("/<int:onep_id>/slm.json")
def onep_slm(onep_id):
    return json_payload(lambda: slm_data(get_settings(), onep_id))


@bp.get("/<int:onep_id>/slm/spots.json")
def onep_slm_spots(onep_id):
    return json_payload(lambda: slm_spots(get_settings(), onep_id, request.args.get("percent", 99.5, type=float), request.args.get("dx", 0, type=int), request.args.get("dy", 0, type=int)))


@bp.post("/<int:onep_id>/run")
def onep_run(onep_id):
    try:
        step = request.form.get("step")
        params = {"pw_rigid": request.form["pw_rigid"] == "1"} if request.form.get("pw_rigid") in {"0", "1"} else {}  # as on the two-photon page
        if request.form.get("trimmed") not in {None, ""}:
            params["trimmed"] = max(0, int(request.form["trimmed"]))
        if request.form.get(g.PARAM_LASER_SOURCE) in {g.LASER_SOURCE_AUTO, g.LASER_SOURCE_MATLAB}:  # the laser sync step: which laser waveform
            params[g.PARAM_LASER_SOURCE] = request.form[g.PARAM_LASER_SOURCE]
        if request.form.get(g.PARAM_LASER_OFFSET) not in {None, ""}:  # the laser sync step, aligned by hand
            params[g.PARAM_LASER_OFFSET] = float(request.form[g.PARAM_LASER_OFFSET])
            if not abs(params[g.PARAM_LASER_OFFSET]) <= 3600:
                raise ValueError("The laser offset is a number of seconds between -3600 and 3600.")
        if request.form.get(g.PARAM_TRIM_FRAMES) not in {None, ""}:  # the optional trim step
            params[g.PARAM_TRIM_FRAMES] = int(request.form[g.PARAM_TRIM_FRAMES])
        start_onep_preprocessing(get_settings(), onep_id, [step] if step else None, params)
        return redirect(url_for("onep_experiment", onep_id=onep_id, notice="started"))
    except (ValueError, OSError) as exc:
        return _error("Preprocessing Failed", exc)


@bp.post("/<int:onep_id>/confirm")
def onep_confirm(onep_id):
    try:
        confirm_onep_preprocessing(get_settings(), onep_id)
        return redirect(url_for("onep_experiment", onep_id=onep_id, notice="confirmed"))
    except (ValueError, OSError) as exc:
        return _error("Confirm Failed", exc)


@bp.post("/<int:onep_id>/remove")
def onep_remove(onep_id):
    try:
        onep_page(get_settings(), onep_id)  # only a 1P experiment is removed from here
        remove_experiment_from_registry(onep_id, get_settings())
        return redirect(url_for("onep_index"))
    except (ValueError, OSError) as exc:
        return _error("Remove Failed", exc)


@bp.get("/<int:onep_id>/movie/meta")
def onep_movie_meta(onep_id):
    try:
        find_onep_experiment(get_settings(), onep_id)
    except ValueError as exc:
        return jsonify({"available": False, "message": str(exc)}), 404
    return movie_meta_response(onep_id)


@bp.get("/<int:onep_id>/movie/chunk")
def onep_movie_chunk(onep_id):
    try:
        find_onep_experiment(get_settings(), onep_id)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    return movie_chunk_response(onep_id)


@bp.get("/<int:onep_id>/photobleaching-qc.png")
def onep_photobleaching_plot(onep_id):
    try:
        plot = path_for(PathKind.ONEP_PB_QC_PLOT, find_onep_experiment(get_settings(), onep_id)["source_path"])
    except ValueError as exc:
        return _error("Missing Experiment", exc, 404)
    if not plot.exists():
        return _error("Missing Plot", FileNotFoundError(f"{plot.name} was not found. The photobleaching correction step writes it: run that step for this experiment."), 404)
    return send_file(plot, mimetype="image/png", max_age=300)


@bp.get("/<int:onep_id>/laser.json")
def onep_laser(onep_id):
    return json_payload(lambda: laser_plot(get_settings(), onep_id, request.args.get("trimmed") == "1", request.args.get("frames") == "1"))


@bp.get("/<int:onep_id>/steps/<step_name>/log.json")
def onep_step_log(onep_id, step_name):
    return json_payload(lambda: step_log(get_settings(), onep_id, step_name))
