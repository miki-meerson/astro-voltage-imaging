"""Shared plumbing for the route modules."""
from __future__ import annotations

from io import BytesIO

from flask import Blueprint, current_app, jsonify, request, send_file
from flask.blueprints import BlueprintSetupState

from app.db.experiment_repository import experiment_source_path
from app.services import polarity
from app.services.movies import first_frame, movie_chunk, movie_info, pb_movie_path
from utils import globals_utils as g
from utils.movie_utils import read_frame_rate, read_onep_parameters, read_pixel_size_um


class _FlatSetupState(BlueprintSetupState):
    """Register rules under their plain endpoint name ("neuron", not "neurons.neuron").

    The templates and the redirects use url_for("experiment_overview", ...) etc.; keeping the endpoint names
    unchanged means the split into blueprints does not touch any of them.
    """

    def add_url_rule(self, rule, endpoint=None, view_func=None, **options):
        if self.url_prefix is not None:
            rule = f"{self.url_prefix.rstrip('/')}/{rule.lstrip('/')}" if rule else self.url_prefix
        options.setdefault("subdomain", self.subdomain)
        if endpoint is None:
            endpoint = view_func.__name__
        defaults = self.url_defaults
        if "defaults" in options:
            defaults = dict(defaults, **options.pop("defaults"))
        self.app.add_url_rule(rule, endpoint, view_func, defaults=defaults, **options)


class FlatBlueprint(Blueprint):
    def make_setup_state(self, app, options, first_registration=False):
        return _FlatSetupState(self, app, options, first_registration)


def json_payload(action):
    """The json answer of a request that returns data: what `action()` returns, or {"message"} with the status of what went wrong (404: a file that a step has not made yet;
    400: anything else the user can act on)."""
    try:
        return jsonify(action())
    except FileNotFoundError as exc:
        return jsonify({"message": str(exc)}), 404
    except (ValueError, OSError, KeyError) as exc:
        return jsonify({"message": str(exc)}), 400


def get_settings():
    """The Settings object of the running app (set once in create_app)."""
    return current_app.config["SETTINGS"]


def pixel_size_context() -> dict:
    """What every page of an experiment is given for its scale bars: {pixel_um: the size of one recorded pixel in micrometres (read once per experiment from Experiment.xml), pixel_um_error:
    why it could not be read, else ''}. A page that is not about one experiment gets neither. Without a pixel size the pages show pixels and the banner says what is missing."""
    experiment_id = (request.view_args or {}).get("experiment_id")
    source_path = None if experiment_id is None else experiment_source_path(get_settings(), experiment_id)
    if source_path is None:
        return {}
    try:
        return {"pixel_um": read_pixel_size_um(source_path), "pixel_um_error": ""}
    except ValueError as exc:
        return {"pixel_um": None, "pixel_um_error": f"{exc} Distances and scale bars are shown in pixels until then."}


def _movie_of(experiment_id: int):
    """(movie file, frame rate, flip the sign, the frame the movie starts at, error response) of ?kind= of the experiment; the error response is None when all is well."""
    kind = request.args.get("kind", "astro")
    source_path = experiment_source_path(get_settings(), experiment_id)
    if source_path is None:
        return None, None, None, None, (jsonify({"available": False, "error": "Experiment not found.", "message": "Experiment not found."}), 404)
    path = pb_movie_path(source_path, kind)
    if path is None:
        return None, None, None, None, (jsonify({"available": False, "error": "Unknown movie type.", "message": "Unknown movie type."}), 400)
    if not path.exists():
        message = f"{path.name} was not found. The photobleaching correction step writes it: rerun that step for this experiment."
        return None, None, None, None, (jsonify({"available": False, "error": message, "message": message}), 404)
    try:
        first = first_frame(source_path, kind)
    except FileNotFoundError as exc:
        return None, None, None, None, (jsonify({"available": False, "error": str(exc), "message": str(exc)}), 404)
    fps = read_onep_parameters(source_path)["fps"] if kind in (g.ONEP_MOVIE_KIND, g.ONEP_TRIM_KIND) else read_frame_rate(source_path)  # a 1P experiment's frame rate is a float: at 500 fps the integer drifts
    return path, fps, polarity.flip_for_kind(kind), first, None


def movie_meta_response(experiment_id: int):
    """JSON description of a corrected movie (?kind=astro|neuron): size, frame count, frame rate, contrast and the number of frames per chunk."""
    path, fps, flip, first, error = _movie_of(experiment_id)
    if error:
        return error
    try:
        return jsonify(movie_info(path, fps, flip, first))
    except (ValueError, OSError) as exc:
        return jsonify({"available": False, "message": str(exc)}), 400


def movie_chunk_response(experiment_id: int):
    """One chunk of frames of a corrected movie (?kind, ?chunk) as raw 8-bit values: the page plays the movie by asking for chunk after chunk."""
    path, fps, flip, first, error = _movie_of(experiment_id)
    if error:
        return error
    try:
        data = movie_chunk(path, fps, flip, request.args.get("chunk", 0, type=int), first)
    except (ValueError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400
    return send_file(BytesIO(data), mimetype="application/octet-stream", max_age=3600)
