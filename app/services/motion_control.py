"""The motion control of a cell, for the Motion tab: what the motion regression says about it, read from the saved results of the control steps (never from a movie).

Three saved results are used: the R^2 map of the motion regression (how much of every pixel's signal motion explains), the comparison of the clusters of the hypothesis before and after the
regression (the motion comparison step), and the traces in it. A missing one is a FileNotFoundError saying which step makes it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from app.db import run_repository
from app.services import caches, polarity
from app.services.runs import ACTIVE_STATUSES, motion_sta_steps, run_dir, step_status
from app.settings import Settings
from utils import globals_utils as g
from utils.border import experiment_border_margins, valid_mask
from utils.file_utils import read_json
from utils.hypotheses import hypothesis_name, motion_sta_step, sta_step
from utils.movie_utils import read_frame_rate
from utils.paths_utils import PathKind, path_for

HISTOGRAM_BINS = 50
STATUS_ORDER = {status: number for number, status in enumerate(g.MOTION_STATUSES)}
RESULT_ORDER = {g.ALL_GROUP: 0, g.ANATOMY_GROUP: 1}  # the other result types (the anatomy parts) follow, in name order


def _newest_file(settings: Settings, experiment_id: int, step: str, kind: PathKind, label: str, **fields) -> tuple[Path, dict]:
    """(the file of `kind` in the newest completed run of `step`, that run's row). Raises FileNotFoundError saying which step to run when there is no such run or file."""
    run = run_repository.latest_run(settings, experiment_id, step)
    path = None if run is None else path_for(kind, run_dir(settings, int(run["id"]), bool(run["is_test"])), **fields)
    if path is None or not path.exists():
        raise FileNotFoundError(f"The {label} of this experiment is missing. Run the {label} step to make it.")
    return path, run


def _mtime(path: Path) -> int | None:
    """The modification time of a file in ns, None when it does not exist (a cache key that changes when the file does)."""
    return int(path.stat().st_mtime_ns) if path.exists() else None


def motion_comparison(settings: Settings, experiment_id: int, step: str) -> dict:
    """The saved comparison of the hypothesis `step` (see utils/motion_comparison.py), with `stale` set to a sentence when the STA runs it was made from are no longer the newest completed ones.
    Raises FileNotFoundError when the hypothesis has no motion control or the comparison has not been made."""
    name = hypothesis_name(step)
    if motion_sta_step(name) not in motion_sta_steps():
        raise FileNotFoundError(f"The hypothesis '{name}' has no motion control (set motion_control: true for it in the hypothesis catalogue).")
    path, _ = _newest_file(settings, experiment_id, g.MOTION_COMPARISON_STEP, PathKind.MOTION_COMPARISON, "motion comparison", hypothesis=name)
    key = (str(path), int(path.stat().st_mtime_ns))
    saved = caches.MOTION_COMPARISON.get(key)
    if saved is None:
        saved = read_json(path, "The motion comparison")
        caches.MOTION_COMPARISON.put(key, saved)
    newest = {kind: run_repository.latest_run(settings, experiment_id, kind_step) for kind, kind_step in (("original_run", sta_step(name)), ("twin_run", motion_sta_step(name)))}
    folders = {kind: None if run is None else run_dir(settings, int(run["id"]), bool(run["is_test"])) for kind, run in newest.items()}
    stale = any(folder is None or folder.name != saved[kind] for kind, folder in folders.items())
    if not stale:  # the twin must also be the twin of the newest original run and of the newest motion regression (a twin made before they were written down is taken as it is)
        made_from = caches.MOTION_TWIN_SOURCES.get(str(folders["twin_run"]))
        if made_from is None:  # a finished run's files do not change: read once
            made_from = read_json(path_for(PathKind.STA_JOB_PARAMS_EFFECTIVE, folders["twin_run"]), "The job settings of the motion-regressed run", default={})
            caches.MOTION_TWIN_SOURCES.put(str(folders["twin_run"]), made_from)
        regression = run_repository.latest_run(settings, experiment_id, g.MOTION_REGRESSION_STEP)
        newest_names = {"original_run": folders["original_run"].name, "motion_regression_run": None if regression is None else run_dir(settings, int(regression["id"]), bool(regression["is_test"])).name}
        stale = any(made_from.get(key) and Path(made_from[key]).name != name for key, name in newest_names.items())
    return {**saved, "stale": "The STA runs or the motion regression of this hypothesis were rerun after this comparison was made: run the motion-regressed STA and the comparison again." if stale else None}


def motion_r2(settings: Settings, experiment_id: int, source_path: str) -> dict:
    """The R^2 map of the newest completed motion regression (the variant the twin STA ran on) of the experiment folder `source_path`, with the pixels the STA analyses, the histogram and the summary
    of those pixels: {run, run_id, r2 (rows x columns), valid (rows x columns), hist: {edges, counts}, summary: {r2_mean, r2_median, r2_p90, r2_max}}. The border that the registration moved in is
    left out (utils/border.py): its pixels follow the shifts, and the STA leaves them out too. Raises FileNotFoundError when the regression has not been run."""
    path, run = _newest_file(settings, experiment_id, g.MOTION_REGRESSION_STEP, PathKind.MOTION_REGRESSION_RESULT, "motion regression", variant=g.MOTION_REGRESSION_TWIN_VARIANT)
    key = (str(path), _mtime(path), _mtime(path_for(PathKind.MC_SHIFTS, source_path)), _mtime(path_for(PathKind.EXCLUDED_SEGMENTS, source_path)))  # the border comes from the shifts of the frames outside the excluded segments
    found = caches.MOTION_R2.get(key)
    if found is None:
        with np.load(path) as saved:
            r2 = np.asarray(saved["r2"], dtype=np.float32)
        frames = int(read_json(path_for(PathKind.MOTION_REGRESSION_SUMMARY, path.parent), "The motion regression summary")["frames"])
        valid = valid_mask(r2.shape, experiment_border_margins(source_path, frames), 1)
        inside = r2[valid]
        counts, edges = np.histogram(inside, bins=HISTOGRAM_BINS, range=(0.0, max(0.1, float(np.ceil(inside.max() * 20) / 20))))
        found = {"r2": r2, "valid": valid, "hist": {"edges": [round(float(v), 4) for v in edges], "counts": [int(v) for v in counts]},
                 "summary": {"r2_mean": float(inside.mean()), "r2_median": float(np.median(inside)), "r2_p90": float(np.percentile(inside, 90)), "r2_max": float(inside.max())}}
        caches.MOTION_R2.put(key, found)
    return {**found, "run": path.parent.name, "run_id": int(run["id"])}


def motion_control_steps(settings: Settings, experiment_id: int) -> list[dict]:
    """The steps of the control for the Overview: [{name, note, status, action}], the status being the newest run's ('not_run' when none); [] when no hypothesis has the control. The twins count as one step: running when any of them is,
    failed when any failed and none runs, completed when all are, else not run."""
    if not motion_sta_steps():  # no hypothesis has the motion control: the regression is not a step of the pipeline either
        return []
    twins = [step_status(settings, experiment_id, twin)["status"] for twin in motion_sta_steps()]
    if any(status in ACTIVE_STATUSES for status in twins):
        twin_status = next(status for status in twins if status in ACTIVE_STATUSES)
    elif "failed" in twins:
        twin_status = "failed"
    else:
        twin_status = "completed" if twins and set(twins) == {"completed"} else "not_run"
    return [
        {"name": "Motion regression", "note": "How much of every pixel's astro signal motion explains, and the astro movie with that taken out", "action": "run-motion-regression",
         "status": step_status(settings, experiment_id, g.MOTION_REGRESSION_STEP)["status"]},
        {"name": "Motion-regressed STA", "note": "The STA of each hypothesis with the motion control, again on the cleaned movie", "action": "run-motion-sta", "status": twin_status},
        {"name": "Motion comparison", "note": "Which clusters stay, weaken or are lost with the motion regressed out", "action": "run-motion-comparison",
         "status": step_status(settings, experiment_id, g.MOTION_COMPARISON_STEP)["status"]},
    ]


def cluster_key(result_type: str, sign: str, p: float, mass: float) -> tuple:
    """What identifies a cluster of a cell's STA result in the comparison: its result type, sign, p and mass (the values are the same numbers in the cell's result and in the comparison made
    from it)."""
    return (str(result_type), str(sign), round(float(p), 9), round(float(mass), 6))


def usable_comparison(settings: Settings, experiment_id: int, step: str) -> tuple[dict | None, str | None]:
    """(the comparison the statistics leave the lost clusters out by, a sentence saying why they are not left out). (None, None): the hypothesis has no motion control or no comparison was made yet,
    so there is nothing to say. (None, sentence): the comparison was made against older runs, or it cannot be read."""
    try:
        comparison = motion_comparison(settings, experiment_id, step)
    except FileNotFoundError:  # no motion control for the hypothesis, or no comparison yet
        return None, None
    except ValueError as exc:
        return None, f"The motion comparison of this hypothesis cannot be read ({exc}), so the lost clusters are counted. Run the motion comparison again."
    if comparison["stale"]:
        return None, comparison["stale"] + " Until then the lost clusters are counted."
    return comparison, None


def lost_cluster_keys(settings: Settings, experiment_id: int, step: str) -> frozenset | None:
    """The clusters of the hypothesis `step` that the motion regression lost, as (cell, *cluster_key) of each, for the statistics to leave out. None when there is nothing to leave out: the
    hypothesis has no motion control, no comparison was made, or it cannot be trusted (usable_comparison says why)."""
    comparison, _ = usable_comparison(settings, experiment_id, step)
    if comparison is None:
        return None
    return frozenset((int(r["cell"]), *cluster_key(r["result_type"], r["sign"], r["original"]["p"], r["original"]["mass"])) for r in comparison["clusters"] if r["status"] == g.MOTION_LOST)


def without_lost(clusters: list[dict], lost: frozenset | None) -> list[dict]:
    """The clusters (records with cell, result_type, sign, p and mass) that are not in `lost` (see lost_cluster_keys): the same list when nothing is lost."""
    if not lost:
        return clusters
    return [c for c in clusters if (int(c["cell"]), *cluster_key(c["result_type"], c["sign"], c["p"], c["mass"])) not in lost]


def cluster_motion_status(settings: Settings, neuron_row, step: str) -> dict[tuple, dict]:
    """What became of each cluster the cell has in the original run: {cluster_key: {status, regressed}} where `regressed` is {t, trace}, the trace after the motion regression (its twin cluster's, or
    the trace over its footprint when it was lost), None when there is none. {} when there is no comparison to read, or it was made against older runs: no cluster is labelled then."""
    try:
        records, comparison = cell_comparison_clusters(settings, neuron_row, step)
    except FileNotFoundError:  # no motion control for the hypothesis, or no comparison yet
        return {}
    if comparison["stale"]:
        return {}
    statuses = {}
    for record in records:
        if record["original"] is not None:
            after = record["twin"] or record.get("regressed")
            statuses[cluster_key(record["result_type"], record["sign"], record["original"]["p"], record["original"]["mass"])] = {
                "status": record["status"], "regressed": None if after is None else {"t": after["t"], "trace": after["trace"]}}
    return statuses


def cell_comparison_clusters(settings: Settings, neuron_row, step: str) -> tuple[list[dict], dict]:
    """(the records of the comparison that belong to the cell, the whole comparison), in display order: result type, then what became of the cluster."""
    comparison = motion_comparison(settings, int(neuron_row["experiment_id"]), step)
    records = [r for r in comparison["clusters"] if int(r["cell"]) == int(neuron_row["pipeline_neuron_id"])]
    return sorted(records, key=lambda r: (RESULT_ORDER.get(r["result_type"], 2), r["result_type"], STATUS_ORDER[r["status"]], (r["original"] or r["twin"])["first_rel"])), comparison


def cell_motion_control(settings: Settings, neuron_row, step: str) -> dict:
    """What the Motion tab shows of the control for one cell, as plain numbers for the page to draw: {hypothesis, stale, run_id, regression: {r2_mean, r2_median, r2_p90, r2_max}, hist: {edges, counts},
    counts: {status: clusters of the cell}, fps, clusters: [{result_type, polarity, status, mass_ratio, iou, r2, candidate, original, twin}]} where original / twin hold {t, trace, p, n_px, mass} (None when the run has no such
    cluster; a lost cluster's twin is its trace after the regression, with no p, pixels or mass) and candidate is what the twin's test found where a lost cluster was (see utils/motion_comparison.py). Raises FileNotFoundError when the regression or the comparison has not been made, ValueError when the shapes do not fit."""
    experiment_id = int(neuron_row["experiment_id"])
    records, comparison = cell_comparison_clusters(settings, neuron_row, step)
    regression = motion_r2(settings, experiment_id, neuron_row["source_path"])
    clusters = []
    r2 = regression["r2"]
    for record in records:
        pixels = record["original"] or record["twin"]  # the pixels of the cluster: full-resolution ones of the same field as the map
        ys, xs = np.asarray(pixels["ys"], dtype=int), np.asarray(pixels["xs"], dtype=int)
        if ys.max() >= r2.shape[0] or xs.max() >= r2.shape[1]:
            raise ValueError(f"A cluster reaches outside the R2 map ({r2.shape[0]} x {r2.shape[1]} pixels): the map and the STA runs are of different movies.")
        after = record["twin"] or (record.get("regressed") and {**record["regressed"], "p": None, "n_px": None, "mass": None})  # a lost cluster has no twin: its trace with the motion regressed out stands in
        shown = {"original": {key: record["original"][key] for key in ("t", "trace", "p", "n_px", "mass")} if record["original"] else None,
                 "twin": {key: after[key] for key in ("t", "trace", "p", "n_px", "mass")} if after else None}
        clusters.append({"result_type": record["result_type"], "polarity": polarity.polarity_from_sign(record["sign"]), "status": record["status"], "mass_ratio": record["mass_ratio"], "iou": record["iou"],
                         "r2": round(float(r2[ys, xs].mean()), 4), "candidate": record.get("candidate"), **shown})
    counts = {status: sum(1 for c in clusters if c["status"] == status) for status in STATUS_ORDER}
    return {"hypothesis": comparison["hypothesis"], "stale": comparison["stale"], "run_id": regression["run_id"], "regression": regression["summary"], "hist": regression["hist"], "counts": counts,
            "fps": read_frame_rate(neuron_row["source_path"]), "clusters": clusters}
