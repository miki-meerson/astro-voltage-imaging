"""What the saved results of a hypothesis say, for the experiment pages: one summary per hypothesis (settings, the status of its newest run, and
the numbers of its newest completed run: cells tested, spikes used, cells with a significant cluster, how many are expected by chance), the flags
of every cell, and the anatomy clusters of the experiment. Reads saved files only.

Every count of clusters here is of the clusters that were kept: for a hypothesis with the motion control and a comparison made against its newest runs, the clusters the motion regression lost
(app/services/motion_control.py) are not counted, and a cell that lost all its clusters is a cell without clusters. The clusters that only the motion-regressed run has are not counted at all.
"""
from __future__ import annotations

import json
from collections import Counter

import pandas as pd

from app.db import run_repository
from app.services import caches, motion_control
from app.services.runs import default_sta_step, hypothesis_for, run_dir, sta_steps, steps_needed
from utils import globals_utils as g
from utils.distinct_clusters import distinct_cluster_count
from utils.file_utils import read_json
from utils.delay_distance import delay_distance_stats
from utils.hypotheses import hypothesis_name, motion_sta_step, sta_step
from utils.output_errors import missing_output_message
from utils.sta_stats_utils import significant_fraction
from utils.paths_utils import PathKind, path_for, sta_dir_of_run
from utils.roi_groups import fold_anatomy_parts, part_of_anatomy_group

COUNT_ALL = "total"  # the choice of the clusters panel that adds the clusters of every result type


def completed_sta_run(settings, experiment_id: int, step: str) -> tuple[dict, str]:
    """The newest completed run of an STA step and the folder of its results (<run>/sta_algorithm_home/sta-analysis). Raises when there is none."""
    run = run_repository.latest_run(settings, int(experiment_id), step)
    if run is None:
        raise FileNotFoundError(f"No completed run of hypothesis '{hypothesis_name(step)}' for this experiment: run the analysis for it first.")
    return run, sta_dir_of_run(run_dir(settings, int(run["id"]), bool(run["is_test"])))


def kept_table(sta_dir, lost: frozenset | None) -> pd.DataFrame:
    """The summary table of an STA run with the anatomy result of every part of a merged ROI folded into the cell's one anatomy result, and the clusters in `lost` (the keys of
    motion_control.lost_cluster_keys) taken out of n_significant_clusters: a cell that lost all its clusters is a cell without clusters. `lost` None: the table as the job wrote it."""
    table = pd.read_csv(path_for(PathKind.STA_SUMMARY_CSV, sta_dir))
    if lost:
        taken = Counter((cell, result_type) for cell, result_type, *_ in lost)
        rows = [(int(cell), str(group)) for cell, group in zip(table["cell_id"], table["spike_group"])]
        remaining = table["n_significant_clusters"].fillna(0) - [taken.get(row, 0) for row in rows]
        if not set(taken) <= set(rows) or (remaining < 0).any():
            raise ValueError("The motion comparison lost clusters that the summary table of this STA run does not have: the comparison does not belong to this run. Run the motion comparison again.")
        table["n_significant_clusters"] = remaining
    return fold_anatomy_parts(table)


def used_parameters(run: dict, sta_dir) -> dict:
    """What the STA job really used (its used-parameters file)."""
    return read_json(path_for(PathKind.STA_USED_PARAMETERS_JSON, sta_dir), "The STA used-parameters file", missing=missing_output_message("The used-parameters file", run["id"]))


def tested_cells(rows: pd.DataFrame, used: dict) -> pd.DataFrame:
    """The rows of the cells that were tested: not skipped, with at least the minimum number of spikes."""
    return rows[(rows["n_peaks"] >= int(used["min_spikes_for_cluster"])) & (rows["status"].astype(str) != "skipped")]


def _result_type_summary(rows: pd.DataFrame, used: dict) -> dict:
    """The numbers of one result type: `rows` = the summary csv rows of that spike group (one per cell), `used` = the parameters the job used."""
    min_spikes = int(used["min_spikes_for_cluster"])
    alpha = float(used["cluster_alpha"])
    skipped = rows["status"].astype(str) == "skipped"
    enough = rows["n_peaks"] >= min_spikes
    tested = tested_cells(rows, used)
    n_sig = int((tested["n_significant_clusters"].fillna(0) > 0).sum())
    result = {
        "cells_in_run": int(len(rows)), "cells_tested": int(len(tested)), "cells_few_spikes": int((~enough).sum()), "cells_skipped": int(skipped.sum()),
        "spikes_median": float(tested["n_peaks"].median()) if len(tested) else None,
        "spikes_removed_by_silence": int((rows["n_peaks_before_silence"] - rows["n_peaks"]).sum()),
        "cells_significant": n_sig, "cells_expected_by_chance": len(tested) * alpha,
        "p_versus_chance": significant_fraction(n_sig, len(tested), alpha)["p_vs_chance"],
    }
    if g.MOTION_STATUS_COLUMN in tested:
        result["cells_significant_motion_suspected"] = int(((tested["n_significant_clusters"].fillna(0) > 0) & (tested[g.MOTION_STATUS_COLUMN] == g.MOTION_SUSPECTED)).sum())
    return result


def _pooled_summary(rows: pd.DataFrame) -> dict:
    """The one test of a pooled hypothesis (all cells' spikes as one list of events): {pooled, spikes, clusters, significant_clusters, motion, motion_p}."""
    row = rows.iloc[0]
    return {
        "pooled": True, "spikes": int(row["n_peaks"]), "clusters": int(row["n_clusters"]), "significant_clusters": int(row["n_significant_clusters"]),
        "motion": str(row[g.MOTION_STATUS_COLUMN]) if g.MOTION_STATUS_COLUMN in rows else g.MOTION_NOT_TESTED,
        "motion_p": float(row["motion_p"]) if "motion_p" in rows and pd.notna(row["motion_p"]) else None,
    }


def _merged_summary(table: pd.DataFrame, used: dict, clusters: int | None) -> dict:
    """The numbers of a hypothesis over all its result types (`table`: the folded summary table): a cell counts once however many result types tested it, and is significant when it has a (kept)
    cluster in any of them. `clusters`: the clusters that are not the same cluster found by two result types (None when they cannot be counted). The chance of a significant cell is the chance that
    at least one of the k result types gives a cluster by chance, 1 - (1 - alpha)^k, as if they were independent (they are not, so it is the upper limit)."""
    min_spikes, alpha = int(used["min_spikes_for_cluster"]), float(used["cluster_alpha"])
    by_cell = table.groupby("cell_id")
    spikes, before = by_cell["n_peaks"].max(), by_cell["n_peaks_before_silence"].max()
    tested = tested_cells(table, used)
    tested_ids = sorted(set(tested["cell_id"]))
    significant = tested[tested["n_significant_clusters"].fillna(0) > 0]
    types_tested = int(tested["spike_group"].astype(str).nunique())
    rate = 1 - (1 - alpha) ** max(types_tested, 1)
    result = {
        "cells_in_run": int(len(spikes)), "cells_tested": len(tested_ids), "cells_few_spikes": int((spikes < min_spikes).sum()),
        "cells_skipped": int(by_cell["status"].apply(lambda status: bool((status.astype(str) == "skipped").all())).sum()),
        "spikes_median": float(spikes[tested_ids].median()) if tested_ids else None, "spikes_removed_by_silence": int((before - spikes).sum()),
        "cells_significant": int(significant["cell_id"].nunique()), "result_types_tested": types_tested, "chance_rate": rate, "cells_expected_by_chance": len(tested_ids) * rate,
        "p_versus_chance": significant_fraction(int(significant["cell_id"].nunique()), len(tested_ids), rate)["p_vs_chance"], "clusters": clusters,
    }
    if g.MOTION_STATUS_COLUMN in tested:
        result["cells_significant_motion_suspected"] = int(significant.loc[significant[g.MOTION_STATUS_COLUMN] == g.MOTION_SUSPECTED, "cell_id"].nunique())
    return result


def _distinct_clusters(sta_dir, lost: frozenset | None) -> int | None:
    """The clusters of an STA run, the lost ones left out, that are not the same cluster found by two result types (utils/distinct_clusters.py); None when the run has no cluster map summary.
    The summary is big, so only the count is kept in memory."""
    path = path_for(PathKind.CLUSTER_MAP_SUMMARY, sta_dir)
    if not path.exists():
        return None
    key = (str(path), int(path.stat().st_mtime_ns), hash(lost))
    count = caches.DISTINCT_CLUSTERS.get(key)
    if count is None:
        count = distinct_cluster_count(motion_control.without_lost(read_json(path, "The cluster map summary")["clusters"], lost))
        caches.DISTINCT_CLUSTERS.put(key, count)
    return count


def hypothesis_results(settings, experiment_id: int, step: str) -> dict:
    """The numbers of the newest completed run of one hypothesis, all its result types together: {run_id, pooled, n_result_types, stats (a pooled hypothesis: its one test; else see
    _merged_summary), motion_filtered (the clusters the motion regression lost are left out), motion_warning (why they are not, when a comparison exists but cannot be used; else None), clusters_lost, group_test (when the group test job has run), excluded_segments (the [start, end)
    frames left out of the analysis when it ran; [] for a run made before that could be set)}."""
    run, sta_dir = completed_sta_run(settings, experiment_id, step)
    lost = motion_control.lost_cluster_keys(settings, experiment_id, step)
    table = kept_table(sta_dir, lost)
    used = used_parameters(run, sta_dir)
    pooled = hypothesis_for(step).pool_cells
    stats = _pooled_summary(table) if pooled else _merged_summary(table, used, _distinct_clusters(sta_dir, lost))
    group_test = read_json(path_for(PathKind.GROUP_TEST, sta_dir), "The real-vs-fake group test", default=None)
    return {"run_id": int(run["id"]), "pooled": pooled, "n_result_types": 1 if pooled else int(table["spike_group"].astype(str).nunique()), "stats": stats,
            "motion_filtered": lost is not None, "motion_warning": motion_control.usable_comparison(settings, experiment_id, step)[1], "clusters_lost": len(lost or ()), "group_test": group_test, "excluded_segments": used.get("excluded_segments", [])}


def result_type_results(settings, experiment_id: int, step: str, kept_only: bool = True) -> dict[str, dict]:
    """The numbers of the newest completed run of a hypothesis, one entry per result type ({name: numbers}); a pooled hypothesis has one test. `kept_only` False: the table as the job wrote it,
    with the clusters the motion regression lost."""
    run, sta_dir = completed_sta_run(settings, experiment_id, step)
    table = kept_table(sta_dir, motion_control.lost_cluster_keys(settings, experiment_id, step) if kept_only else None)
    used = used_parameters(run, sta_dir)
    pooled = hypothesis_for(step).pool_cells
    return {str(name): _pooled_summary(rows) if pooled else _result_type_summary(rows, used) for name, rows in table.groupby(table["spike_group"].astype(str))}


def hypothesis_motion_control(settings, experiment_id: int, name: str) -> dict:
    """The hypothesis `name` before and after the motion regression, a row per result type (the anatomy of every part of a merged ROI counted as one): {name, stale, rows: [{result_type,
    cells_tested, significant_original, significant_regressed, kept, weakened, lost, new}]}. The original numbers are those of the run as it was, with the clusters the regression lost.
    Raises FileNotFoundError when a result is missing."""
    comparison = motion_control.motion_comparison(settings, experiment_id, sta_step(name))
    original = result_type_results(settings, experiment_id, sta_step(name), kept_only=False)
    twin = result_type_results(settings, experiment_id, motion_sta_step(name), kept_only=False)  # the twin's own clusters: the lost ones are those of the original run
    counts: dict[str, dict[str, int]] = {}
    for kind, by_status in comparison["counts"].items():
        if kind != g.MOTION_ALL_TYPES:
            folded = g.ANATOMY_GROUP if part_of_anatomy_group(kind) is not None else kind
            counts[folded] = {status: counts.get(folded, {}).get(status, 0) + number for status, number in by_status.items()}
    rows = [{"result_type": kind, "cells_tested": original[kind].get("cells_tested"), "significant_original": original[kind].get("cells_significant"),
             "significant_regressed": twin[kind].get("cells_significant") if kind in twin else None, **counts.get(kind, {status: 0 for status in motion_control.STATUS_ORDER})} for kind in original]
    return {"name": name, "stale": comparison["stale"], "rows": rows}


def waiting_for(settings, experiment_id: int, run: dict) -> list[str]:
    """The steps a waiting run still waits for."""
    needed = steps_needed(run["step"], json.loads(run["parameters_json"]))
    return sorted(needed - run_repository.steps_with_status(settings, experiment_id, ("completed",)))


def hypothesis_status(settings, experiment_id: int, step: str) -> dict:
    """One hypothesis without its results: name, description, settings, the status of its newest run (or 'not_run'), the run id and, for a
    waiting run, the feeding steps it still waits for."""
    hypothesis = hypothesis_for(step)
    newest = run_repository.latest_run(settings, int(experiment_id), step, status=None)
    waits_for = waiting_for(settings, experiment_id, newest) if newest and newest["status"] == "waiting" else []
    return {"name": hypothesis.name, "step": step, "description": hypothesis.description, "settings": hypothesis.settings(), "pool_cells": hypothesis.pool_cells,
            "status": newest["status"] if newest else "not_run", "run_id": int(newest["id"]) if newest else None, "waiting_for": waits_for}


def hypothesis_summary(settings, experiment_id: int, step: str) -> dict:
    """hypothesis_status plus, when a run completed, its results. A rerun in progress shows its own status next to the results of the earlier run."""
    summary = {**hypothesis_status(settings, experiment_id, step), "results": None}
    if run_repository.latest_run(settings, int(experiment_id), step) is not None:  # some run of this hypothesis completed
        try:
            summary["results"] = hypothesis_results(settings, experiment_id, step)
        except FileNotFoundError:
            summary["results_warning"] = missing_output_message("The summary table", summary["run_id"])
    return summary


def hypothesis_summaries(settings, experiment_id: int) -> list[dict]:
    """The summary of every hypothesis of the catalogue, in catalogue order."""
    return [hypothesis_summary(settings, experiment_id, step) for step in sta_steps()]


def chosen_step(name: str | None) -> str:
    """The STA step of the hypothesis named in the address (?h=): the default hypothesis when none is named. Raises for a name not in the catalogue."""
    if not name:
        return default_sta_step()
    step = sta_step(name)
    if step not in sta_steps():
        raise ValueError(f"Unknown hypothesis '{name}'. The hypotheses are: {', '.join(hypothesis_name(s) for s in sta_steps())}.")
    return step


def cell_table(settings, experiment_id: int, step: str) -> dict:
    """The flags of every cell of the newest completed run of a hypothesis, from its summary csv: {run_id, motion_filtered, motion_warning (see hypothesis_results), cells: {cell: {spikes, spikes_before (before the
    silence rule), clusters (the kept ones), clusters_total (all that were found; more than `clusters` when the motion regression lost some), significant, anatomy, motion}}}. clusters: the
    significant clusters over all result types; significant: a (kept) cluster in any result type; anatomy: in the anatomy result type. Raises FileNotFoundError when the hypothesis has no
    completed run."""
    run, sta_dir = completed_sta_run(settings, experiment_id, step)
    lost = motion_control.lost_cluster_keys(settings, experiment_id, step)
    csv = path_for(PathKind.STA_SUMMARY_CSV, sta_dir)
    stat = csv.stat()
    key = (int(run["id"]), int(stat.st_mtime_ns), int(stat.st_size), hash(lost))
    warning = motion_control.usable_comparison(settings, experiment_id, step)[1]  # not in the cached table: it says why a filter is missing, and the key is the same with or without one
    cached = caches.STA_CELL_TABLE.get(key)
    if cached is not None:
        return {**cached, "motion_warning": warning}
    table = kept_table(sta_dir, lost)
    table["significant"] = table["n_significant_clusters"].fillna(0) > 0
    lost_by_cell = Counter(cell for cell, *_ in lost or ())
    cells = {}
    for cell, rows in table.groupby("cell_id"):
        kept = int(rows["n_significant_clusters"].fillna(0).sum())
        cells[int(cell)] = {
            "spikes": int(rows["n_peaks"].max()), "spikes_before": int(rows["n_peaks_before_silence"].max()), "clusters": kept, "clusters_total": kept + lost_by_cell.get(int(cell), 0),
            "significant": bool(rows["significant"].any()), "anatomy": bool(rows.loc[rows["spike_group"].astype(str) == g.ANATOMY_GROUP, "significant"].any()),
            "motion": str(rows[g.MOTION_STATUS_COLUMN].iloc[0]) if g.MOTION_STATUS_COLUMN in rows else g.MOTION_NOT_TESTED,
        }
    result = {"run_id": int(run["id"]), "motion_filtered": lost is not None, "cells": cells}
    caches.STA_CELL_TABLE.put(key, result)
    return {**result, "motion_warning": warning}


def cluster_counts(settings, experiment_id: int, step: str) -> dict:
    """The number of spikes and of significant clusters of every tested cell of the newest completed run of a hypothesis, for the "Clusters vs. spikes" panel: {available, run_id, result_types, count_all (the name of the added-up choice),
    cells: [{cell, spikes (the most any result type used), clusters: {result type: number}, motion}], stats: {choice: {n, rho, p (Spearman), slope, intercept, slope_p} or None} for the choice
    COUNT_ALL (the clusters of every result type added up) and for each result type}. Cells with fewer spikes than the run needs, or skipped, were not tested and are left out (their
    zero clusters would say nothing). A pooled hypothesis gives {available: False, message}."""
    if hypothesis_for(step).pool_cells:
        return {"available": False, "message": "The clusters against the spikes need the cells of one result each: a pooled hypothesis has one result for the whole experiment."}
    run, sta_dir = completed_sta_run(settings, experiment_id, step)
    used = used_parameters(run, sta_dir)
    tested = tested_cells(kept_table(sta_dir, motion_control.lost_cluster_keys(settings, experiment_id, step)), used)
    cells = []
    for cell, rows in tested.groupby("cell_id"):
        clusters = {str(kind): int(n) for kind, n in zip(rows["spike_group"], rows["n_significant_clusters"].fillna(0))}
        cells.append({"cell": int(cell), "spikes": int(rows["n_peaks"].max()), "clusters": clusters, "motion": str(rows[g.MOTION_STATUS_COLUMN].iloc[0]) if g.MOTION_STATUS_COLUMN in rows else g.MOTION_NOT_TESTED})
    result_types = sorted({kind for c in cells for kind in c["clusters"]})
    spikes = [c["spikes"] for c in cells]
    stats = {COUNT_ALL: delay_distance_stats(spikes, [sum(c["clusters"].values()) for c in cells])}
    stats.update({kind: delay_distance_stats(spikes, [c["clusters"].get(kind, 0) for c in cells]) for kind in result_types})
    return {"available": True, "run_id": int(run["id"]), "result_types": result_types, "count_all": COUNT_ALL, "motion_suspected": g.MOTION_SUSPECTED, "cells": cells, "stats": stats}
