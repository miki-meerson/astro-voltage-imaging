"""Which clusters of a hypothesis stay with the motion regressed out (the motion comparison step).

A hypothesis has two STA runs: the original one and its motion-regressed twin (the same settings, on the astro movie with what motion explains taken out). Their saved cluster summaries
(utils/cluster_map_summary.py) list every significant cluster with its footprint, sign, mass and trace. A cluster of the twin is the same cluster as one of the original run when both are of
the same cell and result type, have the same sign, and their footprints overlap by at least g.MOTION_COMPARISON_MIN_IOU of their union (one twin cluster per original cluster, the best overlaps
first). An original cluster is then `kept`, or `weakened` when the mass of its twin is below g.MOTION_COMPARISON_WEAKENED_FRACTION of its own, or `lost` when it has no twin; a cluster only the
twin has is `new`. A `lost` cluster also gets `regressed`: the trace the twin's STA gives over its footprint (the same wide trace as a cluster's, though nothing there is significant any more),
so a page can show what became of it, and `candidate`: the cluster the twin's test found there, significant or not ({p, mass, n_px, frames, iou}; None when it found none). One file per hypothesis holds every cluster with its traces, so the pages never open the big summaries. No Flask, no app imports.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable

from utils import globals_utils as g
from utils.cluster_result import footprint_results
from utils.footprints import footprint_iou, pixel_numbers
from utils.file_utils import read_json, write_json
from utils.paths_utils import PathKind, path_for, result_file_name, sta_dir_of_run

KEPT_FIELDS = ("p", "mass", "n_px", "center", "first_rel", "last_rel", "t", "trace", "ys", "xs")  # what the comparison file keeps of a cluster


def _kept(cluster: dict) -> dict:
    return {key: cluster[key] for key in KEPT_FIELDS}


def match_clusters(original: list[dict], twin: list[dict]) -> list[dict]:
    """One record per cluster of either list: {cell, result_type, sign, status, iou, mass_ratio, original, twin} where `original` and `twin` hold KEPT_FIELDS of the cluster
    (None for the run that has none). `mass_ratio` is the mass of the twin over the mass of the original (None without a match), `iou` the overlap of the pair."""
    records, used = [], set()
    for number, cluster in enumerate(original):
        candidates = [(index, other) for index, other in enumerate(twin) if (other["cell"], other["result_type"], other["sign"]) == (cluster["cell"], cluster["result_type"], cluster["sign"])]
        overlaps = {index: footprint_iou(pixel_numbers(cluster["ys"], cluster["xs"]), pixel_numbers(other["ys"], other["xs"])) for index, other in candidates}
        records.append({"number": number, "cluster": cluster, "overlaps": overlaps})
    pairs = sorted(((overlap, record["number"], index) for record in records for index, overlap in record["overlaps"].items() if overlap >= g.MOTION_COMPARISON_MIN_IOU), reverse=True)
    twin_of: dict[int, tuple[int, float]] = {}
    for overlap, number, index in pairs:
        if number not in twin_of and index not in used:
            twin_of[number] = (index, overlap)
            used.add(index)
    result = []
    for number, cluster in enumerate(original):
        identity = {"cell": cluster["cell"], "result_type": cluster["result_type"], "sign": cluster["sign"]}
        if number not in twin_of:
            result.append({**identity, "status": g.MOTION_LOST, "iou": None, "mass_ratio": None, "original": _kept(cluster), "twin": None})
            continue
        index, overlap = twin_of[number]
        ratio = abs(twin[index]["mass"]) / abs(cluster["mass"])
        status = g.MOTION_WEAKENED if ratio < g.MOTION_COMPARISON_WEAKENED_FRACTION else g.MOTION_KEPT
        result.append({**identity, "status": status, "iou": round(overlap, 4), "mass_ratio": round(ratio, 4), "original": _kept(cluster), "twin": _kept(twin[index])})
    for index, cluster in enumerate(twin):
        if index not in used:
            result.append({"cell": cluster["cell"], "result_type": cluster["result_type"], "sign": cluster["sign"], "status": g.MOTION_NEW, "iou": None, "mass_ratio": None,
                           "original": None, "twin": _kept(cluster)})
    return result


def count_statuses(records: list[dict]) -> dict[str, dict[str, int]]:
    """{result type (and g.MOTION_ALL_TYPES): {status: number of clusters}} of the records of `match_clusters`, every status listed."""
    counts: dict[str, Counter] = {g.MOTION_ALL_TYPES: Counter()}
    for record in records:
        counts.setdefault(record["result_type"], Counter())[record["status"]] += 1
        counts[g.MOTION_ALL_TYPES][record["status"]] += 1
    return {kind: {status: count[status] for status in g.MOTION_STATUSES} for kind, count in counts.items()}


def motion_comparison_run(pairs: dict[str, tuple[Path, Path]], output: str | Path, log: Callable[[str], None] = print) -> list[Path]:
    """The comparison of every hypothesis in `pairs` ({hypothesis name: (the run folder of its original STA run, the run folder of its twin)}): one file each in the run folder `output`
    (the clusters, the counts, and the two runs it was made from). A run without a cluster summary is a FileNotFoundError saying which step makes it. Returns the files."""
    files = []
    for hypothesis, (original_run, twin_run) in pairs.items():
        summaries = [read_json(path_for(PathKind.CLUSTER_MAP_SUMMARY, sta_dir_of_run(run)), "The cluster map summary of the STA run " + run.name,
                               missing=f"The cluster map summary of the STA run {run.name} is missing. The STA Maps step writes it: rerun that step.") for run in (original_run, twin_run)]
        records = match_clusters(summaries[0]["clusters"], summaries[1]["clusters"])
        lost: dict[tuple[int, str], list[dict]] = {}
        for record in records:
            if record["status"] == g.MOTION_LOST:
                lost.setdefault((record["cell"], record["result_type"]), []).append(record)
        for (cell, result_type), group in lost.items():  # each result file of the twin is read once
            result = path_for(PathKind.CELL_DIR, sta_dir_of_run(twin_run), cell=cell) / result_file_name(result_type)
            if not result.exists():
                raise FileNotFoundError(f"The STA result {result.name} of cell {cell} is missing in the motion-regressed run {twin_run.name}. The motion-regressed STA step writes it: rerun that step.")
            for record, found in zip(group, footprint_results(result, [(r["original"]["ys"], r["original"]["xs"], r["sign"]) for r in group])):
                t, trace = found["trace"]
                record["regressed"] = {"t": [int(v) for v in t], "trace": [round(float(v), 6) for v in trace]}
                record["candidate"] = found["candidate"]
        counts = count_statuses(records)
        path = path_for(PathKind.MOTION_COMPARISON, output, hypothesis=hypothesis)
        write_json(path, {"hypothesis": hypothesis, "original_run": original_run.name, "twin_run": twin_run.name, "min_iou": g.MOTION_COMPARISON_MIN_IOU,
                          "weakened_fraction": g.MOTION_COMPARISON_WEAKENED_FRACTION, "counts": counts, "clusters": records}, indent=None)
        log(f"{hypothesis}: " + ", ".join(f"{status} {number}" for status, number in counts[g.MOTION_ALL_TYPES].items()))
        files.append(path)
    return files
