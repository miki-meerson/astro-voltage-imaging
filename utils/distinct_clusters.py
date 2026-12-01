"""How many clusters there are once the ones that are the same cluster found by two result types are counted once. The whole-field ('all') result and the anatomy result (and the anatomy of every
part of a merged ROI) test the same cell over the same movie, so one response can come out as a cluster in several of them. No Flask, no app imports."""
from __future__ import annotations

from utils.footprints import pixel_numbers


def distinct_cluster_count(clusters: list[dict], result_type_order: tuple[str, ...] = ("all", "anatomy")) -> int:
    """The number of clusters (dicts with cell, result_type, sign, ys, xs: footprints in full-resolution pixels) minus the overlapping ones: a cluster is not counted when it shares a pixel
    with a cluster of the same cell and sign that is already counted from another result type. The result types are taken in `result_type_order`, the others (the anatomy parts) after them in name
    order, so a cluster is counted by the first result type that found it. Clusters of one result type never take each other out."""
    rank = {name: number for number, name in enumerate(result_type_order)}
    ordered = sorted(clusters, key=lambda c: (rank.get(c["result_type"], len(rank)), c["result_type"]))
    counted: dict[tuple, list[tuple[str, set[int]]]] = {}  # (cell, sign) -> [(result type, pixels)] of the clusters counted so far
    total = 0
    for cluster in ordered:
        pixels = set(pixel_numbers(cluster["ys"], cluster["xs"]).tolist())
        earlier = counted.setdefault((cluster["cell"], cluster["sign"]), [])
        if any(kind != cluster["result_type"] and pixels & other for kind, other in earlier):
            continue
        earlier.append((cluster["result_type"], pixels))
        total += 1
    return total
