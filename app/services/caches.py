"""All in-process caches of the web app, in one place.

Every cache is a small thread-safe LRU (``LRUCache``): bounded by the number of entries, one lock per cache.
Before the refactor several of these were capacity-1 dicts (``cache.clear(); cache[key] = value``), so two open
experiments or browser tabs evicted each other on every request; the bounds below keep the memory use small
but let a few keys live side by side.
"""
from __future__ import annotations

from collections import OrderedDict
import threading


class LRUCache:
    """Least-recently-used cache with a fixed number of entries; all operations hold an internal lock."""

    def __init__(self, max_entries: int, name: str = "") -> None:
        self.max_entries = int(max_entries)
        self.name = name
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key, default=None):
        with self._lock:
            if key not in self._data:
                return default
            self._data.move_to_end(key)
            return self._data[key]

    def put(self, key, value) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def discard(self, key) -> None:
        with self._lock:
            self._data.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


GLOBAL_TRENDS = LRUCache(8, "global_trends")             # key: (npz path, mtime_ns) -> the traces and amplitude maps of a run, ready for the page (small)
STA_CELL_TABLE = LRUCache(8, "sta_cell_table")          # key: (run_id, csv mtime_ns, csv size) -> the per-cell flags of an STA run
BEHAVIOR_PAYLOAD = LRUCache(8, "behavior_payload")      # key: (run_id, npz mtime_ns)
MOVIE_INFO = LRUCache(16, "movie_info")                 # key: (movie file, mtime, flipped) -> size, frame count and contrast of a corrected movie (small)
MEAN_INTENSITY = LRUCache(8, "mean_intensity")
STA_STACK = LRUCache(6, "sta_stack")                    # key -> binary payload of the cropped STA movie
CELL_REVIEW = LRUCache(16, "cell_review")               # key: (experiment, spike run, cell ids) -> the reviewed cells of the Spikes tab; one cell is refreshed when it is saved
STA_SUMMARY_PNG = LRUCache(120, "sta_summary_png")      # rendered map images of the cell results, bytes
MEAN_IMAGE = LRUCache(16, "mean_image")                 # key: (motion_corrected folder, spatial bin) -> the saved mean image of the movie, binned (small)
CLUSTER_RESULT = LRUCache(240, "cluster_result")        # key: (npz path, mtime_ns) -> parsed cluster result
SUITE2P_STAT = LRUCache(16, "suite2p_stat")             # key: experiment folder -> ROI stats of the accepted cells (small); see suite2p_data.py
SUITE2P_ROIS = LRUCache(16, "suite2p_rois")             # key: experiment folder -> iscell and the stats of every ROI (small); see suite2p_data.py
ROI_FOV_PNG = LRUCache(8, "roi_fov_png")                # key: (mean image file, mtime_ns) -> the field of view the ROI and cluster pages draw on, PNG bytes
CLUSTER_MAP = LRUCache(8, "cluster_map")                # key: (cluster map summary file, mtime_ns) -> the saved summary, ready for the page (small)
MOTION_COMPARISON = LRUCache(4, "motion_comparison_clusters")      # key: (comparison file, mtime_ns) -> the clusters of a hypothesis before and after the motion regression, as saved (small)
MOTION_R2 = LRUCache(4, "motion_r2")                    # key: (R2 file, mtime_ns) -> the R2 map of the motion regression with its histogram (about 1 MB)
DISTINCT_CLUSTERS = LRUCache(16, "distinct_clusters")      # key: (cluster map summary file, mtime_ns, the lost clusters left out) -> the number of clusters that are not the same cluster found by two result types (an int)
MOTION_TWIN_SOURCES = LRUCache(8, "motion_twin_sources")  # key: the twin run's folder -> the runs it was made from, as its job saved them (a few names)
SUITE2P_CONTEXT = LRUCache(3, "suite2p_context")        # key: experiment folder -> stats + fluorescence matrices (tens of MB): only the last 3 experiments


def clear_experiment_result_caches() -> None:
    """Drop the summaries derived from the STA / spike / behavior results of an experiment."""
    STA_CELL_TABLE.clear()
    CLUSTER_MAP.clear()
    BEHAVIOR_PAYLOAD.clear()
    CELL_REVIEW.clear()
