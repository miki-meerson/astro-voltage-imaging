"""The traces of the PCA / ICA ROIs (utils/onep_rois.py) in the whole corrected movie of a 1P experiment (the 1P ROI traces step): the mean of the movie over each ROI, frame by frame, not the stim-
triggered average. It reads the whole movie once: run it as a Slurm job (cluster-code/run_onep_roi_traces.sh), not from a PC.

The ROIs are those of the newest completed ROI run, per group of stims; the movie is the one the STA read (the trimmed movie from its first kept frame when it was trimmed), so a frame of a trace is
a frame of the laser sync of the analyses. One npz is written: `traces_<group>` (frames x ROIs of that group, float32), `fps`, `first_frame` and `roi_run_folder` (the run the ROIs are from).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from utils import globals_utils as g
from utils.file_utils import make_shared_dir, read_json
from utils.movie_utils import open_movie_memmap
from utils.onep_sta import CHUNK_FRAMES, analysis_laser
from utils.paths_utils import PathKind, channel_file_name, path_for


def roi_trace_masks(roi_run_dir: str | Path) -> dict[int, np.ndarray]:
    """{group: the ROI masks of that group (ROIs x rows x columns, bool)} of an ROI run, for the groups that have ROIs. FileNotFoundError telling to find the ROIs first when there is no summary."""
    summary = read_json(path_for(PathKind.ONEP_ROI_SUMMARY, roi_run_dir), "The ROI summary", missing="The traces are taken over the ROIs: find the ROIs first.")
    masks = {}
    for entry in summary["groups"]:
        if entry["n_rois"]:
            with np.load(path_for(PathKind.ONEP_ROI_GROUP, roi_run_dir, group=entry["group"])) as data:
                masks[int(entry["group"])] = data["roi_masks"]
    return masks


def mean_traces(movie: np.ndarray, first: int, n_frames: int, masks: np.ndarray) -> np.ndarray:
    """The mean of the movie frames from `first` over every mask (masks x rows x columns): frames x masks, float32. A chunk of frames in memory at a time. A ValueError for a mask that does not
    have the shape of the frames or is empty."""
    if masks.shape[1:] != movie.shape[1:]:
        raise ValueError(f"The ROIs are {masks.shape[2]} x {masks.shape[1]} px but the movie is {movie.shape[2]} x {movie.shape[1]} px: they are not of the same experiment.")
    weights = masks.reshape(len(masks), -1).astype(np.float32)
    sizes = weights.sum(axis=1)
    if (sizes == 0).any():
        raise ValueError("A ROI has no pixel.")
    weights /= sizes[:, None]
    out = np.zeros((n_frames, len(masks)), dtype=np.float32)
    for start in range(0, n_frames, CHUNK_FRAMES):
        block = np.asarray(movie[first + start:first + min(start + CHUNK_FRAMES, n_frames)], dtype=np.float32)
        out[start:start + len(block)] = block.reshape(len(block), -1) @ weights.T
    return out


def stim_responses(traces: np.ndarray, onsets: list[int], fps: float, pre_seconds: float, post_seconds: float, order: int, permutations: int = 10000, seed: int = 0) -> dict:
    """The response of every ROI to every stim, from the traces of the whole movie (frames x ROIs; frame numbers as in `onsets`): dF/F against the mean of the first g.ONEP_F0_SECONDS of the
    recording, with the slow trend (a polynomial of `order`, taken out relative to that baseline as in the STA) removed; the response of a stim is the mean over `post_seconds` after the onset minus
    the mean over `pre_seconds` before it. {effects (stims x ROIs), hit_rate (the share of stims with an up response), mean (over the stims), p (sign-flip test of the mean over the stims: the signs of
    the stims are flipped at random, two-sided)}."""
    if post_seconds <= 0:
        raise ValueError("The response is measured from the stim start on: the window of the STA ends before it (or at it), so there is no time after the stim to measure.")
    n_f0 = int(round(g.ONEP_F0_SECONDS * fps))
    if len(traces) < n_f0:
        raise ValueError(f"The recording is {len(traces) / fps:.1f} s long: shorter than the {g.ONEP_F0_SECONDS:g} s the baseline F0 is taken over.")
    f0 = traces[:n_f0].mean(axis=0)
    dff = (traces - f0) / np.maximum(f0, 1.0)
    if order >= 1:
        design = np.polynomial.legendre.legvander(np.linspace(-1, 1, len(traces)), order)
        trend = design @ np.linalg.lstsq(design, dff, rcond=None)[0]
        dff = dff - (trend - trend[:n_f0].mean(axis=0))
    pre, post = max(1, int(round(pre_seconds * fps))), max(1, int(round(post_seconds * fps)))
    effects = np.stack([dff[o:o + post].mean(axis=0) - dff[o - pre:o].mean(axis=0) for o in onsets])
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(permutations, len(effects)))
    null = np.abs(signs @ effects) / len(effects)
    p = (1 + (null >= np.abs(effects.mean(axis=0))).sum(axis=0)) / (permutations + 1)
    return {"effects": effects, "hit_rate": (effects > 0).mean(axis=0), "mean": effects.mean(axis=0), "p": p}


def run_onep_roi_traces(source_dir: str | Path, roi_run_dir: str | Path, output: str | Path, log: Callable[[str], None] = print) -> Path:
    """Write the traces of the ROIs of the ROI run folder `roi_run_dir` in the corrected movie of the experiment into the run folder `output`; returns the npz. Raises FileNotFoundError naming the
    step that is missing and ValueError for a movie that is not the one the laser sync was made for."""
    masks = roi_trace_masks(roi_run_dir)
    laser = analysis_laser(source_dir)
    first, n_frames, fps = laser["first_frame"], int(laser["summary"]["n_frames"]), float(laser["summary"]["fps_measured"])
    movie = open_movie_memmap(path_for(PathKind.PB_FILE, source_dir, name=channel_file_name(None, g.PB_MOVIE)))
    if movie.shape[0] != first + n_frames:
        raise ValueError(f"The corrected movie has {movie.shape[0]} frames but the laser sync is for {first + n_frames}: they do not belong together; run the Photobleaching correction and Laser sync steps again.")
    stacked = np.concatenate([masks[group] for group in masks]) if masks else np.zeros((0, *movie.shape[1:]), dtype=bool)
    traces = mean_traces(movie, first, n_frames, stacked)
    arrays, at = {}, 0
    for group, group_masks in masks.items():
        arrays[f"traces_{group}"] = traces[:, at:at + len(group_masks)]
        at += len(group_masks)
        log(f"group {group}: {len(group_masks)} ROIs, {n_frames} frames")
    make_shared_dir(output)
    path = path_for(PathKind.ONEP_ROI_TRACES, output)
    np.savez_compressed(path, fps=fps, first_frame=first, roi_run_folder=Path(roi_run_dir).name, **arrays)
    return path
