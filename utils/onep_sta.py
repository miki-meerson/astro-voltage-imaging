"""The stim-triggered average (STA) of a 1P experiment, with and without the background regressed out.

1. The stims are the epochs of the digital laser waveform (`find_stims`), grouped by their duration (`group_stims`: the same rounding to a millisecond as the notebook).
2. Every stim gets a window that starts `pre_seconds` before it and ends where the window of the next stim (of any group) starts, so windows never overlap (`plan_windows`). The windows of a group
   have one length, the usual one of its stims; a stim that has no room for it (the next stim comes sooner, or the movie ends) is left out and the plan says why. With `end_seconds` the window
   ends that many seconds after the stim starts instead (a negative one, such as -0.2, ends before the stim: an average that does not include it).
3. dF/F = (F - F0) / F0, with F0 the mean of the pixel over the baseline: the frames before the first stim of the movie (`baseline_means`). The STA movie of a group is the average over its
   windows of that dF/F, binned in time and smoothed in space. It is made twice: from the photobleaching-corrected movie, and from the same movie with the background regressed out of every pixel
   (`background_regression`: the darkest pixels of the mean image give a background trace, and every pixel loses its own multiple of it, the slope fitted by least squares, so pixel means are
   kept; F0 is the baseline mean of the regressed movie). The regressed movie is never written: the windows are regressed as they are read. The first, third, ... and the second, fourth, ... stims of a group are also averaged on their own (`sta_*_a`, `sta_*_b`): the split-half test of
   utils/onep_rois.py finds ROIs in one and tests them in the other.
   The slow trend of every pixel (a polynomial of order `detrend_order` over the whole movie, `trend_fit`) is taken out of every window before that, relative to the baseline: the signal settles
   at the start of a recording and F0 is taken in that time, so without it every later frame would look like an increase.

`run_onep_sta` does it all from the files of the experiment (the corrected movie and the laser sync, the trimmed ones when the movie was trimmed) and writes the run folder; the pages read the
files back. No Flask, no app imports: it runs on the cluster (tools/onep_sta.py)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from scipy.ndimage import gaussian_filter

from utils import globals_utils as g
from utils.file_utils import make_shared_dir, write_json
from utils.movie_utils import open_movie_memmap
from utils.onep_laser import load_laser_sync
from utils.paths_utils import PathKind, channel_file_name, path_for

DEFAULTS = {"pre_seconds": 0.5, "bin_ms": 50.0, "smooth_px": 1.0, "background_percent": 40.0, "detrend_order": 3, "end_seconds": None}  # the settings of the notebook, the order of the trend taken out of every pixel (0: none), and where a window ends, in seconds from the stim start (None: where the next window starts)
CHUNK_FRAMES = 1000  # frames read at a time when the whole movie is passed over
TISSUE_PERCENTILE = 50  # the time course of an average is the mean over the pixels at least as bright as this percentile of the mean image


def analysis_laser(source_dir: str | Path) -> dict:
    """{summary, arrays, first_frame} of the laser sync the analyses use: that of the trimmed movie when the movie was trimmed (the corrected movie is then read from its frame `first_frame`),
    else the whole one. Raises FileNotFoundError naming the step that makes it."""
    trimmed = path_for(PathKind.TRIMMED_LASER_SUMMARY, source_dir).exists() and path_for(PathKind.TRIMMED_LASER_WAVEFORMS, source_dir).exists()
    laser = load_laser_sync(source_dir, trimmed=trimmed)
    return {**laser, "first_frame": int(laser["summary"][g.PARAM_TRIM_FRAMES]) if trimmed else 0}


def find_stims(laser: dict) -> tuple[list[dict], list[dict]]:
    """(the stims, the epochs that are not stims): every epoch of the digital laser waveform as {index, start_s, duration_ms, analog_level (the median of the analog waveform during it, None
    without one), onset_frame (the movie frame it starts in)}. An epoch that is already on when the movie starts, or still on when the recording ends, is cut short and is left out, with the
    reason."""
    arrays, rate = laser["arrays"], float(laser["summary"]["ts_rate_hz"])
    digital, analog, edges = arrays["digital"], arrays["analog"], arrays["movie_frame_edges"]
    stims, skipped = [], []
    for start, stop in zip(arrays["on_starts"], arrays["on_stops"]):
        start, stop = int(start), int(stop)
        if start == 0 or stop >= len(digital):
            skipped.append({"start_s": round(start / rate, 6), "reason": "the laser is already on when the movie starts" if start == 0 else "the laser is still on when the recording ends"})
            continue
        stims.append({"index": len(stims), "start_s": round(start / rate, 6), "duration_ms": round((stop - start) * 1000 / rate, 3), "onset_frame": int(np.searchsorted(edges, start, side="right")) - 1,
                      "analog_level": round(float(np.median(analog[start:stop])), 4) if len(analog) else None})
    return stims, skipped


def group_stims(stims: list[dict]) -> list[dict]:
    """The stims grouped by their duration rounded to the millisecond, shortest first: [{group (0, 1, ...), duration_ms, stims (their indices), analog_min, analog_max (None without analog)}]."""
    by_duration: dict[int, list[int]] = {}
    for stim in stims:
        by_duration.setdefault(int(round(stim["duration_ms"])), []).append(stim["index"])
    groups = []
    for number, (duration, indices) in enumerate(sorted(by_duration.items())):
        levels = [stims[i]["analog_level"] for i in indices if stims[i]["analog_level"] is not None]
        groups.append({"group": number, "duration_ms": duration, "stims": indices, "analog_min": min(levels) if levels else None, "analog_max": max(levels) if levels else None})
    return groups


def window_end_frames(end_seconds: float | None, fps: float) -> int | None:
    """The window end of the `end_seconds` setting in frames after the onset (negative: before it); None stays None (the window ends where the next one starts)."""
    return None if end_seconds is None else int(round(end_seconds * fps))


def plan_windows(stims: list[dict], groups: list[dict], pre_frames: int, n_frames: int, end_frames: int | None = None) -> list[dict]:
    """The windows of every group: [{group, pre_frames, post_frames (frames after the onset, negative when the window ends before it), used (stim indices), onset_frames, dropped: [{stim, reason}]}].
    A stim's window starts `pre_frames` before its onset and ends where the window of the next stim (of any group) starts; the last one ends with the movie. The windows of a group have the median
    of the lengths its stims allow; a stim that allows less, or whose window starts before the movie, is dropped. With `end_frames` every window ends that many frames after the onset instead."""
    onsets = [s["onset_frame"] for s in stims]  # in time order
    room = [onsets[i + 1] - onsets[i] - pre_frames if i + 1 < len(onsets) else n_frames - onsets[i] for i in range(len(onsets))]  # frames after the onset before the next window starts
    plans = []
    for group in groups:
        indices = group["stims"]
        post = int(np.median([room[i] for i in indices if i + 1 < len(onsets)] or [room[i] for i in indices])) if end_frames is None else end_frames
        used, dropped = [], []
        for i in indices:
            if end_frames is not None and pre_frames + post < 1:
                dropped.append({"stim": i, "reason": "the window ends before it starts"})
            elif end_frames is None and post < 1:
                dropped.append({"stim": i, "reason": "the stims are closer together than the time before a stim"})
            elif onsets[i] - pre_frames < 0:
                dropped.append({"stim": i, "reason": "the window starts before the movie"})
            elif room[i] < post:
                dropped.append({"stim": i, "reason": "the next stim comes too soon for a window of this length" if i + 1 < len(onsets) else "the movie ends before the window does"})
            else:
                used.append(i)
        plans.append({"group": group["group"], "pre_frames": pre_frames, "post_frames": post if end_frames is not None else max(post, 0), "used": used, "onset_frames": [onsets[i] for i in used], "dropped": dropped})
    return plans


def _blocks(movie: np.ndarray, first: int, n_frames: int):
    """(start, block): the `n_frames` frames of the movie from frame `first`, CHUNK_FRAMES at a time, as float32."""
    for start in range(0, n_frames, CHUNK_FRAMES):
        yield start, np.asarray(movie[first + start:first + min(start + CHUNK_FRAMES, n_frames)], dtype=np.float32)


def background_regression(movie: np.ndarray, first: int, n_frames: int, percent: float) -> dict:
    """The background of the movie and what it explains of every pixel: {mean_image, mask (the darkest `percent` % of the mean image), background (its mean in every frame), mean_trace (the
    mean of the whole frame), centered (the background without its mean: the regressor), beta (the slope of every pixel on it, by least squares: pixel - centered * beta keeps the pixel's mean)}.
    Three passes over the movie, a chunk of frames in memory at a time. A ValueError when the background does not change."""
    total = np.zeros(movie.shape[1:], dtype=np.float64)
    for _, block in _blocks(movie, first, n_frames):
        total += block.sum(axis=0)
    mean_image = (total / n_frames).astype(np.float32)
    mask = mean_image <= np.percentile(mean_image, percent)
    background, mean_trace = np.empty(n_frames, dtype=np.float32), np.empty(n_frames, dtype=np.float32)
    for start, block in _blocks(movie, first, n_frames):
        background[start:start + len(block)] = block[:, mask].mean(axis=1)
        mean_trace[start:start + len(block)] = block.mean(axis=(1, 2))
    centered = (background - background.mean(dtype=np.float64)).astype(np.float32)
    energy = float(centered.astype(np.float64) @ centered.astype(np.float64))
    if not energy > 0:
        raise ValueError("The background of the movie does not change over time: there is nothing to regress out.")
    projection = np.zeros(int(np.prod(movie.shape[1:])), dtype=np.float64)
    for start, block in _blocks(movie, first, n_frames):
        projection += centered[start:start + len(block)].astype(np.float64) @ block.reshape(len(block), -1)
    return {"mean_image": mean_image, "mask": mask, "background": background, "mean_trace": mean_trace, "centered": centered, "beta": (projection / energy).reshape(movie.shape[1:]).astype(np.float32)}


def baseline_means(movie: np.ndarray, first: int, stims: list[dict], background: dict) -> dict:
    """F0 of every pixel, the baseline of dF/F: {pb (the mean over the frames before the first stim of the movie), reg (the same for the movie with the background regressed out), frames (how
    many frames that is)}. The regression is linear, so the baseline of the regressed movie is that of the movie minus the slope of the pixel times the mean of the background over the
    baseline. A ValueError when the first stim is in the first frame: there is no baseline."""
    frames = min(stim["onset_frame"] for stim in stims)
    if frames < 1:
        raise ValueError("The first stim is in the first frame of the movie: there are no frames before it to take the baseline (F0) from.")
    total = np.zeros(movie.shape[1:], dtype=np.float64)
    for _, block in _blocks(movie, first, frames):
        total += block.sum(axis=0)
    pb = (total / frames).astype(np.float32)
    reg = (pb - background["beta"] * float(background["centered"][:frames].mean(dtype=np.float64))).astype(np.float32)
    return {"pb": pb, "reg": reg, "frames": frames}


def trend_fit(movie: np.ndarray, first: int, n_frames: int, order: int, baseline_frames: int, background: dict) -> dict | None:
    """The slow trend of every pixel (the settling of the signal and the bleaching that is left): a polynomial of `order` fitted by least squares over the whole movie, in one pass over it. None
    for order 0. {coef (order + 1 x pixels), design (frames x order + 1, measured from the trend's value over the baseline, so the trend is zero there), background_coef (the same fit of the
    regressor of the background)}. The trend of a window is `design[window] @ coef`; it is taken out relative to the baseline, so F0 keeps its meaning (the mean before the first stim)."""
    if order < 1:
        return None
    design = np.polynomial.legendre.legvander(np.linspace(-1, 1, n_frames), order)
    gram_inverse = np.linalg.inv(design.T @ design)
    projection = np.zeros((order + 1, int(np.prod(movie.shape[1:]))), dtype=np.float64)
    for start, block in _blocks(movie, first, n_frames):
        projection += design[start:start + len(block)].T @ block.reshape(len(block), -1)
    return {"coef": (gram_inverse @ projection).astype(np.float32), "design": (design - design[:baseline_frames].mean(axis=0)).astype(np.float32),
            "background_coef": (gram_inverse @ (design.T @ background["centered"].astype(np.float64))).astype(np.float32)}


def bin_time(movie: np.ndarray, n_bin: int) -> np.ndarray:
    """The average of every `n_bin` consecutive frames (the remainder is dropped)."""
    n_bin = max(int(n_bin), 1)
    used = (movie.shape[0] // n_bin) * n_bin
    return movie[:used].reshape(used // n_bin, n_bin, *movie.shape[1:]).mean(axis=1)


def sta_group(movie: np.ndarray, first: int, plan: dict, background: dict, baseline: dict, bin_frames: int, smooth_px: float, trend: dict | None = None) -> dict:
    """{pb, reg (the STA dF/F movies: time bins x rows x columns, from the corrected movie and from the one with the background regressed), n_trials}. dF/F is (F - F0) / F0 with the baseline F0
    of every pixel (`baseline_means`); each window is binned in time by `bin_frames` and added; the mean is smoothed in space with a Gaussian of `smooth_px` pixels. With a `trend`
    (`trend_fit`) the trend of the pixel, and that of the background regressor, is taken out of every window first."""
    pre, post = plan["pre_frames"], plan["post_frames"]
    total = {name: np.zeros(((pre + post) // bin_frames, *movie.shape[1:]), dtype=np.float32) for name in ("pb", "reg")}
    halves = {(name, half): np.zeros_like(total[name]) for name in ("pb", "reg") for half in (0, 1)}  # the stims in turn go to the two halves: the first, third, ... and the second, fourth, ...
    for k, onset in enumerate(plan["onset_frames"]):
        segment = np.asarray(movie[first + onset - pre:first + onset + post], dtype=np.float32)
        centered = background["centered"][onset - pre:onset + post]
        if trend is not None:
            rows = trend["design"][onset - pre:onset + post]
            segment = segment - (rows @ trend["coef"]).reshape(segment.shape)
            centered = centered - rows @ trend["background_coef"]
        regressed = segment - centered[:, None, None] * background["beta"]
        for name, data in (("pb", segment), ("reg", regressed)):
            part = bin_time((data - baseline[name]) / np.maximum(baseline[name], 1.0), bin_frames)
            total[name] += part
            halves[(name, k % 2)] += part
    n = max(len(plan["onset_frames"]), 1)

    def smooth(value: np.ndarray) -> np.ndarray:
        return (gaussian_filter(value, (0, smooth_px, smooth_px)) if smooth_px > 0 else value).astype(np.float32)

    result = {**{name: smooth(value / n) for name, value in total.items()}, "n_trials": len(plan["onset_frames"])}
    if n >= 2:  # the average of each half, for the ROIs to be found in one and tested in the other
        counts = ((n + 1) // 2, n // 2)
        for (name, half), value in halves.items():
            result[f"{name}_{'ab'[half]}"] = smooth(value / counts[half])
        result["n_half"] = counts
    return result


def run_onep_sta(source_dir: str | Path, output: str | Path, pre_seconds: float = DEFAULTS["pre_seconds"], bin_ms: float = DEFAULTS["bin_ms"], smooth_px: float = DEFAULTS["smooth_px"],
                 background_percent: float = DEFAULTS["background_percent"], detrend_order: int = DEFAULTS["detrend_order"], end_seconds: float | None = DEFAULTS["end_seconds"],
                 log: Callable[[str], None] = print) -> Path:
    """Find and group the stims of the experiment, plan their windows and make the STA movies with and without the background regressed; write the run folder `output` (the summary json, the
    background npz, one npz per group). Returns the summary file. Raises FileNotFoundError naming the step that is missing, ValueError for a movie that is not the one the laser sync was made
    for, a window shorter than one time bin and when there is no stim to trigger on or no window for any group."""
    laser = analysis_laser(source_dir)
    first, n_frames, fps = laser["first_frame"], int(laser["summary"]["n_frames"]), float(laser["summary"]["fps_measured"])
    movie = open_movie_memmap(path_for(PathKind.PB_FILE, source_dir, name=channel_file_name(None, g.PB_MOVIE)))
    if movie.shape[0] != first + n_frames:
        raise ValueError(f"The corrected movie has {movie.shape[0]} frames but the laser sync is for {first + n_frames}: they do not belong together; run the Photobleaching correction and Laser sync steps again.")
    stims, skipped = find_stims(laser)
    if not stims:
        raise ValueError("The laser waveform has no epoch to trigger on.")
    groups = group_stims(stims)
    log(f"{len(stims)} stims in {len(groups)} groups (durations in ms: {', '.join(str(group['duration_ms']) for group in groups)})")
    pre_frames, bin_frames = max(1, int(round(pre_seconds * fps))), max(1, int(round(bin_ms * fps / 1000)))
    end_frames = window_end_frames(end_seconds, fps)
    if end_frames is not None and pre_frames + end_frames < bin_frames:
        raise ValueError(f"The window runs from {pre_seconds:g} s before a stim to {end_seconds:g} s after its start: that is shorter than one time bin ({bin_ms:g} ms).")
    plans = plan_windows(stims, groups, pre_frames, n_frames, end_frames)
    if not any(plan["used"] for plan in plans):
        raise ValueError("No stim has room for a window: the stims are closer together than the time before a stim, or the movie is too short.")
    log(f"Background: the darkest {background_percent:g}% of the pixels, regressed out of every pixel")
    background = background_regression(movie, first, n_frames, background_percent)
    baseline = baseline_means(movie, first, stims, background)
    log(f"Baseline (F0): the {baseline['frames']} frames ({baseline['frames'] / fps:.1f} s) before the first stim")
    trend = trend_fit(movie, first, n_frames, int(detrend_order), baseline["frames"], background)
    log(f"Trend taken out of every pixel: a polynomial of order {int(detrend_order)}" if trend else "No trend is taken out of the pixels")
    tissue = background["mean_image"] >= np.percentile(background["mean_image"], TISSUE_PERCENTILE)
    output = Path(output)
    make_shared_dir(output)
    np.savez_compressed(path_for(PathKind.ONEP_STA_BACKGROUND, output), mean_image=background["mean_image"], mask=background["mask"], tissue=tissue, background=background["background"],
                        mean_trace=background["mean_trace"], beta=background["beta"], f0_pb=baseline["pb"], f0_reg=baseline["reg"], frame_time=(laser["arrays"]["movie_frame_edges"] / float(laser["summary"]["ts_rate_hz"])).astype(np.float32))
    groups_summary = []
    for group, plan in zip(groups, plans):
        entry = {**{key: group[key] for key in ("group", "duration_ms", "analog_min", "analog_max")}, "n_stims": len(group["stims"]), "n_used": len(plan["used"]),
                 "pre_seconds": round(plan["pre_frames"] / fps, 4), "post_seconds": round(plan["post_frames"] / fps, 4), "dropped": plan["dropped"], "stims": group["stims"]}
        if plan["used"]:
            entry["n_half"] = None
            result = sta_group(movie, first, plan, background, baseline, bin_frames, smooth_px, trend)
            times = (np.arange(result["pb"].shape[0]) * bin_frames + bin_frames / 2 - plan["pre_frames"]) / fps
            halves = {f"sta_{name}_{half}": result[f"{name}_{half}"] for name in ("pb", "reg") for half in "ab" if f"{name}_{half}" in result}
            np.savez_compressed(path_for(PathKind.ONEP_STA_GROUP, output, group=group["group"]), sta_pb=result["pb"], sta_reg=result["reg"], sta_t=times.astype(np.float32), **halves,
                                course_pb=result["pb"][:, tissue].mean(axis=1), course_reg=result["reg"][:, tissue].mean(axis=1), onset_frames=np.asarray(plan["onset_frames"]))
            entry["n_half"] = result.get("n_half")
            log(f"group {group['group']} ({group['duration_ms']} ms): {result['n_trials']} of {len(group['stims'])} stims averaged")
        groups_summary.append(entry)
    summary = {"settings": {"pre_seconds": pre_seconds, "bin_ms": bin_ms, "smooth_px": smooth_px, "background_percent": background_percent, "detrend_order": int(detrend_order), "end_seconds": end_seconds}, "fps": fps, "bin_frames": bin_frames, "n_frames": n_frames,
               "first_frame": first, "baseline_frames": baseline["frames"], "baseline_seconds": round(baseline["frames"] / fps, 3), "trimmed": bool(first), "laser_source": laser["summary"]["laser_source"], "n_stims": len(stims), "skipped_epochs": skipped, "stims": stims, "groups": groups_summary,
               "background": {"n_pixels": int(background["mask"].sum()), "beta_mean": float(background["beta"].mean()), "beta_std": float(background["beta"].std())}}
    write_json(path_for(PathKind.ONEP_STA_SUMMARY, output), summary)
    return path_for(PathKind.ONEP_STA_SUMMARY, output)
