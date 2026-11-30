"""The blue laser of a 1P experiment synced to its movie: the laser waveform (analog and digital) on the time axis of the movie frames.

By default the waveform is the one ThorSync recorded (`DI/488_Dig`, `AI/BlueLaser`): it is what the laser did, on the same clock as the FrameOut pulses. When that line is missing or flat (it never
changes: it was not recorded) the waveform of the MATLAB script that drives the laser is used (`LaserWaveform_*.mat`: I_dig, I_analog, sf, in the experiment folder or in the FOV folder above it), started
at the first DAQ trigger; that start is only as good as the script's timing. An experiment can ask for the MATLAB waveform even when ThorSync recorded the laser (`laser_source`), and an alignment entered
by hand moves the laser later or earlier (`offset_seconds`). The movie frames are placed on the ThorSync time axis by the FrameOut pulses (one rising edge per frame); without enough of them, by the first
DAQ trigger and the frame rate.

`sync_laser_to_movie` does all of it from the files and returns what `save_laser_sync` writes (the LASER_WAVEFORMS npz and the LASER_SUMMARY json of the experiment); the pages read
them back with `load_laser_sync`. No Flask, no app imports: the step runs on the cluster.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

from utils import globals_utils as g
from utils.file_utils import make_shared_dir, write_json
from utils.movie_utils import read_experiment_xml
from utils.paths_utils import PathKind, laser_mat_file, onep_raw_movie, path_for
from utils.thorsync_utils import find_ts_h5_files

TS_RATE = float(g.THORSYNC_SAMPLING_RATE_HZ)
# the ThorSync channels the sync reads, by the name each can have on the old and the new microscope (the name of the dataset inside its group, in the order tried)
CHANNEL_NAMES = {
    "frame_out": ("FrameOut",),
    "daq_trigger": ("DAQ_Trigger", "Trigger_line7"),
    "laser_digital": g.LASER_DIGITAL_CHANNEL_NAMES,
    "laser_analog": ("BlueLaser", "488analog"),
}
REQUIRED_MAT_KEYS = ("I_dig", "I_analog", "sf")
BYTES_PER_RAW_PIXEL = 2  # the camera writes uint16


def read_thorsync_channels(h5_path: str | Path) -> dict[str, np.ndarray]:
    """The channels of CHANNEL_NAMES that the ThorSync episode has, as 1D arrays {name: samples}; a channel that is not in the file is absent."""
    found: dict[str, np.ndarray] = {}
    with h5py.File(h5_path, "r") as f:
        leaves: dict[str, h5py.Dataset] = {}

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                leaves.setdefault(name.split("/")[-1], obj)

        f.visititems(visit)
        for channel, names in CHANNEL_NAMES.items():
            leaf = next((n for n in names if n in leaves), None)
            if leaf is not None:
                found[channel] = np.asarray(leaves[leaf][:]).squeeze()
    return found


def rising_edges(signal: np.ndarray) -> np.ndarray:
    """The sample indices where a signal goes from 0 (or below) to above 0."""
    return np.flatnonzero(np.diff((np.asarray(signal) > 0).astype(np.int8)) == 1) + 1


def align_movie_to_thorsync(channels: dict[str, np.ndarray], n_frames: int, fps: float, trimmed: int = 0) -> tuple[np.ndarray, str, int]:
    """(the ThorSync sample of every movie frame, how they were found, the number of FrameOut pulses) for a movie of `n_frames` frames that starts `trimmed` frames into the recording.
    One FrameOut pulse is one frame, so the frames are the pulses from the `trimmed`-th on; a recording with fewer pulses than that (a FrameOut line that was not recorded) is placed from the first
    DAQ trigger at `fps`. A ValueError says what is missing."""
    edges = rising_edges(channels["frame_out"]) if "frame_out" in channels else np.array([], dtype=int)
    if len(edges) >= trimmed + n_frames:
        return edges[trimmed:trimmed + n_frames].astype(np.int64), "frame_out", int(len(edges))
    if "daq_trigger" not in channels:
        raise ValueError(f"ThorSync has {len(edges)} FrameOut pulses for {trimmed + n_frames} frames and no DAQ trigger channel to place the frames by.")
    trigger = rising_edges(channels["daq_trigger"])
    if len(trigger) == 0:
        raise ValueError(f"ThorSync has {len(edges)} FrameOut pulses for {trimmed + n_frames} frames and no DAQ trigger onset to place the frames by.")
    return np.rint(trigger[0] + (trimmed + np.arange(n_frames)) * TS_RATE / fps).astype(np.int64), "DAQ_trigger+fps", int(len(edges))


def load_laser_mat(path: str | Path) -> tuple[np.ndarray, np.ndarray, int]:
    """(digital, analog, sample rate in Hz) of a MATLAB LaserWaveform file. A ValueError names the file when it lacks a variable."""
    mat = loadmat(str(path), squeeze_me=True)
    missing = [key for key in REQUIRED_MAT_KEYS if key not in mat]
    if missing:
        raise ValueError(f"{path} has no variable {', '.join(missing)}: it is not a laser waveform saved by the stimulation script.")
    return np.asarray(mat["I_dig"], dtype=np.float32), np.asarray(mat["I_analog"], dtype=np.float32), int(mat["sf"])


def has_pulses(signal: np.ndarray) -> bool:
    """True when a recorded signal goes above 0 and also changes: a line that stayed flat (all 0, or all on) was not recorded."""
    values = np.asarray(signal)
    return bool(values.size and np.ptp(values) > 0 and (values > 0).any())


def laser_from_mat(channels: dict[str, np.ndarray], mat_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(digital, analog) on the ThorSync time axis from a MATLAB waveform: each sample repeated up to the ThorSync rate and the waveform started at the first DAQ trigger onset (the moment
    the script starts the laser). The samples before it are 0. A ValueError says what is missing."""
    digital, analog, rate = load_laser_mat(mat_path)
    if "daq_trigger" not in channels:
        raise ValueError("ThorSync has no DAQ trigger channel to start the MATLAB laser waveform at.")
    trigger = rising_edges(channels["daq_trigger"])
    if len(trigger) == 0:
        raise ValueError("ThorSync has no DAQ trigger onset to start the MATLAB laser waveform at.")
    repeat = TS_RATE / rate
    if abs(repeat - round(repeat)) > 1e-6 or repeat < 1:
        raise ValueError(f"The laser waveform is sampled at {rate} Hz, which does not divide the ThorSync rate {TS_RATE:.0f} Hz.")
    repeat, n_ts, start = int(round(repeat)), len(channels["daq_trigger"]), int(trigger[0])
    n_place = min(len(digital) * repeat, n_ts - start)
    out_digital, out_analog = np.zeros(n_ts, dtype=np.float32), np.zeros(n_ts, dtype=np.float32)
    out_digital[start:start + n_place] = np.repeat(digital, repeat)[:n_place]
    out_analog[start:start + n_place] = np.repeat(analog, repeat)[:n_place]
    return out_digital, out_analog


def shift_later(signal: np.ndarray, samples: int) -> np.ndarray:
    """`signal` moved `samples` later (earlier when negative) with the same length: what is moved out is lost and what is moved in is 0."""
    out = np.zeros_like(signal)
    if abs(samples) < len(signal):
        if samples >= 0:
            out[samples:] = signal[:len(signal) - samples]
        else:
            out[:samples] = signal[-samples:]
    return out


def laser_epochs(digital: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(start, stop) sample of every stretch where the digital laser signal is on (stop is the first sample that is off again)."""
    change = np.diff((np.asarray(digital) > 0).astype(np.int8), prepend=0, append=0)
    return np.flatnonzero(change == 1), np.flatnonzero(change == -1)


def per_frame(values: np.ndarray, frame_edges: np.ndarray, reduce: str) -> np.ndarray:
    """One number per movie frame from the ThorSync samples of `values` between that frame's start and the next one's (the last frame is as long as the average one): the maximum or the
    mean. A ValueError when `values` ends before the last frame starts."""
    edges = np.asarray(frame_edges, dtype=np.int64)
    if len(values) <= edges[-1]:
        raise ValueError(f"The waveform has {len(values)} samples but the last movie frame starts at sample {int(edges[-1])}.")
    end = min(int(edges[-1] + (round(float(np.mean(np.diff(edges)))) if len(edges) > 1 else 1)), len(values))
    chunk = np.asarray(values[:end], dtype=np.float64)
    if reduce == "max":
        return np.maximum.reduceat(chunk, edges)
    return np.add.reduceat(chunk, edges) / np.diff(np.append(edges, end))


def movie_frame_count(source_dir: str | Path, trimmed: int) -> int:
    """The frames of the corrected movie: those of the raw camera movie (its size over the size of a frame, from the Camera of Experiment.xml) minus the `trimmed` ones the photobleaching
    step cut from the start."""
    size = read_experiment_xml(source_dir)
    raw = onep_raw_movie(source_dir)
    frame_bytes = size["width"] * size["height"] * BYTES_PER_RAW_PIXEL
    if raw.stat().st_size % frame_bytes:
        raise ValueError(f"The size of {raw} is not a whole number of {size['width']} x {size['height']} frames.")
    return raw.stat().st_size // frame_bytes - int(trimmed)


def sync_laser_to_movie(source_dir: str | Path, fps: float, trimmed: int, offset_seconds: float = 0.0, laser_source: str | None = None) -> dict:
    """The laser of the experiment on the time axis of its corrected movie: {summary (json-ready numbers and names), arrays (what the npz holds)}.
    `fps` is the frame rate of Experiment.xml (the frames are placed by it only when FrameOut is missing) and `trimmed` the frames the photobleaching step cut from the start. `offset_seconds` is
    an alignment entered by hand: the laser is moved that many seconds later on the movie (earlier when negative); 0 leaves it where it is. `laser_source` LASER_SOURCE_MATLAB uses the MATLAB
    waveform even when ThorSync recorded the laser; anything else (None, LASER_SOURCE_AUTO) uses the recorded one when it changes, else the MATLAB waveform.
    Raises a ValueError that names what is missing: the ThorSync file, a channel, or the laser waveform in neither the folder nor ThorSync."""
    h5_files = find_ts_h5_files(source_dir)
    if len(h5_files) != 1:
        raise ValueError(f"A 1P experiment needs exactly one ThorSync Episode .h5 file (in a TS folder of {source_dir}); found {len(h5_files)}.")
    channels = read_thorsync_channels(h5_files[0])
    n_frames = movie_frame_count(source_dir, trimmed)
    frame_edges, alignment, n_pulses = align_movie_to_thorsync(channels, n_frames, fps, trimmed)
    start = int(frame_edges[0])
    mat = laser_mat_file(source_dir)
    recorded = "laser_digital" in channels and has_pulses(channels["laser_digital"])
    if laser_source == g.LASER_SOURCE_MATLAB and mat is None:
        raise ValueError(f"The laser was to be synced from the MATLAB waveform, but there is no {g.LASER_MAT_GLOB} next to the experiment or in the folder above it.")
    if recorded and laser_source != g.LASER_SOURCE_MATLAB:
        digital = channels["laser_digital"].astype(np.float32)
        analog = channels["laser_analog"].astype(np.float32) if "laser_analog" in channels and has_pulses(channels["laser_analog"]) else np.array([], dtype=np.float32)
        source = "ThorSync channels"
    elif mat is not None:
        digital, analog = laser_from_mat(channels, mat)
        source = f"MATLAB waveform {mat.name}" + ("" if laser_source == g.LASER_SOURCE_MATLAB else " (the ThorSync laser channel is missing or flat)")
    else:
        raise ValueError(f"No laser waveform: the ThorSync file has no digital laser channel that changes ({' or '.join(CHANNEL_NAMES['laser_digital'])}) and there is no {g.LASER_MAT_GLOB} next to the experiment or in the folder above it.")
    shift = int(round(offset_seconds * TS_RATE))
    if shift:
        digital = shift_later(digital, shift)
        analog = shift_later(analog, shift) if len(analog) else analog
    digital = digital[start:]
    analog = analog[start:] if len(analog) else analog
    relative = frame_edges - start
    starts, stops = laser_epochs(digital)
    arrays = {
        "movie_frame_edges": relative, "digital": digital, "analog": analog, "on_starts": starts, "on_stops": stops,
        "frame_digital": per_frame(digital, relative, "max"), "frame_analog": per_frame(analog, relative, "mean") if len(analog) else np.array([], dtype=np.float32),
    }
    measured = TS_RATE / float(np.mean(np.diff(frame_edges))) if n_frames > 1 else float(fps)
    summary = {
        "alignment_source": alignment, "laser_source": source, g.PARAM_LASER_OFFSET: float(offset_seconds), g.PARAM_LASER_SOURCE: laser_source or g.LASER_SOURCE_AUTO, "ts_rate_hz": TS_RATE, "fps_xml": float(fps), "fps_measured": measured, "trimmed": int(trimmed), "n_frames": int(n_frames),
        "n_frame_out_pulses": n_pulses, "ts_start_sample": start, "has_analog": bool(len(analog)), "n_laser_epochs": int(len(starts)),
        "epoch_seconds": [round(float(v), 6) for v in (stops - starts) / TS_RATE], "epoch_start_seconds": [round(float(v), 6) for v in starts / TS_RATE],
        "movie_seconds": round(float(relative[-1] / TS_RATE), 6), "ts_file": str(h5_files[0]),
    }
    return {"summary": summary, "arrays": arrays}


def trim_laser_start(laser: dict, frames: int) -> dict:
    """The laser sync (`sync_laser_to_movie`) of the movie without its first `frames` frames: the ThorSync axis starts at the first frame that is kept, the frame edges, the per-frame laser
    and the laser epochs are counted from there (an epoch that is on at the cut starts at 0). `trimmed` of the summary counts all the frames cut from the recording; `trim_frames` the
    ones cut here. A ValueError when `frames` is not between 1 and the length of the movie."""
    arrays, summary = laser["arrays"], dict(laser["summary"])
    n = int(summary["n_frames"])
    if not 1 <= int(frames) < n:
        raise ValueError(f"Cannot trim {frames} frames from a movie of {n} frames.")
    edges = arrays["movie_frame_edges"]
    start = int(edges[frames])
    digital = arrays["digital"][start:]
    analog = arrays["analog"][start:] if len(arrays["analog"]) else arrays["analog"]
    starts, stops = laser_epochs(digital)
    relative = edges[frames:] - start
    kept = {"movie_frame_edges": relative, "digital": digital, "analog": analog, "on_starts": starts, "on_stops": stops, "frame_digital": arrays["frame_digital"][frames:],
            "frame_analog": arrays["frame_analog"][frames:] if len(arrays["frame_analog"]) else arrays["frame_analog"]}
    summary.update({"n_frames": n - int(frames), "trimmed": int(summary["trimmed"]) + int(frames), g.PARAM_TRIM_FRAMES: int(frames), "ts_start_sample": int(summary["ts_start_sample"]) + start,
                    "n_laser_epochs": int(len(starts)), "epoch_seconds": [round(float(v), 6) for v in (stops - starts) / TS_RATE], "epoch_start_seconds": [round(float(v), 6) for v in starts / TS_RATE],
                    "movie_seconds": round(float(relative[-1] / TS_RATE), 6)})
    return {"summary": summary, "arrays": kept}


def save_laser_sync(source_dir: str | Path, result: dict, trimmed: bool = False) -> None:
    """Write what `sync_laser_to_movie` made (or, with `trimmed`, what `trim_laser_start` made of it): the waveforms and frame edges (compressed npz) and the summary (json), in the laser folder
    of the experiment (in the trimmed folder)."""
    waveforms, summary = (PathKind.TRIMMED_LASER_WAVEFORMS, PathKind.TRIMMED_LASER_SUMMARY) if trimmed else (PathKind.LASER_WAVEFORMS, PathKind.LASER_SUMMARY)
    make_shared_dir(path_for(waveforms, source_dir).parent)
    np.savez_compressed(path_for(waveforms, source_dir), **result["arrays"])
    write_json(path_for(summary, source_dir), result["summary"])


def load_laser_sync(source_dir: str | Path, trimmed: bool = False) -> dict:
    """{summary, arrays} as `save_laser_sync` wrote them (`trimmed`: those of the trimmed movie). Raises FileNotFoundError saying which step makes the files when they are missing."""
    waveforms, summary = (PathKind.TRIMMED_LASER_WAVEFORMS, PathKind.TRIMMED_LASER_SUMMARY) if trimmed else (PathKind.LASER_WAVEFORMS, PathKind.LASER_SUMMARY)
    summary_path, waveforms_path = path_for(summary, source_dir), path_for(waveforms, source_dir)
    if not summary_path.exists() or not waveforms_path.exists():
        step = "Trim start" if trimmed else "Laser sync"
        raise FileNotFoundError(f"The laser waveform {'of the trimmed movie' if trimmed else 'synced to the movie'} is missing ({waveforms_path.name}): the {step} preprocessing step writes it; run that step for this experiment.")
    with np.load(waveforms_path) as arrays:
        return {"summary": json.loads(summary_path.read_text(encoding="utf-8")), "arrays": {name: arrays[name] for name in arrays.files}}
