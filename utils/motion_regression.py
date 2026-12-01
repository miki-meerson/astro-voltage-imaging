"""The motion regression control (the motion_regression step): how much of every pixel's astro signal is explained by motion, and the astro movie with that taken out.

The regressors are the motion traces of the experiment (the applied shifts, which are the same for both channels because the neuron shifts are applied to the astro movie, and the registration
quality of each movie) at lags of up to g.MOTION_REGRESSION_LAGS frames each way. Every pixel is fitted by least squares on them over all the analysed frames; the variance the fit explains is the
pixel's R^2, and the residual with the pixel's mean added back is the cleaned movie. The fit is done twice (g.MOTION_REGRESSION_VARIANTS): without and with the registration quality of the astro
movie, which holds the astro signal itself and so may take real signal out. The cluster job (tools/motion_regression.py) calls `motion_regression_run`. No Flask, no app imports.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import tifffile

from utils import globals_utils as g
from utils.border import analysed_shifts
from utils.file_utils import write_json
from utils.motion_diagnostics import build_motion_series, registration_quality
from utils.movie_utils import read_movie, spatial_bin_movie
from utils.paths_utils import PathKind, path_for

BLOCK_BYTES = 2 * 1024 ** 3  # the most memory a block of pixels of the movie (with its copies in the fit) may take
MAX_FRAMES_PER_REGRESSOR = 10  # fewer frames than this many per regressor is too few to fit pixels with
RANK_TOLERANCE = 1e-6  # singular values below this fraction of the largest are collinear regressors, not used
MIN_VARIANCE = 1e-12  # a pixel whose values do not change has nothing to explain


def lagged_columns(trace: np.ndarray, lags: int) -> np.ndarray:
    """(frames, 2 * lags + 1): column j is the trace shifted by j - lags frames (row t holds trace[t + j - lags]); the first and last values are repeated where the shifted trace runs off the ends."""
    padded = np.pad(np.asarray(trace, dtype=np.float64), lags, mode="edge")
    return np.stack([padded[shift:shift + len(trace)] for shift in range(2 * lags + 1)], axis=1)


def design_matrix(traces: dict[str, np.ndarray], lags: int) -> tuple[np.ndarray, list[str]]:
    """(frames x regressors, their names 'trace@lag') for the traces, every trace at every lag, each column with mean 0 and sd 1. A column that does not change at all is left out."""
    columns, names = [], []
    for name, trace in traces.items():
        for lag, column in zip(range(-lags, lags + 1), lagged_columns(trace, lags).T):
            if column.std() > 0:
                columns.append((column - column.mean()) / column.std())
                names.append(f"{name}@{lag:+d}")
    if not columns:
        raise ValueError("None of the motion traces changes over the movie: there is nothing to regress out.")
    if len(columns) * MAX_FRAMES_PER_REGRESSOR > len(columns[0]):
        raise ValueError(f"{len(columns)} regressors for {len(columns[0])} frames is too many to fit pixels with (at least {MAX_FRAMES_PER_REGRESSOR} frames per regressor are needed).")
    return np.stack(columns, axis=1), names


def binned_registration_quality(movie: np.ndarray, bin_factor: int, chunk_frames: int = 2000) -> np.ndarray:
    """The registration quality of every frame (utils/motion_diagnostics.py) of a movie binned by `bin_factor`, binned a chunk of frames at a time so the full-resolution movie is never in memory."""
    binned = np.concatenate([spatial_bin_movie(movie[start:start + chunk_frames], bin_factor) for start in range(0, len(movie), chunk_frames)])
    return registration_quality(binned)


def fit_movie(movie: np.ndarray, design: np.ndarray, cleaned_path: Path, log: Callable[[str], None] = print) -> np.ndarray:
    """Fit every pixel of the (frames, rows, columns) movie on the columns of `design` (mean 0) and write what is left, with the pixel's mean added back, to `cleaned_path` (float32, a tif).
    Returns the R^2 of every pixel (rows, columns). The movie is taken a band of rows at a time."""
    n_frames, n_rows, n_cols = movie.shape
    projector = np.linalg.pinv(design, rcond=RANK_TOLERANCE)  # (regressors, frames): coefficients = projector @ values
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = tifffile.memmap(cleaned_path, shape=movie.shape, dtype=np.float32, bigtiff=True)
    r2 = np.zeros((n_rows, n_cols), dtype=np.float32)
    band = max(1, BLOCK_BYTES // (4 * 4 * n_frames * n_cols))
    for first in range(0, n_rows, band):
        values = np.asarray(movie[:, first:first + band, :], dtype=np.float32)
        flat = values.reshape(n_frames, -1)
        mean = flat.mean(axis=0)
        flat -= mean
        total = (flat ** 2).sum(axis=0)
        flat -= design @ (projector @ flat)  # the residual
        left = (flat ** 2).sum(axis=0)
        r2[first:first + band] = np.where(total > MIN_VARIANCE, 1.0 - left / np.maximum(total, MIN_VARIANCE), 0.0).reshape(values.shape[1:])
        cleaned[:, first:first + band, :] = (flat + mean).reshape(values.shape)
        log(f"rows {first + values.shape[1]}/{n_rows} fitted")
    cleaned.flush()
    return r2


def motion_regression_run(source_dir: str | Path, output: str | Path, log: Callable[[str], None] = print) -> Path:
    """The motion regression of the experiment folder `source_dir`: for each variant the R^2 map and the cleaned astro movie go to the run folder `output`, with the motion traces and a summary
    (the regressors and the R^2 of the pixels). A missing movie or shifts file is a FileNotFoundError saying which step makes it. Returns the summary file."""
    source_dir, output = Path(source_dir), Path(output)
    movies = {channel: path_for(kind, source_dir) for channel, kind in (("astro", PathKind.ASTRO_PB_MOVIE), ("neuron", PathKind.NEURON_PB_MOVIE))}
    for path in movies.values():
        if not path.exists():
            raise FileNotFoundError(f"The photobleaching-corrected movie {path} is missing. The photobleaching correction step writes it: rerun that step.")
    astro, neuron = (read_movie(str(path), as_memmap=True) for path in movies.values())
    if len(neuron) != len(astro):
        raise ValueError(f"The neuron movie has {len(neuron)} frames and the astro movie {len(astro)}: the registration quality of the two cannot be lined up. Rerun the photobleaching correction.")
    log("Registration quality of the neuron and the astro movie ...")
    shifts = build_motion_series(analysed_shifts(source_dir, len(astro)))
    traces = {**shifts, "neuron_reg_corr": binned_registration_quality(neuron, g.MOTION_REGRESSION_BIN)}
    astro_reg_corr = binned_registration_quality(astro, g.MOTION_REGRESSION_BIN)
    np.savez(path_for(PathKind.MOTION_REGRESSION_TRACES, output), **traces, astro_reg_corr=astro_reg_corr, bin=g.MOTION_REGRESSION_BIN)
    summary = {"frames": int(len(astro)), "shape": [int(v) for v in astro.shape[1:]], "lags": g.MOTION_REGRESSION_LAGS, "variants": {}}
    for variant, variant_traces in ((g.MOTION_REGRESSION_NEURON_SIDE, traces), (g.MOTION_REGRESSION_WITH_ASTRO, {**traces, "astro_reg_corr": astro_reg_corr})):
        design, names = design_matrix(variant_traces, g.MOTION_REGRESSION_LAGS)
        log(f"{variant}: {len(names)} regressors, fitting {astro.shape[1] * astro.shape[2]} pixels ...")
        r2 = fit_movie(astro, design, path_for(PathKind.MOTION_REGRESSION_MOVIE, output, variant=variant), log)
        np.savez_compressed(path_for(PathKind.MOTION_REGRESSION_RESULT, output, variant=variant), r2=r2, regressors=np.asarray(names))
        summary["variants"][variant] = {
            "regressors": names, "rank": int(np.linalg.matrix_rank(design, tol=RANK_TOLERANCE * np.linalg.norm(design, 2))),
            "r2_mean": round(float(r2.mean()), 5), "r2_median": round(float(np.median(r2)), 5), "r2_p90": round(float(np.percentile(r2, 90)), 5), "r2_max": round(float(r2.max()), 5),
        }
        log(f"{variant}: R2 of the pixels mean {r2.mean():.4f}, median {np.median(r2):.4f}, 90th percentile {np.percentile(r2, 90):.4f}")
    summary_path = path_for(PathKind.MOTION_REGRESSION_SUMMARY, output)
    write_json(summary_path, summary)
    return summary_path
