"""The motion-correction step of a 2P experiment done with Suite2p's registration instead of CaImAn (preprocessing/source/pipeline_steps/motion_correction.py), for experiments where CaImAn does not
register well. Standalone: the app is not changed. It writes what the CaImAn step writes, with the same names and formats, so the photobleaching step and everything after it read it as they read the CaImAn result:
  motion_corrected/neuron_motion_corrected.tif, astro_motion_corrected.tif   the corrected movies (the dtype of the split movies)
  motion_corrected/neuron_mean_image.npy, astro_mean_image.npy               the mean image of each corrected movie
  motion_corrected/shifts/motion_corrected_shifts.mat                        the shifts table: per frame (dy, dx), the displacement the frame was moved by (the sign CaImAn's table has: -1 x Suite2p's offset;
                                                                             for a non-rigid registration the mean over the blocks) and, for a non-rigid one, the extent of the blocks (dy max, dy min, dx max, dx min)
  motion_corrected/shifts/suite2p_registration.npz                           Suite2p's own outputs (offsets of the frames and of the blocks, valid region, reference image)
  qc/motion_correction_qc.json                                               the same numbers as for CaImAn
The neuron movie is registered and the same shifts (rigid and per block) are applied to the astro movie, in one Suite2p call. Suite2p moves a frame by a whole pixel for its rigid part and wraps the edge around
(CaImAn copies the border): the valid region, which Suite2p crops to, is in suite2p_registration.npz.
The last line is the line every preprocessing step ends with, so the Slurm monitor of the app takes the job as a finished motion-correction step.
Run it with the suite2p conda env and the repo root in PYTHONPATH (run_suite2p_motion_correction.sh does)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from scipy.io import savemat
from suite2p.io import BinaryFile
from suite2p.parameters import default_settings
from suite2p.registration.register import registration_wrapper

from utils import globals_utils as g
from utils.movie_utils import cast_movie_for_tiff_save, get_signed_movie_dtype
from utils.paths_utils import PathKind, channel_file_name, path_for

CHANNELS = ("neuron", "astro")
CHUNK_FRAMES = 500  # frames read or written at a time
INT16_LIMIT = 2 ** 15 - 2  # Suite2p's binary files hold 16-bit signed frames and clip at this
QC_KEYS = ("mean_xy_shift", "max_shift", "std_shift", "max_patch_spread")  # the keys of the CaImAn step's qc file (motion_correction.py): the app reads them
WORK_DIR_NAME = "_suite2p_work"  # in motion_corrected/: the binary files Suite2p works on, deleted at the end
OUTPUTS_FILE = "suite2p_registration.npz"  # in motion_corrected/shifts/
TEMP_SUFFIX = ".suite2p_tmp"


def temp(path: Path) -> Path:
    """The temporary name every output is written under first: a failed run leaves the old result as it was."""
    return path.with_name(path.name + TEMP_SUFFIX)


def movie_to_binary(movie_path: Path, binary_path: Path) -> BinaryFile:
    """Copy a tif movie into a Suite2p binary file, chunk by chunk. A ValueError when a value does not fit 16 bits (Suite2p's frames)."""
    with tifffile.TiffFile(movie_path) as tif:
        n_frames, height, width = len(tif.pages), *tif.pages[0].shape
        binary = BinaryFile(height, width, str(binary_path), n_frames=n_frames, write=True)
        for start in range(0, n_frames, CHUNK_FRAMES):
            stop = min(start + CHUNK_FRAMES, n_frames)
            chunk = np.stack([tif.pages[i].asarray() for i in range(start, stop)])
            if chunk.max() > INT16_LIMIT or chunk.min() < -INT16_LIMIT:
                raise ValueError(f"{movie_path.name} has values outside the 16-bit range Suite2p works in ({chunk.min()} .. {chunk.max()}): scale the movie before registering it.")
            binary[slice(start, stop)] = chunk.astype(np.int16)
            print(f"Copied {movie_path.name} frames {stop}/{n_frames} to {binary_path.name}", flush=True)
    return binary


def binary_to_tif(binary: BinaryFile, tif_path: Path, dtype: np.dtype, label: str) -> np.ndarray:
    """Write the registered frames as a bigtiff of `dtype` (as the CaImAn step does) and return their mean image."""
    n_frames, height, width = binary.file.shape
    total = np.zeros((height, width), dtype=np.float64)
    with tifffile.TiffWriter(tif_path, bigtiff=True) as writer:
        for start in range(0, n_frames, CHUNK_FRAMES):
            chunk = np.asarray(binary.file[start:start + CHUNK_FRAMES])
            total += chunk.sum(axis=0, dtype=np.float64)
            for frame in chunk:
                writer.write(cast_movie_for_tiff_save(frame, dtype), contiguous=True)
            print(f"Saved corrected {label} frame {min(start + CHUNK_FRAMES, n_frames)}/{n_frames}", flush=True)
    return total / n_frames


def shifts_table(outputs: dict, nonrigid: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """(shifts (frames, 2) = (dy, dx), extent (frames, 4) = (dy max, dy min, dx max, dx min) over the blocks or None): the displacement every frame was moved by. Suite2p moves a frame by minus its offset;
    the offsets of the blocks are relative to the rigid one."""
    yoff, xoff = np.asarray(outputs["yoff"], dtype=np.float64), np.asarray(outputs["xoff"], dtype=np.float64)
    if not nonrigid:
        return np.stack([-yoff, -xoff], axis=1), None
    dy, dx = -(yoff[:, None] + np.asarray(outputs["yoff1"], dtype=np.float64)), -(xoff[:, None] + np.asarray(outputs["xoff1"], dtype=np.float64))
    return np.stack([dy.mean(axis=1), dx.mean(axis=1)], axis=1), np.stack([dy.max(axis=1), dy.min(axis=1), dx.max(axis=1), dx.min(axis=1)], axis=1)


def qc_metrics(shifts: np.ndarray, extent: np.ndarray | None) -> dict:
    """The numbers of the CaImAn step's qc file."""
    magnitude = np.linalg.norm(shifts.astype(np.float32), axis=1)
    metrics = {QC_KEYS[0]: float(np.mean(magnitude)), QC_KEYS[1]: float(np.max(magnitude)), QC_KEYS[2]: float(np.std(magnitude))}
    if extent is not None:
        metrics[QC_KEYS[3]] = float(max((extent[:, 0] - extent[:, 1]).max(), (extent[:, 2] - extent[:, 3]).max()))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source-dir", required=True, help="the experiment folder (it has pipeline_results/2ch_split)")
    parser.add_argument("--rigid", action="store_true", help="register rigidly (default: non-rigid, a rigid shift and one per block)")
    parser.add_argument("--max-reg-shift", type=float, default=0.1, help="the largest shift allowed, as a fraction of the frame size (0.1 of 512 px is 51 px)")
    parser.add_argument("--block-size", type=int, default=128, help="the size of a block of a non-rigid registration (pixels)")
    args = parser.parse_args()
    t_start = time.time()

    home = Path(args.source_dir)
    nonrigid = not args.rigid
    movies = {"neuron": path_for(PathKind.SPLIT_NEURON_MOVIE, home), "astro": path_for(PathKind.SPLIT_ASTRO_MOVIE, home)}
    motion_dir = path_for(PathKind.MOTION_CORRECTED_DIR, home)
    work = motion_dir / WORK_DIR_NAME
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    target_dtype = get_signed_movie_dtype(movies["neuron"])
    print("Non-rigid" if nonrigid else "Rigid", "Suite2p registration of", movies["neuron"], "; the shifts are applied to", movies["astro"].name, flush=True)

    raw = {channel: movie_to_binary(movies[channel], work / f"raw_{channel}.bin") for channel in CHANNELS}
    if raw["neuron"].file.shape != raw["astro"].file.shape:
        raise ValueError(f"The split movies do not have the same shape: neuron {raw['neuron'].file.shape}, astro {raw['astro'].file.shape}.")
    n_frames, height, width = raw["neuron"].file.shape
    registered = {channel: BinaryFile(height, width, str(work / f"registered_{channel}.bin"), n_frames=n_frames, write=True) for channel in CHANNELS}

    settings = dict(default_settings()["registration"])
    settings.update({"nonrigid": nonrigid, "block_size": [args.block_size, args.block_size], "maxregshift": args.max_reg_shift, "align_by_chan2": False})
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Registering {n_frames} frames on {device}", flush=True)
    t0 = time.time()
    outputs = registration_wrapper(registered["neuron"], f_raw=raw["neuron"], f_reg_chan2=registered["astro"], f_raw_chan2=raw["astro"], align_by_chan2=False, save_path=str(work),
                                   settings=settings, device=device)
    print(f"Registered in {time.time() - t0:.0f} s", flush=True)

    shifts_dir = path_for(PathKind.MC_SHIFTS, home).parent
    shifts_dir.mkdir(parents=True, exist_ok=True)
    qc_dir = path_for(PathKind.QC_DIR, home)
    qc_dir.mkdir(parents=True, exist_ok=True)
    finals = {channel: (path_for(PathKind.MC_FILE, home, name=channel_file_name(channel, g.MC_MOVIE)), path_for(PathKind.MC_FILE, home, name=channel_file_name(channel, g.MEAN_IMAGE_FILE))) for channel in CHANNELS}
    shifts_path, outputs_path, qc_path = path_for(PathKind.MC_SHIFTS, home), shifts_dir / OUTPUTS_FILE, path_for(PathKind.QC_FILE, home, name=g.MC_QC_FILE)

    for channel in CHANNELS:
        mean_image = binary_to_tif(registered[channel], temp(finals[channel][0]), target_dtype, channel)
        with open(temp(finals[channel][1]), "wb") as handle:
            np.save(handle, mean_image)
    shifts, extent = shifts_table(outputs, nonrigid)
    saved = {g.MOTION_SHIFTS_MAT_KEY: shifts}
    if extent is not None:
        saved[g.MOTION_PATCH_EXTENT_MAT_KEY] = extent
    with open(temp(shifts_path), "wb") as handle:
        savemat(handle, saved)
    keep = {key: np.asarray(value) for key, value in outputs.items() if key in {"yoff", "xoff", "corrXY", "yoff1", "xoff1", "corrXY1", "badframes", "yrange", "xrange", "bidiphase", "refImg"}}
    with open(temp(outputs_path), "wb") as handle:
        np.savez(handle, **keep)
    with open(temp(qc_path), "w", encoding="utf-8") as handle:
        json.dump(qc_metrics(shifts, extent), handle, indent=2)

    for opened in (*raw.values(), *registered.values()):
        opened.close()
    for final in (*[p for pair in finals.values() for p in pair], shifts_path, outputs_path, qc_path):
        os.replace(temp(final), final)
    shutil.rmtree(work, ignore_errors=True)
    print(f"Valid region: rows {outputs['yrange']}, columns {outputs['xrange']}; shifts: mean {np.linalg.norm(shifts, axis=1).mean():.2f} px, largest {np.linalg.norm(shifts, axis=1).max():.2f} px "
          f"({time.time() - t_start:.0f} s in all)", flush=True)
    print(g.STEP_COMPLETED_MESSAGE, flush=True)


if __name__ == "__main__":
    main()
