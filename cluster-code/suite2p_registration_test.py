"""A test of Suite2p's registration against the CaImAn motion correction of the app, on a block of frames of one 2P experiment. Standalone: it changes nothing in the experiment folder except
its own output folder, and nothing of the app.

The neuron movie is registered (rigid; non-rigid in blocks) and the same shifts are applied to the astro movie, which is what Suite2p does when it is given a second channel. Every movie is then
measured the same way, so that the methods can be compared with the movie before correction and with the CaImAn result that the app made:
  corr       correlation of every frame with a sharp reference image of the movie (high-passed, same central crop for all): higher is better; the 5th percentile shows the worst frames
  rigid_res  the shift left between every frame and that reference (phase correlation of the whole crop), in pixels
  local_res  how far the parts of a frame (a grid of tiles, --tiles per side) still move from each other, in pixels: what a rigid shift cannot remove
  sharp      the sharpness of the mean image of the movie (gradient energy over its variance): a blurred mean image is a sign of remaining motion
Run it with the suite2p conda env (run_suite2p_registration_test.sh does)."""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as shift_image
from suite2p.io import BinaryFile
from suite2p.parameters import default_settings
from suite2p.registration.register import registration_wrapper

HIGH_PASS_SIGMA = 8.0  # px: what is subtracted from an image before it is compared (the brightness pattern that does not move the cells)
CHUNK = 250  # frames measured at a time
REFERENCE_FRAMES, REFERENCE_ROUNDS = 300, 4  # the reference every movie is measured against: made from this many frames, aligned and averaged again this many times (so that a movie that was not registered is
# measured against a sharp image too, not against its own blurred mean)
INT16_MAX = 32767
VARIANTS = {  # Suite2p settings of the registrations that are tried (on top of the defaults)
    "rigid": {"nonrigid": False},
    "nonrigid": {"nonrigid": True},
    "nonrigid_wide": {"nonrigid": True, "maxregshiftNR": 10, "block_size": [64, 64]},
}
SPLIT_DIR, MC_DIR = "pipeline_results/2ch_split", "pipeline_results/motion_corrected"  # where the app keeps the split movies and the CaImAn result


def read_block(path: Path, start: int, count: int) -> np.ndarray:
    """Frames start .. start + count - 1 of a tif movie as an array (time, y, x). A ValueError when the movie is shorter."""
    with tifffile.TiffFile(path) as tif:
        if len(tif.pages) < start + count:
            raise ValueError(f"{path.name} has {len(tif.pages)} frames, fewer than the {start + count} asked for.")
        return np.stack([tif.pages[i].asarray() for i in range(start, start + count)])


def highpassed(images: np.ndarray) -> np.ndarray:
    """Images (..., y, x) as float32 with their blur subtracted."""
    images = images.astype(np.float32, copy=False)
    return images - gaussian_filter(images, sigma=(0,) * (images.ndim - 2) + (HIGH_PASS_SIGMA, HIGH_PASS_SIGMA))


def window(height: int, width: int) -> np.ndarray:
    return np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)


def shifts_to(reference: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """(dy, dx) in pixels (n, 2) that the high-passed frames (n, h, w) are displaced from the high-passed reference (h, w), by phase correlation with a parabola through the peak for the sub-pixel part."""
    n, height, width = frames.shape
    win = window(height, width)
    cross = np.fft.fft2(frames * win) * np.conj(np.fft.fft2(reference * win))
    surface = np.fft.ifft2(cross / (np.abs(cross) + 1e-6 * np.abs(cross).mean())).real
    peak = surface.reshape(n, -1).argmax(axis=1)
    py, px = peak // width, peak % width
    rows = np.arange(n)
    out = np.zeros((n, 2), dtype=np.float64)
    for axis, (p, size) in enumerate(((py, height), (px, width))):
        def at(offset):
            index = (p + offset) % size
            return surface[rows, index, px] if axis == 0 else surface[rows, py, index]
        before, centre, after = at(-1), at(0), at(1)
        denominator = before - 2 * centre + after
        fraction = np.where(np.abs(denominator) > 1e-12, 0.5 * (before - after) / np.where(denominator == 0, 1, denominator), 0.0)
        out[:, axis] = ((p + size // 2) % size) - size // 2 + np.clip(fraction, -1, 1)
    return out


def refined(sample: np.ndarray) -> np.ndarray:
    """A sharp reference image (h, w) for high-passed frames (n, h, w): their mean, aligned and averaged again REFERENCE_ROUNDS times."""
    reference = sample.mean(axis=0)
    for _ in range(REFERENCE_ROUNDS):
        reference = np.mean([shift_image(frame, -moved, order=1, mode="nearest") for frame, moved in zip(sample, shifts_to(reference, sample))], axis=0)
    return reference


def measure(movie: np.ndarray, margin: int, tiles_per_side: int) -> dict:
    """The numbers of the module docstring for a movie (time, y, x), measured on the central crop that leaves out `margin` pixels at every border. Per-frame arrays are under "frames"."""
    crop = movie[:, margin:-margin, margin:-margin]
    mean_image = crop.astype(np.float64).mean(axis=0).astype(np.float32)
    sample = highpassed(crop[np.linspace(0, len(crop) - 1, min(REFERENCE_FRAMES, len(crop))).astype(int)])
    reference = refined(sample)
    height, width = reference.shape
    edges = [(int(round(k * height / tiles_per_side)), int(round((k + 1) * height / tiles_per_side))) for k in range(tiles_per_side)], [(int(round(k * width / tiles_per_side)), int(round((k + 1) * width / tiles_per_side))) for k in range(tiles_per_side)]
    corr, rigid, local = [], [], []
    tile_boxes = [(y0, y1, x0, x1) for y0, y1 in edges[0] for x0, x1 in edges[1]]
    tile_references = [refined(sample[:, y0:y1, x0:x1]) for y0, y1, x0, x1 in tile_boxes]  # every tile against its own sharp reference: a frame that is bent cannot be matched to one image
    for start in range(0, crop.shape[0], CHUNK):
        frames = highpassed(crop[start:start + CHUNK])
        flat, ref_flat = frames.reshape(len(frames), -1), reference.ravel()
        corr.append((flat @ ref_flat) / (np.linalg.norm(flat, axis=1) * np.linalg.norm(ref_flat) + 1e-12))
        whole = shifts_to(reference, frames)
        rigid.append(whole)
        tiles = np.stack([shifts_to(ref, frames[:, y0:y1, x0:x1]) for ref, (y0, y1, x0, x1) in zip(tile_references, tile_boxes)], axis=1)  # (n, tiles, 2)
        local.append(np.sqrt(((tiles - np.median(tiles, axis=1, keepdims=True)) ** 2).sum(axis=2).mean(axis=1)))
    corr, rigid, local = np.concatenate(corr), np.concatenate(rigid), np.concatenate(local)
    magnitude = np.linalg.norm(rigid, axis=1)
    gradient_y, gradient_x = np.gradient(mean_image.astype(np.float64))
    return {"corr_mean": float(corr.mean()), "corr_p5": float(np.percentile(corr, 5)), "corr_min": float(corr.min()),
            "rigid_res_mean": float(magnitude.mean()), "rigid_res_p95": float(np.percentile(magnitude, 95)), "rigid_res_max": float(magnitude.max()),
            "local_res_mean": float(local.mean()), "local_res_p95": float(np.percentile(local, 95)), "local_res_max": float(local.max()),
            "sharp": float((gradient_y ** 2 + gradient_x ** 2).mean() / mean_image.astype(np.float64).var()),
            "frames": {"corr": corr, "rigid_res_dy_dx": rigid, "local_res": local}}


def register(neuron: np.ndarray, astro: np.ndarray, overrides: dict, args, device: torch.device) -> tuple[np.ndarray, np.ndarray, dict]:
    """Register the neuron movie with Suite2p and apply the shifts to the astro movie, the way Suite2p's pipeline calls it (binary files, settings["registration"]):
    (neuron, astro registered as int16, the Suite2p outputs). The binary files are in a temporary folder of the node and are deleted."""
    settings = dict(default_settings()["registration"])
    settings.update(overrides)
    settings["smooth_sigma_time"] = args.smooth_sigma_time
    settings["two_step_registration"] = args.two_step
    settings["align_by_chan2"] = False
    settings["maxregshift"] = args.max_reg_shift
    n_frames, height, width = neuron.shape
    with tempfile.TemporaryDirectory() as work:
        files = {}
        for name, data in (("raw_neuron", neuron), ("raw_astro", astro), ("reg_neuron", None), ("reg_astro", None)):
            files[name] = BinaryFile(height, width, os.path.join(work, f"{name}.bin"), n_frames=n_frames, write=True)
            if data is not None:
                files[name][slice(None)] = data
        outputs = registration_wrapper(files["reg_neuron"], f_raw=files["raw_neuron"], f_reg_chan2=files["reg_astro"], f_raw_chan2=files["raw_astro"], align_by_chan2=False,
                                       save_path=work, settings=settings, device=device)
        registered = np.array(files["reg_neuron"].file), np.array(files["reg_astro"].file)
        for opened in files.values():
            opened.close()
    return registered[0], registered[1], outputs


def save_variant(folder: Path, label: str, neuron: np.ndarray, astro: np.ndarray, outputs: dict, frames_saved: int) -> None:
    """The mean images, the shifts and the first frames of a registration."""
    np.save(folder / f"{label}_mean_neuron.npy", neuron.astype(np.float64).mean(axis=0))
    np.save(folder / f"{label}_mean_astro.npy", astro.astype(np.float64).mean(axis=0))
    keep = {key: np.asarray(value) for key, value in outputs.items() if key in {"yoff", "xoff", "yoff1", "xoff1", "corrXY", "badframes", "yrange", "xrange", "bidiphase"}}
    np.savez(folder / f"{label}_shifts.npz", **keep)
    if frames_saved:
        tifffile.imwrite(folder / f"{label}_first_frames_neuron.tif", neuron[:frames_saved])
        tifffile.imwrite(folder / f"{label}_first_frames_astro.tif", astro[:frames_saved])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source-dir", required=True, help="the experiment folder (it has pipeline_results/2ch_split and, for the comparison, pipeline_results/motion_corrected)")
    parser.add_argument("--output", required=True, help="the folder the results go to (made if it is missing)")
    parser.add_argument("--n-frames", type=int, default=2000, help="the number of frames of the block that is tested")
    parser.add_argument("--start", type=int, default=-1, help="the first frame of the block (-1: the block is centred in the movie)")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--max-reg-shift", type=float, default=0.1, help="Suite2p: the largest shift allowed, as a fraction of the frame size (0.1 of 512 px is 51 px; CaImAn of the app allows 50 px per axis)")
    parser.add_argument("--smooth-sigma-time", type=float, default=0.0, help="Suite2p: smoothing of the frames in time before their shifts are found (frames; for low signal-to-noise)")
    parser.add_argument("--two-step", action="store_true", help="Suite2p: register twice, the second time to a reference made from the first result")
    parser.add_argument("--margin", type=int, default=48, help="pixels left out at every border when the movies are measured (the same for every method; at least the largest shift)")
    parser.add_argument("--tiles", type=int, default=2, help="the tiles per side of the grid that local_res compares (smaller tiles see finer motion but are noisier on a dim movie)")
    parser.add_argument("--save-frames", type=int, default=300, help="the number of first frames of every registration saved as tif to look at (0: none)")
    args = parser.parse_args()

    source, output = Path(args.source_dir), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    paths = {"neuron": source / SPLIT_DIR / "2ch_split_neuron.tif", "astro": source / SPLIT_DIR / "2ch_split_astro.tif"}
    caiman = {"neuron": source / MC_DIR / "neuron_motion_corrected.tif", "astro": source / MC_DIR / "astro_motion_corrected.tif"}
    with tifffile.TiffFile(paths["neuron"]) as tif:
        n_total = len(tif.pages)
    start = max(0, (n_total - args.n_frames) // 2) if args.start < 0 else args.start
    print(f"Frames {start}..{start + args.n_frames - 1} of {n_total}", flush=True)

    movies = {channel: read_block(path, start, args.n_frames) for channel, path in paths.items()}
    if max(int(m.max()) for m in movies.values()) > INT16_MAX or min(int(m.min()) for m in movies.values()) < 0:
        raise ValueError(f"Suite2p registers 16-bit signed frames: the movie has values outside 0..{INT16_MAX}; scale it before testing.")
    neuron, astro = movies["neuron"].astype(np.int16), movies["astro"].astype(np.int16)

    results = {"raw": {"neuron": measure(neuron, args.margin, args.tiles), "astro": measure(astro, args.margin, args.tiles)}}
    if all(p.exists() for p in caiman.values()):
        results["caiman"] = {channel: measure(read_block(path, start, args.n_frames), args.margin, args.tiles) for channel, path in caiman.items()}
    else:
        print("No CaImAn result in", source / MC_DIR, ": the comparison with it is left out.", flush=True)

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    for label in args.variants:
        t0 = time.time()
        reg_neuron, reg_astro, outputs = register(neuron, astro, VARIANTS[label], args, device)
        print(f"{label}: registered in {time.time() - t0:.0f} s", flush=True)
        save_variant(output, label, reg_neuron, reg_astro, outputs, args.save_frames)
        results[f"suite2p_{label}"] = {"neuron": measure(reg_neuron, args.margin, args.tiles), "astro": measure(reg_astro, args.margin, args.tiles)}
        del reg_neuron, reg_astro

    np.savez(output / "per_frame_measures.npz", **{f"{method}_{channel}_{key}": value for method, channels in results.items() for channel, m in channels.items() for key, value in m["frames"].items()})
    summary = {method: {channel: {k: v for k, v in m.items() if k != "frames"} for channel, m in channels.items()} for method, channels in results.items()}
    summary["settings"] = {"start": start, "n_frames": args.n_frames, "margin": args.margin, "tiles": args.tiles, "max_reg_shift": args.max_reg_shift, "caiman_files": {c: {"modified": time.ctime(p.stat().st_mtime), "bytes": p.stat().st_size} for c, p in caiman.items() if p.exists()}, "smooth_sigma_time": args.smooth_sigma_time, "two_step": args.two_step, "variants": {v: VARIANTS[v] for v in args.variants}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for channel in ("neuron", "astro"):
        print(f"\n{channel} channel ({args.n_frames} frames, {args.margin} px border left out)")
        print(f"{'method':<24}{'corr':>8}{'corr p5':>9}{'rigid res':>11}{'rigid p95':>11}{'local res':>11}{'local p95':>11}{'sharp':>10}")
        for method, channels in results.items():
            m = channels[channel]
            print(f"{method:<24}{m['corr_mean']:>8.3f}{m['corr_p5']:>9.3f}{m['rigid_res_mean']:>11.2f}{m['rigid_res_p95']:>11.2f}{m['local_res_mean']:>11.2f}{m['local_res_p95']:>11.2f}{m['sharp']:>10.4f}")
    print("\nSaved in", output, flush=True)


if __name__ == "__main__":
    main()
