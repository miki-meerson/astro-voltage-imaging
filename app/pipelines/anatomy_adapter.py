from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app.services.visualizations import _font, _gray_rgb, draw_scale_bar
from utils import globals_utils as g
from utils.file_utils import write_json
from utils.movie_utils import read_astro_movie, read_pixel_size_um, spatial_bin_movie
from utils.scale_bar import um_per_pixel
from utils.sta_trace_utils import crop_bounds
from utils.suite2p_utils import load_suite2p_context, neuron_centroid_binned
from utils.paths_utils import PathKind, path_for, resolve_sta_paths




def radius_in_pixels(params: dict, pixel_um: float) -> tuple[float, int]:
    """(the radius in micrometres, the radius in full-resolution pixels) of the anatomical window of a run: `anatomy_radius_um` of the params (default g.ANATOMY_RADIUS_UM) over the size of a
    pixel. A ValueError when the params still have the old `anatomy_radius_binned` (a number of pixels: the same number is a different piece of tissue at a different zoom) or the radius
    is not positive."""
    if "anatomy_radius_binned" in params or "default_radius_binned" in params:
        raise ValueError("The anatomy radius is set in micrometres now: replace anatomy_radius_binned by anatomy_radius_um in defaults.anatomy of the configuration.")
    radius_um = float(params.get("anatomy_radius_um", g.ANATOMY_RADIUS_UM))
    if not radius_um > 0:
        raise ValueError(f"anatomy_radius_um must be positive, not {radius_um}.")
    return radius_um, max(1, int(round(radius_um / pixel_um)))


def _sampled_mean_binned_movie(movie_path: Path, spatial_bin: int, max_frames: int = 1000) -> np.ndarray:
    movie = read_astro_movie(str(movie_path), as_memmap=True)
    frame_count = int(movie.shape[0])
    step = max(1, int(np.ceil(frame_count / max_frames)))
    indices = np.arange(0, frame_count, step, dtype=int)
    sample = spatial_bin_movie(np.asarray(movie[0:1], dtype=np.float32), spatial_bin)
    acc = np.zeros(sample.shape[1:], dtype=np.float64)
    count = 0
    chunk_size = 64
    for offset in range(0, indices.size, chunk_size):
        chunk_idx = indices[offset : offset + chunk_size]
        chunk = spatial_bin_movie(np.asarray(movie[chunk_idx], dtype=np.float32), spatial_bin)
        acc += np.asarray(chunk, dtype=np.float64).sum(axis=0)
        count += int(chunk.shape[0])
    return (acc / max(count, 1)).astype(np.float32)


def _draw_preview(path: Path, mean_image: np.ndarray, suite2p_ctx: dict, radius_um: float, radius: int, spatial_bin: int, pixel_um: float, max_cells: int = 8) -> None:
    cells = list(range(min(int(suite2p_ctx["n_cells"]), max_cells)))
    tile_w, tile_h = 260, 260
    cols = min(4, max(1, len(cells)))
    rows = int(np.ceil(max(1, len(cells)) / cols))
    margin, title_h, gap = 18, 58, 14
    w = margin * 2 + cols * tile_w + (cols - 1) * gap
    h = title_h + margin + rows * tile_h + (rows - 1) * gap
    canvas = Image.new("RGB", (w, h), "#0e1116")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 18), f"Anatomy Crop Preview | radius {radius_um:g} µm", fill="#e7edf4", font=_font(22))

    base = _gray_rgb(mean_image).convert("RGB")
    scale = min(tile_w / max(base.width, 1), tile_h / max(base.height, 1))
    shown = base.resize((max(1, int(base.width * scale)), max(1, int(base.height * scale))), Image.Resampling.NEAREST)

    for idx, cell_id in enumerate(cells):
        col, row = idx % cols, idx // cols
        x0 = margin + col * (tile_w + gap)
        y0 = title_h + row * (tile_h + gap)
        tile = Image.new("RGB", (tile_w, tile_h), "#111821")
        ox, oy = (tile_w - shown.width) // 2, (tile_h - shown.height) // 2
        tile.paste(shown, (ox, oy))
        td = ImageDraw.Draw(tile)
        center = neuron_centroid_binned(cell_id, spatial_bin, mean_image.shape, suite2p_ctx)
        cy = oy + int(round(center[0] * scale))
        cx = ox + int(round(center[1] * scale))
        y_min, y_max, x_min, x_max = crop_bounds(center, radius, mean_image.shape)
        rect = (
            ox + int(round(x_min * scale)),
            oy + int(round(y_min * scale)),
            ox + int(round(x_max * scale)),
            oy + int(round(y_max * scale)),
        )
        td.rectangle(rect, outline="#37c6a6", width=2)
        td.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill="#f7d154")
        td.text((10, 10), f"Cell {cell_id}", fill="#e7edf4", font=_font(15))
        draw_scale_bar(tile, um_per_pixel(pixel_um, spatial_bin) / scale, ox + 8)  # a pixel of the picture is a block of recorded pixels, shown at `scale`
        canvas.paste(tile, (x0, y0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--params-json", default="{}")
    args = ap.parse_args()

    home = Path(args.experiment)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    params = json.loads(args.params_json or "{}")
    spatial_bin = int(params.get("spatial_bin", 8))
    pixel_um = read_pixel_size_um(home)
    radius_um, radius_px = radius_in_pixels(params, pixel_um)
    radius = max(1, math.ceil(radius_px / spatial_bin))  # in the pixels of the binned mean image of this step: the preview
    paths = resolve_sta_paths(home)

    mean_image = _sampled_mean_binned_movie(paths.astro_movie_path, spatial_bin)
    suite2p_ctx = load_suite2p_context(paths.suite2p_path)
    sta_dir = path_for(PathKind.RUN_STA_ANALYSIS, out)
    sta_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path_for(PathKind.ANATOMY_CROP_PARAMS, out),
        anatomy_radius_um=np.asarray(radius_um, dtype=np.float64),
        anatomy_radius_fullres_px=np.asarray(radius_px, dtype=np.int32),
        spatial_bin=np.asarray(spatial_bin, dtype=np.int32),
        home_dir=str(home),
        source="astro-analysis-pipeline anatomy_adapter",
        n_review_cells=np.asarray(int(suite2p_ctx["n_cells"]), dtype=np.int32),
    )
    np.save(path_for(PathKind.MEAN_ASTRO_BINNED, sta_dir), mean_image.astype(np.float32))
    _draw_preview(path_for(PathKind.ANATOMY_CROP_PREVIEW_PNG, out), mean_image, suite2p_ctx, radius_um, radius, spatial_bin, pixel_um)
    write_json(
        path_for(PathKind.RUN_METRICS_JSON, out),
        {
            "anatomy_radius_um": radius_um,
            "anatomy_radius_fullres_px": radius_px,
            "spatial_bin": spatial_bin,
            "n_cells": int(suite2p_ctx["n_cells"]),
            "output": path_for(PathKind.ANATOMY_CROP_PARAMS, "").as_posix(),
        },
    )


if __name__ == "__main__":
    main()
