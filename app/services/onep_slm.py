"""The blue SLM regions of a 1P experiment over its movie, for the page (the SLM tab): the widefield images of the FOV folder above the experiment and the rectangle of that FOV the movie is
taken from (Experiment.xml). Nothing is written; the page draws the overlay."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from app.db import run_repository
from app.services.onep import onep_experiment
from app.services.runs import run_dir
from app.settings import Settings
from utils import globals_utils as g
from utils.movie_utils import image_to_uint8, read_onep_crop, read_onep_parameters, to_base64
from utils.paths_utils import PathKind, fov_images, path_for

LOW_PERCENTILE, HIGH_PERCENTILE = 1.0, 99.9  # the grey scale of an image


def _scaled(path) -> np.ndarray:
    """The image of a tif on its grey scale, as unsigned bytes. A ValueError for a tif that is not one image."""
    image = np.asarray(tifffile.imread(path, is_ome=False), dtype=np.float64)
    if image.ndim != 2:
        raise ValueError(f"{path.name} has the shape {image.shape}: a FOV image is one 2D frame.")
    return image_to_uint8(image, LOW_PERCENTILE, HIGH_PERCENTILE)


def _bytes(path) -> tuple[str, int, int]:
    """(the image as unsigned bytes on its grey scale, base64; its height; its width)."""
    shown = _scaled(path)
    return to_base64(shown), int(shown.shape[0]), int(shown.shape[1])


def _experiment_with_blue_image(settings: Settings, experiment_id: int) -> tuple[dict, dict]:
    """(the 1P experiment, the FOV images next to it). FileNotFoundError naming the file when the FOV folder has no blue SLM image."""
    exp = onep_experiment(settings, experiment_id)
    images = fov_images(exp["source_path"])
    if not images["blue_slm"]:
        raise FileNotFoundError(f"The blue SLM image ({g.FOV_BLUE_SLM_GLOB}) was not found in {Path(exp['source_path']).parent}: it is saved next to the experiment folder by the microscope.")
    return exp, images


def spot_level(shown: np.ndarray, percent: float) -> int:
    """The grey value that `percent` of the pixels of the image are not above: the spots are the pixels above it."""
    cumulative = np.cumsum(np.bincount(shown.ravel(), minlength=256))
    return int(np.searchsorted(cumulative, shown.size * percent / 100.0))


def movie_mean(settings: Settings, experiment_id: int) -> tuple[str, int, int] | None:
    """The mean image of the movie (unsigned bytes on its grey scale, base64; height; width) from the newest completed STA run, which saved it; None when there is no such run."""
    run = run_repository.latest_run(settings, experiment_id, g.ONEP_STA_STEP)
    if run is None:
        return None
    with np.load(path_for(PathKind.ONEP_STA_BACKGROUND, run_dir(settings, int(run["id"]), bool(run["is_test"])))) as data:
        image = data["mean_image"]
    return to_base64(image_to_uint8(image, LOW_PERCENTILE, HIGH_PERCENTILE)), int(image.shape[0]), int(image.shape[1])


def slm_spots(settings: Settings, experiment_id: int, percent: float = 99.5, dx: int = 0, dy: int = 0) -> dict:
    """The blue SLM spots over the movie: {height, width (of the movie), mask (bytes, base64: 1 where the blue image of the FOV is above the grey value that `percent` of its pixels are below, in
    the movie rectangle moved by dx, dy pixels; 0 outside the image), n_pixels}. The same spots as the SLM tab draws. Raises FileNotFoundError naming the files when there is no blue SLM
    image, ValueError for a percentage outside 0 to 100."""
    if not 0 <= percent <= 100:
        raise ValueError(f"The share of pixels below the spots is a percentage between 0 and 100, not {percent}.")
    exp, images = _experiment_with_blue_image(settings, experiment_id)
    rect, shown = read_onep_crop(exp["source_path"]), _scaled(images["blue_slm"][0])
    mask = np.zeros((rect["height"], rect["width"]), dtype=np.uint8)
    top, left = rect["y"] + int(dy), rect["x"] + int(dx)
    y0, y1, x0, x1 = max(top, 0), min(top + rect["height"], shown.shape[0]), max(left, 0), min(left + rect["width"], shown.shape[1])
    if y1 > y0 and x1 > x0:
        mask[y0 - top:y1 - top, x0 - left:x1 - left] = shown[y0:y1, x0:x1] > spot_level(shown, percent)
    return {"height": rect["height"], "width": rect["width"], "mask": to_base64(mask), "n_pixels": int(mask.sum())}


def slm_data(settings: Settings, experiment_id: int) -> dict:
    """{pixel_um, rect {x, y, width, height} (the movie in the FOV images), height, width (of the FOV images), blue (the blue SLM image, unsigned bytes, base64), blue_name, widefield (the red
    widefield image of the z of the experiment, or None), widefield_name, mean (the mean image of the movie, unsigned bytes, base64, rect height x width; None until the STA has run)}. Raises FileNotFoundError naming the files when the FOV folder has no blue SLM image, ValueError when the rectangle
    does not fit the image."""
    exp, images = _experiment_with_blue_image(settings, experiment_id)
    rect = read_onep_crop(exp["source_path"])
    blue, height, width = _bytes(images["blue_slm"][0])
    if rect["x"] + rect["width"] > width or rect["y"] + rect["height"] > height:
        raise ValueError(f"The movie rectangle (x {rect['x']}, y {rect['y']}, {rect['width']} x {rect['height']} px) does not fit the {width} x {height} px FOV image.")
    wide = next((p for p in images["widefield"] if f"z-{exp['z_plane']}" in p.name), images["widefield"][0] if images["widefield"] else None)
    widefield = _bytes(wide)[0] if wide else None
    mean = movie_mean(settings, experiment_id)
    if mean and mean[1:] != (rect["height"], rect["width"]):
        raise ValueError(f"The mean image of the STA run is {mean[2]} x {mean[1]} px but the movie rectangle is {rect['width']} x {rect['height']} px.")
    return {"pixel_um": read_onep_parameters(exp["source_path"])["pixel_um"], "rect": rect, "height": height, "width": width, "blue": blue, "blue_name": images["blue_slm"][0].name,
            "widefield": widefield, "widefield_name": wide.name if wide else None, "mean": mean[0] if mean else None}
