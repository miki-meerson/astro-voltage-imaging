from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, binary_erosion

from app.db import run_repository
from app.services import caches, motion_control, polarity
from app.services.runs import run_dir
from app.services.suite2p_data import experiment_stat_cells
from app.settings import Settings
from utils import globals_utils as g
from utils.cluster_result import cluster_records, load_cluster_result
from utils.db_utils import collect_cluster_result_metadata
from utils.format_utils import format_p
from utils.hypotheses import hypothesis_name
from utils.movie_utils import get_astro_mean_image, read_frame_rate, read_pixel_size_um
from utils.paths_utils import PathKind, path_for, resolve_sta_paths, sta_dir_of_run
from utils.scale_bar import format_length_um, scale_bar_length_um, um_per_pixel
from utils.suite2p_utils import suite2p_roi_mask

RESULT_ORDER = {
    g.ALL_GROUP: 0,
    g.ANATOMY_GROUP: 1,
    "behavioral_active": 2,
    "behavioral_inactive": 3,
}
NEURON_COLOR = "#f7d154"
MOTION_LOST_COLOR = "#b9c1c9"  # a cluster that is gone with the motion regressed out (cell_results.js draws its trace in the same grey)
PANEL = "#0b0f14"


def _font(size: int):
    for name in ("arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _gray_rgb(image: np.ndarray) -> Image.Image:
    image = np.asarray(image, dtype=np.float32)
    lo, hi = np.nanpercentile(image, [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.nanmin(image)), float(np.nanmax(image))
    scaled = np.clip((image - lo) / max(hi - lo, 1e-6), 0, 1)
    gray = (scaled * 255).astype(np.uint8)
    return Image.fromarray(gray, mode="L").convert("RGBA")


def _image_response(image: Image.Image) -> BytesIO:
    bio = BytesIO()
    image.convert("RGB").save(bio, format="PNG", optimize=False, compress_level=1)
    bio.seek(0)
    return bio


def _overlay_mask_pixels(base: Image.Image, mask: np.ndarray, color: str, alpha: float = 0.9, halo: str | None = None) -> Image.Image:
    """`base` with the outline of `mask` drawn in `color`; with a `halo` colour the outline has a one-pixel border of it on both sides, to stand out on a picture of its own colour."""
    if mask is None or not np.asarray(mask).any():
        return base
    if np.asarray(mask).shape != (base.height, base.width):
        return base
    mask = np.asarray(mask, dtype=bool)
    outline = mask & ~binary_erosion(mask)
    if not outline.any():
        outline = mask
    result = base.convert("RGBA")
    for shown, shade in (([(binary_dilation(outline), halo)] if halo else []) + [(outline, color)]):
        rgba = np.zeros((shown.shape[0], shown.shape[1], 4), dtype=np.uint8)
        shade = shade.lstrip("#")
        rgba[..., :3] = tuple(int(shade[i : i + 2], 16) for i in (0, 2, 4))
        rgba[..., 3] = (shown.astype(np.float32) * 255 * float(alpha)).astype(np.uint8)
        result = Image.alpha_composite(result, Image.fromarray(rgba, mode="RGBA"))
    return result


def draw_scale_bar(image: Image.Image, um_per_px: float, left: int = 12) -> Image.Image:
    """`image` with a scale bar in its bottom left corner (`left` pixels from the left edge): a round length (utils/scale_bar.py) of at most a fifth of its width, white on a dark
    outline, with its label above. `um_per_px`: micrometres in one pixel of `image`. Draws on the image itself and returns it."""
    length_um = scale_bar_length_um(image.width * um_per_px)
    y, end = image.height - 14, left + length_um / um_per_px
    draw = ImageDraw.Draw(image)
    for color, width in ((PANEL, 7), ("#ffffff", 3)):
        draw.line((left, y, end, y), fill=color, width=width)
    draw.text((left, y - 26), format_length_um(length_um), fill="#ffffff", font=_font(15), stroke_width=2, stroke_fill=PANEL)
    return image


def _fit_tile(image: Image.Image, size: tuple[int, int], um_per_px: float | None = None) -> Image.Image:
    """`image` fitted into a tile of `size` (the whole image, centred), with a scale bar when `um_per_px` (micrometres in one pixel of `image`) is given."""
    tile = Image.new("RGBA", size, PANEL)
    scale = min(size[0] / max(image.width, 1), size[1] / max(image.height, 1))
    work = image.resize((max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale)))), Image.Resampling.BICUBIC)
    offset = ((size[0] - work.width) // 2, (size[1] - work.height) // 2)
    tile.alpha_composite(work.convert("RGBA"), offset)
    return tile if um_per_px is None else draw_scale_bar(tile, um_per_px / scale, offset[0] + 12)


def _message(title: str, message: str) -> BytesIO:
    img = Image.new("RGB", (1000, 320), "#10151c")
    draw = ImageDraw.Draw(img)
    font_big = _font(28)
    font = _font(18)
    draw.text((500, 120), title, fill="#edf3fa", font=font_big, anchor="mm")
    draw.text((500, 175), message[:180], fill="#9aa8b7", font=font, anchor="mm")
    return _image_response(img)


def _cluster_color(cluster: dict) -> str:
    return polarity.polarity_color(polarity.polarity_from_sign(str(cluster.get("sign", ""))))


def _display_cluster_mask(
    mask: np.ndarray,
    full_shape: tuple[int, int],
    shown_shape: tuple[int, int],
    crop: tuple[int, int, int, int] | None,
) -> np.ndarray | None:
    mask = np.asarray(mask, dtype=bool)
    if mask.shape == shown_shape:
        return mask
    if crop is not None and mask.shape == full_shape:
        y0, y1, x0, x1 = crop
        cropped = mask[y0:y1, x0:x1]
        return cropped if cropped.shape == shown_shape else None
    if crop is None and mask.shape == full_shape:
        return mask
    return None


def _astro_mean_image(paths, spatial_bin: int) -> np.ndarray | None:
    key = ("astro_mean", str(paths.mc_dir), int(spatial_bin))
    image = caches.MEAN_IMAGE.get(key)
    if image is None:
        try:
            astro_mean = get_astro_mean_image(paths.mc_dir, spatial_bin=int(spatial_bin))
        except (OSError, ValueError):  # the motion-corrected mean image is not saved: the tile says so
            return None
        image = polarity.to_biological(astro_mean)  # astro_mean_image.npy is raw; the binned movies are already flipped, so flip this one to match
        caches.MEAN_IMAGE.put(key, image)
    return image


def _result_rows(settings: Settings, neuron_row, step: str):
    """(newest completed run of the hypothesis `step`, its sta-analysis folder, the newest version of each result file of the cell in display
    order). Raises FileNotFoundError saying what is missing."""
    sta_run = run_repository.latest_run(settings, int(neuron_row["experiment_id"]), step)
    if sta_run is None:
        raise FileNotFoundError(f"No completed run of hypothesis '{hypothesis_name(step)}' is available for this experiment.")
    sta_dir = sta_dir_of_run(run_dir(settings, int(sta_run["id"]), bool(sta_run["is_test"])))
    if not sta_dir.exists():
        raise FileNotFoundError(f"The STA output folder was not found: {sta_dir}")
    cell_id = int(neuron_row["pipeline_neuron_id"])
    result_df = collect_cluster_result_metadata(sta_dir, [cell_id])
    if result_df.empty:
        raise FileNotFoundError(f"No STA result files were found for cell {cell_id}.")
    rows = result_df.sort_values("version").groupby("result_type", as_index=False).tail(1)
    rows = rows.assign(_order=rows["result_type"].map(lambda x: RESULT_ORDER.get(str(x), 100))).sort_values(["_order", "result_type"])
    return sta_run, sta_dir, rows


def _load_result(path):
    """The parsed cluster result file (see load_cluster_result), kept in memory by file and modification time."""
    key = (str(path), int(Path(path).stat().st_mtime_ns))
    result = caches.CLUSTER_RESULT.get(key)
    if result is None:
        result = load_cluster_result(path)
        caches.CLUSTER_RESULT.put(key, result)
    return result


def cell_result_cards(settings: Settings, neuron_row, step: str) -> list[dict]:
    """One card per result type of a cell for the Cells tab: {result_type, title, n_peaks, n_significant, tested_window, fps, clusters: [{polarity, p,
    first_rel, last_rel, n_px (pixels of the result), area_um2, t, trace}]} with plain numbers only (the page draws the plots). Raises FileNotFoundError when there is nothing to show and
    ValueError when the pixel size cannot be read from Experiment.xml."""
    _, _, rows = _result_rows(settings, neuron_row, step)
    fps, pixel_um = read_frame_rate(neuron_row["source_path"]), read_pixel_size_um(neuron_row["source_path"])
    statuses = motion_control.cluster_motion_status(settings, neuron_row, step)
    cards = []
    for row in rows.itertuples():
        effect, t_rel, clusters, meta = _load_result(row.path)
        found = []
        for record in cluster_records(effect, t_rel, clusters, meta):
            mask = record.pop("mask")
            after = statuses.get(motion_control.cluster_key(row.result_type, record["sign"], record["p"], record["mass"]))  # what became of it with the motion regressed out
            found.append({
                **record, "polarity": polarity.polarity_from_sign(record["sign"]), "n_px": int(mask.sum()),
                "motion_status": None if after is None else after["status"], "regressed": None if after is None else after["regressed"],
                "area_um2": round(int(mask.sum()) * um_per_pixel(pixel_um, int(meta["spatial_bin"])) ** 2, 1),  # a pixel of the result is a block of recorded pixels
                "t": [round(float(v), 2) for v in record["t"]], "trace": [round(float(v), 5) for v in record["trace"]],
            })
        cards.append({
            "result_type": str(row.result_type), "title": str(row.result_type).replace("_", " ").title(), "n_peaks": int(row.n_peaks),
            "n_significant": int(row.n_significant_clusters), "tested_window": [int(v) for v in meta["tested_window"]], "fps": fps, "clusters": found,
        })
    return cards


def _map_image(paths, stat_cells, cell_id: int, result, lost: frozenset = frozenset(), result_type: str = "") -> Image.Image | None:
    """The mean image of a result (cropped for the anatomy result) with its significant clusters (sign colours; grey for the keys in `lost`, the clusters that are gone with the motion
    regressed out) and the cell outline drawn on it."""
    effect, _, clusters, meta = result
    spatial_bin = int(meta["spatial_bin"])
    mean_img = _astro_mean_image(paths, spatial_bin)  # the saved mean image: a page never reads a movie to build a view
    if mean_img is None:
        return None
    crop = meta["anatomy_crop_bounds"] if meta["anatomy_crop_bounds"] is not None and effect.shape[1:] != mean_img.shape else None
    neuron = suite2p_roi_mask(cell_id, stat_cells, mean_img.shape, spatial_bin) if cell_id >= 0 else np.zeros(mean_img.shape, dtype=bool)  # a pooled result has no cell
    shown_img, shown_neuron = mean_img, neuron
    if crop is not None:
        y0, y1, x0, x1 = crop
        shown_img, shown_neuron = mean_img[y0:y1, x0:x1], neuron[y0:y1, x0:x1]
    image = _gray_rgb(shown_img)
    for cluster, mask in clusters:
        shown = _display_cluster_mask(mask, mean_img.shape, shown_img.shape, crop)
        if shown is not None:
            gone = motion_control.cluster_key(result_type, cluster["sign"], cluster["p_value"], cluster["mass"]) in lost
            image = _overlay_mask_pixels(image, shown, MOTION_LOST_COLOR if gone else _cluster_color(cluster), 0.95, halo=PANEL if gone else None)  # a grey outline needs a dark border on the grey mean image
    return _overlay_mask_pixels(image, shown_neuron, NEURON_COLOR, 0.95)


MAP_SIZE = 640


def render_result_map(settings: Settings, neuron_row, step: str, result_type: str) -> BytesIO:
    """The square map image of one result type of a cell (no text: the page writes the labels)."""
    try:
        sta_run, _, rows = _result_rows(settings, neuron_row, step)
        match = rows[rows["result_type"].astype(str) == result_type]
        if match.empty:
            return _message("STA map", f"This cell has no '{result_type}' result in this run.")
        row = next(match.itertuples())
        lost = frozenset(key for key, after in motion_control.cluster_motion_status(settings, neuron_row, step).items() if after["status"] == g.MOTION_LOST and key[0] == result_type)
        key = ("map", int(sta_run["id"]), int(neuron_row["pipeline_neuron_id"]), result_type, int(row.version), int(Path(row.path).stat().st_mtime_ns), polarity.RAW_TO_BIOLOGICAL, lost)
        cached = caches.STA_SUMMARY_PNG.get(key)
        if cached is not None:
            return BytesIO(cached)
        source_path = neuron_row["source_path"]
        paths = resolve_sta_paths(source_path, path_for(PathKind.STA_ALGORITHM_HOME, run_dir(settings, int(sta_run["id"]), bool(sta_run["is_test"]))))
        try:
            stat_cells = experiment_stat_cells(source_path)
        except (OSError, ValueError, IndexError, KeyError) as exc:
            return _message("STA map", f"Could not read Suite2p outlines: {exc}")
        result = _load_result(row.path)
        image = _map_image(paths, stat_cells, int(neuron_row["pipeline_neuron_id"]), result, lost, result_type)
        if image is None:
            return _message("STA map", "The mean image of this result is missing.")
        um_per_px = um_per_pixel(read_pixel_size_um(source_path), int(result[3]["spatial_bin"]))  # a pixel of the map is a block of recorded pixels
    except (FileNotFoundError, ValueError) as exc:  # a missing file, or no pixel size in Experiment.xml: the picture says so
        return _message("STA map", str(exc))
    response = _image_response(_fit_tile(image, (MAP_SIZE, MAP_SIZE), um_per_px))
    caches.STA_SUMMARY_PNG.put(key, response.getvalue())
    response.seek(0)
    return response


R2_STOPS = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], dtype=np.float32)  # the colours of R^2 from 0 up to the top of the scale (dark violet to yellow)


def render_motion_r2_map(settings: Settings, experiment_id: int, source_path: str, neuron_row=None, step: str | None = None) -> BytesIO:
    """The map of the variance explained by motion in every pixel (the motion regression) of the experiment folder `source_path`; for a cell (`neuron_row`, with the hypothesis `step`) also its ROI
    (yellow) and the clusters it had before the regression (sign colours) outlined on it. The scale runs from 0 to the 99.5th percentile of the map, written on the picture; the scale bar is in
    micrometres."""
    try:
        clusters = [] if neuron_row is None else motion_control.cell_comparison_clusters(settings, neuron_row, step)[0]
        regression = motion_control.motion_r2(settings, experiment_id, source_path)
        r2, valid = regression["r2"], regression["valid"]
        top = max(0.05, float(np.percentile(r2[valid], 99.5)))
        position = np.clip(r2 / top, 0, 1) * (len(R2_STOPS) - 1)
        below = np.minimum(np.floor(position).astype(int), len(R2_STOPS) - 2)
        colours = (R2_STOPS[below] * (1 - (position - below)[..., None]) + R2_STOPS[below + 1] * (position - below)[..., None]).astype(np.uint8)
        colours[~valid] = (11, 15, 20)  # the border the registration moved in is not analysed: dark, like the tile around the map
        image = Image.fromarray(colours, mode="RGB").convert("RGBA")
        for cluster in clusters:
            if cluster["original"] is not None:
                mask = np.zeros(r2.shape, dtype=bool)
                mask[np.asarray(cluster["original"]["ys"], dtype=int), np.asarray(cluster["original"]["xs"], dtype=int)] = True
                image = _overlay_mask_pixels(image, mask, polarity.polarity_color(polarity.polarity_from_sign(cluster["sign"])), 0.95)
        if neuron_row is not None and int(neuron_row["pipeline_neuron_id"]) >= 0:  # a pooled result has no cell
            image = _overlay_mask_pixels(image, suite2p_roi_mask(int(neuron_row["pipeline_neuron_id"]), experiment_stat_cells(source_path), r2.shape, 1), NEURON_COLOR, 0.95)
        tile = _fit_tile(image, (MAP_SIZE, MAP_SIZE), um_per_pixel(read_pixel_size_um(source_path), 1))
    except (FileNotFoundError, ValueError, OSError, IndexError) as exc:  # a saved result or the pixel size is missing, or a cluster does not fit the map: the picture says so
        return _message("Variance explained by motion", str(exc))
    draw = ImageDraw.Draw(tile)
    left, base, width = MAP_SIZE - 150, MAP_SIZE - 28, 130
    for column in range(width):
        along = column / (width - 1) * (len(R2_STOPS) - 1)
        index = min(int(along), len(R2_STOPS) - 2)
        draw.line((left + column, base, left + column, base + 9), fill=tuple(int(v) for v in R2_STOPS[index] * (1 - (along - index)) + R2_STOPS[index + 1] * (along - index)))
    draw.text((left, base - 4), "0", fill="#ffffff", font=_font(14), stroke_width=2, stroke_fill=PANEL, anchor="ls")
    draw.text((left + width, base - 4), f"R² {top:.2f}", fill="#ffffff", font=_font(14), stroke_width=2, stroke_fill=PANEL, anchor="rs")
    return _image_response(tile)


MOTION_SERIES_LABELS = {
    "dy": "Registration shift dy (µm)",
    "dx": "Registration shift dx (µm)",
    "shift_mag": "Shift magnitude (µm)",
    "jerk": "Frame-to-frame jerk (µm)",
    "reg_corr": "Registration quality (corr. to mean)",
}
MOTION_LENGTH_SERIES = ("dy", "dx", "shift_mag", "jerk")  # saved in recorded pixels, shown in micrometres


def _motion_verdict(flag: bool, p_family: float, alpha: float, p_floor: float) -> tuple[str, str]:
    """(kind, sentence) of the motion test of a cell: kind is flag, unresolved, none or few_spikes."""
    if flag:
        return "flag", f"The spikes of this cell are time-locked to motion (p = {format_p(p_family)}, corrected over the 5 measures, limit {alpha:g}). Treat its clusters with caution."
    if p_floor > alpha:
        return "unresolved", f"Cannot resolve p <= {alpha:g}: only {int(round(1 / p_floor)) - 1} random copies (the smallest possible p is {format_p(p_floor)}). Read the curves against the grey band."
    if np.isfinite(p_family):
        return "none", f"No spike-locked motion found (p = {format_p(p_family)}, corrected over the 5 measures, limit {alpha:g}). The shifts are the motion that was corrected; motion left after the correction shows only in the registration quality."
    return "few_spikes", "There are not enough spikes for the motion test."


def cell_motion(settings: Settings, neuron_row, step: str) -> dict:
    """The motion test of a cell from the run of the hypothesis `step`, as plain numbers for the page to draw: {n_peaks, p, alpha, verdict, text, fps,
    series: [{name, label, rels, observed, null_mean, null_sd, p, z}]}. Raises FileNotFoundError when the run or the test result is missing."""
    sta_run = run_repository.latest_run(settings, int(neuron_row["experiment_id"]), step)
    if sta_run is None:
        raise FileNotFoundError(f"No completed run of hypothesis '{hypothesis_name(step)}' is available for this experiment.")
    path = path_for(PathKind.MOTION_STA, sta_dir_of_run(run_dir(settings, int(sta_run["id"]), bool(sta_run["is_test"]))), cell=int(neuron_row["pipeline_neuron_id"]))
    if not path.exists():
        raise FileNotFoundError("The motion test was not computed for this cell. The STA Maps step writes it: rerun the analysis for this hypothesis.")

    def numbers(values):
        return [None if not np.isfinite(v) else round(float(v), 6) for v in np.asarray(values, dtype=float).ravel()]

    pixel_um = read_pixel_size_um(neuron_row["source_path"])  # raises when Experiment.xml has no pixel size: the shifts cannot be given in micrometres
    with np.load(path, allow_pickle=True) as d:
        names = [str(n) for n in d["series_names"]]
        rels = [int(v) for v in np.asarray(d["rels_analysis"]).ravel()]
        flag, p_family, alpha, p_floor = bool(d["flag"]), float(d["p_family"]), float(d["flag_alpha"]), float(d["p_floor"])
        unit = {name: pixel_um if name in MOTION_LENGTH_SERIES else 1.0 for name in names}  # micrometres per saved unit
        series = [{
            "name": name, "label": MOTION_SERIES_LABELS.get(name, name), "rels": rels, "observed": numbers(np.asarray(d["observed"][i]) * unit[name]), "null_mean": numbers(np.asarray(d["null_mean"][i]) * unit[name]),
            "null_sd": numbers(np.asarray(d["null_sd"][i]) * unit[name]), "p": numbers([d["p"][i]])[0], "z": numbers([d["z"][i]])[0],
        } for i, name in enumerate(names)]
        n_peaks = int(d["n_peaks_used"])
    verdict, text = _motion_verdict(flag, p_family, alpha, p_floor)
    return {"n_peaks": n_peaks, "p": None if not np.isfinite(p_family) else p_family, "alpha": alpha, "verdict": verdict, "text": text, "series": series,
            "fps": read_frame_rate(neuron_row["source_path"])}
