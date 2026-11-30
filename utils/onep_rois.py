"""PCA / ICA ROIs of the stim-triggered average (STA) movies of a 1P experiment, and a test of them against the background (the notebook's ROI extraction and its null).

For every group of stims of a finished STA run (utils/onep_sta.py), on its STA movie (by default the one with the background regressed out):

1. PCA of the movie (time x pixels, each pixel's mean removed), then spatial ICA of the first `n_pcs` maps down to `n_ics` independent maps (`extract_rois`). Each map is smoothed, standardised
   and thresholded at `threshold_z` standard deviations, in both signs; every connected blob is a candidate. Blobs of cell size and shape are kept (`min_area_um2` (in square micrometres, so the zoom does not matter) to `max_area_fraction` of the
   field, eccentricity at most `max_eccentricity`, solidity at least `min_solidity`), blobs that overlap (the overlap over the smaller blob more than `overlap`) and whose STA traces are correlated (more than `merge_corr`) are merged into one ROI (touching blobs with different dynamics stay separate ROIs), and the
   trace of a ROI is the mean of the movie over its pixels. A ROI is kept when its peak stands out from its own noise by `snr` noise SDs.
2. Is the response of the ROIs larger than that of the tissue around them? (`roi_null_test`) The null of a ROI is its own shape moved to every place in the tissue where `null_inside` of it is on
   tissue and it is `null_gap_px` pixels from every ROI, scored on the same STA movie the ROIs were found in. Regions of the same size and shape average out the same amount of noise, and the
   tissue is as bright and as noisy as the ROIs are (random scattered pixels, or the dark pixels the background regression uses, are quieter than a patch of tissue and made almost every ROI
   significant). Only places whose mean brightness is within `null_brightness_tol` of the ROI's, and whose mean baseline noise (the SD of the pixels over the frames before the stim) is within
   `null_noise_tol` of it, are compared with it (dF/F is noisier where the baseline is dim, and a ROI of a noisy region would otherwise be compared with quiet ones). The effect is the mean of the movie from the stim on minus its mean before it, as |effect|. p of a ROI is the share of places that reach its effect; p of the group is the same for
   the mean effect over its ROIs, one random place per ROI in each of `permutations` draws.

Pure numpy / scipy (no scikit-learn or scikit-image): `run_onep_rois` reads the files of a finished STA run and writes the run folder; the pages read them back. No Flask, no app imports."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label
from scipy.signal import correlate
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, Delaunay
from scipy.stats import spearmanr

from utils.file_utils import make_shared_dir, read_json, write_json
from utils.paths_utils import PathKind, path_for
from utils.sta_decomposition import fast_ica

DEFAULTS = {"source": "reg", "n_pcs": 20, "n_ics": 10, "smooth_sigma": 2.0, "threshold_z": 3.0, "min_area_um2": 10.0, "max_area_fraction": 0.05, "max_eccentricity": 0.98, "min_solidity": 0.5,
            "overlap": 0.5, "merge_corr": 0.7, "snr": 1.0, "permutations": 2000, "seed": 0, "null_inside": 0.9, "null_gap_px": 3, "null_brightness_tol": 0.15, "null_noise_tol": 0.3}  # the settings of the notebook, and of the null (see roi_null_test)
COURSES = {"reg": "course_reg", "pb": "course_pb"}  # the mean over the tissue of the STA movie of a source, in the group file
SOURCES = {"reg": "sta_reg", "pb": "sta_pb"}  # the STA movie the ROIs are found in: the key of `source` and the array of the group file
SIGNIFICANCE = 0.05  # a ROI is called significant below this p
NOISE_SCALE = 1.4826  # the median absolute deviation as a standard deviation of a normal distribution
EIGHT_NEIGHBOURS = np.ones((3, 3))
MIN_PLACES = 50  # the fewest places a ROI is compared with
MAX_PLACEMENT_TRIES = 100000  # random placements tried for a control trace


def blob_shape(mask: np.ndarray) -> tuple[int, float, float]:
    """(area, eccentricity, solidity) of a blob: its pixels, the eccentricity of the ellipse with the same second moments (0 a circle, 1 a line) and its area over the pixels of its convex hull."""
    ys, xs = np.nonzero(mask)
    area = ys.size
    if area < 3:
        return area, 0.0, 1.0
    covariance = np.cov(np.stack([ys, xs]).astype(float), bias=True)
    small, large = np.linalg.eigvalsh(covariance)
    eccentricity = 0.0 if large <= 0 else float(np.sqrt(max(0.0, 1.0 - small / large)))
    if small <= 1e-12:  # the pixels are on a line: there is no hull to be less solid than
        return area, eccentricity, 1.0
    points = np.stack([ys, xs], axis=1).astype(float)
    corners = points[ConvexHull(points).vertices]
    grid = np.stack(np.meshgrid(np.arange(ys.min(), ys.max() + 1), np.arange(xs.min(), xs.max() + 1), indexing="ij"), axis=-1).reshape(-1, 2)
    hull_pixels = int(np.count_nonzero(Delaunay(corners).find_simplex(grid) >= 0))
    return area, eccentricity, float(min(1.0, area / max(hull_pixels, 1)))


def spatial_ics(pc_maps: np.ndarray, n_ics: int, seed: int) -> np.ndarray:
    """The `n_ics` independent spatial maps (pixels x n_ics, unit variance) of the PCA maps (pixels x PCs): each PC centred over the pixels, whitened down to the strongest `n_ics`
    directions, then FastICA."""
    centred = pc_maps - pc_maps.mean(axis=0, keepdims=True)
    values, vectors = np.linalg.eigh(centred.T @ centred / centred.shape[0])
    top = np.argsort(values)[::-1][:n_ics]
    whitened = (vectors[:, top] / np.sqrt(np.maximum(values[top], np.finfo(np.float64).tiny))).T @ centred.T
    unmixing, _ = fast_ica(whitened, seed)
    return (unmixing @ whitened).T


def extract_rois(sta: np.ndarray, p: dict) -> dict:
    """The ROIs of an STA movie (time x rows x columns; `p` the settings with `pixel_um` added): {rois (the masks, n x rows x columns), traces (time x n), counts {candidates, filtered, merged, active}}. See the module text."""
    n_t, height, width = sta.shape
    x = sta.reshape(n_t, -1).T.astype(np.float64)  # pixels x time
    x -= x.mean(axis=1, keepdims=True)
    k = min(int(p["n_pcs"]), n_t, x.shape[0])
    pc_maps = np.linalg.svd(x, full_matrices=False)[0][:, :k]
    ic_maps = spatial_ics(pc_maps, min(int(p["n_ics"]), k), int(p["seed"]))
    ic_time = np.linalg.lstsq(ic_maps, x, rcond=None)[0].T  # the time course of each map: the least-squares fit to the movie
    ic_maps = ic_maps[:, np.argsort(-(ic_time.var(axis=0) * (ic_maps ** 2).sum(axis=0)))]  # the strongest first
    candidates = []
    for ic in ic_maps.T:
        smoothed = gaussian_filter(ic.reshape(height, width), float(p["smooth_sigma"]))
        z = (smoothed - smoothed.mean()) / smoothed.std()
        for sign in (1, -1):
            labels, n_blobs = label(sign * z > float(p["threshold_z"]), structure=EIGHT_NEIGHBOURS)
            candidates += [labels == j for j in range(1, n_blobs + 1)]
    max_area = float(p["max_area_fraction"]) * height * width
    min_area = float(p["min_area_um2"]) / float(p["pixel_um"]) ** 2  # a pixel is pixel_um micrometres wide
    filtered = []
    for blob in candidates:
        area, eccentricity, solidity = blob_shape(blob)
        if min_area <= area <= max_area and eccentricity <= float(p["max_eccentricity"]) and solidity >= float(p["min_solidity"]):
            filtered.append(blob)
    overlap = np.array([[(a & b).sum() / max(min(a.sum(), b.sum()), 1) for b in filtered] for a in filtered])
    if filtered:  # blobs are linked when they overlap and move together: touching blobs with different dynamics are different ROIs
        blob_traces = np.stack([sta[:, blob].mean(axis=1) for blob in filtered], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            similar = np.nan_to_num(np.corrcoef(blob_traces.T).reshape(len(filtered), len(filtered)))
    n_groups, group = connected_components((overlap > float(p["overlap"])) & (similar > float(p["merge_corr"])), directed=False) if filtered else (0, [])
    joined = [np.any([blob for blob, member in zip(filtered, group) if member == j], axis=0) for j in range(n_groups)]
    merged = [m for m in joined if m.sum() <= max_area]  # blobs that overlap in a chain can join into a region far larger than any ROI: the size limit holds for the merged ROI as well
    traces = np.stack([sta[:, m].mean(axis=1) for m in merged], axis=1) if merged else np.zeros((n_t, 0))
    base = np.median(traces, axis=0)
    noise = NOISE_SCALE * np.median(np.abs(traces - base), axis=0)
    active = (traces.max(axis=0) - base) / (noise + 1e-8) > float(p["snr"]) if merged else np.zeros(0, dtype=bool)
    return {"rois": np.stack([m for m, a in zip(merged, active) if a]) if active.any() else np.zeros((0, height, width), dtype=bool), "traces": traces[:, active],
            "counts": {"candidates": len(candidates), "filtered": len(filtered), "merged": len(joined), "too_large": len(joined) - len(merged), "active": int(active.sum())}}


def _placements(mask: np.ndarray, tissue: np.ndarray, excluded: np.ndarray, maps: dict, inside: float) -> dict:
    """The shape of the ROI `mask` moved to every place where at least the share `inside` of its pixels are in `tissue` and none is on `excluded`: for every such place the mean over the shape of each
    map of `maps` (effect, brightness, noise), {name: 1D array}, and `own` (the same means at the ROI itself). All places are scored at once by correlating the shape with the maps."""
    ys, xs = np.nonzero(mask)
    shape = np.zeros((ys.max() - ys.min() + 1, xs.max() - xs.min() + 1))
    shape[ys - ys.min(), xs - xs.min()] = 1.0

    def over(image: np.ndarray) -> np.ndarray:  # the sum of the image under the shape, for every place the shape fits in the field
        return correlate(image.astype(np.float64), shape, mode="valid", method="fft")

    allowed = (over(tissue) >= inside * shape.sum() - 1e-6) & (over(excluded) < 0.5)
    return {"own": {name: float(image[mask].mean()) for name, image in maps.items()}, **{name: over(image)[allowed] / shape.sum() for name, image in maps.items()}}


def _matched(found: dict, brightness_tol: float, noise_tol: float) -> tuple[np.ndarray, bool]:
    """(the effects of the places that look like the ROI: a brightness and a baseline noise within the tolerances (fractions: 0.15 is within 15%; 0 matches nothing, so it is off), whether the
    tolerances had to be relaxed). When fewer than MIN_PLACES places match, the MIN_PLACES that are closest to the ROI are used."""
    effects = np.abs(found["effect"])
    distance = np.zeros(effects.shape)
    for name, tol in (("brightness", brightness_tol), ("noise", noise_tol)):
        if tol > 0:
            distance = np.maximum(distance, np.abs(np.log(np.maximum(found[name], 1e-12) / max(found["own"][name], 1e-12))) / np.log1p(tol))
    if brightness_tol <= 0 and noise_tol <= 0:
        return effects, False
    near = distance <= 1.0
    if near.sum() >= MIN_PLACES:
        return effects[near], False
    return effects[np.argsort(distance)[:MIN_PLACES]], True


def roi_null_test(roi_masks: np.ndarray, roi_traces: np.ndarray, movie: np.ndarray, t: np.ndarray, tissue: np.ndarray, mean_image: np.ndarray, permutations: int, seed: int,
                  inside: float = DEFAULTS["null_inside"], gap_px: int = DEFAULTS["null_gap_px"], brightness_tol: float = DEFAULTS["null_brightness_tol"], noise_tol: float = DEFAULTS["null_noise_tol"]) -> dict:
    """Is the effect of the ROIs larger than that of regions of the same shapes, as bright and as noisy before the stim, elsewhere in the tissue? {roi_effect (|mean from the stim on - mean
    before it|, per ROI), p_roi, null_mean (the mean effect over the ROIs of one random placement of each, one per permutation), null_p95 (the 95th percentile of the effect of the placements, per
    ROI), group_effect, p_group, control_traces (one random placement per ROI: time x ROIs), n_places (per ROI), n_relaxed (the ROIs whose tolerances had to be relaxed)}. `movie` is the STA movie the
    ROIs were found in (the traces are its means over the ROIs), `t` the time of its frames from the stim, `tissue` the mask of the tissue, `mean_image` the brightness of the pixels. The null of a
    ROI is its own shape (so its size, and how much noise a patch of that shape averages out) moved to every place where `inside` of it is in the tissue, it is at least `gap_px` pixels from
    every ROI, its mean brightness is within `brightness_tol` of the ROI's and its mean baseline noise (the SD of the pixels over the frames before the stim) within `noise_tol` of the ROI's. A
    ValueError when there is no frame before or from the stim, or a ROI has no place to go to."""
    after, before = t >= 0, t < 0
    if not after.any() or not before.any():
        raise ValueError("The window needs frames before the stim and from it on to measure an effect.")
    rng = np.random.default_rng(seed)
    flat = movie.reshape(len(t), -1)
    maps = {"effect": movie[after].mean(axis=0) - movie[before].mean(axis=0), "brightness": mean_image, "noise": movie[before].std(axis=0)}
    excluded = binary_dilation(np.any(roi_masks, axis=0), iterations=int(gap_px))
    roi_effect = np.abs(roi_traces[after].mean(axis=0) - roi_traces[before].mean(axis=0))
    places, relaxed = [], 0
    for k, mask in enumerate(roi_masks):
        found = _placements(mask, tissue, excluded, maps, float(inside))
        if found["effect"].size == 0:
            raise ValueError(f"ROI {k + 1} ({int(mask.sum())} pixels) has no place to be moved to in the tissue, so it has nothing to be compared with.")
        effects, was_relaxed = _matched(found, float(brightness_tol), float(noise_tol))
        places.append(effects)
        relaxed += was_relaxed
    null = np.stack([rng.choice(found, permutations) for found in places], axis=1)  # permutations x ROIs
    null_mean = null.mean(axis=1)
    control = []
    for mask in roi_masks:  # one random placement of the shape, as a trace
        ys, xs = np.nonzero(mask)
        height, width = movie.shape[1:]
        for _ in range(MAX_PLACEMENT_TRIES):
            dy, dx = rng.integers(-ys.min(), height - ys.max()), rng.integers(-xs.min(), width - xs.max())
            yy, xx = ys + dy, xs + dx
            if not excluded[yy, xx].any() and tissue[yy, xx].mean() >= inside:
                break
        else:
            raise ValueError("No place was found for a control trace: the tissue is too small for the ROIs.")
        control.append(flat[:, yy * width + xx].mean(axis=1))
    p_roi = np.array([(1 + (found >= effect).sum()) / (found.size + 1) for found, effect in zip(places, roi_effect)])
    return {"roi_effect": roi_effect, "p_roi": p_roi, "null_mean": null_mean, "null_p95": np.array([np.percentile(found, 95) for found in places]), "group_effect": float(roi_effect.mean()),
            "p_group": float((1 + (null_mean >= roi_effect.mean()).sum()) / (permutations + 1)), "control_traces": np.stack(control, axis=1), "n_places": np.array([found.size for found in places]), "n_relaxed": int(relaxed)}


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """The Benjamini-Hochberg q values of the p values `p` (the false discovery rate at which each would just be called significant)."""
    order = np.argsort(p)
    q = np.empty(len(p))
    q[order] = np.minimum(1.0, np.minimum.accumulate((p[order] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1])
    return q


def split_half_test(movies: dict, t: np.ndarray, tissue: np.ndarray, mean_image: np.ndarray, p: dict) -> tuple[dict, dict]:
    """(summary, arrays) of the ROIs found in one half of the stims and tested in the other, both ways. summary {a_to_b, b_to_a}, each {found_in, tested_in, counts, n_rois and, with ROIs, n_significant, n_significant_bh,
    expected_significant, n_positive (ROIs whose response in the test half is up), mean_effect (the signed mean over the ROIs), group_effect, null_mean_p95, p_group, rois [{roi, px, effect,
    signed, p}]}. `movies` {a, b}: the STA movies of the two halves. The test half has not been used to find the ROIs, so selecting the ROIs does not help them pass: with nothing there,
    about the share SIGNIFICANCE of the ROIs is significant. arrays: for every direction with ROIs, `<direction>_masks` (the ROIs), `_found` and `_tested` (their traces in the half they were found
    in and in the other: time x ROIs), `_p` and `_signed` (their p and their signed effect in the test half)."""
    out, arrays = {}, {}
    for found_in, tested_in in (("a", "b"), ("b", "a")):
        found = extract_rois(movies[found_in], p)
        row = {"found_in": found_in, "tested_in": tested_in, "counts": found["counts"], "n_rois": int(len(found["rois"]))}
        if len(found["rois"]):
            movie = movies[tested_in]
            traces = np.stack([movie[:, m].mean(axis=1) for m in found["rois"]], axis=1)
            test = roi_null_test(found["rois"], traces, movie, t, tissue, mean_image, int(p["permutations"]), int(p["seed"]), float(p["null_inside"]), int(p["null_gap_px"]),
                                 float(p["null_brightness_tol"]), float(p["null_noise_tol"]))
            signed = traces[t >= 0].mean(axis=0) - traces[t < 0].mean(axis=0)
            row |= {"n_significant": int((test["p_roi"] < SIGNIFICANCE).sum()), "n_significant_bh": int((benjamini_hochberg(test["p_roi"]) < SIGNIFICANCE).sum()),
                    "expected_significant": round(SIGNIFICANCE * len(found["rois"]), 2), "n_positive": int((signed > 0).sum()), "mean_effect": float(signed.mean()), "group_effect": test["group_effect"],
                    "null_mean_p95": float(np.percentile(test["null_mean"], 95)), "p_group": test["p_group"],
                    "rois": [{"roi": i + 1, "px": int(found["rois"][i].sum()), "effect": float(test["roi_effect"][i]), "signed": float(signed[i]), "p": float(test["p_roi"][i])} for i in range(len(signed))]}
            key = f"{found_in}_to_{tested_in}"
            arrays |= {f"{key}_masks": found["rois"], f"{key}_found": found["traces"].astype(np.float32), f"{key}_tested": traces.astype(np.float32), f"{key}_p": test["p_roi"], f"{key}_signed": signed}
        out[f"{found_in}_to_{tested_in}"] = row
    return out, arrays


def paper_checks(roi_masks: np.ndarray, roi_traces: np.ndarray, roi_effect: np.ndarray, mean_image: np.ndarray, course: np.ndarray) -> dict:
    """The two checks of the paper this analysis follows (Neuronal activity drives pathway-specific depolarization of peripheral astrocyte processes, Imaging Analysis): {f0_rho (the Spearman
    correlation of the brightness of the ROIs, their mean over the mean image, with their effect: ROIs are not biased to dim pixels when it is near 0; None for fewer than 3 ROIs or no
    spread), kinetic_r (the median correlation of the trace of a ROI with the mean over the whole tissue: ROIs have a time course like the response of the image)}."""
    brightness = np.array([mean_image[m].mean() for m in roi_masks])
    rho = float(spearmanr(brightness, roi_effect).statistic) if len(roi_masks) >= 3 and brightness.std() > 0 and roi_effect.std() > 0 else None
    kinetic = [float(np.corrcoef(trace, course)[0, 1]) for trace in roi_traces.T if trace.std() > 0 and course.std() > 0]
    return {"f0_rho": None if rho is None or np.isnan(rho) else round(rho, 3), "kinetic_r": round(float(np.median(kinetic)), 3) if kinetic else None}


def run_onep_rois(sta_run_dir: str | Path, output: str | Path, pixel_um: float, settings: dict | None = None, log: Callable[[str], None] = print) -> Path:
    """Find the ROIs of every group of the finished STA run in the folder `sta_run_dir` and test them against the background; write the run folder `output` (the summary json, one npz per
    group that has ROIs). Returns the summary file. A group with no ROI is in the summary with the numbers of every stage. Raises FileNotFoundError naming the step that is missing and
    ValueError for a source that is not one of SOURCES. `pixel_um`: the size of a pixel of the movie in micrometres (the Camera's, for a 1P experiment)."""
    p = {**DEFAULTS, **(settings or {}), "pixel_um": float(pixel_um)}
    if p["source"] not in SOURCES:
        raise ValueError(f"The STA movie to find the ROIs in is one of {', '.join(SOURCES)}, not {p['source']!r}.")
    sta_dir, output = Path(sta_run_dir), Path(output)
    sta_summary = read_json(path_for(PathKind.ONEP_STA_SUMMARY, sta_dir), "The STA summary", missing="The ROIs are found in the STA movies: run the STA first.")
    with np.load(path_for(PathKind.ONEP_STA_BACKGROUND, sta_dir)) as data:
        tissue, mean_image = data["tissue"].astype(bool), data["mean_image"]
    make_shared_dir(output)
    groups = []
    for entry in sta_summary["groups"]:
        if not entry["n_used"]:
            continue
        with np.load(path_for(PathKind.ONEP_STA_GROUP, sta_dir, group=entry["group"])) as data:
            t, movie, course = data["sta_t"], data[SOURCES[p["source"]]], data[COURSES[p["source"]]]
            halves = {half: data[f"{SOURCES[p['source']]}_{half}"] for half in "ab"} if f"{SOURCES[p['source']]}_a" in data.files else None
        found = extract_rois(movie, p)
        split, split_arrays = split_half_test(halves, t, tissue, mean_image, p) if halves else (None, {})
        if split_arrays:
            np.savez_compressed(path_for(PathKind.ONEP_ROI_SPLIT, output, group=entry["group"]), t=t, mean_image=mean_image, **split_arrays)
        row = {key: entry[key] for key in ("group", "duration_ms", "n_stims", "n_used")} | {"counts": found["counts"], "n_rois": int(len(found["rois"])), "n_half": entry.get("n_half"), "split": split}
        if len(found["rois"]):
            test = roi_null_test(found["rois"], found["traces"], movie, t, tissue, mean_image, int(p["permutations"]), int(p["seed"]), float(p["null_inside"]), int(p["null_gap_px"]), float(p["null_brightness_tol"]), float(p["null_noise_tol"]))
            np.savez_compressed(path_for(PathKind.ONEP_ROI_GROUP, output, group=entry["group"]), roi_masks=found["rois"], roi_traces=found["traces"].astype(np.float32), t=t, mean_image=mean_image,
                                control_traces=test["control_traces"].astype(np.float32), roi_effect=test["roi_effect"], p_roi=test["p_roi"], null_p95=test["null_p95"], null_mean=test["null_mean"].astype(np.float32),
                                areas=found["rois"].sum(axis=(1, 2)), n_places=test["n_places"])
            significant = int((test["p_roi"] < SIGNIFICANCE).sum())
            checks = paper_checks(found["rois"], found["traces"], test["roi_effect"], mean_image, course)
            row |= {"n_significant_bh": int((benjamini_hochberg(test["p_roi"]) < SIGNIFICANCE).sum()), "group_effect": test["group_effect"], "null_mean_p95": float(np.percentile(test["null_mean"], 95)), "p_group": test["p_group"], "n_significant": significant,
                    "expected_significant": round(SIGNIFICANCE * len(found["rois"]), 2), "n_relaxed": test["n_relaxed"], **checks, "rois": [{"roi": i + 1, "px": int(found["rois"][i].sum()), "effect": float(test["roi_effect"][i]), "p": float(test["p_roi"][i])}
                                                                                                     for i in range(len(found["rois"]))]}
            log(f"group {entry['group']} ({entry['duration_ms']} ms): {len(found['rois'])} ROIs, {significant} with p < {SIGNIFICANCE}, group p = {test['p_group']:.4f}")
        else:
            log(f"group {entry['group']} ({entry['duration_ms']} ms): no ROI ({found['counts']['candidates']} candidate blobs, {found['counts']['filtered']} after the size and shape filter)")
        for split in (row["split"] or {}).values():
            log(f"  split half, found in {split['found_in']}, tested in {split['tested_in']}: {split['n_rois']} ROIs" + (f", {split['n_significant']} with p < {SIGNIFICANCE}, group p = {split['p_group']:.4f}" if split["n_rois"] else ""))
        groups.append(row)
    summary = {"settings": p, "sta_run_folder": sta_dir.name, "groups": groups}
    write_json(path_for(PathKind.ONEP_ROI_SUMMARY, output), summary)
    return path_for(PathKind.ONEP_ROI_SUMMARY, output)
