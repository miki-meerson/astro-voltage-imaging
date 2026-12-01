"""Footprints of clusters as sets of pixels of the full-resolution field, and how much two of them overlap. No Flask, no app imports."""
from __future__ import annotations

import numpy as np

PIXEL_KEY = 100_000  # a pixel (y, x) of the full-resolution field is the number y * PIXEL_KEY + x


def pixel_numbers(ys, xs) -> np.ndarray:
    """The pixels (ys, xs) as one number each (y * PIXEL_KEY + x)."""
    return np.asarray(ys, dtype=np.int64) * PIXEL_KEY + np.asarray(xs, dtype=np.int64)


def footprint_iou(a: np.ndarray, b: np.ndarray) -> float:
    """The overlap of two footprints (arrays of `pixel_numbers`) as the fraction of their union that they share."""
    both = np.intersect1d(a, b).size
    return both / (a.size + b.size - both)
