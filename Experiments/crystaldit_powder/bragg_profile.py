"""Detect the last resolvable line on a calibrated d-spacing probability profile."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


@lru_cache(maxsize=4)
def bin_lookup(shape, d_min, d_max, bin_width):
    # Axis ranges follow Qwrapper in Experiments/Sapatial_ViT_VAE_tests.ipynb.
    # np.linspace (inclusive) matches the author's mapping for the segmentation maps.
    wavelength = np.linspace(.1, 10., shape[0], dtype=np.float32)
    angle = np.linspace(-170., 170., shape[1], dtype=np.float32)
    theta = np.deg2rad(np.abs(angle) / 2)
    d = wavelength[:, None] / np.maximum(2 * np.sin(theta)[None, :], 1e-8)
    # Exclude low angles where a small position error gives large d uncertainty.
    valid = (np.abs(angle)[None, :] >= 20) & (d >= d_min) & (d < d_max)
    bins = ((d[valid] - d_min) / bin_width).astype(int)
    n_bins = int(np.ceil((d_max - d_min) / bin_width))
    counts = np.bincount(bins, minlength=n_bins)
    axis = d_min + (np.arange(n_bins) + .5) * bin_width
    return valid, bins, counts, axis


def last_line(image, d_min=.5, d_max=12., bin_width=.025, prominence=.05):
    image = np.asarray(image, dtype=np.float32).squeeze()
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected a finite 2D segmentation probability map")
    valid, bins, counts, d = bin_lookup(image.shape, d_min, d_max, bin_width)
    means = np.bincount(bins, weights=image[valid], minlength=len(d)) / np.maximum(1, counts)
    smooth = gaussian_filter1d(means.astype(np.float32), sigma=1.25)
    peaks, _ = find_peaks(smooth, prominence=prominence, distance=3)
    peaks = peaks[counts[peaks] >= 8]
    return float(d[peaks[-1]]) if len(peaks) else None
