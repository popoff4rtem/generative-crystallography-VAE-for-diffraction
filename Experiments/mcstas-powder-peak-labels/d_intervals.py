"""Detect d intervals from a measured diffraction and export DiffractionLabeler-style targets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences

CENTERS = np.linspace(0.05318052, 7.49710258, 1241).astype(np.float32)
STEP = float(CENTERS[1] - CENTERS[0])
FIELDS = ['d_low_A', 'd_peak_A', 'd_high_A', 'contrast', 'sector_score', 'profile']


def detector_axis(low, high, n, bin_centers):
    if bin_centers:
        return low + (np.arange(n, dtype=np.float32) + .5) * ((high - low) / n)
    return np.linspace(low, high, n, dtype=np.float32)


def geometry(shape, *, bin_centers=False):
    ny, nx = shape
    phi = detector_axis(-170, 170, nx, bin_centers)
    wavelength = detector_axis(.1, 10, ny, bin_centers)
    with np.errstate(divide='ignore'):
        d = wavelength[:, None] / (2 * np.sin(np.deg2rad(abs(phi)) / 2))
    edges = np.r_[CENTERS[0] - STEP / 2, (CENTERS[1:] + CENTERS[:-1]) / 2,
                  CENTERS[-1] + (CENTERS[-1] - CENTERS[-2]) / 2]
    bins = (np.searchsorted(edges, d, side='right') - 1).clip(0, len(CENTERS)-1)
    return d, bins


def bank_profiles(matrix, bins, valid):
    # Interleave columns within each half so every group samples the angular range.
    # Count pixels separately: the raw I(d) sum contains oscillations in bin occupancy.
    nx = matrix.shape[1]
    group = (np.arange(nx) >= nx / 2) * 4 + np.arange(nx) % 4
    idx = (bins + group * len(CENTERS))[valid]
    size = 8 * len(CENTERS)
    total = np.bincount(idx, weights=matrix[valid], minlength=size).reshape(8, -1)
    count = np.bincount(idx, minlength=size).reshape(8, -1)
    # Resolution grows with d. Smooth numerator and denominator with the same kernel.
    sigma = np.hypot(.007, .006 * CENTERS) / STEP
    offset = np.arange(-int(np.ceil(4*sigma.max())), int(np.ceil(4*sigma.max()))+1)
    positions = np.arange(len(CENTERS))[:, None] + offset
    kernel = np.exp(-.5 * (offset / sigma[:, None])**2)
    kernel *= (positions >= 0) & (positions < len(CENTERS))
    positions = positions.clip(0, len(CENTERS)-1)
    smooth_sum = np.einsum('gdk,dk->gd', total[:, positions], kernel)
    smooth_n = np.einsum('gdk,dk->gd', count[:, positions], kernel)
    banks = smooth_sum / np.maximum(smooth_n, 1e-12)
    profile = smooth_sum.sum(axis=0) / np.maximum(smooth_n.sum(axis=0), 1e-12)
    return profile, banks


def find_bands(mean, banks, threshold, source):
    peaks = find_peaks(mean)[0]
    _, left_bases, right_bases = peak_prominences(mean, peaks)
    rows = []
    for p, left_base, right_base in zip(peaks, left_bases, right_bases):
        window = max(8, round(.11 * CENTERS[p] / STEP))
        left_start = max(left_base, p-window)
        left = left_start + np.argmin(mean[left_start:p])
        right = p+1 + np.argmin(mean[p+1:min(right_base, p+window)+1])
        base = max(mean[left], mean[right])
        excess = mean[p]-base
        if excess <= .018 * mean[p] or excess <= 0:
            continue
        # Compare the peak against both shoulders across disjoint detector columns.
        # This is a consistency score, not a Gaussian p-value.
        def shoulder_score(i):
            diff = banks[:, p]-banks[:, i]
            return diff.mean() / max(diff.std(ddof=1)/np.sqrt(len(diff)), 1e-12*mean[p])
        score = min(shoulder_score(left), shoulder_score(right))
        if score < threshold:
            continue
        level = base + .40 * excess
        lo, hi = p, p
        while lo > left and mean[lo-1] > level:
            lo -= 1
        while hi < right and mean[hi+1] > level:
            hi += 1
        low = np.interp(level, mean[[lo-1, lo]], CENTERS[[lo-1, lo]])
        high = np.interp(level, mean[[hi+1, hi]], CENTERS[[hi+1, hi]])
        rows.append((low, CENTERS[p], high, excess/mean[p], score, source))
    return rows


def detect(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or min(matrix.shape) < 8 or not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError('Expected a finite nonnegative 2D intensity matrix on the instrument grid')
    d, bins = geometry(matrix.shape)
    valid = np.isfinite(d) & (d <= 7.5)
    summed = np.zeros(len(CENTERS), dtype=np.float32)
    np.add.at(summed, bins[valid], matrix[valid])
    mean, banks = bank_profiles(matrix, bins, valid)
    rows = find_bands(mean, banks, 4, 'full')
    # A weak shoulder can separate at backscattering angles. Add only candidates
    # distinct from full-profile bands and with support on the selected detector.
    high_angle = abs(np.linspace(-170, 170, matrix.shape[1])) >= 110
    sector_mean, sector_banks = bank_profiles(matrix, bins, valid & high_angle)
    for band in find_bands(sector_mean, sector_banks, 5, 'back'):
        low, peak, high = band[:3]
        if high >= 10 / (2*np.sin(np.deg2rad(55))) or any(
            r[0] - .015*peak <= peak <= r[2] + .015*peak for r in rows
        ):
            continue
        rows.append(band)
    rows.sort(key=lambda r: r[1])
    intervals = pd.DataFrame(rows, columns=FIELDS)
    mask = np.zeros(matrix.shape, dtype=np.uint8)
    for low, _, high, *_ in rows:
        mask[(d >= float(low)) & (d <= float(high))] = 1
    profile = pd.DataFrame({'d_A': CENTERS, 'I_sum': summed, 'I_per_pixel_smoothed': mean,
                            'I_per_pixel_back': sector_mean})
    return mask, intervals, profile


def process(path, out):
    if path.suffix == '.pkl':
        table = pd.read_pickle(path)
        matrices = table['Matrix']
    else:
        a = np.load(path, allow_pickle=False)
        matrices = a[None] if a.ndim == 2 else a
        if matrices.ndim != 3:
            raise ValueError('Expected [H,W] or [N,H,W] in .npy')
    out.mkdir(parents=True, exist_ok=True)
    masks, intervals = [], []
    for i, matrix in enumerate(matrices):
        mask, bands, profile = detect(matrix)
        masks.append(mask)
        intervals.append(bands.assign(row=i))
        profile.to_csv(out/f'profile-{i:03d}.csv', index=False)
    pd.concat(intervals).to_csv(out/'intervals.csv', index=False)
    stack = np.stack(masks)
    indices = np.flatnonzero(stack.any(axis=(1, 2))).astype(np.int32)
    np.save(out/'masks.npy', stack[indices])
    np.save(out/'masks_indices.npy', indices)
    if path.suffix == '.pkl':
        result = table.copy()
        result['Matrix'] = masks
        result.to_pickle(out/'targets.pkl')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='raw McStas pickle, GUI .npy or generator output directory')
    parser.add_argument('output', type=Path)
    parser.add_argument('--target', choices=['binary', 'generative'], default='binary',
                        help='generative stores continuous peak shapes and measured peak heights')
    parser.add_argument('--support', type=Path, help='optional row-aligned binary .npy masks for one generative input')
    args = parser.parse_args()
    if args.support and (args.target != 'generative' or args.input.is_dir()):
        parser.error('--support requires a single generative input file')
    save = process
    if args.target == 'generative':
        from peak_shapes import export_shapes
        from functools import partial
        save = partial(export_shapes, support_path=args.support)
    if args.input.is_dir():
        jobs = sorted(args.input.glob('*/*.pkl'))
        if not jobs:
            parser.error('No sample/*.pkl files in input directory')
        for path in jobs:
            save(path, args.output/path.parent.name/path.stem)
    else:
        save(args.input, args.output)


if __name__ == '__main__':
    main()
