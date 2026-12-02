"""Nonparametric generative targets from measured powder diffraction maps."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences

from d_intervals import CENTERS, STEP, bank_profiles, detector_axis, geometry


@dataclass(frozen=True)
class Detection:
    min_contrast: float
    min_score: float
    corroborated_score: float
    half_window: float
    sector_score: float


LOW_D = Detection(.004, 3.2, 1.15, .12, 2.0)
HIGH_D = Detection(.018, 4.0, 1.7, .11, 5.0)

PEAK_COLUMNS = ['peak_id', 'group_id', 'apex_bin', 'd_peak_A', 'd_left_A', 'd_right_A',
                'I_sum_peak', 'd_I_sum_peak_A', 'height_ratio', 'I_per_pixel_peak',
                'net_height', 'net_height_ratio', 'sector_score', 'selection']


def candidates(y, banks, parameters):
    """Estimate left/right contrast in eight disjoint banks of detector columns."""
    peaks = find_peaks(y)[0]
    _, lb, rb = peak_prominences(y, peaks)
    result = {}
    for p, l, r in zip(peaks, lb, rb):
        radius = max(8, round(parameters.half_window * CENTERS[p] / STEP))
        start = max(l, p - radius)
        l = start + np.argmin(y[start:p])
        r = p + 1 + np.argmin(y[p+1:min(r, p+radius)+1])
        prom = y[p] - max(y[l], y[r])
        if prom <= max(0., parameters.min_contrast * y[p]):
            continue
        diff = banks[:, p, None] - banks[:, [l, r]]
        se = diff.std(axis=0, ddof=1) / np.sqrt(len(banks))
        score = np.min(diff.mean(axis=0) / np.maximum(se, y[p] * 1e-12))
        level = max(y[l], y[r]) + .06 * prom
        # The first bin on the baseline side is included so the target can fall to zero.
        left = p - 1
        while left > l and y[left] > level:
            left -= 1
        right = p + 1
        while right < r and y[right] > level:
            right += 1
        result[p] = (left, right, score, prom / y[p])
    return result


def mirror_evidence(image, bins, valid):
    """Short-minus-broad smooth. Propagate noise from equal-angle detector pairs."""
    half = image.shape[1] // 2
    lhs = image[:, :half].astype(float)
    rhs = image[:, ::-1][:, :half].astype(float)
    b = bins[:, :half][valid[:, :half]]
    def hist(a):
        return np.bincount(b, weights=a, minlength=len(CENTERS))
    n = np.bincount(b, minlength=len(CENTERS))
    keep = valid[:, :half]
    noise = hist((lhs[keep] - rhs[keep])**2)
    arm = np.stack([hist(lhs[keep]), hist(rhs[keep])])
    ids = np.flatnonzero(CENTERS < 1.)
    # Kernels cross 1 Å so a peak on that boundary has both flanks.
    delta = CENTERS[None, :].astype(float) - CENTERS[ids, None]
    def weights(sigma):
        kernel = np.exp(-.5 * (delta / sigma)**2)
        return kernel / np.maximum(kernel @ n, 1e-12)[:, None]
    short = weights(np.hypot(.007, .006 * CENTERS[ids, None]))
    difference = short - weights(.035)
    excess = arm @ difference.T
    sigma = np.sqrt((difference**2) @ noise)
    amplitude = (arm @ short.T).mean(axis=0)
    z = excess.sum(axis=0) / np.maximum(sigma, np.maximum(1e-20, amplitude * 1e-8))
    arm_peaks = [find_peaks(prof)[0] for prof in arm @ short.T]
    matched = np.array([all(np.any(abs(loc - p) <= 1) for loc in arm_peaks) for p in ids])
    return z, matched & (excess.min(axis=0) > 0)


def summits(y, banks, sector, sector_banks, mirror_z, both_arms):
    accepted = {}
    for low, rule in [(True, LOW_D), (False, HIGH_D)]:
        side = candidates(sector, sector_banks, rule)
        reliable = np.array([p for p, (_, _, z, _) in side.items()
                             if z >= rule.sector_score and CENTERS[p] < 6.10])
        for p, (left, right, score, contrast) in candidates(y, banks, rule).items():
            if (CENTERS[p] < 1.) != low:
                continue
            if low and contrast < .03 and mirror_z[p] < 3.5 and score < 4.:
                continue
            if low and mirror_z[p] >= 1.25 and both_arms[p] and np.any(abs(reliable - p) <= 2):
                reason = 'paired-arms'
            elif low and mirror_z[p] < 1.0 and score < 4:
                continue
            elif score >= rule.min_score:
                reason = 'full'
            elif score >= rule.corroborated_score and np.any(abs(reliable - p) <= 2):
                reason = 'full+back'
            else:
                continue
            accepted[p] = (left, right, score, reason)
    return dict(sorted(accepted.items()))


def include_mask(apices, support, bins, valid, y, sector):
    """Use a supplied segmented arc only where the measured curve has a summit."""
    support = np.asarray(support)
    if support.shape != bins.shape or not np.isin(support, [0, 1]).all():
        raise ValueError('Support must be a binary mask on the same detector')
    counts = np.bincount(bins[valid], minlength=len(y))
    marked = np.bincount(bins[valid], weights=support[valid], minlength=len(y))
    inside = (counts > 0) & (marked >= .5 * counts)
    edges = np.flatnonzero(np.diff(np.r_[False, inside, False])).reshape(-1, 2)
    tops, properties = find_peaks(y, prominence=0)
    side_tops = find_peaks(sector)[0]
    for lo, stop in edges:
        ids = np.flatnonzero((tops >= lo) & (tops < stop))
        if not len(ids):
            continue
        main = ids[np.argmax(y[tops[ids]])]
        for j in ids:
            p = tops[j]
            resolved = (properties['prominences'][j] >= .06 * y[p]
                        and np.any(abs(side_tops - p) <= 2))
            if j != main and p not in apices and not resolved:
                continue
            left, right, score, reason = apices.get(p, (p, p, np.nan, 'manual-band'))
            apices[p] = (min(left, max(0, lo-1)), max(right, min(stop, len(y)-1)),
                         score, reason)
    return dict(sorted(apices.items()))


def support_groups(apices):
    """Use one measured envelope for overlapping supports."""
    groups = []
    for p, (left, right, *_) in apices.items():
        new = [left, right, [p]]
        while groups and new[0] <= groups[-1][1]:
            lo, hi, earlier = groups.pop()
            new = [min(new[0], lo), max(new[1], hi), earlier + new[2]]
        groups.append(new)
    return groups


def generative_target(matrix, support=None, *, bin_centers=False):
    image = np.asarray(matrix, dtype=np.float32)
    if image.ndim != 2 or min(image.shape) < 8 or not np.isfinite(image).all() or np.any(image < 0):
        raise ValueError('Expected finite nonnegative intensities on a 2D detector grid')
    d, bins = geometry(image.shape, bin_centers=bin_centers)
    valid = np.isfinite(d) & (d <= 7.5)
    raw = np.zeros(len(CENTERS), dtype=np.float32)
    np.add.at(raw, bins[valid], image[valid])
    y, banks = bank_profiles(image, bins, valid)
    back = abs(detector_axis(-170, 170, image.shape[1], bin_centers)) >= 110
    sector, sector_banks = bank_profiles(image, bins, valid & back)
    apices = summits(y, banks, sector, sector_banks, *mirror_evidence(image, bins, valid))
    if support is not None:
        apices = include_mask(apices, support, bins, valid, y, sector)
    unit = np.zeros(len(y), dtype=np.float32)
    owner = np.zeros(len(y), dtype=np.int32)
    rows = []
    for group_id, (lo, hi, peaks) in enumerate(support_groups(apices), start=1):
        saddles = [p + np.argmin(y[p:q+1]) for p, q in zip(peaks, peaks[1:])]
        cuts = [lo, *saddles, hi]
        floor = y[lo:hi+1].min()
        levels = [0.]
        for s, p, q in zip(saddles, peaks, peaks[1:]):
            levels.append((y[s] - floor) / (max(y[p], y[q]) - floor))
        levels.append(0.)
        for k, p in enumerate(peaks):
            left, right = cuts[k:k+2]
            # Trim a flank if it contains a higher, unselected neighbour.
            # Unresolved shoulders remain in the measured trace.
            for outer, step, valley, side in [(left, -1, levels[k], 'left'),
                                                (right, 1, levels[k+1], 'right')]:
                idx = np.arange(p, outer+step, step)
                higher = np.flatnonzero(y[idx] > y[p])
                if higher.size:
                    idx = idx[:1+np.argmin(y[idx[:higher[0]]])]
                edge = idx[-1]
                if side == 'left':
                    left = edge
                else:
                    right = edge
                gain = y[p] - y[edge]
                if gain > 0:
                    t = np.clip((y[idx] - y[edge]) / gain, 0., 1.)
                    unit[idx] = valley + (1.-valley) * t
            peak_id = len(rows)+1
            owned_left = left + int(k > 0 and left == cuts[k])
            owner[owned_left:right+1] = peak_id
            unit[p] = 1.
            top = owned_left + np.argmax(raw[owned_left:right+1])
            rows.append(dict(peak_id=peak_id, group_id=group_id, apex_bin=p, d_peak_A=CENTERS[p],
                             d_left_A=CENTERS[left], d_right_A=CENTERS[right],
                             I_sum_peak=raw[top], d_I_sum_peak_A=CENTERS[top],
                             I_per_pixel_peak=y[p], net_height=y[p]-floor,
                             sector_score=apices[p][2], selection=apices[p][3]))
    bands = pd.DataFrame(rows, columns=PEAK_COLUMNS)
    if rows:
        for h, rel in [('I_sum_peak','height_ratio'), ('net_height','net_height_ratio')]:
            bands[rel] = bands[h] / bands[h].max()
    target = np.where(valid, unit[bins], np.float32(0))
    profile = pd.DataFrame(dict(d_A=CENTERS, I_sum=raw, I_per_pixel_smoothed=y,
                                I_per_pixel_back=sector, peak_id=owner, shape_unit=unit))
    return target, bands, profile


def native_shapes(image, profile, bands, *, bin_centers=False):
    """Preserve measured detector pixels including variation along the arc."""
    d, bins = geometry(image.shape, bin_centers=bin_centers)
    owner = np.where(np.isfinite(d) & (d <= 7.5), profile.peak_id.to_numpy()[bins], 0)
    maxima = np.zeros(len(bands)+1, dtype=float)
    np.maximum.at(maxima, owner.ravel(), np.asarray(image).ravel())
    scale = maxima[owner]
    native = np.zeros(image.shape, dtype=np.float32)
    np.divide(image, scale, out=native, where=(owner != 0) & (scale > 0))
    return native, maxima[1:]


def export_shapes(path: Path, out: Path, support_path=None):
    if path.suffix == '.pkl':
        dataset = pd.read_pickle(path).copy()
    else:
        source = np.load(path, allow_pickle=False)
        if source.ndim == 2:
            source = source[None]
        if source.ndim != 3:
            raise ValueError('Expected [H,W] or [N,H,W]')
        dataset = pd.DataFrame({'Matrix': list(source)})
    out.mkdir(parents=True, exist_ok=True)
    masks = {}
    if support_path is not None:
        src = np.load(support_path, allow_pickle=False)
        if src.ndim == 2:
            src = src[None]
        index_file = support_path.with_name('masks_indices.npy')
        if support_path.name == 'masks.npy' and index_file.exists():
            ids = np.load(index_file, allow_pickle=False)
        else:
            ids = np.arange(len(dataset))
        if (src.ndim != 3 or len(ids) != len(src) or len(set(ids)) != len(ids)
                or np.any(ids < 0) or np.any(ids >= len(dataset))):
            raise ValueError('Support mask rows do not match the intensity table')
        masks = dict(zip(ids, src))
    if dataset.empty:
        raise ValueError('Empty diffraction dataset')
    maps, native_maps, peaks, records = [], [], [], []
    for i, image in enumerate(dataset.Matrix):
        target, bands, profile = generative_target(image, masks.get(i))
        native, heights = native_shapes(np.asarray(image), profile, bands)
        bands['I_detector_peak'] = heights
        bands['detector_height_ratio'] = heights / heights.max() if len(heights) else heights
        native_maps.append(native)
        maps.append(target)
        peaks.append(bands.assign(row=i))
        records.append(dict(peak_count=len(bands), peak_d_A=bands.d_peak_A.to_numpy(dtype=float),
                            peak_height_ratio=bands.height_ratio.to_numpy(dtype=float),
                            peak_height_raw=bands.I_sum_peak.to_numpy(dtype=float),
                            peak_net_height_ratio=bands.net_height_ratio.to_numpy(dtype=float),
                            peak_detector_height=heights,
                            peak_detector_height_ratio=bands.detector_height_ratio.to_numpy(dtype=float),
                            peak_group=bands.group_id.to_numpy(dtype=int)))
        profile.to_csv(out/f'profile-{i:03d}.csv', index=False)
    dataset['Matrix'] = maps
    dataset['Matrix_native_shape'] = native_maps
    for name in records[0]:
        dataset[name] = [r[name] for r in records]
    dataset.to_pickle(out/'generation_targets.pkl')
    pd.concat(peaks, ignore_index=True).to_csv(out/'peaks.csv', index=False)
