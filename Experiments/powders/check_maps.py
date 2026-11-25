"""Match references to independent lines in training probability maps only."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from Experiments.physical.feature import bin_lookup, last_line


def select_lines(reflections):
    # Keep at most eight spatially separated high-weight lines, to prevent counting
    # multiple hkl representing the same d as independent evidence for a phase.
    group = reflections.query("0.6 <= d_A <= 8.5").groupby("d_A").jF2.sum()
    lines = []
    for d in group.sort_values(ascending=False).index:
        if all(abs(d - other) >= max(.12, .04 * d) for other in lines):
            lines.append(float(d))
        if len(lines) == 8:
            break
    return lines


def match_fraction(measured, expected):
    expected = np.asarray(expected)
    if not len(expected) or not len(measured):
        return 0., 0
    dist = np.abs(np.asarray(measured)[:, None] - expected).min(axis=0)
    found = dist <= np.maximum(.08, .03 * expected)
    return float(found.mean()), int(found.sum())


def observed_lines(images):
    mean = np.mean(np.stack(images), axis=0, dtype=np.float32)
    valid, bins, counts, d = bin_lookup(mean.shape, .5, 12., .025)
    raw = np.bincount(bins, weights=mean[valid], minlength=len(d))
    profile = gaussian_filter1d((raw / np.maximum(counts, 1)).astype(np.float32), 1.25)
    peaks, _ = find_peaks(profile, prominence=.05, distance=3)
    peaks = peaks[counts[peaks] >= 8]
    return d[peaks]


def assess(pkl, manifest, folder):
    frame = pd.read_pickle(pkl).reset_index(drop=True)  # trusted, author-published artifact
    split = pd.read_csv(manifest)
    train = split[split.split == "train"]
    refs = pd.read_csv(folder / "reference_cells.csv")
    reflection_catalog = pd.read_csv(folder / "reflections.csv")
    rows, scores, per_map = [], [], []
    for _, ref in refs.iterrows():
        key = ref.class_key
        train_group = train[train.crystal == key]
        if not len(train_group):
            raise ValueError(f"No training maps for {key}")
        images = []
        for item in train_group.itertuples():
            record = frame.iloc[item.row]
            img = np.asarray(record.Matrix, dtype="<f4", order="C")
            if record.Crystal != key or hashlib.sha256(img.tobytes()).hexdigest() != item.key:
                raise ValueError(f"Split and pickle differ at row {item.row}")
            if img.shape != (250, 480) or not np.isfinite(img).all() or (img.min() < 0 or img.max() > 1):
                raise ValueError(f"Invalid probability map at row {item.row}")
            images.append(img)
            d_last = last_line(img)
            per_map.append(dict(key=item.key, row=item.row, class_key=key, stats=item.stats,
                                pulse=record["Pulce duration"], observed_last_A=d_last))
        obs = observed_lines(images)
        obs_per_map = np.array([np.nan if r["observed_last_A"] is None else r["observed_last_A"]
                                for r in per_map[-len(images):]])
        pattern = reflection_catalog[reflection_catalog.source == ref.source]
        refs_to_match = select_lines(pattern)
        frac, matches = match_fraction(obs, refs_to_match)
        dmax = float(ref.value)
        edge_hit = abs(obs_per_map - dmax) <= max(.09, .03 * dmax)
        rate = float(edge_hit.mean())
        pattern_ok = bool(matches >= 2 and frac >= .50)
        eligible = bool(rate >= .50 and pattern_ok)
        scores.append(dict(class_key=key, source=ref.source, n_train=len(images), edge=dmax,
                           edge_hit_rate=rate, number_ref_lines=len(refs_to_match),
                           number_matched=matches, match_fraction=frac,
                           matched_protocol=eligible, observed_train_peaks=" ".join(f"{d:.4f}" for d in obs)))
        # CELL and reflections must agree to 0.5% to report a V/Z reference.
        cell_ok = bool(ref.max_abs_relative_d_error <= .005 and pattern_ok)
        rows.append(dict(class_key=key, formula=ref.formula, phase=ref.phase if cell_ok else "",
                         parameter="d_max", value=ref.value if eligible else "", unit="angstrom",
                         source=ref.source, eligible=int(eligible), candidate_d_max_A=ref.value,
                         header_phase=ref.phase, reference_hkl=ref.hkl_edge, n_train=len(images),
                         n_with_detected_line=int(np.isfinite(obs_per_map).sum()),
                         edge_match_fraction=rate, pattern_match_fraction=frac,
                         reference_V_over_Z_A3=ref.V_over_Z_from_CELL_A3 if cell_ok else "",
                         phase_evidence="reference cell and training line positions" if cell_ok
                         else "insufficient evidence for cell assignment",
                         exclusion="" if eligible else "edge or pattern unresolved on train"))
    pd.DataFrame(rows).to_csv(folder / "properties.csv", index=False)
    pd.DataFrame(scores).to_csv(folder / "reference_matches.csv", index=False)
    pd.DataFrame(per_map).to_csv(folder / "train_line_measurements.csv", index=False)


def check_heldout(pkl, manifest, folder):
    # properties.csv must already have been frozen by the training-only pass.
    # This pass reads the labels and never writes the training table.
    import torch
    from torchvision.transforms import InterpolationMode, Resize

    torch.set_num_threads(1)
    resize = Resize((512, 512), interpolation=InterpolationMode.BILINEAR, antialias=True)
    frame = pd.read_pickle(pkl)
    split = pd.read_csv(manifest)
    conditions = pd.read_csv(folder / "properties.csv").query("eligible == 1").set_index("class_key")
    results = []
    for item in split[split.split.isin(["val", "test"]) & split.crystal.isin(conditions.index)].itertuples():
        target = conditions.loc[item.crystal, "value"]
        record = frame.iloc[item.row]
        native = np.asarray(record.Matrix, dtype="<f4", order="C")
        if record.Crystal != item.crystal or hashlib.sha256(native.tobytes()).hexdigest() != item.key:
            raise ValueError(f"Split and pickle differ at row {item.row}")
        square = resize(torch.from_numpy(native.copy()).unsqueeze(0)).squeeze(0).numpy()
        for name, image in (("250x480", native), ("512x512", square)):
            obs = last_line(image)
            error = obs - target if obs is not None else np.nan
            results.append(dict(key=item.key, split=item.split, class_key=item.crystal,
                                resolution=name, target_A=target, observed_A=obs, error_A=error,
                                matched=bool(abs(error) <= max(.09, .03 * target))))
    pd.DataFrame(results).to_csv(folder / "heldout_line_measurements.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--heldout", action="store_true")
    args = parser.parse_args()
    if args.heldout:
        check_heldout(args.data, args.manifest, args.out_dir)
    else:
        assess(args.data, args.manifest, args.out_dir)


if __name__ == "__main__":
    main()
