"""Canonical split and square tensor preprocessing for trusted segmentation pickles."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode, Resize


class SquareDataset(Dataset):
    def __init__(self, frame, rows):
        self.frame = frame
        self.rows = rows.reset_index(drop=True)
        self.labels = self.rows.label.to_numpy(dtype=int)
        self.resize = Resize((512, 512), interpolation=InterpolationMode.BILINEAR, antialias=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        array = np.asarray(self.frame.iloc[int(row.row)]["Matrix"], dtype=np.float32)
        if array.shape != (250, 480):
            raise ValueError(f"Unverified matrix orientation or resolution: {array.shape}")
        if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
            raise ValueError(f"{row.key} is not a segmentation probability map")
        x = self.resize(torch.from_numpy(array.copy()).unsqueeze(0))
        return x.mul(2).sub(1), int(row.label), str(row.key)


def load_data(pkl_path, manifest_path):
    """Construct/verify the same persisted split. key is the SHA256 of FP32 matrix bytes."""
    frame = pd.read_pickle(pkl_path).reset_index(drop=True)
    selected = frame[frame.Stats.isin([1e8, 2e8, 5e8])]
    if selected.empty:
        raise ValueError("No rows match repository Stats filter")
    classes = sorted(selected.Crystal.unique().tolist())
    rows = []
    for idx, r in selected.iterrows():
        a = np.ascontiguousarray(r.Matrix, dtype="<f4")
        key = hashlib.sha256(a.tobytes()).hexdigest()
        rows.append((key, idx, classes.index(r.Crystal), r.Crystal, r.Stats))
    df = pd.DataFrame(rows, columns=["key", "row", "label", "crystal", "stats"])
    if df.key.duplicated().any():
        if df.groupby("key").label.nunique().max() > 1:
            raise ValueError("Identical matrices carry inconsistent labels")
        df = df.drop_duplicates("key").copy()
    # Hash sort within material and neutron count: deterministic under source row reordering.
    # Rounded 10% validation/test per stratum, at least one each.
    df = df.sort_values(["label", "stats", "key"]).reset_index(drop=True)
    df["split"] = "train"
    for _, group in df.groupby(["label", "stats"]):
        count = max(1, round(len(group) * .1))
        if len(group) <= 2 * count:
            raise ValueError("Too few distinct maps for three-way stratification")
        df.loc[group.index[:count], "split"] = "test"
        df.loc[group.index[count:2*count], "split"] = "val"
    path = Path(manifest_path)
    if path.exists():
        saved = pd.read_csv(path)
        pd.testing.assert_frame_equal(saved, df, check_dtype=False)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return {k: SquareDataset(frame, g) for k, g in df.groupby("split")}, classes
