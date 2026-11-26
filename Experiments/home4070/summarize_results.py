"""Summarise the test set with seeds averaged within each real map or compound."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/rtx4070-512")
names = ["paper", "joint", "decoder", "dit"]
metrics = ["psnr", "ssim", "resnet_score", "mean_fid"]
runs = {n: json.loads((root/(n+".json")).read_text(encoding="utf8")) for n in names}
seeds = [r["seed"] for r in runs["paper"]]
assert all([r["seed"] for r in runs[n]] == seeds for n in names)
a = {n: np.load(root/(n+"-per-image.npz")) for n in names}
y = a["paper"]["labels"]
materials = np.load(root/"reference.npz")["classes"]
assert all(np.array_equal(y,d["labels"]) for d in a.values())
groups = [np.flatnonzero(y==i) for i in range(len(materials))]
rng = np.random.default_rng(406)
class_ids = rng.integers(0,len(groups),(10000,len(groups)))
summary = {}
for n in names:
    rows = runs[n]
    summary[n] = {k: {"mean":float(np.mean([r[k] for r in rows])),
                      "seed_range": [min(r[k] for r in rows),max(r[k] for r in rows)]} for k in metrics}
for key,other in [("diffusion_minus_cvae","decoder"),("diffusion_minus_paper","paper")]:
    diff = {}
    for i,k in enumerate(["psnr","ssim"]):
        values = (a["dit"]["metrics"][:,i]-a[other]["metrics"][:,i]).mean(0)
        delta = np.asarray([values[g].mean() for g in groups])
        diff[k] = [float(delta.mean()),*np.quantile(delta[class_ids].mean(1),[.025,.975]).tolist()]
    f = np.asarray([np.mean([rd["class_fid"][c]-rc["class_fid"][c] for rd,rc in zip(runs["dit"],runs[other])]) for c in materials])
    diff["mean_fid"] = [float(f.mean()),*np.quantile(f[class_ids].mean(1),[.025,.975]).tolist()]
    diff["n_classes_fid_lower"] = int((f<0).sum())
    summary[key] = diff
(root/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
print(json.dumps(summary,indent=2))
