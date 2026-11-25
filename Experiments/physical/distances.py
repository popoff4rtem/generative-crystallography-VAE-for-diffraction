"""Export independent test class-centroid distances, verify recorded correlations and posterior hash."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import pdist
from scipy.stats import rankdata, spearmanr
from torch.utils.data import DataLoader

from Experiments.square.core import load_checkpoint as load_square
from Experiments.square.data import load_data
from .model import load_checkpoint
from .train import subset


@torch.inference_mode()
def extract(model, data, batch):
    means, labels = [], []
    for x, y, _ in DataLoader(data, batch_size=batch):
        with torch.autocast("cuda", torch.float16):
            mu, _ = model.encode(x.cuda(), y.cuda())
        means.append(mu.float().cpu().numpy())
        labels.extend(y.tolist())
    return np.concatenate(means), np.asarray(labels)


def audit_pairs(maps, labels, classes, raw, center, scale, expected):
    maps = np.ascontiguousarray(maps, dtype=np.float32)
    digest = hashlib.sha256(maps.tobytes()).hexdigest()
    if expected.get("mu_sha256") and digest != expected["mu_sha256"]:
        raise ValueError("New posterior does not match the recorded full-test FP32 posterior")
    unique, counts = np.unique(labels, return_counts=True)
    centers = np.stack([maps[labels == k].reshape(n, -1).mean(0, dtype=np.float32)
                        for k,n in zip(unique,counts)])
    distances = pdist(centers)
    physical = pdist(raw[unique])
    scaled = pdist(((raw - center) / scale)[unique].astype(np.float32))
    observed = spearmanr(distances, scaled).statistic
    if not np.isclose(observed, expected["geometry"]["rho"], atol=1e-12, rtol=0):
        raise ValueError(f"Saved and reconstructed Spearman differ: {expected['geometry']['rho']} vs {observed}")
    rows = []
    for (i,j),latent,delta,norm in zip(itertools.combinations(range(len(unique)),2),distances,physical,scaled):
        left,right = unique[i],unique[j]
        rows.append([classes[left],classes[right],int(counts[i]),int(counts[j]),
                     float(raw[left,0]),float(raw[right,0]),latent,delta,norm])
    return rows


def run(out, dataset, classes):
    config = json.loads((out / "config.json").read_text())
    first = torch.load(out/"stage1.pt", map_location="cpu", weights_only=True)
    raw, center, scale = (first[k].numpy() for k in ("raw", "center", "scale"))
    train_ids = first["config"]["training_classes"]
    if classes != first["classes"]:
        raise ValueError("Class encoding differs")
    del first
    held = [classes.index(name) for name in config["holdout"]]
    samples = {"known": subset(dataset, np.isin(dataset.labels, train_ids))}
    if held:
        samples["unseen"] = subset(dataset, np.isin(dataset.labels, held))
    targets = {"control":config["control"], "stage1":out/"stage1.pt", "stage2":out/"stage2.pt"}
    if 0. in config["weights"]:
        targets["zero-geometry-stage1"] = out/f"candidate-{config['weights'].index(0.)}.pt"
    path = out/"cluster_distances.csv"
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model","population","material_i","material_j","n_i","n_j","d_i_A","d_j_A",
                         "euclidean_full_mu","abs_delta_d_A","standardized_property_distance"])
        for name, ckpt in targets.items():
            stats = json.loads((out/f"{name}-test.json").read_text())
            model, _ = load_square(ckpt) if name=="control" else load_checkpoint(ckpt)
            for population, ds in samples.items():
                if population=="unseen" and name=="control":
                    continue
                summary = stats if population=="known" else stats["unseen_compound_test"]
                mu,y = extract(model,ds,config["batch_size"])
                rows = audit_pairs(mu,y,classes,raw,center,scale,summary)
                writer.writerows(([name,population,*row] for row in rows))


def plot(known, bragg, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    a = pd.read_csv(known/"cluster_distances.csv")
    b = pd.read_csv(bragg/"cluster_distances.csv")
    base = a[a.model=="control"]
    levels = dict(zip(base.material_i,base.d_i_A)) | dict(zip(base.material_j,base.d_j_A))
    labels = sorted(levels,key=levels.get)
    matrices = [(base,"abs_delta_d_A","Target d"),(base,"euclidean_full_mu","Class-conditional control"),
                (a[a.model=="stage2"],"euclidean_full_mu","Ordered cVAE"),
                (b[b.model=="stage2"],"euclidean_full_mu","Bragg decoder")]
    fig, axes = plt.subplots(2,2,figsize=(12,11),layout="constrained")
    for ax, (frame,col,title) in zip(axes.flat,matrices):
        arr = np.zeros((len(labels),len(labels)),dtype=float)
        v = rankdata(frame[col]) / len(frame)
        for i,j,z in zip(frame.material_i,frame.material_j,v):
            ix, jx = labels.index(i), labels.index(j)
            arr[ix,jx] = arr[jx,ix] = z
        im = ax.imshow(arr, vmin=0,vmax=1,cmap="viridis",interpolation="nearest")
        ax.set(xticks=np.arange(len(labels)),yticks=np.arange(len(labels)),title=title)
        ax.set_xticklabels(labels,rotation=90,fontsize=6)
        ax.set_yticklabels(labels,fontsize=6)
    fig.colorbar(im,ax=list(axes.flat),label="Fractional rank of pair distance",shrink=.6)
    fig.savefig(output,dpi=170)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directories",nargs="+",type=Path)
    p.add_argument("--heatmap",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    first=json.loads((args.directories[0]/"config.json").read_text())
    data, classes=load_data(first["data"],first["manifest"])
    for out in args.directories:
        config=json.loads((out/"config.json").read_text())
        if config["manifest_sha256"]!=first["manifest_sha256"]:
            raise ValueError("Different split manifests; run each separately")
        run(out,data["test"],classes)
    if args.heatmap:
        plot(args.directories[0],args.directories[1],args.heatmap)
