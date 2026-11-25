"""Fit an interpolated conditional diagonal Gaussian using training encoder outputs only."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from Experiments.square.core import load_checkpoint as load_control
from Experiments.square.data import load_data
from .evaluation import save_json, summarize_detections
from .feature import last_line
from .model import load_checkpoint
from .train import subset


@torch.inference_mode()
def fit_moments(model, train, classes, raw, batch):
    sums = torch.zeros(len(classes), 3, 4, 32, 32, device="cuda", dtype=torch.float32)
    counts = torch.zeros(len(classes), device="cuda", dtype=torch.float32)
    for x, y, _ in DataLoader(train, batch_size=batch):
        y = y.cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            mu, lv = model.encode(x.cuda(), y)
        mu = mu.float()
        stats = torch.stack([mu, mu.square(), lv.float().exp()], dim=1)
        sums.index_add_(0, y, stats)
        counts.index_add_(0, y, torch.ones_like(y, dtype=torch.float32))
    indices = torch.where(counts > 0)[0].cpu().tolist()
    indices.sort(key=lambda i: raw[i,0])
    means, second, variance = (sums[indices] / counts[indices,None,None,None,None]).unbind(1)
    d = torch.as_tensor(raw[indices,0], device="cuda")
    if not torch.all(d[1:] > d[:-1]):
        raise ValueError("This experiment requires distinct calibrated training values")
    return {"d": d.cpu(), "label": torch.tensor(indices), "mean": means.cpu(),
            "between_variance": (second - means.square()).clamp_min(0).cpu(),
            "within_variance": variance.cpu(), "count": counts[indices].cpu()}


def sample(moments, properties, noise, temperature):
    if temperature is None:
        return noise
    values = moments["d"]
    v = properties.flatten()
    hi = torch.searchsorted(values, v).clamp(1, len(values)-1)
    lo = hi - 1
    t = ((v - values[lo]) / (values[hi] - values[lo])).clamp(0, 1)[:,None,None,None]
    mean = torch.lerp(moments["mean"][lo], moments["mean"][hi], t)
    variance = moments["between_variance"] + temperature**2 * moments["within_variance"]
    variance = torch.lerp(variance[lo], variance[hi], t)
    return mean + variance.clamp_min(0).sqrt() * noise


@torch.inference_mode()
def draw(model, moments, values, temperature, seed, discrete=False, batch=8):
    """Reuse exactly one Gaussian map at every condition with this seed."""
    eps = torch.randn(1,4,32,32, device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
    images = []
    for a in range(0, len(values), batch):
        v = torch.as_tensor(values[a:a+batch], dtype=torch.float32, device="cuda").reshape(-1,1)
        z = sample(moments, v, eps.expand(len(v),-1,-1,-1), temperature)
        with torch.autocast("cuda", dtype=torch.float16):
            if discrete:
                distances = (v - moments["d"][None,:]).abs()
                closest = distances.argmin(1)
                if (distances.min(1).values > 1e-5).any():
                    raise ValueError("Class-conditional control requires an exact known property")
                raw = model.decode(z, moments["label"][closest])
            else:
                raw = model.generate(v, z)
        images.extend(((raw.float()+1)/2).clamp(0,1)[:,0].cpu().numpy())
    return np.stack(images)


def reference(data, raw):
    observed = {}
    for x,y,_ in DataLoader(data, batch_size=8):
        for matrix, label in zip(x,y):
            d = last_line(((matrix.float()+1)/2).numpy())
            if d is not None:
                observed.setdefault(float(raw[int(label),0]), []).append(d)
    return {k: float(np.median(v)) for k,v in observed.items()}


def score(model, moments, values, measurement, temp, seeds, discrete):
    target, observed, observed_reference = [], [], []
    for seed in seeds:
        images = draw(model, moments, values, temp, seed, discrete)
        for v, img in zip(values, images):
            target.append(float(v))
            observed.append(last_line(img))
            observed_reference.append(measurement.get(float(v)))
    failures = sum(u is None for u in observed)
    errors = [abs(d-ref) if d is not None else 12. for d,ref in zip(observed,observed_reference)
              if ref is not None]
    if not errors:
        raise ValueError("Calibration maps have no resolvable reference lines")
    return {**summarize_detections(observed, target), "n_failed": failures,
            "mean_penalized_abs_error_vs_reference_A": float(np.mean(errors))}


def run(out):
    config = json.loads((out / "config.json").read_text())
    data, classes = load_data(config["data"], config["manifest"])
    ck = torch.load(out / "stage1.pt", map_location="cpu", weights_only=True)
    raw = ck["raw"].numpy()
    in_train = ck["config"]["training_classes"]
    hold = [classes.index(k) for k in config["holdout"]]
    unseen = subset(data["test"], np.isin(data["test"].labels, hold)) if hold else None
    unseen_reference = reference(unseen, raw) if hold else {}
    data = {key: subset(ds, np.isin(ds.labels,in_train)) for key,ds in data.items()}
    values = sorted(float(raw[i,0]) for i in in_train)
    val_targets = reference(data["val"], raw)
    test_targets = reference(data["test"], raw)
    targets = {"control": config["control"], "stage1": out/"stage1.pt", "stage2": out/"stage2.pt"}
    if 0.0 in config["weights"]:
        targets["zero-geometry-stage1"] = out/f"candidate-{config['weights'].index(0.0)}.pt"
    results = {}
    seed = config["seed"]
    directory = out / "conditional_prior"
    directory.mkdir(exist_ok=True)
    for name, path in targets.items():
        discrete = name == "control"
        model, _ = load_control(path) if discrete else load_checkpoint(path)
        moments = fit_moments(model, data["train"], classes, raw, config["batch_size"])
        torch.save(moments, directory/f"{name}-moments.pt")
        moments = {k:t.cuda() for k,t in moments.items()}
        temperatures = [None, 0., .25, 1.]
        validation = [score(model, moments, values, val_targets, t,
                            [seed+101, seed+102], discrete) for t in temperatures]
        chosen = min(range(len(validation)), key=lambda i: validation[i]["mean_penalized_abs_error_vs_reference_A"])
        t = temperatures[chosen]
        heldout = score(model, moments, values, test_targets, t, [seed,seed+1,seed+2], discrete)
        standard = heldout if t is None else score(
            model, moments, values, test_targets, None, [seed,seed+1,seed+2], discrete)
        if discrete:
            grid = values
        else:
            grid = np.linspace(min(values),max(values),9,dtype=np.float32).tolist()
        imgs = draw(model, moments, grid, t, seed, discrete)
        fixed = values[len(values)//2] if discrete else grid[len(grid)//2]
        varied = np.stack([draw(model,moments,[fixed],t,seed+i,discrete)[0] for i in range(8)])
        results[name] = {
            "temperature": t, "null_means_unconditional_standard_normal": True,
            "temperatures_tried": temperatures, "validation": validation, "test_known_conditions": heldout,
            "test_standard_normal_same_seeds": standard,
            "sweep": summarize_detections([last_line(x) for x in imgs],grid),
            "fixed": {**summarize_detections([last_line(x) for x in varied],[fixed]*len(varied)),
                      "mean_pixel_sd": float(varied.std(axis=0,ddof=1).mean())},
            "seeds": {"validation":[seed+101,seed+102], "test":[seed,seed+1,seed+2], "sweep":seed},
            "method": "Linear interpolation of per-value posterior means and diagonal variances from training only"}
        if hold and not discrete:
            test_values = [float(raw[i,0]) for i in hold]
            results[name]["test_unseen_conditions"] = score(
                model, moments, test_values, unseen_reference, t, [seed, seed+1, seed+2], False)
            results[name]["test_unseen_standard_normal"] = score(
                model, moments, test_values, unseen_reference, None, [seed, seed+1, seed+2], False)
            results[name]["withheld_classes"] = [classes[i] for i in hold]
        np.savez_compressed(directory/f"{name}-generation.npz", fixed_noise=imgs.astype(np.float16),
                            values=grid,varied_noise=varied.astype(np.float16),fixed_value=fixed)
        save_json(directory/"results.json", results)
    with (directory/"comparison.csv").open("w", newline="", encoding="utf8") as stream:
        fields = ["model", "population", "prior_temperature", "n_maps", "n_detected", "spearman",
                  "median_abs_error_A", "mean_penalized_error_vs_real_A"]
        writer = csv.writer(stream)
        writer.writerow(fields)
        for name, record in results.items():
            for group in ("test_known_conditions", "test_standard_normal_same_seeds",
                          "test_unseen_conditions", "test_unseen_standard_normal", "sweep", "fixed"):
                if group not in record:
                    continue
                metrics = record[group]
                t = None if "standard_normal" in group else record["temperature"]
                writer.writerow([name, group, t if t is not None else "N(0,I)", len(metrics["requested"]),
                                 metrics["n_detected"], metrics["spearman_descriptive"],
                                 metrics["median_abs_error_angstrom"],
                                 metrics.get("mean_penalized_abs_error_vs_reference_A")])
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--values",nargs="+",type=float)
    p.add_argument("--stage",choices=["stage1","stage2"],default="stage1")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.values is None:
        run(a.directory)
        return
    if not a.output:
        p.error("--values requires --output")
    prior=a.directory/"conditional_prior"
    t=json.loads((prior/"results.json").read_text())[a.stage]["temperature"]
    moments=torch.load(prior/f"{a.stage}-moments.pt",map_location="cuda",weights_only=True)
    model,_=load_checkpoint(a.directory/f"{a.stage}.pt")
    images=draw(model,moments,a.values,t,a.seed)
    np.savez_compressed(a.output, probability=images,property=a.values,seed=a.seed)


if __name__=="__main__":
    main()
