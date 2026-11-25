"""Common-split comparison, whole-material permutations, and matched-noise generation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from Experiments.square.core import load_checkpoint as load_control
from Experiments.square.metrics import evaluate, load_classifier
from .feature import last_line
from .model import load_checkpoint


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")


@torch.inference_mode()
def generate_conditions(model, properties, noise):
    with torch.autocast("cuda", torch.float16):
        matrices = model.generate(properties.cuda(), noise)
    return ((matrices.float() + 1) / 2).clamp(0, 1).cpu().numpy()[:, 0]


def summarize_features(images, requests):
    detected = [last_line(image) for image in images]
    return summarize_detections(detected, requests)


def summarize_detections(detected, requests):
    keep = np.asarray([v is not None for v in detected])
    x = np.asarray(requests)[keep]
    y = np.asarray([v for v in detected if v is not None])
    has_rank = len(np.unique(x)) >= 2 and len(np.unique(y)) >= 2
    return {"requested": list(map(float, requests)), "detected": detected, "n_detected": int(keep.sum()),
            "spearman_descriptive": float(spearmanr(x, y).statistic) if has_rank else None,
            "median_abs_error_angstrom": float(np.median(np.abs(x - y))) if len(y) else None,
            "feature_sd_angstrom": float(y.std(ddof=1)) if len(y) >= 2 else None}


def real_features(dataset, raw):
    desired, observed, keys = [], [], []
    for images, labels, ids in DataLoader(dataset, batch_size=8):
        for img, label in zip(images, labels):
            desired.append(float(raw[int(label), 0]))
            observed.append(last_line(((img.float() + 1) / 2).numpy()))
        keys.extend(ids)
    return {**summarize_detections(observed, desired), "keys": keys}


@torch.inference_mode()
def sweep(model, labels, out, seed, control=False, raw_table=None):
    device_rng = torch.Generator("cuda").manual_seed(seed)
    base = torch.randn((1, 4, 32, 32), device="cuda", generator=device_rng)
    if control:
        pairs = sorted((float(raw_table[i,0]), int(i)) for i in labels)
        requested = [value for value, _ in pairs]
        y = torch.tensor([i for _, i in pairs], device="cuda")
        with torch.autocast("cuda", torch.float16):
            fixed = torch.cat([model.decode(base, yi.reshape(1)) for yi in y])
        fixed = ((fixed.float()+1)/2).clamp(0, 1).cpu().numpy()[:, 0]
        middle = len(y) // 2
        value = requested[middle]
    else:
        raw = model.raw[labels, 0]
        requested = np.linspace(float(raw.min()), float(raw.max()), 9, dtype=np.float32).tolist()
        condition = torch.tensor(requested, dtype=torch.float32).reshape(-1, 1)
        fixed = np.stack([generate_conditions(model, v.reshape(1,1), base)[0] for v in condition])
        value = requested[len(requested) // 2]
    varied = []
    for _ in range(8):
        noise = torch.randn(base.shape, device="cuda", generator=device_rng)
        if control:
            with torch.autocast("cuda", torch.float16):
                output = model.decode(noise, y[middle].reshape(1))
            varied.append(((output.float() + 1)/2).clamp(0,1).cpu().numpy()[0,0])
        else:
            varied.append(generate_conditions(model, torch.tensor([[value]]), noise)[0])
    varied = np.stack(varied)
    np.savez_compressed(out, fixed_noise=fixed.astype(np.float16), values=np.asarray(requested),
                        varied_noise=varied.astype(np.float16), fixed_value=value, seed=seed)
    return {"fixed_noise": summarize_features(fixed, requested),
            "fixed_condition": {**summarize_features(varied, [value]*len(varied)),
                                "mean_pixel_sd": float(np.std(varied, axis=0, ddof=1).mean())},
            "feature": "last_line calibrated d-spacing (angstrom)", "seed": seed,
            "generation": "discrete labels" if control else "continuous property only"}


def evaluate_comparison(args, out, data, classes, raw_scaled, hold):
    from .train import subset, validate
    classifier = load_classifier(args.classifier, len(classes)) if args.classifier else None
    test = data["test"]
    known = subset(test, ~np.isin(test.labels, hold))
    train_ids = np.unique(data["train"].labels).tolist()
    first = torch.load(out / "stage1.pt", map_location="cpu", weights_only=True)
    raw = first["raw"].numpy()
    del first
    save_json(out / "real-test-lines.json", real_features(test, raw))
    summary = {}
    targets = {"control": args.control, "stage1": out / "stage1.pt", "stage2": out / "stage2.pt"}
    if 0.0 in args.weights:
        targets["zero-geometry-stage1"] = out / f"candidate-{args.weights.index(0.0)}.pt"
    for name, ckpath in targets.items():
        model, ck = load_control(ckpath) if name == "control" else load_checkpoint(ckpath)
        metrics = evaluate(model, known, args.batch_size, args.seed, classifier,
                           classifier_bootstrap=bool(getattr(args, "select_decoder", False)))
        metrics.update(validate(model, known, raw_scaled, args.batch_size, args.seed, args.permutations))
        if hold and name != "control":
            # All matrices of these compounds were withheld from training and selection.
            heldout = subset(test, np.isin(test.labels, hold))
            metrics["unseen_compound_test"] = validate(model, heldout, raw_scaled, args.batch_size,
                                                       args.seed, args.permutations)
            gen = torch.Generator("cuda").manual_seed(args.seed)
            noise = torch.randn((1, 4, 32, 32), device="cuda", generator=gen)
            values = raw[hold, 0]
            images = np.stack([generate_conditions(model, torch.tensor([[float(v)]]), noise)[0]
                               for v in values])
            metrics["unseen_compound_test"]["generation"] = {
                **summarize_features(images, values), "materials": [classes[i] for i in hold],
                "seed": args.seed}
            np.savez_compressed(out / f"{name}-unseen.npz", probability=images.astype(np.float16),
                                property=values, material=[classes[i] for i in hold], seed=args.seed)
        if name != "zero-geometry-stage1":
            metrics["generation"] = sweep(model, train_ids, out / f"{name}-generation.npz", args.seed,
                                          control=(name == "control"), raw_table=raw)
        save_json(out / f"{name}-test.json", metrics)
        summary[name] = {k: v for k,v in metrics.items() if k not in {"keys", "fid_by_label"}}
        del model, ck
    if any(summary["stage1"][key] != summary["stage2"][key]
           for key in ("mu_sha256", "logvar_sha256")):
        raise RuntimeError("Decoder tuning changed full test-set posterior parameters")
    save_json(out / "comparison.json", summary)


def main():
    p = argparse.ArgumentParser(description="Generate from a physical property and Gaussian noise")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint")
    mode.add_argument("--rerun-comparison", type=Path)
    p.add_argument("--values", type=float, nargs="+")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.rerun_comparison:
        import hashlib
        from Experiments.square.data import load_data
        from .train import subset
        out = args.rerun_comparison
        config = argparse.Namespace(**json.loads((out / "config.json").read_text()))
        for key in ("manifest", "properties"):
            digest = hashlib.sha256(Path(getattr(config, key)).read_bytes()).hexdigest()
            if digest != getattr(config, key + "_sha256"):
                raise ValueError(f"Different {key} file from training")
        ck = torch.load(out / "stage1.pt", map_location="cpu", weights_only=True)
        raw, center, scale = [ck[k].numpy() for k in ("raw", "center", "scale")]
        data, classes = load_data(config.data, config.manifest)
        if list(classes) != ck["classes"]:
            raise ValueError("Checkpoint label mapping and dataset differ")
        del ck
        hold = [classes.index(k) for k in config.holdout]
        for key, ds in data.items():
            mask = np.isfinite(raw[ds.labels]).all(1)
            if key != "test":
                mask &= ~np.isin(ds.labels, hold)
            data[key] = subset(ds, mask)
        torch.set_num_threads(2)
        evaluate_comparison(config, out, data, classes, (raw - center) / scale, hold)
        return
    if args.values is None or args.output is None:
        p.error("--checkpoint requires --values and --output")
    model, _ = load_checkpoint(args.checkpoint)
    rng = torch.Generator("cuda").manual_seed(args.seed)
    noise = torch.randn(1, 4, 32, 32, device="cuda", generator=rng)
    images = np.stack([generate_conditions(model, torch.tensor([[v]]), noise)[0] for v in args.values])
    np.savez_compressed(args.output, probability=images, property=args.values, seed=args.seed)


if __name__ == "__main__":
    main()
