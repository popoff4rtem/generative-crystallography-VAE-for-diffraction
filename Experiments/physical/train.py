"""Fit and validate a physical square cVAE on the control's saved matrix split."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from Experiments.square.data import SquareDataset, load_data
from Experiments.square.run import batches
from Spatial_loss_functions import spatial_vae_loss_with_clustering_push_pull
from .geometry import distance_test, geometry_loss
from .model import PhysicalVAE, load_checkpoint, normalization, read_properties


def subset(dataset, mask):
    return SquareDataset(dataset.frame, dataset.rows.loc[mask])


@torch.inference_mode()
def validate(model, data, raw, batch_size, seed, permutations):
    model.eval()
    means, labels, mse, keys = [], [], [], []
    mu_hash, logvar_hash = hashlib.sha256(), hashlib.sha256()
    for x, y, row_keys in DataLoader(data, batch_size=batch_size):
        x, y = x.cuda(), y.cuda()
        with torch.autocast("cuda", torch.float16):
            mu, logvar = model.encode(x, y)
            pred = model.decode(mu, y)
        full_mean = mu.float().cpu().numpy()
        means.append(full_mean)
        mu_hash.update(full_mean.tobytes())
        logvar_hash.update(logvar.float().cpu().numpy().tobytes())
        labels.extend(y.cpu().tolist())
        keys.extend(row_keys)
        mse.extend(((pred.float() - x.float()) / 2).square().mean((1, 2, 3)).cpu().tolist())
    if not keys:
        raise ValueError("No examples in the requested split")
    return {"mse_probability_unclipped": float(np.mean(mse)), "keys": keys,
            "mu_sha256": mu_hash.hexdigest(), "logvar_sha256": logvar_hash.hexdigest(),
            "geometry": distance_test(np.concatenate(means), labels, raw, permutations, seed)}


def fit_epoch(model, data, epoch, stage, weight, args, optimizer, scaler, trace):
    model.train()
    if stage == 2:
        model.freeze_encoder()
    sampler = batches(data.labels, args.batch_size, args.seed + epoch)
    iterator = DataLoader(data, batch_sampler=sampler)
    successes = 0
    for i, (x, y, _) in enumerate(iterator):
        x, y = x.cuda(), y.cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            recon, mu, lv = model(x, y)
        if recon.shape != x.shape or tuple(mu.shape[1:]) != (4, 32, 32):
            raise RuntimeError("Unexpected latent or reconstruction shape")
        if stage == 1:
            # Match the square control's annealing, including in capped pilot epochs.
            progress = epoch + i / len(iterator)
            beta = args.beta * min(1., progress / (.2 * args.epochs))
            gamma_pull = args.pull * np.clip((progress - .1 * args.epochs) / (.1 * args.epochs), 0, 1)
            gamma_push = args.push if progress >= .4 * args.epochs else 0.
            base = spatial_vae_loss_with_clustering_push_pull(
                recon.float(), x, mu.float(), lv.float(), y,
                beta=beta, gamma_pull=gamma_pull, gamma_push=gamma_push,
                free_bits_channel=args.free_bits, margin=args.margin,
            )[0]
            physical = geometry_loss(mu, y, model.normalized(model.raw[y]))
            loss = base + weight * physical
        else:
            loss = torch.nn.functional.mse_loss(recon.float(), x)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        params = [p for p in model.parameters() if p.grad is not None]
        norm = torch.nn.utils.clip_grad_norm_(params, args.clip)
        inspect_step = successes == 0
        probe = model.net.decoder.patch_pred.weight
        before = probe.detach().clone() if inspect_step else None
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped = scaler.get_scale() < scale
        update = (probe.detach() - before).abs().max().item() if inspect_step else None
        if not skipped:
            if not torch.isfinite(norm) or (inspect_step and not update):
                raise RuntimeError("First optimizer update did not change the decoder")
            successes += 1
        trace.writerow([stage, weight, epoch + 1, i + 1, len(y), loss.item(), norm.item(),
                        scale, int(skipped), update, torch.cuda.max_memory_allocated()])
        if args.max_batches and i + 1 >= args.max_batches:
            break
    if not successes:
        raise RuntimeError("No successful steps; inspect finite gradients/batch composition")


def save_model(path, model, classes, arch, args, stage, weight, config):
    ck = {"model": model.state_dict(), "classes": classes, "architecture": arch,
          "raw": model.raw.cpu(), "center": model.center.cpu(), "scale": model.scale.cpu(),
          "stage": stage, "weight": weight, "seed": args.seed, "config": config}
    tmp = path.with_suffix(".tmp")
    torch.save(ck, tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    for arg in ("data", "manifest", "properties", "control", "output"):
        p.add_argument("--" + arg, required=True)
    p.add_argument("--classifier")
    p.add_argument("--weights", nargs="+", type=float, default=[0., .05, .2])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--decoder-epochs", type=int, default=5)
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=1.)
    p.add_argument("--beta", type=float, default=1.)
    p.add_argument("--pull", type=float)
    p.add_argument("--push", type=float)
    p.add_argument("--margin", type=float, default=1.)
    p.add_argument("--free-bits", type=float, default=.02)
    p.add_argument("--holdout", nargs="*", default=[])
    p.add_argument("--bragg", action="store_true",
                   help="Train the decoder on a reference wavelength grid, then warp by d / train mean d")
    p.add_argument("--select-decoder", action="store_true",
                   help="Select the decoder epoch by validation SSIM, breaking ties with PSNR")
    p.add_argument("--permutations", type=int, default=9999)
    args = p.parse_args()
    if min(args.epochs, args.decoder_epochs) < 1 or not torch.cuda.is_available():
        raise ValueError("Requires CUDA FP16 and positive stage durations")
    if args.batch_size < 4 or args.batch_size % 2:
        raise ValueError("Use an even batch size of at least four")
    if args.pull is None or args.push is None:
        selection = json.loads((Path(args.control).parent / "selection.json").read_text())
        if "pull" in selection and "push" in selection:
            weights = selection["pull"], selection["push"]
        else:
            weights = {"repository": (.2, .0005), "paper": (.8, .00042)}[selection["chosen"]]
        args.pull = weights[0] if args.pull is None else args.pull
        args.push = weights[1] if args.push is None else args.push
    torch.set_num_threads(2)
    data, classes = load_data(args.data, args.manifest)
    control = torch.load(args.control, map_location="cpu", weights_only=True)
    arch = control["architecture"]
    if list(control["classes"]) != list(classes):
        raise ValueError("Control and manifest use different label encodings")
    del control
    raw = read_properties(args.properties, classes)
    valid = np.isfinite(raw).all(1)
    hold = [classes.index(name) for name in args.holdout]
    data = {name: subset(ds, valid[ds.labels]) for name, ds in data.items()}
    for key in ("train", "val"):
        data[key] = subset(data[key], ~np.isin(data[key].labels, hold))
    center, scale = normalization(raw, data["train"].labels)
    raw_scaled = (raw - center) / scale
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "architecture": arch, "training_classes": np.unique(data["train"].labels).tolist(),
              "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
              "properties_sha256": hashlib.sha256(Path(args.properties).read_bytes()).hexdigest(),
              "command": [sys.executable, "-m", "Experiments.physical.train", *sys.argv[1:]],
              "torch": str(torch.__version__), "cuda": torch.version.cuda,
              "device": torch.cuda.get_device_name(), "precision": "cuda fp16; FP32 losses, gradients, metric inputs",
              "sampling": "N(0,I), with train-standardized continuous property injected into decoder tokens"}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    valid_runs = []
    with (out / "training.csv").open("w", newline="") as stream:
        trace = csv.writer(stream)
        trace.writerow(["stage", "weight", "epoch", "batch", "samples", "loss", "grad_norm", "scale",
                        "skipped", "first_update_absmax", "peak_bytes"])
        for i, weight in enumerate(args.weights):
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            model = PhysicalVAE(arch, raw, center, scale, args.bragg).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scaler = torch.amp.GradScaler("cuda", init_scale=256.)
            for epoch in range(args.epochs):
                fit_epoch(model, data["train"], epoch, 1, weight, args, opt, scaler, trace)
                stream.flush()
            result = validate(model, data["val"], raw_scaled, args.batch_size, args.seed, args.permutations)
            result.pop("keys")
            valid_runs.append({"weight": weight, **result})
            save_model(out / f"candidate-{i}.pt", model, classes, arch, args, 1, weight, config)
            del opt, model
        best_mse = min(v["mse_probability_unclipped"] for v in valid_runs)
        pool = [i for i,v in enumerate(valid_runs) if v["mse_probability_unclipped"] <= best_mse * 1.05]
        best = max(pool, key=lambda i: (valid_runs[i]["geometry"]["rho"] if valid_runs[i]["geometry"]["rho"] is not None else -2.,
                                        -valid_runs[i]["mse_probability_unclipped"]))
        report = {"candidates": valid_runs, "chosen": best, "rule": "highest val Spearman within 5% of best val MSE"}
        weight = args.weights[best]
        model, ck = load_checkpoint(out / f"candidate-{best}.pt")
        del ck
        save_model(out / "stage1.pt", model, classes, arch, args, 1, weight, config)
        x, y, _ = next(iter(DataLoader(data["val"], batch_size=args.batch_size)))
        x, y = x.cuda(), y.cuda()
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            before = tuple(t.clone() for t in model.encode(x, y))
        model.freeze_encoder()
        opt = torch.optim.AdamW(model.net.decoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scaler = torch.amp.GradScaler("cuda", init_scale=256.)
        decoder_scores = []
        best_score = (-float("inf"), -float("inf"))
        for epoch in range(args.decoder_epochs):
            fit_epoch(model, data["train"], epoch, 2, weight, args, opt, scaler, trace)
            stream.flush()
            if args.select_decoder:
                from Experiments.square.metrics import evaluate
                val = evaluate(model, data["val"], args.batch_size, args.seed)
                score = (val["recon_ssim"]["mean"], val["recon_psnr"]["mean"])
                decoder_scores.append({"epoch":epoch+1, "ssim":score[0], "psnr":score[1]})
                if score > best_score:
                    best_score = score
                    report["chosen_decoder_epoch"] = epoch+1
                    save_model(out / "stage2.pt", model, classes, arch, args, 2, weight, config)
        if args.select_decoder:
            report["decoder_validation"] = decoder_scores
            del opt, model
            model, _ = load_checkpoint(out / "stage2.pt")
        else:
            save_model(out / "stage2.pt", model, classes, arch, args, 2, weight, config)
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            after = model.encode(x, y)
        delta = [(a.float() - b.float()).abs().max().item() for a,b in zip(after,before)]
        if max(delta) != 0:
            raise RuntimeError(f"Posterior changed in decoder-only training: {delta}")
        report["stage2_mu_logvar_absmax_delta"] = delta
    (out / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    from .evaluation import evaluate_comparison
    evaluate_comparison(args, out, data, classes, raw_scaled, hold)


if __name__ == "__main__":
    main()
