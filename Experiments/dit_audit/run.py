"""Paired experiments on frozen square posterior exports, using the repository's DiT."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from Experiments.dit_model import DiffusionTransformer


def sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def schedule():
    return (1 - torch.linspace(1e-4, 0.02, 700, device="cuda")).cumprod(0)


def load_data(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    mu, lv, label = (data[key].cuda() for key in ("mu", "logvar", "y"))
    if mu.shape != lv.shape or mu.shape[1:] != (4, 32, 32) or label.shape != (len(mu),):
        raise ValueError(f"Unexpected posterior shapes in {path}: {mu.shape}, {lv.shape}, {label.shape}")
    if not torch.isfinite(mu).all() or not torch.isfinite(lv).all():
        raise ValueError("Non-finite posterior")
    return mu.float(), lv.float(), label.long(), list(data["keys"])


def moments(data, representation):
    mu, lv = data[:2]
    mean = mu.mean((0, 2, 3), keepdim=True)
    variance = mu.var((0, 2, 3), unbiased=False, keepdim=True)
    if representation == "sample":
        variance += lv.exp().mean((0, 2, 3), keepdim=True)
    return mean, variance.sqrt().clamp_min(1e-6)


def sample_draw(mu, lv, labels, a, stats, idx, eta, epsilon, time, representation):
    center, scale = stats
    z = mu[idx]
    if representation == "sample":
        z = z + (lv[idx] * 0.5).exp() * eta
    x0 = (z - center) / scale
    alpha = a[time, None, None, None]
    xt = alpha.sqrt() * x0 + (1 - alpha).sqrt() * epsilon
    return xt, time, labels[idx], epsilon


def gaussian(shape, gen):
    return torch.randn(shape, device="cuda", generator=gen)


def draw_batch(data, a, stats, idx, generator, representation, eta=None, eps=None, time=None):
    size = (len(idx), *data[0].shape[1:])
    if eta is None:
        eta = gaussian(size, generator)
    if eps is None:
        eps = gaussian(size, generator)
    if time is None:
        time = torch.randint(len(a), (len(idx),), device="cuda", generator=generator)
    return sample_draw(*data[:3], a, stats, idx, eta, eps, time, representation)


def diagnostics(data, a, stats, representation):
    mu, lv = data[:2]
    norm = stats[1]
    mean_std = mu.std((0, 2, 3), unbiased=False)
    within = lv.exp().mean((0, 2, 3))
    # Exact Bayes error given the input matrix itself, conditional Gaussian posterior.
    # Uniform-t expectation over every actual schedule entry and posterior coordinate.
    var = lv.exp() / norm.square() if representation == "sample" else torch.zeros_like(lv)
    bound = [float((v * var / (v * var + 1 - v)).mean()) for v in a] if representation == "sample" else [0.0]
    frac = within / (within + mean_std.square())
    return {"posterior_mu_channel_mean": mu.mean((0, 2, 3)).tolist(),
            "posterior_mu_channel_std": mean_std.tolist(),
            "expected_posterior_variance_per_channel": within.tolist(),
            "fraction_of_sample_variance_from_resampling": frac.tolist(),
            "oracle_expected_epsilon_mse_all_700_t": sum(bound) / len(bound),
            "identity_covariance_reference_exact": float(a.mean())}


@torch.no_grad()
def validate(model, bank, a, batch_size):
    model.eval()
    xt, timestep, label, eps = bank
    with torch.autocast("cuda", torch.float16):
        pred = torch.cat([model(xt[i:i+batch_size], timestep[i:i+batch_size], label[i:i+batch_size])
                          for i in range(0, len(xt), batch_size)]).float()
    mse = (pred - eps).square().mean((1, 2, 3))
    gaussian_pred = (1 - a[timestep, None, None, None]).sqrt() * xt
    info = {"val": mse.mean().item(), "zero": eps.square().mean().item(),
            "gaussian_reference": (gaussian_pred - eps).square().mean().item()}
    for band in range(4):
        mask = timestep // 175 == band
        info[f"val_band_{band}"] = mse[mask].mean().item() if mask.any() else None
    return info


def build_model(args, n_classes):
    return DiffusionTransformer(in_size=(32, 32), in_channels=4,
                                patch_size=(args.patch, args.patch), hidden_dim=args.width,
                                depth=args.depth, num_heads=args.heads, num_classes=n_classes).cuda()


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    a = schedule()
    tr, val = load_data(args.train), load_data(args.val)
    if set(tr[3]) & set(val[3]):
        raise ValueError("Train/validation keys overlap")
    mean, sd = moments(tr, args.representation)
    stats = (mean, sd) if args.standardize else (torch.zeros_like(mean), torch.ones_like(sd))
    generator = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    vg = torch.Generator(device="cuda").manual_seed(args.seed + 2)
    fixedgen = torch.Generator(device="cuda").manual_seed(args.seed + 3)
    # Stratify t across its support, shuffle assignment independently of class.
    val_idx = torch.arange(len(val[0]), device="cuda")
    t_val = torch.floor((val_idx + 0.5) * len(a) / len(val_idx)).long()
    t_val = t_val[torch.randperm(len(t_val), device="cuda", generator=vg)]
    bank = draw_batch(val, a, stats, val_idx, vg, args.representation, time=t_val)
    fixed_idx = torch.randperm(len(tr[0]), device="cuda", generator=fixedgen)[:args.batch]
    shape = tr[0][fixed_idx].shape
    eta0, eps0 = gaussian(shape, fixedgen), gaussian(shape, fixedgen)
    t0 = torch.randint(len(a), (len(fixed_idx),), device="cuda", generator=fixedgen)
    fixed = draw_batch(tr, a, stats, fixed_idx, fixedgen, args.representation, eta0, eps0, t0)
    clean = tr[0][fixed_idx] + (0.5 * tr[1][fixed_idx]).exp() * eta0 if args.representation == "sample" else tr[0][fixed_idx]
    clean = (clean - stats[0]) / stats[1]
    alpha_ref = torch.exp(torch.log1p(-torch.linspace(1e-4, 0.02, 700, device="cuda", dtype=torch.float64)).cumsum(0))[t0, None, None, None]
    eps_recovered = ((fixed[0].double() - alpha_ref.sqrt() * clean) / (1 - alpha_ref).sqrt())
    max_error = float((eps_recovered - eps0).abs().max())
    if max_error > 0.002:
        raise RuntimeError(f"Noise/target formula discrepancy {max_error}")
    n_classes = int(max(tr[2].max(), val[2].max())) + 1
    model = build_model(args, n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", init_scale=4096)
    config = {**vars(args), "classes": n_classes, "train_sha256": sha256(args.train),
              "val_sha256": sha256(args.val), "train_n": len(tr[0]), "val_n": len(val[0]),
              "optimizer": "AdamW, betas 0.9/0.95, weight_decay 1e-4, constant LR",
              "timesteps": 700, "betas": [1e-4, 0.02], "prediction": "epsilon",
              "noise_formula_max_abs_error": max_error, "precision": "autocast FP16; schedule/loss/statistics FP32; formula cross-check FP64",
              "center": stats[0].flatten().tolist(), "scale": stats[1].flatten().tolist(),
              "train_channel_mean": mean.flatten().tolist(), "train_channel_std": sd.flatten().tolist(),
              "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "posterior_validation": diagnostics(val, a, stats, args.representation)}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    params = list(model.parameters())
    step = attempt = 0
    order = torch.empty(0, device="cuda", dtype=torch.long)
    with open(out / "steps.csv", "w", newline="") as log, open(out / "validation.csv", "w", newline="") as vlog:
        metrics = validate(model, bank, a, args.batch)
        vw = csv.DictWriter(vlog, fieldnames=["step", "fixed_triple_mse", *metrics])
        vw.writeheader()
        vw.writerow({"step": 0, "fixed_triple_mse": validate(model, fixed, a, args.batch)["val"], **metrics})
        sw = csv.writer(log)
        sw.writerow(["attempt","step","train_loss","grad_norm","delta_weight_l2","skipped","scale","lr","peak_vram_mib"])
        while step < args.steps:
            attempt += 1
            if attempt > args.steps + 150:
                raise RuntimeError("Excessive skipped updates")
            if args.mode == "full":
                if not len(order):
                    order = torch.randperm(len(tr[0]), device="cuda", generator=generator)
                idx, order = order[:args.batch], order[args.batch:]
                batch = draw_batch(tr, a, stats, idx, generator, args.representation)
            else:
                batch = draw_batch(tr, a, stats, fixed_idx, generator, args.representation, eta=eta0,
                                   eps=eps0 if args.mode == "fixed" else None,
                                   time=t0 if args.mode != "random-time" else None)
            model.train()
            xt, t, y, eps = batch
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.float16):
                pred = model(xt, t, y)
            loss = (pred.float() - eps).square().mean()
            if not loss.isfinite():
                raise ValueError("Nonfinite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grad = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params if p.grad is not None]))
            measure = step == 0 or (step + 1) % args.log_every == 0 or step + 1 == args.steps
            old = [p.detach().clone() for p in params] if measure else []
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skip = scaler.get_scale() < old_scale
            if not skip:
                step += 1
            delta = float(torch.linalg.vector_norm(torch.stack([(p.detach() - before).norm() for p, before in zip(params, old)]))) if measure else ""
            if measure and not skip and (delta == 0 or not torch.isfinite(grad)):
                raise RuntimeError("Invalid gradient or missing optimizer update")
            sw.writerow([attempt, step, loss.item(), grad.item(), delta, int(skip), scaler.get_scale(),
                         opt.param_groups[0]["lr"], round(torch.cuda.max_memory_allocated()/2**20, 1)])
            if measure and not skip:
                vw.writerow({"step": step, "fixed_triple_mse": validate(model, fixed, a, args.batch)["val"],
                             **validate(model, bank, a, args.batch)})
                log.flush()
                vlog.flush()
    torch.save({"model": model.state_dict(), "config": config}, out / "dit.pt")
    check = torch.load(out / "dit.pt", map_location="cuda", weights_only=True)
    model.load_state_dict(check["model"], strict=True)
    print(out, validate(model, bank, a, args.batch), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    for key in ("train", "val", "out"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--mode", choices=["full","fixed","random-noise","random-time"], default="full")
    p.add_argument("--representation", choices=["sample","mean"], default="sample")
    p.add_argument("--standardize", action="store_true")
    for key, val in (("seed",42),("steps",800),("batch",16),("width",128),("heads",4),
                     ("depth",3),("patch",4),("log-every",50)):
        p.add_argument("--" + key, type=int, default=val)
    p.add_argument("--lr", type=float, default=1e-4)
    main(p.parse_args())
