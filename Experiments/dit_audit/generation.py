"""Compare paired deterministic reverse trajectories and class-conditional decoded patterns."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from Experiments.dit_audit.run import build_model, schedule, sha256
from Experiments.square.core import load_checkpoint
from Experiments.square.data import load_data
from Experiments.square.metrics import frechet, load_classifier


@torch.inference_mode()
def reverse_latents(network, noise, labels, alpha, timesteps, center, scale):
    x = noise
    for j,t in enumerate(timesteps):
        ts = torch.full_like(labels, t)
        with torch.autocast("cuda", torch.float16):
            eps = network(x, ts, labels).float()
        next_a = alpha[timesteps[j+1]] if j+1 < len(timesteps) else x.new_tensor(1.)
        x0 = (x - (1-alpha[t]).sqrt()*eps) / alpha[t].sqrt()
        x = next_a.sqrt()*x0 + (1-next_a).sqrt()*eps
    return x * scale + center


@torch.inference_mode()
def generate(checkpoint, vae, classifier, ds, steps, seed, batch_size):
    pack = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = SimpleNamespace(**pack["config"])
    network = build_model(cfg, cfg.classes).eval()
    network.load_state_dict(pack["model"])
    denorm = [torch.tensor(value, device="cuda").view(1, 4, 1, 1) for value in (cfg.center, cfg.scale)]
    a = schedule()
    timesteps = torch.linspace(699, 0, steps).round().long().tolist()
    if len(set(timesteps)) != steps:
        raise ValueError("Invalid reverse step count")
    extractor = torch.nn.Sequential(*list(classifier.children())[:-1])
    gen = torch.Generator(device="cuda").manual_seed(seed)
    real, fake, predictions, labels, coverage, paired_mse, images, spread = [], [], [], [], [], [], {}, []
    for reference, labels_cpu, _ in DataLoader(ds, batch_size=batch_size):
        y = labels_cpu.cuda()
        x = torch.randn((len(y), 4, 32, 32), generator=gen, device="cuda")
        raw_z = reverse_latents(network, x, y, a, timesteps, *denorm)
        with torch.autocast("cuda", torch.float16):
            pred = vae.decode(raw_z, y).float()
            def features(v):
                return extractor(torch.nn.functional.interpolate(v, (250,480), mode="bilinear",
                                                                 antialias=True, align_corners=False)).flatten(1)
            f_fake = features(pred)
            f_real = features(reference.cuda())
            predictions.extend(classifier.fc(f_fake).argmax(1).cpu().tolist())
        spread.append([float(raw_z.mean()), float(raw_z.std())])
        prob = ((pred+1)/2).clamp(0,1)
        target = ((reference.cuda()+1)/2).clamp(0,1)
        for i, lab in enumerate(labels_cpu.tolist()):
            if lab in [0, 2, 8, 17] and lab not in images:
                images[lab] = [target[i,0].cpu().numpy(), prob[i,0].cpu().numpy()]
        real.extend(f_real.float().cpu().numpy())
        fake.extend(f_fake.float().cpu().numpy())
        labels.extend(labels_cpu.tolist())
        paired_mse.extend((target-prob).square().mean((1,2,3)).cpu().tolist())
        coverage.extend(prob.mean((1,2,3)).cpu().tolist())
    l, r, g = np.array(labels), np.array(real), np.array(fake)
    fids = {int(k):frechet(r[l==k],g[l==k]) for k in np.unique(l)}
    return {"n":len(l),"fingerprint":sha256(checkpoint),"mean_class_fid":float(np.mean(list(fids.values()))),
            "per_class_fid":fids,"generated_class_accuracy":float(np.mean(np.array(predictions)==l)),
            "mean_same_class_paired_mse_01":float(np.mean(paired_mse)),"mean_active_probability":float(np.mean(coverage)),
            "mean_batch_latent_std":float(np.mean(np.array(spread)[:,1]))}, images


def main(args):
    net, pack = load_checkpoint(args.vae)
    source, classes = load_data(args.data, args.manifest)
    assert pack["classes"] == classes
    classifier = load_classifier(args.classifier,len(classes))
    metrics, images = {}, []
    for checkpoint in args.checkpoints:
        key = Path(checkpoint).parent.name
        metrics[key], samples = generate(checkpoint,net,classifier,source["test"],args.steps,args.seed,args.batch)
        images.append((key,samples))
    out = Path(args.out)
    meta = {"sampler":"DDIM eta=0; linear beta schedule; equally spaced original timesteps; no x0 clipping",
            "reverse_steps":args.steps,"seed":args.seed,"vae_sha256":sha256(args.vae),"manifest_sha256":sha256(args.manifest),
            "test_real_per_class":dict(zip(classes,np.bincount(source["test"].labels).tolist())),
            "metrics":metrics}
    (out/"generation.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    keys = sorted(images[0][1])
    fig, axes = plt.subplots(len(keys),len(images)+1,figsize=(3.3*(len(images)+1),1.8*len(keys)),squeeze=False)
    for row, k in enumerate(keys):
        pic = [images[0][1][k][0]] + [s[k][1] for _,s in images]
        for j,img in enumerate(pic):
            ax=axes[row,j]
            ax.imshow(img,cmap="viridis",aspect="auto",vmin=0,vmax=1,origin="upper",extent=(-170,170,10,.1))
            if j==0:
                ax.set_ylabel(f"{classes[k]}\nλ (Å)")
            if row==0:
                ax.set_title((["Held-out map"]+[name for name,_ in images])[j],fontsize=10)
            if row==len(keys)-1:
                ax.set_xlabel("2θ (°)")
    fig.tight_layout()
    fig.savefig(out/"decoded_comparison.png",dpi=145)
    print(json.dumps({k:v["mean_class_fid"] for k,v in metrics.items()}))


if __name__ == "__main__":
    p=argparse.ArgumentParser(__doc__)
    for key in ("vae","data","manifest","classifier","out"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--checkpoints",nargs="+",required=True)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--steps",type=int,default=50)
    p.add_argument("--seed",type=int,default=941)
    main(p.parse_args())
