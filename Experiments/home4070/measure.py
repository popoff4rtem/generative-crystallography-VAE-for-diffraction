"""Compare independent same-class generations on the original instrument grid."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
try:
    from .store_maps import MapArchive
except ImportError:
    from store_maps import MapArchive
import torch
from torchmetrics.functional.image import structural_similarity_index_measure as ssim
from Spatial_Conditional_ViT_VAE_model import ViTVAEForLatentMaps
from Experiments.square.core import load_checkpoint
from Experiments.square.data import load_data
from Experiments.square.metrics import frechet, load_classifier
from Experiments.dit_audit.run import build_model, schedule
from Experiments.dit_audit.generation import reverse_latents

root = Path("run4070")
dst = root / "evaluation"
dst.mkdir(parents=True, exist_ok=True)
seeds = [941, 1429, 2027, 3221, 4409]
titles = {"paper":"cVAE статьи", "joint":"cVAE до MSE", "decoder":"cVAE после MSE", "dit":"cVAE + DiT"}
legacy_path = "inputs/Conditional_ViT_VAE_bound_state_fine_tuned.pth"

def resize(x, size):
    return torch.nn.functional.interpolate(x.float(), size=size, mode="bilinear", antialias=True, align_corners=False)

@torch.inference_mode()
def measure(names):
    torch.set_num_threads(2)
    splits, classes = load_data("inputs/seg_maps_dataset.pkl", "results/square/manifest.csv")
    ds = splits["test"]
    rows = ds.rows
    reference = torch.from_numpy(np.stack([np.asarray(ds.frame.iloc[i].Matrix, np.float32) for i in rows.row])).unsqueeze(1)
    labels = torch.as_tensor(rows.label.to_numpy(), dtype=torch.long)
    classifier = load_classifier("inputs/ResNet_18_classifier_diffractions.pth", len(classes))
    features = torch.nn.Sequential(*list(classifier.children())[:-1])
    with torch.autocast("cuda", torch.float16):
        real = torch.cat([features(x.cuda()*2-1).flatten(1).float().cpu() for x in reference.split(8)]).numpy()
    y = labels.numpy()
    first = [np.flatnonzero(y == i)[0] for i in range(len(classes))]
    rowkeys = rows.iloc[first].key.to_numpy(dtype=str)
    np.savez_compressed(dst/"reference.npz", maps=reference[first,0].numpy(), classes=classes, keys=rowkeys)
    for name in names:
        if name == "paper":
            model = ViTVAEForLatentMaps(img_size=(250,480),patch_size=(10,16),embed_dim=512,depth=6,num_heads=8,
                num_classes=30,latent_channels=32).cuda().eval()
            model.load_state_dict(torch.load(legacy_path,map_location="cpu",weights_only=True))
        else:
            model, meta = load_checkpoint(root / (("decoder" if name=="dit" else name)+".pt"))
            assert meta["classes"] == classes
        if name == "dit":
            pack = torch.load(root/"dit.pt",map_location="cpu",weights_only=True)
            cfg = SimpleNamespace(**pack["config"])
            net = build_model(cfg,cfg.classes).eval()
            net.load_state_dict(pack["model"])
            stats = [torch.tensor(v,device="cuda").view(1,4,1,1) for v in [cfg.center,cfg.scale]]
            alpha = schedule()
            ts = torch.linspace(699,0,50).round().long().tolist()
        archive = MapArchive(root/"release", "all-generations-"+name, rows.key, rows.crystal)
        records, per_image, seed_features, seed_probs = [], [], [], []
        for seed in seeds:
            gen = torch.Generator(device="cuda").manual_seed(seed)
            fake, probs, pixel, structure, samples = [], [], [], [], []
            for off in range(0,len(y),8):
                lab = labels[off:off+8].cuda()
                target = reference[off:off+8].cuda()
                shape = (32,25,30) if name=="paper" else (4,32,32)
                z = torch.randn((len(lab), *shape), device="cuda",generator=gen)
                if name=="dit":
                    z = reverse_latents(net,z,lab,alpha,ts,*stats)
                with torch.autocast("cuda",torch.float16):
                    raw = model.decode(z,lab).float()
                    raw_native = raw if name=="paper" else resize(raw,(250,480))
                    f = features(raw_native).flatten(1)
                    probs.extend(classifier.fc(f).float().softmax(1).cpu().numpy())
                    fake.extend(f.float().cpu().numpy())
                archive.add(f"seed-{seed}", off, ((raw+1)/2).clamp(0,1)[:,0].cpu().numpy())
                p = ((raw_native+1)/2).clamp(0,1)
                pixel.extend((-10*(p-target).square().mean((1,2,3)).log10()).tolist())
                structure.extend(ssim(p,target,data_range=1.,reduction="none").reshape(-1).tolist())
                if seed == seeds[0]:
                    for i in first:
                        if off <= i < off+len(lab):
                            samples.append(raw[i-off,0].add(1).mul(.5).clamp(0,1).cpu().numpy())
            f, p = np.asarray(fake), np.maximum(np.asarray(probs, dtype=float), 1e-12)
            fid = {c:frechet(real[y==i],f[y==i]) for i,c in enumerate(classes)}
            records.append(dict(seed=seed, psnr=np.mean(pixel), ssim=np.mean(structure),
                               resnet_score=np.exp(np.mean(np.sum(p*(np.log(p)-np.log(p.mean(0))),axis=1))),
                               mean_fid=np.mean(list(fid.values())), class_fid=fid))
            per_image.append([pixel, structure])
            seed_features.append(f)
            seed_probs.append(p)
            if samples:
                np.savez_compressed(dst/(name+".npz"), maps=np.stack(samples), classes=classes, keys=rowkeys, seed=seed)
        archive.finish()
        (dst/(name+".json")).write_text(json.dumps(records,indent=2),encoding="utf8")
        np.savez_compressed(dst/(name+"-per-image.npz"),metrics=np.array(per_image),labels=y,
                            keys=rows.key.to_numpy(dtype=str), seeds=seeds, real_features=real,
                            generated_features=np.stack(seed_features), class_probabilities=np.stack(seed_probs))
        print(name, {k:round(np.mean([r[k] for r in records]),4) for k in ["psnr","ssim","resnet_score","mean_fid"]},flush=True)

def figures():
    names = ["reference","paper","joint","decoder","dit"]
    arrays = [np.load(dst/(n+".npz")) for n in names]
    classes = list(arrays[0]["classes"])
    assert all(np.array_equal(a["keys"],arrays[0]["keys"]) for a in arrays)
    for page, ids in enumerate([[classes.index(c) for c in ("Al","Ba","Cs","Mo")]] + [list(range(i,min(i+6,len(classes)))) for i in range(0,len(classes),6)]):
        fig, axes = plt.subplots(len(ids),len(names),figsize=(15,len(ids)*1.72+1.1),sharex=True,sharey=True,layout="constrained")
        for r,i in enumerate(ids):
            for j,n in enumerate(names):
                ax=axes[r,j]
                im=ax.imshow(arrays[j]["maps"][i],origin="upper",extent=(0,480,250,0),vmin=0,vmax=1,cmap="viridis",aspect="auto",interpolation="nearest")
                if not r: ax.set_title("Исходная карта" if not j else titles[n],fontsize=11)
                if not j: ax.set_ylabel(classes[i],fontsize=11)
        fig.supxlabel("Угловой канал исходной сетки (0–479)")
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7,label="Вероятность")
        fig.savefig(dst/("maps.png" if page==0 else f"maps-{page}.png"),dpi=150)
        plt.close(fig)
    all_rows = {n:json.loads((dst/(n+".json")).read_text()) for n in names[1:]}
    with (dst/"metrics.csv").open("w",newline="",encoding="utf8") as stream:
        fields=["model","seed","psnr","ssim","resnet_score","mean_fid"]
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader()
        for n, rs in all_rows.items():
            for r in rs: w.writerow({"model":n,**{k:r[k] for k in fields[1:]}})
    with (dst/"class-fid.csv").open("w",newline="",encoding="utf8") as stream:
        w=csv.writer(stream);w.writerow(["material",*all_rows])
        for c in classes: w.writerow([c,*[np.mean([r["class_fid"][c] for r in rs]) for rs in all_rows.values()]])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("models",nargs="*",choices=list(titles)+["figures"])
    args=p.parse_args()
    if "figures" in args.models:
        figures()
    else:
        measure(args.models)
