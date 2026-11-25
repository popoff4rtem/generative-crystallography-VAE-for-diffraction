"""Reload both saved stages, compare paired reconstructions and plot fixed test examples."""
import argparse
from pathlib import Path
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchmetrics.functional.image import structural_similarity_index_measure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .core import load_checkpoint
from .data import load_data
from .metrics import mean_ci
from .run import write_json


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--manifest",default="results/square/manifest.csv")
    args=p.parse_args()
    torch.set_num_threads(2)
    out=Path(args.out)
    models=[load_checkpoint(out/f"stage{i}.pt")[0] for i in (1,2)]
    sets, classes=load_data(args.data,args.manifest)
    ds=sets["test"]
    keep={classes.index(name) for name in ("Al","C_graphite","Ni","Si")}
    examples={}
    rows=[]
    deltas=[0.,0.]
    for x,y,keys in DataLoader(ds,batch_size=8):
        x,y=x.cuda(),y.cuda()
        target=((x+1)/2).clamp(0,1)
        preds, post=[], []
        with torch.autocast("cuda",torch.float16):
            for m in models:
                mu,lv=m.encode(x,y)
                post.append((mu,lv))
                preds.append(((m.decode(mu,y).float()+1)/2).clamp(0,1))
        for j in (0,1):
            deltas[j]=max(deltas[j],float((post[0][j]-post[1][j]).abs().max()))
        stats=[]
        for pred in preds:
            stats.append(torch.stack((-10*torch.log10((pred-target).square().mean((1,2,3))),
                structural_similarity_index_measure(pred,target,data_range=1.,reduction="none").reshape(-1)),dim=1))
        for i,(k,c) in enumerate(zip(keys,y.tolist())):
            v=torch.cat([s[i] for s in stats]).cpu().tolist()
            rows.append([k,classes[c],*v])
            if c in keep and c not in examples:
                examples[c]=[a[i,0].cpu().numpy() for a in (target,*preds)]
    with (out/"paired_reconstruction.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f)
        writer.writerow(["key","crystal","psnr1","ssim1","psnr2","ssim2"])
        writer.writerows(rows)
    v=np.asarray([r[2:] for r in rows])
    write_json(out/"paired_delta.json",dict(n=len(rows),psnr_db=mean_ci(v[:,2]-v[:,0],42),
              ssim=mean_ci(v[:,3]-v[:,1],42),mu_max_abs=deltas[0],logvar_max_abs=deltas[1]))
    fig,axes=plt.subplots(len(examples),3,figsize=(9,9),layout="constrained")
    for j, c in enumerate(sorted(examples)):
        for i,a in enumerate(examples[c]):
            axes[j,i].imshow(a,origin="upper",vmin=0,vmax=1,cmap="viridis",aspect="auto")
            axes[j,i].set_xticks([]);axes[j,i].set_yticks([])
        axes[j,0].set_ylabel(classes[c].replace("_"," "))
    for ax,title in zip(axes[0],("Тестовая карта","Совместное обучение","Дообученный декодер")):
        ax.set_title(title)
    fig.savefig(out/"reconstruction.png",dpi=145)
    plt.close(fig)
    print(out/"paired_delta.json")


if __name__=="__main__":
    main()
