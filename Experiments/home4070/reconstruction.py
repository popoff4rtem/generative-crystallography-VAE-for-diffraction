"""Compare posterior-mean reconstructions on the same native grid as generation."""
import json
from pathlib import Path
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
from Experiments.square.core import load_checkpoint
from Experiments.square.data import load_data
from Spatial_Conditional_ViT_VAE_model import ViTVAEForLatentMaps

@torch.inference_mode()
def main():
    base = Path("run4070")
    import time
    while not (base/"decoder-ready.json").exists():
        time.sleep(5)
    out = base / "evaluation"
    ds,classes = load_data("inputs/seg_maps_dataset.pkl","results/square/manifest.csv")
    test=ds["test"]
    rows=test.rows
    ids=[int(np.flatnonzero(rows.crystal==c)[0]) for c in ["Al","Ba","Cs","Mo"]]
    x=torch.from_numpy(np.stack([np.asarray(test.frame.iloc[k].Matrix,np.float32) for k in rows.row]))[:,None]
    y=torch.tensor(rows.label.to_numpy(),dtype=torch.long)
    def resize(a,size):
        return torch.nn.functional.interpolate(a.float(),size=size,mode="bilinear",antialias=True,align_corners=False)
    archive=MapArchive(base/"release","all-reconstructions",rows.key,rows.crystal)
    for start in range(0,len(x),8):
        archive.add("reference",start,x[start:start+8,0].numpy())
    result={}
    boards=[x[ids,0].numpy()]
    per_image={}
    for name in ["paper","joint","decoder"]:
        if name=="paper":
            model=ViTVAEForLatentMaps(img_size=(250,480),patch_size=(10,16),embed_dim=512,depth=6,
                   num_heads=8,num_classes=len(classes),latent_channels=32).cuda().eval()
            model.load_state_dict(torch.load("inputs/Conditional_ViT_VAE_bound_state_fine_tuned.pth",map_location="cpu",weights_only=True))
        else:
            model,meta=load_checkpoint(base/(name+".pt"))
            assert meta["classes"]==classes
        ps,ss,keep=[],[],[]
        for start in range(0,len(x),8):
            target=x[start:start+8].cuda()
            lab=y[start:start+8].cuda()
            inp=target if name=="paper" else resize(target,(512,512))
            with torch.autocast("cuda",torch.float16):
                inp=inp*2-1
                mu=model.fc_mu(model.encoder(inp,lab)) if name=="paper" else model.encode(inp,lab)[0]
                raw=model.decode(mu,lab).float()
            recon=((raw+1)/2).clamp(0,1)
            archive.add(name,start,recon[:,0].cpu().numpy())
            pred=recon if name=="paper" else resize(recon,(250,480))
            ps.extend((-10*(pred-target).square().mean((1,2,3)).log10()).tolist())
            ss.extend(ssim(pred,target,data_range=1.,reduction="none").reshape(-1).tolist())
            keep.extend(recon[i-start,0].cpu().numpy() for i in ids if start<=i<start+len(lab))
        result[name]={"n":len(x),"psnr":float(np.mean(ps)),"ssim":float(np.mean(ss))}
        boards.append(np.stack(keep))
        per_image[name]=np.asarray([ps,ss])
    archive.finish()
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/"reconstruction-values.npz",keys=rows.key.to_numpy(dtype=str),**per_image)
    np.savez_compressed(out/"reconstruction-maps.npz",keys=rows.iloc[ids].key.to_numpy(dtype=str),
                        **dict(zip(["reference","paper","joint","decoder"],boards)))
    (out/"reconstruction.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    fig,ax=plt.subplots(4,4,figsize=(13,7.5),sharex=True,sharey=True,layout="constrained")
    for r,c in enumerate(["Al","Ba","Cs","Mo"]):
        for j,title in enumerate(["Исходная карта","cVAE статьи","Квадратный cVAE до MSE","Квадратный cVAE после MSE"]):
            im=ax[r,j].imshow(boards[j][r],extent=(0,480,250,0),vmin=0,vmax=1,aspect="auto",interpolation="nearest",cmap="viridis")
            if not r: ax[r,j].set_title(title,fontsize=11)
            if not j: ax[r,j].set_ylabel(c)
    fig.supxlabel("Угловой канал исходной сетки (0–479)")
    fig.colorbar(im,ax=ax.ravel().tolist(),shrink=.7,label="Вероятность")
    fig.savefig(out/"reconstruction.png",dpi=150)
    print(json.dumps(result),flush=True)
if __name__=="__main__":
    main()
