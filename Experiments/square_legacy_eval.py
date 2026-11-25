"""Measure the archived rectangular decoder's reconstruction on the new held-out row IDs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchmetrics.functional.image import structural_similarity_index_measure
from torchvision.transforms import InterpolationMode, Resize

from Spatial_Conditional_ViT_VAE_model import ViTVAEForLatentMaps
from Experiments.dit_audit.run import sha256
from Experiments.square.metrics import mean_ci


@torch.inference_mode()
def main(args):
    import hashlib
    records=pd.read_csv(args.manifest)
    records=records[records.split=="test"].reset_index(drop=True)
    data=pd.read_pickle(args.data)
    model=ViTVAEForLatentMaps(img_size=(250,480),patch_size=(10,16),embed_dim=512,depth=6,
                              num_heads=8,num_classes=30,latent_channels=32).cuda().eval()
    model.load_state_dict(torch.load(args.checkpoint,weights_only=True,map_location="cpu"))
    resize=Resize((512,512),InterpolationMode.BILINEAR,antialias=True)
    scores={key:[] for key in ["native_psnr","native_ssim","square_psnr","square_ssim"]}
    for i in range(0,len(records),8):
        rows=records.iloc[i:i+8]
        arrays=[np.ascontiguousarray(data.iloc[int(k)]["Matrix"],dtype="<f4") for k in rows.row]
        if [hashlib.sha256(v.tobytes()).hexdigest() for v in arrays]!=rows.key.tolist():
            raise ValueError("Manifest row is not the expected diffraction matrix")
        x=torch.from_numpy(np.stack(arrays)).cuda().unsqueeze(1)
        y=torch.as_tensor(rows.label.tolist(),device="cuda")
        with torch.autocast("cuda",torch.float16):
            mu=model.fc_mu(model.encoder(x*2-1,y))
            out=((model.decode(mu,y).float()+1)/2).clamp(0,1)
        for key,target,recon in [("native",x,out),("square",resize(x),resize(out))]:
            mse=(target-recon).square().mean((1,2,3))
            scores[key+"_psnr"]+=(-10*mse.log10()).tolist()
            scores[key+"_ssim"]+=structural_similarity_index_measure(recon,target,data_range=1.,reduction="none").tolist()
    result={"n":len(records),"manifest_sha256":sha256(args.manifest),"checkpoint_sha256":sha256(args.checkpoint),
            "estimator":"decode(mu(x,y),y), FP16 network, [0,1], per-image, 10000 image bootstrap draws",
            "note":"The historical VAE may have seen these maps in training; this is a retrospective checkpoint measurement."}
    result.update({k:mean_ci(v,42) for k,v in scores.items()})
    Path(args.out).write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--manifest",default="results/square/manifest.csv")
    p.add_argument("--data",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--out",default="results/square/legacy_same_maps.json")
    main(p.parse_args())