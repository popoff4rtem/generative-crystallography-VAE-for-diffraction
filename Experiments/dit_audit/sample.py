"""Decode class-conditional DDIM samples from a saved square DiT and square cVAE."""
import argparse
from types import SimpleNamespace

import numpy as np
import torch

from Experiments.dit_audit.run import build_model, schedule, sha256
from Experiments.dit_audit.generation import reverse_latents
from Experiments.square.core import load_checkpoint


@torch.inference_mode()
def main(args):
    vae, vae_meta=load_checkpoint(args.vae)
    levels=vae_meta["classes"]
    if args.material not in levels:
        raise ValueError("Choose a material from "+", ".join(levels))
    model_file=torch.load(args.dit,map_location="cpu",weights_only=True)
    cfg=SimpleNamespace(**model_file["config"])
    if cfg.classes!=len(levels):
        raise ValueError("Different class vocabularies in DiT and cVAE")
    dit=build_model(cfg,cfg.classes).eval()
    dit.load_state_dict(model_file["model"])
    if not 1<=args.steps<=700 or args.count<1:
        raise ValueError("Use 1 to 700 reverse steps and a positive sample count")
    labels=torch.full((args.count,),levels.index(args.material),device="cuda",dtype=torch.long)
    noise=torch.randn((args.count,4,32,32),device="cuda",generator=torch.Generator(device="cuda").manual_seed(args.seed))
    stats=[torch.tensor(v,device="cuda").view(1,4,1,1) for v in (cfg.center,cfg.scale)]
    times=torch.linspace(699,0,args.steps).round().long().tolist()
    z=reverse_latents(dit,noise,labels,schedule(),times,*stats)
    with torch.autocast("cuda",torch.float16):
        maps=((vae.decode(z,labels).float()+1)/2).clamp(0,1)
    np.savez_compressed(args.out,probability=maps[:,0].cpu().numpy(),material=args.material,
                        seed=args.seed,reverse_steps=args.steps,dit_sha256=sha256(args.dit),
                        vae_sha256=sha256(args.vae))


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    for key in ("vae","dit","material","out"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--seed",type=int,default=941)
    p.add_argument("--steps",type=int,default=50)
    p.add_argument("--count",type=int,default=1)
    main(p.parse_args())