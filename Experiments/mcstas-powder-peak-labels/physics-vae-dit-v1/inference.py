"""Predict a crystal cell from an observed profile, or generate a map from a specified structure."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from assess import apices,restore
from powder import VAE,DiT,condition,sample,natural,NT,NZ
from reflect_dit import ReflectionDiT
from sticks import features
from latent_fit import Readout

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True)
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--observed',type=Path,help='NPZ with shape [1241], optional I_sum [1241]')
    inputs.add_argument('--latent',type=Path,help='NPZ with latent_calibrated [632]')
    inputs.add_argument('--condition',type=Path,help='one physical condition in training-catalog JSON format')
    parser.add_argument('--laz',type=Path,help='structural powder table; enables the reflection-conditioned model')
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed',type=int,default=4070)
    args=parser.parse_args()
    device=args.device
    with np.load(args.weights/'schema.npz') as f:
        d,bins,mean,std=[f[k] for k in ('d','bins','mean','std')]
    def checkpoint(name):
        return torch.load(args.weights/(name+'-best.pt'),map_location=device,weights_only=True)
    vae=VAE().to(device).eval()
    vae.load_state_dict(checkpoint('vae')['model'])
    tensor=lambda a:torch.tensor(a,dtype=torch.float32,device=device)
    calibration=checkpoint('coordinates')
    if args.latent:
        if args.laz:parser.error('--laz requires --condition')
        with np.load(args.latent) as f:
            coords=tensor(f['latent_calibrated']).reshape(1,-1)
        if coords.shape[1]!=calibration['center'].numel() or not torch.isfinite(coords).all():
            raise ValueError('Invalid calibrated latent')
        z=(coords@calibration['inverse']+calibration['center']).reshape(1,NT+1,NZ)
    elif args.observed:
        if args.laz:parser.error('--laz requires --condition')
        with np.load(args.observed) as f:
            if 'shape' in f:
                shape=np.asarray(f['shape']).reshape(-1)
                raw=np.asarray(f['I_sum']).reshape(-1) if 'I_sum' in f else np.zeros_like(shape)
            else:
                sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
                from peak_shapes import generative_target
                image=f['I']
                if image.shape!=bins.shape:raise ValueError('Input detector must match the released 512 x 512 geometry')
                _,_,profile=generative_target(image,bin_centers=True)
                if not np.allclose(profile.d_A,d):raise ValueError('Radial calibration mismatch')
                shape,raw=profile.shape_unit.to_numpy(),profile.I_sum.to_numpy()
        if shape.shape!=d.shape or raw.shape!=d.shape or not np.isfinite(np.r_[shape,raw]).all() or shape.min()<0 or shape.max()>1 or raw.min()<0:
            raise ValueError('Expected finite unit shape and nonnegative radial I_sum on the released grid')
        z,_=vae.encode(tensor(shape[None]),tensor((raw/max(raw.max(),1e-20))[None]))
    else:
        c=json.loads(args.condition.read_text(encoding='utf-8'))
        g,s=condition(c,mean,std)
        g,s=tensor(g[None]),tensor(s[None])
        name='reflect' if args.laz else 'dit'
        model=(ReflectionDiT() if args.laz else DiT()).to(device).eval()
        state=checkpoint(name)
        model.load_state_dict(state['model'])
        call=model
        if args.laz:
            grid,lines=features(np.loadtxt(args.laz,ndmin=2),d)
            grid,lines=tensor(grid[None])/255,tensor(lines[None])
            call=lambda z,t,g,s:model(z,t,g,s,grid,lines)
        noise=torch.randn((1,NT+1,NZ),generator=torch.Generator(device=device).manual_seed(args.seed),device=device)
        z=sample(call,g,s,state['mean'],state['std'],noise)
    decoded,prop,count=vae.decode(z)
    shape,raw,score,height=decoded[0].sigmoid().cpu().numpy()
    idx,ratios=apices(shape,score,height,float(count[0]))
    restored,perpix=restore(shape,idx,ratios,np.bincount(bins.ravel(),minlength=len(d)+1)[1:])
    coords=(z.flatten(1)-calibration['center'])@calibration['transform']
    readout=Readout(coords.shape[1]).to(device).eval()
    readout.load_state_dict(calibration['model'])
    extra=natural(readout(coords).cpu().numpy()*std+mean)[0]
    np.savez_compressed(args.out,cell_and_volume_all_latents=extra,latent_calibrated=coords[0].cpu().numpy(),d_A=d,shape=shape,shape_map=np.r_[0,shape][bins],raw_profile_prediction=raw,
                        restored_I=restored,relative_map=np.r_[0,perpix][bins],peak_count=len(idx),peak_d_A=d[idx],
                        peak_height_ratio=ratios,cell_and_volume=natural(prop.cpu().numpy()*std+mean)[0],latent=z[0].cpu().numpy())
if __name__=='__main__':main()
