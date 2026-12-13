"""Decode one normalized detector map or the latent line between two detector maps."""
import argparse
from pathlib import Path
import numpy as np
import torch
from sweep import HERE, PARENT, DetectorBasis, load_model, line
from reconstruct import read_map


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--checkpoint',type=Path,default=HERE/'results/plain-320-s4070.pt')
    p.add_argument('--basis',type=Path,default=PARENT/'run/basis.npz')
    p.add_argument('--end',type=Path)
    p.add_argument('--frames',type=int,default=5)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    model,mean,sd=load_model(a.checkpoint,a.device)
    args=DetectorBasis.load(a.basis,a.device),mean,sd
    x=read_map(a.input,a.device)
    t=x.new_zeros(1)
    if a.end is not None:
        if a.frames<2:p.error('Need at least two frames')
        x=torch.cat([x,read_map(a.end,a.device)])
        t=torch.linspace(0,1,a.frames,device=a.device)
    z=model.encode_image(x,*args)[0]
    if a.end is not None:
        z=line(z[None],t[None,:,None])[0]
    maps=torch.cat([model.decode_image(block,*args) for block in z.split(16)])[:,0]
    np.savez_compressed(a.output,latent=z.cpu().numpy(),maps=maps.cpu().numpy(),fraction=t.cpu().numpy())


if __name__=='__main__':
    main()
