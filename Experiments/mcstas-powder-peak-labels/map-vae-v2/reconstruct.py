"""Reconstruct a normalized detector map or decode a path between two observed maps."""
import argparse
import io
from pathlib import Path
import numpy as np
import torch
from model import DetectorBasis,MapVAE

def read_map(path,device):
    with np.load(path) as f:
        image=f['shape_map']
    if image.shape!=(512,512) or not np.isfinite(image).all() or image.min()<0 or image.max()>1:
        raise ValueError('Expected normalized 512 x 512 peak-shape map')
    return torch.tensor(image,dtype=torch.float32,device=device)[None,None]

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('input',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--end',type=Path);parser.add_argument('--frames',type=int,default=9)
    parser.add_argument('--model',choices=['plain','metric'],default='metric')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    opt=parser.parse_args()
    basis=DetectorBasis.load(opt.run/'basis.npz',opt.device)
    checkpoint=torch.load(io.BytesIO((opt.run/(opt.model+'.pt')).read_bytes()),map_location=opt.device,weights_only=True)
    vae=MapVAE().to(opt.device).eval();vae.load_state_dict(checkpoint['model'])
    mean,sd=checkpoint['mean'],checkpoint['sd']
    mu=vae.encode_image(read_map(opt.input,opt.device),basis,mean,sd)[0]
    fraction=torch.zeros(1,device=opt.device)
    if opt.end:
        if opt.frames<2:parser.error('An interpolation uses at least two frames')
        end=vae.encode_image(read_map(opt.end,opt.device),basis,mean,sd)[0]
        fraction=torch.linspace(0,1,opt.frames,device=opt.device)
        mu=mu*(1-fraction[:,None])+end*fraction[:,None]
    pred=vae.decode_image(mu,basis,mean,sd)
    np.savez_compressed(opt.output,maps=pred[:,0].cpu().numpy(),latent=mu.cpu().numpy(),fraction=fraction.cpu().numpy())
if __name__=='__main__':main()
