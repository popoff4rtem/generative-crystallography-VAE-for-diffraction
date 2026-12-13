"""Reconstruct a normalized detector map or decode a path between two observed maps."""
import argparse
import io
from pathlib import Path
import numpy as np
import torch
from model import DetectorBasis,MapVAE
from motion import action,registration,latent_path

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
    parser.add_argument('--model',choices=['plain','metric','path','split'],default='plain')
    parser.add_argument('--registered',action='store_true',help='Use nonlinear detector registration between the two encoded endpoint maps')
    parser.add_argument('--strain',type=float,nargs='+',help='Signed relative length changes from a single observed map in [-0.06, 0.06]')
    parser.add_argument('--axis',choices=['isotropic','a-only'],default='isotropic')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    opt=parser.parse_args()
    if opt.registered and not opt.end:
        parser.error('--registered requires two endpoint maps')
    if opt.strain and opt.end:
        parser.error('Choose either a single input with --strain or a second image with --end')
    basis=DetectorBasis.load(opt.run/'basis.npz',opt.device)
    checkpoint=torch.load(io.BytesIO((opt.run/(opt.model+'.pt')).read_bytes()),map_location=opt.device,weights_only=True)
    vae=MapVAE(checkpoint.get('cell_dims',0)).to(opt.device).eval();vae.load_state_dict(checkpoint['model'])
    mean,sd=checkpoint['mean'],checkpoint['sd']
    mu=vae.encode_image(read_map(opt.input,opt.device),basis,mean,sd)[0]
    fraction=torch.zeros(1,device=opt.device)
    if opt.strain:
        fitted=torch.load(opt.run/'operators.pt',map_location=opt.device,weights_only=True)
        weight=fitted['weights'][opt.model]
        multiplier=1. if opt.axis=='isotropic' else fitted['fractions'][opt.model]
        if any(not -.06<=step<=.06 for step in opt.strain):
            parser.error('The fitted range of fractional length changes is [-0.06, 0.06]')
        mu=torch.cat([action(mu,step*multiplier,weight) for step in opt.strain])
        fraction=torch.tensor(opt.strain,device=opt.device)
    if opt.end:
        if opt.frames<2:parser.error('An interpolation uses at least two frames')
        end=vae.encode_image(read_map(opt.end,opt.device),basis,mean,sd)[0]
        fraction=torch.linspace(0,1,opt.frames,device=opt.device)
        if opt.registered:
            left=vae.decode_image(mu,basis,mean,sd)
            right=vae.decode_image(end,basis,mean,sd)
            ratio,_=registration(left,right)
            mu=torch.cat([latent_path(vae,basis,mean,sd,mu,end,t,ratio) for t in fraction.tolist()])
        else:
            mu=mu*(1-fraction[:,None])+end*fraction[:,None]
    pred=vae.decode_image(mu,basis,mean,sd)
    np.savez_compressed(opt.output,maps=pred[:,0].cpu().numpy(),latent=mu.cpu().numpy(),fraction=fraction.cpu().numpy())
if __name__=='__main__':main()
