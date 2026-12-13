"""Measure compression, posterior sampling and multivariate Gaussian departures on held-out images."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import native_quality,aggregate
from model import DetectorBasis,MapVAE,Z
from trajectory import load
from train import dataset

def distribution(x):
    means=x.mean(0)
    cov=np.cov(x,rowvar=False)
    eigen=np.maximum(np.linalg.eigvalsh(cov),0.)
    rank=(eigen.sum()**2)/(eigen@eigen)
    radii=np.linalg.norm(x,axis=1)
    return dict(mean_rms=float(np.mean(means**2)**.5),covariance_error=float(np.linalg.norm(cov-np.eye(Z))/np.sqrt(Z)),
                effective_rank=float(rank),norm_q05_q50_q95=np.quantile(radii,[.05,.5,.95]).tolist())

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    for arg in ('data','geometry','out'):parser.add_argument('--'+arg,type=Path,required=True)
    opt=parser.parse_args()
    out=opt.out.resolve()
    keys,split,q,images=dataset(opt.data,opt.geometry)
    te=np.flatnonzero(split=='test')
    basis=DetectorBasis.load(out/'basis.npz','cuda')
    summary={};scores={}
    for mode in ('linear_basis','plain','metric','path','split'):
        state=load(out/(('plain' if mode=='linear_basis' else mode)+'.pt'))
        vae=MapVAE(state.get('cell_dims',0)).cuda().eval()
        vae.load_state_dict(state['model'])
        mean,sd=state['mean'],state['sd']
        gen=torch.Generator(device='cuda').manual_seed(1512)
        stats=[];codes=[];masks=[]
        for i in range(0,len(te),12):
            x=images(te[i:i+12])
            live=x.amax((1,2,3))>0
            masks.append(live.cpu().numpy())
            if mode=='linear_basis':
                c=basis.analyze(x)
                c[:,Z:]=mean[None,Z:]
                prediction=basis.synthesize(c).clamp(0,1)
            else:
                mu,lv=vae.encode_image(x,basis,mean,sd)
                z=mu+torch.exp(.5*lv)*torch.randn(mu.shape,device='cuda',generator=gen)
                codes.append(z.cpu().numpy())
                prediction=vae.decode_image(z,basis,mean,sd)
            stats.append(native_quality(prediction,x).cpu().numpy())
        active=np.concatenate(masks)
        scores[mode]=np.concatenate(stats)
        result={'all':aggregate(scores[mode]),'nonempty':aggregate(scores[mode][active])}
        if codes:
            z=np.concatenate(codes)[active]
            result['posterior_nonempty']=distribution(z)
            result['reference_nonempty']=distribution(np.random.default_rng(349).normal(size=z.shape))
        summary[mode]=result
        print(mode,result['all'],flush=True)
    np.savez_compressed(out/'sampling-scores.npz',keys=keys[te],active=active,**scores)
    (out/'sampling.json').write_text(json.dumps(summary,indent=2,allow_nan=False))

if __name__=='__main__':main()
