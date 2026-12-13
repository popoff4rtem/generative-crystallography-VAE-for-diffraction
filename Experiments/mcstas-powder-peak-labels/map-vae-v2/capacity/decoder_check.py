"""Compare the decoder's change to the correction needed beyond endpoint blending."""
import numpy as np
import torch
from sweep import DetectorBasis, line, load_model, STEPS
from summarize import ROOT, HERE, OUT, MODELS, references, table


@torch.inference_mode()
def measure():
    torch.set_num_threads(5)
    labels, _, axes, active=references('fresh')
    with np.load(ROOT/'run/codec/shape-bank.npz') as data:
        bins=torch.from_numpy(data['pixel_bin'].astype('int64'))
    basis=DetectorBasis.load(ROOT/'run/basis.npz','cpu')
    # CPU forward passes through the same full 2D analysis filters as used for CUDA inference.
    images=torch.from_numpy(labels).flatten(0,1)
    coeff=torch.cat([basis.analyze(x[:,bins].unsqueeze(1)) for x in images.split(32)]).reshape(len(labels),5,-1)
    rows=[]
    t=torch.tensor(STEPS)[None,:,None]
    for name in MODELS:
        vae,mean,sd=load_model(OUT/(name+'.pt'))
        z=vae.posterior((coeff[:,[0,4]].flatten(0,1)-mean)/sd)[0].view(len(coeff),2,-1)
        ends=vae.coefficients(z)*sd+mean
        chord=line(ends,t)
        decoded=vae.coefficients(line(z,t))*sd+mean
        delta=decoded-chord
        needed=coeff[:,1:4]-chord
        for axis in ['isotropic','a-only']:
            take=active & (axes==axis)
            u,v=delta[take].double().flatten(),needed[take].double().flatten()
            rows.append(dict(model=name,axis=axis,series=int(take.sum()),
                             relative_correction=float(u.norm()/v.norm()),
                             cosine=float((u@v)/(u.norm()*v.norm())),
                             mse_reduction_fraction=float(1-(u-v).square().sum()/v.square().sum())))
    table(HERE/'decoder.csv',rows)
    for r in rows:
        if r['axis']=='isotropic' and r['model'] in ('plain-320-s4070','plain-640-s4070','motion-320-s4070','strong5-320-s4070'):
            print(r)


if __name__=='__main__':
    measure()
