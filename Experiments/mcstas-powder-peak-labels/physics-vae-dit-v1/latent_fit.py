"""Fit an invertible, aggregate-posterior whitening and a supervised physical subspace on train only."""
import argparse
import io
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.stats import spearmanr, wasserstein_distance
from powder import Bank,VAE,natural
from assess import property_metrics,to_numpy

class Readout(nn.Sequential):
    def __init__(self,width):
        super().__init__(nn.Linear(width,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.18),
                         nn.Linear(192,96),nn.SiLU(),nn.Dropout(.12),nn.Linear(96,7))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    out=Path(args.out).resolve()
    torch.manual_seed(6027)
    bank=Bank(args.data,'cuda')
    model=VAE().cuda().eval()
    model.load_state_dict(torch.load(io.BytesIO((out/'vae-best.pt').read_bytes()),weights_only=True)['model'])
    with torch.no_grad():
        encoded=[model.encode(x,y) for x,y in zip(bank.data['shape'].split(128),bank.data['raw'].split(128))]
        mu,lv=[torch.cat(items).flatten(1) for items in zip(*encoded)]
    tr,va,te=[bank.split[s] for s in ('train','validation','test')]
    x=mu[tr].double()
    center=x.mean(0)
    x=x-center
    cov=x.T@x/len(tr)+torch.diag(lv[tr].exp().double().mean(0))
    chol=torch.linalg.cholesky(cov+1e-6*torch.eye(len(center),device='cuda',dtype=torch.float64))
    white=torch.linalg.solve_triangular(chol,(mu.double()-center).T,upper=False).T
    # Rotate first seven axes into the span that predicts the standardized physical targets.
    a=white[tr]
    y=bank.data['phys'][tr].double()
    regression=torch.linalg.solve(a.T@a/len(a)+.03*torch.eye(a.shape[1],device='cuda',dtype=a.dtype),a.T@y/len(a))
    rotation,_=torch.linalg.qr(regression,mode='complete')
    transform=torch.linalg.solve_triangular(chol.T,rotation,upper=True)
    inverse=rotation.T@chol.T
    z=((mu.double()-center)@transform).float()
    identity_err=float(((z[te].double()@inverse+center)-mu[te]).abs().max())
    readout=Readout(z.shape[1]).cuda()
    opt=torch.optim.AdamW(readout.parameters(),lr=.0006,weight_decay=.01)
    best=float('inf')
    for epoch in range(1,51):
        readout.train()
        train=np.random.default_rng(907+epoch).permutation(tr)
        for start in range(0,len(train),256):
            idx=train[start:start+256]
            loss=F.smooth_l1_loss(readout(z[idx]),bank.data['phys'][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        readout.eval()
        with torch.no_grad():
            validation=float(F.smooth_l1_loss(readout(z[va]),bank.data['phys'][va]))
        if validation<best:
            best=validation
            state=dict(center=center.float(),transform=transform.float(),inverse=inverse.float(),model=readout.state_dict(),epoch=epoch,validation=best)
            torch.save(state,out/'coordinates-best.pt')
    snap=torch.load(io.BytesIO((out/'coordinates-best.pt').read_bytes()),weights_only=True)
    readout.load_state_dict(snap['model'])
    with torch.no_grad():
        output=natural(to_numpy(readout(z[te]))*bank.scale+bank.mean)
    truth=natural(to_numpy(bank.data['phys'][te])*bank.scale+bank.mean)
    rng=np.random.default_rng(2026)
    pairs=rng.integers(len(te),size=(12000,2));pairs=pairs[pairs[:,0]!=pairs[:,1]]
    dist=lambda t:np.linalg.norm(t[pairs[:,0]]-t[pairs[:,1]],axis=1)
    target=dist(to_numpy(bank.data['phys'][te]))
    coords=to_numpy(z[te]); torch.manual_seed(949)
    with torch.no_grad():
        post=mu[te]+torch.randn_like(mu[te])*(lv[te]*.5).exp()
        post=to_numpy((post.double()-center)@transform)
    directions=rng.normal(size=(coords.shape[1],64));directions/=np.linalg.norm(directions,axis=0)
    proj=post@directions
    normal=rng.normal(size=proj.shape)
    sw=lambda v:float(np.mean([wasserstein_distance(v[:,i],normal[:,i]) for i in range(v.shape[1])]))
    result=dict(best_epoch=snap['epoch'],validation=snap['validation'],roundtrip_max_abs=identity_err,
                full_spearman=float(spearmanr(dist(coords),target).statistic),
                physics_subspace_spearman=float(spearmanr(dist(coords[:,:7]),target).statistic),
                full_readout=property_metrics(output,truth),sliced_wasserstein=sw(proj),gaussian_sampling_floor=sw(rng.normal(size=proj.shape)))
    (out/'results/coordinates.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result))
if __name__=='__main__':main()
