"""Trajectory-regularized 2D VAE. Samples from a strain sequence always stay in one split."""
import argparse
import io
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import DetectorBasis,MapVAE,Z
from train import metric_loss,gaussian_loss

def load(path):
    return torch.load(io.BytesIO(path.read_bytes()),weights_only=True,map_location='cuda')

def read_series(root,split,geometry,data):
    with np.load(geometry) as g:
        permitted=set(g['keys'][g['split']==split])
    with np.load(root/(split+'-series.npz')) as x:
        meta=json.loads(str(x['metadata']))
        keys=[m['key'] for m in meta]
        if len(set(keys))!=len(keys) or not set(keys).issubset(permitted):
            raise ValueError(f'Group leakage or duplicate series in {split}')
        labels=torch.tensor(x['labels'],device='cuda')
    with np.load(data/'shape-bank.npz') as z:
        bins=torch.tensor(z['pixel_bin'].astype('int64'),device='cuda')
    return labels,bins,meta

def build_cache(out,split,geometry,data):
    labels,bins,meta=read_series(out,split,geometry,data)
    basis=DetectorBasis.load(out/'basis.npz','cuda')
    coeff=[]
    for group in labels.split(12):
        maps=group.flatten(0,1)[:,bins].unsqueeze(1)
        coeff.append(basis.analyze(maps).reshape(len(group),5,-1))
    return torch.cat(coeff),labels.amax(-1)>0

def train(opt):
    out=opt.out.resolve()
    torch.manual_seed(4070)
    print(torch.cuda.get_device_name(),flush=True)
    records=load(out/'coeff.pt')
    with np.load(opt.geometry) as f:
        split=f['split']
        physical=torch.tensor(f['physical'],device='cuda')
    ckpt=load(out/'metric.pt')
    mean,sd=ckpt['mean'],ckpt['sd']
    model=MapVAE().cuda()
    model.load_state_dict(ckpt['model'])
    series={}
    for part in ('train','validation'):
        c,live=build_cache(out,part,opt.geometry,opt.data)
        series[part]=((c-mean)/sd,live)
    x=(records['coeff']-mean)/sd
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00022,weight_decay=.01)
    best=float('inf')
    for ep in range(1,opt.epochs+1):
        history={'epoch':ep}
        for part in ('train','validation'):
            training=part=='train'
            model.train(training)
            rng=np.random.default_rng(9001+ep if training else 662)
            ids=np.flatnonzero(split==part)
            if training:rng.shuffle(ids)
            gen=torch.Generator(device='cuda').manual_seed(9201+ep if training else 1251)
            seq,active=series[part]
            batches=np.array_split(ids,(len(ids)+255)//256)
            order=np.array_split(rng.permutation(len(seq)),len(batches))
            total=torch.zeros(6,device='cuda')
            with torch.set_grad_enabled(training):
                for idx,series_ids in zip(batches,order):
                    # Only the map is seen by the encoder. Cell parameters enter the pair loss.
                    original=x[idx]
                    paths=seq[series_ids]
                    joined=torch.cat([original,paths.flatten(0,1)])
                    mu,lv=model.posterior(joined)
                    z=mu+torch.randn(mu.shape,device='cuda',generator=gen)*(lv*.5).exp()
                    output=model.coefficients(z if training else mu)
                    rec=(((output-joined)*sd).square().sum(1)/512**2).mean()
                    kl=.5*(mu.square()+lv.exp()-1-lv).mean()
                    stress=metric_loss(mu[:len(idx)],physical[idx],records['active'][idx])
                    dirs=F.normalize(torch.randn(Z,48,device='cuda',generator=gen),dim=0)
                    sw=gaussian_loss(z,dirs)
                    # Explicit curvature constraint on ordered, within-composition trajectories.
                    codes=mu[len(idx):].reshape(len(paths),5,Z)
                    live=active[series_ids].all(1)
                    t=mu.new_tensor([.25,.5,.75])[None,:,None]
                    line=codes[:,:1]*(1-t)+codes[:,-1:]*t
                    residual=codes[:,1:-1]-line
                    path_err=(residual.square().mean((1,2))*live).sum()/live.sum().clamp_min(1)
                    loss=100*rec+.003*kl+.15*sw+.08*stress+.025*path_err
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),3)
                        optimizer.step()
                    total+=torch.stack([loss,rec,kl,stress,sw,path_err]).detach()
            history[part]=(total/len(batches)).tolist()
        score=history['validation'][0]
        if not np.isfinite(score):raise ValueError(history)
        if score<best:
            best=score
            tmp=out/'path.part'
            torch.save(dict(epoch=ep,mean=mean,sd=sd,model=model.state_dict()),tmp)
            os.replace(tmp,out/'path.pt')
        with (out/'path-history.jsonl').open('w' if ep==1 else 'a') as f:
            f.write(json.dumps(history)+'\n')
        if ep==1 or ep%10==0:print(history,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('data','geometry','out'):p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--epochs',type=int,default=40)
    train(p.parse_args())
