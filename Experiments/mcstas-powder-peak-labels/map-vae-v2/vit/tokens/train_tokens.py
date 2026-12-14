"""Matched warm-start trials, with and without gradients from a lattice head."""
import argparse
import time
import json
import math
import numpy as np
import torch
from torch.nn import functional as F
from cell_tokens import VIT,RUN,PROJECT,dataset,restore,posterior,gaussian_loss,TokenHead,descriptors

MODES=['control','parallel','serial','strong']


def train(data,name,epochs=4):
    torch.manual_seed(6304)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    RUN.mkdir(exist_ok=True,parents=True)
    geometry=PROJECT/'geometry.npz'
    keys,split,phys,images=dataset(data,geometry)
    tr,va=[np.flatnonzero(split==k) for k in ('train','validation')]
    assert (len(tr),len(va))==(15955,2014)
    q=descriptors(geometry)
    mean,sd=q[tr].mean(0),q[tr].std(0).clip(.01)
    target=torch.tensor((q-mean)/sd,device='cuda',dtype=torch.float32)
    vae,c=restore(VIT/'run/reference.pt','cuda')
    names=['parallel','serial'] if name=='control' else [('parallel' if name=='strong' else name)]
    weight=.02 if name=='strong' else .002
    heads={}
    for mode in names:
        torch.manual_seed(1812)
        h=TokenHead(mode=='serial').cuda()
        h.mean.copy_(torch.as_tensor(mean))
        h.scale.copy_(torch.as_tensor(sd))
        heads[mode]=h
    groups=[{'params': vae.parameters()}]+[{'params':h.parameters()} for h in heads.values()]
    opt=torch.optim.AdamW(groups,lr=.0001,weight_decay=.01,foreach=True)
    print(torch.cuda.get_device_name(),torch.__version__,name,len(tr),len(va),flush=True)
    batch=32
    iters=math.ceil(len(tr)/batch)
    steps=epochs*iters
    for epoch in range(1,epochs+1):
        tic=time.perf_counter()
        vae.train()
        ids=np.random.default_rng(998+epoch).permutation(tr)
        rng=torch.Generator(device='cuda').manual_seed(765+epoch)
        sums=torch.zeros(3+len(names)+1,device='cuda')
        for i,j in enumerate(range(0,len(ids),batch)):
            step=(epoch-1)*iters+i+1
            scale=min(1.,step/100)*(.15+.85*math.cos(.5*math.pi*step/steps)**2)
            for k,group in enumerate(opt.param_groups):group['lr']=scale*(.0001 if k==0 else .0009)
            ix=ids[j:j+batch]
            x=images(ix)
            active=x.amax((1,2,3))>0
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                mu,lv=posterior(vae,x)
                z=mu+torch.randn(mu.shape,device='cuda',generator=rng)*(.5*lv).exp()
                y=vae.decode(z).float()
            rec=(x-y).square().mean()
            kl=.5*(mu.square()+lv.exp()-1-lv).mean()
            proj=F.normalize(torch.randn(4096,32,device='cuda',generator=rng),dim=0)
            sw=gaussian_loss(z.flatten(1),proj)
            read=mu.detach() if name=='control' else mu
            aux=[(((h(read)-target[ix])**2).mean(1)*active).sum()/active.sum().clamp_min(1) for h in heads.values()]
            loss=rec+.00018*kl+.0003*sw+weight*sum(aux)
            loss.backward()
            for group in opt.param_groups:
                torch.nn.utils.clip_grad_norm_(group['params'],1.)
            opt.step()
            sums+=torch.stack([rec,kl,sw,*aux,loss]).detach()*len(x)
            if epoch==1 and i==5:print('step 6',sums.tolist(),flush=True)
        vae.eval()
        with torch.no_grad():
            errors=[];valid=[]
            for j in range(0,len(va),batch):
                ix=va[j:j+batch]
                x=images(ix)
                mu,_=posterior(vae,x)
                y=vae.decode(mu).clamp(0,1)
                active=x.amax((1,2,3))>0
                errors.append((x-y).square().mean((1,2,3)))
                valid.append(torch.stack([(h(mu)-target[ix]).square().mean(1) for h in heads.values()],1)[active])
            val_mse=float(torch.cat(errors).mean())
            val_tok=torch.cat(valid).mean(0).tolist()
        assert np.isfinite(val_tok+[val_mse]).all()
        row=dict(name=name,epoch=epoch,train=(sums/len(tr)).tolist(),val_mse=val_mse,
                 val_tokens=dict(zip(names,val_tok)),seconds=round(time.perf_counter()-tic,2))
        with (RUN/(name+'.jsonl')).open('w' if epoch==1 else 'a') as f:f.write(json.dumps(row)+'\n')
        print(row,flush=True)
        # Compare the same, pre-specified number of optimizer steps in all arms.
        snap=dict(**row,cfg=c['cfg'],model=vae.state_dict(),**{k:h.state_dict() for k,h in heads.items()})
        tmp=RUN/(name+'.part')
        torch.save(snap,tmp)
        tmp.replace(RUN/(name+'.pt'))


if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('name',choices=MODES)
    a=p.parse_args()
    train(a.data,a.name)
