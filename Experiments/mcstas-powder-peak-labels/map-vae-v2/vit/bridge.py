"""Learn an endpoint-preserving nonlinear trajectory, with the entire ViT VAE frozen."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from fit import HERE,PROJECT,load_paths,posterior,restore

OUT=HERE/'run'


class Block(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.layer=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(width,width,3,padding=1))

    def forward(self,x):
        return x+.25*self.layer(x)


class Bridge(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        self.register_buffer('mean',torch.zeros(1,4,1,1))
        self.register_buffer('std',torch.ones(1,4,1,1))
        v=torch.linspace(-1,1,32)
        self.register_buffer('coords',torch.stack(torch.meshgrid(v,v,indexing='ij'))[None])
        self.flow=nn.Sequential(nn.Conv2d(11,width,3,padding=1),nn.SiLU(),
                                *[Block(width) for i in range(5)],nn.Conv2d(width,4,3,padding=1))
        nn.init.zeros_(self.flow[-1].weight)
        nn.init.zeros_(self.flow[-1].bias)

    def forward(self,u,v,t):
        x=torch.cat([(u-self.mean)/self.std,(v-self.mean)/self.std,
                     t.expand(-1,1,32,32),self.coords.expand(len(u),-1,-1,-1)],1)
        return (1-t)*u+t*v+4*t*(1-t)*self.flow(x).float()*self.std


def load_bridge(file,device):
    c=torch.load(file,map_location='cpu',weights_only=True)
    b=Bridge()
    b.load_state_dict(c['model'])
    return b.to(device).eval()


@torch.no_grad()
def cache(model,group,bins):
    z=[]
    for batch in load_paths(PROJECT,PROJECT/'geometry.npz',group,bins).split(6):
        x=batch[:,:,bins].flatten(0,1).unsqueeze(1)
        z.append(posterior(model,x)[0].view(len(batch),5,4,32,32))
    return torch.cat(z)


def loss(model,series,j):
    n=len(series)
    r=torch.arange(n,device=series.device)
    t=j.float().view(-1,1,1,1)*.25
    estimate=model(series[:,0],series[:,4],t)
    return ((estimate-series[r,j])/model.std).square().mean()


def train(name,steps):
    torch.manual_seed(5507)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    with np.load(PROJECT/'run/codec/shape-bank.npz') as data:
        bins=torch.as_tensor(data['pixel_bin'].astype('int64'),device='cuda')
    vae,c=restore(OUT/(name+'.pt'),'cuda')
    vae.eval().requires_grad_(False)
    tr=cache(vae,'train',bins)
    va=cache(vae,'validation',bins)
    b=Bridge().cuda().to(memory_format=torch.channels_last)
    b.mean.copy_(tr.mean((0,1,3,4)).view(1,4,1,1))
    b.std.copy_(tr.std((0,1,3,4)).view(1,4,1,1).clamp_min(.01))
    opt=torch.optim.AdamW(b.parameters(),lr=.0007,weight_decay=.005)
    rng=torch.Generator(device='cuda').manual_seed(887)
    print(name,len(tr),len(va),'paths, parameters',sum(p.numel() for p in b.parameters()),flush=True)
    best=float('inf')
    hist=[]
    for i in range(steps+1):
        if i%100==0 or i==steps:
            b.eval()
            with torch.no_grad():
                error=float(torch.stack([loss(b,va,torch.full((len(va),),k,device='cuda')) for k in (1,2,3)]).mean())
            assert np.isfinite(error)
            hist.append(dict(step=i,val=error))
            if error<best:
                best=error
                torch.save(dict(source=name,epoch=c['epoch'],step=i,val=error,model=b.state_dict()),
                           OUT/(name+'-bridge.pt'))
            print(name,i,'val',round(error,6),flush=True)
            b.train()
        if i==steps:break
        opt.param_groups[0]['lr']=.00075*(.05+.95*math.cos(.5*math.pi*i/steps)**2)*min(1,(i+1)/100)
        idx=torch.randint(len(tr),(48,),device='cuda',generator=rng)
        j=torch.randint(1,4,(48,),device='cuda',generator=rng)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            l=loss(b,tr[idx],j)
        l.backward()
        torch.nn.utils.clip_grad_norm_(b.parameters(),1.)
        opt.step()
    (OUT/(name+'-bridge.json')).write_text(json.dumps(hist,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('name')
    a=p.parse_args()
    train(a.name,a.steps)
