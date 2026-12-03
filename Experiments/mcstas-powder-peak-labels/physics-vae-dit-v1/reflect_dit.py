"""Cross-attend to cell, atom sites and untransported reflections; align sticks in d."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from powder import Bank,VAE,DiT,PATCH,NT,NB,schedule
from train import save

class ReflectionDiT(DiT):
    def __init__(self,w=96):
        super().__init__(w)
        self.grid=nn.Sequential(nn.Conv1d(1,24,17,1,8),nn.GELU(),
                                nn.Conv1d(24,w,3*PATCH,PATCH,PATCH))
        self.line=nn.Sequential(nn.Linear(5,w),nn.SiLU(),nn.Linear(w,w))
    def forward(self,z,t,g,s,grid,lines):
        freq=torch.exp(torch.linspace(0,6,16,device=z.device))
        a=t[:,None]*freq
        time=self.time(torch.cat([a.sin(),a.cos()],-1))
        glob=self.glob(g)
        patch=self.grid(F.pad(grid[:,None],(0,NT*PATCH-NB))).transpose(1,2)
        h=self.x(z)+self.pos+time[:,None]+glob[:,None]+F.pad(patch,(0,0,1,0))
        mem=torch.cat([glob[:,None],self.atom(s[:,:,0].long())+self.site(s[:,:,1:]),self.line(lines)],1)
        mask=torch.cat([F.pad(s[:,:,0]==0,(1,0),value=False),lines[:,:,0]==0],1)
        for layer in self.blocks:h=layer(h,mem,memory_key_padding_mask=mask)
        return self.output(h)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--sticks',required=True)
    p.add_argument('--epochs',default=60,type=int)
    args=p.parse_args()
    out=Path(args.out)
    torch.manual_seed(4070)
    torch.set_float32_matmul_precision('high')
    bank=Bank(args.data,'cuda')
    with np.load(args.sticks) as f:
        assert np.array_equal(f['keys'],bank.keys)
        grid=torch.as_tensor(f['grid'],device='cuda').float()/255
        lines=torch.as_tensor(f['tokens'],device='cuda')
    vae=VAE().cuda().eval()
    vae.load_state_dict(torch.load(out/'vae-best.pt',weights_only=True)['model'])
    first=torch.load(out/'dit-best.pt',weights_only=True)
    avg,std=first['mean'],first['std']
    with torch.no_grad():
        encoded=torch.cat([vae.encode(x,y)[0] for x,y in zip(bank.data['shape'].split(128),bank.data['raw'].split(128))])
        lat=(encoded-avg)/std
    model=ReflectionDiT().cuda()
    model.load_state_dict(first['model'],strict=False)
    opt=torch.optim.AdamW(model.parameters(),lr=.00035)
    start,best=1,float('inf')
    latest=out/'reflect-last.pt'
    if latest.exists():
        snap=torch.load(latest,weights_only=True)
        model.load_state_dict(snap['model'])
        opt.load_state_dict(snap['optimizer'])
        start,best=snap['epoch']+1,snap['best']
        torch.cuda.set_rng_state(snap['rng'].cpu())
    for epoch in range(start,args.epochs+1):
        tic=time.perf_counter()
        values=[]
        for training in [True,False]:
            model.train(training)
            ids=bank.split['train' if training else 'validation'].copy()
            if training:np.random.default_rng(1082+epoch).shuffle(ids)
            total=0.
            gen=None if training else torch.Generator(device='cuda').manual_seed(1071)
            with torch.set_grad_enabled(training):
                for i in range(0,len(ids),128):
                    idx=ids[i:i+128]
                    x=lat[idx]
                    t=torch.rand(len(x),device='cuda',generator=gen)*.998+.001
                    eps=torch.randn(x.shape,device='cuda',generator=gen)
                    a,b=schedule(t)
                    pred=model(a*x+b*eps,t,bank.data['global'][idx],bank.data['sites'][idx],grid[idx],lines[idx])
                    loss=F.mse_loss(pred,a*eps-b*x)
                    if training:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),2)
                        opt.step()
                    total+=loss.detach()*len(idx)
            values.append(float(total/len(ids)))
        if not all(np.isfinite(values)):raise RuntimeError('Non-finite objective')
        improved=values[1]<best
        best=min(values[1],best)
        record=dict(stage='reflect',epoch=epoch,train=values[0],validation=values[1],seconds=round(time.perf_counter()-tic,2))
        with (out/'reflect-history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
        state=dict(model=model.state_dict(),epoch=epoch,best=best,mean=avg,std=std)
        if improved:save(out/'reflect-best.pt',state)
        save(latest,dict(state,optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state()))
if __name__=='__main__':main()
