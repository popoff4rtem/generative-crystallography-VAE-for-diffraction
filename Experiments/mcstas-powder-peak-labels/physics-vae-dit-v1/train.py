import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from powder import Bank,VAE,DiT,schedule

def vae_loss(model,b,train,beta):
    raw=b['raw']
    if train: raw=raw*(torch.rand(len(raw),1,device=raw.device)>.12)
    mu,lv=model.encode(b['shape'],raw)
    z=mu+torch.randn_like(mu)*(lv/2).exp() if train else mu
    (shape,profile,score,ratio),phys,count=unpack(model,z)
    shape=shape.sigmoid()
    rec=((shape-b['shape']).square()*(1+5*b['shape'])).mean()
    prof=((profile.sigmoid()-b['raw']).square()*(1+8*b['raw'])).mean()
    peak=F.binary_cross_entropy_with_logits(score,b['peak'],pos_weight=score.new_tensor(20))
    height=((ratio.sigmoid()-b['height']).square()*b['peak']).sum()/b['peak'].sum().clamp_min(1)
    n=F.smooth_l1_loss(count,torch.log1p(b['count']))
    inverse=F.smooth_l1_loss(phys,b['phys'])
    kl=.5*(mu.square()+lv.exp()-1-lv).mean()
    return 3*rec+prof+.20*peak+.5*height+.13*n+.14*inverse+beta*kl

def unpack(model,z):
    scores,phys,count=model.decode(z)
    return scores.unbind(1),phys,count

def save(path,data):
    temp=path.with_suffix('.tmp')
    torch.save(data,temp)
    os.replace(temp,path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--stage',choices=['vae','dit'],required=True)
    p.add_argument('--epochs',type=int,required=True)
    p.add_argument('--batch',type=int,default=128)
    args=p.parse_args()
    torch.manual_seed(4070)
    torch.set_float32_matmul_precision('high')
    assert torch.cuda.is_available()
    print('GPU:',torch.cuda.get_device_name(),flush=True)
    out=Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    bank=Bank(args.data,'cuda')
    vae=VAE().cuda()
    stage=args.stage
    if stage=='dit':
        vae.load_state_dict(torch.load(out/'vae-best.pt',weights_only=True)['model'])
        vae.eval()
        with torch.no_grad():
            lat=torch.cat([vae.encode(bank.data['shape'][i:i+128],bank.data['raw'][i:i+128])[0] for i in range(0,len(bank.rows),128)])
            tr=lat[bank.split['train']]
            avg,std=tr.mean(0),tr.std(0).clamp_min(.05)
            lat=(lat-avg)/std
        model=DiT().cuda()
    else:model=vae
    opt=torch.optim.AdamW(model.parameters(),lr=.0008 if stage=='vae' else .00045,weight_decay=.005)
    best=float('inf')
    start=1
    last=out/(stage+'-last.pt')
    if last.exists():
        snap=torch.load(last,weights_only=True)
        model.load_state_dict(snap['model'])
        opt.load_state_dict(snap['optimizer'])
        start,best=snap['epoch']+1,snap['best']
        torch.cuda.set_rng_state(snap['rng'].cpu())
    for epoch in range(start,args.epochs+1):
        tic=time.perf_counter()
        values=[]
        for training in (True,False):
            model.train(training)
            ids=bank.split['train' if training else 'validation'].copy()
            if training:np.random.default_rng(882+epoch).shuffle(ids)
            total=0.
            generator=torch.Generator(device='cuda').manual_seed(1071) if not training else None
            with torch.set_grad_enabled(training):
                for i in range(0,len(ids),args.batch):
                    idx=ids[i:i+args.batch]
                    if stage=='vae':
                        loss=vae_loss(model,bank.batch(idx),training,.0015*(min(epoch/8,1) if training else 1))
                    else:
                        x=lat[idx]
                        t=torch.rand(len(x),device='cuda',generator=generator)*.998+.001
                        n=torch.randn(x.shape,device='cuda',generator=generator)
                        a,b=schedule(t)
                        v=model(a*x+b*n,t,bank.data['global'][idx],bank.data['sites'][idx])
                        loss=F.mse_loss(v,a*n-b*x)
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
        record=dict(stage=stage,epoch=epoch,train=values[0],validation=values[1],seconds=round(time.perf_counter()-tic,2))
        with (out/(stage+'-history.jsonl')).open('a') as f:f.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
        state={'model':model.state_dict(),'epoch':epoch,'best':best}
        if stage=='dit':state.update(mean=avg,std=std)
        if improved:save(out/(stage+'-best.pt'),state)
        save(last,dict(state,optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state()))
if __name__=='__main__':main()
