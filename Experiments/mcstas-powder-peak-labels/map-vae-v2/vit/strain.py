"""Separate learned action on one frozen spatial code, given a signed strain and axis choice."""
import argparse
import json
import math
import numpy as np
import torch
from torch import nn
from fit import HERE, PROJECT, restore, posterior
from bridge import Block,cache,OUT
from motion import scale_detector


class Action(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        self.register_buffer('mean',torch.zeros(1,4,1,1))
        self.register_buffer('std',torch.ones(1,4,1,1))
        v=torch.linspace(-1,1,32)
        self.register_buffer('coords',torch.stack(torch.meshgrid(v,v,indexing='ij'))[None])
        self.flow=nn.Sequential(nn.Conv2d(8,width,3,padding=1),nn.SiLU(),
                                *[Block(width) for i in range(5)],nn.Conv2d(width,4,3,padding=1))
        nn.init.zeros_(self.flow[-1].weight)
        nn.init.zeros_(self.flow[-1].bias)

    def forward(self,u,strain,a_only):
        t=strain.view(-1,1,1,1)/.04
        x=torch.cat([(u-self.mean)/self.std,t.expand(-1,1,32,32),
                     a_only.view(-1,1,1,1).expand(-1,1,32,32),self.coords.expand(len(u),-1,-1,-1)],1)
        return u+t*self.flow(x).float()*self.std


def load_action(path,device):
    c=torch.load(path,map_location='cpu',weights_only=True)
    b=Action()
    b.load_state_dict(c['model'])
    return b.to(device).eval()


def move(model,u,amount,axis,action):
    if action=='static':return u
    if action=='transport':
        # Isotropic geometrical control. No single global scale is implied for an a-only change.
        x=model.decode(u).clamp(0,1)
        return u+posterior(model,scale_detector(x,1+amount))[0]-posterior(model,x)[0]
    return action(u,amount,axis)


def data(vae,group,bins):
    z=cache(vae,group,bins)
    with np.load(PROJECT/'run'/(group+'-series.npz')) as x:
        active=(x['labels'].max(-1)>0).all(1)
        meta=json.loads(str(x['metadata']))
    span=z.new_tensor([r['span'] for r,ok in zip(meta,active) if ok])
    axis=z.new_tensor([r['axis']=='a-only' for r,ok in zip(meta,active) if ok])
    assert len(z)==len(axis)
    return z,span,axis


def loss(b,data,idx,k):
    z,span,axis=data
    amount=(k.float()-2)*.5*span[idx]
    estimate=b(z[idx,2],amount,axis[idx])
    return ((estimate-z[idx,k])/b.std).square().mean()


def train(name,model,bins,steps):
    torch.manual_seed(7553)
    tr=data(model,'train',bins)
    va=data(model,'validation',bins)
    b=Action().cuda().to(memory_format=torch.channels_last)
    b.mean.copy_(tr[0].mean((0,1,3,4)).view(1,4,1,1))
    b.std.copy_(tr[0].std((0,1,3,4)).view(1,4,1,1).clamp_min(.01))
    opt=torch.optim.AdamW(b.parameters(),lr=.0007,weight_decay=.005)
    rng=torch.Generator(device='cuda').manual_seed(887)
    print(name,len(tr[0]),len(va[0]),'paths, parameters',sum(p.numel() for p in b.parameters()),flush=True)
    best=float('inf')
    hist=[]
    for i in range(steps+1):
        if i%100==0 or i==steps:
            b.eval()
            with torch.no_grad():
                r=torch.arange(len(va[0]),device='cuda')
                error=float(torch.stack([loss(b,va,r,torch.full_like(r,k)) for k in (0,1,3,4)]).mean())
            assert np.isfinite(error)
            hist.append(dict(step=i,val=error))
            if error<best:
                best=error
                torch.save(dict(source=name,step=i,val=error,model=b.state_dict()),OUT/(name+'-action.pt'))
            print(name,i,'val',round(error,6),flush=True)
            b.train()
        if i==steps:break
        opt.param_groups[0]['lr']=.00075*(.05+.95*math.cos(.5*math.pi*i/steps)**2)*min(1,(i+1)/100)
        idx=torch.randint(len(tr[0]),(48,),device='cuda',generator=rng)
        k=torch.randint(4,(48,),device='cuda',generator=rng)
        k=k+(k>=2).long()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            l=loss(b,tr,idx,k)
        l.backward()
        torch.nn.utils.clip_grad_norm_(b.parameters(),1.)
        opt.step()
    (OUT/(name+'-action.json')).write_text(json.dumps(hist,indent=2)+'\n')


def order(z):
    # Diagnostic using the five true frames, never an input to prediction.
    from scipy.stats import rankdata
    q=z.flatten(2).cpu().numpy()
    i,j=np.triu_indices(5,k=1)
    dist=np.linalg.norm(q[:,i]-q[:,j],axis=2)
    a=rankdata(dist,axis=1)-5.5
    b=rankdata(j-i)-5.5
    rho=(a@b)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b)).clip(1.e-10)
    step=q[:,-1:]-q[:,:1]
    denom=(step**2).sum(-1).clip(1.e-10)
    frac=((q-q[:,:1])*step).sum(-1)/denom
    offset=(q-q[:,:1]-frac[...,None]*step)
    deviation=(np.linalg.norm(offset[:,1:4],axis=2)/np.sqrt(denom)).mean(1)
    return np.stack([rho,(np.diff(frac,axis=1)>0).all(1),deviation],1)


@torch.inference_mode()
def measure(name,model,bins,d):
    from audit import series_stats,mno_stats,peak_positions,evaluate_frames
    net=load_action(OUT/(name+'-action.pt'),'cuda')
    with np.load(HERE/'novel.npz') as s:
        meta=json.loads(str(s['metadata']))
        ar=s['labels']
    axes=np.array([r['axis'] for r in meta])
    assert all(r['span']==.04 for r in meta)
    live=(ar.max(-1)>0).all(1)
    with np.load(PROJECT/'geometry.npz') as data:
        assert {r['key'] for r in meta}<=set(data['keys'][data['split']=='test'])
    with np.load(PROJECT/'run/mno-controls.npz') as f:
        mno=torch.tensor(f['maps'],device='cuda').float().unsqueeze(2)
        factors=f['scale']
    px=bins.cpu().numpy()
    ref=peak_positions(mno.flatten(0,1)[:,0].cpu().numpy(),d,px)
    raw={'mno_reference':ref}
    stats={}
    geometry=[]
    for method,op in [('unchanged','static'),('learned',net),('isotropic_warp','transport')]:
        all_scores=[]
        for j in range(0,len(ar),8):
            x=torch.tensor(ar[j:j+8],device='cuda')[:,:,bins].unsqueeze(2)
            u=posterior(model,x[:,2])[0]
            a=x.new_tensor(axes[j:j+8]=='a-only')
            z=torch.stack([move(model,u,torch.full_like(a,s),a,op) for s in (-.04,-.02,.02,.04)],1)
            pred=model.decode(z.flatten(0,1)).clamp(0,1)
            gold=x[:,[0,1,3,4]].flatten(0,1)
            scores=evaluate_frames(gold,pred,d,bins)
            all_scores.append(scores.reshape(len(x),4,6))
            if method=='unchanged':
                full=posterior(model,x.flatten(0,1))[0].reshape(len(x),5,-1)
                geometry.append(order(full))
            for axis in ['isotropic','a-only']:
                i=int(np.flatnonzero(live&(axes==axis))[0])
                if j<=i<j+len(x) and name=='refined':
                    raw[method+'_'+axis]=pred.view(len(x),4,512,512)[i-j].half().cpu().numpy()
        raw[method]=np.concatenate(all_scores)
        stats[method]=series_stats(raw[method],axes,live)
        u=posterior(model,mno[:,2])[0]
        a=u.new_zeros(len(u))
        z=torch.stack([move(model,u,torch.full_like(a,float(k-1)),a,op) for k in factors],1)
        maps=model.decode(z.flatten(0,1)).clamp(0,1)[:,0].cpu().numpy()
        trace=peak_positions(maps,d,px)
        raw[method+'_mno']=trace
        scores=mno_stats(trace,ref)
        for i,k in enumerate(['M1','M3']):
            err=abs(trace[:,:,[i]]-ref[:,:,[i]])[:,[0,1,3,4]]
            scores[k].update(paired=int(np.isfinite(err).sum()),
                             mae=float(np.nanmean(err)) if np.isfinite(err).any() else None)
        stats[method]['mno']=scores
        print(name,method,stats[method]['isotropic_nonempty'],scores,flush=True)
    raw['order']=np.concatenate(geometry)
    for axis in ['isotropic','a-only']:
        x=raw['order'][live&(axes==axis)]
        stats[axis+'_geometry']=dict(median_rho=float(np.median(x[:,0])),monotone=float(x[:,1].mean()),
                                     median_deviation=float(np.median(x[:,2])))
    np.savez_compressed(OUT/(name+'-action-scores.npz'),**raw)
    (OUT/(name+'-action-test.json')).write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('name')
    p.add_argument('--test-only',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    model,c=restore(OUT/(a.name+'.pt'),'cuda')
    model.eval().requires_grad_(False)
    with np.load(PROJECT/'run/codec/shape-bank.npz') as f:
        bins=torch.as_tensor(f['pixel_bin'].astype('int64'),device='cuda')
        d=f['d_A']
    if not a.test_only:train(a.name,model,bins,a.steps)
    measure(a.name,model,bins,d)
