"""Follow-up. Train a change of state on paired renders with a frozen parallel readout."""
import json
import math
import numpy as np
import torch
from cell_tokens import RUN,PROJECT,VIT,load_trial,posterior
from strain import Action,data,load_action


def change(operator,z,ratio):
    # Only uniform lattice edits are identifiable in this follow-up.
    return operator(z,ratio-1,torch.zeros_like(ratio))


def target(head,z,ratio):
    # Isotropic scaling translates all three log lengths, leaving all angles fixed.
    y=head(z).detach().clone()
    y[:,[0,1,3]]+=ratio.log()[:,None]/head.scale[[0,1,3]]
    return y


def train(opname,head,tr,va,penalty,steps):
    torch.manual_seed(711)
    model=Action().cuda().to(memory_format=torch.channels_last)
    model.mean.copy_(tr[0].mean((0,1,3,4)).view(1,4,1,1))
    model.std.copy_(tr[0].std((0,1,3,4)).view(1,4,1,1).clamp_min(.01))
    opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.005)
    rng=torch.Generator(device='cuda').manual_seed(887)
    def losses(series,idx,k,amp=False):
        z,span=series
        f=1+(k.float()-2)*.5*span[idx]
        src=z[idx,2]
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
            changed=change(model,src,f)
        distance=((changed-z[idx,k])/model.std).square().mean()
        error=(head(changed)-target(head,src,f)).square().mean()
        return torch.stack([distance,error])
    hist=[]
    best=float('inf')
    for i in range(steps+1):
        if i%100==0 or i==steps:
            model.eval()
            with torch.no_grad():
                r=torch.arange(len(va[0]),device='cuda')
                dist,err=torch.stack([losses(va,r,torch.full_like(r,k)) for k in (0,1,3,4)]).mean(0).tolist()
                hist.append(dict(step=i,latent=dist,token=err))
                if dist<best:
                    best=dist
                    torch.save(dict(source='parallel',step=i,penalty=penalty,val=dist,model=model.state_dict()),
                               RUN/(opname+'.pt'))
            model.train()
            if i%500==0:print(opname,i,round(dist,6),round(err,6),flush=True)
        if i==steps:break
        opt.param_groups[0]['lr']=.00075*(.05+.95*math.cos(.5*math.pi*i/steps)**2)*min(1,(i+1)/100)
        idx=torch.randint(len(tr[0]),(48,),device='cuda',generator=rng)
        kk=torch.randint(4,(48,),device='cuda',generator=rng)
        opt.zero_grad(set_to_none=True)
        d,e=losses(tr,idx,kk+(kk>=2).long(),True)
        (d+penalty*e).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    (RUN/(opname+'-history.json')).write_text(json.dumps(hist,indent=2)+'\n')


@torch.no_grad()
def evaluate(name,model,head,bins,d):
    from compare import aggregate
    from token_metrics import evaluate_frames
    from mno_check import peak_positions
    operator=load_action(RUN/(name+'.pt'),'cuda')
    with np.load(VIT/'novel.npz') as s:
        raw=s['labels']
        m=json.loads(str(s['metadata']))
    keep=(raw.max(-1)>0).all(1)&np.array([r['axis']=='isotropic' for r in m])
    assert keep.sum()==68 and all(r['span']==.04 for r in m)
    with np.load(PROJECT/'geometry.npz') as g:
        assert {r['key'] for r in m}<=set(g['keys'][g['split']=='test'])
    out={};stats=[];offset=[];cosine=[];cycle=[]
    for j in range(0,int(keep.sum()),6):
        x=torch.tensor(raw[keep][j:j+6],device='cuda')[:,:,bins].unsqueeze(2)
        u=posterior(model,x[:,2])[0].repeat_interleave(4,dim=0)
        f=u.new_tensor([.96,.98,1.02,1.04]).repeat(len(x))
        z=change(operator,u,f)
        pred=model.decode(z).clamp(0,1)
        truth=x[:,[0,1,3,4]].flatten(0,1)
        stats.append(evaluate_frames(truth,pred,d,bins).reshape(len(x),4,6))
        true_z=posterior(model,truth)[0]
        cosine.append(torch.nn.functional.cosine_similarity((z-u).flatten(1),(true_z-u).flatten(1)).reshape(-1,4))
        delta=head.decode(head(z))-head.decode(target(head,u,f))
        offset.append(delta[:,[0,1,3]].exp().view(-1,4,3))
        v=posterior(model,pred)[0]
        v0=posterior(model,model.decode(u).clamp(0,1))[0]
        cycle.append((head.decode(head(v))-head.decode(head(v0)))[:,[0,1,3]].exp().view(-1,4,3))
        if j==0:out['maps']=pred[:4,0].cpu().numpy().astype('f2')
    out['scores']=np.concatenate(stats)
    for k,values in [('goal_ratio',offset),('cosine',cosine),('cycle',cycle)]:out[k]=torch.cat(values).cpu().numpy()
    with np.load(PROJECT/'run/mno-controls.npz') as s:
        x=torch.tensor(s['maps'],device='cuda',dtype=torch.float32).unsqueeze(2)
        f=x.new_tensor(s['scale']).repeat(len(x))
    u=posterior(model,x[:,2])[0].repeat_interleave(5,dim=0)
    z=change(operator,u,f)
    out['mno']=peak_positions(model.decode(z).clamp(0,1)[:,0].cpu().numpy(),d,bins.cpu().numpy())
    out['reference_mno']=peak_positions(x.flatten(0,1)[:,0].cpu().numpy(),d,bins.cpu().numpy())
    s=aggregate(out['scores'])
    s.update(error_pp=float(abs(out['goal_ratio']-1).mean()*100),
             cosine=float(out['cosine'].mean()),mno_increasing=(np.diff(out['mno'],axis=1)>0).all(1).sum(0).tolist())
    print(name,s,flush=True)
    (RUN/(name+'.json')).write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(RUN/(name+'-scores.npz'),**out)


if __name__=='__main__':
    torch.set_num_threads(3)
    vae,head=load_trial('parallel','cuda')
    with np.load(PROJECT/'run/codec/shape-bank.npz') as s:
        bins=torch.tensor(s['pixel_bin'].astype('int64'),device='cuda')
        d=s['d_A']
    def prepare(group):
        z,span,axis=data(vae,group,bins)
        return z[axis==0],span[axis==0]
    tr,va=prepare('train'),prepare('validation')
    assert (len(tr[0]),len(va[0]))==(276,37)
    for name,p in [('paired',0.),('paired_readout',.2)]:
        import sys
        if '--test-only' not in sys.argv:train(name,head,tr,va,p,2000)
        evaluate(name,vae,head,bins,d)
