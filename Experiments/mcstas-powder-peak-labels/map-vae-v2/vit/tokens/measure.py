"""Independent test of inverse readout, latent geometry and controllability."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='3'
import json
import sys
import numpy as np
import torch
from cell_tokens import (PROJECT,VIT,RUN,load_trial,dataset,posterior,descriptors,
                         lengths_angles,lattice,edit_scale)
from compare import aggregate
from token_metrics import evaluate_frames
from evaluate import summarize_latent
from mno_check import peak_positions


def regression(y,gold):
    error=np.abs(y-gold)
    return dict(mae=error.mean(0).tolist(),
                length_percent=float(100*(error[:,:3]/gold[:,:3]).mean()),
                angle_deg=float(error[:,3:].mean()),
                all_lengths_within_5=float(np.mean((error[:,:3]/gold[:,:3]<.05).all(1))),
                all_six=float(np.mean((error[:,:3]/gold[:,:3]<.05).all(1)&(error[:,3:]<3).all(1))))


@torch.no_grad()
def main(data,arm):
    name='control' if arm=='probe_serial' else arm
    vae,head=load_trial(name,'cuda',arm=='probe_serial')
    device='cuda'
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(3)
    keys,split,phys,images=dataset(data,PROJECT/'geometry.npz')
    q=torch.tensor(descriptors(PROJECT/'geometry.npz'),device=device).float()
    cells=lengths_angles(q).cpu().numpy()
    te=np.flatnonzero(split=='test')
    tr=np.flatnonzero(split=='train')
    with np.load(data/'shape-bank.npz') as s:
        bins=torch.tensor(s['pixel_bin'].astype('int64'),device=device)
        d=s['d_A']
    def encode(x):
        return posterior(vae,x)[0]
    def decode(z):
        return vae.decode(z).clamp(0,1)
    results={}
    raw={}
    live=[];mus=[];lvs=[];recon=[];pred=[]
    for i in range(0,len(te),24):
        ix=te[i:i+24]
        x=images(ix)
        mu,lv=posterior(vae,x)
        mus.append(mu.flatten(1).cpu().numpy())
        lvs.append(lv.flatten(1).cpu().numpy())
        live.extend((x.amax((1,2,3))>0).tolist())
        out=head.decode(head(mu))
        assert torch.isfinite(out).all() and (torch.linalg.det(lattice(out))>0).all()
        pred.append(lengths_angles(out).cpu().numpy())
        recon.append(evaluate_frames(x,decode(mu),d,bins))
    live=np.asarray(live)
    assert live.sum()==1846 and len(te)==2035
    gold=cells[te][live]
    estimate=np.concatenate(pred)[live]
    raw.update(keys=keys[te][live],gold=gold,estimate=estimate,reconstruction=np.concatenate(recon)[live])
    results['prediction']=regression(estimate,gold)
    results['median']=regression(np.broadcast_to(np.median(cells[tr],axis=0),gold.shape),gold)
    results['quality']=aggregate(raw['reconstruction'])
    results['latent']=summarize_latent(np.concatenate(mus),np.concatenate(lvs),phys[te].cpu().numpy(),live)
    print(arm,'regression',results['prediction'],flush=True)
    with np.load(VIT/'novel.npz') as s:
        meta=json.loads(str(s['metadata']))
        ar=s['labels']
    assert len(set(m['key'] for m in meta))==len(meta)
    assert {m['key'] for m in meta}<=set(keys[te])
    assert all(m['span']==.04 for m in meta)
    active=(ar.max(-1)>0).all(1)
    axes=np.asarray([m['axis'] for m in meta])
    for axis in ['isotropic','a-only']:
        use=active&(axes==axis)
        records=[];static=[];edits=[];responses=[];shifted=[];cycle=[];direction=[]
        for i in range(0,int(use.sum()),5):
            x=torch.tensor(ar[use][i:i+5],device=device)[:,:,bins].unsqueeze(2)
            z=encode(x.flatten(0,1)).view(len(x),5,4,32,32)
            t=z.new_tensor([.25,.5,.75])[None,:,None,None,None]
            line=(1-t)*z[:,:1]+t*z[:,-1:]
            y=decode(line.flatten(0,1))
            records.append(evaluate_frames(x[:,1:4].flatten(0,1),y,d,bins).reshape(len(x),3,6))
            if axis!='isotropic':continue
            # Query the three lengths on actual renders. No geometry enters the encoder.
            read=head.decode(head(z.flatten(0,1)))[:,[0,1,3]].view(len(x),5,3)
            responses.append((read-read[:,2:3]).exp().cpu().numpy())
            # Only the central code and requested relative scale enter the edit.
            source=z[:,[2,2,2,2]].flatten(0,1)
            k=z.new_tensor([.96,.98,1.02,1.04]).repeat(len(x))
            moved,goal=edit_scale(head,source,k)
            true=x[:,[0,1,3,4]].flatten(0,1)
            target_z=z[:,[0,1,3,4]].flatten(0,1)
            dz=(moved-source).flatten(1)
            desired=(target_z-source).flatten(1)
            direction.append(torch.nn.functional.cosine_similarity(dz,desired).view(len(x),4).cpu().numpy())
            shifted.append((head.decode(head(moved))-head.decode(goal))[:,[0,1,3]].exp().view(len(x),4,3).cpu().numpy())
            orig=decode(source)
            changed=decode(moved)
            again=head.decode(head(encode(changed)))-head.decode(head(encode(orig)))
            cycle.append(again[:,[0,1,3]].exp().view(len(x),4,3).cpu().numpy())
            for rows,pred in [(static,orig),(edits,changed)]:
                rows.append(evaluate_frames(true,pred,d,bins).reshape(len(x),4,6))
            if i==0:
                raw['maps']=changed[:4,0].cpu().numpy().astype('f2')
                raw['center']=orig[0,0].cpu().numpy().astype('f2')
        raw[axis]=np.concatenate(records)
        results[axis]=aggregate(raw[axis])
        if axis=='isotropic':
            for key,rows in [('static',static),('edit',edits),('real',responses),
                             ('goal_ratio',shifted),('cycle',cycle),('cosine',direction)]:
                raw[key]=np.concatenate(rows)
            for key in ['static','edit']:results[key]=aggregate(raw[key])
            f=np.array([.96,.98,1.02,1.04])
            ratio=raw['real'][:,[0,1,3,4]]
            effect=lambda a:dict(mean_scale=a.mean((0,2)).tolist(),
                                 error_pp=float(100*np.mean(np.abs(a-f[None,:,None]))))
            results.update(real=effect(ratio),edit_readout=effect(raw['goal_ratio']*f[None,:,None]),
                           reencoded=effect(raw['cycle']),cosine=float(raw['cosine'].mean()))
    with np.load(VIT/'../run/mno-controls.npz') as s:
        x=torch.tensor(s['maps'],device=device,dtype=torch.float32).unsqueeze(2)
        factor=x.new_tensor(s['scale']).repeat(len(x))
    u=encode(x[:,2]).repeat_interleave(5,dim=0)
    z,_=edit_scale(head,u,factor)
    for k,out in [('reference_mno',x.flatten(0,1)),('edited_mno',decode(z))]:
        raw[k]=peak_positions(out[:,0].cpu().numpy(),d,bins.cpu().numpy())
    results['mno_increasing']=(np.diff(raw['edited_mno'],axis=1)>0).all(1).sum(0).tolist()
    print(arm,'rho',results['latent']['rho'],'recall',results['isotropic']['recall'],
          results['edit']['recall'],'scale',results['edit_readout'],flush=True)
    np.savez_compressed(RUN/(arm+'-scores.npz'),**raw)
    (RUN/(arm+'.json')).write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    from pathlib import Path
    for arm in sys.argv[2:]:main(Path(sys.argv[1]),arm)
