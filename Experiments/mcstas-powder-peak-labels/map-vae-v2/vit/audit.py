"""Frozen image and trajectory tests. No intermediate frame enters prediction."""
import argparse
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='3'
import json
from pathlib import Path
from inspect import signature
import numpy as np
import torch
from fit import HERE, PROJECT, posterior, restore, dataset
from evaluate import native_quality, summarize_latent, aggregate as recon_quality
from compare import evaluate_frames, aggregate
from mno_check import peak_positions
from motion import registration, registered_blend, scale_detector
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

OUT=HERE/'run'
GROUPS={'old':PROJECT/'run/test-series.npz', 'fresh':PROJECT/'capacity/fresh.npz',
        'novel':HERE/'novel.npz'}


def series_stats(score,axes,live):
    output={}
    for axis in ['isotropic','a-only']:
        selected=axes==axis
        for suffix,mask in [('',selected),('_nonempty',selected&live)]:
            output[axis+suffix]=dict(structures=int(mask.sum()),**aggregate(score[mask]))
    return output


def mno_stats(trace,ref):
    scores={}
    for j,key in enumerate(['M1','M3']):
        x=trace[:,:,j]
        err=abs(x[:,1:-1]-ref[:,1:-1,j])
        scores[key]=dict(paired=int(np.isfinite(err).sum()),
                         mae=float(np.nanmean(err)) if np.isfinite(err).any() else None,
                         increasing=int(np.sum((np.diff(x,axis=1)>0).all(1))))
    return scores


def seam_error(residual):
    # Compare gradients of reconstruction error across patch boundaries with adjacent gradients.
    per_axis=[]
    for dim in [2,3]:
        v=residual.diff(dim=dim).abs().mean(dim=5-dim).squeeze(1)
        per_axis.extend([v[:,15::16].mean(1),.5*(v[:,14::16].mean(1)+v[:,16::16].mean(1))])
    return torch.stack(per_axis,dim=1)


def rank(x):
    y=x-x.mean(0)
    gram=y@y.T
    return float(np.trace(gram)**2/np.sum(gram**2))


def reconstruction(model,images,te,q,d,bins,summary,raw,plots):
    rows=[];sample=[];mu=[];lv=[];live=[];seams=[]
    rng=torch.Generator(device='cuda').manual_seed(3074)
    for i in range(0,len(te),16):
        x=images(te[i:i+16])
        z,v=posterior(model,x)
        y=model.decode(z).clamp(0,1)
        rows.append(evaluate_frames(x,y,d,bins))
        seams.append(seam_error(y-x).cpu().numpy())
        pred=model.decode(z+torch.randn(v.shape,device=z.device,generator=rng)*(.5*v).exp()).clamp(0,1)
        sample.append(native_quality(pred,x).cpu().numpy())
        mu.append(z.flatten(1).cpu().numpy())
        lv.append(v.flatten(1).cpu().numpy())
        active=x.amax((1,2,3))>0
        live.extend(active.tolist())
        if i==0 and plots:
            keep=torch.where(active)[0][:2]
            raw['example_index']=keep.cpu().numpy()
            raw['example']=torch.stack([x[keep,0],y[keep,0]],1).half().cpu().numpy()
    values,sampled,mu,lv,seams=[np.concatenate(v) for v in [rows,sample,mu,lv,seams]]
    live=np.asarray(live)
    raw.update(quality=values,live=live,seams=seams,sampled=sampled)
    summary.update(reconstruction=aggregate(values),nonempty=aggregate(values[live]),
                   random_sample=recon_quality(sampled[live]))
    a,b,c,e=seams[live].mean(0)
    summary['boundary_ratio']=dict(horizontal=float(a/b),vertical=float(c/e))
    print('reconstruction',summary['nonempty'],flush=True)
    stats=summarize_latent(mu,lv,q,live)
    rng=np.random.default_rng(7441)
    post=mu[live]+rng.normal(size=mu[live].shape)*np.exp(.5*lv[live])
    stats.update(effective_rank=rank(post),normal_rank=rank(rng.normal(size=post.shape)))
    summary['latent']=stats
    if plots:
        idx=np.random.default_rng(8842).choice(np.flatnonzero(live),1000,replace=False)
        x=PCA(n_components=50,random_state=8842,svd_solver='randomized').fit_transform(mu[idx])
        kw={'max_iter':700} if 'max_iter' in signature(TSNE).parameters else {'n_iter':700}
        xy=TSNE(n_components=2,init='pca',perplexity=35,learning_rate='auto',
                random_state=8842,**kw).fit_transform(x)
        raw.update(tsne=xy,tsne_rows=idx)


def predict(model,method,left,right,steps,bridge=None):
    if model is None:
        if method=='blend':
            return torch.stack([(1-t)*left+t*right for t in steps],1)
        assert method=='registration'
        r,_=registration(left,right)
        return torch.stack([registered_blend(left,right,r,t) for t in steps],1)
    ends=torch.stack([left,right],1).flatten(0,1)
    codes=posterior(model,ends)[0]
    u,v=codes.view(len(left),2,4,32,32).unbind(1)
    if method=='transport':
        # Reconstruct each endpoint, estimate global relative wavelength shift, then
        # transport both codes by the re-encoded displacement. Explicit geometrical prior.
        l,h=model.decode(codes).clamp(0,1).view(len(left),2,1,512,512).unbind(1)
        r,_=registration(l,h)
        dl=u-posterior(model,l)[0]
        dh=v-posterior(model,h)[0]
    def at(t):
        if t==0:return u
        if t==1:return v
        if method=='transport':
            k=1+(r-1)*t
            a=posterior(model,scale_detector(l,k))[0]+dl
            b=posterior(model,scale_detector(h,k/r))[0]+dh
            return (1-t)*a+t*b
        if method=='bridge':
            return bridge(u,v,torch.full_like(u[:,:1,:1,:1],t))
        assert method=='line'
        return (1-t)*u+t*v
    z=torch.stack([at(t) for t in steps],1)
    return model.decode(z.flatten(0,1)).clamp(0,1).view(len(left),len(steps),1,512,512)


@torch.inference_mode()
def measure(a):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    keys,split,q,images=dataset(a.data,PROJECT/'geometry.npz')
    te=np.flatnonzero(split=='test')
    assert len(te)==2035
    with np.load(PROJECT/'run/codec/shape-bank.npz') as data:
        d=data['d_A']
        px=data['pixel_bin'].astype('int64')
    with np.load(a.data/'shape-bank.npz') as data:
        assert np.array_equal(data['d_A'],d) and np.array_equal(data['pixel_bin'],px)
    bins=torch.as_tensor(px,device='cuda')
    with np.load(PROJECT/'run/mno-controls.npz') as m:
        mno=torch.tensor(m['maps'],device='cuda',dtype=torch.float32).unsqueeze(2)
    ref=peak_positions(mno.flatten(0,1)[:,0].cpu().numpy(),d,px)
    assert np.isfinite(ref).all()
    for name in a.names:
        source,_,method=name.partition('-')
        model=bridge=None
        summary={}
        raw={}
        plots=source in ('refined','reference')
        if source in ('registration','blend'):
            method=source
        else:
            model,state=restore(OUT/(source+'.pt'),'cuda')
            model.eval()
            if not method:
                method='line'
                summary['epoch']=state['epoch']
                reconstruction(model,images,te,q[te].cpu().numpy(),d,bins,summary,raw,plots)
            elif method=='bridge':
                from bridge import load_bridge
                bridge=load_bridge(OUT/(name+'.pt'),'cuda')
        print(name,method,flush=True)
        allowed=set(keys[te])
        for group,file in GROUPS.items():
            with np.load(file) as s:
                meta=json.loads(str(s['metadata']))
                ar=s['labels']
            ids={r['key'] for r in meta}
            assert ids<=allowed and len(ids)==len(meta)==len(ar)
            allowed.difference_update(ids)
            axes=np.array([r['axis'] for r in meta])
            live=(ar.max(-1)>0).all(1)
            rows=[]
            for j in range(0,len(ar),8):
                x=torch.tensor(ar[j:j+8],device='cuda')[:,:,bins].unsqueeze(2)
                pred=predict(model,method,x[:,0],x[:,-1],[.25,.5,.75],bridge)
                scores=evaluate_frames(x[:,1:4].flatten(0,1),pred.flatten(0,1),d,bins)
                rows.append(scores.reshape(len(x),3,6))
                if group=='novel' and (plots or model is None):
                    for axis in ['isotropic','a-only']:
                        i=int(np.flatnonzero(live&(axes==axis))[0])
                        if j<=i<j+len(x):
                            raw[axis+'_index']=i
                            raw[axis+'_maps']=pred[i-j,:,0].half().cpu().numpy()
            raw[group]=np.concatenate(rows)
            summary[group]=series_stats(raw[group],axes,live)
        result=predict(model,method,mno[:,0],mno[:,-1],[0.,.25,.5,.75,1.],bridge)
        maps=result.flatten(0,1)[:,0].cpu().numpy()
        raw['mno_reference']=ref
        for key in ['mno','tracked']:
            trace=peak_positions(maps,d,px,key=='tracked')
            raw[key]=trace
            summary[key]=mno_stats(trace,ref)
        np.savez_compressed(OUT/(name+'-scores.npz'),**raw)
        (OUT/(name+'-test.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        print(name,summary['novel']['isotropic_nonempty'],summary['mno'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('names',nargs='+')
    measure(p.parse_args())
