"""Metrics for frozen models, shared image comparison and independent peak tracking."""
import argparse
import json
import os
import time
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='3'
import numpy as np
import torch
from sweep import HERE, PARENT, WIDTHS, DetectorBasis, line, load_model
from train import dataset
from evaluate import native_quality, aggregate as recon_quality, summarize_latent
from compare import evaluate_frames, aggregate, profile
from mno_check import peak_positions
from motion import registration, registered_blend
from sklearn.manifold import TSNE
from inspect import signature


def load_series(path, permitted):
    with np.load(path) as a:
        meta=json.loads(str(a['metadata']))
        rows={m['key'] for m in meta}
        assert len(rows)==len(meta) and rows <= permitted
        labels=a['labels']
    return labels, meta


def cov_stats(a):
    s=np.linalg.eigvalsh(np.cov(a,rowvar=False)).clip(0)
    return dict(effective_rank=float(s.sum()**2/np.dot(s,s)),
                covariance_error=float(np.sqrt(((s-1)**2).mean())))


def geometry(mu,lv,q,use):
    result=summarize_latent(mu,lv,q,use)
    rng=np.random.default_rng(7441)
    post=mu[use]+rng.normal(size=mu[use].shape)*np.exp(.5*lv[use])
    result.update(cov_stats(post))
    result['normal_reference']=cov_stats(rng.normal(size=post.shape))
    return result


def embedding(mu,idx):
    iterations={'max_iter':700} if 'max_iter' in signature(TSNE).parameters else {'n_iter':700}
    return TSNE(n_components=2,init='pca',perplexity=35,learning_rate='auto',
                random_state=8842,**iterations).fit_transform(mu[idx])


def measured_series(score, meta, active):
    report={}
    for axis in ['isotropic','a-only']:
        axis_mask=np.array([r['axis']==axis for r in meta])
        for suffix,mask in [('',axis_mask),('_nonempty',axis_mask&active)]:
            v=aggregate(score[mask])
            v['structures']=int(mask.sum())
            report[axis+suffix]=v
    return report


def mno_stats(trace,ref):
    summary={}
    for j,key in enumerate(['M1','M3']):
        x=trace[:,:,j]
        err=abs(x[:,1:-1]-ref[:,1:-1,j])
        summary[key]=dict(paired=int(np.isfinite(err).sum()),mae=float(np.nanmean(err)) if np.isfinite(err).any() else None,
                          increasing=int(np.sum((np.diff(x,axis=1)>0).all(1))))
    return summary


@torch.inference_mode()
def measure(a):
    path=a.out
    root=a.root
    basis=DetectorBasis.load(root/'basis.npz','cuda')
    keys,split,q,images=dataset(a.data,a.geometry)
    te=np.flatnonzero(split=='test')
    assert len(te)==2035
    with np.load(a.geometry) as g:
        cells=g['cells'][te]
    with np.load(root/'codec/shape-bank.npz') as data:
        d=data['d_A']
        px=data['pixel_bin'].astype('int64')
    bins=torch.as_tensor(px,device='cuda')
    with np.load(a.data/'shape-bank.npz') as b:
        assert np.array_equal(b['pixel_bin'],px) and np.array_equal(b['d_A'],d)
    with np.load(root/'basis.npz') as b:
        _,index=np.unique(px,return_index=True)
        assert np.array_equal(b['pixel_code'].ravel()[index][px], b['pixel_code'])
    # Only for compactly exporting already decoded, duplicate detector pixels.
    def pack(x):
        if name=='registration':
            # Interpolation along wavelength breaks exact equality within detector bins.
            # Save the post-hoc bin means here and the actual image separately.
            return np.pad(profile(x,bins,len(d)),((0,0),(1,0))).astype('f2')
        return x.reshape(-1,512*512)[:,index].cpu().numpy().astype('f2')
    allowed=set(keys[te])
    series={}
    for group,f in [('old',root/'test-series.npz'),('fresh',a.fresh)]:
        ar,meta=load_series(f,allowed)
        series[group]=(torch.tensor(ar,device='cuda'),meta,(ar.max(-1)>0).all(1))
        allowed.difference_update(m['key'] for m in meta)
    with np.load(a.mno) as m:
        mno=torch.tensor(m['maps'],device='cuda',dtype=torch.float32).unsqueeze(2)
    ref=peak_positions(mno.flatten(0,1)[:,0].cpu().numpy(),d,px)
    assert np.isfinite(ref).all()
    fractions=mno.new_tensor([.25,.5,.75])[None,:,None]
    benchmarks=['blend','registration'] if not a.no_baselines else []
    for arm in ([] if a.baselines_only else a.arms):
        for width in a.widths:
            benchmarks.append(f'{arm}-{width}-s{a.seed}')
    for name in benchmarks:
        out=path/(name+'-metrics.json')
        if out.exists() and not a.redo:
            continue
        scores={}
        summary={}
        start=time.monotonic()
        model=None
        if name not in ('blend','registration'):
            target=path/(name+'.pt')
            while not target.is_file() and time.monotonic()-start < a.wait:
                time.sleep(6)
            model,mean,sd=load_model(target,'cuda')
            args=basis,mean,sd
            summary['width']=model.width
            summary['parameters']=sum(p.numel() for p in model.parameters())
            values=[];mus=[];logvars=[];live=[]
            for i in range(0,len(te),16):
                x=images(te[i:i+16])
                mu,lv=model.encode_image(x,*args)
                pred=model.decode_image(mu,*args)
                values.append(native_quality(pred,x).cpu().numpy())
                mus.append(mu.cpu().numpy())
                logvars.append(lv.cpu().numpy())
                live.extend((x.amax((1,2,3))>0).cpu().tolist())
                if i==0:
                    scores['rec_example']=pack(pred[:4])
                    scores['source_example']=pack(x[:4])
            v,mu,lv,live=np.concatenate(values),np.concatenate(mus),np.concatenate(logvars),np.array(live)
            scores.update(quality=v,live=live)
            summary['reconstruction']=recon_quality(v)
            summary['nonempty']=recon_quality(v[live])
            summary['latent']=geometry(mu,lv,q[te].cpu().numpy(),live)
            idx=np.random.default_rng(8842).choice(np.flatnonzero(live),1000,replace=False)
            scores['tsne_rows']=idx
            scores['tsne']=embedding(mu,idx)
            if name=='plain-320-s4070':
                with np.load(root/'per-map.npz') as b:
                    assert np.array_equal(b['keys'],keys[te])
                    summary['previous_max_delta']=float(np.max(abs(v-b['plain'])))
        def interp(left,right,t):
            if name=='blend':
                return torch.stack([(1-s)*left+s*right for s in t[0,:,0].tolist()],1)
            if name=='registration':
                factor,_=registration(left,right)
                return torch.stack([registered_blend(left,right,factor,s) for s in t[0,:,0].tolist()],1)
            ends=torch.stack([left,right],1).flatten(0,1)
            z=model.encode_image(ends,*args)[0].view(len(left),2,-1)
            return model.decode_image(line(z,t).flatten(0,1),*args).view(len(left),-1,1,512,512)
        for group,(labels,meta,ok) in series.items():
            results=[];examples=[]
            for j in range(0,len(labels),8):
                x=labels[j:j+8][:,:,bins].unsqueeze(2)
                first,last=x[:,0],x[:,-1]
                pred=interp(first,last,fractions)
                score=evaluate_frames(x[:,1:-1].flatten(0,1),pred.flatten(0,1),d,bins)
                results.append(score.reshape(len(x),3,6))
                if j==0:
                    examples=pack(pred.flatten(0,1)).reshape(len(x),3,-1)
                    if name=='registration':
                        scores[group+'_native']=pred[:,:,0].cpu().numpy().astype('f2')
            scores[group]=np.concatenate(results)
            scores[group+'_examples']=examples
            summary[group]=measured_series(scores[group],meta,ok)
        result=interp(mno[:,0],mno[:,-1],mno.new_tensor([0,.25,.5,.75,1])[None,:,None])
        scores['mno_images']=pack(result.flatten(0,1)).reshape(4,5,-1)
        if name=='registration':
            scores['mno_native']=result[:,:,0].cpu().numpy().astype('f2')
        for field,track in [('mno',False),('tracked',True)]:
            trace=peak_positions(result.flatten(0,1)[:,0].cpu().numpy(),d,px,track)
            summary[field]=mno_stats(trace,ref)
            scores[field]=trace
        scores['mno_reference']=ref
        np.savez_compressed(path/(name+'-scores.npz'), **scores)
        tmp=out.with_suffix('.part')
        tmp.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        tmp.replace(out)
        print(name,summary.get('reconstruction',{}),summary['fresh']['isotropic_nonempty']['ssim'],
              summary['mno'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=PARENT/'run')
    p.add_argument('--geometry',type=Path,default=PARENT/'geometry.npz')
    p.add_argument('--fresh',type=Path,default=HERE/'fresh.npz')
    p.add_argument('--mno',type=Path,default=PARENT/'run/mno-controls.npz')
    p.add_argument('--out',type=Path,default=HERE/'results')
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--seed',type=int,default=4070)
    p.add_argument('--wait',type=int,default=0)
    p.add_argument('--widths',type=int,nargs='+',default=WIDTHS)
    p.add_argument('--arms',nargs='+',default=['plain','motion','extra'])
    p.add_argument('--no-baselines',action='store_true')
    p.add_argument('--baselines-only',action='store_true')
    p.add_argument('--redo',action='store_true')
    measure(p.parse_args())
