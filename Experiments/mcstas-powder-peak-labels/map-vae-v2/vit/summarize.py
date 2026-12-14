"""Recompute the image and peak tables and paired bootstrap intervals from per-structure scores."""
from pathlib import Path
import csv
import json
import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE/'run'
VAE=['joint','matched','physical','reference','refined']
PATH=VAE+['reference-bridge','refined-bridge','reference-transport','refined-transport','blend','registration']
MAIN=['reference','refined']
GROUPS={'old':HERE.parent/'run/test-series.npz','fresh':HERE.parent/'capacity/fresh.npz',
        'novel':HERE/'novel.npz'}
AXES=['isotropic','a-only']


def score(a):
    s=a.reshape(-1,6)
    count,pred,hits,error=s[:,2:].sum(0)
    return dict(n=len(s),psnr=-10*np.log10(max(1.e-14,s[:,0].mean())),ssim=s[:,1].mean(),
                precision=hits/max(pred,1),recall=hits/max(count,1),matches=int(hits),
                mean_abs_d_A=error/max(hits,1),targets=int(count),predictions=int(pred))


def subset(file):
    with np.load(file) as s:
        m=json.loads(str(s['metadata']))
        ar=s['labels']
    return np.array([r['axis'] for r in m]),(ar.max(-1)>0).all(1),m


def metrics(name):
    return json.loads((RUN/(name+'-test.json')).read_text())


def scores(name):
    return np.load(RUN/(name+'-scores.npz'))


def csv_out(file,rows):
    with (HERE/file).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def interval(a,b):
    # Re-use the same sampled structures in both arms. Never resample individual peaks or frames.
    rng=np.random.default_rng(832)
    def statistic(x):
        x=x.reshape(len(x),-1,6).sum(1)
        return x[:,[0,1,2,3,4]]
    a,b=statistic(a),statistic(b)
    def compute(x):
        return np.stack([-10*np.log10(np.maximum(1e-14,x[...,0])),x[...,1],
                         x[...,4]/np.maximum(x[...,2],1),x[...,4]/np.maximum(x[...,3],1)],axis=-1)
    point=compute(a.sum(0))-compute(b.sum(0))
    diffs=[]
    for i in range(50):
        idx=rng.integers(len(a),size=(100,len(a)))
        diffs.append(compute(a[idx].sum(1))-compute(b[idx].sum(1)))
    limits=np.percentile(np.concatenate(diffs),[2.5,97.5],axis=0)
    return point,limits


def summarize():
    table=[];paths=[];mno=[];effects=[]
    def compare(test,axis,n1,n2,a,b):
        nframes=int(a.size/(len(a)*6))
        assert a.shape==b.shape
        v,ci=interval(a,b)
        v[1]/=len(a)*nframes
        ci[:,1]/=len(a)*nframes
        for j,k in enumerate(['psnr','ssim','recall','precision']):
            effects.append(dict(test=test,axis=axis,first=n1,second=n2,metric=k,n=len(a),
                                delta=v[j],low=ci[0,j],high=ci[1,j]))
    recon={}
    for n in VAE:
        s=metrics(n)
        with scores(n) as z:
            for title,mask in [('reconstruction',np.ones(len(z['live']),bool)),('nonempty',z['live'])]:
                x=z['quality'][mask]
                val=score(x)
                for k,v in s[title].items():assert np.isclose(val[k],v)
                table.append(dict(name=n,subset=title,epoch=s['epoch'],**val,**s['boundary_ratio'],**s['latent']))
            recon[n]=z['quality'][z['live']]
    for a,b in [('physical','matched'),('refined','reference'),('refined','physical'),('reference','matched')]:
        compare('reconstruction','nonempty',a,b,recon[a],recon[b])
    def add_mno(group,n,z,key):
        for i,k in enumerate(['M1','M3']):
            for r in range(4):
                for f,scale in enumerate([.97,.985,1,1.015,1.03]):
                    y=z[key][r,f,i]
                    mno.append(dict(test=group,method=n,window=k,beam=715001+r,factor=scale,
                                    reference_A=z['mno_reference'][r,f,i],prediction_A=y if np.isfinite(y) else ''))
    for group,file in GROUPS.items():
        axes,live,meta=subset(file)
        rows={}
        for n in PATH:
            with scores(n) as z:
                rows[n]=z[group]
                if group=='novel':add_mno('two',n,z,'mno')
        for axis in AXES:
            use=(axes==axis)&live
            for n,v in rows.items():
                for label,idx in [('all',axes==axis),('nonempty',use)]:
                    result=score(v[idx])
                    s=metrics(n)[group][axis+('_nonempty' if label=='nonempty' else '')]
                    for k in ['psnr','ssim','recall','precision','matches']:assert np.isclose(result[k],s[k])
                    paths.append(dict(test='two',group=group,axis=axis,method=n,subset=label,
                                      structures=int(idx.sum()),**result))
            if group=='novel':
                for a,b in [('physical','matched'),('refined','reference'),('refined','blend'),
                            ('refined-bridge','refined'),('refined-transport','refined'),
                            ('refined-bridge','reference-bridge'),('refined-transport','registration')]:
                    compare('two',axis,a,b,rows[a][use],rows[b][use])
    for n in MAIN:
        with scores(n+'-action') as z:
            for method in ['unchanged','learned','isotropic_warp']:
                add_mno('one',n+'-'+method,z,method+'_mno')
            for axis in AXES:
                use=(axes==axis)&live
                for method in ['unchanged','learned','isotropic_warp']:
                    if method=='isotropic_warp' and axis=='a-only':continue
                    for label,idx in [('all',axes==axis),('nonempty',use)]:
                        result=score(z[method][idx])
                        s=metrics(n+'-action')[method][axis+('_nonempty' if label=='nonempty' else '')]
                        for k in ['psnr','ssim','recall','precision','matches']:assert np.isclose(result[k],s[k])
                        paths.append(dict(test='one',group='novel',axis=axis,method=n+'-'+method,subset=label,
                                          structures=int(idx.sum()),**result))
                    if method!='unchanged':
                        compare('one',axis,n+'-'+method,n+'-unchanged',z[method][use],z['unchanged'][use])
    csv_out('reconstruction.csv',table)
    csv_out('paths.csv',paths)
    csv_out('mno.csv',mno)
    csv_out('intervals.csv',effects)
    print(len(table),'reconstruction rows,',len(paths),'path rows,',len(effects),'paired comparisons')


if __name__=='__main__':summarize()
