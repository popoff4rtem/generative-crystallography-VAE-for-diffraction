"""Aggregate evaluations and paired (whole trajectories, never individual frames) intervals."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'results'
WIDTHS=(128,256,320,512,640)
AXES=('isotropic','a-only')
def run(arm,width,seed=4070):
    return f'{arm}-{width}-s{seed}'
PRIMARY=[run(a,w) for a in ('plain','motion','extra') for w in WIDTHS]
REPEATS=[run('plain',w,s) for s in (4071,4072) for w in (320,640)]
STRENGTH=[run(s,320) for s in ('strong5','strong50')]
MODELS=PRIMARY+STRENGTH+REPEATS
ALL=MODELS+['blend','registration']


def references(split):
    f=ROOT/'run'/'test-series.npz' if split=='old' else HERE/'fresh.npz'
    with np.load(f) as a:
        meta=json.loads(str(a['metadata']))
        axes=np.asarray([r['axis'] for r in meta])
        complete=(a['labels'].max(-1)>0).all(1)
        return a['labels'],meta,axes,complete


def table(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read(name):
    return json.loads((OUT/(name+'-metrics.json')).read_text())


def scores(name):
    return np.load(OUT/(name+'-scores.npz'))


def ci(delta,ids):
    lo,hi=np.quantile(delta[ids].mean(1),[.025,.975])
    return [float(delta.mean()),float(lo),float(hi)]


def paired(names,split):
    _,meta,axes,active=references(split)
    results={}
    pairs=[(run('plain',640,s),run('plain',320,s)) for s in (4070,4071,4072)]
    for w in WIDTHS:
        pairs.extend([(run('plain',w),'blend'),(run('motion',w),run('plain',w)),
                      (run('motion',w),run('extra',w))])
    pairs += [(v,run('plain',320)) for v in STRENGTH+['registration']]
    matrices={}
    for name in names:
        with scores(name) as a:
            matrices[name]=a[split]
    for axis in AXES:
        mask=(axes==axis)&active
        ids=np.random.default_rng(4118).integers(int(mask.sum()),size=(5000,int(mask.sum())))
        for left,right in pairs:
            if left not in matrices or right not in matrices:
                continue
            a,b=(matrices[n][mask] for n in (left,right))
            assert np.array_equal(a[:,:,2],b[:,:,2])
            denom=a[:,:,2].sum(1)
            recall=(a[:,:,4]-b[:,:,4]).sum(1)
            den=denom[ids].sum(1)
            rd=recall[ids].sum(1)/np.maximum(den,1)
            ratio=[float(recall.sum()/max(1,denom.sum())),*np.quantile(rd,[.025,.975]).tolist()]
            ssim=ci((a[:,:,1]-b[:,:,1]).mean(1),ids)
            results.setdefault(axis,{})[left+' vs '+right]=dict(ssim=ssim,recall=ratio)
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    opt=parser.parse_args()
    names=[k for k in ALL if (OUT/(k+'-metrics.json')).exists()]
    if not opt.partial:
        assert names==ALL, set(ALL)-set(names)
    rows=[];motion=[];traces=[];per_width=[]
    with np.load(ROOT/'run'/'mno-controls.npz') as z:
        factors=z['scale']
    sample=None
    for name in names:
        x=read(name)
        lat=x.get('latent',{})
        row=dict(model=name,parameters=x.get('parameters'),psnr=x.get('reconstruction',{}).get('psnr'),
                 ssim=x.get('reconstruction',{}).get('ssim'),psnr_nonempty=x.get('nonempty',{}).get('psnr'),
                 ssim_nonempty=x.get('nonempty',{}).get('ssim'))
        for field in ('rho','shuffle','neighbor_physical_distance_ratio','knn_components','largest_component',
                      'projected_w1','gaussian_floor','effective_rank','covariance_error','active_latent_dims'):
            row[field]=lat.get(field)
        row['gaussian_rank']=lat.get('normal_reference',{}).get('effective_rank')
        for field in ['mno','tracked']:
            for key,summary in x[field].items():
                row.update({field+'_'+key+'_'+k:v for k,v in summary.items()})
        rows.append(row)
        for split in ['old','fresh']:
            for group,data in x[split].items():
                motion.append(dict(model=name,series=split,subset=group,**data))
        with scores(name) as s:
            if sample is None:
                sample=s['mno_reference']
            assert np.array_equal(sample,s['mno_reference'])
            for field in ['mno','tracked']:
                for i,series in enumerate(s[field]):
                    for j,(scale,(m1,m3)) in enumerate(zip(factors,series)):
                        traces.append(dict(model=name,algorithm=field,beam=715001+i,scale=scale,
                                           reference_M1=sample[i,j,0],reference_M3=sample[i,j,1],
                                           M1=m1 if np.isfinite(m1) else '',M3=m3 if np.isfinite(m3) else ''))
    for width in (320,640):
        candidates=[run('plain',width,seed) for seed in (4070,4071,4072)]
        if all(n in names for n in candidates):
            stats=[read(n) for n in candidates]
            for metric,vals in [('psnr',[a['reconstruction']['psnr'] for a in stats]),
                                ('ssim',[a['reconstruction']['ssim'] for a in stats]),
                                ('trajectory_ssim',[a['fresh']['isotropic_nonempty']['ssim'] for a in stats]),
                                ('trajectory_recall',[a['fresh']['isotropic_nonempty']['recall'] for a in stats])]:
                per_width.append(dict(width=width,metric=metric,mean=np.mean(vals),sd=np.std(vals,ddof=1),
                                      minimum=min(vals),maximum=max(vals)))
    table(HERE/'metrics.csv',rows)
    table(HERE/'paths.csv',motion)
    table(HERE/'mno.csv',traces)
    if per_width:table(HERE/'initializations.csv',per_width)
    pairs={split:paired(names,split) for split in ('old','fresh')}
    (HERE/'intervals.json').write_text(json.dumps(pairs,indent=2,allow_nan=False)+'\n')
    print(len(names),'experiments and controls')
    for axis in AXES:
        print(axis,pairs['fresh'][axis].get('plain-640-s4070 vs plain-320-s4070'))


if __name__=='__main__':
    main()
