"""Aggregate independent structure scores and paired percentile intervals without re-running CUDA."""
import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE/'run'
ARMS=['control','probe_serial','parallel','serial','strong']
TITLES=['Параллельно, без градиента','По очереди, без градиента',
        'Параллельно, совместно','По очереди, совместно','Параллельно, вес ×10']


def load(name):
    with np.load(RUN/(name+'-scores.npz')) as x:return dict(x)


def read(name):
    return json.loads((RUN/(name+'.json')).read_text())


def export(file,rows):
    with (HERE/file).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def recall(data):
    return data[...,4].sum()/max(1,data[...,2].sum())


def bootstrap(a,b):
    # Rows are structures. Two-column entries are numerator and denominator for a pooled score.
    assert a.shape==b.shape
    rng=np.random.default_rng(7460)
    def statistic(x):
        if a.ndim==1:return x.mean(-1)
        return x[...,0].sum(-1)/np.maximum(x[...,1].sum(-1),1)
    batches=[]
    for j in range(50):
        ix=rng.integers(len(a),size=(100,len(a)))
        batches.append(statistic(a[ix])-statistic(b[ix]))
    lo,hi=np.percentile(np.concatenate(batches),[2.5,97.5])
    return dict(n=len(a),difference=statistic(a)-statistic(b),low=lo,high=hi)


def measure(x):
    errors=abs(x['gold']-x['estimate'])
    rel=100*errors[:,:3]/x['gold'][:,:3]
    assert x['real'].shape==(68,5,3)
    response=x['real'][:,[0,1,3,4],:]
    targets=np.array([.96,.98,1.02,1.04])[None,:,None]
    def counts(y):return x[y].sum(1)[:,[4,2]]
    return dict(length_pct=rel.mean(1),angle_deg=errors[:,3:].mean(1),
                all_lengths_5pct=(rel<5).all(1).astype(float),
                all_six=((rel<5).all(1)&(errors[:,3:]<3).all(1)).astype(float),
                ssim=x['reconstruction'][:,1],interpolation_iso=counts('isotropic'),
                interpolation_a=counts('a-only'),modified=counts('edit'),unchanged=counts('static'),
                observed_scale_error_pp=100*np.abs(response-targets).mean((1,2)),
                observed_sign=(np.sign(response-1)==np.sign(targets-1)).mean((1,2)),
                edit_goal_error_pp=100*np.abs(x['goal_ratio']-1).mean((1,2)),
                reencoded_error_pp=100*np.abs(x['cycle']-targets).mean((1,2)),
                latent_cosine=x['cosine'].mean(1))


def main():
    rows=[];effects=[];detail=[];all_metrics={}
    for arm in ARMS:
        x=load(arm)
        m=read(arm)
        assert np.isfinite(x['estimate']).all() and len(x['estimate'])==1846
        if arm=='control':gold=x['gold'];keys=x['keys']
        assert np.array_equal(x['gold'],gold) and np.array_equal(x['keys'],keys)
        stats=measure(x)
        all_metrics[arm]=stats
        row=dict(arm=arm)
        for k,v in stats.items():row[k]=v.mean() if v.ndim==1 else v[:,0].sum()/v[:,1].sum()
        assert np.isclose(row['length_pct'],m['prediction']['length_percent'])
        assert np.isclose(row['angle_deg'],m['prediction']['angle_deg'])
        assert np.isclose(row['ssim'],m['quality']['ssim'])
        assert np.isclose(row['edit_goal_error_pp'],m['edit_readout']['error_pp'],atol=1.e-6)
        assert np.isclose(row['modified'],m['edit']['recall'])
        assert np.isclose(row['unchanged'],m['static']['recall'])
        row.update(rho=m['latent']['rho'],rho_shuffle=m['latent']['shuffle'],
                   w1=m['latent']['projected_w1'],normal_floor=m['latent']['gaussian_floor'],
                   psnr=m['quality']['psnr'],components=m['latent']['knn_components'])
        rows.append(row)
        for i,k in enumerate(['a','b','c','alpha','beta','gamma']):
            diff=abs(x['estimate'][:,i]-gold[:,i])
            detail.append(dict(arm=arm,target=k,mae=diff.mean(),median=np.median(diff),
                               baseline_mae=m['median']['mae'][i],p90=np.percentile(diff,90)))
        effects.append(dict(first=arm+'-edit',second=arm+'-static',metric='recall',
                            **bootstrap(stats['modified'],stats['unchanged'])))
    for a,b in [('parallel','control'),('serial','probe_serial'),('serial','parallel'),('strong','parallel')]:
        for k in all_metrics[a]:
            effects.append(dict(first=a,second=b,metric=k,
                                **bootstrap(all_metrics[a][k],all_metrics[b][k])))
    for name in ['paired','paired_readout']:
        x=load(name)
        m=read(name)
        assert np.isclose(recall(x['scores']),m['recall'])
        assert np.isclose(np.abs(x['goal_ratio']-1).mean()*100,m['error_pp'])
        all_metrics[name]=dict(modified=x['scores'].sum(1)[:,[4,2]],
            ssim=x['scores'][:,:,1].mean(1),cosine=x['cosine'].mean(1))
        effects.append(dict(first=name,second='parallel-edit',metric='recall',
                **bootstrap(all_metrics[name]['modified'],all_metrics['parallel']['modified'])))
    for k in ['modified','ssim','cosine']:
        effects.append(dict(first='paired_readout',second='paired',metric=k,
                **bootstrap(all_metrics['paired_readout'][k],all_metrics['paired'][k])))
    export('summary.csv',rows)
    export('intervals.csv',effects)
    export('errors.csv',detail)
    print('Verified',len(rows),'arms,',len(gold),'test maps,',len(effects),'intervals')


if __name__=='__main__':main()
