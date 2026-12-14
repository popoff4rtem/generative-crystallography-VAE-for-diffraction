"""Offline checks on the Git checkout or the standalone archive. No CUDA, no internet."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from fit import restore,posterior,PROJECT
from infer import two_maps,read_map
from strain import load_action,move
from summarize import RUN,HERE,MAIN,VAE,GROUPS,PATH,AXES,score,scores,metrics,subset


def check_data():
    m=json.loads((HERE/'inputs.json').read_text())
    for file,h in m['files'].items():
        assert hashlib.sha256((HERE/file).read_bytes()).hexdigest()==h,file
    g=np.load(PROJECT/'geometry.npz')
    allowed={kind:set(g['keys'][g['split']==kind]) for kind in ['train','validation','test']}
    assert [len(k) for k in allowed.values()]==[15955,2014,2035]
    paths={k:PROJECT/'run'/(k+'-series.npz') for k in ['train','validation']}
    all_keys=set()
    for name,file in {**paths,**GROUPS}.items():
        axes,live,meta=subset(file)
        ids={r['key'] for r in meta}
        assert len(ids)==len(meta) and ids<=allowed[name if name in paths else 'test']
        assert all_keys.isdisjoint(ids)
        all_keys.update(ids)
        assert live.sum()==dict(train=562,validation=71,old=67,fresh=140,novel=144)[name]
        if name=='novel':
            assert len(ids)==160 and (live&(axes=='isotropic')).sum()==68
    with np.load(HERE/'novel.npz') as s,np.load(PROJECT/'run/codec/shape-bank.npz') as codec:
        for i,k in [(0,'left'),(2,'center'),(4,'right')]:
            assert np.array_equal(s['labels'][0,i][codec['pixel_bin']],np.load(HERE/(k+'.npz'))['shape_map'])
    print('Checksums, data splits, 1,120 unique trajectory keys and detector examples OK')


def check_metrics():
    for name in PATH:
        s=metrics(name)
        with scores(name) as a:
            for group,file in GROUPS.items():
                axes,live,_=subset(file)
                assert a[group].shape==(len(axes),3,6)
                for ax in AXES:
                    for mask,suffix in [(axes==ax,''),((axes==ax)&live,'_nonempty')]:
                        x=score(a[group][mask])
                        for k in ['n','psnr','ssim','matches','recall','precision','mean_abs_d_A']:
                            assert np.isclose(x[k],s[group][ax+suffix][k]),(name,group,k)
            if name in VAE:
                assert a['quality'].shape==(2035,6) and a['live'].sum()==1846
                for title,mask in [('reconstruction',slice(None)),('nonempty',a['live'])]:
                    row=score(a['quality'][mask])
                    for k,v in s[title].items():assert np.isclose(row[k],v)
            if name in MAIN:
                assert a['tsne'].shape==(1000,2) and np.isfinite(a['tsne']).all()
                with scores(name+'-action') as b:
                    for method in ['unchanged','learned','isotropic_warp']:
                        assert b[method].shape==(160,4,6)
                        for ax in AXES:
                            y=score(b[method][(axes==ax)&live])
                            for k in ['psnr','ssim','matches','recall','precision']:
                                assert np.isclose(y[k],metrics(name+'-action')[method][ax+'_nonempty'][k])
            for i,k in enumerate(['M1','M3']):
                x=a['mno'][:,:,i]
                err=abs(x[:,1:4]-a['mno_reference'][:,1:4,i])
                assert s['mno'][k]['paired']==np.isfinite(err).sum()
                if np.isfinite(err).any():assert np.isclose(s['mno'][k]['mae'],np.nanmean(err))
                assert s['mno'][k]['increasing']==(np.diff(x,axis=1)>0).all(1).sum()
    print('Reconstruction, 3 trajectory sets, peak positions and single-map controls OK')


@torch.inference_mode()
def check_models():
    torch.set_num_threads(3)
    left,center,right=[read_map(HERE/(n+'.npz'),'cpu') for n in ('left','center','right')]
    for name in VAE:
        model,c=restore(RUN/(name+'.pt'))
        model.eval()
        hist=[json.loads(line) for line in (RUN/(name+'.jsonl')).read_text().splitlines()]
        assert len(hist)==c['epochs'] and c['epoch']==min(hist,key=lambda h:h['validation_mse'])['epoch']
        assert c['epoch']==metrics(name)['epoch']
        assert sum(p.numel() for p in model.parameters())==1255724
        u,w,v=posterior(model,torch.cat([left,center,right]))[0].chunk(3)
        assert u.shape==(1,4,32,32) and model.decode(u).shape==left.shape
        if name not in MAIN:continue
        parent=restore(RUN/c['start'])[1]
        for k,t in c['model'].items():
            if not k.startswith('decoder.'):assert torch.equal(t,parent['model'][k]),k
        for op in ('bridge','action'):
            snap=torch.load(RUN/(name+'-'+op+'.pt'),map_location='cpu',weights_only=True)
            steps=json.loads((RUN/(name+'-'+op+'.json')).read_text())
            assert snap['source']==name and snap['step']==min(steps,key=lambda h:h['val'])['step']
        for method,suffix in [('line',''),('learned','-bridge'),('transport','-transport')]:
            z=two_maps(model,u,v,method,[0,.25,.5,.75,1],RUN/(name+'-bridge.pt'))
            assert torch.equal(z[:1],u) and torch.equal(z[-1:],v)
            y=model.decode(z[1:-1]).clamp(0,1)[:,0].numpy()
            with scores(name+suffix) as a:
                mae=np.abs(y-a['isotropic_maps'].astype('f')).mean()
                assert mae<.003,(name,method,mae)
            print(name,method,'CPU vs CUDA example MAE',round(float(mae),6))
        net=load_action(RUN/(name+'-action.pt'),'cpu')
        assert torch.equal(w,move(model,w,w.new_zeros(1),w.new_zeros(1),net))
        if name=='refined':
            s=w.new_tensor([-.04,-.02,.02,.04])
            z=move(model,w.expand(4,-1,-1,-1),s,torch.zeros_like(s),net)
            with scores(name+'-action') as a:
                y=model.decode(z).clamp(0,1)[:,0].numpy()
                assert np.abs(y-a['learned_isotropic'].astype('f')).mean()<.003
    print('Five VAE snapshots, four auxiliary networks, frozen encoders, validation selection and CPU replay OK')


if __name__=='__main__':
    check_data()
    check_metrics()
    check_models()
