"""Check the package offline using just NumPy, PyTorch and the accompanying files."""
import argparse
import json
import numpy as np
import torch

from sweep import DetectorBasis, load_model, read as load_checkpoint, line
from summarize import ALL,HERE,MODELS,OUT,ROOT,references,scores,read


@torch.inference_mode()
def verify(partial=False):
    torch.set_num_threads(4)
    with np.load(ROOT/'geometry.npz') as g:
        split=g['split']
        groups={s:set(g['keys'][split==s]) for s in np.unique(split)}
        assert sum(len(v) for v in groups.values())==len(set(g['keys']))==20005
        assert len(groups['test'])==2035 and len(groups['control'])==1
    with np.load(ROOT/'run/basis.npz') as b:
        assert set(b['training_keys'])<=groups['train']
    with np.load(ROOT/'run/codec/shape-bank.npz') as c:
        bins=c['pixel_bin']
    with np.load(ROOT/'run/train-series.npz') as f:
        keys={x['key'] for x in json.loads(str(f['metadata']))}
        assert len(keys)==640 and keys<=groups['train']
        assert (f['labels'].max(-1)>0).all(1).sum()==562
    examples={}
    used=set()
    for part,size in [('old',80),('fresh',160)]:
        ar,meta,axes,active=references(part)
        keys={x['key'] for x in meta}
        assert len(keys)==size and keys<=groups['test'] and keys.isdisjoint(used)
        used.update(keys)
        assert not any(k.endswith(('/mp-1017627','/mp-1006256')) for k in keys)
        assert ar.shape==(size,5,1242) and np.isfinite(ar).all() and ar.min()>=0 and ar.max()==1
        examples[part]=(axes,active)
        print(part,len(keys),'distinct test subjects,', int(active.sum()),'complete')
    basis=DetectorBasis.load(ROOT/'run/basis.npz','cpu')
    x=torch.from_numpy(ar[0,[0,4]][:,bins]).float().unsqueeze(1)
    t=torch.tensor([.25,.5,.75])[None,:,None]
    count=0
    for name in ALL:
        if partial and not (OUT/(name+'-metrics.json')).exists():
            continue
        result=read(name)
        with scores(name) as a:
            for part,(axes,active) in examples.items():
                values=a[part]
                assert np.isfinite(values).all() and values.shape==(len(axes),3,6)
                for axis in ['isotropic','a-only']:
                    for suffix in ['','_nonempty']:
                        use=(axes==axis)&(active if suffix else True)
                        m=values[use].reshape(-1,6)
                        data=result[part][axis+suffix]
                        assert len(m)==data['n'] and use.sum()==data['structures']
                        assert np.isclose(-10*np.log10(m[:,0].mean()),data['psnr'])
                        assert np.isclose(m[:,1].mean(),data['ssim'])
                        ref,pred,hit,err=m[:,2:].sum(0)
                        assert hit==data['matches'] and hit<=min(ref,pred)
                        assert np.isclose(hit/max(1,pred),data['precision'])
                        assert np.isclose(hit/max(1,ref),data['recall'])
                        assert np.isclose(err/max(1,hit),data['mean_abs_d_A'])
            for mode in ('mno','tracked'):
                for j,key in enumerate(('M1','M3')):
                    trace=a[mode][:,:,j]
                    error=np.abs(trace[:,1:-1]-a['mno_reference'][:,1:-1,j])
                    stat=result[mode][key]
                    assert stat['paired']==np.isfinite(error).sum()
                    assert np.isclose(stat['mae'],np.nanmean(error))
                    assert stat['increasing']==int(np.sum((np.diff(trace,axis=1)>0).all(1)))
            if name not in MODELS:
                continue
            assert len(a['quality'])==2035 and int(a['live'].sum())==1846
            assert a['live'][a['tsne_rows']].all() and a['tsne'].shape==(1000,2)
            for key,vals in [('reconstruction',a['quality']),('nonempty',a['quality'][a['live']])]:
                assert len(vals)==result[key]['n']
                assert np.isclose(-10*np.log10(vals[:,0].mean()),result[key]['psnr'])
                assert np.isclose(vals[:,1].mean(),result[key]['ssim'])
            path=OUT/(name+'.pt')
            history=[json.loads(r) for r in path.with_suffix('.jsonl').read_text().splitlines()]
            assert [r['epoch'] for r in history]==list(range(1,81))
            ckpt=load_checkpoint(path,'cpu')
            assert ckpt['epoch']==80 and name==f"{ckpt['arm']}-{ckpt['width']}-s{ckpt['seed']}"
            model,mean,sd=load_model(path)
            assert sum(v.numel() for v in model.parameters())==result['parameters']
            args=basis,mean,sd
            code=model.encode_image(x,*args)[0]
            z=line(code[None],t)[0]
            recovered=model.decode_image(z,*args)[:,0].numpy()
            peak_error=np.abs(recovered-a['fresh_examples'][0][:,bins]).max()
            assert peak_error<.001,(name,peak_error)
            count+=1
            print(name, 'example CPU vs CUDA max difference',round(float(peak_error),7))
    if not partial:
        assert count==21
        assert read('plain-320-s4070')['previous_max_delta']<1e-5
    print(count,'checkpoints passed.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    verify(parser.parse_args().partial)
