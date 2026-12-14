"""Verify the paired design, cell conversion and one full CPU replay per arm."""
import json
import numpy as np
import torch
from infer import predict
from cell_tokens import VIT,PROJECT,RUN,load_trial,lattice,descriptors,lengths_angles,TokenHead
from compare_tokens import load,read,ARMS,measure,recall


def verify():
    torch.set_num_threads(3)
    with np.load(PROJECT/'geometry.npz') as g:
        x=g['physical']*g['scale']+g['mean']
        test=g['keys'][g['split']=='test']
    q=torch.tensor(descriptors(PROJECT/'geometry.npz'))
    gold=np.c_[np.exp(x[:,:3]),np.degrees(np.arccos(x[:,3:]))]
    assert np.max(abs(lengths_angles(q).numpy()-gold))<1e-7
    assert (torch.linalg.det(lattice(q))>0).all()
    print(len(q),'cell roundtrips OK')
    with np.load(VIT/'novel.npz') as s,np.load(PROJECT/'run/codec/shape-bank.npz') as g:
        keys=json.loads(str(s['metadata']))
        assert len({m['key'] for m in keys})==160 and {m['key'] for m in keys}<=set(test)
        assert keys[0]['formula']=='CeMgAg' and keys[0]['axis']=='isotropic'
        center=s['labels'][0,2][g['pixel_bin']]
    with np.load(VIT/'center.npz') as s:assert np.array_equal(center,s['shape_map'])
    x=torch.tensor(center)[None,None]
    factors=x.new_tensor([.96,.98,1.,1.02,1.04])
    peak=0.
    for arm in ARMS+['paired','paired_readout']:
        raw=load(arm)
        m=read(arm)
        op=arm if arm.startswith('paired') else 'direct'
        source='parallel' if op!='direct' else arm
        if op=='direct':
            stats=measure(raw)
            assert np.isclose(stats['edit_goal_error_pp'].mean(),m['edit_readout']['error_pp'],atol=1.e-6)
            assert len(raw['keys'])==1846 and set(raw['keys'])<=set(test)
            assert np.isclose(recall(raw['edit']),m['edit']['recall'])
            if arm!='probe_serial':
                hist=[json.loads(line) for line in (RUN/(arm+'.jsonl')).read_text().splitlines()]
                assert [v['epoch'] for v in hist]==[1,2,3,4]
                assert torch.load(RUN/(arm+'.pt'),map_location='cpu',weights_only=True)['epoch']==4
        else:
            assert np.isclose(recall(raw['scores']),m['recall'])
            history=json.loads((RUN/(arm+'-history.json')).read_text())
            c=torch.load(RUN/(arm+'.pt'),map_location='cpu',weights_only=True)
            assert c['step']==min(history,key=lambda h:h['latent'])['step']
        pred=predict(x,source,factors,op)
        assert pred['latent'].shape==(5,4,32,32) and pred['maps'].shape==(5,512,512)
        assert np.isfinite(pred['maps']).all() and np.linalg.det(pred['lattice_A'])[0]>0
        assert np.allclose(pred['goal_cell'][:,:3]/pred['initial_cell'][:,:3],factors.numpy()[:,None])
        mae=np.mean(abs(pred['maps'][[0,1,3,4]]-raw['maps'].astype('f')))
        assert mae<.003,(arm,mae)
        peak=max(peak,mae)
        print(arm,'CPU vs stored GPU sample MAE',float(mae))
    assert np.array_equal(load('control')['reconstruction'],load('probe_serial')['reconstruction'])
    assert sum(p.numel() for p in TokenHead().parameters())==379128
    print('All checks passed. Maximum example MAE',peak)


if __name__=='__main__':verify()
