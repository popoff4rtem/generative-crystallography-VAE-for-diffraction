"""Compact lossless record of the 900 repeat maps, using the released detector basis."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

BASE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(BASE))
from generator import Generator
from fit import CACHE

def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a,dtype='<f4')).cast('B')).hexdigest()

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--record',action='store_true');p.add_argument('--out',type=Path)
    args=p.parse_args()
    if not args.record and args.out is None:p.error('supply --out DIRECTORY or --record')
    artifact=Path(__file__).resolve().parent
    g=Generator();torch.set_num_threads(4)
    cfg=json.loads((BASE/'strong/selection.json').read_text())['dit']
    keys=np.load(CACHE/'basis.npz')['keys'][g.split=='test']
    labels=g.labels[g.split=='test']
    cond=tuple(item[labels] for item in g.condition([g.records[c] for c in g.classes]))
    assert torch.allclose(cond[2],torch.ones(len(keys)))
    seeds=[941,1429,2027,3221,4409]
    saved=artifact/'test-coefficients.npz'
    if args.record:
        g.dit.load_state_dict(torch.load(artifact/'physical-dit-4070.pt',weights_only=True))
        rows=[];hashes=[]
        decoder=g.net.decode
        def capture(z,c):
            coeff=decoder(z,c);rows.append(coeff.numpy().copy());return coeff
        g.net.decode=capture
        for seed in seeds:
            native=g.draw(cond,seed,'dit',*cfg,native=True)
            hashes.append(digest(native[:,0].numpy()))
        np.savez_compressed(saved,coef=np.stack(rows),native_sha256=hashes,keys=keys,seeds=seeds)
    bundle=np.load(saved)
    assert np.array_equal(bundle['keys'],keys)
    for coef,seed,expected in zip(bundle['coef'],bundle['seeds'],bundle['native_sha256']):
        rng=torch.Generator().manual_seed(int(seed))
        torch.randn((len(keys),16),generator=rng)
        pred=torch.from_numpy(coef)@g.basis+g.center+cond[1]@g.bias
        texture=torch.randn(pred.shape,generator=rng)
        native=(pred*cfg[2]+cfg[1]*(cond[1]@g.rms)*texture).clamp(0,1).reshape(-1,250,480)
        actual=digest(native.numpy())
        if actual!=expected:raise RuntimeError(f'Local numeric kernel differs for seed {seed}: {actual} vs {expected}')
        if args.out:
            args.out.mkdir(exist_ok=True,parents=True);np.save(args.out/f'seed-{seed}.npy',native.numpy())
if __name__=='__main__':main()
