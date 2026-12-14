"""Render additional trajectories from test structures outside the two earlier trajectory sets."""
import argparse
import gzip
import json
import sys
import os
from pathlib import Path
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    root=opt.root.resolve()
    extension=root/'extension-10k' if (root/'extension-10k').exists() else root/'gpu-render/extension-10k'
    native=root/'gpu-render/native'
    sys.path[:0]=[str(extension/'deps'),str(extension),str(native),str(root),str(root/'gpu-render')]
    import numpy as np
    import gemmi
    from prepare_powders import prepare
    from cuda_backend import Cuda
    from physics import material,score
    from run_native import digest
    from peak_shapes import generative_target
    from d_intervals import geometry
    constants=json.loads((extension/'neutron-constants.json').read_bytes())
    with gzip.open(extension/'structures.jsonl.gz','rt') as f:
        rows=[r for r in map(json.loads,f) if r['condition']['id'] not in {'mp-1017627','mp-1006256'}]
    checks=json.loads((native/'beam-sha256.json').read_bytes())
    def beam(k):
        path=native/'beams'/f'beam-{k}.npz'
        assert digest(path)==checks[str(k)]
        with np.load(path) as a:return a['rays']
    compiled=Cuda((native/'powder.cu').read_bytes())
    ref=compiled.run(715000,beam(715000),13579,material((root/'magnetic-mno/MnO_2K.laz').read_bytes()))[0]
    with np.load(root/'magnetic-mno/four-runs.npz') as f:assert score(np.stack(list(f.values())),ref)['pass']
    with np.load(root/'map-vae-v2/run/test-series.npz') as prev:
        blocked={m['key'] for m in json.loads(str(prev['metadata']))}
    assert len(blocked)==80
    with np.load(root/'map-vae-v2/capacity/fresh.npz') as prev:
        blocked.update(m['key'] for m in json.loads(str(prev['metadata'])))
    assert len(blocked)==240
    rng=np.random.default_rng(61414)
    beams={i:beam(i) for i in [715002]}
    d,bins=geometry((512,512),bin_centers=True)
    index=np.where(np.isfinite(d)&(d<=7.5),bins+1,0)
    # Choose examples before transport and store the exact same label codec used in the public dataset.
    for subset,size,beam_id in [('test',160,715002)]:
        group=[r for r in rows if r['condition']['split']==subset and r['condition']['record_key'] not in blocked]
        chosen=rng.choice(len(group),size=size,replace=False)
        maps=[];meta=[]
        for j,k in enumerate(chosen):
            r=group[k];c=r['condition']
            axis='isotropic' if j%2==0 else 'a-only'
            span=.04
            seed=797000+int(k)
            trajectory=[]
            for factor in np.linspace(1-span,1+span,5):
                cell=list(c['cell_A_deg'])
                for i in range(3 if axis=='isotropic' else 1):cell[i]*=factor
                doc=gemmi.cif.read_string(r['cif']);block=doc.sole_block()
                for i,n in enumerate('abc'):block.set_pair('_cell_length_'+n,str(cell[i]))
                block.set_pair('_cell_volume',str(gemmi.UnitCell(*cell).volume))
                payload,ready,_=prepare({'id':c['id'],'cif':doc.as_string()},c,.55,constants)
                assert ready=='ready_nuclear'
                image=compiled.run(beam_id,beams[beam_id],seed,material(payload))[0]
                target,_,profile=generative_target(image.astype('f'),bin_centers=True)
                encoded=np.r_[np.float32(0.),profile.shape_unit.to_numpy(dtype='f')]
                assert np.array_equal(encoded[index],target)
                trajectory.append(encoded)
            maps.append(trajectory)
            meta.append(dict(key=c['record_key'],axis=axis,seed=seed,beam=beam_id,span=span,formula=c['formula']))
            if (j+1)%40==0:print(subset,j+1,flush=True)
        np.savez_compressed(opt.out/'novel.npz',labels=np.float32(maps),metadata=json.dumps(meta))
if __name__=='__main__':main()
