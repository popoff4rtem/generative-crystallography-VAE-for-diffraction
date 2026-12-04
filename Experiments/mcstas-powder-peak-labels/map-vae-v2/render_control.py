"""Independent native-McStas CUDA renders for reversible synthetic strains of two held-out structures."""
import argparse
import gzip
import json
import sys
import os
from pathlib import Path
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
class ReferenceCPU:
    """CPU path for the same transport kernel, used only to prepare/verify held-out controls."""
    def __init__(self,src,lib):
        import subprocess,ctypes
        subprocess.run(['clang++','-O3','-std=c++14','-DCPU_CHECK','-x','c++','-dynamiclib',str(src),'-o',str(lib)],check=True)
        self.scatter=ctypes.CDLL(str(lib)).scatter
        self.scatter.restype=None
    def run(self,beam_id,rays,seed,input_):
        import ctypes as c
        import numpy as np
        q,s,pr,m,a,inc=input_
        out=np.zeros((5,512,512))
        ptr=lambda x:c.c_void_p(x.ctypes.data)
        self.scatter(c.c_int(len(rays)),ptr(rays),c.c_uint64(seed),*[ptr(z) for z in [q,s,pr,m]],c.c_int(len(q)),c.c_double(a),c.c_double(inc),ptr(out))
        return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cpu-check-library',type=Path,help='Compile the native CPU control kernel (macOS); no learning')
    opt=parser.parse_args();root=opt.root.resolve();out=opt.out.resolve()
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
    const=json.loads((extension/'neutron-constants.json').read_bytes())
    # First lexicographic test ID in SG 221 and SG 225, with at most ten sites. No ranking by appearance.
    with gzip.open(extension/'structures.jsonl.gz','rt') as f:
        rows=[r for r in map(json.loads,f) if r['condition']['split']=='test' and len(r['condition']['species'])<=10]
    records=[min((r for r in rows if r['condition']['spacegroup_number']==sg),key=lambda r:r['condition']['id']) for sg in (221,225)]
    compiled=ReferenceCPU(native/'powder.cu',opt.cpu_check_library.resolve()) if opt.cpu_check_library else Cuda((native/'powder.cu').read_bytes())
    checks=json.loads((native/'beam-sha256.json').read_bytes())
    def beam(k):
        path=native/'beams'/f'beam-{k}.npz'
        assert digest(path)==checks[str(k)]
        with np.load(path) as a:return a['rays']
    b0=beam(715000)
    ref=compiled.run(715000,b0,13579,material((root/'magnetic-mno/MnO_2K.laz').read_bytes()))[0]
    with np.load(root/'magnetic-mno/four-runs.npz') as f:assert score(np.stack(list(f.values())),ref)['pass']
    b1=beam(715001)
    maps=[];meta=[]
    for r in records:
        c=r['condition']
        for axis in ['isotropic','a-only']:
            for factor in [.96,.98,1.,1.02,1.04]:
                cell=list(c['cell_A_deg'])
                for i in range(3 if axis=='isotropic' else 1):cell[i]*=factor
                doc=gemmi.cif.read_string(r['cif']);block=doc.sole_block()
                for i,n in enumerate('abc'):block.set_pair('_cell_length_'+n,str(cell[i]))
                block.set_pair('_cell_volume',str(gemmi.UnitCell(*cell).volume))
                payload,ready,_=prepare({'id':c['id'],'cif':doc.as_string()},c,.55,const)
                assert ready=='ready_nuclear'
                for seed in [4111,4112]:
                    image=compiled.run(715001,b1,seed,material(payload))[0]
                    target,peaks,_=generative_target(image.astype('f'),bin_centers=True)
                    maps.append(target)
                    meta.append(dict(id=c['id'],formula=c['formula'],axis=axis,factor=factor,seed=seed,cell=cell,peaks=len(peaks)))
        print(c['id'],len(meta),flush=True)
    np.savez_compressed(out,maps=np.float32(maps),metadata=json.dumps(meta),backend='CPU reference' if opt.cpu_check_library else 'RTX 4070 CUDA')
if __name__=='__main__':main()
