"""Condition features from untransported crystal reflection tables, without detector labels."""
import gzip
import json
import io
import tarfile
import sys
import hashlib
from pathlib import Path
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
if (Path.cwd()/'extension-10k/deps').is_dir():
    sys.path.insert(0,str(Path.cwd()/'extension-10k/deps'))
import numpy as np

def features(table,d):
    power=table[:,3]*table[:,5]
    inside=(table[:,4]>=d[0])&(table[:,4]<=d[-1])&(power>0)
    tab,power=table[inside],power[inside]
    bins=np.rint((tab[:,4]-d[0])/(d[1]-d[0])).astype(int).clip(0,len(d)-1)
    stick=np.bincount(bins,weights=power,minlength=len(d))
    stick=np.uint8(np.rint(255*np.sqrt(stick/max(stick.max(),1e-20))))
    top=np.argsort(-power,kind='stable')[:16]
    tokens=np.zeros((16,5),np.float32)
    if len(top):
        tokens[:len(top)]=np.column_stack([tab[top,4]/8,np.sqrt(power[top]/power[top[0]]),tab[top,:3]/12])
    return stick,tokens

def main():
    directory=Path(sys.argv[1]).resolve()
    target=Path(sys.argv[2])
    gpu=directory/'gpu-render'
    path=directory/'extension-10k' if (directory/'extension-10k').is_dir() else gpu/'extension-10k'
    sys.path[:0]=[str(path),str(gpu),str(gpu/'native')]
    from prepare_powders import prepare
    catalog=path/('results' if (path/'results/shape-bank.npz').exists() else 'combined')
    with np.load(catalog/'shape-bank.npz') as z:
        keys=z['record_key'][z['channel']=='I']
        d=z['d_A']
    with gzip.open(catalog/'conditions.jsonl.gz','rt') as f: rows={r['record_key']:r for r in map(json.loads,f)}
    lookup={(rows[k]['phase'],rows[k]['id']):i for i,k in enumerate(keys)}
    grids=np.zeros((len(keys),len(d)),np.uint8)
    peaks=np.zeros((len(keys),16,5),np.float32)
    filled=set()
    regenerated_different=[]
    def put(i,raw,regenerated=False):
        if hashlib.sha256(raw).hexdigest()!=rows[keys[i]]['laz_sha256']:
            if not regenerated: raise ValueError(f'Archived LAZ checksum: {keys[i]}')
            regenerated_different.append(str(keys[i]))
        grids[i],peaks[i]=features(np.loadtxt(io.BytesIO(raw),ndmin=2),d)
        filled.add(i)
    for folder in ('prepared','supplement','magnetic'):
        with tarfile.open(gpu/folder/'nuclear-inputs.tar.gz','r|gz') as f:
            for m in f:
                k=('ordered_total' if folder=='magnetic' else 'nuclear_static',Path(m.name).stem)
                if k in lookup:put(lookup[k],f.extractfile(m).read())
    put(lookup['ordered_total','control-MnO'],(directory/'magnetic-mno/MnO_2K.laz').read_bytes())
    print('archived input structures',len(filled),flush=True)
    const=json.loads((path/'neutron-constants.json').read_bytes())
    with gzip.open(path/'structures.jsonl.gz','rt') as f:
        for j,r in enumerate(map(json.loads,f)):
            c=r['condition']
            assert hashlib.sha256(r['cif'].encode()).hexdigest()==rows[keys[lookup[c['phase'],c['id']]]]['cif_sha256']
            raw,status,_=prepare({'id':c['id'],'cif':r['cif']},c,.55,const)
            assert status=='ready_nuclear'
            put(lookup[c['phase'],c['id']],raw,regenerated=True)
            if (j+1)%2000==0:print('extension',j+1,flush=True)
    assert len(filled)==len(keys)
    target.with_suffix('.audit.json').write_text(json.dumps(dict(records=len(keys),regenerated=10000,regenerated_laz_byte_mismatches=regenerated_different)))
    np.savez_compressed(target,keys=keys,grid=grids,tokens=peaks)
if __name__=='__main__':main()
