"""Resumable 10,000-composition extension on the validated RTX instrument."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import ctypes
import gzip
import json
from pathlib import Path
import shutil
import sys
import tarfile
import time

HERE=Path(__file__).resolve().parent
BASE=HERE.parent if (HERE.parent/'gpu-render/native').is_dir() else HERE.parents[1]
GPU=BASE/'gpu-render'
sys.path[:0]=[str(HERE/'deps'),str(HERE),str(GPU/'native'),str(GPU/'dataset'),str(GPU)]
import numpy as np
from cuda_backend import Cuda
from physics import material,score
from run_native import save_map,digest,write_json
from label_dataset import package,encoded
from prepare_powders import prepare

def read_lines(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return list(map(json.loads,f))

def write_lines(path,rows):
    tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wb') as f:
        for row in rows:f.write(encoded(row)+b'\n')
    tmp.replace(path)

def run():
    import msvcrt
    maps=HERE/'maps'
    data=HERE/'dataset'
    data.mkdir(exist_ok=True)
    (maps/'nuclear/extension').mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(HERE).free + sum(p.stat().st_size for p in data.glob('*.tar')) + sum(p.stat().st_size for p in maps.rglob('*.npz')) < 38*1024**3:
        raise OSError('Insufficient disk space for source maps and verified shards')
    lock=(HERE/'run.lock').open('a+b');lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    records=read_lines(HERE/'structures.jsonl.gz')
    prior=read_lines(GPU/'dataset/conditions.jsonl.gz')
    for field in ('id','composition_key','record_key'):
        new={r['condition'][field] for r in records}
        assert len(new)==10000 and new.isdisjoint(r[field] for r in prior)
    const=json.loads((HERE/'neutron-constants.json').read_bytes())
    native=GPU/'native'
    expected=json.loads((native/'beam-sha256.json').read_bytes())
    device=Cuda((native/'powder.cu').read_bytes())
    beams={}
    for seed,checksum in expected.items():
        path=native/'beams'/f'beam-{seed}.npz'
        assert digest(path)==checksum
        with np.load(path) as b:beams[int(seed)]=b['rays']
    control=BASE/'magnetic-mno'
    simulation=device.run(715000,beams[715000],13579,material((control/'MnO_2K.laz').read_bytes()))
    with np.load(control/'four-runs.npz') as b: result=score(np.stack(list(b.values())),simulation[0])
    assert result['pass'];write_json(HERE/'gpu-control.json',dict(result,device=device.name))
    files=[Path(__file__),Path(sys.modules['prepare_powders'].__file__),HERE/'structures.jsonl.gz',HERE/'neutron-constants.json',
           native/'powder.cu',native/'cuda_backend.py',native/'physics.py',native/'run_native.py',GPU/'dataset/label_dataset.py',
           BASE/'peak_shapes.py',BASE/'d_intervals.py',GPU/'dataset/conditions.jsonl.gz']
    plan=dict(files={p.name:digest(p) for p in files},beams=expected,ncount_per_beam=150000000,split=16,device=device.name)
    planpath=HERE/'plan.json'
    if planpath.exists() and json.loads(planpath.read_bytes())!=plan:raise ValueError('Inputs changed')
    write_json(planpath,plan)
    allrows=[];allconditions=[];shards=[]
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for start_idx in range(0,len(records),128):
            chunk=records[start_idx:start_idx+128]
            name=f'ext-{start_idx//128:04}.tar'; tarpath=data/name
            side=data/(name+'.json'); cf=data/(name+'.conditions.gz')
            keys=[r['condition']['record_key'] for r in chunk]
            if tarpath.exists() and side.exists() and cf.exists():
                info=json.loads(side.read_bytes());assert digest(tarpath)==info['sha256']
                conditions=read_lines(cf)
                with tarfile.open(tarpath) as arc: rows=[json.loads(line) for line in arc.extractfile('index.jsonl')]
            else:
                conditions=[]
                for rec in chunk:
                    c=rec['condition'].copy()
                    raw,status,_=prepare({'id':c['id'],'cif':rec['cif']},c,.55,const)
                    assert status=='ready_nuclear'
                    from hashlib import sha256
                    c['laz_sha256']=sha256(raw).hexdigest();conditions.append(c)
                    idx=int(c['id'].split('-')[1]);bank=715001+idx%4; seed=10000000+start_idx+len(conditions)
                    meta=dict(id=c['id'],formula=c['formula'],origin='extension',channel='nuclear',
                              beam_seed=bank,sample_seed=seed,laz_sha256=c['laz_sha256'],isotope_convention='elemental')
                    file=maps/(c['record_key']+'.npz')
                    if file.exists():
                        with np.load(file) as saved:assert json.loads(str(saved['metadata']))==meta
                    else: save_map(file,device.run(bank,beams[bank],seed,material(raw)),meta,False)
                mapping={c['record_key']:c for c in conditions}
                rows=package(pool,tarpath,maps,keys,mapping)
                write_lines(cf,conditions)
                info=dict(file=name,bytes=tarpath.stat().st_size,sha256=digest(tarpath),records=len(rows))
                write_json(side,info)
            assert [r['record_key'] for r in rows]==keys==[c['record_key'] for c in conditions]
            allrows.extend(dict(r,shard=name) for r in rows)
            allconditions.extend(conditions);shards.append(info)
            status=dict(rendered_and_labeled=len(allrows),total=len(records),shards=len(shards),elapsed_s=round(time.monotonic()-start,1))
            write_json(HERE/'progress.json',status);print(status,flush=True)
    write_lines(HERE/'conditions.jsonl.gz',allconditions)
    write_lines(data/'index.jsonl.gz',allrows)
    manifest=dict(records=len(allrows),shards=shards,index_sha256=digest(data/'index.jsonl.gz'),
                  splits=dict(Counter(r['split'] for r in allrows)),zero_peak_records=sum(not r['peak_count'] for r in allrows),
                  peaks=sum(r['peak_count'] for r in allrows),conditions_sha256=digest(HERE/'conditions.jsonl.gz'))
    write_json(data/'manifest.json',manifest)

if __name__=='__main__':
    power=ctypes.windll.kernel32.SetThreadExecutionState
    if not power(ctypes.c_uint32(0x80000001)):raise OSError('Sleep hold unavailable')
    try:run()
    finally:power(ctypes.c_uint32(0x80000000))
