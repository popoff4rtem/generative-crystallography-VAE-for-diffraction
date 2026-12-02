"""Resumable native CUDA production. One material/phase is one record; the MnO control is separate."""
import argparse
import csv
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import time

import numpy as np
from cuda_backend import Cuda
from physics import material,score,uncertainty

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
SEEDS=(715000,715001,715002,715003,715004)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    temp.replace(path)


def save_map(path,stats,metadata,magnetic):
    intensity,square,counts,mag,mag_square=stats
    if not np.isfinite(stats).all() or np.any(stats<0) or not counts.sum()>0 or not intensity.sum()>0:
        raise ValueError(f'Invalid intensity or counts for {path.name}')
    if magnetic and (not mag.sum()>0 or np.any(mag>intensity*(1+1e-10))):
        raise ValueError('Magnetic partial intensity is inconsistent with total')
    # Effective sample size quantifies concentration in a few high-weight rays.
    # Exclude the central ±5° direct beam for a second diffraction-sensitive diagnostic.
    away=np.abs(-170+(np.arange(512)+.5)*340/512)>5
    def effective(i,s2):
        return float(i.sum()**2 / s2.sum()) if s2.sum()>0 else 0.
    fields_qc={'effective_rays':effective(intensity,square),
               'effective_off_axis_rays':effective(intensity[:,away],square[:,away]),
               'weighted_pixels':int(np.count_nonzero(intensity))}
    if magnetic:fields_qc['effective_magnetic_rays']=effective(mag,mag_square)
    fields=dict(qc_json=json.dumps(fields_qc),I=intensity.astype('float32'),I_err=uncertainty(intensity,square,counts).astype('float32'),
                N=counts.astype('int32'),metadata=json.dumps(metadata,sort_keys=True))
    if magnetic:
        fields.update(I_magnetic=mag.astype('float32'),I_magnetic_err=uncertainty(mag,mag_square,counts).astype('float32'))
    temp=path.with_suffix('.part.npz')
    np.savez_compressed(temp,**fields)
    temp.replace(path)


def run(args):
    groups={'main':PROJECT/'gpu-render'/'prepared','supplement':PROJECT/'gpu-render'/'supplement',
            'magnetic':PROJECT/'gpu-render'/'magnetic'}
    control=PROJECT/'magnetic-mno'
    out=args.out.resolve();out.mkdir(exist_ok=True,parents=True)
    import msvcrt
    with (out/'.lock').open('a+b') as lock:
        lock.seek(0)
        if lock.read(1)==b'':lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        device=Cuda((ROOT/'powder.cu').read_bytes())
        sources=[ROOT/n for n in ('cuda_backend.py','physics.py','powder.cu','run_native.py')]
        plan={'code':{p.name:digest(p) for p in sources},'ncount_per_beam':150000000,'split':16,
              'device':device.name,'control_reference':digest(control/'four-runs.npz'),
              'control_laz':digest(control/'MnO_2K.laz')}
        keys=SEEDS[:1] if args.check_only else SEEDS
        paths={s:ROOT/'beams'/f'beam-{s}.npz' for s in keys}
        expected_beams=json.loads((ROOT/'beam-sha256.json').read_text())
        plan['beams']={str(seed):expected_beams[str(seed)] for seed in keys}
        for name,folder in ({} if args.check_only else groups).items():
            plan[name]=[digest(folder/f) for f in ('render-index.csv','nuclear-inputs.tar.gz')]
        p=out/('control-plan.json' if args.check_only else 'plan.json')
        if p.exists() and json.loads(p.read_text())!=plan:
            raise ValueError('Configuration changed; choose another output directory')
        write_json(p,plan)
        def read_beam(seed):
            path=paths[seed]
            if not path.is_file():
                if not args.wait_beams:
                    raise FileNotFoundError(path)
                print('Waiting for input beam',seed,flush=True)
                while not path.is_file():
                    time.sleep(5)
            if digest(path)!=expected_beams[str(seed)]:
                raise ValueError(f'Input checksum mismatch for beam {seed}')
            with np.load(path,allow_pickle=False) as data:
                assert int(data['upstream_ncount'])==150000000 and int(data['seed'])==seed
                return data['rays']
        control_stats=device.run(SEEDS[0],read_beam(SEEDS[0]),13579,material((control/'MnO_2K.laz').read_bytes()))
        with np.load(control/'four-runs.npz') as data: ref=np.stack(list(data.values()))
        quality=score(ref,control_stats[0])
        quality.update(device=device.name,detected=int(control_stats[2].sum()))
        write_json(out/'gpu-control.json',quality)
        print('CUDA control',quality,flush=True)
        if not quality['pass']:raise ValueError('GPU control failed')
        save_map(out/'MnO-control.npz',control_stats,{'id':'control-MnO','beam_seed':SEEDS[0],'sample_seed':13579},False)
        if args.check_only:return
        inputs={}
        for name,folder in groups.items():
            with (folder/'render-index.csv').open() as f:
                rows={r['id']:r for r in csv.DictReader(f) if r['status'] in ('ready_nuclear','ready_magnetic')}
            with tarfile.open(folder/'nuclear-inputs.tar.gz','r|gz') as archive:
                group={}
                for item in archive:
                    mid=item.name.removesuffix('.laz')
                    if mid in group or mid not in rows or not item.isfile():raise ValueError('Unexpected member')
                    buf=archive.extractfile(item).read()
                    if hashlib.sha256(buf).hexdigest()!=rows[mid]['laz_sha256']:raise ValueError(mid)
                    group[mid]=(rows[mid],buf)
                if set(group)!=set(rows):raise ValueError('Incomplete archive')
                inputs[name]=group
        jobs=[]
        for name in ('magnetic','supplement','main'):
            for mid,(row,buf) in inputs[name].items():
                channel='magnetic' if name=='magnetic' else 'nuclear'
                subset='reserve' if row.get('origin')=='reserve' else 'original'
                jobs.append((channel,subset,mid,row,buf))
        if (len({(j[0],j[2]) for j in jobs})!=10004 or len(jobs)!=10004):
            raise ValueError('Expected 9999 nuclear and 5 ordered-state maps')
        estimate=sum(p.stat().st_size for p in out.rglob('*.npz'))
        import shutil
        if shutil.disk_usage(out).free+estimate<18*1024**3:
            raise OSError('Less than 18 GiB of space is available for this dataset')
        statuspath=out/'status.json';start=time.monotonic();done=0;computed=0
        # Group by bank so transport and labeling can proceed during later transfers.
        jobs.sort(key=lambda job: int(job[2].split('-')[1]) % 4)
        loaded_bank=None
        for channel,subset,mid,row,buf in jobs:
            target=out/channel/subset;target.mkdir(exist_ok=True,parents=True)
            file=target/(mid+'.npz');index=int(mid.split('-')[1])
            bank=SEEDS[1+index%4];seed=1_000_000+index
            meta=dict(id=mid,formula=row['formula'],channel=channel,origin=subset,beam_seed=bank,sample_seed=seed,
                      isotope_convention=row.get('isotopes','elemental'),laz_sha256=row['laz_sha256'])
            if file.exists():
                with np.load(file,allow_pickle=False) as n:
                    if json.loads(str(n['metadata']))!=meta or n['I'].shape!=(512,512):
                        raise ValueError('Invalid cached map: '+str(file))
            else:
                ismag=channel=='magnetic'
                if bank!=loaded_bank:
                    rays=read_beam(bank)
                    loaded_bank=bank
                result=device.run(bank,rays,seed,material(buf,ismag))
                save_map(file,result,meta,ismag)
                computed+=1
            done+=1
            if (done<=5 or done%20==0 or done==len(jobs)):
                status=dict(complete=done,total=len(jobs),last=mid,device=device.name,
                            computed_this_run=computed,elapsed_s=round(time.monotonic()-start,1))
                write_json(statuspath,status)
                print(status,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--wait-beams',action='store_true',help='Start on available banks while later files arrive')
    args=parser.parse_args()
    power=ctypes.windll.kernel32.SetThreadExecutionState
    if not power(ctypes.c_uint32(0x80000001)):raise OSError('Temporary Windows power request failed')
    try: run(args)
    finally: power(ctypes.c_uint32(0x80000000))
