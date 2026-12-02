"""Validate the OpenACC executable on MnO, then render the prepared nuclear powder inputs."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time

import numpy as np


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def simulate(exe, sample, seed, ncount, run, magnetic_tally=False):
    env = dict(os.environ, ACC_DEVICE_TYPE='nvidia', NVCOMPILER_ACC_NOTIFY='1')
    env.pop('MCSTAS_MAGNETIC_TALLY',None)
    if magnetic_tally:
        env['MCSTAS_MAGNETIC_TALLY']='1'
    start = time.monotonic()
    work = Path(run)
    proc = subprocess.run([exe,f'--seed={seed}',f'--ncount={ncount}','--gpu_innerloop=1000000',
                           '--dir=det','sample='+str(sample.resolve()),'pulse_us=300'],
                          cwd=work,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if proc.returncode or 'launch CUDA kernel' not in proc.stdout or 'Read ' not in proc.stdout:
        raise RuntimeError('No verified NVIDIA kernel or simulation error:\n'+proc.stdout[-6500:])
    mon, = (work/'det').glob('Detector*.th_L')
    with mon.open() as f:
        hdr = {}
        for line in f:
            if not line.startswith('#'): break
            key, _, val = line[2:].partition(':')
            hdr[key] = val.strip()
    if (hdr.get('variables') != 'I I_err N' or hdr.get('xlabel') != 'Longitude [deg]'
            or hdr.get('ylabel') != 'Wavelength [Angs]' or hdr.get('xylimits','').split()!=['-170','170','0.1','10']
            or int(float(hdr['Ncount'])) != ncount or int(hdr['Seed']) != seed):
        raise ValueError('Unexpected coordinate system, counting statistics or seed')
    data = np.loadtxt(mon).reshape(3,512,512)
    if not np.isfinite(data).all() or np.any(data < 0) or not np.all(data.sum(axis=(1,2))>0):
        raise ValueError('Invalid detector data')
    return data, time.monotonic()-start


def validate(exe, control):
    with np.load(control/'four-runs.npz') as data:
        refs=np.stack(list(data.values()))
    with tempfile.TemporaryDirectory() as run:
        result,seconds=simulate(exe,control/'MnO_2K.laz',11365,150_000_000,run)
    # Shape and flux both matter. Compare independent MC noise on coarse detector pixels.
    def coarse(image):
        return image.reshape(-1,16,32,16,32).sum(axis=(2,4))
    cpu=coarse(refs); gpu=coarse(result[0])[0]
    target=cpu.mean(axis=0)
    error=np.abs(gpu-target).sum()/target.sum()
    loo=[np.abs(cpu[i]-np.delete(cpu,i,axis=0).mean(axis=0)).sum()/target.sum() for i in range(len(cpu))]
    limit=max(loo)*1.5
    flux_deviation=abs(gpu.sum()/target.sum()-1)
    flux_limit=max(.03, 5*cpu.sum(axis=(1,2)).std(ddof=1)/target.sum())
    # Check peak locations independently of the direct beam and absolute flux.
    jj,ii=np.indices((512,512))
    wave=.1+9.9*jj/511
    a=np.deg2rad(abs(-170+340*ii/511))
    equiv=np.rad2deg(2*np.arcsin(np.clip(1.886*np.sin(a/2)/wave,0,1)))
    def peak(image,window):
        bins=np.arange(window[0],window[1]+.01,.2)
        profile=np.histogram(equiv,bins,weights=image)[0]
        # Same fixed smoothing on the reference and the candidate.
        k=np.arange(-6,7)
        smooth=np.convolve(profile,np.exp(-.5*(k/2)**2),mode='same')
        return float((bins[:-1]+.1)[np.argmax(smooth)])
    shifts={}
    for name,w in [('M1',(17,26)),('M3',(52.5,61.1))]:
        positions=[peak(image,w) for image in refs]
        position=peak(result[0],w)
        shifts[name]={'gpu':position,'cpu':positions,'pass':bool(min(positions)-.201<=position<=max(positions)+.201)}
    detail=dict(gpu_reference_s=seconds,relative_l1=error,limit_l1=limit,flux_deviation=flux_deviation,
                flux_limit=flux_limit,peaks=shifts)
    if error>limit or flux_deviation>flux_limit or not all(v['pass'] for v in shifts.values()):
        raise RuntimeError('Control disagrees with CPU: '+json.dumps(detail))
    return detail


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('control',type=Path)
    parser.add_argument('exe',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--originals-only',action='store_true',help='Omit explicitly identified reserve compositions')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    guard=(args.out/'.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    exe=args.exe.resolve(strict=True)
    index=args.inputs/'render-index.csv'
    archive=args.inputs/'nuclear-inputs.tar.gz'
    ncount=150_000_000
    with index.open() as fp:
        ready=[r for r in csv.DictReader(fp) if r['status'] in ('ready_nuclear','ready_magnetic')
               and (not args.originals_only or r.get('origin')!='reserve')]
    channels={r['channel'] for r in ready}
    if len(channels)!=1 or not ready: raise ValueError('Expected a nonempty single-channel manifest')
    channel=channels.pop()
    plan={'executable_sha256':sha(exe),'index_sha256':sha(index),'input_sha256':sha(archive),
          'control_sha256':sha(args.control/'four-runs.npz'),'control_laz_sha256':sha(args.control/'MnO_2K.laz'),
          'ncount':ncount,'pulse_us':300,'geometry':'512 split16','channel':channel,'originals_only':args.originals_only}
    name=args.out/'plan.json'
    if name.exists() and json.loads(name.read_text())!=plan:
        raise ValueError('Output belongs to a different configuration')
    temp_plan=args.out/'.plan.tmp'
    temp_plan.write_text(json.dumps(plan,indent=2));temp_plan.replace(name)
    detail=validate(exe,args.control)
    (args.out/'gpu-control.json').write_text(json.dumps(detail,indent=2))
    print('GPU MnO control passed',detail,flush=True)
    if args.check_only: return
    rows={r['id']:r for r in ready}
    expected_keys=('I','I_err','N','I_magnetic','I_magnetic_err') if channel=='nuclear_magnetic' else ('I','I_err','N')
    with index.open() as f:
        manifest_ids={r['id'] for r in csv.DictReader(f)}
    with tarfile.open(archive,'r|gz') as tar:
        seen=set()
        for member in tar:
            mid=member.name.removesuffix('.laz')
            if mid in seen or mid not in manifest_ids or member.name != mid+'.laz' or not member.isfile():
                raise ValueError('Unexpected input '+member.name)
            seen.add(mid)
            if mid not in rows: continue
            row=rows[mid]
            seed=1_000_000+int(mid.removeprefix('mp-'))
            out=args.out/(mid+'.npz')
            if out.exists():
                with np.load(out,allow_pickle=False) as saved:
                    if (str(saved['laz_sha256'])!=row['laz_sha256'] or int(saved['seed'])!=seed
                            or any(saved[k].shape!=(512,512) or not np.isfinite(saved[k]).all() for k in expected_keys)):
                        raise ValueError('Invalid saved result '+mid)
                continue
            with tempfile.TemporaryDirectory(dir=args.out) as temp:
                tmp=Path(temp);sample=tmp/'sample.laz'
                sample.write_bytes(tar.extractfile(member).read())
                if sha(sample)!=row['laz_sha256']: raise ValueError('Damaged LAZ '+mid)
                data,sec=simulate(exe,sample,seed,ncount,temp)
                extra={}
                if channel=='nuclear_magnetic':
                    tally_dir=tmp/'mag-tally'
                    tally_dir.mkdir()
                    part,extra_s=simulate(exe,sample,seed,ncount,tally_dir,magnetic_tally=True)
                    if np.any(part[0]>data[0]*(1+2e-5)+1e-12):
                        raise ValueError('Magnetic partial intensity exceeds total: '+mid)
                    extra={'I_magnetic':part[0].astype('float32'),'I_magnetic_err':part[1].astype('float32')}
                    sec+=extra_s
                np.savez_compressed(tmp/'result.npz' ,I=data[0].astype('float32'),I_err=data[1].astype('float32'),
                                    N=data[2].astype('int64'),seed=seed,id=mid,laz_sha256=row['laz_sha256'],
                                    channel=channel,origin=row.get('origin','original'),isotope_convention=row.get('isotopes','elemental'),seconds=sec,**extra)
                (tmp/'result.npz').replace(out)
            if len(seen)%10==0 or len(seen)==1: print(len(seen),'/',len(rows),mid,round(sec,2),'s',flush=True)
    if set(rows)-seen: raise ValueError('Archive is incomplete')


if __name__=='__main__':
    main()
