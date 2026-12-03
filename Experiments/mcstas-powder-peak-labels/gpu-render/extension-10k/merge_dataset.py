"""Combine the extension with the published v1 label bank while retaining original sample splits."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile

from run_extension import HERE,BASE,GPU,read_lines,write_lines,digest,write_json
import numpy as np
from compact_labels import build,write_npz,PEAK_FIELDS
from review_dataset import render,read_member

V1='mcstas-powder-512-labeled-v1'
V2='mcstas-powder-512-labeled-v2'
PROJECT='popoff4rtem/generative-crystallography-VAE-for-diffraction'
def merge():
    out=HERE/'combined';out.mkdir(exist_ok=True)
    data=HERE/'dataset'
    new=read_lines(HERE/'conditions.jsonl.gz')
    build(data,HERE/'compact',{r['record_key']:r for r in new})
    old=read_lines(GPU/'dataset/conditions.jsonl.gz')
    conditions=old+new
    assert len(conditions)==len(set(c['record_key'] for c in conditions))==20005
    assert len(set(c['composition_key'] for c in conditions if c['phase']=='nuclear_static'))==19999
    write_lines(out/'conditions.jsonl.gz',conditions)
    rows=[];shards=[]
    for folder,tag in [(BASE/'dataset',V1),(data,V2)]:
        manifest=json.loads((folder/'manifest.json').read_bytes())
        assert digest(folder/'index.jsonl.gz')==manifest['index_sha256']
        items=read_lines(folder/'index.jsonl.gz')
        assert len(items)==manifest['records']
        for shard in manifest['shards']:
            shards.append(dict(shard,url=f"https://github.com/{PROJECT}/releases/download/{tag}/{shard['file']}"))
        rows.extend(dict(r,release=tag) for r in items)
    bykey={r['record_key']:r for r in rows}
    assert len(bykey)==len(rows)==len(conditions)
    for c in conditions:
        r=bykey[c['record_key']]
        assert r['split']==c['split'] and r['formula']==c['formula'] and r['peak_count']==len(r['peak_height_ratio'])
    write_lines(out/'index.jsonl.gz',rows)
    with np.load(BASE/'compact/shape-bank.npz',allow_pickle=False) as a,np.load(HERE/'compact/shape-bank.npz',allow_pickle=False) as b:
        assert set(a.files)==set(b.files)
        merged={}
        for k in a.files:
            x,y=a[k],b[k]
            if k in ('pixel_bin','d_A'):
                np.testing.assert_array_equal(x,y);merged[k]=x
            elif k=='peak_offsets':merged[k]=np.r_[x, x[-1]+y[1:]]
            else:merged[k]=np.concatenate((x,y))
        ordered=list(zip(merged['record_key'],merged['channel']))
        assert len(ordered)==len(set(ordered))==20010
        offsets=merged['peak_offsets']
        assert len(offsets)==20011 and all(len(merged[k])==offsets[-1] for k in PEAK_FIELDS)
        for i,(key,ch) in enumerate(ordered):
            lo,hi=offsets[i:i+2];r=bykey[key]; ratios=merged['peak_height_ratio'][lo:hi]
            assert hi-lo==r['peak_count' if ch=='I' else 'magnetic_peak_count']
            if hi>lo:assert ratios.max()==1
            if ch=='I':np.testing.assert_array_equal(ratios,r['peak_height_ratio'])
        write_npz(out/'shape-bank.npz',**merged)
    with np.load(BASE/'compact/raw-profiles.npz') as a,np.load(HERE/'compact/raw-profiles.npz') as b:
        profiles=np.concatenate((a['I_sum'],b['I_sum']))
        assert profiles.shape==(20010,1241) and np.isfinite(profiles).all()
        write_npz(out/'raw-profiles.npz',I_sum=profiles)
    newrows=[r for r in rows if r['release']==V2]
    stats=dict(records=len(rows),added=len(newrows),profiles=len(ordered),peak_count=sum(r['peak_count'] for r in rows),
               added_peaks=sum(r['peak_count'] for r in newrows),added_zero=sum(not r['peak_count'] for r in newrows),
               zero_peak_records=sum(not r['peak_count'] for r in rows),added_median=float(np.median([r['peak_count'] for r in newrows])),
               splits=dict(Counter(r['split'] for r in rows)),shards=shards,
               files={f:digest(out/f) for f in ('shape-bank.npz','raw-profiles.npz','conditions.jsonl.gz','index.jsonl.gz')})
    write_json(out/'manifest.json',stats)
    with zipfile.ZipFile(out/'examples-10.zip','w',zipfile.ZIP_DEFLATED) as z:
        for i,r in enumerate(newrows[::1000]):
            with tarfile.open(data/r['shard']) as t:
                raw=read_member(t,'raw',r['record_key']);lab=read_member(t,'labels',r['record_key'])
                name=f"{i+1:02}-{r['id']}.png"
                render(raw,lab,r['formula']+'  ·  '+r['id'],out/name)
                z.write(out/name,name)
    return stats

if __name__=='__main__':merge()
