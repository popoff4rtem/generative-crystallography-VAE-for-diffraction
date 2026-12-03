"""Lossless compact encoding of every 512x512 continuous target plus raw I(d) and peak data."""
import argparse
import gzip
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from label_dataset import CENTERS, file_sha, geometry, load_conditions

PEAK_FIELDS = ('peak_d_A','peak_height_d_A','peak_height_raw','peak_height_ratio','peak_group',
               'peak_left_A','peak_right_A','peak_net_height_ratio','peak_detector_height','selection')


def write_npz(path, **arrays):
    temp=path.with_suffix('.part.npz')
    np.savez_compressed(temp,**arrays)
    temp.replace(path)


def build(dataset, out, conditions=None):
    manifest=json.loads((dataset/'manifest.json').read_bytes())
    if conditions is None:
        conditions=load_conditions()
    out.mkdir(exist_ok=True,parents=True)
    d,bins=geometry((512,512),bin_centers=True)
    valid=np.isfinite(d)&(d<=7.5)
    pixel_bin=np.where(valid,bins+1,0).astype(np.int16)
    records=[]
    shapes=[]
    profiles=[]
    peaks={k:[] for k in PEAK_FIELDS}
    offsets=[0]
    for shard in manifest['shards']:
        with tarfile.open(dataset/shard['file']) as tar:
            rows=[json.loads(line) for line in tar.extractfile('index.jsonl')]
            for row in rows:
                key=row['record_key']
                member=tar.extractfile('labels/'+key+'.npz').read()
                with np.load(io.BytesIO(member),allow_pickle=False) as lab:
                    assert json.loads(str(lab['condition_json']))==conditions[key]
                    for channel in (['I','I_magnetic'] if 'mag_target' in lab.files else ['I']):
                        prefix='' if channel=='I' else 'mag_'
                        shape=lab[prefix+'shape_unit']
                        padded=np.r_[np.float32(0.),shape].astype(np.float32)
                        np.testing.assert_array_equal(padded[pixel_bin],lab[prefix+'target'])
                        assert np.array_equal(CENTERS,lab[prefix+'d_A'])
                        count=int(lab[prefix+'peak_count'])
                        assert count==row['peak_count' if channel=='I' else 'magnetic_peak_count']
                        records.append((key,channel))
                        shapes.append(padded)
                        profiles.append(lab[prefix+'I_sum'])
                        for field in PEAK_FIELDS:
                            values=lab[prefix+field]
                            assert len(values)==count
                            peaks[field].append(values)
                        offsets.append(offsets[-1]+count)
        print(shard['file'],len(records),flush=True)
    assert {k for k,ch in records if ch=='I'}==set(conditions)
    assert len(set(records))==len(records) and len(conditions)==manifest['records']
    write_npz(out/'shape-bank.npz',record_key=np.array([k for k,ch in records]),
              channel=np.array([ch for k,ch in records]),pixel_bin=pixel_bin,shape=np.stack(shapes),
              d_A=CENTERS,peak_offsets=np.array(offsets,dtype=np.int32),
              **{name:np.concatenate(rows) for name,rows in peaks.items()})
    write_npz(out/'raw-profiles.npz',I_sum=np.stack(profiles))
    paths=[out/'shape-bank.npz',out/'raw-profiles.npz']
    info=dict(maps=len(conditions),profiles=len(records),verified_target_pixels=len(records)*512*512,
              files={path.name:{'sha256':file_sha(path),'bytes':path.stat().st_size} for path in paths},
              parent_index_sha256=manifest['index_sha256'])
    (out/'compact.json').write_text(json.dumps(info,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    build(args.dataset,args.out)
