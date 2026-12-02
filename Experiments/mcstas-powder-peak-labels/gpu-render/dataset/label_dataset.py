"""Publish measured peak targets and the corresponding simulation in verified restartable shards."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import time

# Each worker labels one image at a time; large BLAS pools slow these small operations.
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[var] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from d_intervals import CENTERS, geometry
from peak_shapes import generative_target, native_shapes


def encoded(obj):
    return json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else sha(f.read())


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(encoded(obj))
    tmp.replace(path)


def load_conditions():
    with gzip.open(HERE/'conditions.jsonl.gz', 'rt', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    result = {r['record_key']: r for r in rows}
    assert len(result) == len(rows) == 10005
    return result


def make_plan(conditions, size):
    groups = {'control': ['MnO-control'], 'ordered': [], 'supplement': [], 'main': []}
    for group, folder in [('ordered', 'magnetic'), ('supplement', 'supplement'), ('main', 'prepared')]:
        with (HERE.parent/folder/'render-index.csv').open() as f:
            for row in csv.DictReader(f):
                if row['status'] not in ('ready_nuclear', 'ready_magnetic'):
                    continue
                channel = 'magnetic' if group == 'ordered' else 'nuclear'
                origin = row.get('origin') or 'original'
                groups[group].append(f"{channel}/{origin}/{row['id']}")
    keys = [k for group in groups.values() for k in group]
    assert len(keys) == len(conditions) and set(keys) == set(conditions)
    plan = {}
    for name, group in groups.items():
        # Keep each nuclear shard within one bank, matching the order of the CUDA queue.
        batches = [group] if name in ('control','ordered') else [
            [key for key in group if int(key.rsplit('mp-',1)[1]) % 4 == bank] for bank in range(4)]
        index = 0
        for batch in batches:
            for j in range(0,len(batch),size):
                plan[f'{name}-{index:04}'] = batch[j:j+size]
                index += 1
    return plan


def targets(image):
    if image.shape != (512, 512):
        raise ValueError('Unexpected detector dimensions')
    normalized, peaks, profile = generative_target(image, bin_centers=True)
    _, pixel_heights = native_shapes(image, profile, peaks, bin_centers=True)
    ratio = peaks.height_ratio.to_numpy(dtype=np.float64)
    heights = peaks.I_sum_peak.to_numpy(dtype=np.float64)
    count = len(heights)
    locs = peaks.d_I_sum_peak_A.to_numpy(dtype=np.float32)
    positions = np.searchsorted(CENTERS, locs)
    if count:
        np.testing.assert_array_equal(profile.I_sum.to_numpy()[positions], heights)
        np.testing.assert_allclose(ratio, heights / heights.max(), rtol=2e-6)
        np.testing.assert_array_equal(profile.peak_id.to_numpy()[positions], np.arange(1,count+1))
        assert np.all(np.diff(peaks.d_peak_A) > 0) and np.all(profile.shape_unit[peaks.apex_bin] == 1.)
    assert np.isfinite(normalized).all() and normalized.min() >= 0 and normalized.max() <= 1
    # Redundant two-dimensional target is included for direct training without a projection.
    result = dict(target=normalized, peak_count=np.int32(count), d_A=CENTERS,
        I_sum=profile.I_sum.to_numpy(), I_per_pixel_smoothed=profile.I_per_pixel_smoothed.to_numpy(),
        profile_peak_id=profile.peak_id.to_numpy(dtype=np.int16), shape_unit=profile.shape_unit.to_numpy(),
        peak_d_A=peaks.d_peak_A.to_numpy(dtype=np.float32), peak_height_d_A=locs,
        peak_height_raw=heights, peak_height_ratio=ratio, peak_group=peaks.group_id.to_numpy(dtype=np.int16),
        peak_left_A=peaks.d_left_A.to_numpy(dtype=np.float32), peak_right_A=peaks.d_right_A.to_numpy(dtype=np.float32),
        peak_net_height_ratio=peaks.net_height_ratio.to_numpy(dtype=np.float64),
        peak_detector_height=pixel_heights, selection=peaks.selection.to_numpy(dtype='U16'))
    return result


def label_record(job):
    maps_dir, key, cond = job
    raw = (maps_dir/(key+'.npz')).read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as m:
        meta = json.loads(str(m['metadata']))
        qc = json.loads(str(m['qc_json']))
        if meta['id'] != cond['id'] or (key != 'MnO-control' and
                (meta['laz_sha256'] != cond['laz_sha256'] or meta['formula'] != cond['formula']
                 or meta['isotope_convention'] != cond['isotope_convention'])):
            raise ValueError('Map and physical condition disagree: '+key)
        fields = targets(m['I'])
        n = int(fields['peak_count'])
        entry = dict(record_key=key, id=cond['id'], formula=cond['formula'], phase=cond['phase'],
                 split=cond['split'], peak_count=n, peak_d_A=fields['peak_d_A'].tolist(),
                 peak_height_ratio=fields['peak_height_ratio'].tolist(), qc=qc)
        if 'I_magnetic' in m.files:
            separate = targets(m['I_magnetic'])
            fields.update({'mag_'+k: v for k,v in separate.items()})
            entry.update(magnetic_peak_count=int(separate['peak_count']))
        entry['peaks_below_reflection_cutoff'] = int(np.sum(fields['peak_d_A'] < .55))
    stream = io.BytesIO()
    np.savez_compressed(stream, **fields, condition_json=encoded(cond).decode(), raw_sha256=sha(raw))
    labeled = stream.getvalue()
    entry.update(raw_sha256=sha(raw), label_sha256=sha(labeled))
    return key, raw, labeled, entry


def append(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def package(pool, path, maps_dir, keys, conditions):
    tmp = path.with_suffix('.part')
    entries = []
    with tarfile.open(tmp, 'w') as archive:
        # Keep the number of submitted image buffers bounded on Windows.
        for start in range(0,len(keys),8):
            jobs = [(maps_dir, k, conditions[k]) for k in keys[start:start+8]]
            for key, raw, labeled, row in pool.map(label_record, jobs):
                append(archive, 'raw/'+key+'.npz', raw)
                append(archive, 'labels/'+key+'.npz', labeled)
                entries.append(row)
        append(archive, 'index.jsonl', b''.join(encoded(r)+b'\n' for r in entries))
    with tarfile.open(tmp, 'r') as archive:
        for row in entries:
            for prefix, field in [('raw','raw_sha256'),('labels','label_sha256')]:
                member = archive.extractfile(prefix+'/'+row['record_key']+'.npz')
                assert sha(member.read()) == row[field]
    tmp.replace(path)
    return entries


def main(args):
    maps = args.maps.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cond = load_conditions()
    plan = make_plan(cond, args.shard_size)
    config = {str(p.name): file_sha(p) for p in [HERE/'conditions.jsonl.gz', Path(__file__),
              PROJECT/'peak_shapes.py', PROJECT/'d_intervals.py', maps/'plan.json']}
    config.update(shard_size=args.shard_size, version=1)
    configpath = out/'config.json'
    if configpath.exists() and json.loads(configpath.read_bytes()) != config:
        raise ValueError('Production settings differ from existing dataset.')
    atomic_json(configpath,config)
    pending = dict(plan)
    shards = {}
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while pending:
            before = len(pending)
            for name, keys in list(pending.items()):
                path = out/(name+'.tar')
                sidecar = out/(name+'.json')
                if sidecar.exists() and path.exists():
                    info = json.loads(sidecar.read_bytes())
                    if info['sha256'] != file_sha(path): raise ValueError('Invalid cached shard '+name)
                    with tarfile.open(path) as tar:
                        rows = [json.loads(line) for line in tar.extractfile('index.jsonl')]
                elif all((maps/(k+'.npz')).exists() for k in keys):
                    rows = package(pool, path, maps, keys, cond)
                    info = dict(file=path.name, bytes=path.stat().st_size, sha256=file_sha(path), records=len(rows))
                    atomic_json(sidecar, info)
                else:
                    continue
                if [r['record_key'] for r in rows] != keys: raise ValueError('Shard record mismatch')
                records.extend(dict(r,shard=path.name) for r in rows)
                shards[name] = info
                del pending[name]
                atomic_json(out/'progress.json', dict(labeled=len(records), total=len(cond), last_shard=name))
                print(name,len(records),len(cond),flush=True)
            if pending and before==len(pending):
                if not args.follow: break
                time.sleep(10)
    if pending: return
    target = out/'index.jsonl.gz'
    with gzip.open(target, 'wb') as f:
        for r in records: f.write(encoded(r)+b'\n')
    assert set(r['record_key'] for r in records) == set(cond)
    nuclear=[c for c in cond.values() if c['phase']=='nuclear_static']
    assert len(set(c['composition_key'] for c in nuclear))==9999
    for c in cond.values():
        if c['phase']=='ordered_total' and c['split']!='control':
            assert cond['nuclear/original/'+c['id']]['split']==c['split']
    manifest = dict(records=len(records), splits=dict(Counter(r['split'] for r in records)),
        zero_peak_records=sum(r['peak_count']==0 for r in records), peaks=sum(r['peak_count'] for r in records),
        index_sha256=file_sha(target), shards=[shards[s] for s in plan], config=config)
    atomic_json(out/'manifest.json',manifest)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('maps', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--shard-size',type=int,default=128)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--follow',action='store_true')
    main(p.parse_args())
