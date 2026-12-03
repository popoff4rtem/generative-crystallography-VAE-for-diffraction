"""Prepare the elastic nuclear part of the MP-20 powder inputs for McStas."""
import argparse
import csv
from collections import Counter
import gzip
import hashlib
from functools import lru_cache, reduce
import io
import json
from math import gcd
from pathlib import Path
import tarfile
import tempfile

import gemmi
import numpy as np


@lru_cache(maxsize=None)
def neutron_data(element):
    import NCrystal
    try:
        data = NCrystal.atomDB(element)
    except NCrystal.NCBadInput as err:
        if 'Could not find entry for key' not in str(err):
            raise
        return None
    return (data.coherentScatLenFM(), data.captureXS(), data.incoherentXS())


def prepare(structure, manifest, d_min, isotope_data=None):
    isotope_data = isotope_data or {}
    block = gemmi.cif.read_string(structure['cif']).sole_block()
    crystal = gemmi.make_small_structure_from_block(block)
    if int(block.find_value('_symmetry_Int_Tables_number')) != 1:
        raise ValueError('This input expects expanded P1 sites')
    sites = list(crystal.sites)
    elements = [site.element.name for site in sites]
    if not all(site.occ == 1 for site in sites):
        raise ValueError('Unexpected partial occupancy')
    counts = Counter(elements)
    common = reduce(gcd, counts.values())
    key = ';'.join(f'{el}:{n//common}' for el,n in sorted(counts.items()))
    if key != manifest['composition_key'] or set(elements) == {'Mn','O'}:
        raise ValueError('Composition mismatch or control leakage')
    atoms = {e: isotope_data[e] if e in isotope_data else neutron_data(e) for e in counts}
    unavailable = sorted(e for e in counts if atoms[e] is None)
    if unavailable:
        return None, 'no_element_scattering_data:' + ','.join(unavailable), 0
    data = np.asarray([atoms[e] for e in elements])
    xyz = np.asarray([list(site.fract) for site in sites])
    cell = crystal.cell
    miller = gemmi.make_miller_array(cell,gemmi.SpaceGroup(1),d_min,unique=True)
    distances = cell.calculate_d_array(miller)
    # P1 enumerates a single representative of each Friedel pair.
    # No temperature or thermal displacement is available in this CIF set.
    if any(site.u_iso != 0 or site.aniso.nonzero() for site in sites):
        raise ValueError('Unexpected displacement parameters')
    f = np.exp(2j*np.pi*(miller @ xyz.T)) @ data[:,0]
    f2 = (f.real**2 + f.imag**2) / 100  # fm^2 to barns
    valid = f2 > 1e-14
    miller, distances, f2 = miller[valid], distances[valid], f2[valid]
    order = np.argsort(-distances,kind='stable')
    miller, distances, f2 = miller[order], distances[order], f2[order]
    # Merge metrically coincident poles. Sum j F^2, so PowderN preserves intensity.
    starts = np.r_[0,np.flatnonzero(np.diff(distances.round(9)))+1]
    count = np.diff(np.r_[starts,len(distances)])
    grouped = np.column_stack((miller[starts],2*count,distances[starts],np.add.reduceat(f2,starts)/count))
    if not np.isfinite(grouped).all() or not len(grouped):
        raise ValueError('Invalid reflection table')
    np.testing.assert_allclose(grouped[:,3] @ grouped[:,5], 2*f2.sum(),rtol=1e-11)
    text = io.StringIO()
    text.write(f"# MP-20 {structure['id']} {manifest['formula']}; elastic nuclear only; static sites\n")
    text.write(f'# Vc {cell.volume:.12g}\n# nb_atoms {len(sites)}\n')
    text.write(f'# sigma_abs {data[:,1].mean():.12g}\n# sigma_inc {data[:,2].mean():.12g}\n')
    text.write('# unit_F2 barn\n# column_h 1\n# column_k 2\n# column_l 3\n# column_j 4\n# column_d 5\n# column_F2 6\n')
    # PowderN 3.5.1 can silently reset j for nearly equal neighbouring lines.
    # Encode the invariant j*F2 directly, retaining the physical columns for inspection.
    text.write('# h k l j_effective d_A sum_jF2_b physical_j mean_F2_b\n')
    export = np.column_stack((grouped[:,:3],np.ones(len(grouped)),grouped[:,4],
                              grouped[:,3]*grouped[:,5],grouped[:,3],grouped[:,5]))
    np.savetxt(text,export,fmt=['%d','%d','%d','%d','%.10f','%.10g','%d','%.10g'])
    return text.getvalue().encode(), 'ready_nuclear', len(grouped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--d-min',type=float,default=.55)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with gzip.open(args.inputs/'training-index.csv.gz','rt') as f:
        manifest = {r['id']:r for r in csv.DictReader(f)}
    if len(manifest)!=9999:
        raise ValueError('Expected the published 9999-candidate split')
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        dest=Path(temp)
        with tarfile.open(dest/'nuclear-inputs.tar.gz','w:gz',compresslevel=3) as tar, gzip.open(args.inputs/'training-structures.jsonl.gz','rt') as f, (dest/'render-index.csv').open('w',newline='') as index:
            writer=csv.writer(index)
            writer.writerow(['id','formula','channel','status','d_min_A','reflection_rows','laz_sha256','cif_sha256'])
            seen=set()
            for line in f:
                item=json.loads(line)
                mid=item['id']
                if mid in seen: raise ValueError(mid)
                seen.add(mid)
                row=manifest[mid]
                payload,status,n=prepare(item,row,args.d_min)
                checksum=''
                if payload is not None:
                    info=tarfile.TarInfo(f'{mid}.laz')
                    info.size=len(payload)
                    tar.addfile(info,io.BytesIO(payload))
                    checksum=hashlib.sha256(payload).hexdigest()
                writer.writerow([mid,row['formula'],'nuclear_static',status,args.d_min,n,checksum,hashlib.sha256(item['cif'].encode()).hexdigest()])
                if len(seen)%1000==0: print('Prepared',len(seen),flush=True)
            if seen!=set(manifest): raise ValueError('Missing CIFs')
        for name in ['nuclear-inputs.tar.gz','render-index.csv']:
            (dest/name).replace(args.out/name)


if __name__=='__main__':
    main()
