"""Bind each rendered phase to the actual cell and sites used to calculate its LAZ."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import gemmi

GPU = Path(__file__).resolve().parents[1]
MNO = GPU.parent / 'magnetic-mno'
CELL_FIELDS = ['length_a', 'length_b', 'length_c', 'angle_alpha', 'angle_beta', 'angle_gamma']


def read_index(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as f:
        return {r['id']: r for r in csv.DictReader(f)}


def partition(key):
    # Both phases of a composition remain in the same partition.
    fraction = int(hashlib.sha256(('powder-split-v1/' + key).encode()).hexdigest()[:8], 16) / 2**32
    return 'train' if fraction < .8 else ('validation' if fraction < .9 else 'test')


def conditions():
    cells = read_index(MNO/'training-index.csv.gz') | read_index(GPU/'supplement/reserve-cells.csv')
    renders = read_index(GPU/'prepared/render-index.csv') | read_index(GPU/'supplement/render-index.csv')
    inputs = [MNO/'training-structures.jsonl.gz', GPU/'supplement/reserve-structures.jsonl.gz']
    nuclear = {}
    seen = set()
    for path in inputs:
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            for line in f:
                rec = json.loads(line)
                mid = rec['id']
                render = renders[mid]
                if render['status'] != 'ready_nuclear':
                    continue
                cell = cells[mid]
                key = cell['composition_key']
                assert key not in seen and mid not in nuclear
                seen.add(key)
                assert hashlib.sha256(rec['cif'].encode()).hexdigest() == render['cif_sha256']
                crystal = gemmi.make_small_structure_from_block(gemmi.cif.read_string(rec['cif']).sole_block())
                params = [float(cell[k]) for k in CELL_FIELDS]
                assert max(abs(a - b) for a,b in zip(crystal.cell.parameters, params)) < 1e-6
                species = [s.element.name for s in crystal.sites]
                assert set(species) != {'Mn', 'O'}
                entry = dict(id=mid, formula=cell['formula'], composition_key=key,
                             split=partition(key), phase='nuclear_static', cell_A_deg=params,
                             volume_A3=crystal.cell.volume, species=species,
                             frac=[list(s.fract) for s in crystal.sites],
                             occupancies=[s.occ for s in crystal.sites],
                             spacegroup_number=int(cell['spacegroup_number']), T_K=None,
                             Uiso_A2=[0.] * len(species), isotope_convention=render.get('isotopes') or 'elemental',
                             origin=render.get('origin') or 'original', laz_sha256=render['laz_sha256'],
                             cif_sha256=render['cif_sha256'])
                nuclear[mid] = entry
                yield f'nuclear/{entry["origin"]}/{mid}', entry
    assert len(nuclear) == 9999
    mag_index = read_index(GPU/'magnetic/render-index.csv')
    phases = json.loads((GPU/'magnetic/structures.json').read_text())
    assert len(phases) == len(mag_index) == 5
    for mag in phases:
        mid = mag['id']
        parent = nuclear[mid]
        assert mag['formula'] == parent['formula']
        cell = gemmi.UnitCell(*mag['cell_A_deg'])
        yield f'magnetic/original/{mid}', dict(**mag, phase='ordered_total', origin='original',
            split=parent['split'], composition_key=parent['composition_key'], volume_A3=cell.volume,
            occupancies=[1.] * len(mag['species']), spacegroup_number=None,
            mp_parent_spacegroup_number=parent['spacegroup_number'], isotope_convention='elemental',
            laz_sha256=mag_index[mid]['laz_sha256'])
    c = read_index(MNO/'candidate-index.csv.gz')['control-MnO']
    params = [float(c[k]) for k in CELL_FIELDS]
    centers = [[0,0,0],[0,0,.5],[.5,.5,0],[.5,.5,.5]]
    oxygen = [[x,(y+.5)%1,(z+.75)%1] for x,y,z in centers]
    yield 'MnO-control', dict(id='control-MnO', formula='MnO', split='control',
        phase='ordered_total', composition_key=c['composition_key'], cell_A_deg=params,
        volume_A3=gemmi.UnitCell(*params).volume, T_K=2., species=['Mn']*4 + ['O']*4,
        frac=centers+oxygen, occupancies=[1.]*8, Uiso_A2=[.00297]*4+[.00415]*4,
        moments_in_crystal_axis_units_muB=[[m,0.,0.] for m in [4.61,-4.61,4.61,-4.61,0,0,0,0]],
        spacegroup_number=None, parent_spacegroup_number=225, BNS='15.90',
        isotope_convention='elemental', citation='https://doi.org/10.1107/S205252062400756X',
        laz_sha256=hashlib.sha256((MNO/'MnO_2K.laz').read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with gzip.GzipFile(filename=str(args.output), mode='wb', mtime=0) as f:
        for record_key, item in conditions():
            f.write((json.dumps(dict(record_key=record_key, **item), allow_nan=False, separators=(',', ':'))+'\n').encode())
