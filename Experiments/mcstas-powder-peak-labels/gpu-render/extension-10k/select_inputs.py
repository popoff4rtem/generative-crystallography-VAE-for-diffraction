"""Select new reduced compositions from the exact MP-20 training snapshot used for v1."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from functools import reduce
from math import gcd
from pathlib import Path
import sys

import gemmi
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent/'dataset'))
from prepare_powders import neutron_data
from build_conditions import partition

SOURCE='133bab58dba02d316f9f91174839f17802dce648be4e8659d1a42b32b97fa01d'
def select(source):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==SOURCE
    with gzip.open(HERE.parent/'dataset/conditions.jsonl.gz','rt') as f:
        parent=list(map(json.loads,f))
    seen={r['composition_key'] for r in parent}
    ids={r['id'] for r in parent}
    df=pd.read_csv(source)
    df['tie']=df.material_id.map(lambda m:hashlib.sha256(('mp20-extension-v1/'+m).encode()).hexdigest())
    candidates=df.sort_values(['e_above_hull','tie']).drop_duplicates('pretty_formula').sort_values('tie')
    rows=[]; constants={}
    for _,r in candidates.iterrows():
        if r.material_id in ids:continue
        crystal=gemmi.make_small_structure_from_block(gemmi.cif.read_string(r.cif).sole_block())
        species=[s.element.name for s in crystal.sites]
        counts=Counter(species); div=reduce(gcd,counts.values())
        key=';'.join(f'{e}:{v//div}' for e,v in sorted(counts.items()))
        if key in seen or set(species)=={'Mn','O'} or any(s.occ!=1 for s in crystal.sites):continue
        data={e:neutron_data(e) for e in counts}
        if any(v is None for v in data.values()):continue
        constants.update(data);seen.add(key);ids.add(r.material_id)
        cond=dict(id=r.material_id,record_key='nuclear/extension/'+r.material_id,formula=r.pretty_formula,
                  composition_key=key,split=partition(key),phase='nuclear_static',cell_A_deg=list(crystal.cell.parameters),
                  volume_A3=crystal.cell.volume,species=species,frac=[list(s.fract) for s in crystal.sites],
                  occupancies=[1.]*len(species),spacegroup_number=int(r['spacegroup.number']),T_K=None,
                  Uiso_A2=[0.]*len(species),isotope_convention='elemental',origin='extension',
                  cif_sha256=hashlib.sha256(r.cif.encode()).hexdigest())
        rows.append(dict(condition=cond,cif=r.cif))
        if len(rows)==10000:break
    assert len(rows)==10000
    with gzip.GzipFile(str(HERE/'structures.jsonl.gz'),'wb',mtime=0) as f:
        for x in rows:f.write((json.dumps(x,separators=(',',':'))+'\n').encode())
    (HERE/'neutron-constants.json').write_text(json.dumps(constants,sort_keys=True,indent=2))
    print(len(rows),len(constants),Counter(x['condition']['split'] for x in rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);select(p.parse_args().source)
