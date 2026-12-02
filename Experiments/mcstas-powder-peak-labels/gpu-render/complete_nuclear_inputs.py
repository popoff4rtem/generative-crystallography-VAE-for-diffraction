"""Recover isotope-specific inputs and select separately identified reserve compounds."""
import ast
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from collections import Counter
from functools import reduce
from math import gcd

import gemmi
import pandas as pd

from prepare_powders import prepare, neutron_data

# Neutron News 3(3), 1992, courtesy of NIST; b in fm, absorption and incoherent in barns.
ISOTOPES = {'Np':(10.55,175.9,.5), 'Pu':(8.1,18.5,0.)}
SOURCE_HASH = '133bab58dba02d316f9f91174839f17802dce648be4e8659d1a42b32b97fa01d'
ROOT=Path(__file__).resolve().parent
ORIGINAL=ROOT.parent/'magnetic-mno'
TABLE=ROOT/'prepared'/'render-index.csv'


def composition_key(cif):
    block=gemmi.cif.read_string(cif).sole_block()
    nums=Counter(block.find_values('_atom_site_type_symbol'));factor=reduce(gcd,nums.values())
    return ';'.join(f'{s}:{n//factor}' for s,n in sorted(nums.items()))


def main():
    source=Path(sys.argv[1])
    if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_HASH:
        raise ValueError('Expected the pinned MP-20 train archive')
    dest=Path(sys.argv[2])
    dest.mkdir(exist_ok=True,parents=True)
    master=pd.read_csv(ORIGINAL/'training-index.csv.gz').set_index('id',drop=False)
    base=pd.read_csv(TABLE)
    waiting=base[base.status!='ready_nuclear'].set_index('id').status.to_dict()
    records=[]
    with gzip.open(ORIGINAL/'training-structures.jsonl.gz','rt') as f:
        for line in f:
            s=json.loads(line);mid=s['id']
            if mid not in waiting: continue
            el=waiting[mid].split(':')[1]
            if el in ISOTOPES:
                records.append((s, master.loc[mid].to_dict(),{el:ISOTOPES[el]},'original',{'Np':'Np-237','Pu':'Pu-242'}[el]))
    n_original=len(records)
    want=len(waiting)-n_original
    seen=set(master.composition_key)
    mp=pd.read_csv(source)
    mp['tie']=mp.material_id.map(lambda m:hashlib.sha256(('MnO-blind-v1|'+m).encode()).hexdigest())
    chosen=mp.sort_values(['e_above_hull','tie']).drop_duplicates('pretty_formula').sort_values('tie')
    reserved=[]
    for _,r in chosen.iterrows():
        if len(reserved)==want:break
        elements=set(ast.literal_eval(r.elements))
        if elements=={'Mn','O'} or any(neutron_data(e) is None for e in elements):continue
        key=composition_key(r.cif)
        if key in seen or r.material_id in master.index:continue
        seen.add(key)
        st=gemmi.make_small_structure_from_block(gemmi.cif.read_string(r.cif).sole_block())
        row=dict(id=r.material_id,formula=r.pretty_formula,composition_key=key,
                 **dict(zip(['length_a','length_b','length_c','angle_alpha','angle_beta','angle_gamma'],st.cell.parameters)),
                 spacegroup_number=int(r['spacegroup.number']))
        entry=dict(id=r.material_id,cif=r.cif)
        records.append((entry,row,{},'reserve','elemental'))
        reserved.append((entry,row))
    assert len(records)==len(waiting) and len(reserved)==want
    manifest=[]
    with tarfile.open(dest/'nuclear-inputs.tar.gz','w:gz',compresslevel=3) as tar:
        for s,row,isotopes,origin,convention in records:
            buf,status,n=prepare(s,row,.55,isotopes)
            assert buf is not None
            info=tarfile.TarInfo(s['id']+'.laz')
            iso_note=f'# isotope_convention {convention}\n'.encode()
            buf=iso_note+buf;info.size=len(buf);tar.addfile(info,io.BytesIO(buf))
            manifest.append(dict(id=s['id'],formula=row['formula'],channel='nuclear_static',status=status,
                                 d_min_A=.55,reflection_rows=n,laz_sha256=hashlib.sha256(buf).hexdigest(),
                                 cif_sha256=hashlib.sha256(s['cif'].encode()).hexdigest(),origin=origin,isotopes=convention))
    pd.DataFrame(manifest).to_csv(dest/'render-index.csv',index=False)
    pd.DataFrame([r for _,r in reserved]).to_csv(dest/'reserve-cells.csv',index=False)
    with gzip.open(dest/'reserve-structures.jsonl.gz','wt') as stream:
        for s,_ in reserved:stream.write(json.dumps(s)+'\n')
    pending=base[base.status=='no_element_scattering_data:Ac']
    pending.to_csv(dest/'pending-originals.csv',index=False)
    full=list(base[base.status=='ready_nuclear'].id)+[r['id'] for r in manifest]
    assert len(full)==len(set(full))==9999
    print('Additional original inputs',n_original,'reserves',len(reserved),'pending actinium',len(pending))


if __name__=='__main__':
    main()
