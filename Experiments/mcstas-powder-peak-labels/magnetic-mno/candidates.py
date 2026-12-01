"""One held-out MnO composition and 9,999 distinct reduced training compositions."""
from pathlib import Path
import ast, hashlib, sys, json, gzip
from math import gcd
from functools import reduce
from collections import Counter
import gemmi
import pandas as pd

OUT=Path(__file__).resolve().parent
REV='f857f598d6f6cca5dc1ea0582d228f12dcc2c2ea'
ANALOG={
'mp-19009':('NiO','rocksalt parent; type-II AFM','10.1103/PhysRev.110.1333'),
'mp-2065':('MnS','alpha-MnS, rocksalt type-II AFM','10.1103/PhysRev.104.924'),
'mp-560902':('MnF2','rutile AFM, two sublattices','10.1103/PhysRev.90.779'),
'mp-555908':('CoF2','rutile AFM, two sublattices','10.1103/PhysRev.90.779'),
'mp-559798':('NiF2','rutile AFM; distinct moment direction','10.1103/PhysRev.90.779')}
src=Path(sys.argv[1])
assert hashlib.sha256(src.read_bytes()).hexdigest()=='133bab58dba02d316f9f91174839f17802dce648be4e8659d1a42b32b97fa01d'
df=pd.read_csv(src)
df['analog']=df.material_id.isin(ANALOG)
df['tie']=df.material_id.map(lambda t:hashlib.sha256(('MnO-blind-v1|'+t).encode()).hexdigest())
df=df[~df.elements.map(lambda t:set(ast.literal_eval(t))=={'Mn','O'})].copy()
# Choose a single polymorph per formula to keep the size in chemically distinct units.
df=df.sort_values(['analog','e_above_hull','tie'],ascending=[False,True,True]).drop_duplicates('pretty_formula')
df=df.sort_values(['analog','tie'],ascending=[False,True])
manifest=[]; seen=set()
cell_tags=['length_a','length_b','length_c','angle_alpha','angle_beta','angle_gamma']
with gzip.open(OUT/'training-structures.jsonl.gz','wt') as out:
    for row in df.itertuples():
        b=gemmi.cif.read_string(row.cif).sole_block()
        nums=Counter(str(s) for s in b.find_values('_atom_site_type_symbol'))
        occ=list(map(float,b.find_values('_atom_site_occupancy')))
        if not nums or any(abs(o-1)>1e-8 for o in occ):continue
        common=reduce(gcd,nums.values())
        key=';'.join(f'{s}:{n//common}' for s,n in sorted(nums.items()))
        if key in seen or set(nums)=={'Mn','O'}:continue
        seen.add(key)
        cell=[float(b.find_value('_cell_'+s)) for s in cell_tags]
        formula,mag,doi=ANALOG.get(row.material_id,(row.pretty_formula,'unverified',''))
        assert formula==row.pretty_formula
        rec=dict(id=row.material_id,split='candidate_train',formula=formula,composition_key=key,
                 **dict(zip(cell_tags,cell)),spacegroup_number=int(df.loc[row.Index,'spacegroup.number']),
                 magnetic_evidence=mag,magnetic_doi=doi,origin='MP-20 train '+REV)
        manifest.append(rec)
        out.write(json.dumps({'id':row.material_id,'cif':row.cif},ensure_ascii=False)+'\n')
        if len(manifest)==9999:break
assert len(manifest)==9999 and {r['id'] for r in manifest}.issuperset(ANALOG)
target=dict(id='control-MnO',split='blind_control',formula='MnO',composition_key='Mn:1;O:1',
            **dict(zip(cell_tags,[5.45583,3.15006,6.22984,90,125.6659,90])),
            spacegroup_number=225,cell_setting='magnetic conventional BNS 15.90; spacegroup_number refers to cubic parent',magnetic_evidence='single k, BNS 15.90; low T reference in separate directory',
            magnetic_doi='10.1107/S205252062400756X',origin='Pomjakushin Table 1, MnO at 2 K')
tab=pd.DataFrame([target,*manifest]);assert tab.composition_key.is_unique and tab.id.is_unique
tab.to_csv(OUT/'candidate-index.csv.gz',index=False)
pd.DataFrame(manifest)[['id','formula','composition_key',*cell_tags,'spacegroup_number']].to_csv(OUT/'training-index.csv.gz',index=False)
tab[tab.id.isin(ANALOG)].to_csv(OUT/'magnetic-analogs.csv',index=False)
print(len(tab),len(seen),tab.spacegroup_number.nunique(),tab.split.value_counts().to_dict())
