"""Experimental ordered states for the five analogues. See metadata for sources and assumptions."""
from itertools import product
from pathlib import Path
import hashlib
import io
import json
import tarfile

import gemmi
import numpy as np
import pandas as pd

from prepare_powders import neutron_data

# Isotropic free-ion <j0>, Brown, International Tables C. No orbital j2 term is fitted.
FORM = {
    'Mn':(.4220,17.684,.5948,6.005,.0043,-.609,-.0219),
    'Co':(.4332,14.3553,.5857,4.6077,-.0382,.1338,.0179),
    'Ni':(.0163,35.8826,.3916,13.2233,.6052,4.3388,-.0133)
}
OUT=Path(__file__).resolve().parent/'magnetic'


def state(mid,formula,cell,species,xyz,mom,u,temperature,doi,entry):
    return dict(id=mid,formula=formula,cell_A_deg=cell,species=species,frac=np.asarray(xyz).tolist(),
                moments_in_crystal_axis_units_muB=np.asarray(mom).tolist(),Uiso_A2=u,T_K=temperature,
                citation='https://doi.org/'+doi,
                structure_source='https://www.cryst.ehu.eus/magndata/index.php?index='+entry if entry else 'https://arxiv.org/src/2509.11715')


def structures():
    # Rutile fluorides: expanded translations and moment signs in the database setting.
    for mid,ion,a,c,x,m1,m2,t,doi,entry in [
        ('mp-560902','Mn',4.8736,3.3,.30464,[0,0,4.6],[0,0,-4.6],None,'10.1139/p10-081','0.15'),
        ('mp-555908','Co',4.69410,3.16980,.30323,[0,0,2.60],[0,0,-2.60],15,'10.1107/S0108767303022803','0.178'),
        ('mp-559798','Ni',4.71000,3.11800,.30330,[-2,.03,0],[2,.03,0],None,'10.1088/0022-3719/14/33/023','0.36')
    ]:
        pos=[[0,0,0],[.5,.5,.5],[x,x,0],[.5+x,.5-x,.5],[.5-x,.5+x,.5],[1-x,1-x,0]]
        yield state(mid,ion+'F2',[a,a,c,90,90,90],[ion]*2+['F']*4,pos,[m1,m2]+[[0,0,0]]*4,[0]*6,t,doi,entry)
    trans=np.array([[0,0,0],[0,0,.5],[.5,.5,0],[.5,.5,.5]])
    moments=np.outer([1,-1,1,-1],[2.283,0,.76])
    yield state('mp-19009','NiO',[5.10964,2.95005,5.89292,90,125.314,90],['Ni']*4+['O']*4,
                np.vstack([trans,(trans+[0,.5,.75])%1]),np.vstack([moments,np.zeros((4,3))]),
                [.00031]*4+[.00132]*4,1.8,'10.1107/S205252062400756X','')
    # Doubled conventional cubic cell, k=(1/2,1/2,1/2), moment perpendicular to [111].
    fcc=np.array([[0,0,0],[0,.5,.5],[.5,0,.5],[.5,.5,0]])
    r=np.concatenate([fcc+i for i in product((0,1),repeat=3)])
    moment=np.outer((-1.)**np.rint(r.sum(axis=1)).astype(int),[3.11,0,-3.11])
    yield state('mp-2065','MnS',[10.40560]*3+[90]*3,['Mn']*32+['S']*32,
                np.vstack([r/2,(r/2+.25)%1]),np.vstack([moment,np.zeros((32,3))]),[0]*64,
                4,'10.1021/acs.jpcc.1c02956','1.619')


def powder(s):
    cell=gemmi.UnitCell(*s['cell_A_deg']);ortho=np.asarray(cell.orth.mat)
    hkl=gemmi.make_miller_array(cell,gemmi.SpaceGroup(1),.55,unique=True)
    d=cell.calculate_d_array(hkl)
    norm_q=hkl@np.linalg.inv(ortho);norm_q/=np.linalg.norm(norm_q,axis=1)[:,None]
    xyz=np.asarray(s['frac']);u=np.asarray(s['Uiso_A2']);species=s['species']
    atoms=np.asarray([neutron_data(e) for e in species])
    m=np.asarray(s['moments_in_crystal_axis_units_muB'])@(ortho/np.linalg.norm(ortho,axis=0)).T
    s2=.25/d**2
    phase=np.exp(2j*np.pi*hkl@xyz.T - 8*np.pi**2*s2[:,None]*u)
    nuc=abs(phase@atoms[:,0])**2 / 100
    a,b,c,e,f,g,j=FORM[species[0]]
    ff=a*np.exp(-b*s2)+c*np.exp(-e*s2)+f*np.exp(-g*s2)+j
    vector=(phase@m)*(ff*2.695)[:,None]
    perp=vector-(vector*norm_q).sum(axis=1)[:,None]*norm_q
    mag=(abs(perp)**2).sum(axis=1)/100
    frame=pd.DataFrame({'h':hkl[:,0],'k':hkl[:,1],'l':hkl[:,2],'d_A':d,'nuclear':2*nuc,'magnetic':2*mag})
    frame=frame[nuc+mag>1e-12].sort_values('d_A',ascending=False)
    groups=frame.groupby(frame.d_A.round(9),sort=False)
    table=groups[['h','k','l','d_A']].first()
    table[['nuclear','magnetic']]=groups[['nuclear','magnetic']].sum()
    assert table.magnetic.max()>0 and table.nuclear.max()>0
    f=io.StringIO()
    f.write(f"# {s['formula']} elastic nuclear + ordered magnetic; total F2 in barns, effective j=1\n")
    f.write(f'# Vc {cell.volume:.12g}\n# nb_atoms {len(xyz)}\n# sigma_abs {atoms[:,1].mean():.12g}\n# sigma_inc {atoms[:,2].mean():.12g}\n')
    f.write('# unit_F2 barn\n# column_h 1\n# column_k 2\n# column_l 3\n# column_j 4\n# column_d 5\n# column_F2 6\n# h k l j d_A total_jF2 nuclear_jF2 magnetic_jF2\n')
    values=np.column_stack([table[['h','k','l']],np.ones(len(table)),table.d_A,table.nuclear+table.magnetic,table.nuclear,table.magnetic])
    np.savetxt(f,values,fmt=['%d']*4+['%.10f']+['%.12g']*3)
    return f.getvalue().encode(),len(table)


def main():
    OUT.mkdir(exist_ok=True)
    states=list(structures())
    records=[]
    with tarfile.open(OUT/'nuclear-inputs.tar.gz','w:gz') as tar:
        for s in states:
            payload,n=powder(s)
            info=tarfile.TarInfo(s['id']+'.laz')
            info.size=len(payload);tar.addfile(info,io.BytesIO(payload))
            records.append(dict(id=s['id'],formula=s['formula'],channel='nuclear_magnetic',status='ready_magnetic',
                                d_min_A=.55,reflection_rows=n,laz_sha256=hashlib.sha256(payload).hexdigest(),
                                T_K=s['T_K'],citation=s['citation']))
    (OUT/'structures.json').write_text(json.dumps(states,indent=2)+'\n')
    pd.DataFrame(records).to_csv(OUT/'render-index.csv',index=False)
    print([(r['formula'],r['reflection_rows']) for r in records])


if __name__=='__main__':
    main()
