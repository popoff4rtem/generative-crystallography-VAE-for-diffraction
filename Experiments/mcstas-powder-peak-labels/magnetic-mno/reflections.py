"""MnO at 2 K, unpolarised elastic Bragg scattering in the Cc2/c cell."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import gemmi

OUT=Path(__file__).resolve().parent
# Pomjakushin, Table 1, freely refined 2 K monoclinic setting, BNS 15.90.
cell=gemmi.UnitCell(5.45583,3.15006,6.22984,90,125.6659,90)
direct=np.array(cell.orth.mat)
# Signed magnetic centring, plus unique sites of the published Mn and O orbits.
translations=np.array([[0,0,0],[0,0,.5],[.5,.5,0],[.5,.5,.5]])
sign=np.array([1,-1,1,-1])
# Table 1: moment along crystal axis a.
axis=direct[:,0]/np.linalg.norm(direct[:,0])
tr=np.array([[.5,.5,-1],[.5,-.5,0],[-1,-1,0]])
bmn,bo=-3.73,5.803
rows=[]
for hkl in itertools.product(range(-14,15),repeat=3):
    if next((v for v in hkl if v),0) <= 0: continue
    h=np.array(hkl); d=cell.calculate_d(hkl)
    if d<.55:continue
    q=np.linalg.solve(direct.T,h)
    s2=.25/d**2
    ff=.4220*np.exp(-17.684*s2)+.5948*np.exp(-6.005*s2)+.0043*np.exp(.609*s2)-.0219
    mn=np.exp(-8*np.pi**2*.00297*s2)
    ox=np.exp(-8*np.pi**2*.00415*s2)
    ph=np.exp(2j*np.pi*(translations@h))
    nuc=(bmn*mn+bo*ox*np.exp(2j*np.pi*np.dot([0,.5,.75],h)))*ph.sum()
    mag=2.695*4.61*ff*mn*np.dot(sign,ph)
    n=abs(nuc)**2/100
    m=abs(mag)**2*(1-(q@axis/np.linalg.norm(q))**2)/100
    if n+m<1e-10:continue
    parent=np.linalg.solve(tr,h)
    rows.append([*h,2,d,n,m,*parent])
r=pd.DataFrame(rows,columns='h k l j d_A nuclear_b magnetic_b H K L'.split()).sort_values('d_A',ascending=False)
r.to_csv(OUT/'reflections.csv',index=False)
assert np.allclose(r[['H','K','L']]*2,np.round(r[['H','K','L']]*2))
# Merge metrically coincident poles; PowderN expects the summed multiplicity once.
lines=[]
for _,g in r.groupby(r.d_A.round(8),sort=False):
    a=g.iloc[0];j=g.j.sum(); f=np.average(g.nuclear_b+g.magnetic_b,weights=g.j)
    lines.append(f'{int(a.h)} {int(a.k)} {int(a.l)} {j} {a.d_A:.10f} {f:.10g}')
header=f'''# MnO 2 K, 4 Mn + 4 O, nuclear and magnetic |F_perp|^2 in barns.
# Vc {cell.volume}
# nb_atoms 8
# sigma_abs {(13.3+.00019)/2}
# sigma_inc {(.40+.0008)/2}
# column_h 1
# column_k 2
# column_l 3
# column_j 4
# column_d 5
# column_F2 6
'''
(OUT/'MnO_2K.laz').write_text(header+'\n'.join(lines)+'\n')
print(r.head(12).round(3).to_string(index=False))
