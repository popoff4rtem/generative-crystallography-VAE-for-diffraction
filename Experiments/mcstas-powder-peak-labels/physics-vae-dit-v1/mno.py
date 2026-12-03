"""Frozen cell/seed controls. No HRPT profiles or measured peak positions enter the model."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from powder import Bank,condition,NT,NZ,sample
from sticks import features
from assess import load_models,apices,restore,to_numpy

TRANSFORM=np.array([[.5,.5,-1],[.5,-.5,0],[-1,-1,0]])
WINDOWS={'M1':(4.55,5.30),'M3':(1.86,2.11)}
HKL={'M1':[0,0,1],'M3':[1,-1,1]}

def metric(cell):
    a,b,c,alpha,beta,gamma=cell
    ca,cb,cg=np.cos(np.deg2rad([alpha,beta,gamma]))
    return np.array([[a*a,a*b*cg,a*c*cb],[a*b*cg,b*b,b*c*ca],[a*c*cb,b*c*ca,c*c]])

def cell_of(G):
    v=np.sqrt(np.diag(G))
    c=G/np.outer(v,v)
    return [*v,*np.rad2deg(np.arccos(np.clip([c[1,2],c[0,2],c[0,1]],-1,1)))]

def read_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def build_cases(control,path):
    cells=read_csv(path/'Kantor-cell.csv')
    T,a,alpha=np.array(sorted((float(r['T_K']),float(r['a_A']),float(r['alpha_deg'])) for r in cells)).T
    def gm(t):
        cell=[np.interp(t,T,a)]*3+[np.interp(t,T,alpha)]*3
        return TRANSFORM@metric(cell)@TRANSFORM.T
    reference=metric(control['cell_A_deg'])
    cases=[('published-2K',2.,reference,1.)]
    for f in [.97,.985,1.0,1.015,1.03]:
        cases.append(('scale-'+str(f),2.,reference*f*f,1.))
    for temp in (2.,100.,125.):
        # Keep 2 K anchor in Pomjakushin's indexing. Kantor supplies changes of metric.
        G=reference+gm(temp)-gm(2.)
        cases.append(('lattice-'+str(int(temp))+'K',2.,G,1.))
        # Compare ordered and zero-moment ablations without the experimental order-parameter curve.
        cases.append(('temperature-'+str(int(temp))+'K',temp,G,0. if temp>=125 else 1.))
    return cases

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    for arg in ('data','out','reference'):parser.add_argument('--'+arg,required=True)
    opt=parser.parse_args()
    out,refpath=Path(opt.out).resolve(),Path(opt.reference).resolve()
    output=out/'results'
    output.mkdir(exist_ok=True)
    b=Bank(opt.data,'cuda')
    c=b.rows[b.split['control'][0]]
    assert c['formula']=='MnO'
    vae,dit,model,plain,snap=load_models(out)
    ref=np.genfromtxt(refpath/'reflections.csv',names=True,delimiter=',')
    miller=np.stack([ref[n] for n in ('h','k','l')],1)
    occ=np.bincount(b.bins.ravel(),minlength=len(b.d)+1)[1:]
    rows=[];curves={};d=b.d
    seeds=32
    noise=torch.randn((seeds,NT+1,NZ),device='cuda',generator=torch.Generator(device='cuda').manual_seed(77808))
    for name,temp,G,mult in build_cases(c,refpath):
        position=1/np.sqrt(np.einsum('ij,jk,ik->i',miller,np.linalg.inv(G),miller))
        # Fixed 2 K reflection factors, varying d. Zero moment removes magnetic weights exactly.
        table=np.column_stack([miller,ref['j'],position,ref['nuclear_b']+mult**2*ref['magnetic_b']])
        grid,lines=features(table,d)
        grid=torch.as_tensor(grid,device='cuda').float().repeat(seeds,1)/255
        lines=torch.as_tensor(lines,device='cuda').expand(seeds,-1,-1)
        cc=dict(c,cell_A_deg=cell_of(G),volume_A3=float(np.sqrt(np.linalg.det(G))),T_K=temp,
                moments_in_crystal_axis_units_muB=(np.array(c['moments_in_crystal_axis_units_muB'])*mult).tolist())
        g,s=condition(cc,b.mean,b.scale)
        s=torch.as_tensor(s,device='cuda').expand(seeds,-1,-1)
        g=torch.as_tensor(g,device='cuda').expand(seeds,-1)
        fn=lambda z,t,g,s:model(z,t,g,s,grid,lines)
        for label,denoiser,stats in [('reflections',fn,snap),('structure',dit,plain)]:
            z=sample(denoiser,g,s,stats['mean'],stats['std'],noise)
            scores,_,counts=vae.decode(z)
            curves_one=[]
            for n,((shape,raw,score,height),count) in enumerate(zip(to_numpy(scores.sigmoid()),to_numpy(counts))):
                idx,heights=apices(shape,score,height,count)
                profile,_=restore(shape,idx,heights,occ)
                curves_one.append(profile)
                smooth=gaussian_filter1d(profile,1)
                peaks,props=find_peaks(smooth,prominence=.035)
                for group,(lo,hi) in WINDOWS.items():
                    ids=np.flatnonzero((d[peaks]>=lo)&(d[peaks]<=hi))
                    peak=peaks[ids[np.argmax(props['prominences'][ids])]] if len(ids) else None
                    h=np.array(HKL[group])
                    physical=1/np.sqrt(h@np.linalg.inv(G)@h)
                    rows.append(dict(model=label,case=name,seed=n,group=group,T_K=temp,volume=cc['volume_A3'],moment_fraction=mult,ideal_d_A=physical if mult else None,found=peak is not None,generated_d_A=float(d[peak]) if peak is not None else None))
            curves[label+'_'+name]=np.float32(curves_one)
    with (output/'mno-seeds.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    np.savez_compressed(output/'mno-profiles.npz',d=d,**curves)
    print('MnO generated cases x models x draws',len(rows)//2,flush=True)
if __name__=='__main__':main()
