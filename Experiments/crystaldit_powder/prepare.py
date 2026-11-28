"""Attach structure tokens and powder reflections to the immutable detector records."""
import argparse, csv, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.utils.extmath import randomized_svd
import torch

D=Path(__file__).resolve().parent/'data'
def structure_cache():
    refs=pd.read_csv(D/'reference_cells.csv').set_index('class_key')
    powder=pd.read_csv(D/'properties.csv').set_index('class_key')
    refl=pd.read_csv(D/'reflections.csv')
    periodic=json.loads((D/'period-group.json').read_text())
    import gemmi
    result={}
    for name in sorted(refs.index):
        row=refs.loc[name]; raw=(D/(name+'.laz')).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==row.sha256_reflection_file
        s=raw.decode('latin1')
        cell=list(map(float,re.search(r'^#\s*CELL\s+([^\n]+)',s,re.M|re.I)[1].split()[:6]))
        a,b,c,al,be,ga=cell
        unit=gemmi.UnitCell(*cell)
        lattice=np.array(unit.orth.mat).T
        sites=[]
        for ln in re.findall(r'^#\s*ATOM\s+([^\n]+)',s,re.M|re.I):
            fields=ln.split(); elem=re.sub(r'\d','',fields[0]).capitalize()
            z=gemmi.Element(elem).atomic_number
            start=1 if name in ('UO2','Cu2MnAl') else 2
            xyz=np.mod(np.array(fields[start:start+3],float),1).tolist()
            period,group=periodic[str(z)]
            sites.append(dict(element=elem,Z=z,fractional=xyz,period=period,group=group))
        assert sites and np.isclose(abs(np.linalg.det(lattice)),row.volume_CELL_A3,rtol=1e-5)
        peaks=refl[refl.class_key==name][['h','k','l','d_A','jF2']].to_dict('records')
        result[name]=dict(formula=row.formula,phase=row.phase,cell_A_deg=cell,lattice_A=lattice.tolist(),sites=sites,
                          site_convention='listed McStas sites in supplied setting, no symmetry expansion',reflections=peaks,
                          cell_consistent=bool(row.cell_matches_hkl_1pct),map_evidence=bool(powder.loc[name].eligible),
                          source=row.source,sha256=row.sha256_reflection_file,reference=str(row.source_reference))
    (D/'structures.json').write_text(json.dumps(result,indent=1,allow_nan=False))
    return result

def tensors(records):
    # A fixed set of atom, lattice and powder-line tokens. Reference axes are those of the simulation.
    X=[]; descriptors=[]
    for r in records:
        sites=sorted(r['sites'],key=lambda a:(a['Z'],*a['fractional']))
        tokens=[]
        for atom in sites:
            tokens.append([1,0,0,2*atom['period']/7-1,2*atom['group']/18-1,*atom['fractional']])
        for i,v in enumerate(r['lattice_A']):
            tokens.append([0,1,0,i/2,0,*list(np.array(v)/46.7425)])
        peaks=sorted(r['reflections'],key=lambda v:-v['jF2'])[:12]
        maxpow=max(v['jF2'] for v in peaks)
        for p in peaks:
            tokens.append([0,0,1,p['d_A']/6,p['jF2']/maxpow,*[p[k]/12 for k in ('h','k','l')]])
        X.append(tokens)
        comp=np.mean([[s['period']/7,s['group']/18] for s in sites],axis=0)
        cell=np.array(r['cell_A_deg'])
        ds=np.array([p['d_A'] for p in peaks]);wt=np.array([p['jF2'] for p in peaks]);wt/=wt.sum()
        descriptors.append([*np.log(cell[:3]),*np.cos(np.deg2rad(cell[3:])),*comp,
                            max(p['d_A'] for p in r['reflections']),ds@wt,np.sqrt(((ds-ds@wt)**2)@wt)])
    n=max(map(len,X))
    return np.array([x+[[0]*8]*(n-len(x)) for x in X],np.float32),np.asarray(descriptors,np.float32)

def main():
    p=argparse.ArgumentParser();p.add_argument('pkl');p.add_argument('out',type=Path);args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    records=structure_cache();frame=pd.read_pickle(args.pkl);spl=pd.read_csv(D/'manifest.csv')
    # Normalized dataset: a separately versioned, lossless matrix table and material table with a foreign key.
    assert set(frame.Crystal)==set(records)
    sample_index=frame.drop(columns=['Matrix','powder_structure'], errors='ignore').copy()
    sample_index['structure_key']=frame.Crystal
    sample_index['matrix_sha256']=[hashlib.sha256(np.ascontiguousarray(x,dtype='<f4').tobytes()).hexdigest() for x in frame.Matrix]
    sample_index['split']=sample_index.matrix_sha256.map(spl.set_index('key').split).fillna('outside_original_selection')
    sample_index.to_json(D/'samples.jsonl',orient='records',lines=True)
    # Give every row a physical record, including all rows outside the experiment split.
    frame['powder_structure']=frame.Crystal.map(records)
    frame.to_pickle(args.out/'diffraction_with_structures.pkl',protocol=5)
    classes=sorted(records)
    assert np.array_equal(sample_index.matrix_sha256.iloc[spl.row].values,spl.key)
    x=np.stack([frame.Matrix.iloc[i] for i in spl.row]).astype('float32').reshape(len(spl),-1)
    train=spl.split.values=='train'
    center=x[train].mean(0)
    # Select train-only modes on a downsampled linear sketch; regress native detector loadings on their scores.
    # This retains high-resolution output and avoids an 1800-by-120000 iterative eigensolve.
    sketch=x.reshape(-1,125,2,120,4).mean((2,4)).reshape(len(x),-1)
    pca=PCA(n_components=96,svd_solver='randomized',random_state=406)
    pca.fit(sketch[train]);coef=pca.transform(sketch);sc=np.maximum(coef[train].std(0),.001);coef/=sc
    basis=np.linalg.lstsq(coef[train].astype('float64'),(x[train]-center).astype('float32'),rcond=1e-6)[0].astype('float32')
    tok,feat=tensors([records[k] for k in classes])
    np.savez(args.out/'basis.npz',center=center,basis=basis,coef=coef.astype('float32'),tokens=tok,feat=feat,
             label=spl.label,split=spl.split.to_numpy(dtype=str),classes=classes,keys=spl.key.to_numpy(dtype=str),
             sketch_center=pca.mean_,sketch_components=pca.components_,sc=sc)
    np.save(args.out/'target.npy',x.reshape(-1,250,480))
    print('PCA train explained fraction',pca.explained_variance_ratio_.sum(),flush=True)
if __name__=='__main__':main()
