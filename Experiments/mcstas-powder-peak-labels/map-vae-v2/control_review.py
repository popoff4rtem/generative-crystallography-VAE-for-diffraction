"""Measure the no-model interpolation floor from independently rendered images."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def score(a,b):
    # The filter's valid interior equals the window convention in evaluate.py.
    mean=lambda x:uniform_filter(x,size=(1,7,7),mode='nearest')
    ma,mb=mean(a),mean(b)
    factor=49/48
    s=((2*ma*mb+.0001)*(2*(mean(a*b)-ma*mb)*factor+.0009))/((ma*ma+mb*mb+.0001)*((mean(a*a)-ma*ma+mean(b*b)-mb*mb)*factor+.0009))
    return dict(psnr=float(-10*np.log10(max(((a-b)**2).mean(),1e-14))),ssim=float(s[:,3:-3,3:-3].mean()))

def main():
    p=argparse.ArgumentParser();p.add_argument('control',type=Path);p.add_argument('out',type=Path);opt=p.parse_args()
    with np.load(opt.control) as f:maps=f['maps'];meta=json.loads(str(f['metadata']))
    records=[];fig,ax=plt.subplots(2,5,figsize=(11,4.7),layout='constrained')
    for formula,axis,seed in sorted({(m['formula'],m['axis'],m['seed']) for m in meta}):
        rows=sorted((i for i,m in enumerate(meta) if (m['formula'],m['axis'],m['seed'])==(formula,axis,seed)),key=lambda i:meta[i]['factor'])
        true=maps[rows]
        mix=true[0]*(1-np.linspace(0,1,5,dtype='f')[:,None,None])+true[-1]*np.linspace(0,1,5,dtype='f')[:,None,None]
        rep=maps[[next(j for j,m in enumerate(meta) if m['axis']==axis and m['formula']==formula and m['factor']==meta[i]['factor'] and m['seed']!=seed) for i in rows]]
        records.append(dict(formula=formula,axis=axis,seed=seed,peak_counts=[meta[i]['peaks'] for i in rows],
                            crossfade=score(mix[1:-1],true[1:-1]),second_seed=score(rep[1:-1],true[1:-1])))
        if axis=='isotropic' and seed==4111:
            ir=sorted({m['formula'] for m in meta}).index(formula)
            for j,img in enumerate(true):
                a=ax[ir,j];a.imshow(img,origin='lower',vmin=0,vmax=1,cmap='magma');a.set(xticks=[],yticks=[])
                if ir==0:a.set_title(f"{meta[rows[j]]['factor']:.2f} × a₀")
                if j==0:a.set_ylabel(formula)
    (opt.out/'control-baselines.json').write_text(json.dumps(records,indent=2))
    fig.savefig(opt.out/'control-reference.png',dpi=150,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':main()
