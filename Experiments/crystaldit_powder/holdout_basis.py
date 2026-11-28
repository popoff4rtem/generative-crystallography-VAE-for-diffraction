"""A fully material-disjoint assessment; rebuild the detector basis on the remaining 25 powders."""
import numpy as np
from sklearn.decomposition import PCA
from pathlib import Path
from fit import BASE
hold={'Ba','C_diamond','Ge','Mo','Zn'}
src=BASE/'cache'
out=BASE/'holdout';out.mkdir(exist_ok=True)
p=np.load(src/'basis.npz');x=np.load(src/'target.npy',mmap_mode='r')
split=p['split'].astype('U16')
novel=np.isin(p['classes'][p['label']],list(hold))
split[novel&(split!='test')]='unused';split[novel&(split=='test')]='novel'
tr=split=='train'
sketch=x.reshape(-1,125,2,120,4).mean((2,4)).reshape(len(x),-1)
proj=PCA(n_components=96,svd_solver='randomized',random_state=406).fit(sketch[tr]);coef=proj.transform(sketch);sc=coef[tr].std(0).clip(.001);coef/=sc
center=x[tr].mean(0).ravel();basis=np.linalg.lstsq(coef[tr].astype(float),x[tr].reshape(sum(tr),-1)-center,rcond=1e-6)[0].astype('float32')
np.savez(out/'basis.npz',center=center,basis=basis,coef=coef,tokens=p['tokens'],feat=p['feat'],label=p['label'],split=split,classes=p['classes'],keys=p['keys'],sketch_center=proj.mean_,sketch_components=proj.components_,sc=sc)
if not (out/'target.npy').exists():(out/'target.npy').symlink_to(src/'target.npy')
