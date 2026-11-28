import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision.models import resnet18
from torchmetrics.functional.image import structural_similarity_index_measure as ssim
from fit import BASE,CACHE,OUT
from generator import Generator

def fid(r,g):
    r=r.astype(float);g=g.astype(float);mr=r.mean(0);mg=g.mean(0);r-=mr;g-=mg
    return float(max(0.,np.sum((mr-mg)**2)+(np.sum(r*r)+np.sum(g*g)-2*np.linalg.svd(r@g.T,compute_uv=False).sum())/(len(r)-1)))
class Evaluator:
    def __init__(self):
        self.dev='mps' if torch.backends.mps.is_available() else 'cpu'
        self.cl=resnet18();self.cl.conv1=torch.nn.Conv2d(1,64,7,2,3,bias=False);self.cl.fc=torch.nn.Linear(512,30)
        weights=BASE/'data/ResNet_18_classifier_diffractions.pth'
        self.cl.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));self.cl.to(self.dev).eval()
        self.extract=torch.nn.Sequential(*list(self.cl.children())[:-1]);self.g=Generator()
        self.target=np.load(CACHE/'target.npy',mmap_mode='r')
        self.g.calibrate(self.target)
    @torch.inference_mode()
    def prep(self,split):
        ix=np.flatnonzero(self.g.split==split);y=self.g.labels[ix]
        self.y=y;self.ref=torch.tensor(self.target[ix].copy()).unsqueeze(1)
        self.real=self.features(self.ref)[0]
        conditions=self.g.condition([self.g.records[c] for c in self.g.classes])
        self.cond=tuple(v[y] for v in conditions)
    def features(self,x):
        ff=[];pp=[]
        for v in x.split(12):
            f=self.extract(v.to(self.dev)*2-1).flatten(1)
            ff.append(f.cpu().numpy());pp.append(self.cl.fc(f).softmax(1).cpu().numpy())
        return np.concatenate(ff),np.concatenate(pp)
    @torch.inference_mode()
    def metrics(self,pred):
        pred=F.interpolate(pred,(250,480),mode='bilinear',align_corners=False,antialias=True)
        f,p=self.features(pred);p=p.astype(float).clip(1e-12)
        s=[]
        for a,b in zip(pred.split(8),self.ref.split(8)):
            s.extend(ssim(a,b,data_range=1.,reduction='none').tolist())
        ps=(-10*(pred-self.ref).square().mean((1,2,3)).log10()).numpy()
        self.last_pixels=np.stack([ps,s])
        self.last_probs=p
        fd={c:fid(self.real[self.y==i],f[self.y==i]) for i,c in enumerate(self.g.classes) if (self.y==i).sum()>1}
        return dict(psnr=float(ps.mean()),ssim=float(np.mean(s)),score=float(np.exp((p*(np.log(p)-np.log(p.mean(0)))).sum(1).mean())),fid=float(np.mean(list(fd.values()))),per_class=fd)
    def render(self,mode,cfg,seed):
        return self.g.draw(self.cond,seed,mode,*cfg)
def main():
    torch.set_num_threads(4)
    e=Evaluator();e.prep('val')
    selection={}
    (OUT/"validation.jsonl").write_text("")
    for mode in ['dit','cvae']:
        candidates=[]
        for t,n,s in [(a,b,1.) for a in [.35,.7,1.] for b in [0,.35,.75]]+[(.6,.35,1.08),(.6,.35,.94)]:
            cfg=[t,n,s]
            row=e.metrics(e.render(mode,cfg,406));row.pop('per_class')
            with (OUT/'validation.jsonl').open('a') as h:h.write(json.dumps(dict(mode=mode,cfg=cfg,**row))+'\n')
            candidates.append((cfg,row))
        # Equal ranks of the four prespecified quality metrics. Baseline test scores are never used for selection.
        from scipy.stats import rankdata
        rank=np.mean([rankdata([r[k]*(1 if k=='fid' else -1) for _,r in candidates]) for k in ('psnr','ssim','score','fid')],axis=0)
        pick=np.lexsort(([r['fid'] for _,r in candidates],rank))[0];selection[mode]=candidates[pick][0]
        print(mode,candidates[pick],flush=True)
    (OUT/'selection.json').write_text(json.dumps(selection,indent=2))
    e.prep('test');allrows=[];images={'reference':e.ref[::6,0].numpy()}
    for mode in ('cvae','dit'):
        for seed in [941,1429,2027,3221,4409]:
            gen=e.render(mode,selection[mode],seed);row=e.metrics(gen)
            if seed==941:images[mode]=gen[::6,0].numpy()
            allrows.append(dict(mode=mode,seed=seed,**row))
    (OUT/'test.json').write_text(json.dumps(allrows,indent=2))
    np.savez_compressed(OUT/'maps.npz',**images,classes=e.g.classes)
    print('Test complete',flush=True)
if __name__=='__main__': main()
