"""Generate from a structural record supplied by the caller, optionally after uniform dilation."""
import argparse, copy, json
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from fit import BASE,CACHE,OUT,ConditionalVAE,ConditionalDiT,reverse
from prepare import tensors

def scale_structure(record,ratio):
    if not np.isfinite(ratio) or ratio<=0: raise ValueError("Positive dilation required")
    r=copy.deepcopy(record)
    r['lattice_A']=(np.array(r['lattice_A'])*ratio).tolist()
    r['cell_A_deg'][:3]=(np.array(r['cell_A_deg'][:3])*ratio).tolist()
    for p in r['reflections']:p['d_A']*=ratio
    return r

def scale_key(r):
    length=np.linalg.det(r['lattice_A'])**(1/3)
    # Isotropic strain leaves the cell shape, site chemistry and relative d spacings invariant.
    reduced=scale_structure(r,1/length); _,f=tensors([reduced])
    strengths=sorted(reduced['reflections'],key=lambda p:-p['jF2'])[:8]
    ds=[p['d_A'] for p in strengths]
    signature=np.r_[f[0],np.pad(ds,(0,8-len(ds)))]
    return length,signature

class Generator:
    def __init__(self):
        pack=np.load(CACHE/'basis.npz')
        self.classes=list(pack['classes'])
        self.records=json.loads((BASE/'data/structures.json').read_text())
        self.tokens=torch.tensor(pack['tokens'])
        self.coef=torch.tensor(pack['coef'])
        self.basis=torch.tensor(pack['basis'])
        self.center=torch.tensor(pack['center'])
        self.labels=pack['label']; self.split=pack['split']
        self.net=ConditionalVAE();self.net.load_state_dict(torch.load(OUT/'cvae.pt',weights_only=True));self.net.eval()
        self.dit=ConditionalDiT().eval()
        from normal_latent import GaussianCoordinates
        self.flow=GaussianCoordinates(OUT/"coordinate-transform.npz")
        self.dit.load_state_dict(torch.load(OUT/"physical-dit.pt",weights_only=True))
        keys=[scale_key(self.records[c]) for c in self.classes]
        self.length=np.array([k[0] for k in keys]);self.keys=np.stack([k[1] for k in keys])
        self.seen=np.unique(self.labels[self.split=='train'])
        self.std=self.keys[self.seen].std(0).clip(.04)
        if (OUT/'decoder_calibration.npz').exists():
            a=np.load(OUT/'decoder_calibration.npz');self.bias=torch.tensor(a['bias']);self.rms=torch.tensor(a['rms'])

    def condition(self,records):
        key=[scale_key(r) for r in records]
        distances=cdist(np.stack([v[1] for v in key])/self.std,self.keys/self.std)
        w=1/np.maximum(distances,1e-7)**4
        w[:,~np.isin(np.arange(len(self.classes)),self.seen)]=0
        w/=w.sum(1,keepdims=True)
        ratio=np.array([k[0] for k in key])/np.exp(w@np.log(self.length))
        nominal=[scale_structure(r,1/s) for r,s in zip(records,ratio)]
        tokens,_=tensors(nominal)
        with torch.no_grad(): h=self.net.struct(torch.tensor(tokens))
        return h,torch.tensor(w,dtype=torch.float32),torch.tensor(ratio,dtype=torch.float32)

    @torch.no_grad()
    def calibrate(self,targets):
        # Fit the detector-space bias left after the PCA decoder and the unresolved residual variance on train.
        contexts=self.net.struct(self.tokens);means=[];variances=[]
        for i in range(len(self.classes)):
            ix=np.flatnonzero((self.split=='train')&(self.labels==i))
            if not len(ix):
                means.append(torch.zeros_like(self.center));variances.append(torch.zeros_like(self.center));continue
            mu,_=self.net.encode(self.coef[ix]);pred=self.net.decode(mu,contexts[i:i+1].expand(len(ix),-1))@self.basis+self.center
            residual=torch.tensor(targets[ix].copy()).reshape_as(pred)-pred
            means.append(residual.mean(0));variances.append(residual.std(0))
        self.bias=torch.stack(means);self.rms=torch.stack(variances)
        np.savez_compressed(OUT/'decoder_calibration.npz',bias=self.bias.numpy(),rms=self.rms.numpy())

    @torch.no_grad()
    def draw(self,conditions,seed,mode,temp,noise_strength,sharpen=1,native=False):
        context,w,ratio=conditions
        gen=torch.Generator().manual_seed(seed)
        noise=torch.randn((len(context),16),generator=gen)
        center=self.net.prior(context)
        if mode=='dit':
            gaussian_z=reverse(self.dit,noise,context)
            raw=torch.from_numpy(self.flow.inverse(gaussian_z.numpy()))
            z=center+(raw-center)*temp
        else:
            raw=center+noise*temp
            z=torch.from_numpy(self.flow.inverse(self.flow.transform(raw.numpy())))
        pred=self.net.decode(z,context)@self.basis+self.center+w@self.bias
        texture=torch.randn(pred.shape,generator=gen)
        pred=(pred*sharpen+noise_strength*(w@self.rms)*texture).clamp(0,1).view(-1,1,250,480)
        if (ratio-1).abs().max()>1e-5:
            axis=torch.linspace(-1,1,250);col=torch.linspace(-1,1,480)
            yy,xx=torch.meshgrid(axis,col,indexing='ij')
            wavelength=.1+(yy+1)*4.95
            sample_y=(wavelength[None]/ratio[:,None,None]-.1)/4.95-1
            grid=torch.stack([xx.expand_as(sample_y),sample_y],-1)
            pred=F.grid_sample(pred,grid,align_corners=True)
        if native:
            return pred
        return F.interpolate(pred,(512,512),mode='bilinear',align_corners=False,antialias=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('structure',help='JSON file with one structural record');p.add_argument('output');p.add_argument('--seed',type=int,default=941);p.add_argument('--scale',type=float,default=1.)
    a=p.parse_args();g=Generator()
    r=scale_structure(json.loads(open(a.structure).read()),a.scale)
    cfg=json.loads((OUT/'selection.json').read_text())['dit']
    np.save(a.output,g.draw(g.condition([r]),a.seed,'dit',*cfg)[0,0].numpy())
