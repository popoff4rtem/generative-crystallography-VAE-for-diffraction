"""Learn on the exact radial encoding of the archived label maps."""
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NB = 1241
PATCH = 16
NT = (NB + PATCH - 1) // PATCH
NZ = 8
ELEMENTS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split()

def properties(c):
    cell = np.asarray(c['cell_A_deg'])
    return np.r_[np.log(cell[:3]), np.cos(np.deg2rad(cell[3:])), np.log(c['volume_A3'])]

def natural(v):
    return np.concatenate([np.exp(v[..., :3]), np.rad2deg(np.arccos(np.clip(v[..., 3:6], -1, 1))), np.exp(v[..., 6:7])], -1)

def condition(c, mean, scale):
    sg = c.get('spacegroup_number') or c.get('parent_spacegroup_number')
    temp = c.get('T_K')
    moments = c.get('moments_in_crystal_axis_units_muB')
    glob = np.r_[(properties(c)-mean)/scale, (sg or 0)/230, sg is not None, (temp or 0)/300, temp is not None, moments is not None]
    sites = []
    for i, el in enumerate(c['species']):
        angle = 2*np.pi*np.array(c['frac'][i])
        moment = moments[i] if moments is not None else [0]*3
        sites.append([ELEMENTS.index(el)+1, *np.sin(angle), *np.cos(angle), c['occupancies'][i], *np.array(moment)/5])
    return np.float32(glob), np.float32(sites)

class Bank:
    def __init__(self, path, device):
        path = Path(path)
        with gzip.open(path/'conditions.jsonl.gz','rt',encoding='utf8') as f:
            records = {c['record_key']:c for c in map(json.loads,f)}
        with np.load(path/'shape-bank.npz') as z:
            r = np.flatnonzero(z['channel']=='I')
            self.keys = z['record_key'][r]
            self.rows = [records[k] for k in self.keys]
            self.bins, self.d = z['pixel_bin'], z['d_A']
            assert len(self.d)==NB
            self.data = {}
            def put(k,x):
                self.data[k] = torch.as_tensor(np.asarray(x),dtype=torch.float32,device=device)
            put('shape',z['shape'][r,1:])
            offsets, peaks, ratios = z['peak_offsets'], z['peak_d_A'], z['peak_height_ratio']
            counts = offsets[r+1]-offsets[r]
            self.truth = [(peaks[offsets[i]:offsets[i+1]], ratios[offsets[i]:offsets[i+1]]) for i in r]
            peak = np.zeros((len(r),NB),np.float32)
            height = np.zeros_like(peak)
            for i,(ds,rs) in enumerate(self.truth):
                b = np.rint((ds-self.d[0])/(self.d[1]-self.d[0])).astype(int).clip(0,NB-1)
                peak[i,b],height[i,b] = 1,rs
            put('peak',peak)
            put('height',height)
            put('count',counts)
        with np.load(path/'raw-profiles.npz') as z:
            raw=np.asarray(z['I_sum'][r],dtype=np.float32)
            put('raw',raw/np.maximum(raw.max(axis=1,keepdims=True),1e-20))
        self.split = {s:np.array([i for i,c in enumerate(self.rows) if c['split']==s]) for s in ['train','validation','test','control']}
        phys = np.float32([properties(c) for c in self.rows])
        train=phys[self.split['train']]
        self.mean,self.scale=train.mean(0),train.std(0).clip(.01)
        put('phys',(phys-self.mean)/self.scale)
        context = [condition(c,self.mean,self.scale) for c in self.rows]
        sites = np.zeros((len(r),max(len(s) for _,s in context),11),np.float32)
        for i,(_,s) in enumerate(context): sites[i,:len(s)] = s
        put('global',np.array([g for g,_ in context]))
        put('sites',sites)
    def batch(self, indices):
        return {k:x[indices] for k,x in self.data.items()}

class Mixer(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.norm=nn.LayerNorm(w)
        self.conv=nn.Conv1d(w,w,3,padding=1)
        self.proj=nn.Linear(w,w)
    def forward(self,x):
        h=self.conv(self.norm(x).transpose(1,2)).transpose(1,2)
        return x+self.proj(F.gelu(h))

class VAE(nn.Module):
    def __init__(self,w=64):
        super().__init__()
        self.patch=nn.Linear(2*PATCH,w)
        self.pos=nn.Parameter(torch.randn(1,NT,w)*.02)
        self.enc=nn.Sequential(Mixer(w),Mixer(w))
        self.toz=nn.Linear(w,2*NZ)
        self.globalz=nn.Sequential(nn.Flatten(1),nn.Linear(NT*w,64),nn.GELU(),nn.Linear(64,2*NZ))
        self.up=nn.Linear(NZ,w)
        self.context=nn.Linear(NZ,w)
        self.dec=nn.Sequential(Mixer(w),Mixer(w))
        self.out=nn.Linear(w,4*PATCH)
        self.smooth=nn.Conv1d(4,4,5,padding=2)
        self.inv=nn.Sequential(nn.Linear(NZ,48),nn.GELU(),nn.Linear(48,7))
        self.count=nn.Sequential(nn.Linear(2*NZ,48),nn.GELU(),nn.Linear(48,1))
    def encode(self,shape,raw):
        x=torch.stack([shape,raw],1)
        x=F.pad(x,(0,NT*PATCH-NB)).reshape(len(x),2,NT,PATCH).transpose(1,2).reshape(len(x),NT,-1)
        h=self.enc(self.patch(x)+self.pos)
        stats=torch.cat([self.globalz(h)[:,None],self.toz(h)],1)
        mu,lv=stats.chunk(2,-1)
        return mu,lv.clamp(-10,5)
    def decode(self,z):
        g,local=z[:,0],z[:,1:]
        h=self.dec(self.up(local)+self.context(g)[:,None]+self.pos)
        scores=self.out(h).reshape(len(z),NT,4,PATCH).transpose(1,2).reshape(len(z),4,-1)[:,:,:NB]
        scores=scores+self.smooth(scores)
        return scores,self.inv(g),self.count(torch.cat([g,local.mean(1)],-1)).squeeze(-1)

class DiT(nn.Module):
    def __init__(self,w=96):
        super().__init__()
        self.x=nn.Linear(NZ,w)
        self.pos=nn.Parameter(torch.randn(1,NT+1,w)*.02)
        self.time=nn.Sequential(nn.Linear(32,w),nn.SiLU(),nn.Linear(w,w))
        self.glob=nn.Linear(12,w)
        self.atom=nn.Embedding(119,w,padding_idx=0)
        self.site=nn.Linear(10,w)
        self.blocks=nn.ModuleList(nn.TransformerDecoderLayer(w,4,3*w,dropout=0,batch_first=True,norm_first=True) for _ in range(3))
        self.output=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,NZ))
    def forward(self,z,t,g,s):
        freq=torch.exp(torch.linspace(0,6,16,device=z.device))
        angle=t[:,None]*freq
        time=self.time(torch.cat([angle.sin(),angle.cos()],-1))
        glob=self.glob(g)
        h=self.x(z)+self.pos+time[:,None]+glob[:,None]
        mem=torch.cat([glob[:,None],self.atom(s[:,:,0].long())+self.site(s[:,:,1:])],1)
        mask=F.pad(s[:,:,0]==0,(1,0),value=False)
        for layer in self.blocks:h=layer(h,mem,memory_key_padding_mask=mask)
        return self.output(h)

def schedule(t):
    angle=(t+.008)/1.008*(torch.pi/2)
    return angle.cos()[:,None,None],angle.sin()[:,None,None]

@torch.no_grad()
def sample(model,g,s,mean,std,noise,steps=32):
    z=noise
    ts=torch.linspace(.999,0,steps+1,device=z.device)
    for t,nt in zip(ts[:-1],ts[1:]):
        a,b=schedule(t.expand(len(z)))
        na,nb=schedule(nt.expand(len(z)))
        v=model(z,t.expand(len(z)),g,s)
        z=na*(a*z-b*v)+nb*(b*z+a*v)
    return z*std+mean
