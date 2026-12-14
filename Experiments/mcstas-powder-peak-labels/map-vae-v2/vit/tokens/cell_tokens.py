"""Read three lattice tokens from a spatial ViT latent without feeding them to the VAE."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
RUN=HERE/'run'
VIT=HERE.parent
sys.path.insert(0,str(VIT))
from fit import PROJECT,posterior,restore,dataset,gaussian_loss


def descriptors(geometry):
    # Niggli basis is that of the previous release. Represent a triangular cell by
    # log(a) | log(b), atanh(cos gamma) | log(c), atanh(cos beta), atanh(partial correlation).
    with np.load(geometry) as g:
        x=g['physical']*g['scale']+g['mean']
    ca,cb,cg=x[:,3:].T
    r=(ca-cb*cg)/np.sqrt((1-cb**2)*(1-cg**2))
    assert np.abs(r).max()<1
    return np.stack([x[:,0],x[:,1],np.arctanh(cg),x[:,2],np.arctanh(cb),np.arctanh(r)],1)


def lattice(q):
    # Rotation-fixed, right-handed rows in angstroms. Never regress all nine entries unconstrained.
    a,b,c=q[:,[0,1,3]].clamp(-5,5).exp().unbind(1)
    g,h,r=q[:,[2,4,5]].clamp(-5,5).tanh().unbind(1)
    z=torch.zeros_like(a)
    s=lambda x:(1-x*x).clamp_min(1e-8).sqrt()
    return torch.stack([a,z,z,b*g,b*s(g),z,c*h,c*s(h)*r,c*s(h)*s(r)],1).reshape(-1,3,3)


def lengths_angles(q):
    cell=lattice(q)
    abc=cell.norm(dim=2)
    u=cell/abc[:,:,None]
    pairs=(u[:,[1,2,0]]*u[:,[2,0,1]]).sum(2)
    return torch.cat([abc,torch.rad2deg(torch.acos(pairs.clamp(-1,1)))],1)


class TokenHead(nn.Module):
    """Three learned queries attend to the same latent. Optional causal feedback, no teacher forcing."""
    def __init__(self,serial=False):
        super().__init__()
        self.serial=serial
        self.register_buffer('mean',torch.zeros(6))
        self.register_buffer('scale',torch.ones(6))
        self.features=nn.Sequential(nn.Conv2d(4,32,3,padding=1),nn.SiLU(),
                                    nn.Conv2d(32,64,3,2,1),nn.SiLU(),
                                    nn.Conv2d(64,64,3,2,1),nn.SiLU())
        self.pos=nn.Parameter(torch.randn(1,64,64)*.02)
        self.query=nn.Parameter(torch.randn(1,3,64)*.1)
        self.attn=nn.MultiheadAttention(64,4,batch_first=True)
        self.pool=nn.Linear(64*8*8,64)
        self.out=nn.ModuleList(nn.Sequential(nn.LayerNorm(131),nn.Linear(131,96),
                                  nn.SiLU(),nn.Linear(96,n)) for n in [1,2,3])

    def forward(self,z):
        x=self.features(z)
        patches=x.flatten(2).transpose(1,2)+self.pos
        global_z=self.pool(x.flatten(1))
        queries=self.query.expand(len(z),-1,-1)
        y=self.attn(queries,patches,patches,need_weights=False)[0]
        parts=[]
        for i,readout in enumerate(self.out):
            previous=z.new_zeros(len(z),3)
            if i and self.serial:
                p=torch.cat(parts,dim=1)
                previous=F.pad(p,(0,3-p.size(1)))
            parts.append(readout(torch.cat([global_z,y[:,i],previous],dim=1)))
        return torch.cat(parts,dim=1)

    def decode(self,standard):
        return standard*self.scale+self.mean


def load_trial(name,device='cpu',serial=False):
    state=torch.load(RUN/(name+'.pt'),map_location='cpu',weights_only=True)
    from fit import init
    vae=init(state['cfg'])
    vae.load_state_dict(state['model'])
    mode='serial' if serial or name=='serial' else 'parallel'
    head=TokenHead(mode=='serial')
    head.load_state_dict(state[mode])
    return vae.eval().requires_grad_(False).to(device),head.eval().requires_grad_(False).to(device)


def edit_scale(head,z0,factor,steps=6):
    """Minimum-norm local correction for an isotropic length change. No reference cell or other frame."""
    z=z0.detach()
    goal=head(z).detach().clone()
    goal[:,[0,1,3]]+=torch.log(factor).reshape(-1,1)/head.scale[[0,1,3]]
    for _ in range(steps):
        with torch.enable_grad():
            z=z.detach().requires_grad_(True)
            y=head(z)
            jac=torch.stack([torch.autograd.grad(y[:,j].sum(),z,retain_graph=j<5)[0].flatten(1)
                             for j in range(6)],1)
        gram=jac@jac.transpose(1,2)
        ridge=.001*gram.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1.e-6)
        weights=torch.linalg.solve(gram+ridge[:,None,None]*torch.eye(6,device=z.device),
                                   (goal-y.detach()).unsqueeze(-1))
        update=(jac.transpose(1,2)@weights).reshape_as(z)
        z=z.detach()+update
    return z.detach(),goal
