"""Native 2-D eigenimages plus a nonlinear Gaussian bottleneck. No d axis in the network."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

K=640
Z=320
class DetectorBasis(nn.Module):
    def __init__(self,mean,patterns):
        super().__init__()
        self.register_buffer('mean_image',mean.reshape(1,1,512,512))
        self.register_buffer('patterns',patterns.reshape(-1,512,512))
    def analyze(self,image):
        if image.ndim!=4 or image.shape[1:]!=(1,512,512):raise ValueError('Expected B x 1 x 512 x 512')
        return (image-self.mean_image).flatten(1)@self.patterns.flatten(1).T
    def synthesize(self,coeff):
        return (coeff@self.patterns.flatten(1)).reshape(-1,1,512,512)+self.mean_image
    @classmethod
    def load(cls,path,device):
        with np.load(path) as a:
            # Lossless storage of repeated 2D filter weights. Infer on fully expanded images.
            px=torch.tensor(a['pixel_code'].astype('int64'),device=device)
            w=torch.tensor(a['vectors'],device=device)[:,px]
        return cls(w[:1],w[1:])

class MapVAE(nn.Module):
    def __init__(self,cell_dims=0):
        super().__init__()
        self.cell_dims=cell_dims
        self.enc=nn.Sequential(nn.Linear(K,768),nn.LayerNorm(768),nn.SiLU(),nn.Linear(768,2*Z))
        self.dec=nn.Sequential(nn.Linear(Z,768),nn.LayerNorm(768),nn.SiLU(),nn.Linear(768,K))
        nn.init.normal_(self.enc[-1].weight,std=.003)
        nn.init.zeros_(self.enc[-1].bias)
        nn.init.normal_(self.dec[-1].weight,std=.003)
        nn.init.zeros_(self.dec[-1].bias)
    def posterior(self,normalized):
        delta,lv=self.enc(normalized).chunk(2,-1)
        skip=F.pad(normalized[:,:Z-self.cell_dims],(0,self.cell_dims)) if self.cell_dims else normalized[:,:Z]
        return skip+delta,(-5+lv).clamp(-12,3)
    def coefficients(self,z):
        return F.pad(z,(0,K-Z))+self.dec(z)
    def encode_image(self,image,basis,mean,sd):
        return self.posterior((basis.analyze(image)-mean)/sd)
    def decode_image(self,z,basis,mean,sd):
        return basis.synthesize(self.coefficients(z)*sd+mean).clamp(0,1)
