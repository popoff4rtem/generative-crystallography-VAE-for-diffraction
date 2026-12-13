"""Nonlinear path derived from 2D detector registration. This is an explicit physics prior."""
import torch
from torch.nn import functional as F

def scale_detector(image, scale):
    """Resample the vertical wavelength axis about lambda=0, preserving detector angle."""
    n,c,h,w=image.shape
    axis=torch.arange(h,device=image.device,dtype=image.dtype)+.5
    offset=.1*h/9.9
    y=((axis+offset)/scale[:,None]-offset)*2/h-1
    x=(torch.arange(w,device=image.device,dtype=image.dtype)+.5)*2/w-1
    grid=torch.stack([x[None,None,:].expand(n,h,w),y[:,:,None].expand(n,h,w)],dim=-1)
    return F.grid_sample(image,grid,mode='bilinear',padding_mode='zeros',align_corners=False)

def registration(left,right):
    """Select a global dilation from both endpoint maps. No lattice, peak or profile inputs."""
    batch=len(left)
    # Use angular columns directly. At fixed scattering angle a common d dilation rescales wavelength.
    a=left[:,:,:,4::8].contiguous()
    b=right[:,:,:,4::8].contiguous()
    logs=torch.linspace(-.13,.13,105,device=a.device)
    scores=[]
    for group in logs.split(15):
        seq=a[:,None].expand(-1,len(group),-1,-1,-1).reshape(-1,*a.shape[1:])
        shifted=scale_detector(seq,group.exp().repeat(batch)).reshape(batch,len(group),-1)
        scores.append(F.cosine_similarity(shifted,b.reshape(batch,1,-1),dim=-1))
    score=torch.cat(scores,1)
    best=score.argmax(1)
    origin=score[:,len(logs)//2]
    selected=score.gather(1,best[:,None]).squeeze(1)
    # A missing endpoint cannot constrain a deformation.
    valid=(a.flatten(1).norm(dim=1)>.01)&(b.flatten(1).norm(dim=1)>.01)
    return torch.where(valid,logs[best].exp(),torch.ones_like(origin)),torch.where(valid,selected-origin,torch.zeros_like(origin))

def registered_blend(left,right,scale,t):
    """Transport both endpoints to the same fractional scale before combining intensities."""
    ratio=1+(scale-1)*t
    return (1-t)*scale_detector(left,ratio)+t*scale_detector(right,ratio/scale)

def latent_path(model,basis,mean,sd,z0,z1,t,ratio):
    # Re-encode the warped 2D endpoints separately. Preserve the supplied endpoints exactly.
    if float(t)==0:return z0
    if float(t)==1:return z1
    left=model.decode_image(z0,basis,mean,sd)
    right=model.decode_image(z1,basis,mean,sd)
    factor=1+(ratio-1)*t
    def move(z,image,k):
        shifted=scale_detector(image,k)
        shift=model.encode_image(shifted,basis,mean,sd)[0]-model.encode_image(image,basis,mean,sd)[0]
        return z+shift
    return (1-t)*move(z0,left,factor)+t*move(z1,right,factor/ratio)

def action(z,strain,weights):
    """Move a single encoded image by a signed fractional length change."""
    if not -.06<=strain<=.06:raise ValueError('Strain outside the fitted ±6% range')
    at=float((strain+.06)*100)
    low=min(11,int(at))
    weight=at-low
    operator=weights[low]*(1-weight)+weights[low+1]*weight
    return z+F.pad(z,(0,1),value=1)@operator
