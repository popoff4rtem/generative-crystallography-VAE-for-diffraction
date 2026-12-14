"""CPU or GPU inference on normalized maps with no lattice input to the VAE."""
import argparse
from pathlib import Path
import numpy as np
import torch
from fit import HERE,posterior,restore
from motion import registration,scale_detector

RUN=HERE/'run'


def read_map(file,device):
    with np.load(file) as s:
        x=s['shape_map'].astype('float32')
    if x.shape!=(512,512) or not np.isfinite(x).all() or x.max()>1 or x.min()<0:
        raise ValueError('Expected shape_map[512,512] in [0,1]')
    return torch.as_tensor(x,device=device)[None,None]


def two_maps(vae,u,v,method,steps,checkpoint):
    if method=='transport':
        l,h=vae.decode(torch.cat([u,v])).clamp(0,1).chunk(2)
        r=registration(l,h)[0]
        dl=u-posterior(vae,l)[0]
        dh=v-posterior(vae,h)[0]
    elif method=='learned':
        from bridge import load_bridge
        net=load_bridge(checkpoint,u.device)
    def at(t):
        if t==0:return u
        if t==1:return v
        if method=='learned':return net(u,v,u.new_full((1,1,1,1),t))
        if method=='transport':
            k=1+(r-1)*t
            a=posterior(vae,scale_detector(l,k))[0]+dl
            b=posterior(vae,scale_detector(h,k/r))[0]+dh
            return (1-t)*a+t*b
        return (1-t)*u+t*v
    return torch.cat([at(t) for t in steps])


@torch.inference_mode()
def run(a):
    device=torch.device(a.device)
    vae,c=restore(RUN/(a.name+'.pt'),device)
    vae.eval()
    u,_=posterior(vae,read_map(a.input,device))
    metadata=dict(name=a.name,method=a.method)
    if a.end:
        v,_=posterior(vae,read_map(a.end,device))
        t=np.linspace(0,1,a.frames)
        z=two_maps(vae,u,v,a.method,t,RUN/(a.name+'-bridge.pt'))
        metadata['fraction']=t
    elif a.strain:
        from strain import move,load_action
        s=u.new_tensor(a.strain)
        op=load_action(RUN/(a.name+'-action.pt'),device) if a.method=='learned' else 'transport'
        z=move(vae,u.expand(len(s),-1,-1,-1),s,torch.full_like(s,float(a.axis=='a-only')),op)
        metadata.update(strain=s.cpu().numpy(),axis=a.axis)
    else:
        z=u
        metadata['method']='reconstruct'
    y=torch.cat([vae.decode(part).clamp(0,1) for part in z.split(8)])
    assert torch.isfinite(y).all() and z.shape[1:]==(4,32,32)
    np.savez_compressed(a.output,maps=y[:,0].cpu().numpy(),latent=z.cpu().numpy(),**metadata)
    print(c['name'],metadata['method'],list(z.shape),'->',list(y.shape))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--name',choices=['refined','reference'],default='refined')
    m=p.add_mutually_exclusive_group()
    m.add_argument('--end',type=Path)
    m.add_argument('--strain',nargs='+',type=float)
    p.add_argument('--axis',choices=['isotropic','a-only'],default='isotropic')
    p.add_argument('--frames',type=int,default=5)
    p.add_argument('--method',choices=['line','learned','transport'],default='line')
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    if a.frames<2 or a.frames>101:p.error('Select 2–101 frames')
    if a.strain:
        if a.method=='line':p.error('With --strain choose --method learned or transport')
        if a.method=='transport' and a.axis=='a-only':p.error('Global transport only supports isotropic strain')
        if not all(-.055<=v<=.055 for v in a.strain):p.error('Outside the training range ±5.5%')
    if a.input.resolve()==a.output.resolve() or (a.end and a.end.resolve()==a.output.resolve()):
        p.error('Choose an output file distinct from the input')
    run(a)
