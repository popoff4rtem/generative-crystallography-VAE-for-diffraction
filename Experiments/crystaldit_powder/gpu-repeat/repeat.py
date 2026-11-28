"""Repeat physical DiT training on a second device with a separate training seed."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch

def pack(project,dest):
    sys.path.insert(0,str(project))
    from fit import ConditionalVAE
    from normal_latent import GaussianCoordinates
    z=np.load(project/'strong/latent.npz')
    basis=np.load(project/'cache/basis.npz')
    flow=GaussianCoordinates(project/'strong/coordinate-transform.npz')
    net=ConditionalVAE().eval()
    net.load_state_dict(torch.load(project/'strong/cvae.pt',weights_only=True))
    context=net.struct(torch.tensor(basis['tokens'])).detach().numpy()
    rng=np.random.default_rng(706)
    def draw(split,n):
        ids=rng.choice(np.flatnonzero(z['split']==split),n)
        mu=z['mu'][ids]
        raw=mu+rng.normal(size=mu.shape)*np.exp(.5*z['logvar'][ids])
        return flow.transform(raw),z['labels'][ids]
    x,y=draw('train',65536);v,w=draw('val',2048)
    np.savez_compressed(dest/'training-bank.npz',x=x,y=y,v=v,w=w,context=context)

def train(dest):
    sys.path.insert(0,str(dest))
    from fit import ConditionalDiT,schedule
    if sys.platform=='win32':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    torch.manual_seed(1791)
    device=torch.device('cuda')
    assert torch.cuda.is_available()
    bank=np.load(dest/'training-bank.npz')
    X,y,V,vy,ctx=[torch.from_numpy(bank[k]).to(device) for k in ('x','y','v','w','context')]
    model=ConditionalDiT().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0006)
    a=schedule().to(device)
    tt=torch.randint(1,65,(len(V),),device=device)
    ve=torch.randn_like(V)
    best=math.inf
    with (dest/'training.tsv').open('w',newline='') as h:
        writer=csv.writer(h,delimiter='\t');writer.writerow(['step','validation_v_mse'])
        for j in range(2401):
            ids=torch.randint(len(X),(128,),device=device)
            z=X[ids];t=torch.randint(1,65,(len(z),),device=device);eps=torch.randn_like(z)
            aa=a[t,None].sqrt();bb=(1-a[t,None]).sqrt()
            loss=(model(aa*z+bb*eps,t,ctx[y[ids]])-(aa*eps-bb*z)).square().mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
            if j%100==0:
                with torch.no_grad():
                    aa=a[tt,None].sqrt();bb=(1-a[tt,None]).sqrt()
                    score=float((model(aa*V+bb*ve,tt,ctx[vy])-(aa*ve-bb*V)).square().mean())
                if score<best:
                    best=score
                    torch.save({k:t.detach().cpu() for k,t in model.state_dict().items()},dest/'physical-dit-4070.pt')
                writer.writerow([j,score]);h.flush()
    (dest/'device.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=str(torch.version.cuda),seed=1791,steps=2401,best_validation=best),indent=2))

def evaluate(project,dest):
    sys.path.insert(0,str(project))
    from evaluate import Evaluator
    torch.set_num_threads(4)
    e=Evaluator();e.prep('test');e.g.dit.load_state_dict(torch.load(dest/'physical-dit-4070.pt',weights_only=True))
    cfg=json.loads((project/'strong/selection.json').read_text())['dit']
    rows=[];maps={'reference':e.ref[::6,0].numpy(),'classes':e.g.classes}
    for seed in [941,1429,2027,3221,4409]:
        x=e.render('dit',cfg,seed)
        rows.append(dict(seed=seed,**e.metrics(x)))
        if seed==941:maps['dit']=x[::6,0].numpy()
    np.savez_compressed(dest/'representative-maps.npz',**maps)
    (dest/'test.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['pack','train','evaluate'])
    p.add_argument('--project',type=Path,default=Path(__file__).resolve().parent.parent)
    p.add_argument('--dest',type=Path,default=Path(__file__).resolve().parent)
    a=p.parse_args()
    if a.command=='train':train(a.dest)
    else: {'pack':pack,'evaluate':evaluate}[a.command](a.project,a.dest)
