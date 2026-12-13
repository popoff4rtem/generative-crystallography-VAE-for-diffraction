import argparse
import ctypes
import io
import json
import os
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import K,Z,DetectorBasis,MapVAE

def dataset(path,geom):
    with np.load(geom) as z:
        keys,split,phys=z['keys'],z['split'],z['physical']
    with np.load(path/'shape-bank.npz') as z:
        r=np.flatnonzero(z['channel']=='I')
        assert np.array_equal(keys,z['record_key'][r])
        compact=torch.tensor(z['shape'][r],device='cuda')
        pixel=torch.tensor(z['pixel_bin'].astype('int64'),device='cuda')
    def images(idx):
        # The archive's exact storage codec ends here. Both model directions operate on detector pixels.
        return compact[idx][:,pixel].unsqueeze(1)
    return keys,split,torch.tensor(phys,device='cuda'),images

def basis_cache(data,geom,out):
    keys,split,phys,images=dataset(data,geom)
    tr=np.flatnonzero(split=='train')
    rng=np.random.default_rng(9071)
    ids=rng.choice(tr,1536,replace=False)
    templates=images(ids).flatten(1)
    mean=templates.mean(0)
    templates-=mean
    # Native pixel-space Gram decomposition, with no profile or physical target.
    gram=torch.zeros(len(templates),len(templates),dtype=torch.float64,device='cuda')
    for tile in templates.split(4096,dim=1):
        block=tile.double()
        gram.addmm_(block,block.T)
    vals,axis=torch.linalg.eigh(gram)
    if vals[-K]<=0:raise ValueError('Insufficient native-image dictionary rank')
    rotation=(axis[:,-K:].flip(1)/vals[-K:].flip(0).sqrt()).T
    patterns=torch.cat([(rotation@tile.double()).float() for tile in templates.split(4096,dim=1)],1)
    orth_error=float((patterns@patterns.T-torch.eye(K,device='cuda')).abs().max())
    if orth_error>.001:raise ValueError(f'Native eigenimages are not orthonormal: {orth_error}')
    del templates,gram
    basis=DetectorBasis(mean,patterns)
    w=torch.cat([mean[None],patterns]).cpu().numpy()
    signature=np.ascontiguousarray(w[[0,1,20,90]].T)
    _,first,code=np.unique(signature,axis=0,return_index=True,return_inverse=True)
    for start in range(0,len(w),20):
        x=w[start:start+20]
        if not np.array_equal(x,x[:,first][:,code]):
            # Rare signature collision: preserve distinct columns exactly.
            _,first,code=np.unique(np.ascontiguousarray(w.T),axis=0,return_index=True,return_inverse=True)
            break
    np.savez_compressed(out/'basis.npz',vectors=w[:,first],pixel_code=code.reshape(512,512).astype(np.int32),training_keys=keys[ids])
    coeff=[];res=[];nonempty=[]
    for j in range(0,len(keys),64):
        x=images(np.arange(j,min(j+64,len(keys))))
        c=basis.analyze(x)
        coeff.append(c.cpu());res.append((x-basis.synthesize(c)).square().mean((1,2,3)).cpu())
        nonempty.append((x.amax((1,2,3))>0).cpu())
    torch.save(dict(coeff=torch.cat(coeff),res=torch.cat(res),active=torch.cat(nonempty)),out/'coeff.pt')
    print('native images encoded',len(keys),'orthogonality max',orth_error,flush=True)

def metric_loss(mu,y,active):
    z=mu[active];q=y[active]
    if len(z)<4:return mu.sum()*0
    dz=torch.pdist(z)/np.sqrt(z.shape[1])
    dp=torch.pdist(q)/np.sqrt(q.shape[1])
    stress=F.smooth_l1_loss(dz,dp.clamp(max=4))
    # Explicitly order physical nearest and more distant neighbours of each anchor.
    x=torch.cdist(z,z)/np.sqrt(z.shape[1])
    d=torch.cdist(q,q)/np.sqrt(q.shape[1])
    d=d+torch.eye(len(z),device=z.device)*1e5
    near=d.argmin(1)
    far=torch.arange(len(z),device=z.device).roll(1)
    i=torch.arange(len(z),device=z.device)
    order=F.relu(.25*(d[i,far]-d[i,near]).clamp(0,3)+x[i,near]-x[i,far]).mean()
    return stress+.5*order

@lru_cache(maxsize=16)
def gaussian_quantiles(n, device):
    # These are constants. Compute once per batch size, even on CUDA builds missing NVRTC's erfinv.
    u = (torch.arange(n, dtype=torch.float64, device='cpu') + .5) / n
    return (torch.erfinv(2*u-1)*np.sqrt(2)).to(device=device, dtype=torch.float32)

def gaussian_loss(z,directions):
    pr=(z@directions).sort(0).values
    gaussian=gaussian_quantiles(len(z),z.device)
    return (pr-gaussian[:,None]).square().mean()

def run(data,geom,out,mode,epochs):
    with np.load(geom) as f:
        split=f['split'];phys=torch.tensor(f['physical'],device='cuda')
    snap=torch.load(io.BytesIO((out/'coeff.pt').read_bytes()),weights_only=True,map_location='cuda')
    c,res,active=[snap[k] for k in ('coeff','res','active')]
    tr=np.flatnonzero(split=='train');va=np.flatnonzero(split=='validation')
    mean,sd=c[tr].mean(0),c[tr].std(0).clamp_min(.05)
    norm=(c-mean)/sd
    model=MapVAE(cell_dims=12 if mode=='split' else 0).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.005)
    best=float('inf')
    for ep in range(1,epochs+1):
        tic=time.perf_counter()
        stats=[]
        for training in [True,False]:
            ids=np.random.default_rng(1400+ep).permutation(tr) if training else va
            model.train(training)
            sums=torch.zeros(5,device='cuda')
            gen=torch.Generator(device='cuda').manual_seed(1271+ep if training else 662)
            with torch.set_grad_enabled(training):
                for i in range(0,len(ids),256):
                    idx=ids[i:i+256]
                    x=norm[idx];mu,lv=model.posterior(x)
                    sample=mu+torch.randn(x.shape[0],Z,device='cuda',generator=gen)*(lv*.5).exp()
                    pred=model.coefficients(sample if training else mu)*sd+mean
                    # Orthonormal native eigenimages give exactly the full-image squared loss before clipping.
                    mse=((pred-c[idx]).square().sum(1)/(512**2)+res[idx]).mean()
                    kl=.5*(mu.square()+lv.exp()-1-lv).mean()
                    coords=mu[:,-model.cell_dims:] if model.cell_dims else mu
                    stress=metric_loss(coords,phys[idx],active[idx])
                    dirs=F.normalize(torch.randn(Z,32,device='cuda',generator=gen),dim=0)
                    sw=gaussian_loss(sample,dirs)
                    loss=100*mse+.003*kl+.012*sw
                    if mode=='metric':loss=loss+.14*stress
                    if mode=='split':
                        loss=loss+.04*stress+.035*sw
                    if training:
                        opt.zero_grad(set_to_none=True);loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
                    sums+=torch.stack([loss,mse,kl,stress,sw]).detach()*len(idx)
            stats.append((sums/len(ids)).tolist())
        score=stats[1][0]
        if not np.isfinite(stats).all():raise RuntimeError('nonfinite objective')
        rec=dict(epoch=ep,train=stats[0],validation=stats[1],seconds=round(time.perf_counter()-tic,2))
        with (out/(mode+'-history.jsonl')).open('a') as f:f.write(json.dumps(rec)+'\n')
        if score<best:
            best=score
            tmp=out/(mode+'.part');torch.save(dict(model=model.state_dict(),mean=mean,sd=sd,epoch=ep,cell_dims=model.cell_dims),tmp);os.replace(tmp,out/(mode+'.pt'))
        if ep==1 or ep%10==0:print(mode,rec,flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--split-only',action='store_true')
    args=p.parse_args();out=args.out.resolve();out.mkdir(exist_ok=True,parents=True)
    assert torch.cuda.is_available()
    print(torch.cuda.get_device_name(),flush=True)
    torch.set_float32_matmul_precision('highest')
    if not (out/'coeff.pt').exists():basis_cache(args.data,args.geometry,out)
    for mode in (('split',) if args.split_only else ('plain','metric')):
        history=out/(mode+'-history.jsonl')
        if history.exists() and len(history.read_text().splitlines())==args.epochs and (out/(mode+'.pt')).exists():continue
        if history.exists():history.rename(out/(mode+str(time.time_ns())+'-interrupted.jsonl'))
        torch.manual_seed(4070);run(args.data,args.geometry,out,mode,args.epochs)
if __name__=='__main__':
    power=ctypes.windll.kernel32.SetThreadExecutionState if os.name=='nt' else None
    if power:power(ctypes.c_uint32(0x80000001))
    try:main()
    finally:
        if power:power(ctypes.c_uint32(0x80000000))
