"""Unconditional spatial ViT VAE. Only map tensors enter the network."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
sys.path.insert(0,str(PROJECT))
from spatial import ViTVAEForLatentMaps
from train import dataset, gaussian_loss


def init(cfg):
    model=ViTVAEForLatentMaps(**cfg)
    with torch.no_grad():
        torch.nn.init.dirac_(model.fc_mu.weight)
        model.fc_mu.bias.zero_()
        model.fc_logvar.weight.zero_()
        model.fc_logvar.bias.fill_(-5.5)
        model.decoder.patch_pred.bias.zero_()
    return model


def posterior(model,x):
    h=model.encoder(x)
    return model.fc_mu(h).float(),model.fc_logvar(h).float().clamp(-12.,3.)


def restore(file,device='cpu'):
    c=torch.load(file,map_location='cpu',weights_only=True)
    model=init(c['cfg'])
    model.load_state_dict(c['model'])
    return model.to(device),c


def load_paths(project, geometry, group, px):
    with np.load(geometry) as g:
        allowed=set(g['keys'][g['split']==group])
    with np.load(project/'run'/(group+'-series.npz')) as x:
        m=json.loads(str(x['metadata']))
        ids=set(row['key'] for row in m)
        assert ids<=allowed and len(ids)==len(m)
        a=x['labels']
    complete=(a.max(-1)>0).all(1)
    return torch.as_tensor(a[complete],device=px.device)


def metric(mu,cell,live):
    # Use only distinct, nonempty pairs. No class centers, labels or parameter decoder.
    z=mu.flatten(1)
    def distances(v):
        g=v@v.T/v.shape[-1]
        a=g.diag()
        return (a[:,None]+a[None,:]-2*g).clamp_min(1e-6).sqrt()
    x,y=distances(z),distances(cell)
    ok=(live[:,None]&live[None,:]).fill_diagonal_(False)
    stress=(F.smooth_l1_loss(x,y.clamp(max=4),reduction='none')*ok).sum()/ok.sum().clamp_min(1)
    near=y.masked_fill(~ok,100).argmin(1)
    far=y.masked_fill(~ok,-1).argmax(1)
    idx=torch.arange(len(z),device=z.device)
    order=F.relu(x[idx,near]-x[idx,far]+.25*(y[idx,far]-y[idx,near]).clamp(0,3))
    return stress+.5*(order*live).sum()/live.sum().clamp_min(1)


def forward_line(model,x):
    # True intermediate maps never enter this function.
    mu,_=posterior(model,x.flatten(0,1))
    u,v=mu.view(len(x),2,4,32,32).unbind(1)
    t=mu.new_tensor([.25,.5,.75])[None,:,None,None,None]
    z=(1-t)*u[:,None]+t*v[:,None]
    return model.decode(z.flatten(0,1)).float()


@torch.no_grad()
def validate(model,images,va,batch,valpaths,px):
    model.eval()
    errors=[]
    for i in range(0,len(va),batch):
        x=images(va[i:i+batch])
        mu,_=posterior(model,x)
        y=model.decode(mu).clamp(0,1)
        errors.append((x-y).square().mean((1,2,3)))
    motion=[]
    for chunk in valpaths.split(8):
        x=chunk[:,:,px].unsqueeze(2)
        y=forward_line(model,x[:,[0,4]])
        motion.append((y.clamp(0,1)-x[:,1:4].flatten(0,1)).square().mean((1,2,3)))
    return [float(torch.cat(e).mean()) for e in [errors,motion]]


def run(args):
    assert torch.cuda.is_available()
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    print('GPU',torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,flush=True)
    keys,split,phys,images=dataset(args.data,PROJECT/'geometry.npz')
    tr=np.flatnonzero(split=='train')
    va=np.flatnonzero(split=='validation')
    assert (len(tr),len(va))==(15955,2014)
    with np.load(args.data/'shape-bank.npz') as data:
        px=torch.as_tensor(data['pixel_bin'].astype('int64'),device='cuda')
    valpaths=load_paths(PROJECT,PROJECT/'geometry.npz','validation',px)
    trainpaths=load_paths(PROJECT,PROJECT/'geometry.npz','train',px) if args.path_weight else None
    if args.start:
        model,source=restore(args.start,'cuda')
        cfg=source['cfg']
    else:
        cfg=dict(img_size=(512,512),patch_size=(16,16),in_channels=1,embed_dim=args.width,
                 depth=args.depth,num_heads=args.heads,mlp_ratio=2.,latent_channels=4,dropout=0.)
        model=init(cfg).cuda()
    if args.decoder:
        for module in (model.encoder,model.fc_mu,model.fc_logvar):
            module.requires_grad_(False)
    print('config',cfg, 'parameters',sum(p.numel() for p in model.parameters()),flush=True)
    name=args.name
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    meta=dict(cfg=cfg,name=name,seed=args.seed,epochs=args.epochs,batch=args.batch,
              lr=args.lr,decoder=args.decoder,path_weight=args.path_weight,metric_weight=args.metric_weight,
              start=args.start.name if args.start else None,kl=args.kl,sw=args.sw)
    parameters=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(parameters,lr=args.lr,weight_decay=.01,foreach=True)
    first=1
    best=float('inf')
    latest=out/(name+'-resume.pt')
    if args.resume:
        state=torch.load(latest,map_location='cpu',weights_only=True)
        assert all(state[k]==v for k,v in meta.items())
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        first=state['epoch']+1
        best=state['best']
    iters=math.ceil(len(tr)/args.batch)
    x=images(tr[:2])
    with torch.no_grad():
        a,b=posterior(model,x)
        y=model.decode(a)
        assert a.shape==b.shape==(2,4,32,32) and x.shape==y.shape==(2,1,512,512)
        print('Shape test',list(x.shape),list(a.shape),list(b.shape),list(y.shape),flush=True)
    stop=iters*args.epochs
    hist=out/(name+'.jsonl')
    for ep in range(first,args.epochs+1):
        tic=time.perf_counter()
        model.train()
        if args.decoder:model.encoder.eval()
        ids=np.random.default_rng(args.seed+ep).permutation(tr)
        rng=torch.Generator(device='cuda').manual_seed(727+ep)
        sums=x.new_zeros(6)
        if trainpaths is not None:
            rows=np.array_split(np.random.default_rng(744+ep).permutation(len(trainpaths)),iters)
        for i,j in enumerate(range(0,len(tr),args.batch)):
            step=iters*(ep-1)+i+1
            warm=min(300,stop//8)
            lr=args.lr*(.1+.9*min(1,step/max(1,warm)))*(.15+.85*math.cos(.5*math.pi*max(0,step-warm)/(stop-warm))**2)
            opt.param_groups[0]['lr']=lr
            ix=ids[j:j+args.batch]
            x=images(ix)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                mu,lv=posterior(model,x)
                z=mu if args.decoder else mu+torch.randn(mu.shape,device=x.device,generator=rng)*(.5*lv).exp()
                y=model.decode(z).float()
            mse=(y-x).square().mean()
            loss=mse
            kl=.5*(mu.square()+lv.exp()-1-lv).mean()
            sw=stress=aux=mse.new_zeros(())
            if not args.decoder:
                proj=F.normalize(torch.randn(4096,32,device='cuda',generator=rng),dim=0)
                sw=gaussian_loss(z.flatten(1),proj)
                loss=loss+args.kl*min(1.,step/500)*kl+args.sw*sw
            if args.metric_weight:
                stress=metric(mu,phys[ix],x.amax((1,2,3))>0)
                loss=loss+args.metric_weight*stress
            if trainpaths is not None and len(rows[i]):
                path=trainpaths[rows[i]][:,:,px].unsqueeze(2)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    intermediate=forward_line(model,path[:,[0,4]])
                aux=(intermediate-path[:,1:4].flatten(0,1)).square().mean()
                loss=loss+args.path_weight*aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.)
            opt.step()
            sums+=torch.stack([loss,mse,kl,sw,stress,aux]).detach()*len(ix)
            if ep==1 and i in (0,49,199):
                print(name,'batch',i+1,'MSE',float(mse.detach()),'seconds',round(time.perf_counter()-tic,2),flush=True)
        val,pathval=validate(model,images,va,args.batch,valpaths,px)
        values=(sums/len(tr)).tolist()
        assert np.isfinite(values+[val,pathval]).all()
        summary=dict(epoch=ep,train=values,validation_mse=val,path_mse=pathval,
                     validation_psnr=-10*math.log10(val),seconds=round(time.perf_counter()-tic,2))
        record=dict(**meta,model=model.state_dict(),**summary)
        def save(obj,path):
            tmp=path.with_suffix('.part')
            torch.save(obj,tmp)
            tmp.replace(path)
        # All comparisons select weights by the same validation reconstruction objective.
        if val<best:
            best=val
            save(record,out/(name+'.pt'))
        save(dict(**record,optimizer=opt.state_dict(),best=best),latest)
        with hist.open('w' if ep==1 else 'a') as log:
            log.write(json.dumps(summary)+'\n')
        print(name,ep,'val PSNR',round(summary['validation_psnr'],3),'path',round(pathval,6),
              'train',np.round(values,6).tolist(),'sec',summary['seconds'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--out',type=Path,default=HERE/'run')
    p.add_argument('--name',default='joint')
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--depth',type=int,default=2)
    p.add_argument('--heads',type=int,default=2)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--seed',type=int,default=4070)
    p.add_argument('--lr',type=float,default=.00065)
    p.add_argument('--kl',type=float,default=.00018)
    p.add_argument('--sw',type=float,default=.0003)
    p.add_argument('--metric-weight',type=float,default=0.)
    p.add_argument('--path-weight',type=float,default=0.)
    p.add_argument('--start',type=Path)
    p.add_argument('--decoder',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.decoder and (not args.start or args.metric_weight or args.path_weight):
        p.error('Decoder-only refinement needs a frozen source, with no auxiliary penalties.')
    run(args)
