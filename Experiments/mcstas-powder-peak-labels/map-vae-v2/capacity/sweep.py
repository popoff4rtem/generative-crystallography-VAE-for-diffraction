"""Paired map-only bottleneck sweep. The hold-out sets are never used in fitting."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
from model import K, DetectorBasis, MapVAE
from train import gaussian_loss

WIDTHS = (128, 256, 320, 512, 640)
STEPS = (0.25, 0.5, 0.75)


class VariableVAE(MapVAE):
    """Same 640->768->mu,logvar and z->768->640 residual MLP as v2 plain."""
    def __init__(self, width):
        nn.Module.__init__(self)
        if not 1 <= width <= K:
            raise ValueError('Width must be in [1,640]')
        self.width = width
        self.enc = nn.Sequential(nn.Linear(K,768), nn.LayerNorm(768), nn.SiLU(), nn.Linear(768,2*width))
        self.dec = nn.Sequential(nn.Linear(width,768), nn.LayerNorm(768), nn.SiLU(), nn.Linear(768,K))
        for layer in (self.enc[-1], self.dec[-1]):
            nn.init.normal_(layer.weight, std=.003)
            nn.init.zeros_(layer.bias)

    def posterior(self, normalized):
        delta, logvar = self.enc(normalized).chunk(2, -1)
        return normalized[:, :self.width]+delta, (-5+logvar).clamp(-12,3)

    def coefficients(self, z):
        return F.pad(z, (0,K-self.width)) + self.dec(z)


def read(path, device='cuda'):
    return torch.load(path, weights_only=True, map_location=device)


def load_model(path, device='cpu'):
    s = read(path, device)
    model = VariableVAE(s['width']).to(device).eval()
    model.load_state_dict(s['model'])
    return model, s['mean'], s['sd']


def line(mu, t):
    return mu[:, :1]*(1-t) + mu[:, -1:]*t


def training_cache(root, geometry):
    with np.load(geometry) as g:
        parts = g['split']
        permitted = set(g['keys'][parts=='train'])
    with np.load(root/'basis.npz') as b:
        assert set(b['training_keys']) <= permitted
    cache = read(root/'coeff.pt')
    c, residual = cache['coeff'], cache['res']
    assert len(c)==len(parts) and c.size(1)==K
    tr, va = [np.flatnonzero(parts==name) for name in ('train','validation')]
    mean, sd = c[tr].mean(0), c[tr].std(0).clamp_min(.05)
    return c, residual, tr, va, mean, sd


def train_series(root, geometry, mean, sd):
    from trajectory import build_cache
    coeff, live = build_cache(root,'train',geometry,root/'codec')
    return ((coeff[live.all(1)]-mean)/sd).contiguous()


def fit(cache, sequences, width, arm, seed, epochs, out):
    name = f'{arm}-{width}-s{seed}'
    path = out/(name+'.pt')
    if path.exists() and read(path,'cpu')['epoch']==epochs:
        print('Reusing', name, flush=True)
        return
    torch.manual_seed(seed)
    model = VariableVAE(width).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.005)
    c, residual, tr, va, mean, sd = cache
    x = (c-mean)/sd
    t = x.new_tensor(STEPS)[None,:,None]
    count = (len(tr)+255)//256
    start = time.monotonic()
    weight = {'strong5':5.,'strong50':50.}.get(arm,.05)
    print(name, sum(p.numel() for p in model.parameters()), 'parameters', flush=True)
    with (out/(name+'.jsonl')).open('w',encoding='utf8') as log:
        for epoch in range(1,epochs+1):
            order = np.random.default_rng(1400+epoch).permutation(tr)
            if sequences is not None:
                rows = np.array_split(np.random.default_rng(1900+epoch).permutation(len(sequences)),count)
            stats = {}
            for training, indices in ((True,order),(False,va)):
                model.train(training)
                totals = x.new_zeros(5)
                rng = torch.Generator(device='cuda').manual_seed(1271+epoch if training else 662)
                with torch.set_grad_enabled(training):
                    for step, i in enumerate(range(0,len(indices),256)):
                        ix = indices[i:i+256]
                        mu, lv = model.posterior(x[ix])
                        z = mu+torch.randn(len(ix),width,device='cuda',generator=rng)*(.5*lv).exp()
                        predicted = model.coefficients(z if training else mu)*sd+mean
                        mse = ((predicted-c[ix]).square().sum(1)/512**2+residual[ix]).mean()
                        kl = .5*(mu.square()+lv.exp()-1-lv).mean()
                        directions = F.normalize(torch.randn(width,32,device='cuda',generator=rng),dim=0)
                        sw = gaussian_loss(z,directions)
                        loss = 100*mse+.003*kl+.012*sw
                        aux = loss.new_zeros(())
                        if training and arm!='plain':
                            seq = sequences[rows[step]]
                            targets = seq[:,1:4].flatten(0,1)
                            if arm in ('motion','strong5','strong50'):
                                ends = seq[:,[0,4]].flatten(0,1)
                                codes = model.posterior(ends)[0].view(len(seq),2,width)
                                predicted_codes = line(codes,t).flatten(0,1)
                            elif arm=='extra':
                                predicted_codes = model.posterior(targets)[0]
                            else:
                                raise ValueError(arm)
                            # Exact pixel MSE up to the fixed omitted energy outside the PCA span.
                            diff = (model.coefficients(predicted_codes)-targets)*sd
                            aux = (diff.square().sum(1)/512**2).mean()
                            loss = loss + weight*aux
                        if training:
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(),3)
                            opt.step()
                        totals += torch.stack((loss,mse,kl,sw,aux)).detach()*len(ix)
                stats['train' if training else 'val'] = (totals/len(indices)).tolist()
            if not np.isfinite(list(stats.values())).all():
                raise FloatingPointError((name,epoch))
            log.write(json.dumps(dict(epoch=epoch, **stats))+'\n')
            log.flush()
            if epoch==1 or epoch%20==0 or epoch==epochs:
                print(name,epoch,'val_mse',stats['val'][1],'train_aux',stats['train'][-1],
                      'sec',round(time.monotonic()-start,1),flush=True)
    tmp = path.with_suffix('.part')
    torch.save(dict(model=model.state_dict(),width=width,arm=arm,epoch=epochs,seed=seed,
                    mean=mean,sd=sd,aux_weight=weight if arm!='plain' else 0.),tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=PARENT/'run')
    parser.add_argument('--geometry',type=Path,default=PARENT/'geometry.npz')
    parser.add_argument('--out',type=Path,default=HERE/'results')
    parser.add_argument('--widths',type=int,nargs='+',default=WIDTHS)
    parser.add_argument('--arms',choices=('plain','motion','extra','strong5','strong50'),nargs='+',default=['plain','motion','extra'])
    parser.add_argument('--epochs',type=int,default=80)
    parser.add_argument('--seeds',type=int,nargs='+',default=[4070])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    print(torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,flush=True)
    torch.set_float32_matmul_precision('highest')
    data = training_cache(args.root,args.geometry)
    seq = None
    if set(args.arms) != {'plain'}:
        seq = train_series(args.root,args.geometry,*data[-2:])
        print('Train series',len(seq),flush=True)
    for seed in args.seeds:
        for arm in args.arms:
            for width in args.widths:
                fit(data,seq,width,arm,seed,args.epochs,args.out)


if __name__=='__main__':
    main()
