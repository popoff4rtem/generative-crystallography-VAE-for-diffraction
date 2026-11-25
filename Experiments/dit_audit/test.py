"""Held-out stratified-time evaluation with feasible class-conditional Gaussian predictions."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from Experiments.dit_audit.run import build_model, draw_batch, load_data, schedule


@torch.inference_mode()
def evaluate(path, train, test, seed):
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    cfg=SimpleNamespace(**checkpoint["config"])
    net=build_model(cfg,cfg.classes).eval()
    net.load_state_dict(checkpoint["model"])
    a=schedule()
    center,scale=(torch.tensor(v,device="cuda").view(1,4,1,1) for v in (cfg.center,cfg.scale))
    mu=(train[0]-center)/scale
    pe=train[1].exp()/scale.square() if cfg.representation=="sample" else torch.zeros_like(mu)
    class_mu, class_var=[], []
    for k in range(cfg.classes):
        part=mu[train[2]==k]
        if not len(part):
            raise ValueError("Test includes a class absent from training")
        class_mu.append(part.mean(0))
        class_var.append(part.var(0,unbiased=False)+pe[train[2]==k].mean(0))
    class_mu, class_var = torch.stack(class_mu), torch.stack(class_var)
    rng=torch.Generator(device="cuda").manual_seed(seed)
    idx=torch.arange(len(test[0]),device="cuda")
    ts=((idx+.5)*len(a)/len(idx)).long()
    ts=ts[torch.randperm(len(idx),generator=rng,device="cuda")]
    xt,t,labels,eps=draw_batch(test,a,(center,scale),idx,rng,cfg.representation,time=ts)
    alpha=a[t,None,None,None]
    predict=(1-alpha).sqrt()*(xt-alpha.sqrt()*class_mu[labels])/((1-alpha)+alpha*class_var[labels])
    rows={"key":test[3],"class":labels.tolist(),"t":t.tolist()}
    def error(pred):
        return (pred-eps).square().mean((1,2,3)).tolist()
    rows.update(zero=error(torch.zeros_like(eps)),class_linear=error(predict))
    with torch.autocast("cuda",torch.float16):
        for tag,tt,yy in (("dit",t,labels),("reverse_time",699-t,labels),("different_class",t,(labels+1)%cfg.classes)):
            pred=torch.cat([net(xt[i:i+16],tt[i:i+16],yy[i:i+16]).float() for i in range(0,len(idx),16)])
            rows[tag]=error(pred)
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--latents",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--arms",nargs="+",default=["sample","mean","sample-scaled","mean-scaled"])
    p.add_argument("--seed",type=int,default=941)
    args=p.parse_args()
    train=load_data(args.latents/"latents_train.pt")
    test=load_data(args.latents/"latents_test.pt")
    if set(train[3]) & set(test[3]):
        raise ValueError("Train/test overlap")
    summaries=[]
    for arm in args.arms:
        frame=evaluate(args.out/arm/"dit.pt",train,test,args.seed)
        frame.to_csv(args.out/arm/"holdout.csv",index=False)
        values=frame[["dit","zero","class_linear","reverse_time","different_class"]]
        df=values.mean().to_dict()
        df.update(arm=arm,n=len(test[0]),seed=args.seed)
        summaries.append(df)
    result=pd.DataFrame(summaries)
    result.to_csv(args.out/"holdout_summary.csv",index=False)
    print(result.to_string(index=False))


if __name__=="__main__":
    main()