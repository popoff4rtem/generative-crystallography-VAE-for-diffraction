"""Controlled push sweep with a common warm start, scheduled validation and two checkpoints."""
import argparse
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.stats import rankdata
import torch
from .core import build_model, load_checkpoint
from .data import load_data
from .metrics import evaluate, load_classifier
from .run import export, train_epoch, write_json


def rank_candidates(records):
    """Four equally weighted families, using mean ranks within each family."""
    def ranks(values, high=True):
        return rankdata(-np.array(values) if high else values,method="average")
    def take(*path):
        vals=list(records)
        for key in path:
            vals=[v[key] for v in vals]
        return vals
    rec=(ranks(take("recon_ssim","mean"))+ranks(take("recon_psnr","mean")))/2
    cl=(ranks(take("silhouette"))+ranks(take("calinski_harabasz"))+
        ranks(take("davies_bouldin"),False)+ranks(take("linear_probe_5fold")))/4
    conn=ranks(take("knn5_components"),False)
    prior=ranks([np.mean(np.square(v["posterior_channel_mean"]))+
                 np.mean(np.square(np.array(v["posterior_channel_std"])-1)) for v in records],False)
    return (rec+cl+conn+prior)/4


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--manifest",default="results/square/manifest.csv")
    p.add_argument("--out",required=True)
    p.add_argument("--classifier",required=True)
    p.add_argument("--joint",type=int,default=30)
    p.add_argument("--decoder",type=int,default=6)
    p.add_argument("--interval",type=int,default=5)
    p.add_argument("--embed",type=int,default=512)
    p.add_argument("--heads",type=int,default=8)
    p.add_argument("--depth",type=int,default=6)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--accum",type=int,default=1)
    p.add_argument("--pull",type=float,default=.8)
    p.add_argument("--push",nargs="+",type=float,default=[.00042,.01,.05,.2])
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=0)
    a=p.parse_args()
    if a.batch<4 or a.batch%2 or a.joint<3 or min(a.accum,a.decoder,a.interval)<1:
        p.error("even batch >=4, joint >=3 and positive accum, decoder, interval required")
    if len(a.push)!=len(set(a.push)) or min(a.push)<0 or a.pull<0:
        p.error("Use distinct nonnegative push values and nonnegative pull")
    root=Path(a.out)
    root.mkdir(parents=True,exist_ok=True)
    if (root/"history.jsonl").exists():
        p.error("Use a fresh output directory for each push sweep")
    write_json(root/"config.json",dict(vars(a),command=sys.argv,
               selection="Mean of validation ranks for reconstruction, clustering, graph connectivity and posterior moment error. Ties: SSIM then lower push."))
    sets,classes=load_data(a.data,a.manifest)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    arch=dict(embed_dim=a.embed,depth=a.depth,num_heads=a.heads,dropout=.1)
    model=build_model(len(classes),**arch).cuda()
    def optimizer(params):
        return torch.optim.AdamW(params,lr=2e-4,weight_decay=1e-4)
    opt=optimizer(model.parameters())
    scaler=torch.amp.GradScaler("cuda",init_scale=256.)
    classifier=load_classifier(a.classifier,len(classes))
    onset=.4*a.joint
    warm=math.floor(onset)
    log=root/"history.jsonl"
    def step(epoch,stage,push):
        row=train_epoch(model,sets["train"],opt,scaler,a,epoch,stage,a.pull if stage==1 else 0.,push,onset,a.joint)
        with log.open("a",encoding="utf8") as f:
            f.write(json.dumps(row)+"\n")
        print(stage,epoch,push,round(row["seconds"],2),flush=True)
    def checkpoint(path):
        torch.save(dict(model=model.state_dict(),architecture=arch,classes=classes,seed=a.seed),path)
    for e in range(warm):
        step(e,1,0.)
    # Save state on disk to avoid retaining an additional CUDA copy of optimizer moments.
    warm_path=root/"warm_start.pt"
    torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),scaler=scaler.state_dict(),
               cuda_rng=torch.cuda.get_rng_state(),cpu_rng=torch.get_rng_state()),warm_path)
    final=[]
    for push in a.push:
        initial=torch.load(warm_path,map_location="cpu",weights_only=True)
        model.load_state_dict(initial["model"])
        opt.load_state_dict(initial["opt"])
        scaler.load_state_dict(initial["scaler"])
        torch.cuda.set_rng_state(initial["cuda_rng"])
        torch.set_rng_state(initial["cpu_rng"])
        del initial
        for e in range(warm,a.joint):
            step(e,1,push)
            if (e+1-warm)%a.interval==0 or e+1==a.joint:
                val=evaluate(model,sets["val"],a.batch,a.seed,classifier)
                write_json(root/f"val_push_{push}_epoch_{e+1}.json",val)
        final.append(val)
        checkpoint(root/f"candidate_push_{push}.pt")
    ranks=rank_candidates(final)
    idx=min(range(len(final)),key=lambda i:(ranks[i],-final[i]["recon_ssim"]["mean"],a.push[i]))
    winner=a.push[idx]
    write_json(root/"selection.json",dict(push=winner,pull=a.pull,candidates=a.push,rank=ranks.tolist(),joint_epochs=a.joint))
    shutil.copyfile(root/f"candidate_push_{winner}.pt",root/"stage1.pt")
    model,_=load_checkpoint(root/"stage1.pt")
    model.freeze_encoder()
    opt=optimizer(model.decoder.parameters())
    scaler=torch.amp.GradScaler("cuda",init_scale=256.)
    best=(-float("inf"),-float("inf"))
    selected_epoch=None
    for e in range(a.decoder):
        step(e,2,0.)
        val=evaluate(model,sets["val"],a.batch,a.seed,classifier)
        write_json(root/f"val_decoder_epoch_{e+1}.json",val)
        score=(val["recon_ssim"]["mean"],val["recon_psnr"]["mean"])
        if score>best:
            checkpoint(root/"stage2.pt")
            best,selected_epoch=score,e+1
    write_json(root/"decoder_selection.json",dict(epoch=selected_epoch,validation_ssim=best[0],validation_psnr=best[1]))
    stage1=torch.load(root/"stage1.pt",map_location="cpu",weights_only=True)["model"]
    stage2=torch.load(root/"stage2.pt",map_location="cpu",weights_only=True)["model"]
    names=[name for name in stage1 if name.startswith(("encoder.","fc_mu.","fc_logvar."))]
    if not all(torch.equal(stage1[k],stage2[k]) for k in names):
        raise RuntimeError("Frozen path changed between checkpoints")
    write_json(root/"freeze_check.json",dict(tensors_compared=len(names),all_tensors_equal=True))
    del stage1,stage2
    # Test is opened only after both architecture and checkpoints have been selected.
    for i in (1,2):
        model,_=load_checkpoint(root/f"stage{i}.pt")
        write_json(root/f"test_stage{i}.json",evaluate(model,sets["test"],a.batch,a.seed,classifier,classifier_bootstrap=True))
    export(model,sets,root,a.batch)


if __name__=="__main__":
    main()

