"""Two-stage FP16 training, validation-only candidate selection and reproducible export."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from Spatial_loss_functions import spatial_vae_loss_with_clustering_push_pull
from .core import build_model, load_checkpoint
from .data import load_data
from .metrics import evaluate, load_classifier


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


def batches(labels, batch_size, seed):
    """Every example exactly once, grouping random pairs to activate the repository's loss."""
    rng = np.random.default_rng(seed)
    pairs, remainders = [], []
    for lab in np.unique(labels):
        inds = rng.permutation(np.flatnonzero(labels == lab)).tolist()
        pairs.extend([inds[i:i+2] for i in range(0, len(inds)-1, 2)])
        if len(inds)%2:
            remainders.append(inds[-1])
    inds = [i for j in rng.permutation(len(pairs)) for i in pairs[j]] + remainders
    return [inds[i:i+batch_size] for i in range(0, len(inds), batch_size)]


def train_epoch(model, dataset, opt, scaler, args, epoch, stage, pull, push, geom_start, n_joint):
    model.train()
    if stage == 2:
        model.freeze_encoder()
    order = batches(dataset.labels, args.batch, args.seed + epoch)
    loader = DataLoader(dataset, batch_sampler=order)
    opt.zero_grad(set_to_none=True)
    totals, count, done, skips, first = np.zeros(5), 0, 0, 0, None
    start = time.perf_counter()
    for idx, (x,y,_) in enumerate(loader):
        if args.steps and idx >= args.steps:
            break
        x,y = x.cuda(), y.cuda()
        with torch.autocast("cuda", torch.float16):
            recon, mu, lv = model(x, y)
        if mu.shape != (len(x), 4, 32, 32) or recon.shape != x.shape:
            raise RuntimeError(f"Unexpected shapes {mu.shape} {recon.shape}")
        if stage == 1:
            progress = epoch + idx/len(loader)
            ramp = min(1., progress/max(.01,n_joint*.2))
            out = spatial_vae_loss_with_clustering_push_pull(
                recon.float(), x, mu.float(), lv.float(), y, beta=ramp, free_bits_channel=.02,
                gamma_pull=pull*np.clip((progress-n_joint*.10)/(n_joint*.10),0,1),
                gamma_push=push*float(progress>=geom_start), margin=1.)
        else:
            loss = (recon.float()-x).square().mean()
            out = (loss, loss, *[loss.detach()*0]*3)
        if not torch.isfinite(out[0]):
            raise FloatingPointError("Nonfinite loss")
        usable = min(args.steps or len(loader), len(loader))
        group_size = min(args.accum, usable - (idx//args.accum)*args.accum)
        scaler.scale(out[0]/group_size).backward()
        if (idx+1)%args.accum==0 or idx+1==usable:
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            p = model.decoder.patch_pred.weight
            old = p.detach().clone() if first is None else None
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            overflow = scaler.get_scale() < scale
            skips += int(overflow)
            done += int(not overflow)
            if not overflow and first is None:
                first = {"grad_norm":float(norm), "max_abs_update":float((p.detach()-old).abs().max()),
                         "loss":float(out[0].detach()), "input":list(x.shape), "mu":list(mu.shape),
                         "reconstruction":list(recon.shape), "max_memory_mb":torch.cuda.max_memory_allocated()/2**20}
                if not np.isfinite(first["grad_norm"]) or first["max_abs_update"] <= 0:
                    raise RuntimeError("Optimizer preflight failed")
            opt.zero_grad(set_to_none=True)
        totals += np.array([float(v.detach()) for v in out])*len(x)
        count += len(x)
    if not done:
        raise RuntimeError("Every update skipped")
    return dict(epoch=epoch,stage=stage,pull=pull,push=push,samples=count,step_count=done,overflows=skips,
                seconds=time.perf_counter()-start,preflight=first,losses=(totals/count).tolist())


@torch.no_grad()
def export(model, splits, directory, batch):
    for name, ds in splits.items():
        means, logvars, labels, keys = [], [], [], []
        for x,y,k in DataLoader(ds,batch_size=batch):
            with torch.autocast("cuda",torch.float16):
                m,l=model.encode(x.cuda(),y.cuda())
            means.append(m.cpu().half())
            logvars.append(l.cpu().half())
            labels.append(y)
            keys.extend(k)
        torch.save(dict(mu=torch.cat(means), logvar=torch.cat(logvars), y=torch.cat(labels),
                        keys=keys),directory/f"latents_{name}.pt")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--manifest",default="results/square/manifest.csv")
    p.add_argument("--out",default="results/square/pilot")
    p.add_argument("--joint",type=int,default=6)
    p.add_argument("--decoder",type=int,default=2)
    p.add_argument("--embed",type=int,default=64)
    p.add_argument("--depth",type=int,default=2)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--accum",type=int,default=1)
    p.add_argument("--steps",type=int,default=0)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--classifier")
    p.add_argument("--extract",help="Only export posterior mean and log variance of this checkpoint")
    
    args=p.parse_args()
    if args.joint<2 or args.decoder<1 or args.batch<4 or args.batch%2:
        p.error("joint>=2, decoder>=1 and even batch>=4 are required")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    out=Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    data, classes=load_data(args.data,args.manifest)
    print("splits", {s:len(ds) for s,ds in data.items()}, flush=True)
    if args.extract:
        model,_=load_checkpoint(args.extract)
        export(model,data,out,args.batch)
        return
    config=dict(vars(args), classes=classes, command=sys.argv, precision="cuda autocast fp16, loss/metrics FP32, CPU statistics float64", seed=args.seed)
    write_json(out/"config.json",config)
    arch=dict(embed_dim=args.embed,depth=args.depth,num_heads=args.heads,dropout=.1)
    model=build_model(len(classes),**arch).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
    scaler=torch.amp.GradScaler("cuda",init_scale=256.)
    hist=[]
    # Disposable real-data preflight: verify one update before the first training epoch.
    import copy
    saved_steps, saved_accum = args.steps, args.accum
    args.steps, args.accum = 1, 1
    preflight = train_epoch(model,data["train"],opt,scaler,args,0,1,.2,.0005,0,args.joint)
    write_json(out/"preflight.json",preflight)
    print("preflight", preflight,flush=True)
    args.steps, args.accum = saved_steps, saved_accum
    torch.manual_seed(args.seed)
    model=build_model(len(classes),**arch).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
    scaler=torch.amp.GradScaler("cuda",init_scale=256.)
    def record(record):
        hist.append(record)
        write_json(out/"history.json",hist)
        print(record,flush=True)
    def save(path):
        torch.save(dict(model=model.state_dict(),architecture=arch,classes=classes,seed=args.seed),path)
    # Fork before pull begins: candidates share initial weights, optimizer, scaler and minibatches.
    branch= max(0, math.floor(args.joint*.1))
    def step(epoch,stage,pull,push):
        record(train_epoch(model,data["train"],opt,scaler,args,epoch,stage,pull,push,
                           args.joint*.4,args.joint))
    for e in range(branch):
        step(e,1,0,0)
    initial=copy.deepcopy((model.state_dict(),opt.state_dict(),scaler.state_dict()))
    classifier=load_classifier(args.classifier,len(classes)) if args.classifier else None
    validations={}
    for name,pull,push in (("repository",.2,.0005),("paper",.8,.00042)):
        model.load_state_dict(initial[0]);opt.load_state_dict(copy.deepcopy(initial[1]));scaler.load_state_dict(initial[2])
        torch.manual_seed(args.seed+branch)
        for e in range(branch,args.joint):
            step(e,1,pull,push)
        val=evaluate(model,data["val"],args.batch,args.seed,classifier)
        write_json(out/f"val_{name}.json",val)
        validations[name]=val
        save(out/f"candidate_{name}.pt")
    del initial
    # Equal rank votes for reconstruction, clustering, connectivity and two prior moments.
    def criteria(val):
        error = np.mean(np.square(val["posterior_channel_mean"])) + np.mean(
            np.square(np.array(val["posterior_channel_std"])-1))
        return np.array([val["recon_ssim"]["mean"], val["silhouette"],
                         -val["knn5_components"], -error])
    a,b=map(criteria,validations.values())
    votes=int((a>b).sum())-int((b>a).sum())
    winner="repository" if votes>0 or (votes==0 and a[0]>=b[0]) else "paper"
    import shutil
    shutil.copyfile(out/f"candidate_{winner}.pt",out/"stage1.pt")
    model,_=load_checkpoint(out/"stage1.pt")
    write_json(out/"selection.json",dict(chosen=winner,repository=a.tolist(),paper=b.tolist(),
               criterion="Equal votes for SSIM, silhouette, fewer symmetric 5-NN components, smaller moment error. Tie: validation SSIM."))
    write_json(out/"test_stage1.json",evaluate(model,data["test"],args.batch,args.seed,classifier))
    probe_x,probe_y,_=next(iter(DataLoader(data["test"],batch_size=args.batch)))
    def probe():
        model.eval()
        with torch.no_grad(),torch.autocast("cuda",torch.float16):
            return [t.clone() for t in model.encode(probe_x.cuda(),probe_y.cuda())]
    before=probe()
    model.freeze_encoder()
    opt=torch.optim.AdamW(model.decoder.parameters(),lr=2e-4,weight_decay=1e-4)
    for e in range(args.decoder):
        step(e,2,0,0)
    after=probe()
    deltas=[float((a-b).abs().max()) for a,b in zip(after,before)]
    if any(deltas):
        raise RuntimeError(f"Frozen encoder changed {deltas}")
    write_json(out/"freeze_check.json",dict(mu_max_abs=deltas[0],logvar_max_abs=deltas[1]))
    save(out/"stage2.pt")
    model,_=load_checkpoint(out/"stage2.pt")
    write_json(out/"test_stage2.json",evaluate(model,data["test"],args.batch,args.seed,classifier))
    export(model,data,out,args.batch)


if __name__=="__main__":
    main()
