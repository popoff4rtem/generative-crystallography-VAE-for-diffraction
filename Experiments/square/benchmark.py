"""Warm up once, then time eight real full-width optimizer updates on the assigned GPU."""
import argparse
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from Spatial_loss_functions import spatial_vae_loss_with_clustering_push_pull
from .core import build_model
from .data import load_data
from .run import batches, write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--manifest",default="results/square/manifest.csv")
    p.add_argument("--batch",type=int,default=8)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    splits,classes=load_data(args.data,args.manifest)
    ds=splits["train"]
    model=build_model(len(classes)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4)
    scaler=torch.amp.GradScaler("cuda",init_scale=256)
    order=batches(ds.labels,args.batch,42)
    times,overflows=[],0
    for i,(x,y,_) in enumerate(DataLoader(ds,batch_sampler=order[:9])):
        torch.cuda.synchronize()
        t=time.perf_counter()
        x,y=x.cuda(),y.cuda()
        with torch.autocast("cuda",torch.float16):
            r,m,l=model(x,y)
        losses=spatial_vae_loss_with_clustering_push_pull(r.float(),x,m.float(),l.float(),y,
                  free_bits_channel=.02,beta=1,gamma_pull=.2,gamma_push=.0005)
        opt.zero_grad(set_to_none=True)
        scaler.scale(losses[0]).backward()
        scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        weight=model.decoder.patch_pred.weight
        before=weight.detach().clone()
        scale=scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        overflows+=int(scaler.get_scale()<scale)
        delta=float((weight.detach()-before).abs().max())
        if not delta>0 or not torch.isfinite(norm):
            raise RuntimeError("Invalid optimizer step")
        torch.cuda.synchronize()
        times.append(time.perf_counter()-t)
    seconds=sum(times[1:])/len(times[1:])
    result=dict(architecture=[512,6,8],seed=42,batch=args.batch,timed_updates=len(times)-1,
                seconds=times,warm_mean_seconds=seconds,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                skipped=overflows,last_grad_norm=float(norm),last_max_abs_update=delta,
                approximate_epoch_seconds=len(order)*seconds)
    write_json(Path("results/square/full_benchmark.json"),result)
    print(result,flush=True)


if __name__=="__main__":
    main()
