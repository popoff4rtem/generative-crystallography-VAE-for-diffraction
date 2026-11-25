"""Independent square-latent DiT run using Diffusers' scheduler and Accelerate FP16."""
import argparse
import csv
import json
from pathlib import Path

from accelerate import Accelerator
from accelerate.utils import GradScalerKwargs
import accelerate
import diffusers
from diffusers import DiTTransformer2DModel, DDPMScheduler
import torch

from Experiments.dit_audit.run import load_data, moments, sha256


def main(args):
    accelerator=Accelerator(mixed_precision="fp16",kwargs_handlers=[GradScalerKwargs(init_scale=4096.)])
    device=accelerator.device
    if device.type!="cuda" or accelerator.num_processes!=1:
        raise RuntimeError("Requires a single CUDA device")
    base=Path(args.latents)
    tr=load_data(base/"latents_train.pt")
    val=load_data(base/"latents_val.pt")
    if set(tr[3]) & set(val[3]):
        raise ValueError("Train/validation overlap")
    scheduler=DDPMScheduler(num_train_timesteps=700,beta_schedule="linear",beta_start=1e-4,
                            beta_end=.02,prediction_type="epsilon",clip_sample=False)
    for arm in ["sample","mean"]:
        out=Path(args.out)/("framework-"+arm)
        out.mkdir(parents=True,exist_ok=False)
        torch.manual_seed(args.seed)
        net=DiTTransformer2DModel(num_attention_heads=4,attention_head_dim=32,in_channels=4,out_channels=4,
                                  num_layers=3,dropout=.1,sample_size=32,patch_size=4,
                                  num_embeds_ada_norm=int(tr[2].max().item())+1)
        optimizer=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=1e-4,betas=(.9,.95))
        net,optimizer=accelerator.prepare(net,optimizer)
        center,scale=moments(tr,arm)
        g=torch.Generator(device=device).manual_seed(args.seed+1)
        vg=torch.Generator(device=device).manual_seed(args.seed+2)
        def bank(data,idx,gen,time=None):
            shape=data[0][idx].shape
            eta=torch.randn(shape,device=device,generator=gen)
            eps=torch.randn(shape,device=device,generator=gen)
            z=data[0][idx]
            if arm=="sample":
                z=z+(.5*data[1][idx]).exp()*eta
            if time is None:
                time=torch.randint(700,(len(idx),),device=device,generator=gen)
            x0=(z-center)/scale
            xt=scheduler.add_noise(x0,eps,time)
            return xt,time,data[2][idx],eps
        vi=torch.arange(len(val[0]),device=device)
        vt=((vi+.5)*700/len(vi)).long()[torch.randperm(len(vi),device=device,generator=vg)]
        vx,vt,vy,ve=bank(val,vi,vg,vt)
        @torch.no_grad()
        def validate():
            net.eval()
            with accelerator.autocast():
                p=torch.cat([net(vx[i:i+16],timestep=vt[i:i+16],class_labels=vy[i:i+16]).sample.float()
                             for i in range(0,len(vx),16)])
            return float((p-ve).square().mean())
        initial=validate()
        order=torch.empty(0,device=device,dtype=torch.long)
        step=attempt=0
        with (out/"steps.csv").open("w",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(["attempt","step","train","val","grad_norm","skipped","grad_scale","projection_delta_l2"])
            writer.writerow([0,0,"",initial,"",0,"",""])
            while step<args.steps:
                attempt+=1
                if attempt>args.steps+150:
                    raise RuntimeError("Excessive skipped updates")
                if not len(order):
                    order=torch.randperm(len(tr[0]),device=device,generator=g)
                idx,order=order[:16],order[16:]
                xt,t,y,eps=bank(tr,idx,g)
                net.train()
                optimizer.zero_grad(set_to_none=True)
                with accelerator.autocast():
                    pred=net(xt,timestep=t,class_labels=y).sample
                loss=(pred.float()-eps).square().mean()
                fixture=step==0 or (step+1)%100==0 or step+1==args.steps
                projection=accelerator.unwrap_model(net).proj_out_2.weight
                pre=projection.detach().clone() if fixture else None
                accelerator.backward(loss)
                accelerator.unscale_gradients(optimizer)
                norm=torch.stack([p.grad.norm() for p in net.parameters() if p.grad is not None]).norm()
                optimizer.step()
                skipped=accelerator.optimizer_step_was_skipped
                if not skipped:
                    step+=1
                delta=float((projection.detach()-pre).norm()) if fixture else ""
                if fixture and not skipped and (delta==0 or not torch.isfinite(norm) or not loss.isfinite()):
                    raise RuntimeError("Failed real-data update")
                writer.writerow([attempt,step,float(loss.detach()),validate() if fixture and not skipped else "",
                                 float(norm),int(skipped),accelerator.scaler.get_scale(),delta])
                if fixture:
                    stream.flush()
        model_path=out/"dit.pt"
        torch.save(accelerator.unwrap_model(net).state_dict(),model_path)
        accelerator.unwrap_model(net).load_state_dict(torch.load(model_path,weights_only=True,map_location=device))
        final=validate()
        note={**vars(args),"arm":arm,"diffusers":diffusers.__version__,"accelerate":accelerate.__version__,
              "initial_val_mse":initial,"final_val_mse":final,"zero_mse":float(ve.square().mean()),
              "train_sha256":sha256(base/"latents_train.pt"),"val_sha256":sha256(base/"latents_val.pt"),
              "steps":step,"skipped":attempt-step,"center":center.flatten().tolist(),"scale":scale.flatten().tolist(),
              "label_dropout":"Diffusers implementation default","precision":"Accelerate fp16, FP32 target and loss",
              "scheduler":dict(scheduler.config),"optimizer":"AdamW, lr=1e-4, beta=(.9,.95), wd=1e-4, no LR scheduler"}
        (out/"config.json").write_text(json.dumps(note,indent=2),encoding="utf8")
        print(arm,final,flush=True)
        del net,optimizer
        accelerator.free_memory()


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--latents",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--steps",type=int,default=1800)
    parser.add_argument("--seed",type=int,default=42)
    main(parser.parse_args())