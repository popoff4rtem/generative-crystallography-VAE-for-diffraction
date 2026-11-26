"""If the 0-epoch control wins, select a genuinely fine-tuned decoder on validation."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
import torch
from Experiments.square.core import load_checkpoint
from Experiments.square.data import load_data
from Experiments.square.metrics import evaluate, load_classifier
from Experiments.square.run import export, train_epoch

root=Path("run4070")
def read(f): return json.loads((root/f).read_text(encoding="utf8"))
def save(f,obj): (root/f).write_text(json.dumps(obj,indent=2),encoding="utf8")
def append(f,obj):
    with (root/f).open("a",encoding="utf8") as s: s.write(json.dumps(obj,allow_nan=False)+"\n")

def main():
    if (root/"decoder-ready.json").exists():
        return
    first=read("decoder-original.json") if (root/"decoder-original.json").exists() else read("decoder.json")
    save("decoder-original.json",first)
    if first["best_epoch"]>0:
        save("decoder-ready.json",dict(method="initial MSE schedule",initial=first))
        return
    torch.set_num_threads(2)
    ds,classes=load_data("inputs/seg_maps_dataset.pkl","results/square/manifest.csv")
    clf=load_classifier("inputs/ResNet_18_classifier_diffractions.pth",len(classes))
    args=SimpleNamespace(seed=406,batch=8,accum=1,steps=0)
    original_vals=[json.loads(s) for s in (root/"validation.jsonl").read_text().splitlines()]
    original_vals=[v for v in original_vals if v["label"]=="decoder" and v["epoch"]>0]
    best_original=min(original_vals,key=lambda v:v["mean_fid"])
    def trial(lr,label,limit,replay=False):
        torch.manual_seed(args.seed)
        model,meta=load_checkpoint(root/"joint.pt")
        model.freeze_encoder()
        opt=torch.optim.AdamW(model.decoder.parameters(),lr=lr,weight_decay=1e-4)
        scaler=torch.amp.GradScaler("cuda",init_scale=256.)
        best=float("inf"); best_epoch=0
        path=root/(label+".pt")
        for epoch in range(1,limit+1):
            torch.manual_seed(args.seed+epoch)
            row=train_epoch(model,ds["train"],opt,scaler,args,epoch-1,2,0.,0.,12.,30)
            append("history.jsonl",dict(label=label,**row))
            if (replay and epoch==limit) or (not replay and (epoch==1 or epoch%2==0)):
                val=evaluate(model,ds["val"],8,406,clf)
                append("validation.jsonl",dict(label=label,epoch=epoch,pull=first["pair"][0],push=first["pair"][1],**val))
                print(label,epoch,"validation FID",round(val["mean_fid"],3),flush=True)
                if val["mean_fid"]<best:
                    best,best_epoch=val["mean_fid"],epoch
                    torch.save(dict(model=model.state_dict(),architecture=meta["architecture"],classes=classes,
                                    epoch=epoch,seed=406,pull=first["pair"][0],push=first["pair"][1]),path)
                if not replay and epoch-best_epoch>=10: break
        info=dict(best_fid=best,best_epoch=best_epoch,last_epoch=epoch,pair=first["pair"],lr=lr)
        save(label+".json",info)
        return info,path
    chosen,path=trial(1e-5,"decoder_low_lr",30)
    if best_original["mean_fid"]<chosen["best_fid"]:
        high,p=trial(first["lr"],"decoder_replay",best_original["epoch"],True)
        if high["best_fid"]<chosen["best_fid"]:
            chosen,path=high,p
    shutil.copyfile(path, root/"decoder.pt")
    model,_=load_checkpoint(root/"decoder.pt")
    baseline=torch.load(root/"joint.pt",weights_only=True,map_location="cpu")["model"]
    frozen=[k for k in baseline if k.startswith(("encoder.","fc_mu.","fc_logvar."))]
    current=model.state_dict()
    assert all(torch.equal(baseline[k],current[k].cpu()) for k in frozen)
    changed=sum(not torch.equal(v,current[k].cpu()) for k,v in baseline.items() if k.startswith("decoder."))
    assert changed>0
    export(model,ds,root,8)
    save("decoder.json",chosen)
    save("decoder-ready.json",dict(method="lowest validation FID among trained MSE epochs",initial=first,
            chosen=chosen,high_lr_best_trained_fid=best_original["mean_fid"],frozen_tensors=len(frozen),
            changed_decoder_tensors=changed))
if __name__=="__main__": main()
