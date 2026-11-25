"""Freeze a compact Bragg encoder and adapt an independently pretrained full Bragg decoder."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from Experiments.square.data import load_data
from Experiments.square.metrics import evaluate
from .evaluation import evaluate_comparison, save_json
from .model import load_checkpoint
from .train import fit_epoch, save_model, subset


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--encoder", required=True)
    p.add_argument("--decoder", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    a=p.parse_args()
    if a.epochs < 1:
        p.error("--epochs must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    model, left = load_checkpoint(a.encoder)
    full, right = load_checkpoint(a.decoder)
    for key in ("properties_sha256", "manifest_sha256", "training_classes", "bragg"):
        if left["config"][key] != right["config"][key]:
            raise ValueError(f"Source checkpoints disagree on {key}")
    if left["classes"] != right["classes"] or not torch.allclose(left["raw"],right["raw"],equal_nan=True):
        raise ValueError("Source checkpoint label/property mapping mismatch")
    if not torch.equal(left["center"],right["center"]) or not torch.equal(left["scale"],right["scale"]):
        raise ValueError("Source property normalization mismatch")
    model.net.decoder = full.net.decoder
    del full
    arch=left["architecture"]
    train_ids=np.asarray(left["config"]["training_classes"])
    raw_scaled=((left["raw"]-left["center"])/left["scale"]).numpy()
    cfg={**right["config"], "architecture":arch, "decoder_architecture":right["architecture"],
         "output":a.output, "seed":a.seed, "weights":[left["weight"]], "decoder_epochs":a.epochs,
         "encoder_checkpoint":a.encoder, "encoder_sha256":sha(a.encoder), "decoder_checkpoint":a.decoder,
         "decoder_sha256":sha(a.decoder), "hybrid":True, "select_decoder":True,
         "command":[sys.executable,"-m","Experiments.physical.hybrid",*sys.argv[1:]],
         "stage1_role":"assembled decoder and frozen encoder, before decoder-only adaptation",
         "stage2_role":"decoder-only MSE, validation SSIM then PSNR epoch selection"}
    args=argparse.Namespace(**cfg)
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    save_json(out/"config.json",cfg)
    data,classes=load_data(args.data,args.manifest)
    data={k:subset(d,np.isin(d.labels,train_ids)) for k,d in data.items()}
    if classes != left["classes"]:
        raise ValueError("Dataset class encoding mismatch")
    weight=left["weight"]
    del right
    model.freeze_encoder()
    save_model(out/"stage1.pt",model,classes,arch,args,1,weight,cfg)
    baseline=evaluate(model,data["val"],args.batch_size,args.seed)
    save_json(out/"initial_validation.json",{"ssim":baseline["recon_ssim"],"psnr":baseline["recon_psnr"],
                                             "n":len(data["val"])})
    opt=torch.optim.AdamW(model.net.decoder.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    scaler=torch.amp.GradScaler("cuda", init_scale=256.)
    best=(-float("inf"),-float("inf"))
    chosen=None
    scores=[]
    with (out/"training.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["stage","weight","epoch","batch","samples","loss","grad_norm","scale","skipped",
                         "first_update_absmax","peak_bytes"])
        for epoch in range(a.epochs):
            fit_epoch(model,data["train"],epoch,2,weight,args,opt,scaler,writer)
            stream.flush()
            metric=evaluate(model,data["val"],args.batch_size,args.seed)
            score=(metric["recon_ssim"]["mean"], metric["recon_psnr"]["mean"])
            scores.append({"epoch":epoch+1,"ssim":score[0],"psnr":score[1]})
            if score > best:
                best,chosen=score,epoch+1
                save_model(out/"stage2.pt",model,classes,arch,args,2,weight,cfg)
    del model,opt
    final=torch.load(out/"stage2.pt",map_location="cpu",weights_only=True)
    encoder_keys=[k for k in left["model"] if k.startswith(("net.encoder.","net.fc_mu.","net.fc_logvar."))]
    if not all(torch.equal(left["model"][k],final["model"][k]) for k in encoder_keys):
        raise RuntimeError("Frozen encoder state differs from compact donor")
    del final,left
    save_json(out/"selection.json", {"chosen_decoder_epoch":chosen,"decoder_validation":scores,
                                     "frozen_tensors_equal_to_compact_donor":len(encoder_keys)})
    evaluate_comparison(args,out,data,classes,raw_scaled,[])
    donor=json.loads((Path(a.encoder).parent/"stage1-test.json").read_text())
    measured=json.loads((out/"stage2-test.json").read_text())
    checks={k:measured[k] == donor[k] for k in ("mu_sha256","logvar_sha256","keys")}
    if not all(checks.values()) or measured["geometry"]["rho"]!=donor["geometry"]["rho"]:
        raise RuntimeError("Hybrid test posterior differs from compact donor")
    save_json(out/"posterior_check.json",{**checks,"n":len(measured["keys"]),
                                        "rho":measured["geometry"]["rho"],"source":a.encoder})


if __name__=="__main__":
    main()
