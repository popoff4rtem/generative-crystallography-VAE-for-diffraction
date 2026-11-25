"""Tabulate archival metrics, paired posteriors, ablation and the fixed test set."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def summarize(directory):
    first,second=[read(directory/f"test_stage{i}.json") for i in (1,2)]
    published={
        "silhouette":.109, "calinski_harabasz":59.5, "davies_bouldin":2.58,
        "linear_probe_5fold":.81, "mi_proxy_70_30":.81,
        "prior_psnr":"20.31 [20.02,20.59]", "prior_ssim":"0.79 [0.784,0.798]",
        "resnet_score":"23.50 [22.49,24.50]", "mean_fid":82.70,
    }
    def fmt(v):
        if isinstance(v,dict) and "ci95" in v:
            return f'{v["mean"]:.5f} [{v["ci95"][0]:.5f},{v["ci95"][1]:.5f}]'
        return v
    with (directory/"comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["metric","paper","stage1","stage2"])
        for key in ("recon_psnr","recon_ssim",*published,"knn5_components"):
            w.writerow([key,published.get(key,""),fmt(first.get(key)),fmt(second.get(key))])
        if "resnet_score_bootstrap" in first:
            w.writerow(["resnet_score_bootstrap","23.50 [22.49,24.50]",
                        fmt(first["resnet_score_bootstrap"]),fmt(second["resnet_score_bootstrap"])])
            w.writerow(["mean_bootstrap_fid",82.70,first["mean_bootstrap_fid"],second["mean_bootstrap_fid"]])
        if "real_classifier" in first:
            for k,v in first["real_classifier"].items():
                w.writerow(["real_resnet_"+k,"1 [1,1]",v,second["real_classifier"][k]])
    if not (directory/"val_repository.json").exists():
        return
    with (directory/"validation_comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["candidate","pull","push","recon_psnr","recon_ssim","silhouette","CH","DB",
                    "probe","mi_proxy","knn5_components","posterior_moment_error"])
        for name,pull,push in (("repository",.2,.0005),("paper",.8,.00042)):
            v=read(directory/f"val_{name}.json")
            err=np.mean(np.square(v["posterior_channel_mean"]))+np.mean(np.square(np.array(v["posterior_channel_std"])-1))
            w.writerow([name,pull,push,v["recon_psnr"]["mean"],v["recon_ssim"]["mean"],v["silhouette"],
                        v["calinski_harabasz"],v["davies_bouldin"],v["linear_probe_5fold"],v["mi_proxy_70_30"],
                        v["knn5_components"],err])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    summarize(p.parse_args().directory)
