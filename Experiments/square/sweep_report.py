"""Validation trajectories for the one-factor push sweep and per-class published comparisons."""
import argparse
import csv
import json
from pathlib import Path
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--manifest",type=Path,default=Path("results/square/manifest.csv"))
    p.add_argument("--published-fid",type=Path,default=Path("results/square/figure13_by_class.csv"))
    a=p.parse_args()
    out=a.directory
    results={}
    columns=["push","epoch","psnr","ssim","silhouette","CH","DB","linear_probe","mi_proxy",
             "knn_components","posterior_moment_error","resnet_score","mean_fid"]
    for f in out.glob("val_push_*_epoch_*.json"):
        match=re.fullmatch(r"val_push_([.\d+-]+)_epoch_(\d+)\.json",f.name)
        if not match:
            continue
        w,t=float(match[1]),int(match[2])
        d=read(f)
        err=np.mean(np.square(d["posterior_channel_mean"]))+np.mean(np.square(np.array(d["posterior_channel_std"])-1))
        results[w,t]=[w,t,d["recon_psnr"]["mean"],d["recon_ssim"]["mean"],d["silhouette"],
                      d["calinski_harabasz"],d["davies_bouldin"],d["linear_probe_5fold"],
                      d["mi_proxy_70_30"],d["knn5_components"],err,d["resnet_score"],d["mean_fid"]]
    with (out/"validation_sweep.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f);w.writerow(columns);w.writerows(results[k] for k in sorted(results))
    weights=sorted({w for w,t in results})
    if weights:
        fig,axes=plt.subplots(2,3,figsize=(11,6),layout="constrained")
        for idx,ax in zip([3,4,7,9,10,11],axes.flat):
            for weight in weights:
                matches=sorted((t,row[idx]) for (w,t),row in results.items() if w==weight)
                ax.plot(*zip(*matches),marker="o",label=f"{weight:g}",linewidth=1.6)
            ax.set_xlabel("Эпоха");ax.set_title(columns[idx]);ax.grid(alpha=.2)
            if idx==10: ax.set_yscale("log")
        axes[0,0].legend(title="Вес push",fontsize=8)
        fig.savefig(out/"validation_sweep.png",dpi=145)
        plt.close(fig)
    if not (out/"test_stage2.json").exists():
        return
    stage1,stage2=[read(out/f"test_stage{s}.json") for s in (1,2)]
    with open(a.manifest,encoding="utf8") as f:
        names={int(r["label"]):r["crystal"] for r in csv.DictReader(f)}
    with open(a.published_fid,encoding="utf8") as f:
        old=list(csv.DictReader(f))
    with (out/"class_fid_comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["class_index","class_name","paper_plot_label","paper_fid","paper_ci_low","paper_ci_high",
                    "stage1_plugin","stage2_plugin","stage1_bootstrap","stage2_bootstrap",
                    "stage1_ci_low","stage1_ci_high","stage2_ci_low","stage2_ci_high"])
        for i,r in enumerate(old):
            lab=str(i)
            w.writerow([i,names[i],r["published_plot_label"],r["fid"],r["ci_low"],r["ci_high"],
                        stage1["fid_by_label"][lab],stage2["fid_by_label"][lab],
                        stage1.get("fid_bootstrap_by_label",{}).get(lab,{}).get("mean",""),
                        stage2.get("fid_bootstrap_by_label",{}).get(lab,{}).get("mean",""),
                        *stage1.get("fid_bootstrap_by_label",{}).get(lab,{}).get("ci95",["",""]),
                        *stage2.get("fid_bootstrap_by_label",{}).get(lab,{}).get("ci95",["",""])])


if __name__=="__main__":
    main()
