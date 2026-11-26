"""Independently recompute each seed's four metrics from saved per-map arrays."""
from pathlib import Path
import json
import sys
import numpy as np

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/"results"
names=("paper","joint","decoder","dit")
classes=np.load(root/"reference.npz")["classes"]
rng=np.random.default_rng(1406)
report={}
for name in names:
    a=np.load(root/(name+"-per-image.npz"))
    y=a["labels"]; features=a["generated_features"];real=a["real_features"]; probs=a["class_probabilities"]
    rec=json.loads((root/(name+".json")).read_text())
    assert list(a["seeds"])==[r["seed"] for r in rec]
    assert len(classes)==30 and len(set(a["keys"]))==180
    assert features.shape==(5,180,512) and real.shape==(180,512) and probs.shape==(5,180,30)
    assert np.allclose(probs.sum(-1),1,atol=2e-6)
    groups=[np.flatnonzero(y==i) for i in range(len(classes))]
    assert all(len(g)==6 for g in groups)
    if name==names[0]:
        # Resample maps within each compound; use the same draws across models and generation seeds.
        boot=np.concatenate([rng.choice(g,(2000,len(g))) for g in groups],axis=1)
        class_draws=rng.integers(0,len(groups),(10000,len(groups)))
        base_keys=a["keys"].copy();base_real=real.copy()
    else:
        assert np.array_equal(a["keys"],base_keys) and np.array_equal(real,base_real)
    estimates=[]
    for k,row in enumerate(rec):
        fids=[]
        for group,crystal in zip(groups,classes):
            x=real[group].astype(float); z=features[k,group].astype(float)
            mx=x.mean(0); mz=z.mean(0)
            dx=x-mx;dz=z-mz
            mean_term=np.sum((mx-mz)**2)
            cov_term=((dx**2).sum()+(dz**2).sum()-2*np.linalg.svd(dx@dz.T,compute_uv=False).sum())/(len(group)-1)
            fid=max(0.,mean_term+cov_term)
            assert np.isclose(fid,row["class_fid"][crystal],rtol=1e-8,atol=1e-8)
            fids.append(fid)
        p=probs[k]
        score=np.exp((p*(np.log(p)-np.log(p.mean(0)))).sum(1).mean())
        ps,ss=a["metrics"][k].mean(-1)
        assert np.allclose([ps,ss,score,np.mean(fids)],[row[m] for m in ("psnr","ssim","resnet_score","mean_fid")])
        estimates.append(fids)
    ci={}
    for i,m in enumerate(["psnr","ssim"]):
        samples=a["metrics"][:,i,:].mean(0)[boot].mean(1)
        ci[m]=np.quantile(samples,[.025,.975]).tolist()
    score_samples=np.zeros(len(boot))
    for p in probs:
        ent=(p*np.log(p)).sum(-1)
        for start in range(0,len(boot),50):
            idx=boot[start:start+50]
            marginal=p[idx].mean(1)
            score_samples[start:start+len(idx)]+=np.exp(ent[idx].mean(1)-(marginal*np.log(marginal)).sum(-1))/len(probs)
    ci["resnet_score"]=np.quantile(score_samples,[.025,.975]).tolist()
    ci["mean_fid_over_compounds"]=np.quantile(np.array(estimates).mean(0)[class_draws].mean(1),[.025,.975]).tolist()
    report[name]=dict(seeds_verified=5, rows_per_seed=180, classes_verified=30, ci95=ci)
(root/"metrics-audit.json").write_text(json.dumps(report,indent=2),encoding="utf8")
print("Verified 20 sets of aggregate scores and 600 class-wise FIDs.")
