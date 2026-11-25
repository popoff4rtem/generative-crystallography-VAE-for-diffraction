"""Locked count-regime test on new maps of known compounds (Stats=5e7)."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchmetrics.functional.image import structural_similarity_index_measure

from Experiments.physical.evaluation import real_features, save_json
from Experiments.physical.geometry import distance_test
from Experiments.physical.model import load_checkpoint as load_physical, normalization, read_properties
from Experiments.square.core import load_checkpoint as load_control
from Experiments.square.data import SquareDataset
from Experiments.square.metrics import mean_ci


STATS = 50_000_000
SEED = 42
PERMUTATIONS = 9999


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cohort(data_path, manifest_path, properties_path):
    original = pd.read_csv(manifest_path)
    if not set(original.stats.unique()).issubset({1e8, 2e8, 5e8}):
        raise ValueError("Unexpected count regime in the reference manifest")
    mapping = original[["label", "crystal"]].drop_duplicates().sort_values("label")
    classes = mapping.crystal.tolist()
    if mapping.label.tolist() != list(range(len(classes))) or len(set(classes)) != len(classes):
        raise ValueError("Ambiguous class encoding")
    raw = read_properties(properties_path, classes)
    eligible = np.flatnonzero(np.isfinite(raw[:, 0])).tolist()
    if len(eligible) != 23:
        raise ValueError(f"Expected 23 previously eligible materials, got {len(eligible)}")
    frame = pd.read_pickle(data_path).reset_index(drop=True)
    candidates = frame.loc[(frame.Stats == STATS) & frame.Crystal.isin([classes[k] for k in eligible])]
    records = []
    for row, item in candidates.iterrows():
        matrix = np.ascontiguousarray(item.Matrix, dtype="<f4")
        key = hashlib.sha256(matrix.tobytes()).hexdigest()
        records.append(dict(row=int(row), key=key, label=classes.index(item.Crystal),
                            crystal=item.Crystal, stats=STATS, pulse=float(item["Pulce duration"])))
    rows = pd.DataFrame(records,columns=["row","key","label","crystal","stats","pulse"])
    repeated = rows[rows.key.duplicated(keep=False)]
    ambiguous = set(repeated.groupby("key").label.nunique().loc[lambda n:n>1].index)
    overlap = set(original.key).intersection(rows.key)
    retained = rows.loc[~rows.key.isin(overlap | ambiguous)].drop_duplicates("key").sort_values(["label","key"])
    counts = {classes[k]:int((retained.label==k).sum()) for k in eligible}
    pulses = retained.groupby("crystal").pulse.nunique().to_dict()
    audit = dict(stats=STATS, expected=460, candidates=len(rows), n=len(retained),
                 n_classes=len(set(retained.label)), keys=retained.key.tolist(), class_counts=counts,
                 unique_pulses_by_class={k:int(pulses.get(k,0)) for k in counts},
                 expected_20_unique_pulses_each=all(counts[k]==pulses.get(k,0)==20 for k in counts),
                 overlap_before_exclusion=sorted(overlap), overlap_after_exclusion=sorted(set(retained.key)&set(original.key)),
                 duplicates=repeated.to_dict("records"), ambiguous_keys=sorted(ambiguous),
                 reference_manifest_sha256=file_hash(manifest_path), properties_sha256=file_hash(properties_path),
                 normalization_materials=[classes[k] for k in eligible], seed=SEED, permutations=PERMUTATIONS)
    if retained.empty:
        raise ValueError("No eligible independent maps after checking duplicates and original manifests")
    return SquareDataset(frame, retained), classes, raw, eligible, audit


@torch.inference_mode()
def measure(model, ds, raw_scaled, batch):
    mus, results = [], []
    for x,y,keys in DataLoader(ds,batch_size=batch,shuffle=False):
        x,y=x.cuda(),y.cuda()
        with torch.autocast("cuda", torch.float16):
            mu,_=model.encode(x,y)
            recon=model.decode(mu,y)
        if mu.shape[1:]!=(4,32,32) or recon.shape!=x.shape:
            raise ValueError("Checkpoint produced incompatible shapes")
        mus.append(mu.float().cpu().numpy())
        target=((x.float()+1)/2).clamp(0,1)
        pred=((recon.float()+1)/2).clamp(0,1)
        psnr=-10*torch.log10((pred-target).square().mean((1,2,3)))
        ssim=structural_similarity_index_measure(pred,target,data_range=1.,reduction="none").reshape(-1)
        results.extend(zip(keys,psnr.cpu().tolist(),ssim.cpu().tolist()))
    per_image=pd.DataFrame(results,columns=["key","psnr","ssim"])
    if per_image.key.tolist()!=ds.rows.key.tolist():
        raise ValueError("Evaluation order differs from locked cohort")
    geom=distance_test(np.concatenate(mus),ds.labels,raw_scaled,PERMUTATIONS,SEED)
    return per_image, dict(n=len(ds),psnr=mean_ci(per_image.psnr,SEED),
                           ssim=mean_ci(per_image.ssim,SEED),geometry=geom)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--properties",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--control",type=Path)
    p.add_argument("--physical",nargs="+",metavar="NAME=PATH")
    p.add_argument("--prepare-only",action="store_true",help="Hash and freeze cohort on CPU; no outcome measurements")
    p.add_argument("--batch",type=int,default=8)
    a=p.parse_args()
    if not a.prepare_only and (not a.control or not a.physical):
        p.error("Evaluation requires --control and --physical NAME=PATH ...")
    if a.batch<1:
        p.error("Batch size must be positive")
    torch.set_num_threads(2)
    ds,classes,raw,eligible,audit=cohort(a.data,a.manifest,a.properties)
    a.out.mkdir(parents=True,exist_ok=True)
    cohort_path=a.out/"cohort.csv"
    if cohort_path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(cohort_path),ds.rows,check_dtype=False)
    else:
        ds.rows.to_csv(cohort_path,index=False)
    save_json(a.out/"cohort.json",audit)
    print(f"Locked {len(ds)} maps; source overlap={len(audit['overlap_before_exclusion'])}",flush=True)
    if a.prepare_only:
        return
    targets={"control":a.control}
    for arg in a.physical:
        name,sep,path=arg.partition("=")
        if not sep or not name or not path or name in targets:
            p.error("Every physical model needs a unique NAME=PATH")
        targets[name]=Path(path)
    for path in targets.values():
        if not path.is_file():
            p.error(f"Missing fixed checkpoint: {path}")
    lines=real_features(ds,raw)
    if lines["keys"]!=ds.rows.key.tolist():
        raise ValueError("Detector order differs from locked cohort")
    samples=ds.rows.copy()
    samples["d_max_angstrom"]=lines["requested"]
    samples["detected_d_angstrom"]=lines["detected"]
    center,scale=normalization(raw,eligible)
    normalized=(raw-center)/scale
    detector=dict(n=len(ds),n_detected=lines["n_detected"],coverage=lines["n_detected"]/len(ds),
                  median_abs_error_angstrom=lines["median_abs_error_angstrom"],
                  spearman_descriptive=lines["spearman_descriptive"],
                  by_class=samples.groupby("crystal").detected_d_angstrom.count().to_dict())
    summary=dict(cohort=audit,models={},real_detector=detector,
                 estimator="Posterior mean, 512x512 probability [0,1], per-image bootstrap 10000; full 4096-D centers, one-sided material permutations")
    metrics_rows=[]
    for name,path in targets.items():
        model,ck=(load_control if name=="control" else load_physical)(path)
        if list(ck["classes"])!=classes:
            raise ValueError(f"{name}: checkpoint class order mismatch")
        if name!="control":
            if not np.allclose(np.asarray(ck["raw"])[eligible],raw[eligible]):
                raise ValueError(f"{name}: physical table differs from locked properties")
            known=ck.get("config",{}).get("training_classes")
            if known is not None and not set(eligible).issubset(set(known)):
                raise ValueError(f"{name}: checkpoint did not train on all 23 compounds")
        per_img,result=measure(model,ds,normalized,a.batch)
        samples[name+"_psnr"]=per_img.psnr.to_numpy()
        samples[name+"_ssim"]=per_img.ssim.to_numpy()
        summary["models"][name]=dict(result,checkpoint=str(path),sha256=file_hash(path))
        metrics_rows.append(dict(model=name,n=len(ds),n_classes=result["geometry"]["n_compounds"],
                                 psnr=result["psnr"]["mean"],ssim=result["ssim"]["mean"],
                                 rho=result["geometry"]["rho"],p_positive=result["geometry"]["p_positive"]))
        del model,ck
    samples.to_csv(a.out/"per_map.csv",index=False)
    pd.DataFrame(metrics_rows).to_csv(a.out/"comparison.csv",index=False)
    save_json(a.out/"results.json",summary)


if __name__=="__main__":
    main()
