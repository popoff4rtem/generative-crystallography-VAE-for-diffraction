"""Paired class-level FID changes for matching seeds and test maps."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main(path):
    data=json.loads(path.read_text())
    summaries=[]
    rng=np.random.default_rng(42)
    for before, after in [("sample","mean"),("sample-scaled","mean-scaled")]:
        f0=data["metrics"][before]["per_class_fid"]
        f1=data["metrics"][after]["per_class_fid"]
        ids=sorted(f0,key=int)
        if ids!=sorted(f1,key=int):
            raise ValueError("Mismatched class labels")
        delta=np.asarray([f1[k]-f0[k] for k in ids])
        resamples=rng.choice(delta,(10000,len(ids)),replace=True).mean(1)
        ci=np.quantile(resamples,[.025,.975])
        summaries.append({"from":before,"to":after,"n_classes":len(ids),"n_reduced":int((delta<0).sum()),
                          "mean_delta":delta.mean(),"median_delta":np.median(delta),
                          "class_bootstrap_low":ci[0],"class_bootstrap_high":ci[1]})
    frame=pd.DataFrame(summaries)
    frame.to_csv(path.with_name("paired_fid_changes.csv"),index=False)
    print(frame.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("generation_json",type=Path)
    main(parser.parse_args().generation_json)