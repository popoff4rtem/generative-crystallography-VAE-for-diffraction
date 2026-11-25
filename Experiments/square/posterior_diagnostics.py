"""Distribution and connectivity diagnostics from exported posterior parameters (CPU statistics)."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import kneighbors_graph
import torch
from .run import write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    a=p.parse_args()
    data=torch.load(a.directory/"latents_test.pt",map_location="cpu",weights_only=True)
    mu=data["mu"].float().numpy()
    lv=data["logvar"].float().numpy()
    # Aggregate diagonal posterior Gaussians across all maps and spatial locations.
    m=mu.transpose(1,0,2,3).reshape(4,-1)
    variance=np.exp(lv).transpose(1,0,2,3).reshape(4,-1)
    std=np.sqrt(variance)
    mean=m.mean(axis=1,dtype=np.float64)
    centered=m.astype(np.float64)-mean[:,None]
    cov=centered@centered.T/m.shape[1]+np.diag(variance.mean(axis=1,dtype=np.float64))
    grid=np.linspace(-4,4,81,dtype=np.float32)
    marginal_cdf=np.stack([ndtr((q-m)/std).mean(1,dtype=np.float64) for q in grid],axis=1)
    err=marginal_cdf-ndtr(grid)[None,:]
    emb=mu.mean(axis=(2,3))
    graph_summary={}
    for k in [3,5,10,15]:
        g=kneighbors_graph(emb,k,include_self=False)
        n_comp,labels=connected_components(g,directed=False)
        graph_summary[str(k)]={"components":int(n_comp),"largest_fraction":float(np.bincount(labels).max()/len(labels))}
    write_json(a.directory/"posterior_diagnostics.json",dict(
        n_maps=len(mu),source="FP16 checkpoint output, CPU FP32/FP64 summary",
        covariance=cov.tolist(), covariance_identity_frobenius=float(np.linalg.norm(cov-np.eye(4))),
        mean=mean.tolist(),grid_max_abs_cdf_error=np.abs(err).max(axis=1).tolist(),
        grid=grid.tolist(),reference_normal_cdf=ndtr(grid).tolist(),posterior_marginal_cdf=marginal_cdf.tolist(),
        mean_squared_cdf_error=float(np.mean(err**2)),knn=graph_summary))


if __name__=="__main__":
    main()
