"""Physical cluster geometry in all 4 x 32 x 32 posterior mean coordinates."""
from itertools import permutations
from math import factorial, sqrt

import numpy as np
import torch
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata


def geometry_loss(mu, labels, scaled_properties):
    """Compare RMS latent separation with train-standardized property distances."""
    mu = mu.float().flatten(1)
    classes = labels.unique(sorted=True)
    if len(classes) < 2:
        return mu.sum() * 0
    centers = torch.stack([mu[labels == k].mean(0) for k in classes])
    properties = torch.stack([scaled_properties[labels == k].float().mean(0) for k in classes])
    latent_d = torch.pdist(centers) / sqrt(centers.shape[1])
    target_d = torch.pdist(properties) / sqrt(properties.shape[1])
    return torch.nn.functional.smooth_l1_loss(latent_d, target_d)


def distance_test(mu, labels, properties, n_permutations=9999, seed=42):
    """One-sided permutation test for positive Spearman association, permuting materials."""
    labels = np.asarray(labels)
    unique, counts = np.unique(labels, return_counts=True)
    mu = np.asarray(mu, dtype=np.float32).reshape(len(labels), -1)
    prop = np.stack([properties[k] for k in unique]).astype(np.float32).reshape(len(unique), -1)
    if not np.isfinite(mu).all() or not np.isfinite(prop).all():
        raise ValueError("Non-finite posterior mean or physical property")
    n = len(unique)
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    centers = np.stack([mu[labels == k].mean(0, dtype=np.float32) for k in unique])
    result = {
        "compound_ids": unique.tolist(), "sample_counts": counts.tolist(), "n_compounds": n,
        "n_distinct_property_vectors": len(np.unique(prop, axis=0)),
        "n_pairs": n * (n - 1) // 2, "latent_dimensions": mu.shape[1],
        "rho": None, "p_positive": None, "seed": seed,
    }
    if n < 3:
        return {**result, "reason": "Fewer than three compounds"}
    upper = np.triu_indices(n, k=1)
    # scipy distance/rank arithmetic uses float64 to handle ties and stable tail comparisons.
    latent = rankdata(pdist(centers))
    prop_ranks = rankdata(pdist(prop))
    latent -= latent.mean()
    prop_ranks -= prop_ranks.mean()
    denominator = np.linalg.norm(latent) * np.linalg.norm(prop_ranks)
    if denominator == 0:
        return {**result, "reason": "Constant latent or property distance"}
    observed = float(latent @ prop_ranks / denominator)
    prop_matrix = squareform(prop_ranks)
    exact = factorial(n) <= n_permutations + 1
    rng = np.random.default_rng(seed)
    orders = permutations(range(n)) if exact else (rng.permutation(n) for _ in range(n_permutations))
    exceed, iterations = 0, 0
    for order in orders:
        order = np.asarray(order)
        permuted = prop_matrix[order[upper[0]], order[upper[1]]]
        exceed += float(latent @ permuted / denominator) >= observed - 1e-12
        iterations += 1
    p = exceed / iterations if exact else (exceed + 1) / (iterations + 1)
    return {**result, "rho": observed, "p_positive": p, "exact": exact, "n_permutations": iterations}
