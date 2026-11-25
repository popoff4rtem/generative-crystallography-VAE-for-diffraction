"""Per-image square-grid metrics; classifier weights must come from real diffraction data."""
import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score, silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import kneighbors_graph
from torch.utils.data import DataLoader
from torchmetrics.functional.image import structural_similarity_index_measure
from torchvision.models import resnet18


def load_classifier(path, n_classes):
    net = resnet18(weights=None)
    net.conv1 = torch.nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    net.fc = torch.nn.Linear(512, n_classes)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.cuda().eval()


def mean_ci(values, seed):
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.concatenate([rng.choice(a, (100, len(a))).mean(axis=1) for _ in range(100)])
    return {"mean": float(a.mean()), "ci95": np.quantile(means, [.025, .975]).tolist()}


def frechet(real, generated):
    # Trace of square root of covariance product via singular values of the small cross-Gram.
    r, g = real.astype(float), generated.astype(float)
    delta = r.mean(0) - g.mean(0)
    r = (r - r.mean(0)) / np.sqrt(len(r) - 1)
    g = (g - g.mean(0)) / np.sqrt(len(g) - 1)
    return float(max(0., delta @ delta + (r*r).sum() + (g*g).sum()
                     - 2*np.linalg.svd(r @ g.T, compute_uv=False).sum()))


def classifier_uncertainty(p, real, fake, y, seed):
    # The legacy FID notebook uses 300 independent bootstrap resamples per class.
    # Six examples per class on this split make the low-rank FID identity inexpensive.
    rng = np.random.default_rng(seed)
    logp = np.log(p)
    logp_terms = (p * logp).sum(1)
    is_scores = []
    for _ in range(10):
        indices = rng.integers(0, len(p), size=(100, len(p)))
        marginal = p[indices].mean(1)
        scores = np.exp(logp_terms[indices].mean(1) - (marginal*np.log(marginal)).sum(1))
        is_scores.extend(scores)
    per_class = {}
    for label in np.unique(y):
        r, g = real[y==label], fake[y==label]
        if min(len(r),len(g)) < 2:
            continue
        vals = [frechet(r[rng.integers(0,len(r),len(r))],g[rng.integers(0,len(g),len(g))])
                for _ in range(300)]
        per_class[str(int(label))] = dict(mean=float(np.mean(vals)),ci95=np.quantile(vals,[.025,.975]).tolist())
    return dict(resnet_score_bootstrap=dict(mean=float(np.mean(is_scores)), ci95=np.quantile(is_scores,[.025,.975]).tolist()),
                fid_bootstrap_by_label=per_class, mean_bootstrap_fid=float(np.mean([v["mean"] for v in per_class.values()])))


@torch.no_grad()
def evaluate(model, dataset, batch_size=8, seed=42, classifier=None, classifier_bootstrap=False):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size)
    generator = torch.Generator("cuda").manual_seed(seed)
    stats = {k: [] for k in ("recon_psnr", "recon_ssim", "prior_psnr", "prior_ssim")}
    embeddings, labels, features, generated_features, predictions = [], [], [], [], []
    total_mean = torch.zeros(4, device="cuda")
    total_second = torch.zeros_like(total_mean)
    real_predictions = []
    n_samples = 0
    if classifier is not None:
        feature_net = torch.nn.Sequential(*list(classifier.children())[:-1]).eval()
    for x, y, _ in loader:
        x, y = x.cuda(), y.cuda()
        with torch.autocast("cuda", torch.float16):
            mu, lv = model.encode(x, y)
            recon = model.decode(mu, y)
            noise = torch.randn(mu.shape, generator=generator, device="cuda")
            prior = getattr(model, "generate_from_noise", model.decode)(noise, y)
            if classifier is not None:
                native = dict(size=(250,480), mode='bilinear', align_corners=False, antialias=True)
                real_f = feature_net(torch.nn.functional.interpolate(x.float(), **native)).flatten(1)
                fake_f = feature_net(torch.nn.functional.interpolate(prior.float(), **native)).flatten(1)
                real_predictions.extend(classifier.fc(real_f).argmax(1).cpu().tolist())
                predictions.extend(classifier.fc(fake_f).float().softmax(1).cpu().numpy())
                features.extend(real_f.float().cpu().numpy())
                generated_features.extend(fake_f.float().cpu().numpy())
        mu, lv = mu.float(), lv.float()
        embeddings.extend(mu.mean((2, 3)).cpu().numpy())
        labels.extend(y.cpu().tolist())
        total_mean += mu.mean((2, 3)).sum(0)
        total_second += (mu.square() + lv.exp()).mean((2, 3)).sum(0)
        n_samples += len(x)
        target = ((x.float()+1)/2).clamp(0, 1)
        for name, raw in (("recon", recon), ("prior", prior)):
            pred = ((raw.float()+1)/2).clamp(0, 1)
            mse = (target-pred).square().mean((1, 2, 3))
            stats[name+"_psnr"].extend((-10*torch.log10(mse)).cpu().tolist())
            ssim = structural_similarity_index_measure(pred, target, data_range=1., reduction="none")
            stats[name+"_ssim"].extend(ssim.reshape(-1).cpu().tolist())
    emb, y = np.array(embeddings), np.array(labels)
    graph = kneighbors_graph(emb, min(5, len(emb)-1), include_self=False)
    mean = total_mean/n_samples
    std = (total_second/n_samples - mean.square()).clamp_min(0).sqrt()
    out = {k: mean_ci(v, seed) for k, v in stats.items()}
    out.update(n=n_samples, silhouette=float(silhouette_score(emb, y)),
               calinski_harabasz=float(calinski_harabasz_score(emb, y)),
               davies_bouldin=float(davies_bouldin_score(emb, y)),
               knn5_components=int(connected_components(graph, directed=False)[0]),
               posterior_channel_mean=mean.tolist(), posterior_channel_std=std.tolist())
    probe = LogisticRegression(max_iter=2000)
    counts = np.unique(y, return_counts=True)[1]
    if min(counts) >= 5:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        out["linear_probe_5fold"] = float(cross_val_score(probe, emb, y, cv=cv).mean())
    if len(y)*.3 >= len(counts) and min(counts) >= 2:
        a,b = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=seed)
        out["mi_proxy_70_30"] = float(probe.fit(emb[a], y[a]).score(emb[b], y[b]))
    if classifier is not None:
        pr, re, f1, _ = precision_recall_fscore_support(y, real_predictions, average="macro", zero_division=0)
        out["real_classifier"] = dict(accuracy=float(accuracy_score(y, real_predictions)), precision=float(pr), recall=float(re), f1=float(f1))
        p = np.asarray(predictions).clip(1e-12, 1)
        out["resnet_score"] = float(np.exp((p*(np.log(p)-np.log(p.mean(0)))).sum(1).mean()))
        r, g = np.asarray(features), np.asarray(generated_features)
        fid = {str(int(c)): frechet(r[y==c], g[y==c]) for c in np.unique(y) if (y==c).sum() > 1}
        out.update(fid_by_label=fid, mean_fid=float(np.mean(list(fid.values()))))
        if classifier_bootstrap:
            out.update(classifier_uncertainty(p.astype(float), r, g, y, seed))
    return out
