"""Paired compound bootstrap, rescoring archived and current maps in one implementation."""
import argparse
import io
import json
import zipfile

import numpy as np
import torch

from evaluate import Evaluator
from fit import CACHE, OUT


def resnet_score(p):
    return np.exp(np.mean(np.sum(p * (np.log(p) - np.log(p.mean(axis=-2, keepdims=True))), axis=-1), axis=-1))


@torch.inference_mode()
def compare(archive):
    torch.set_num_threads(4)
    evaluator = Evaluator()
    evaluator.prep('test')
    keys = np.load(CACHE / 'basis.npz')['keys'][evaluator.g.split == 'test'].tolist()
    cfg = json.loads((OUT / 'selection.json').read_text())['dit']
    seeds = [941, 1429, 2027, 3221, 4409]
    rng = np.random.default_rng(262)
    nclass = len(evaluator.g.classes)
    draws = rng.integers(nclass, size=(2000, nclass))
    sets = np.stack([np.flatnonzero(evaluator.y == i) for i in range(nclass)])
    within = rng.integers(sets.shape[1], size=(len(draws), nclass, sets.shape[1]))
    score_rows = sets[np.arange(nclass)[None,:,None],within].reshape(len(draws), -1)
    differences = []
    by_seed = []
    with zipfile.ZipFile(archive) as release:
        assert json.loads(release.read('order.json'))['keys'] == keys
        for seed in seeds:
            files = sorted(n for n in release.namelist() if n.startswith(f'seed-{seed}/row-'))
            old = torch.from_numpy(np.concatenate([np.load(io.BytesIO(release.read(n))) for n in files]))[:, None]
            new = evaluator.render('dit', cfg, seed)
            bootstrap = []
            scores = []
            for batch in (old, new):
                result = evaluator.metrics(batch)
                class_scores = result.pop('per_class')
                fids = np.array([class_scores[c] for c in evaluator.g.classes])
                scores.append(result)
                group_means = evaluator.last_pixels[:, sets].mean(axis=-1)
                prob = evaluator.last_probs
                # Each resample includes whole materials and their six images, preserving the matched design.
                pooled_score = np.concatenate([resnet_score(prob[indices]) for indices in np.array_split(score_rows, 20)])
                bootstrap.append(np.vstack([group_means[:, draws].mean(-1), pooled_score, fids[draws].mean(-1)]))
            differences.append(bootstrap[1] - bootstrap[0])
            by_seed.append(dict(seed=seed, previous=scores[0], current=scores[1]))
    ci = np.quantile(np.mean(differences, axis=0), [.025, .975], axis=1)
    metrics = {}
    for i, name in enumerate(['psnr','ssim','score','fid']):
        old = np.mean([r['previous'][name] for r in by_seed])
        new = np.mean([r['current'][name] for r in by_seed])
        metrics[name] = dict(previous=old, current=new, difference=new-old, bootstrap_95=ci[:, i].tolist(), resampling='six maps within each of 30 fixed materials' if name=='score' else 'whole materials')
    (OUT / 'paired-comparison.json').write_text(json.dumps(dict(metrics=metrics, seeds=by_seed, compound_resamples=len(draws)), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive',help='all-generations-dit.zip from the previous release')
    compare(parser.parse_args().archive)
