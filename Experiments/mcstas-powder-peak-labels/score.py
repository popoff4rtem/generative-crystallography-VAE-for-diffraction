"""Estimate detection per Bragg line using a run with independent neutron histories."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


def score(stem, prob, events):
    ny, nx = prob.shape
    x, y, d, w = (events[k] for k in ('x','y','d','w'))
    angle = -170 + (x+.5)*(340/nx)
    selected = (abs(angle)>=60) & (abs(angle)<=165) & (w>0)
    ix = y[selected].astype(int)*nx+x[selected]
    w, d = w[selected], np.round(d[selected],5)

    def hist(indices, weights):
        return np.bincount(indices, weights=weights, minlength=prob.size).reshape(prob.shape)

    total = hist(ix,w)
    variance = hist(ix,w*w)
    sigma = (1.5*ny/250,1.5*nx/480)
    smooth_total = gaussian_filter(total,sigma)
    rows = []
    # Coincident powder families share a d-line. Include the independent background
    # and all competing lines in purity and Monte Carlo uncertainty estimates.
    for spacing in np.unique(d[d>=.65]):
        valid = d==spacing
        if valid.sum()<100:
            continue
        idx, weights = ix[valid],w[valid]
        line = hist(idx,weights)
        smooth = gaussian_filter(line,sigma)
        levels = smooth.ravel()[idx]
        order = np.argsort(levels)[::-1]
        cut = np.searchsorted(np.cumsum(weights[order]),.5*weights.sum())
        core = smooth >= levels[order[cut]]
        signal = line[core].sum()
        if not signal:
            continue
        snr = signal / np.sqrt(variance[core].sum())
        purity = signal / total[core].sum()
        if snr < 5 or purity < .6:
            continue
        fraction = line[core & (prob>=.8)].sum()/signal
        rows.append(dict(crystal=stem, d_A=spacing, intensity=weights.sum(), snr=snr,
                         purity=purity, core_p80_fraction=fraction, detected=fraction>=.5))
    # Background control: 80% or more of local independent-ray signal is non-Bragg.
    background = hist(ix[d==0],w[d==0])
    bg_zone = (smooth_total>0) & (gaussian_filter(background,sigma)>=.8*smooth_total)
    b = background[bg_zone].sum()
    fp = background[bg_zone & (prob>=.8)].sum()/b if b else np.nan
    return rows, fp


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('maps',type=Path)
    a.add_argument('events',type=Path)
    a.add_argument('out',type=Path)
    args = a.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    lines, totals = [],[]
    for path in sorted(args.maps.glob('*.pkl')):
        prob = pd.read_pickle(path).Matrix.iloc[0]
        events = np.load(args.events/(path.stem+'.npz'))
        if 'shape' in events:
            assert tuple(events['shape'])==prob.shape
        rows, fp = score(path.stem,prob,events)
        rows.sort(key=lambda r:r['intensity'])
        q = len(rows)//4
        for i,r in enumerate(rows):
            r['strength'] = 'weak' if i<q else ('strong' if i>=len(rows)-q else 'middle')
        lines.extend(rows)
        totals.append(dict(crystal=path.stem, tested=len(rows), found=sum(r['detected'] for r in rows),
                           weak=q, weak_found=sum(r['detected'] for r in rows[:q]),
                           strong=q,strong_found=sum(r['detected'] for r in rows[len(rows)-q:]),
                           background_p80=fp))
    pd.DataFrame(lines).to_csv(args.out/'lines.csv',index=False)
    frame = pd.DataFrame(totals)
    frame.to_csv(args.out/'by_structure.csv',index=False)
    print(frame.to_string(index=False),flush=True)
    print(frame.select_dtypes('number').drop(columns='background_p80').sum())


if __name__=='__main__':
    main()
