"""Draw the simulated and labeled maps and the peaks actually measured from the raw map."""
import argparse
import io
import json
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np


def read_member(shard, kind, key):
    with np.load(io.BytesIO(shard.extractfile(f'{kind}/{key}.npz').read()), allow_pickle=False) as data:
        return dict(data.items())


def render(raw, label, name, path):
    d = label['d_A']
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.7), constrained_layout=True,
                             gridspec_kw={'width_ratios':[1,1.35]})
    for ax, image, title, raw_map in [(axes[0,0],raw['I'],'Исходный монитор',True),
                                      (axes[1,0],label['target'],'Нормированная форма пиков',False)]:
        positive = image[image>0]
        top = float(np.quantile(positive,.995)) if raw_map and len(positive) else 1.
        ax.imshow(image, origin='lower', extent=(-170,170,.1,10.), aspect='auto',
                  interpolation='nearest', cmap='magma', norm=PowerNorm(.35 if raw_map else 1.,vmin=0,vmax=top))
        ax.set(title=title, xlabel='Горизонтальный угол, °',ylabel='Длина волны, Å')
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from d_intervals import geometry
    distance,bins=geometry(raw['I'].shape,bin_centers=True)
    mask=np.isfinite(distance)&(distance<=7.5)
    summed=np.bincount(bins[mask],weights=label['target'][mask],minlength=len(d))
    for ax,y,title in [(axes[0,1],label['I_sum'],'Свёртка исходной карты'),(axes[1,1],summed,'Свёртка размеченной карты')]:
        ax.plot(d,y,lw=.8,color='#214765')
        ax.set(xlim=(0,7.5),ylim=(0,None),xlabel='d, Å',ylabel='Сумма по каналу d',title=title)
        ax.axvspan(0,1,color='#26394b',alpha=.05)
        ax.grid(axis='y',alpha=.18)
    axes[0,1].scatter(label['peak_height_d_A'],label['peak_height_raw'],color='#d82129',s=14,zorder=3)
    fig.suptitle(f"{name}   ·   {int(label['peak_count'])} пиков",size=15)
    fig.savefig(path,dpi=130)
    plt.close(fig)


def main(args):
    args.output.mkdir(parents=True,exist_ok=True)
    for prefix,count in [('control',1),('ordered',3),('supplement',2),('main',4)]:
        files=sorted(args.input.glob(prefix+'-*.tar'))
        if not files:continue
        with tarfile.open(files[0]) as shard:
            rows=[json.loads(line) for line in shard.extractfile('index.jsonl')]
            for row in rows[:count]:
                key=row['record_key']
                filename=key.replace('/','_')+'.png'
                render(read_member(shard,'raw',key),read_member(shard,'labels',key),
                       row['formula']+'  ·  '+row['phase'],args.output/filename)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    main(p.parse_args())
