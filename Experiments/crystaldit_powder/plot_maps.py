"""Draw detector maps on common probability, wavelength and angular scales."""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from fit import OUT

def sheet(path, names, indices, columns, labels):
    fig, axs = plt.subplots(len(indices), len(columns), squeeze=False,
                           figsize=(2.9*len(columns), 1.25*len(indices)+.75),layout='constrained')
    for i, ind in enumerate(indices):
        for j, data in enumerate(columns):
            ax = axs[i, j]
            ax.imshow(data[ind], vmin=0, vmax=1, cmap='magma', origin='lower', aspect='auto',
                      interpolation='nearest', extent=(-170,170,.1,10),rasterized=True)
            if i==0: ax.set_title(labels[j],fontsize=10)
            if j==0:
                ax.set_ylabel(f'{names[ind]}\nλ, Å',fontsize=9)
                ax.set_yticks([1,5,9])
            else: ax.set_yticks([])
            if i==len(indices)-1:
                ax.set_xticks([-150,0,150]);ax.set_xlabel('2θ, °',fontsize=8)
            else: ax.set_xticks([])
            ax.tick_params(labelsize=7,length=2)
    fig.savefig(path,dpi=150);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',type=Path);p.add_argument('--novel',action='store_true');a=p.parse_args()
    if a.novel:
        import json
        from evaluate import Evaluator
        from fit import BASE
        torch.set_num_threads(4);e=Evaluator();e.prep('novel')
        cfg=json.loads((BASE/'strong/selection.json').read_text())['dit']
        new=e.render('dit',cfg,941)[::6,0].numpy()
        labels=np.array(e.g.classes)[e.y[::6]]
        reference=e.ref[::6,0].numpy()
        np.savez_compressed(OUT/'example-maps.npz',classes=labels,reference=reference,dit=new)
        sheet(OUT/'maps.png',labels,range(len(labels)),[reference,new],['Тестовая карта','Генерация без обучения на фазе'])
        return
    d=np.load(OUT/'maps.npz');old=np.load(a.previous)
    assert np.array_equal(d['classes'],old['classes'])
    cols=[d['reference'],old['maps'],d['cvae'],d['dit']]
    labels=['Тестовая карта','Прежний cVAE + DiT','Физический cVAE','Физический cVAE + DiT']
    names=d['classes']
    sheet(OUT/'maps.png',names,[list(names).index(c) for c in ['Al','Ba','Cs','Mo']],cols,labels)
    for group in range(5):
        sheet(OUT/f'maps-{group+1}.png',names,range(6*group,6*group+6),cols,labels)
if __name__=='__main__':main()
