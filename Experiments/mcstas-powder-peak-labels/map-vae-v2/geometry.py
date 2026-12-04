"""Six continuous descriptors within a Niggli setting; training split controls all scales."""
import argparse
import gzip
import json
from pathlib import Path
import gemmi
import numpy as np

def descriptor(cell):
    g=gemmi.GruberVector(gemmi.UnitCell(*cell),'P',True)
    g.niggli_reduce()
    a,b,c,alpha,beta,gamma=g.get_cell().parameters
    return np.r_[np.log([a,b,c]),np.cos(np.deg2rad([alpha,beta,gamma]))]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    opt=p.parse_args()
    with gzip.open(opt.data/'conditions.jsonl.gz','rt') as f: rows={r['record_key']:r for r in map(json.loads,f)}
    with np.load(opt.data/'shape-bank.npz') as z:keys=z['record_key'][z['channel']=='I']
    cells=np.array([rows[k]['cell_A_deg'] for k in keys])
    split=np.array([rows[k]['split'] for k in keys])
    groups={s:{rows[k]['composition_key'] for k in keys[split==s]} for s in np.unique(split)}
    for a in groups:
        for b in groups:
            if a!=b:assert not groups[a].intersection(groups[b])
    q=np.array([descriptor(c) for c in cells]);tr=q[split=='train']
    np.savez_compressed(opt.out,keys=keys,split=split,cells=cells,physical=((q-tr.mean(0))/tr.std(0).clip(.01)).astype('f'),mean=tr.mean(0),scale=tr.std(0).clip(.01))
if __name__=='__main__':main()
