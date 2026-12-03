"""Access compact powder maps by split without decompressing the whole bank per sample."""
import gzip
import json
from pathlib import Path
import numpy as np


class PowderDataset:
    def __init__(self, directory, split, channel='I', require_peaks=False, with_profiles=False):
        if split not in ('train','validation','test','control') or channel not in ('I','I_magnetic'):
            raise ValueError('Unknown partition or signal channel')
        folder=Path(directory)
        with gzip.open(folder/'conditions.jsonl.gz','rt',encoding='utf-8') as f:
            self.conditions={r['record_key']:r for r in map(json.loads,f)}
        with np.load(folder/'shape-bank.npz',allow_pickle=False) as b:
            self.keys=b['record_key']
            self.bins=b['pixel_bin']
            self.shapes=b['shape']
            self.offsets=b['peak_offsets']
            self.d=b['peak_d_A']
            self.heights=b['peak_height_ratio']
            self.profile_d_A=b['d_A']
            channel_rows=np.flatnonzero(b['channel']==channel)
        self.rows=[i for i in channel_rows if self.conditions[self.keys[i]]['split']==split
                   and (not require_peaks or self.offsets[i+1]>self.offsets[i])]
        self.channel=channel
        self.profiles=None
        if with_profiles:
            with np.load(folder/'raw-profiles.npz',allow_pickle=False) as p:self.profiles=p['I_sum']

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        i=self.rows[index]
        key=str(self.keys[i])
        start,stop=self.offsets[i:i+2]
        condition=self.conditions[key]
        item=dict(record_key=key,channel=self.channel,target=self.shapes[i][self.bins],
                  condition=condition,cell_A_deg=np.array(condition['cell_A_deg'],dtype=np.float32),
                  peak_count=int(stop-start),peak_d_A=self.d[start:stop],
                  peak_height_ratio=self.heights[start:stop])
        if self.profiles is not None:item['I_sum']=self.profiles[i]
        return item
