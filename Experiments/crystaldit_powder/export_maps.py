"""Losslessly save every generated detector field before the deterministic 512×512 resize."""
from pathlib import Path
import argparse, json, zipfile
import numpy as np
import torch
from fit import OUT, CACHE
from generator import Generator

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    g=Generator()
    test=g.split=='test'; ids=g.labels[test]
    cond=tuple(item[ids] for item in g.condition([g.records[c] for c in g.classes]))
    cfg=json.loads((OUT/'selection.json').read_text())
    with zipfile.ZipFile(args.output,'w',zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        z.writestr('index.json',json.dumps(dict(keys=np.load(CACHE/'basis.npz')['keys'][test].tolist(),materials=[str(g.classes[i]) for i in ids],values='float32 on 250x480; bilinear interpolate(512x512,align_corners=False,antialias=True) reproduces the exact probability maps evaluated.')))
        for mode in ('cvae','dit'):
            for seed in [941,1429,2027,3221,4409]:
                native=g.draw(cond,seed,mode,*cfg[mode],native=True)
                if seed==941:
                    rendered=torch.nn.functional.interpolate(native[::6],(512,512),mode='bilinear',align_corners=False,antialias=True)
                    assert np.max(abs(rendered[:,0].numpy()-np.load(OUT/'maps.npz')[mode])) < 1e-6
                with z.open(f'{mode}/seed-{seed}.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,native[:,0].numpy())
if __name__=='__main__':main()
