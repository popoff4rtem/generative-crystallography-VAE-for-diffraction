from pathlib import Path
import json,os
import numpy as np
import torch
from scipy.stats import spearmanr
from fit import OUT,BASE
from generator import scale_structure
from evaluate import Evaluator
from bragg_profile import last_line

def main():
    torch.set_num_threads(4);e=Evaluator()
    split='novel' if 'novel' in e.g.split else 'test'
    e.prep(split)
    cfg=json.loads((Path(os.environ.get('POWDER_MAIN_SELECTION',BASE/'strong'))/'selection.json').read_text())['dit']
    records=[e.g.records[e.g.classes[i]] for i in e.y]
    data={}
    for scale in [.95,1.,1.05]:
        cond=e.g.condition([scale_structure(r,scale) for r in records]);pred=e.g.draw(cond,941,'dit',*cfg)
        data[scale]=np.array([last_line(im) or np.nan for im in pred.numpy()])
        if scale==1:
            result={'n':len(records),'quality':e.metrics(pred)}
            ims=pred.numpy()[:,0];p=ims.reshape(len(records)//6,6,-1)
            result['generated_within_material_pixel_variance']=float(p.var(1).mean())
            result['real_within_material_pixel_variance_512']=float(torch.nn.functional.interpolate(e.ref,(512,512),mode='bilinear',align_corners=False).reshape(len(records)//6,6,-1).var(1,unbiased=False).mean())
    ids=np.array([r['map_evidence'] for r in records]);obs=np.array([last_line(im) or np.nan for im in e.ref.numpy()])
    ref=np.array([max(p['d_A'] for p in r['reflections']) for r in records])
    for name,vals in [('real',obs),('generated',data[1.])]:
        valid=ids & np.isfinite(vals)
        result[name+'_matched_edges']=dict(eligible=int(ids.sum()),detected=int(valid.sum()),median_abs_error_A=float(np.median(abs(vals[valid]-ref[valid]))),within_point15_A=float(np.mean(abs(vals[valid]-ref[valid])<=.15)))
    slope=(data[1.05]-data[.95])/.1; ok=ids & np.isfinite(slope)
    result['dilation']=dict(n=int(ok.sum()),median_observed_over_expected=float(np.median(slope[ok]/ref[ok])),increasing=float(np.mean(slope[ok]>0)))
    # Permute complete material records while preserving the reference order and the noise seed.
    swap=np.roll(np.arange(len(e.y)),6)
    result['permuted_condition']=e.metrics(e.g.draw(e.g.condition([records[i] for i in swap]),941,'dit',*cfg))
    (OUT/'physical-response.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
