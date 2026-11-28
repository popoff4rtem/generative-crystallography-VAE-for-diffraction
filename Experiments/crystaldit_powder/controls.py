"""Evaluate how far fixed-structure and uncalibrated generators explain the known-phase scores."""
import json
import numpy as np
import torch

from evaluate import Evaluator
from fit import OUT

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    e=Evaluator()
    e.prep('test')
    cfg=json.loads((OUT/'selection.json').read_text())['dit']
    train_means=np.stack([np.asarray(e.target[(e.g.labels==i)&(e.g.split=='train')]).mean(0)
                          for i in range(len(e.g.classes))])
    x=torch.from_numpy(train_means[e.y]).unsqueeze(1)
    mean_map=torch.nn.functional.interpolate(x,(512,512),mode='bilinear',align_corners=False)
    scores={'per_material_training_mean':e.metrics(mean_map)}
    saved_bias=e.g.bias
    saved_rms=e.g.rms
    e.g.bias=torch.zeros_like(saved_bias)
    e.g.rms=torch.zeros_like(saved_rms)
    scores['physical_dit_without_empirical_residual']=e.metrics(e.render('dit',cfg,941))
    e.g.bias=saved_bias
    e.g.rms=saved_rms
    scores['full_physical_dit']=e.metrics(e.render('dit',cfg,941))
    (OUT/'controls.json').write_text(json.dumps(scores,indent=2))

if __name__=='__main__':main()
