"""Fit a continuous family of forward maps in frozen VAE coordinates, without a second endpoint."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import DetectorBasis,MapVAE,Z
from motion import scale_detector,action
from trajectory import read_series,load
from train import dataset
from compare import evaluate_frames,aggregate

# Synthetic dilations on the train images. No intermediate test fields or widths are used in fitting.
GRID=np.linspace(-.06,.06,13)
def fit_operator(x,y,ridge):
    a=F.pad(x.double(),(0,1),value=1)
    target=(y-x).double()
    gram=a.T@a
    penalty=torch.eye(gram.shape[0],device=x.device,dtype=a.dtype)*len(a)*ridge
    return torch.linalg.solve(gram+penalty,a.T@target).float()

def get_maps(directory,group,options):
    labels,bins,meta=read_series(directory,group,options.geometry,options.data)
    return labels,bins,np.array([m['axis'] for m in meta]),meta

def chunks(items):
    for first in range(0,len(items),32):yield items[first:first+32]

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    for arg in ('data','geometry','out'):parser.add_argument('--'+arg,type=Path,required=True)
    opt=parser.parse_args()
    directory=opt.out.resolve()
    keys,split,phys,images=dataset(opt.data,opt.geometry)
    basis=DetectorBasis.load(directory/'basis.npz','cuda')
    with np.load(opt.data/'shape-bank.npz') as data:d=data['d_A']
    records=load(directory/'coeff.pt')
    live=records['active'].cpu().numpy()
    train_ids=np.random.default_rng(12871).choice(np.flatnonzero((split=='train')&live),3072,replace=False)
    print(torch.cuda.get_device_name(),len(train_ids),'source maps',flush=True)
    ckpts={}
    for mode in ('plain','metric','path','split'):
        state=load(directory/(mode+'.pt'))
        model=MapVAE(state.get('cell_dims',0)).cuda().eval()
        model.load_state_dict(state['model'])
        ckpts[mode]=(model,state['mean'],state['sd'])
    # Learn from physically motivated translations in detector coordinates. The final action sees only z.
    originals=records['coeff'][train_ids]
    dictionary={mode:[] for mode in ckpts}
    for eps in GRID:
        if abs(eps)<1e-8:
            for mode in ckpts:dictionary[mode].append(torch.zeros(Z+1,Z,device='cuda'))
            continue
        warped=[]
        for indices in chunks(train_ids):
            m=images(indices)
            scale=m.new_full((len(m),),1+float(eps))
            moved=scale_detector(m,scale)
            warped.append(basis.analyze(moved))
        shifted=torch.cat(warped)
        for mode,(vae,mean,sd) in ckpts.items():
            z0=vae.posterior((originals-mean)/sd)[0]
            z1=vae.posterior((shifted-mean)/sd)[0]
            dictionary[mode].append(fit_operator(z0,z1,.004))
        print('strain',round(float(eps),3),flush=True)
    dictionary={key:torch.stack(value) for key,value in dictionary.items()}
    # A one-axis distortion splits and shifts different reflections differently. Estimate only its
    # average transfer as a mixture of the train-fitted isotropic actions. Tune by validation maps.
    lab,bins,axes,meta=get_maps(directory,'validation',opt)
    folds={}
    for mode,(model,mean,sd) in ckpts.items():
        active=(lab.amax(-1)>0).all(1).cpu().numpy()
        selected=np.flatnonzero((axes=='a-only')&active)
        coeff=basis.analyze(lab[selected,2][:,bins].unsqueeze(1))
        z0=model.posterior((coeff-mean)/sd)[0]
        costs=[]
        fractions=torch.linspace(0,1,11,device='cuda')
        tag=[-.04,-.02,.02,.04]
        errors=[]
        for index,step in zip([0,1,3,4],tag):
            goal=basis.analyze(lab[selected,index][:,bins].unsqueeze(1))
            candidates=torch.stack([action(z0,step*float(f),dictionary[mode]) for f in fractions])
            rec=model.coefficients(candidates.flatten(0,1)).reshape(len(fractions),len(z0),-1)*sd+mean
            errors.append((rec-goal).square().mean((1,2)))
        costs=torch.stack(errors).mean(0)
        folds[mode]=float(fractions[costs.argmin()])
    torch.save(dict(weights=dictionary,fractions=folds),directory/'operators.pt')
    np.savez_compressed(directory/'operator-train-keys.npz',keys=keys[train_ids])
    print('validation fraction',folds,flush=True)
    # This evaluates four maps per material (all noncentral strains), with only the central map as input.
    lab,bins,axes,meta=get_maps(directory,'test',opt)
    active=(lab.amax(-1)>0).all(1).cpu().numpy()
    records={};pictures={}
    for start in range(0,len(lab),8):
        batch=lab[start:start+8]
        maps=batch[:,:,bins].unsqueeze(2)
        original=maps[:,2]
        goal=maps[:,[0,1,3,4]].flatten(0,1)
        methods={'static':original[:,None].expand(-1,4,-1,-1,-1)}
        masks=torch.tensor(axes[start:start+len(batch)]=='isotropic',device='cuda')[:,None]
        for mode,(model,mean,sd) in ckpts.items():
            z=model.encode_image(original,basis,mean,sd)[0]
            outputs=[]
            for e in tag:
                iso=action(z,e,dictionary[mode])
                one=action(z,e*folds[mode],dictionary[mode])
                outputs.append(model.decode_image(torch.where(masks,iso,one),basis,mean,sd))
            methods[mode]=torch.stack(outputs,1)
        # Match the validation-chosen strain fraction of the metric model in the image-space baseline.
        methods['direct']=torch.stack([scale_detector(original,1+e*torch.where(masks[:,0],1.,folds['metric'])) for e in tag],1)
        for name,value in methods.items():
            values=evaluate_frames(goal,value.flatten(0,1),d,bins)
            records.setdefault(name,[]).append(values.reshape(len(batch),4,-1))
        if start==0:
            pictures['truth']=maps[:4,:,0].cpu().numpy().astype('f2')
            for name,value in methods.items():pictures[name]=value[:4,:,0].cpu().numpy().astype('f2')
    records={m:np.concatenate(v) for m,v in records.items()}
    result={'fraction':folds}
    for axis in ['isotropic','a-only']:
        for title,mask in [(axis,axes==axis),(axis+'_nonempty',(axes==axis)&active)]:
            v={name:aggregate(value[mask]) for name,value in records.items()}
            v['n_structures']=int(mask.sum())
            rng=np.random.default_rng(2027)
            indices=rng.choice(np.flatnonzero(mask),size=(2000,int(mask.sum())),replace=True)
            v['paired_delta_ssim']={}
            for method,baseline in [('metric','static'),('metric','direct'),('metric','plain'),('path','metric'),('plain','direct'),('split','plain')]:
                delta=(records[method][:,:,1]-records[baseline][:,:,1]).mean(1)
                lo,hi=np.quantile(delta[indices].mean(1),[.025,.975])
                v['paired_delta_ssim'][method+'-vs-'+baseline]=[float(delta[mask].mean()),float(lo),float(hi)]
            result[title]=v
            print(title,{k:round(v[k]['ssim'],4) for k in records},flush=True)
    (directory/'one-map.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    np.savez_compressed(directory/'one-map-scores.npz',metadata=json.dumps(meta),active=active,fields=['MSE','SSIM','true_n','pred_n','matches','sum_error_A'],**records)
    np.savez_compressed(directory/'one-map-examples.npz',**pictures)
if __name__=='__main__':main()
