"""Frozen out-of-sample trajectories and a separate analytic detector-registration reference."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
from trajectory import read_series,load
from evaluate import native_quality
from model import DetectorBasis,MapVAE
from motion import registered_blend,registration,latent_path

def profile(x,bins,n):
    # Used only on finished detector maps, after all forward passes.
    ix=bins.ravel().expand(len(x),-1)
    values=x.new_zeros(len(x),n+1)
    values.scatter_add_(1,ix,x.flatten(1))
    weights=torch.bincount(bins.ravel(),minlength=n+1).clamp_min(1)
    return (values/weights)[...,1:].cpu().numpy()

def apices(x,d):
    ix=find_peaks(x,prominence=.30,height=.40,distance=2)[0]
    return d[ix[(d[ix]>=.55)&(d[ix]<=7.4)]]

def evaluate_frames(truth,output,d,bins):
    quality=native_quality(output,truth).cpu().numpy()
    profiles=profile(output,bins,len(d))
    targets=profile(truth,bins,len(d))
    summary=[]
    for (mse,ssim),ref,pred in zip(quality,targets,profiles):
        x,y=apices(ref,d),apices(pred,d)
        delta=np.abs(x[:,None]-y[None,:])
        a,b=linear_sum_assignment(np.where(delta<=.025,delta,1e4))
        ok=delta[a,b]<=.025
        summary.append([float(mse),float(ssim),len(x),len(y),int(ok.sum()),float(delta[a[ok],b[ok]].sum())])
    return np.asarray(summary)

def aggregate(values):
    rows=values.reshape(-1,6)
    count,pred,hits,error=rows[:,2:].sum(0)
    return dict(n=len(rows),psnr=float(-10*np.log10(max(1.e-14,rows[:,0].mean()))),ssim=float(rows[:,1].mean()),
                precision=float(hits/max(1,pred)),recall=float(hits/max(1,count)),matches=int(hits),
                mean_abs_d_A=float(error/max(hits,1)))

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    for arg in ('data','geometry','out'):parser.add_argument('--'+arg,type=Path,required=True)
    opt=parser.parse_args()
    root=opt.out.resolve()
    labels,bins,meta=read_series(root,'test',opt.geometry,opt.data)
    with np.load(opt.data/'shape-bank.npz') as z:d=z['d_A']
    basis=DetectorBasis.load(root/'basis.npz','cuda')
    weights={}
    for mode in ('plain','metric','path','split'):
        checkpoint=load(root/(mode+'.pt'))
        vae=MapVAE(checkpoint.get('cell_dims',0)).cuda().eval()
        vae.load_state_dict(checkpoint['model'])
        weights[mode]=(vae,checkpoint['mean'],checkpoint['sd'])
    records={};pictures={};ratios=[];tvals=[.25,.5,.75]
    for start in range(0,len(meta),8):
        batch=labels[start:start+8]
        images=batch[:,:,bins].unsqueeze(2)
        left,right=images[:,0],images[:,-1]
        truth=images[:,1:4].flatten(0,1)
        r,score=registration(left,right)
        ratios.extend(r.cpu().tolist())
        predictions={}
        predictions['blend']=torch.stack([(1-t)*left+t*right for t in tvals],1)
        predictions['registration']=torch.stack([registered_blend(left,right,r,t) for t in tvals],1)
        for mode,(model,mean,sd) in weights.items():
            mu=model.encode_image(images.flatten(0,1),basis,mean,sd)[0].reshape(len(batch),5,-1)
            z0,z1=mu[:,0],mu[:,-1]
            z=torch.stack([(1-t)*z0+t*z1 for t in tvals],1)
            def decode(codes):
                return model.decode_image(codes.flatten(0,1),basis,mean,sd).reshape(len(batch),3,1,512,512)
            predictions[mode]=decode(z)
            if mode=='split':
                # Diagnostic upper bound: use the actual intermediate cell codes and keep
                # the remaining source coordinates fixed. No such input is used in prediction.
                src=mu[:,2:3].expand(-1,3,-1)
                predictions['split_fixed']=decode(src)
                predictions['split_tail_only']=decode(torch.cat([src[:,:,:-12],mu[:,1:4,-12:]],-1))
            if mode=='path':
                predictions['reconstruction']=decode(mu[:,1:4])
                l=model.decode_image(z0,basis,mean,sd);h=model.decode_image(z1,basis,mean,sd)
                inferred,_=registration(l,h)
                curved=torch.stack([latent_path(model,basis,mean,sd,z0,z1,t,inferred) for t in tvals],1)
                predictions['curved']=decode(curved)
        for method,frames in predictions.items():
            values=evaluate_frames(truth,frames.flatten(0,1),d,bins)
            records.setdefault(method,[]).append(values.reshape(len(batch),3,-1))
        if start==0:
            pictures['truth']=images[:4,:,0].cpu().numpy().astype('f2')
            for name,p in predictions.items():pictures[name]=p[:4,:,0].cpu().numpy().astype('f2')
    records={m:np.concatenate(v) for m,v in records.items()}
    active=(labels.amax(-1)>0).all(1).cpu().numpy()
    out={}
    for axis in ['isotropic','a-only']:
        use=np.array([r['axis']==axis for r in meta])
        for title,mask in [(axis,use),(axis+'_nonempty',use&active)]:
            out[title]={name:aggregate(values[mask]) for name,values in records.items()}
            out[title]['n_structures']=int(mask.sum())
            rng=np.random.default_rng(9914)
            # Re-sample complete trajectories rather than treating frames of one compound as independent.
            groups=np.flatnonzero(mask)
            indices=rng.choice(groups,size=(2000,len(groups)),replace=True)
            out[title]['paired_delta_ssim']={}
            for name,base in [('split','plain'),('metric','plain'),('path','metric'),('curved','path'),('curved','registration')]:
                dif=(records[name][:,:,1]-records[base][:,:,1]).mean(1)
                estimates=dif[indices].mean(1)
                out[title]['paired_delta_ssim'][name+'-vs-'+base]=[float(dif[mask].mean()),*np.quantile(estimates,[.025,.975]).tolist()]
    (root/'strain-test.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    np.savez_compressed(root/'strain-scores.npz',metadata=json.dumps(meta),active=active,registration_ratios=ratios,
                        fields=['MSE','SSIM','true_n','pred_n','matches','sum_error_A'],**records)
    np.savez_compressed(root/'strain-examples.npz',**pictures)
    for axis in ('isotropic','a-only'):
        print(axis,{name:round(out[axis][name]['ssim'],4) for name in records},flush=True)
if __name__=='__main__':main()
