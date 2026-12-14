"""CPU/GPU inference from one normalized 2D powder diffraction map."""
import argparse
from pathlib import Path
import numpy as np
import torch
from cell_tokens import RUN,edit_scale,load_trial,lengths_angles,lattice,posterior


def predict(x,arm,factors,operator="direct"):
    if arm=='probe_serial':
        vae,head=load_trial('control',x.device,serial=True)
    else:
        vae,head=load_trial(arm,x.device)
    with torch.no_grad():
        mu,_=posterior(vae,x)
        q=head.decode(head(mu))
        cell=lengths_angles(q)
        vectors=lattice(q)
    source=mu.expand(len(factors),-1,-1,-1)
    if operator=='direct':
        z,goal=edit_scale(head,source,factors)
    else:
        if arm!='parallel':raise ValueError("Both paired models need the parallel VAE")
        from paired import load_action,change,target
        mover=load_action(RUN/(operator+'.pt'),x.device)
        with torch.no_grad():
            z=change(mover,source,factors)
            goal=target(head,source,factors)
    with torch.no_grad():
        read=head.decode(head(z))
        decoded=vae.decode(z).clamp(0,1)
        roundtrip=head.decode(head(posterior(vae,decoded)[0]))
    out=dict(initial_cell=cell,lattice_A=vectors,lattice_tokens_mp20=vectors/46.7425,
             edit_factor=factors,goal_cell=lengths_angles(head.decode(goal)),
             edited_readout=lengths_angles(read),reencoded_readout=lengths_angles(roundtrip),
             maps=decoded[:,0],latent=z)
    return {k:v.detach().cpu().numpy() for k,v in out.items()}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--arm',choices=['control','probe_serial','parallel','serial','strong'],default='parallel')
    p.add_argument('--device',default='cpu')
    p.add_argument('--operator',choices=['direct','paired','paired_readout'],default='direct')
    p.add_argument('--scale',type=float,nargs='+',default=[1.])
    args=p.parse_args()
    if args.input.resolve()==args.output.resolve():p.error('Choose a distinct output file')
    with np.load(args.input) as s:x=s['shape_map'].astype('f')
    if x.shape!=(512,512) or not np.isfinite(x).all() or x.max()>1 or x.min()<0 or x.max()==0:
        p.error('Expected a nonempty 512 x 512 shape_map normalized to [0,1]')
    if not all(.96<=s<=1.04 for s in args.scale):p.error('Restrict edits to the evaluated +/-4% interval')
    inputs=torch.as_tensor(x,device=args.device)[None,None]
    out=predict(inputs,args.arm,inputs.new_tensor(args.scale),args.operator)
    np.savez_compressed(args.output,arm=args.arm,operator=args.operator,**out)
    print('Estimated a,b,c (angstroms), alpha,beta,gamma (degrees)',out['initial_cell'].round(3))
    print('Lattice vectors, angstroms',out['lattice_A'].round(3))
    print('Experimental latent edit only. Check actual peak positions separately.')
