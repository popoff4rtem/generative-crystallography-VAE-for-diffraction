"""Blind image, geometry and within-composition tests; no physical input enters the network."""
import argparse
import io
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr, wasserstein_distance
from sklearn.manifold import TSNE
from sklearn.neighbors import kneighbors_graph, NearestNeighbors
from model import DetectorBasis,MapVAE,Z
from train import dataset

def native_quality(p,y):
    # Seven-by-seven valid uniform window; same convention as v1.
    def pool(x):return F.avg_pool2d(x,7,1)
    mp,my=pool(p),pool(y)
    cv=(pool(p*y)-mp*my)*(49/48)
    vs=(pool(p.square())-mp.square()+pool(y.square())-my.square())*(49/48)
    ssim=((2*mp*my+.0001)*(2*cv+.0009))/((mp.square()+my.square()+.0001)*(vs+.0009))
    return torch.stack([(p-y).square().mean((1,2,3)),ssim.mean((1,2,3))],1)

def aggregate(a):
    mse=float(a[:,0].mean())
    return dict(n=len(a),psnr=float(-10*np.log10(max(mse,1e-14))),ssim=float(a[:,1].mean()))

def summarize_latent(mu,lv,q,use):
    # Identical empty diffraction maps cannot identify their different cells.
    x=mu[use];q=q[use];rng=np.random.default_rng(921)
    pairs=rng.integers(len(x),size=(12000,2));pairs=pairs[pairs[:,0]!=pairs[:,1]]
    dist=lambda t:np.linalg.norm(t[pairs[:,0]]-t[pairs[:,1]],axis=1)
    dx,dq=dist(x),dist(q)
    near=NearestNeighbors(n_neighbors=10).fit(x).kneighbors(return_distance=False)
    random=rng.integers(len(x),size=near.shape)
    near_ratio=np.linalg.norm(q[:,None]-q[near],axis=-1).mean()/np.linalg.norm(q[:,None]-q[random],axis=-1).mean()
    graph=kneighbors_graph(x,10)
    n,lab=connected_components(graph.maximum(graph.T),directed=False)
    post=x+np.exp(.5*lv[use])*rng.normal(size=x.shape)
    direction=rng.normal(size=(x.shape[1],64));direction/=np.linalg.norm(direction,axis=0)
    proj=post@direction;normal=rng.normal(size=proj.shape)
    sw=lambda v:float(np.mean([wasserstein_distance(a,b) for a,b in zip(v.T,normal.T)]))
    return dict(rho=float(spearmanr(dx,dq).statistic),shuffle=float(spearmanr(dx,dist(q[rng.permutation(len(q))])).statistic),
          neighbor_physical_distance_ratio=float(near_ratio),knn_components=int(n),largest_component=float(np.bincount(lab).max()/len(x)),
          projected_w1=sw(proj),gaussian_floor=sw(rng.normal(size=proj.shape)),
          active_latent_dims=int((x.var(axis=0)>.01).sum()),posterior_mean_RMS=float(np.sqrt((post.mean(0)**2).mean())),
          posterior_marginal_sd_median=float(np.median(post.std(0))))

def control_test(model,basis,mean,sd,path,mode,summary,art):
    with np.load(path) as a:
        inp=torch.as_tensor(a['maps'],device='cuda').unsqueeze(1)
        meta=json.loads(str(a['metadata']))
    mus=model.encode_image(inp,basis,mean,sd)[0]
    recon=model.decode_image(mus,basis,mean,sd)
    rows=[]
    for cid,axis,seed in sorted({(m['id'],m['axis'],m['seed']) for m in meta}):
        ix=sorted((i for i,m in enumerate(meta) if (m['id'],m['axis'],m['seed'])==(cid,axis,seed)),key=lambda i:meta[i]['factor'])
        n=len(ix);t=torch.linspace(0,1,n,device='cuda')
        u=mus[ix];reference=inp[ix]
        predicted=model.decode_image(u[:1]*(1-t[:,None])+u[-1:] *t[:,None],basis,mean,sd)
        baseline=reference[:1]*(1-t[:,None,None,None])+reference[-1:]*t[:,None,None,None]
        # At intervening cells the model sees only the endpoint latents.
        opposite=[next(j for j,m in enumerate(meta) if m['id']==cid and m['axis']==axis and m['factor']==meta[i]['factor'] and m['seed']!=seed) for i in ix]
        split=slice(1,-1)
        quality=lambda v:aggregate(native_quality(v[split],reference[split]).cpu().numpy())
        delta=u[-1]-u[0]
        along=((u-u[0])@delta)/delta.square().sum().clamp_min(1e-12)
        denom=delta.norm().clamp_min(1e-9)
        off=(u-u[0]-along[:,None]*delta).norm(dim=1)/denom
        rows.append(dict(id=cid,formula=meta[ix[0]]['formula'],axis=axis,seed=seed,interpolation=quality(predicted),
                     pixel_crossfade=quality(baseline),reconstruction=quality(recon[ix]),repeat_noise=quality(inp[opposite]),
                     projected_fractions=along.cpu().tolist(),max_transverse_fraction=float(off.max()),
                     factors=[meta[i]['factor'] for i in ix],ref_peak_counts=[meta[i]['peaks'] for i in ix]))
        if seed==4111:
            key=mode+'_'+cid+'_'+axis
            art[key+'_reference']=reference[:,0].cpu().numpy().astype('f2')
            art[key+'_interp']=predicted[:,0].cpu().numpy().astype('f2')
            art[key+'_crossfade']=baseline[:,0].cpu().numpy().astype('f2')
    summary['strain_series']=rows

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    for arg in ('data','geometry','out','control'):parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--path-only',action='store_true')
    parser.add_argument('--split-only',action='store_true')
    opt=parser.parse_args();out=opt.out.resolve()
    keys,split,q,images=dataset(opt.data,opt.geometry)
    te=np.flatnonzero(split=='test')
    basis=DetectorBasis.load(out/'basis.npz','cuda')
    result={};art={};per={}
    with np.load(opt.geometry) as f:cells=f['cells']
    from inspect import signature
    iterkw={'max_iter':700} if 'max_iter' in signature(TSNE).parameters else {'n_iter':700}
    modes=('split',) if opt.split_only else (('path',) if opt.path_only else ('plain','metric'))
    for mode in modes:
        snap=torch.load(io.BytesIO((out/(mode+'.pt')).read_bytes()),map_location='cuda',weights_only=True)
        model=MapVAE(snap.get('cell_dims',0)).cuda().eval();model.load_state_dict(snap['model'])
        mean,sd=snap['mean'],snap['sd']
        vals=[];mu_all=[];lv_all=[];active=[];examples=[]
        for i in range(0,len(te),8):
            x=images(te[i:i+8]);mu,lv=model.encode_image(x,basis,mean,sd)
            pred=model.decode_image(mu,basis,mean,sd)
            vals.append(native_quality(pred,x).cpu().numpy());mu_all.append(mu.cpu().numpy());lv_all.append(lv.cpu().numpy())
            nonempty=(x.amax((1,2,3))>0);active.extend(nonempty.cpu().tolist())
            if len(examples)<3:
                for j in np.flatnonzero(nonempty.cpu().numpy())[:3-len(examples)]:
                    examples.append((keys[te[i+j]],x[j,0].cpu().numpy(),pred[j,0].cpu().numpy()))
        mu,lv,v=np.concatenate(mu_all),np.concatenate(lv_all),np.concatenate(vals)
        active=np.array(active);y=q[te].cpu().numpy()
        metrics=dict(epoch=snap['epoch'],all=aggregate(v),nonempty=aggregate(v[active]),empty=aggregate(v[~active]),
                     geometry_nonempty=summarize_latent(mu,lv,y,active),geometry_all=summarize_latent(mu,lv,y,np.ones(len(mu),bool)))
        if mode=='split':
            metrics['cell_block']=summarize_latent(mu[:,-12:],lv[:,-12:],y,active)
            metrics['remaining_block']=summarize_latent(mu[:,:-12],lv[:,:-12],y,active)
        sub=np.random.default_rng(8842).choice(np.flatnonzero(active),1000,replace=False)
        art[mode+'_tsne']=TSNE(n_components=2,perplexity=35,learning_rate='auto',init='pca',random_state=8842,**iterkw).fit_transform(mu[sub])
        art['tsne_cells']=cells[te[sub]]
        art['examples_key']=np.array([p[0] for p in examples])
        art['examples_true']=np.stack([p[1] for p in examples]).astype('f2')
        art[mode+'_examples']=np.stack([p[2] for p in examples]).astype('f2')
        per[mode]=v
        control_test(model,basis,mean,sd,opt.control,mode,metrics,art)
        result[mode]=metrics;print(mode,metrics['all'],metrics['geometry_nonempty'],flush=True)
    prefix='split-' if opt.split_only else ('path-' if opt.path_only else '')
    (out/(prefix+'test.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
    np.savez_compressed(out/(prefix+'figures.npz'),**art)
    np.savez_compressed(out/(prefix+'per-map.npz'),keys=keys[te],active=active,**per)
if __name__=='__main__':main()
