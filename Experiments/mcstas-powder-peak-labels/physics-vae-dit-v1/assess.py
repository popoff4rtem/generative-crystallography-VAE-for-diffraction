"""Blind held-out tests. All predictions (including number of summits) come from the latent."""
import argparse
import io
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr, wasserstein_distance
from powder import Bank,VAE,DiT,NT,NZ,natural,sample
from reflect_dit import ReflectionDiT

def to_numpy(x):
    return x.detach().cpu().numpy()

def apices(shape,score,height,count):
    count=int(np.clip(np.rint(np.expm1(np.clip(count,0,6))),0,len(shape)))
    candidates=find_peaks(score,distance=2)[0]
    idx=np.sort(candidates[np.argsort(-score[candidates])[:count]])
    ratios=height[idx]
    return idx,ratios/max(ratios.max(initial=0),1e-8)

def restore(shape,idx,ratios,occupancy):
    summed=np.zeros_like(shape)
    if len(idx):
        cuts=[0]+[int(i+np.argmin(shape[i:j+1]))+1 for i,j in zip(idx[:-1],idx[1:])]+[len(shape)]
        cuts=np.clip(cuts,[0,*list(idx[:-1]+1),0],[len(shape),*list(idx[1:]),len(shape)])
        for k,r,i,j in zip(idx,ratios,cuts[:-1],cuts[1:]):
            summed[i:j]=np.minimum(shape[i:j]/max(shape[k],1e-6),1)*r
    per_pixel=np.divide(summed,occupancy,out=np.zeros_like(summed),where=occupancy>0)
    return summed,per_pixel

def image_metric(shape,true,bins):
    def image(p):return F.pad(p,(1,0))[:,bins].unsqueeze(1)
    def mean(a):return F.avg_pool2d(a,7,1)
    results=[]
    for p,q in zip(shape.split(8),true.split(8)):
        x,y=image(p),image(q)
        mx,my=mean(x),mean(y)
        vx=(mean(x*x)-mx*mx)*(49/48)
        vy=(mean(y*y)-my*my)*(49/48)
        cov=(mean(x*y)-mx*my)*(49/48)
        ss=((2*mx*my+.0001)*(2*cov+.0009))/((mx.square()+my.square()+.0001)*(vx+vy+.0009))
        mse=(x-y).square().mean((1,2,3))
        results.append(torch.stack([mse,ss.mean((1,2,3))],1))
    return to_numpy(torch.cat(results))

def pair_scores(true_d,true_r,idx,r,d):
    if not len(idx) or not len(true_d):return 0,0.,0.
    distance=np.abs(d[idx,None]-true_d[None,:])
    # Maximize accepted pair count, then minimize accepted distance.
    row,col=linear_sum_assignment(np.where(distance<=.025,distance,1e3))
    keep=distance[row,col]<=.025
    row,col=row[keep],col[keep]
    return len(row),abs(r[row]-true_r[col]).sum(),distance[row,col].sum()

def property_metrics(p,q):
    err=(p-q)
    return dict(mae=np.mean(abs(err),axis=0).tolist(),
                r2=(1-(err**2).sum(0)/((q-q.mean(0))**2).sum(0)).tolist())

def load_models(out):
    def load(file,model):
        path=(out/(file+'-best.pt')).resolve()
        snap=torch.load(io.BytesIO(path.read_bytes()),map_location='cuda',weights_only=True)
        model=model.cuda().eval()
        model.load_state_dict(snap['model'])
        return model,snap
    vae,_=load('vae',VAE())
    dit,plain=load('dit',DiT())
    ref,reflect=load('reflect',ReflectionDiT())
    return vae,dit,ref,plain,reflect

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    for arg in ('data','out','sticks'):p.add_argument('--'+arg,required=True)
    args=p.parse_args()
    out=Path(args.out).resolve()
    result=out/'results'
    result.mkdir(exist_ok=True)
    torch.manual_seed(20261204)
    torch.set_float32_matmul_precision('high')
    bank=Bank(args.data,'cuda')
    vae,dit,ref,plain,reflect=load_models(out)
    with np.load(io.BytesIO(Path(args.sticks).resolve().read_bytes())) as f:
        assert np.array_equal(f['keys'],bank.keys)
        grid=torch.as_tensor(f['grid'],device='cuda').float()/255
        lines=torch.as_tensor(f['tokens'],device='cuda')
    bins=torch.as_tensor(bank.bins.astype('int64'),device='cuda')
    occ=np.bincount(bank.bins.ravel(),minlength=len(bank.d)+1)[1:]
    ids=bank.split['test']
    true_profiles=to_numpy(bank.data['shape'][ids])
    raw=to_numpy(bank.data['raw'][ids])
    ntrue=np.array([len(bank.truth[k][0]) for k in ids])
    means=bank.data['shape'][bank.split['train']].mean(0)
    fixed=np.random.default_rng(108).permutation(ids)
    example_positions=np.random.default_rng(1701).choice(np.flatnonzero(ntrue>0),6,replace=False)
    examples=dict(d=bank.d,bin=bank.bins,keys=bank.keys[ids[example_positions]],true=true_profiles[example_positions],raw=raw[example_positions])
    metrics={}
    sample_fields=['mse','ssim','count','matched','height_error_sum','d_error_sum','raw_mse','restored_mse','predicted_n']
    allstats={}
    for mode in ('zeros','train_mean','vae','shape_only','structure','reflections','shuffled'):
        chunks=[]
        exemplars=[]
        physical=[]
        for j in range(0,len(ids),32):
            idx=ids[j:j+32]
            target=bank.data['shape'][idx]
            if mode in ('zeros','train_mean'):
                pred=target.new_zeros(target.shape) if mode=='zeros' else means.expand_as(target)
                chunks.append(image_metric(pred,target,bins))
                continue
            if mode in ('vae','shape_only'):
                obs=bank.data['raw'][idx]
                mu,_=vae.encode(target,obs if mode=='vae' else torch.zeros_like(obs))
                z=mu
            else:
                ci=fixed[j:j+len(idx)] if mode=='shuffled' else idx
                gen=torch.Generator(device='cuda').manual_seed(42000+j)
                noise=torch.randn((len(idx),NT+1,NZ),device='cuda',generator=gen)
                g,s=bank.data['global'][ci],bank.data['sites'][ci]
                if mode=='structure':z=sample(dit,g,s,plain['mean'],plain['std'],noise)
                else:
                    fn=lambda x,t,g,s:ref(x,t,g,s,grid[ci],lines[ci])
                    z=sample(fn,g,s,reflect['mean'],reflect['std'],noise)
            scores,properties,counts=vae.decode(z)
            decoded=to_numpy(scores.sigmoid())
            counts=to_numpy(counts)
            physical.append(to_numpy(properties))
            im=image_metric(scores[:,0].sigmoid(),target,bins)
            sv=[]
            for n,(s,pr,sc,h) in enumerate(decoded):
                k=idx[n]
                apex,ratio=apices(s,sc,h,counts[n])
                profile,perpix=restore(s,apex,ratio,occ)
                nd,nr=bank.truth[k]
                matches,he,de=pair_scores(nd,nr,apex,ratio,bank.d)
                sv.append([abs(len(apex)-len(nd)),matches,he,de,((raw[j+n]-pr)**2).mean(),((raw[j+n]-profile)**2).mean(),len(apex)])
                if j+n in example_positions:
                    exemplars.append((j+n,np.stack([s,pr,profile,perpix])))
            chunks.append(np.column_stack([im,sv]))
        vals=np.concatenate(chunks)
        allstats[mode]=vals
        metrics[mode]={}
        for name,sel in [('all',np.ones(len(ids),bool)),('nonempty',ntrue>0),('empty',ntrue==0)]:
            v=vals[sel]
            a=dict(n=len(v),psnr_db=float(-10*np.log10(v[:,0].mean())) if v[:,0].mean()>0 else None,ssim=float(v[:,1].mean()))
            if v.shape[1]>2:
                tp=v[:,3].sum()
                a.update(count_mae=v[:,2].mean(),precision=tp/max(v[:,8].sum(),1),recall=tp/max(ntrue[sel].sum(),1),matched_ratio_mae=v[:,4].sum()/max(tp,1),matched_d_mae_A=v[:,5].sum()/max(tp,1),raw_profile_rmse=np.sqrt(v[:,6].mean()),restored_profile_rmse=np.sqrt(v[:,7].mean()))
            metrics[mode][name]=a
        if physical:
            truth=natural(to_numpy(bank.data['phys'][ids])*bank.scale+bank.mean)
            values=natural(np.concatenate(physical)*bank.scale+bank.mean)
            metrics[mode]['inverse_or_generated']=property_metrics(values,truth)
            examples[mode]=np.stack([dict(exemplars)[k] for k in example_positions])
        print(mode,metrics[mode]['all'],flush=True)
    metrics['inverse_train_mean']=property_metrics(np.tile(natural(to_numpy(bank.data['phys'][bank.split['train']])*bank.scale+bank.mean).mean(0),(len(ids),1)),truth)
    latent_geometry(bank,vae,ids,metrics,examples)
    with (result/'metrics.json').open('w') as f:json.dump(metrics,f,indent=2,allow_nan=False)
    np.savez_compressed(result/'test-metrics.npz',keys=bank.keys[ids],ntrue=ntrue,fields=sample_fields,**allstats)
    np.savez_compressed(result/'examples.npz',**examples)

def latent_geometry(bank,vae,ids,metrics,ex):
    from sklearn.manifold import TSNE
    from sklearn.neighbors import kneighbors_graph
    mus=[];lvs=[]
    for chunk in np.array_split(ids,18):
        mu,lv=vae.encode(bank.data['shape'][chunk],bank.data['raw'][chunk])
        mus.append(to_numpy(mu));lvs.append(to_numpy(lv))
    m,lv=np.concatenate(mus),np.concatenate(lvs)
    rng=np.random.default_rng(2026)
    x=m.reshape(len(m),-1)
    q=to_numpy(bank.data['phys'][ids])
    pairs=rng.integers(0,len(x),(12000,2))
    pairs=pairs[pairs[:,0]!=pairs[:,1]]
    def distances(a):return np.linalg.norm(a[pairs[:,0]]-a[pairs[:,1]],axis=1)
    posterior=(m+np.exp(lv/2)*rng.normal(size=m.shape)).reshape(x.shape)
    directions=rng.normal(size=(x.shape[1],64)); directions/=np.linalg.norm(directions,axis=0)
    proj=posterior@directions
    normal=rng.normal(size=proj.shape)
    def sw(a):return float(np.mean([wasserstein_distance(a[:,i],normal[:,i]) for i in range(a.shape[1])]))
    graph=kneighbors_graph(x,10,include_self=False)
    ncomp,labels=connected_components(graph.maximum(graph.T),directed=False)
    metrics['latent']=dict(full_distance_spearman=float(spearmanr(distances(x),distances(q)).statistic),
        global_distance_spearman=float(spearmanr(distances(m[:,0]),distances(q)).statistic),
        shuffled_distance_spearman=float(spearmanr(distances(x),distances(q[rng.permutation(len(q))])).statistic),
        knn10_components=int(ncomp),knn10_largest_fraction=float(np.bincount(labels).max()/len(labels)),
        sliced_wasserstein_posterior=sw(proj),gaussian_sampling_floor=sw(rng.normal(size=proj.shape)),
        posterior_mean_rms=float(np.mean(posterior.mean(0)**2)**.5),posterior_sd_median=float(np.median(posterior.std(0))))
    import inspect
    sub=rng.choice(len(x),min(1200,len(x)),replace=False)
    kw={'max_iter':700} if 'max_iter' in inspect.signature(TSNE).parameters else {'n_iter':700}
    ex['tsne']=TSNE(n_components=2,perplexity=35,learning_rate='auto',init='pca',random_state=2026,**kw).fit_transform(x[sub])
    ex['tsne_physical']=natural(q[sub]*bank.scale+bank.mean)
    ex['tsne_count']=to_numpy(bank.data['count'][ids[sub]])
    # Deterministic examples near volume quartiles; neither sample is MnO.
    eligible=np.flatnonzero(to_numpy(bank.data['count'][ids])>5)
    order=eligible[np.argsort(q[eligible,-1])]
    left,right=order[len(order)//4],order[3*len(order)//4]
    t=np.linspace(0,1,11,dtype=np.float32)
    path=m[left][None]*(1-t[:,None,None])+m[right][None]*t[:,None,None]
    scores,phys,c=vae.decode(torch.as_tensor(path,device='cuda'))
    ex['interp_shape']=to_numpy(scores[:,0].sigmoid())
    ex['interp_phys']=natural(to_numpy(phys)*bank.scale+bank.mean)
    ex['interp_keys']=bank.keys[ids[[left,right]]]
    ex['interp_true_phys']=natural(q[[left,right]]*bank.scale+bank.mean)
if __name__=='__main__':main()
