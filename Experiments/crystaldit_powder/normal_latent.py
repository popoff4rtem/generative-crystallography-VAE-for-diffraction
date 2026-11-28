"""Train-only invertible latent transform and conditional diffusion on the transformed posterior."""
import json
import numpy as np
import torch
from scipy.special import ndtri
from fit import OUT,CACHE,ConditionalDiT,ConditionalVAE,schedule

class GaussianCoordinates:
    def __init__(self,file):
        p=np.load(file);self.mean=p['mean'];self.whitener=p['whitener'];self.inv=np.linalg.inv(self.whitener)
        self.rot=p['rot'];self.knots=p['knots'];self.levels=p['levels']
    @staticmethod
    def interp(x,k,v):
        y=np.interp(x,k,v)
        for mask,i,j in [(x<k[0],0,1),(x>k[-1],-1,-2)]:
            y[mask]=v[i]+(x[mask]-k[i])*(v[j]-v[i])/(k[j]-k[i])
        return y
    def transform(self,x):
        x=(np.asarray(x)-self.mean)@self.whitener
        for rot,k in zip(self.rot,self.knots):
            x=x@rot;x=np.column_stack([self.interp(col,kk,self.levels) for col,kk in zip(x.T,k.T)])
        return x.astype('float32')
    def inverse(self,x):
        for rot,k in reversed(list(zip(self.rot,self.knots))):
            x=np.column_stack([self.interp(col,self.levels,kk) for col,kk in zip(np.asarray(x).T,k.T)])@rot.T
        return (x@self.inv+self.mean).astype('float32')
    @classmethod
    def fit(cls,draws,file):
        mean=draws.mean(0);v,u=np.linalg.eigh(np.cov(draws.T));w=(u*(1/v.clip(1e-8)**.5))@u.T
        x=(draws-mean)@w
        q=np.linspace(.0002,.9998,257);levels=ndtri(q);rng=np.random.default_rng(914)
        rotations=[];knots=[]
        for i in range(5):
            rot=np.eye(x.shape[1]) if i==0 else np.linalg.qr(rng.standard_normal((x.shape[1],x.shape[1])))[0]
            x=x@rot;k=np.quantile(x,q,axis=0);assert np.all(np.diff(k,axis=0)>0)
            x=np.column_stack([cls.interp(col,kk,levels) for col,kk in zip(x.T,k.T)])
            rotations.append(rot);knots.append(k)
        np.savez(file,mean=mean,whitener=w,rot=rotations,knots=knots,levels=levels)
        return cls(file)

def main():
    torch.manual_seed(879);torch.set_num_threads(4)
    d=np.load(OUT/'latent.npz');tr=np.flatnonzero(d['split']=='train');va=np.flatnonzero(d['split']=='val')
    rng=np.random.default_rng(706);mu=d['mu'];sd=np.exp(.5*d['logvar']);labels=d['labels']
    def draw(indices,n):
        ix=rng.choice(indices,n);x=mu[ix]+rng.normal(size=mu[ix].shape)*sd[ix]
        return x,torch.tensor(labels[ix])
    train,y=draw(tr,65536);flow=GaussianCoordinates.fit(train,OUT/'coordinate-transform.npz')
    X=torch.from_numpy(flow.transform(train));vx,vy=draw(va,2048);V=torch.from_numpy(flow.transform(vx))
    assert np.max(np.abs(flow.inverse(V)-vx))<.0001
    net=ConditionalVAE();net.load_state_dict(torch.load(OUT/'cvae.pt',weights_only=True));net.eval()
    ctx=net.struct(torch.tensor(np.load(CACHE/'basis.npz')['tokens'])).detach()
    dit=ConditionalDiT();opt=torch.optim.AdamW(dit.parameters(),lr=.0006);a=schedule()
    tt=torch.randint(1,65,(len(V),));ve=torch.randn_like(V);best=np.inf
    for j in range(2401):
        ids=torch.randint(len(X),(128,));z=X[ids];t=torch.randint(1,65,(len(z),));eps=torch.randn_like(z)
        aa=a[t,None].sqrt();bb=(1-a[t,None]).sqrt();loss=(dit(aa*z+bb*eps,t,ctx[y[ids]])-(aa*eps-bb*z)).square().mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(dit.parameters(),3);opt.step()
        if j%100==0:
            with torch.no_grad():
                aa=a[tt,None].sqrt();bb=(1-a[tt,None]).sqrt()
                score=float((dit(aa*V+bb*ve,tt,ctx[vy])-(aa*ve-bb*V)).square().mean())
                if score<best:
                    best=score;torch.save(dit.state_dict(),OUT/'physical-dit.pt')
                with (OUT/'training.tsv').open('a') as f:print('gaussianized_dit',j,score,sep='\t',file=f)
if __name__=='__main__':main()
