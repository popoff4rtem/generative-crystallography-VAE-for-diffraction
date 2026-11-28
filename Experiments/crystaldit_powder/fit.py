"""A conditional VAE in detector principal components, with a structure-conditioned latent DiT."""
from pathlib import Path
import json, math, os
import numpy as np
import torch
from torch import nn
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

BASE=Path(__file__).resolve().parent
CACHE=Path(os.environ.get('POWDER_CACHE',BASE/'cache'))
OUT=Path(os.environ.get('POWDER_RESULTS',BASE/'strong'))
def stack_layers(width):
    return nn.TransformerEncoderLayer(width,4,width*2,0,batch_first=True,norm_first=True,activation='gelu')
class StructureEncoder(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.atom=nn.Linear(5,width)
        self.cell=nn.Linear(5,width)
        self.line=nn.Linear(5,width)
        self.type_embedding=nn.Parameter(torch.randn(3,width)*.02)
        self.cls=nn.Parameter(torch.randn(1,1,width)*.02)
        self.blocks=nn.ModuleList([stack_layers(width) for _ in range(2)])
        self.norm=nn.LayerNorm(width)
    def forward(self,t):
        kind=t[:,:,:3]
        x=sum(layer(t[:,:,3:])*kind[:,:,i:i+1] for i,layer in enumerate((self.atom,self.cell,self.line)))
        x=x+kind@self.type_embedding
        x=torch.cat([self.cls.expand(len(t),-1,-1),x],1)
        mask=torch.cat([torch.zeros((len(t),1),device=t.device,dtype=torch.bool),kind.sum(-1)==0],1)
        for block in self.blocks: x=block(x,src_key_padding_mask=mask)
        return self.norm(x[:,0])

class ConditionalVAE(nn.Module):
    def __init__(self,k=96,dim=16):
        super().__init__()
        self.struct=StructureEncoder()
        self.posterior=nn.Sequential(nn.Linear(k,192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,2*dim))
        self.base=nn.Sequential(nn.Linear(64,160),nn.SiLU(),nn.Linear(160,k))
        self.residual=nn.Sequential(nn.Linear(dim+64,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,k))
        self.prior=nn.Linear(64,dim)
    def encode(self,x):
        m,lv=self.posterior(x).chunk(2,-1)
        return m,lv.clamp(-5,1)
    def decode(self,z,context):
        return self.base(context)+self.residual(torch.cat([z,context],-1))
class ConditionalDiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(4,64)
        self.pos=nn.Parameter(torch.randn(1,4,64)*.02)
        self.time=nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,64))
        self.blocks=nn.ModuleList([stack_layers(64) for _ in range(3)])
        self.out=nn.Linear(64,4)
    def forward(self,z,t,context):
        f=torch.exp(-torch.arange(16,device=z.device)*math.log(10000)/16)
        phase=t[:,None]*f
        time=self.time(torch.cat([phase.sin(),phase.cos()],1))
        tokens=torch.cat([context[:,None],self.project(z.reshape(-1,4,4))+self.pos],1)+time[:,None]
        for b in self.blocks:tokens=b(tokens)
        return self.out(tokens[:,1:]).flatten(1)
def schedule():
    t=torch.arange(65)/64
    a=torch.cos((t+.008)/1.008*math.pi/2).square()
    return (a/a[0]).clamp_min(.0001)
@torch.no_grad()
def reverse(model,noise,context):
    a=schedule()
    z=noise
    # v-prediction remains bounded at the initial terminal noise level.
    for t in range(64,0,-2):
        v=model(z,torch.full((len(z),),t),context)
        x0=a[t].sqrt()*z-(1-a[t]).sqrt()*v
        eps=(1-a[t]).sqrt()*z+a[t].sqrt()*v
        z=a[t-2].sqrt()*x0+(1-a[t-2]).sqrt()*eps
    return z

def train():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(704);torch.set_num_threads(4)
    arr=np.load(CACHE/'basis.npz');coef=torch.tensor(arr['coef']);labels=torch.tensor(arr['label'])
    tokens=torch.tensor(arr['tokens']);feat=arr['feat'];tr=np.flatnonzero(arr['split']=='train');va=np.flatnonzero(arr['split']=='val')
    # The geometry target is defined on material properties. Only the encoder sees detector data.
    seen=np.unique(labels[tr].numpy())
    standardized=StandardScaler().fit(feat[seen]).transform(feat)
    physical=PCA(n_components=5,whiten=True).fit(standardized[seen]).transform(standardized)
    physical=np.pad(physical,((0,0),(0,11)))
    strong=os.environ.get('POWDER_GEOMETRY','strong')=='strong'
    if strong:
        rng=np.random.default_rng(1807)
        w=rng.normal(size=(feat.shape[1],11))/np.sqrt(feat.shape[1]); phase=rng.uniform(0,2*np.pi,11)
        rff=np.cos(standardized@w+phase)
        physical[:,5:]=.65*StandardScaler().fit(rff[seen]).transform(rff)
    target=torch.tensor(physical,dtype=torch.float32)*.86
    weight=torch.tensor((arr['basis']**2).sum(1));weight=weight/weight.mean()
    net=ConditionalVAE()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    best=np.inf
    for step in range(2601):
        ix=torch.as_tensor(np.random.default_rng(911+step).choice(tr,96));y=labels[ix]
        ctx=net.struct(tokens);mu,lv=net.encode(coef[ix])
        z=mu+(.5*lv).exp()*torch.randn_like(mu)
        center=net.prior(ctx); pred=net.decode(z,ctx[y])
        kl=.5*(lv.exp()+(mu-center[y]).square()-1-lv)
        loss=((pred-coef[ix]).square()*(.85*weight+.15)).mean()+.045*kl.mean()+.7*(mu[:,:5]-target[y,:5]).square().mean()+.5*(center[seen]-target[seen]).square().mean()
        if strong: loss=loss+2.5*(mu-target[y]).square().mean()+.5*(center[seen]-target[seen]).square().mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
        if step%100==0:
            with torch.no_grad():
                ctx=net.struct(tokens);m,_=net.encode(coef[va]);rec=net.decode(m,ctx[labels[va]])
                score=float(((rec-coef[va]).square()*weight).mean()+.1*(m[:,:5]-target[labels[va],:5]).square().mean())
                if score<best:
                    best=score;torch.save(net.state_dict(),OUT/'cvae.pt')
                with (OUT/'training.tsv').open('a') as f: print('vae',step,score,file=f,sep='\t')
    net.load_state_dict(torch.load(OUT/'cvae.pt',weights_only=True));net.eval()
    with torch.no_grad():
        ctx=net.struct(tokens);cent=net.prior(ctx);mu,lv=net.encode(coef)
        u=mu-cent[labels];scale=(u[tr].square()+lv[tr].exp()).mean(0).sqrt().clamp_min(.05)
    dit=ConditionalDiT();opt=torch.optim.AdamW(dit.parameters(),lr=.0007)
    a=schedule();best=np.inf
    bank=torch.Generator().manual_seed(604);tv=torch.randint(1,65,(len(va),),generator=bank)
    epsv=torch.randn((len(va),16),generator=bank)
    zv=(u[va]+(.5*lv[va]).exp()*torch.randn((len(va),16),generator=bank))/scale
    for step in range(2001):
        ix=torch.as_tensor(np.random.default_rng(301+step).choice(tr,96));t=torch.randint(1,65,(len(ix),))
        z=(u[ix]+(.5*lv[ix]).exp()*torch.randn_like(u[ix]))/scale;eps=torch.randn_like(z)
        aa=a[t,None].sqrt();bb=(1-a[t,None]).sqrt()
        pred=dit(aa*z+bb*eps,t,ctx[labels[ix]])
        loss=(pred-(aa*eps-bb*z)).square().mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(dit.parameters(),3);opt.step()
        if step%100==0:
            with torch.no_grad():
                aa=a[tv,None].sqrt();bb=(1-a[tv,None]).sqrt()
                score=float((dit(aa*zv+bb*epsv,tv,ctx[labels[va]])-(aa*epsv-bb*zv)).square().mean())
                if score<best:
                    best=score;torch.save({'weights':dit.state_dict(),'scale':scale},OUT/'dit.pt')
                with (OUT/'training.tsv').open('a') as f:print('dit',step,score,file=f,sep='\t')
    np.savez(OUT/'latent.npz',mu=mu.numpy(),logvar=lv.numpy(),labels=labels.numpy(),properties=standardized,prior=cent.numpy(),split=arr['split'],keys=arr['keys'])
    print('Finished conditional VAE and diffusion',flush=True)
if __name__=='__main__': train()
