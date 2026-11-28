"""Replace all three discrete embedding tables in the published square ViT cVAE and DiT."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from fit import BASE,CACHE,OUT,ConditionalVAE

class DistilledEmbedding(nn.Module):
    def __init__(self,context,teacher):
        super().__init__()
        # Ridge fit in float64; the old table is discarded after fitting.
        f=torch.cat([context.double(),torch.ones(len(context),1)],1)
        ridge=1e-8*torch.eye(len(f),dtype=f.dtype)
        beta=f.T@torch.linalg.solve(f@f.T+ridge,teacher.detach().double())
        self.register_buffer('weight',beta[:-1].float());self.register_buffer('bias',beta[-1].float())
    def forward(self,physical_context):
        return physical_context@self.weight+self.bias

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);args=p.parse_args();sys.path.insert(0,str(args.repo))
    from Experiments.square.core import build_model
    from Experiments.dit_model import DiffusionTransformer
    vae_pack=torch.load(args.weights/'decoder.pt',weights_only=True,map_location='cpu')
    old=build_model(30,**vae_pack['architecture']);old.load_state_dict(vae_pack['model']);old.eval()
    dp=torch.load(args.weights/'dit.pt',weights_only=True,map_location='cpu');config=dp['config']
    dit=DiffusionTransformer(in_size=(32,32),in_channels=4,patch_size=(config['patch'],)*2,hidden_dim=config['width'],depth=config['depth'],num_heads=config['heads'],num_classes=30)
    dit.load_state_dict(dp['model']);dit.eval()
    net=ConditionalVAE();net.load_state_dict(torch.load(OUT/'cvae.pt',weights_only=True));net.eval()
    data=np.load(CACHE/'basis.npz');assert list(data['classes'])==vae_pack['classes']
    ctx=net.struct(torch.tensor(data['tokens']));ids=torch.tensor([0,2,8,17])
    dev='mps' if torch.backends.mps.is_available() else 'cpu'
    g=torch.Generator().manual_seed(941)
    z=torch.randn(4,4,32,32,generator=g).to(dev); y=ids.to(dev);t=torch.full((4,),699,device=dev)
    old.to(dev);dit.to(dev)
    old_map=old.decode(z,y);old_eps=dit(z,t,y)
    inputs=torch.nn.functional.interpolate(old_map,size=(512,512),mode='bilinear',align_corners=False)
    orig_mu,_=old.encode(inputs,y)
    heads={}
    for key,obj,attr in [('encoder',old.encoder.class_embed,'class_embed'),('decoder',old.decoder.class_embed,'class_embed'),('dit',dit.c_embedder,'embed')]:
        weight=getattr(obj,attr).weight.cpu()
        embed=DistilledEmbedding(ctx,weight);heads[key]=embed.state_dict();setattr(obj,attr,embed.to(dev))
    c=ctx[ids].to(dev)
    new_map=old.decode(z,c);new_eps=dit(z,t,c);new_mu,_=old.encode(inputs,c)
    a=(1-torch.linspace(1e-4,.02,700,device=dev)).cumprod(0);u=z.clone();ts=torch.linspace(699,0,50).round().int().tolist()
    for j,tt in enumerate(ts):
        eps=dit(u,torch.full_like(t,tt),c);an=a[ts[j+1]] if j+1<len(ts) else 1.
        clean=(u-(1-a[tt]).sqrt()*eps)/a[tt].sqrt();u=an**.5*clean+(1-an)**.5*eps
    u=u*torch.tensor(config['scale'],device=dev).reshape(1,4,1,1)+torch.tensor(config['center'],device=dev).reshape(1,4,1,1)
    maps=old.decode(u,c)
    np.savez_compressed(OUT/'adapted-previous-maps.npz',maps=((maps.float()+1)/2).clamp(0,1).cpu().numpy(),materials=data['classes'][ids.numpy()])
    torch.save({'heads':{n:{k:v.cpu() for k,v in s.items()} for n,s in heads.items()},'structure_encoder':net.struct.state_dict()},OUT/'previous-adapter.pt')
    (OUT/'adapter-audit.json').write_text(json.dumps(dict(encoder_max_difference=float((orig_mu-new_mu).abs().max()),decoder_max_difference=float((old_map-new_map).abs().max()),epsilon_max_difference=float((old_eps-new_eps).abs().max()),materials=data['classes'][ids.numpy()].tolist(),steps=50)))
if __name__=='__main__':main()
