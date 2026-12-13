"""Small independent MnO strain series. No MnO map enters model fitting."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
from scipy.signal import find_peaks
import torch
from render_control import ReferenceCPU
from model import DetectorBasis,MapVAE
from motion import action,scale_detector,registration,registered_blend,latent_path

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
FACTORS=np.array([.97,.985,1.,1.015,1.03])
WINDOWS={'M1':(4.55,5.30),'M3':(1.86,2.11)}

def render(directory):
    native=PROJECT/'gpu-render/native'
    sys.path[:0]=[str(PROJECT),str(native)]
    from peak_shapes import generative_target
    from physics import material,score
    reference=PROJECT/'magnetic-mno'
    beam_hash=json.loads((native/'beam-sha256.json').read_text())
    def beam(k):
        path=native/'beams'/f'beam-{k}.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==beam_hash[str(k)]
        return np.load(path)['rays']
    payload=(reference/'MnO_2K.laz').read_bytes()
    base=np.loadtxt(io.BytesIO(payload))
    records=[]
    with tempfile.TemporaryDirectory() as work:
        kernel=ReferenceCPU(native/'powder.cu',Path(work)/'transport.dylib')
        control=kernel.run(715000,beam(715000),13579,material(payload))[0]
        with np.load(reference/'four-runs.npz') as data:
            assert score(np.stack(list(data.values())),control)['pass']
        for k in (715001,715002,715003,715004):
            rays=beam(k)
            maps=[]
            for factor in FACTORS:
                # An explicit structural perturbation. Keep 2 K line weights and the same reflection list.
                a=base.copy()
                a[:,4]*=factor
                text=io.StringIO()
                for s in payload.decode().splitlines():
                    if s.startswith('# Vc '):s='# Vc '+str(float(s.split()[-1])*factor**3)
                    if s.startswith('#'):text.write(s+'\n')
                np.savetxt(text,a)
                output=kernel.run(k,rays,25421+k,material(text.getvalue().encode()))[0]
                target,_,_=generative_target(output.astype('f'),bin_centers=True)
                maps.append(target)
            records.append(maps)
            print('MnO beam',k,flush=True)
    np.savez_compressed(directory/'mno-controls.npz',maps=np.array(records),scale=FACTORS)

def peak_positions(images,d,bins,track=False):
    count=np.bincount(bins.ravel(),minlength=len(d)+1)[1:]
    result=[]; candidates=[]
    for image in images:
        sums=np.bincount(bins.ravel(),weights=image.ravel(),minlength=len(d)+1)[1:]
        shape=np.divide(sums,count,out=np.zeros_like(sums),where=count>0)
        peaks,props=find_peaks(shape,prominence=.30,height=.40,distance=2)
        row=[]; options=[]
        for lo,hi in WINDOWS.values():
            usable=np.flatnonzero((d[peaks]>=lo)&(d[peaks]<=hi))
            options.append(d[peaks[usable]])
            selected=peaks[usable[np.argmax(props['prominences'][usable])]] if len(usable) else None
            row.append(float(d[selected]) if selected is not None else np.nan)
        result.append(row);candidates.append(options)
    values=np.array(result).reshape(-1,5,2)
    if track:
        # A separate sensitivity analysis. No expected sign, lattice factor or true displaced peak.
        for i,series in enumerate(values):
            for j in range(2):
                for step in (1,-1):
                    for k in (2+step,2+2*step):
                        previous=series[k-step,j]
                        options=candidates[5*i+k][j]
                        if np.isfinite(previous) and len(options):
                            series[k,j]=options[np.argmin(abs(options-previous))]
    return values

@torch.inference_mode()
def evaluate(directory,data):
    torch.set_num_threads(4)
    images=torch.from_numpy(np.load(directory/'mno-controls.npz')['maps']).float().unsqueeze(2)
    with np.load(data/'shape-bank.npz') as f:bins,d=f['pixel_bin'],f['d_A']
    basis=DetectorBasis.load(directory/'basis.npz','cpu')
    output={'reference':images}
    fitted=torch.load(directory/'operators.pt',map_location='cpu',weights_only=True)
    center=images[:,2]
    output['static']=center[:,None].expand_as(images)
    output['direct']=torch.stack([scale_detector(center,center.new_full((len(center),),float(f))) for f in FACTORS],1)
    x0,x1=images[:,0],images[:,-1]
    scale,_=registration(x0,x1)
    output['registration']=torch.stack([registered_blend(x0,x1,scale,t) for t in np.linspace(0,1,5)],1)
    for name in ('plain','metric','path','split'):
        snap=torch.load(directory/(name+'.pt'),map_location='cpu',weights_only=True)
        model=MapVAE(snap.get('cell_dims',0)).eval()
        model.load_state_dict(snap['model'])
        args=basis,snap['mean'],snap['sd']
        z=model.encode_image(images.flatten(0,1),*args)[0].reshape(len(images),5,-1)
        def decode(t):return model.decode_image(t.flatten(0,1),*args).reshape_as(images)
        rec=decode(z)
        output[name+'_reconstruction']=rec
        moved=torch.stack([action(z[:,2],float(f)-1.,fitted['weights'][name]) for f in FACTORS],1)
        output[name+'_one_map']=decode(moved)
        t=torch.linspace(0,1,5)[None,:,None]
        output[name+'_linear']=decode(z[:,:1]*(1-t)+z[:,-1:]*t)
        if name=='path':
            ratio,_=registration(rec[:,0],rec[:,-1])
            codes=torch.stack([latent_path(model,*args,z[:,0],z[:,-1],f,ratio) for f in np.linspace(0,1,5)],1)
            output['curved']=decode(codes)
    summary={}
    traces={}
    for name,maps in output.items():
        array=maps.flatten(0,1)[:,0].numpy()
        traces[name]=peak_positions(array,d,bins)
        if name in ('reference','direct','plain_one_map','plain_linear'):
            traces['track_'+name]=peak_positions(array,d,bins,track=True)
    for name in traces:
        summary[name]={}
        for j,g in enumerate(WINDOWS):
            use=[0,1,3,4] if name.endswith('_one_map') or name in ('static','direct','track_direct') else [1,2,3]
            p=traces[name][:,use,j]
            ref=traces['reference'][:,use,j]
            mask=np.isfinite(p)&np.isfinite(ref)
            summary[name][g]=dict(references=int(np.isfinite(ref).sum()),paired=int(mask.sum()),
                mae=float(abs(p[mask]-ref[mask]).mean()) if mask.any() else None,
                increasing=int((np.diff(p,axis=1)>0).all(1).sum()),
                increasing_all_five=int((np.diff(traces[name][:,:,j],axis=1)>0).all(1).sum()))
    (directory/'mno-test.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    np.savez_compressed(directory/'mno-shifts.npz',scale=FACTORS,**traces)
    with (directory/'mno-positions.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['method','beam','factor','M1_A','M3_A'])
        for name,values in traces.items():
            for i,arr in enumerate(values):
                for factor,pair in zip(FACTORS,arr):
                    writer.writerow([name,715001+i,factor,*[v if np.isfinite(v) else '' for v in pair]])
    print('MnO',summary['path_reconstruction'],summary['path_linear'],summary['curved'])
    print('Single source',summary['metric_one_map'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--render',action='store_true')
    opt=parser.parse_args()
    if opt.render:render(opt.out)
    else:evaluate(opt.out,opt.data)
