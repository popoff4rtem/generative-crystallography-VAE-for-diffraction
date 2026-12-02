import io
import numpy as np


def material(payload, magnetic=False):
    hdr={}
    for line in payload.decode().splitlines():
        if line.startswith('# '):
            words=line[2:].split()
            if len(words)==2:hdr[words[0]]=words[1]
    a=np.loadtxt(io.BytesIO(payload),ndmin=2)
    a=a[np.argsort(-a[:,4],kind='stable')]
    count=float(hdr['nb_atoms']);volume=float(hdr['Vc'])
    q=2*np.pi/a[:,4]
    strength=4*np.pi**3/(volume**2*.00158825361**2)*a[:,3]*a[:,5]/q*100
    fraction=np.clip(a[:,7]/a[:,5],0,1) if magnetic else np.zeros(len(a))
    return q*629.622368,strength,np.cumsum(strength),fraction,float(hdr['sigma_abs'])*count/volume*2200*100,float(hdr['sigma_inc'])*count/volume*100


def uncertainty(total,square,n):
    # mcestimate_error in the 3.5.1 monitor runtime.
    return np.sqrt(np.where(n>1,(n/np.maximum(n-1,1))*abs(square-(total/np.maximum(n,1))**2),total**2))


def score(images, result):
    cpu=images.reshape(-1,16,32,16,32).sum(axis=(2,4))
    target=cpu.mean(axis=0);gpu=result.reshape(16,32,16,32).sum(axis=(1,3))
    relative=np.abs(gpu-target).sum()/target.sum()
    loo=[np.abs(cpu[i]-np.delete(cpu,i,axis=0).mean(axis=0)).sum()/target.sum() for i in range(len(cpu))]
    flux=abs(gpu.sum()/target.sum()-1)
    jj,ii=np.indices((512,512))
    wave=.1+9.9*jj/511;phi=np.deg2rad(abs(-170+340*ii/511))
    equiv=np.rad2deg(2*np.arcsin(np.clip(1.886*np.sin(phi/2)/wave,0,1)))
    checks={}
    for name,(lo,hi) in {'M1':(17,26),'M3':(52.5,61.1)}.items():
        edges=np.arange(lo,hi+.01,.2)
        def peak(x):
            profile=np.histogram(equiv,edges,weights=x)[0]
            filt=np.exp(-.5*(np.arange(-6,7)/2)**2)
            return float((edges[:-1]+.1)[np.argmax(np.convolve(profile,filt,mode='same'))])
        positions=[peak(img) for img in images]
        val=peak(result)
        checks[name]={'test':val,'cpu':positions,'pass':min(positions)-.201<=val<=max(positions)+.201}
    limits={'l1':1.5*max(loo),'flux':max(.03,5*cpu.sum(axis=(1,2)).std(ddof=1)/target.sum())}
    return {'relative_l1':relative,'relative_flux_error':flux,'peaks':checks,'limits':limits,
            'pass':bool(relative<=limits['l1'] and flux<=limits['flux'] and all(p['pass'] for p in checks.values()))}
