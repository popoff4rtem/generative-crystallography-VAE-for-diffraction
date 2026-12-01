"""Model-independent window areas and observed widths for the reference material."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
W=1.886
WINDOWS={'M1':(17,26),'M2+N111':(38,48.5),'M3':(52.5,61.0),'M4':(63.5,73.0),'M5':(75.5,84.5)}
EXP_ONLY={'M2':(39.2,42.15),'N111':(42.15,46.6)}
def dsp(angle):return W/(2*np.sin(np.deg2rad(angle/2)))
def measure(x,y,win,sd=0,edge=.13,baseline=None):
    use=(x>=win[0])&(x<=win[1]);x=x[use];y=y[use];span=win[1]-win[0]
    left=x<=win[0]+span*edge;right=x>=win[1]-span*edge
    if baseline is None:
        baseline=np.polyfit([np.mean(x[left]),np.mean(x[right])],[np.mean(y[left]),np.mean(y[right])],1)
    net=y-np.polyval(baseline,x)
    curve=gaussian_filter1d(net,sd) if sd else net
    p=np.argmax(curve);level=curve[p]/2
    lower=np.flatnonzero(curve[:p]<=level);higher=np.flatnonzero(curve[p+1:]<=level)
    if len(lower) and len(higher):
        l=lower[-1];r=p+1+higher[0]
        half=lambda i,j: x[i]+(x[j]-x[i])*(level-curve[i])/(curve[j]-curve[i])
        width=half(r,r-1)-half(l,l+1)
    else:width=np.nan
    center=x[p]
    if 0<p<len(x)-1:
        den=curve[p-1]+curve[p+1]-2*curve[p]
        if den:center+=(x[p+1]-x[p])*.5*(curve[p-1]-curve[p+1])/den
    return dict(angle=center,d_A=dsp(center),area=np.trapezoid(net,x),fwhm_deg=width)
exp={t:pd.read_csv(ROOT/f'HRPT-{t}K.csv').to_numpy().T for t in (2,100,125)}
E=[]
for t,(x,y) in exp.items():
    for name,w in {**WINDOWS,**EXP_ONLY,'wide_M1':(12,31)}.items():
        def ev(edge):
            # Shared baseline for the close magnetic + nuclear neighbours.
            base=None
            if name in EXP_ONLY:
                use=((x>=38)&(x<=38+8*edge))|((x>=47-8*edge)&(x<=47))
                base=np.polyfit(x[use],y[use],1)
            return measure(x,y,w,sd=2 if t==125 and name in ('M1','wide_M1') else 0,edge=edge,baseline=base)
        val=ev(.13); alternatives=[ev(e) for e in (.08,.19)]
        E.append(dict(T=t,group=name,**val,**{k+'_edge':max(abs(z[k]-v) for z in alternatives) for k,v in val.items()}))
E=pd.DataFrame(E);E.to_csv(ROOT/'HRPT-integrals.csv',index=False)
# Previous pipeline uses endpoints for its 512 angles and wavelengths.
phi=np.deg2rad(abs(np.linspace(-170,170,512)))[None,:];lam=np.linspace(.1,10,512)[:,None]
d=lam/(2*np.sin(phi/2));arg=W/(2*d);ok=arg<1
angle=np.rad2deg(2*np.arcsin(np.clip(arg,0,1)));edges=np.arange(0,164.5001,.2);x=(edges[1:]+edges[:-1])/2
reps=[];narrow=[];maps=[]
for image in np.load(ROOT/'four-runs.npz').values():
    maps.append(image)
    reps.append(np.histogram(angle[ok],edges,weights=image[ok])[0]/.2)
    cut=ok&(abs(lam-W)<.1);narrow.append(np.histogram(angle[cut],edges,weights=image[cut])[0]/.2)
reps=np.stack(reps);assert len(reps)==4
pd.DataFrame({'two_theta_equiv_deg':x,**{f'seed_{9201+i}':a for i,a in enumerate(reps)},'narrow_slice_mean':np.mean(narrow,axis=0)}).to_csv(ROOT/'McStas-profiles.csv',index=False)
np.savez_compressed(ROOT/'reference-map.npz',mean=np.mean(maps,axis=0),se=np.std(maps,axis=0,ddof=1)/2)
model=pd.read_csv(ROOT/'reflections.csv')
model['angle']=np.rad2deg(2*np.arcsin(np.clip(W/(2*model.d_A),0,1)));theta=np.deg2rad(model.angle/2)
model['cw']=model.j*(model.magnetic_b+model.nuclear_b)/(np.sin(theta)*np.sin(2*theta))
refexp=E[(E['T']==2)&(E.group=='M1')].iloc[0]
ratios=[];MC=[]
for i,rep in enumerate(reps):
    scores={name:measure(x,rep,w,sd=2,edge=.13) for name,w in WINDOWS.items()}
    for name,sc in scores.items():
        MC.append(dict(seed=9201+i,group=name,**sc,ratio=sc['area']/scores['M1']['area']))
mc=pd.DataFrame(MC);mc.to_csv(ROOT/'McStas-integrals-by-seed.csv',index=False)
weights={name:model.loc[model.angle.between(*w),'cw'].sum() for name,w in {**WINDOWS,**EXP_ONLY}.items()}
for name,w in {**WINDOWS,**EXP_ONLY}.items():
    e=E[(E['T']==2)&(E.group==name)].iloc[0];g=mc[mc.group==name]; ratio=e.area/refexp.area
    out=dict(group=name,exp_d_A=e.d_A,exp_width_deg=e.fwhm_deg,exp_ratio=ratio,
             exp_ratio_edge=(0. if name=='M1' else abs(ratio)*(e.area_edge/e.area+refexp.area_edge/refexp.area)),
             exp_width_edge=e.fwhm_deg_edge,cw_ratio=weights[name]/weights['M1'])
    if len(g):
        for k in ['d_A','fwhm_deg','ratio']:
            out['mc_'+k]=g[k].mean();out['mc_'+k+'_se']=g[k].sem()
        out['mc_width_smoothing_span']=max(abs(measure(x,reps.mean(axis=0),w,f)['fwhm_deg']-out['mc_fwhm_deg']) for f in (1,3))
        out['relative_d_error_pct']=100*(out['mc_d_A']/e.d_A-1)
        out['relative_area_error_pct']=100*(out['mc_ratio']/ratio-1)
        out['mc_ratio_edge']=max(abs(measure(x,reps.mean(axis=0),w,2,f)['area']/measure(x,reps.mean(axis=0),WINDOWS['M1'],2,f)['area']-out['mc_ratio']) for f in (.08,.19))
    ratios.append(out)
# Conditional counting uncertainty: assumes plotted counts are independent Poisson.
# Instrumental zero and monitor-normalisation uncertainties are not provided.
rng=np.random.default_rng(1284)
draws={name:[] for name in [*WINDOWS,*EXP_ONLY]}
xx,yy=exp[2]
for _ in range(250):
    trial=rng.poisson(yy.clip(0)).astype(float)
    refarea=measure(xx,trial,WINDOWS['M1'])['area']
    for name,w in {**WINDOWS,**EXP_ONLY}.items():
        base=None
        if name in EXP_ONLY:
            use=((xx>=38)&(xx<=39.04))|((xx>=45.96)&(xx<=47))
            base=np.polyfit(xx[use],trial[use],1)
        features=measure(xx,trial,w,baseline=base)
        draws[name].append([features['d_A'],features['fwhm_deg'],features['area']/refarea])
for result in ratios:
    for key,value in zip(('exp_d_poisson_sd','exp_width_poisson_sd','exp_ratio_poisson_sd'),np.std(draws[result['group']],axis=0,ddof=1)):
        result[key]=value
pd.DataFrame(ratios).to_csv(ROOT/'comparison.csv',index=False)
fig,ax=plt.subplots(2,2,figsize=(12,7.3),layout='constrained')
for t,(xx,y) in exp.items():
    mask=(xx>=16)&(xx<=28);base=np.mean(y[(xx>=16)&(xx<=17)])
    n=E[(E['T']==t)&(E.group=='N111')].area.iloc[0]
    ax[0,0].plot(xx[mask],(y[mask]-base)/n,label=f'{t} K',lw=1.5)
ax[0,0].set(title='MnO · первый магнитный пик HRPT',xlabel='2θ, °',ylabel='I / площадь ядерного (111)');ax[0,0].legend()
im=np.mean(maps,axis=0);ax[0,1].imshow(np.log1p(im),origin='lower',extent=(-170,170,.1,10),aspect='auto',cmap='magma')
ax[0,1].set(title='McStas · MnO, 2 K',xlabel='Угол детектора, °',ylabel='Длина волны, Å')
for a,name in zip(ax[1],['M1','M3']):
    w=WINDOWS[name]
    for xx,y,label,sm in [(exp[2][0],exp[2][1],'HRPT · 2 K',0),(x,reps.mean(0),'McStas · 2 K',2)]:
        use=(xx>=w[0])&(xx<=w[1]);yy=y[use];yy=gaussian_filter1d(yy,sm) if sm else yy
        base=np.linspace(yy[:4].mean(),yy[-4:].mean(),len(yy));yy=yy-base
        a.plot(xx[use],yy/yy.max(),label=label)
    a.set(title=name+' · форма и положение',xlabel='Эквивалентный 2θ при λ = 1,886 Å, °',ylabel='Нормированная высота');a.legend()
fig.savefig(ROOT/'benchmark.png',dpi=150)
print(pd.DataFrame(ratios).round(3).to_string(index=False))
