"""Reproduce all illustrations from exported scores and full detector examples."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
from scipy.signal import find_peaks
from summarize import HERE,GROUPS,subset,scores,metrics,MAIN

OUT=HERE/'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#263c4d','axes.titleweight':'bold',
                     'text.color':'#122f44','font.family':'DejaVu Sans'})
with np.load(HERE.parent/'run/codec/shape-bank.npz') as g:
    px=g['pixel_bin']
    d=g['d_A']
with np.load(GROUPS['novel']) as s:targets=s['labels']
axes,live,meta=subset(GROUPS['novel'])
NAVY='#143044'
TEAL='#00857a'
RED='#d33a2c'
ORANGE='#b35010'
BLUE='#2166ac'
PURPLE='#7849ad'


def save(fig,file):
    fig.savefig(OUT/(file+'.png'),dpi=165,bbox_inches='tight',pad_inches=.17,facecolor='white')
    plt.close(fig)


def show(ax,im,title=''):
    ax.imshow(im,vmin=0,vmax=1,cmap='gray',interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():s.set_visible(False)
    if title:ax.set_title(title,fontsize=11)


def maps():
    with scores('reference') as a,scores('refined') as b:
        x=a['example'][:,0].astype('f')
        y=a['example'][:,1].astype('f')
        z=b['example'][:,1].astype('f')
        assert np.array_equal(x,b['example'][:,0])
        with np.load(HERE.parent/'geometry.npz') as g:
            keys=g['keys'][g['split']=='test'][a['example_index']]
    for group,sl in [('reconstruction',np.s_[:,:]),('patches',np.s_[192:320,48:176])]:
        fig,axs=plt.subplots(2,4,figsize=(12,6.3),layout='constrained')
        for j,key in enumerate(keys):
            for i,(v,title) in enumerate(zip([x,y,z,4*abs(x-z)],['Эталон','Без регуляризации¹','С регуляризацией¹','Ошибка ×4, модуль'])):
                show(axs[j,i],v[j][sl],title if j==0 else '')
            axs[j,0].set_ylabel(key.split('/')[-1],weight='bold')
        fig.suptitle(('Реконструкция детектора 512 × 512' if group=='reconstruction' else 'Фрагмент 128 × 128 пикселей')+
                     '     ·     ¹ регуляризация по ячейке и движению',fontsize=13,weight='bold')
        save(fig,group)


def tsne():
    fig,axs=plt.subplots(1,2,figsize=(10,4.7),layout='constrained')
    with np.load(HERE.parent/'geometry.npz') as g:
        q=g['physical'][g['split']=='test']
        length=np.exp(q[:,0]*g['scale'][0]+g['mean'][0])
    for ax,n,title in zip(axs,MAIN,['Без физической регуляризации','С физической регуляризацией']):
        with scores(n) as s:
            x,y=s['tsne'].T
            values=length[s['tsne_rows']]
            vmin,vmax=np.quantile(values,[.02,.98])
            sc=ax.scatter(x,y,c=values,cmap='viridis',s=12,linewidths=0,vmin=vmin,vmax=vmax)
        r=metrics(n)['latent']['rho']
        ax.set_title(title+'\n'+f'ρ в исходном латенте = {r:.3f}',fontsize=11)
        ax.axis('off')
    fig.colorbar(sc,ax=axs,label='a после редукции Ниггли, Å',shrink=.82,extend='both')
    fig.suptitle('t-SNE  ·  одинаковые 1 000 непустых тестовых карт',weight='bold')
    save(fig,'tsne')


def profile(x):
    weight=np.bincount(px.ravel(),minlength=len(d)+1)[1:]
    value=np.bincount(px.ravel(),weights=x.ravel(),minlength=len(d)+1)[1:]
    return value/np.maximum(weight,1)


def peaks(axis):
    idx=np.flatnonzero(live&(axes==axis))[0]
    name=meta[idx]['formula']
    rows=[('Рендер',targets[idx,1:4][:,px])]
    for label,model in [('Прямая в z','refined'),('Обученный путь','refined-bridge'),
                        ('Перенос в z','refined-transport'),('Совмещение карт','registration')]:
        with scores(model) as s:
            assert idx==s[axis+'_index']
            rows.append((label,s[axis+'_maps'].astype('f')))
    caption=name+'   ·   '+('меняются a, b, c' if axis=='isotropic' else 'меняется только a')
    fig,axs=plt.subplots(3,len(rows),figsize=(13,8.35),layout='constrained')
    for j,(label,imgs) in enumerate(rows):
        for i,k in enumerate(['−2 %','0 %','+2 %']):
            show(axs[i,j],imgs[i],label if i==0 else '')
            if j==0:axs[i,j].set_ylabel(k,fontsize=12,weight='bold')
    fig.suptitle(caption+'   ·   прогноз по крайним картам при −4 % и +4 %',weight='bold')
    save(fig,'maps-'+axis)
    fig,axs=plt.subplots(len(rows),3,figsize=(13,8.5),sharex=True,sharey=True,layout='constrained')
    limits=(1.74,2.97) if axis=='isotropic' else (1.45,2.67)
    for i in range(3):
        gold=profile(rows[0][1][i])
        for j,(label,imgs) in enumerate(rows):
            ax=axs[j,i]
            v=profile(imgs[i])
            if j:ax.plot(d,gold,color='#b5c5ce',lw=1.6)
            ax.plot(d,v,color=[NAVY,ORANGE,PURPLE,TEAL,BLUE][j],lw=1.6)
            ix=find_peaks(v,prominence=.30,height=.40,distance=2)[0]
            ax.scatter(d[ix],v[ix],color=RED,s=16,zorder=3)
            ax.set(xlim=limits,ylim=(-.035,1.08),yticks=[0,1])
            if i==0:ax.set_ylabel(label,rotation=0,ha='right',va='center',labelpad=16,fontsize=10)
            if j==0:ax.set_title(['−2 %','0 %','+2 %'][i])
            if j==len(rows)-1:ax.set_xlabel('d, Å')
    fig.suptitle(caption+'   ·   форма I(d) после декодирования\nСерый контур — эталон, красные точки — найденные вершины',weight='bold',fontsize=13)
    save(fig,'profile-'+axis)


def one():
    fig,axs=plt.subplots(4,4,figsize=(10,10.6),layout='constrained')
    idx=int(np.flatnonzero(live&(axes=='isotropic'))[0])
    truth=targets[idx,[0,1,3,4]][:,px]
    with scores('refined-action') as s:
        rows=[truth]+[s[k+'_isotropic'] for k in ['unchanged','learned','isotropic_warp']]
    for j,(title,images) in enumerate(zip(['Рендер','Без изменения','Обученный сдвиг','Перенос в z'],rows)):
        for i,img in enumerate(images):
            show(axs[j,i],img,['−4 %','−2 %','+2 %','+4 %'][i] if j==0 else '')
            if i==0:axs[j,i].set_ylabel(title,weight='bold')
    fig.suptitle('Одна исходная карта '+meta[idx]['formula']+' при 0 %   ·   известное изменение a, b, c',weight='bold')
    save(fig,'single-map')
    frames=[]
    for i,k in enumerate(['−4 %','−2 %','+2 %','+4 %']):
        fig,axs=plt.subplots(1,3,figsize=(11,4.5),dpi=104,layout='constrained')
        for ax,x,label in zip(axs,[rows[0],rows[2],rows[3]],['Эталонный рендер','Обученный сдвиг','Перенос по геометрии']):
            show(ax,x[i],label)
        fig.suptitle(meta[idx]['formula']+'    /    изменение длин a, b, c     '+k+'\nПрогноз из одной карты при 0 %',weight='bold')
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert('RGB'))
        plt.close(fig)
    frames[0].save(OUT/'motion.gif',save_all=True,append_images=frames[1:]+frames[-2:0:-1],
                   duration=1050,loop=0,disposal=2)


def mno():
    fig,axs=plt.subplots(2,2,figsize=(11,7.6),layout='constrained',sharex=True,sharey='col')
    factors=[-3,-1.5,0,1.5,3]
    for i in range(2):
        if i==0:
            with scores('refined') as z:rows=[z['mno_reference'],z['mno']]
            for method in ['bridge','transport']:
                with scores('refined-'+method) as z:rows.append(z['mno'])
            labels=['Эталон','Прямая','Обученный путь','Перенос']
        else:
            with scores('refined-action') as z:
                rows=[z[k] for k in ['mno_reference','unchanged_mno','learned_mno','isotropic_warp_mno']]
            labels=['Эталон','Без изменения','Обученный сдвиг','Перенос']
        for j in range(2):
            ax=axs[i,j]
            for data,label,c,marker in zip(rows,labels,[NAVY,ORANGE,PURPLE,TEAL],['o','s','^','x']):
                v=data[:,:,j]
                for r in v:ax.scatter(factors,r,s=12,alpha=.32,color=c)
                med=np.array([np.nanmedian(col) if np.isfinite(col).any() else np.nan for col in v.T])
                ax.plot(factors,med,color=c,marker=marker,label=label,lw=1.65,linestyle='--' if c==TEAL else '-')
            if i==0:ax.set_title(['M1','M3'][j])
            if j==0:ax.set_ylabel(['Два края','Одна карта'][i]+'   ·   d, Å')
            if i==1:ax.set_xlabel('Изменение длин ячейки, %')
            ax.set_xticks(factors)
            ax.grid(alpha=.22)
            if j==1:ax.legend(loc='upper left',bbox_to_anchor=(1,.99),frameon=False)
    fig.suptitle('MnO при 2 K   ·   масштабирование решётки при фиксированных весах линий\nТочки — четыре реализации, линии — медианы доступных положений',weight='bold',fontsize=13)
    save(fig,'mno')


if __name__=='__main__':
    maps()
    tsne()
    for axis in ['isotropic','a-only']:peaks(axis)
    one()
    mno()
