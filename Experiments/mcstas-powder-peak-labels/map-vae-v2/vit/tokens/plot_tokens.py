"""Novel-series illustration and paired inverse-regression plots."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from compare_tokens import HERE,ARMS,TITLES,read,load
VIT=HERE.parent
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#263c4d','axes.titleweight':'bold',
                     'text.color':'#122f44','font.family':'DejaVu Sans'})


def save(fig,file):
    fig.savefig(HERE/(file+'.png'),dpi=160,bbox_inches='tight',pad_inches=.18,facecolor='white')
    plt.close(fig)


def example():
    with np.load(VIT.parent/'run/codec/shape-bank.npz') as s:
        bins=s['pixel_bin']
        d=s['d_A']
    count=np.bincount(bins.ravel())[1:]
    def profile(x):
        return np.bincount(bins.ravel(),weights=x.ravel())[1:]/count.clip(1)
    with np.load(VIT/'novel.npz') as s:truth=s['labels'][0,[0,1,3,4]][:,bins]
    maps=[truth]+[load(n)['maps'].astype('f') for n in ('parallel','paired','paired_readout')]
    names=['Рендер','Правка по токенам','Обучение на парах','Пары и штраф по токенам']
    colors=['#15384a','#b05000','#12766b','#7149b3']
    fig,ax=plt.subplots(2,4,figsize=(13,7.2),layout='constrained')
    for i,k in enumerate([0,3]):
        for j,(images,label) in enumerate(zip(maps,names)):
            a=ax[i,j]
            a.imshow(images[k],vmin=0,vmax=1,cmap='gray',interpolation='nearest')
            a.set_xticks([]);a.set_yticks([])
            if not i:a.set_title(label,fontsize=11)
            if not j:a.set_ylabel(['−4 %','+4 %'][i],weight='bold')
    fig.suptitle('CeMgAg   ·   прогноз по одной карте при 0 %   ·   меняются все три длины',weight='bold')
    save(fig,'maps')
    fig,ax=plt.subplots(4,2,figsize=(11,8),sharex=True,sharey=True,layout='constrained')
    for j,k in enumerate([0,3]):
        ref=profile(truth[k])
        for i,(images,label) in enumerate(zip(maps,names)):
            a=ax[i,j]
            v=profile(images[k])
            if i:a.plot(d,ref,color='#adbfc9',lw=1.6)
            a.plot(d,v,color=colors[i],lw=1.7)
            h=find_peaks(v,prominence=.30,height=.40,distance=2)[0]
            a.scatter(d[h],v[h],s=22,color='#cd3226',zorder=4)
            a.set(xlim=(1.68,3.04),ylim=(-.04,1.08),yticks=[0,1])
            if not i:a.set_title(['−4 %','+4 %'][j])
            if not j:a.set_ylabel(label,rotation=0,ha='right',va='center',labelpad=11,fontsize=10)
            if i==3:a.set_xlabel('d, Å')
    fig.suptitle('CeMgAg   ·   I(d) после декодирования\\nСерый контур — эталон, красные точки — найденные вершины'.replace('\\n','\n'),weight='bold')
    save(fig,'profiles')


def regression():
    fig,axs=plt.subplots(2,3,figsize=(11,6.8),layout='constrained')
    x=load('parallel')
    for j,a in enumerate(axs.ravel()):
        gold=x['gold'][:,j]
        pred=x['estimate'][:,j]
        lo=min(gold.min(),pred.min());hi=max(gold.max(),pred.max())
        a.scatter(gold,pred,color='#205d8b',s=7,alpha=.27,lw=0)
        a.plot([lo,hi],[lo,hi],ls='--',color='#bf4e19')
        a.set(xlim=(lo,hi),ylim=(lo,hi))
        a.set_title(['a, Å','b, Å','c, Å','α, °','β, °','γ, °'][j])
        if j>2:a.set_xlabel('Эталон')
        if j%3==0:a.set_ylabel('Прогноз')
    fig.suptitle('Параллельное чтение с совместным обучением   ·   1 846 непустых тестовых карт',weight='bold')
    save(fig,'regression')


if __name__=='__main__':
    example()
    regression()
