"""Figures from measured detector maps and metric tables only."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image,ImageDraw,ImageFont
from summarize import HERE, ROOT, WIDTHS, read, scores, run, references

FIG=HERE/'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,
                     'axes.labelcolor':'#233748','axes.titleweight':'bold',
                     'axes.edgecolor':'#93a2ac','xtick.color':'#364655','ytick.color':'#364655'})
colors=['#1b5979','#d27f32','#863d79','#138371']
def finish(fig,filename):
    fig.savefig(FIG/filename,bbox_inches='tight',dpi=155,facecolor='white')
    plt.close(fig)


def performance():
    base=[read(run('plain',w)) for w in WIDTHS]
    chosen='isotropic_nonempty'
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    xs=np.arange(len(WIDTHS))
    for j,(ax,title,metric) in enumerate(zip(axes,['Восстановление входа','Промежуточные карты','Пики на своих местах'],['psnr','ssim','recall'])):
        if j==0:
            y=[v['reconstruction'][metric] for v in base]
            ax.set(ylim=(31,56),ylabel='PSNR, дБ')
        else:
            y=[v['fresh'][chosen][metric] for v in base]
            for label,mode,col in [('Смешение','blend','#9e6852'),('Совмещение','registration','#148169')]:
                val=read(mode)['fresh'][chosen][metric]
                ax.axhline(val,color=col,lw=1.6,ls='--' if mode=='blend' else '-',alpha=.84)
                ax.text(.1,val+.025,f'{label}   {val:.3f}',c=col,fontsize=8)
            ax.set(ylim=(0,1.02),ylabel=['','SSIM','Полнота при допуске 0,025 Å'][j])
        ax.plot(xs,y,'o-',color=colors[0],lw=2,zorder=3)
        for k,v in enumerate(y):
            ax.annotate(f'{v:.2f}' if j==0 else f'{v:.3f}',(k,v),xytext=(0,9 if j==0 else -16),
                        textcoords='offset points',ha='center',fontsize=8,color=colors[0])
        ax.set(xticks=xs,xticklabels=WIDTHS,xlim=(-.45,4.45),xlabel='Размерность z',title=title)
        ax.grid(axis='y',alpha=.14)
    finish(fig,'capacity.png')


def tsne():
    geom=np.load(ROOT/'geometry.npz')
    q=geom['cells'][geom['split']=='test']
    a,b,c,alpha,beta,gamma=q.T
    x,y,z=np.cos(np.deg2rad([alpha,beta,gamma]))
    volume=a*b*c*np.sqrt(1+2*x*y*z-x*x-y*y-z*z)
    fig,axes=plt.subplots(2,5,figsize=(14.5,6.1),layout='constrained')
    held=None
    for i,arm in enumerate(['plain','motion']):
        for j,k in enumerate(WIDTHS):
            with scores(run(arm,k)) as h:
                ids=h['tsne_rows']
                if held is None:held=ids
                assert np.array_equal(ids,held)
                ax=axes[i,j]
                art=ax.scatter(*h['tsne'].T,s=5,c=np.log10(volume[ids]),cmap='viridis',linewidth=0,alpha=.84)
                ax.set(xticks=[],yticks=[])
                if i==0:ax.set_title(f'z = {k}')
                if j==0:ax.set_ylabel(['Базовый VAE','Штраф за ошибку пути'][i])
                for spine in ax.spines.values():spine.set_visible(False)
    fig.colorbar(art,ax=axes,label='log₁₀(V / Å³)',shrink=.8)
    finish(fig,'tsne.png')


def cards():
    labels,meta,_,_=references('fresh')
    with np.load(ROOT/'run/codec/shape-bank.npz') as data:
        bins,d=data['pixel_bin'],data['d_A']
    def frames(name,i):
        if name=='truth':return labels[i,1:-1]
        with scores(name) as a:return a['fresh_examples'][i].astype('f')
    with scores('registration') as reg:
        native=reg['fresh_native'].astype('f')
    def image(ax,arr):
        ax.imshow(arr[bins] if arr.ndim==1 else arr,origin='lower',cmap='magma',vmin=0,vmax=1)
        ax.set(xticks=[],yticks=[])
        for spine in ax.spines.values():spine.set_visible(False)
    names=['truth',run('plain',320),run('plain',640),run('motion',640),'registration']
    titles=['Рендер','Прямая, z = 320','Прямая, z = 640','Штраф, z = 640','Совмещение']
    for i,fn in enumerate(['isotropic','a-only']):
        fig,axes=plt.subplots(3,5,figsize=(12.7,8.0),layout='constrained')
        fig.suptitle(['La₂GeI₂   ·   меняются все длины ячейки','LuFeO₃   ·   меняется только a'][i],fontsize=14)
        for j,name in enumerate(names):
            seq=native[i] if name=='registration' else frames(name,i)
            for k,frame in enumerate(seq):
                ax=axes[k,j]
                image(ax,frame)
                if k==0:ax.set_title(titles[j])
                if j==0:ax.set_ylabel(['−2%','0%','+2%'][k])
        finish(fig,fn+'.png')
    seqs=[frames(n,0) for n in ('truth',run('plain',320),run('plain',640),'registration')]
    ref=labels[0,2,1:]
    ix=np.flatnonzero((ref>.9)&(d>.8)&(d<4.2))
    peak=float(d[ix[-1]])
    fig,axes=plt.subplots(3,1,figsize=(9,5.6),layout='constrained',sharex=True)
    for j,ax in enumerate(axes):
        for vals,col,style,title in zip(seqs,[colors[0],colors[1],colors[2],colors[3]],['-','--',':','-.'],
                                         ['Рендер','Прямая, z = 320','Прямая, z = 640','Совмещение']):
            ax.plot(d,vals[j,1:],style,color=col,label=title,lw=1.9)
        ax.grid(alpha=.12)
        ax.set(xlim=(peak*.81,peak*1.14),ylim=(-.04,1.08),ylabel=['−2%','0%','+2%'][j])
    axes[0].legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False)
    axes[2].set_xlabel('d по сетке разметки, Å')
    finish(fig,'profile.png')
    font=ImageFont.truetype(font_manager.findfont('DejaVu Sans'),16)
    cells=[]
    for j,e in enumerate(['−2%','0%','+2%']):
        page=Image.new('RGB',(1168,354),'white')
        drawer=ImageDraw.Draw(page)
        drawer.text((10,5),'La₂GeI₂     ·     Δa/a = Δb/b = Δc/c = '+e,font=font,fill='#143b50')
        for k,(sequence,title) in enumerate(zip(seqs,['Контрольный рендер','Прямая, z = 320','Прямая, z = 640','Совмещение карт'])):
            drawer.text((10+292*k,33),title,font=font,fill='#143b50')
            px=sequence[j][bins] if k!=3 else native[0,j]
            rgb=(plt.get_cmap('magma')(np.flipud(px))[:,:,:3]*255).astype('uint8')
            page.paste(Image.fromarray(rgb).resize((288,288)),(2+292*k,59))
        cells.append(page)
    cells[0].save(FIG/'motion.gif',save_all=True,append_images=[cells[1],cells[2],cells[1]],duration=920,loop=0)
    fig,axes=plt.subplots(2,6,figsize=(13.3,4.6),layout='constrained')
    for j,k in enumerate([0,*WIDTHS]):
        with scores(run('plain',k or 320)) as a:
            x=a['rec_example' if k else 'source_example'].astype('f')
            for i,index in enumerate(np.flatnonzero(a['source_example'].max(-1)>0)[:2]):
                image(axes[i,j],x[index])
                if i==0:axes[i,j].set_title('Вход' if k==0 else f'z = {k}')
    finish(fig,'reconstruction.png')


def magnetic():
    with np.load(ROOT/'run/mno-controls.npz') as a:scale=a['scale']
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4),layout='constrained')
    for j,ax in enumerate(axes):
        for i,(name,title,style) in enumerate([('reference','Рендер','o-'),(run('plain',320),'Прямая, z = 320','s--'),
                                               (run('plain',640),'Прямая, z = 640','x:'),('registration','Совмещение','+-.')]):
            with scores('blend' if i==0 else name) as a:
                y=a['mno_reference' if i==0 else 'mno'][:,:,j]
                ax.plot((scale-1)*100,np.nanmedian(y,0),style,c=colors[i],label=title,ms=6,lw=1.75)
                if i==1:
                    ax.fill_between((scale-1)*100,np.nanmin(y,0),np.nanmax(y,0),color=colors[i],alpha=.10)
        ax.grid(alpha=.13)
        ax.set(title=['MnO · M1','MnO · M3'][j],ylabel='Положение пика, Å',xlabel='Изменение всех длин ячейки, %')
    axes[0].legend(frameon=False,fontsize=8)
    finish(fig,'mno.png')


if __name__=='__main__':
    performance()
    cards()
    magnetic()
    tsne()
