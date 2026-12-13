"""Plot the measured changes in held-out maps, without selecting cases by score."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT=Path(__file__).resolve().parent/'run'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':9,'savefig.dpi':145})

def save(fig,name):
    fig.savefig(OUT/name,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def maps():
    with np.load(OUT/'figures.npz') as a,np.load(OUT/'path-figures.npz') as b,np.load(OUT/'split-figures.npz') as c:
        assert np.array_equal(a['examples_key'],b['examples_key'])
        assert np.array_equal(a['tsne_cells'],b['tsne_cells'])
        assert np.array_equal(a['examples_key'],c['examples_key']) and np.array_equal(a['tsne_cells'],c['tsne_cells'])
        datasets=[a['examples_true'],a['plain_examples'],a['metric_examples'],b['path_examples'],c['split_examples']]
        titles=['Вход VAE','Базовый VAE','Метрика ячейки','Серии деформаций','Метрика в 12 осях']
        fig,axes=plt.subplots(3,5,figsize=(13.5,8),layout='constrained')
        for row,key in enumerate(a['examples_key']):
            for col,data in enumerate(datasets):
                ax=axes[row,col]
                ax.imshow(data[row].astype('f'),origin='lower',cmap='magma',vmin=0,vmax=1)
                ax.set(xticks=[],yticks=[])
                if col==0:ax.set_ylabel(str(key).split('/')[-1])
                if row==0:ax.set_title(titles[col])
        save(fig,'maps.png')
        u,v,w,alpha,beta,gamma=a['tsne_cells'].T
        x,y,z=np.cos(np.deg2rad([alpha,beta,gamma]))
        vol=u*v*w*np.sqrt(1+2*x*y*z-x*x-y*y-z*z)
        fig,axes=plt.subplots(1,4,figsize=(13.5,3.6),layout='constrained')
        for ax,coords,title in zip(axes,[a['plain_tsne'],a['metric_tsne'],b['path_tsne'],c['split_tsne']],titles[1:]):
            artist=ax.scatter(*coords.T,s=7,c=np.log10(vol),cmap='viridis',linewidth=0,alpha=.88)
            ax.set(xticks=[],yticks=[],title=title)
        fig.colorbar(artist,ax=axes,label='log₁₀(V / Å³)',shrink=.8)
        save(fig,'tsne.png')

def motion():
    with np.load(OUT/'strain-scores.npz') as p:
        meta=json.loads(str(p['metadata']))
        active=p['active']
        with np.load(OUT/'strain-examples.npz') as samples:
            # First pre-ordered path, not best-of-N.
            i=0
            name=meta[i]['formula']
            print('Illustration',name,meta[i]['key'],meta[i]['axis'],active[i])
            ref=samples['truth'][i].astype('f')
            via=samples['curved'][i].astype('f')
            line=samples['path'][i].astype('f')
            pure=samples['registration'][i].astype('f')
            fig,axes=plt.subplots(4,3,figsize=(8,9.5),layout='constrained')
            for j,series in enumerate([ref[1:-1],line,pure,via]):
                for k,img in enumerate(series):
                    ax=axes[j,k]
                    ax.imshow(img,origin='lower',cmap='magma',vmin=0,vmax=1)
                    ax.set(xticks=[],yticks=[])
                    if k==0:ax.set_ylabel(['Эталон','Прямая в z','Геометрия','Геометрия + VAE'][j])
                    if j==0:ax.set_title(f'{name}   × {(.98+.02*k):.2f}')
            save(fig,'paths-80.png')
            font=ImageFont.truetype(font_manager.findfont('DejaVu Sans'),16)
            frames=[]
            for j in range(3):
                frame=Image.new('RGB',(960,387),'white')
                draw=ImageDraw.Draw(frame)
                draw.text((10,6),f'{name}     Масштаб ячейки  {(.98+.02*j):.2f}',font=font,fill='black')
                for k,(label,image) in enumerate(zip(['Контрольный рендер','Прямая в латенте','Регистрация + VAE'],[ref[j+1],line[j],via[j]])):
                    draw.text((10+320*k,39),label,font=font,fill='black')
                    rgb=(plt.get_cmap('magma')(np.flipud(image))[:,:,:3]*255).astype('uint8')
                    frame.paste(Image.fromarray(rgb).resize((320,320)),(320*k,66))
                frames.append(frame)
            frames[0].save(OUT/'motion.gif',save_all=True,append_images=[frames[1],frames[2],frames[1]],duration=850,loop=0)
        fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout='constrained',sharey=True)
        for ax,axis,title in zip(axes,['isotropic','a-only'],['Все длины','Только a']):
            mask=np.array([m['axis']==axis for m in meta])&active
            methods=['blend','plain','metric','path','split','registration','curved','reconstruction']
            means=[p[k][mask,:,1].mean(1) for k in methods]
            colors=['#888888','#89a6b0','#408aa6','#1b5b79','#935c97','#bf753a','#167962','#363636']
            for j,(m,color) in enumerate(zip(means,colors)):
                ax.scatter(np.linspace(j-.18,j+.18,len(m)),np.sort(m),s=7,c=color,alpha=.65)
                ax.hlines(np.mean(m),j-.30,j+.30,colors=color,lw=3)
            ax.set(title=title+'  ·  '+str(mask.sum())+' составов',xticks=range(len(methods)),ylim=(0,1.04))
            ax.set_xticklabels(['Смесь','VAE','Метрика','Серии','12 осей','Геометрия','Геом. + VAE','Реконстр.'],rotation=30,ha='right')
            ax.grid(axis='y',alpha=.15)
        axes[0].set_ylabel('SSIM промежуточных карт')
        save(fig,'holdout-80.png')

def magnetic():
    with np.load(OUT/'mno-shifts.npz') as a:
        fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
        for j,ax in enumerate(axes):
            for name,title,c,style in [('reference','Рендер','#151515','o-'),('path_reconstruction','Реконструкция','#315383','x--'),('path_linear','Прямая в z','#c46538','s:'),('curved','Регистрация + VAE','#14816a','^-')]:
                vals=a[name][:,:,j]
                y=np.array([np.nanmedian(v) if np.isfinite(v).any() else np.nan for v in vals.T])
                ax.plot(a['scale'],y,style,c=c,label=title,ms=5,lw=1.3)
            ax.set(title=['MnO · M1','MnO · M3'][j],ylabel='Положение пика, Å',xlabel='Масштаб длин ячейки')
            ax.grid(alpha=.15)
        axes[0].legend(fontsize=8,frameon=False)
        save(fig,'mno-shifts.png')
        fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout='constrained',sharex=True)
        for j in range(2):
            for i,method in enumerate(['plain_linear','plain_one_map']):
                ax=axes[i,j]
                for name,title,c,style in [('reference','Рендер','#151515','o-'),(method,['Прямая в z','Оператор в z'][i],'#057c75','s--')]:
                    vals=a[name][:,:,j]
                    ax.plot(a['scale'],np.median(vals,axis=0),style,c=c,label=title,ms=5,lw=1.3)
                    ax.fill_between(a['scale'],vals.min(0),vals.max(0),alpha=.15,color=c)
                if i==1 and j==1:
                    track=a['track_plain_one_map'][:,:,j]
                    ax.plot(a['scale'],np.median(track,axis=0),'+:',c='#b15e16',label='Тот же выход, трекинг',ms=9,lw=1.2)
                ax.legend(fontsize=8,frameon=False)
                ax.grid(alpha=.15)
                ax.set_ylabel('Положение пика, Å')
                if i==0:ax.set_title(['MnO · M1','MnO · M3'][j])
                else:ax.set_xlabel('Относительный масштаб ячейки')
        save(fig,'mno-operator.png')

def one_map():
    with np.load(OUT/'one-map-examples.npz') as a,np.load(OUT/'one-map-scores.npz') as scores:
        name=json.loads(str(scores['metadata']))[0]['formula']
        truth=a['truth'][0].astype('f')
        data=[truth[[0,1,3,4]],a['plain'][0].astype('f'),a['direct'][0].astype('f')]
        labels=['Независимый рендер','Оператор в z · базовый VAE','Масштабирование карты']
        fig,axes=plt.subplots(3,4,figsize=(10,7.6),layout='constrained')
        frames=[]
        font=ImageFont.truetype(font_manager.findfont('DejaVu Sans'),16)
        for j,e in enumerate([-4,-2,2,4]):
            frame=Image.new('RGB',(960,387),'white')
            draw=ImageDraw.Draw(frame)
            draw.text((10,6),f'{name}     Изменение всех длин ячейки  {e:+}%',font=font,fill='black')
            for i,row in enumerate(data):
                img=row[j]
                ax=axes[i,j]
                ax.imshow(img,origin='lower',cmap='magma',vmin=0,vmax=1)
                ax.set(xticks=[],yticks=[])
                if j==0:ax.set_ylabel(['Эталон','Оператор в z','Масштабирование'][i])
                if i==0:ax.set_title(f'{name}   {e:+}%')
                draw.text((10+320*i,39),labels[i],font=font,fill='black')
                rgb=(plt.get_cmap('magma')(np.flipud(img))[:,:,:3]*255).astype('uint8')
                frame.paste(Image.fromarray(rgb).resize((320,320)),(320*i,66))
            frames.append(frame)
        save(fig,'one-map.png')
        frames[0].save(OUT/'one-map.gif',save_all=True,append_images=frames[1:]+frames[-2:0:-1],duration=790,loop=0)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    OUT=parser.parse_args().out
    maps()
    motion()
    magnetic()
    one_map()
