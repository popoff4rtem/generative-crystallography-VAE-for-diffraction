"""Draw test results locally, only after the two model checkpoints have been frozen."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw

def match(x,y,radius=.025):
    if not len(x) or not len(y):return [],[]
    dst=np.abs(x[:,None]-y[None,:])
    a,b=linear_sum_assignment(np.where(dst<=radius,dst,1e4))
    keep=dst[a,b]<=radius
    return a[keep],b[keep]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--data',type=Path,required=True)
    opt=parser.parse_args();out=opt.out;report=json.loads((out/'test.json').read_text())
    with np.load(opt.data/'shape-bank.npz') as f:bin2d=f['pixel_bin'];d=f['d_A']
    count=np.bincount(bin2d.ravel(),minlength=len(d)+1)[1:]
    def posthoc(x):
        total=np.bincount(bin2d.ravel(),weights=x.ravel().astype(float),minlength=len(d)+1)[1:]
        return np.divide(total,count,out=np.zeros_like(total),where=count>0)
    def peaks(profile):
        i=find_peaks(profile,prominence=.30,height=.40,distance=2)[0]
        return d[i[(d[i]>=.55)&(d[i]<=7.4)]]
    imgs=np.load(out/'figures.npz')
    fig,ax=plt.subplots(3,3,figsize=(8,8),layout='constrained')
    for j,key in enumerate(['examples_true','plain_examples','metric_examples']):
        for i,col in enumerate(imgs[key]):
            a=ax[i,j];a.imshow(col.astype('f'),origin='lower',cmap='magma',vmin=0,vmax=1);a.set(xticks=[],yticks=[])
            if i==0:a.set_title(['Эталон','VAE без штрафа','VAE со штрафом'][j])
            if j==0:a.set_ylabel(str(imgs['examples_key'][i]).split('/')[-1])
    fig.savefig(out/'reconstruction.png',dpi=150);plt.close(fig)
    cells=imgs['tsne_cells'];a,b,c,alpha,beta,gamma=cells.T
    x,y,z=np.cos(np.deg2rad([alpha,beta,gamma]))
    volume=a*b*c*np.sqrt(1+2*x*y*z-x*x-y*y-z*z)
    fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for a,mode in zip(ax,['plain','metric']):
        coord=imgs[mode+'_tsne'];im=a.scatter(*coord.T,c=np.log10(volume),s=7,cmap='viridis')
        a.set(title={'plain':'Без штрафа','metric':'С метрическим штрафом'}[mode],xticks=[],yticks=[])
    fig.colorbar(im,ax=ax,label='log₁₀ объёма ячейки, Å³');fig.savefig(out/'latent.png',dpi=150);plt.close(fig)
    keys=sorted(k[:-10] for k in imgs.files if k.startswith('metric_') and k.endswith('_reference'))
    records=[];example=next(k for k in keys if k.endswith('isotropic'))
    for key in keys:
        truth=imgs[key+'_reference']
        for method in ('interp','crossfade'):
            compared=imgs[key+'_'+method]
            for j in (1,2,3):
                actual=peaks(posthoc(truth[j]));pred=peaks(posthoc(compared[j]));g,h=match(actual,pred)
                records.append(dict(path=key,method=method,frame=j,reference_peaks=len(actual),decoded_peaks=len(pred),matched=len(g),
                                    summed_abs_error_A=float(np.abs(actual[g]-pred[h]).sum()) if len(g) else 0.))
    with (out/'path-peaks.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n');writer.writeheader();writer.writerows(records)
    ref=imgs[example+'_reference'];gen=imgs[example+'_interp'];frames=[]
    for i,(l,r) in enumerate(zip(ref,gen)):
        frame=Image.new('RGB',(640,348),'white');draw=ImageDraw.Draw(frame)
        draw.text((8,7),'Reference transport  /  scale %.2f'%(.96+.02*i),fill='black')
        draw.text((329,7),'Decoded latent path',fill='black')
        for col,arr in enumerate((l,r)):
            rgb=(plt.get_cmap('magma')(np.flipud(arr.astype('f')))[:,:,:3]*255).astype('uint8')
            frame.paste(Image.fromarray(rgb).resize((320,320)),(320*col,27))
        frames.append(frame)
    frames[0].save(out/'strain.gif',save_all=True,append_images=frames[1:]+frames[-2:0:-1],duration=650,loop=0)
    fig,ax=plt.subplots(3,5,figsize=(14,7),layout='constrained')
    for j in range(5):
        for i,arr in enumerate([ref[j],gen[j]]):
            ax[i,j].imshow(arr.astype('f'),origin='lower',cmap='magma',vmin=0,vmax=1);ax[i,j].set(xticks=[],yticks=[])
        ax[0,j].set_title('a/a₀ = %.2f'%(.96+.02*j))
        ax[2,j].plot(d,posthoc(ref[j]),lw=.9,c='black');ax[2,j].plot(d,posthoc(gen[j]),lw=.8,c='#ce5931');ax[2,j].set(xlim=(.55,5),ylim=(-.02,1.1),xlabel='d, Å')
    ax[0,0].set_ylabel('Контрольный рендер');ax[1,0].set_ylabel('Декодирование');ax[2,0].set_ylabel('Средняя разметка')
    fig.savefig(out/'strain.png',dpi=140);plt.close(fig)
    lines=['# Первая проверка VAE на двух составах','','[Основной отчёт по четырём моделям и 80 тестовым сериям](../REPORT.md)','','В таблице интерполяции использованы веса модели B с метрическим штрафом. Контроль выполнен CPU-веткой порошкового транспорта с пучком McStas.','',
        '| Модель | PSNR, дБ | SSIM | PSNR на картах с пиками | ρ расстояний, непустые | Расстояние между физическими соседями¹ | W₁ проекций / нормальный контроль |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for mode,name in [('plain','Без метрического штрафа'),('metric','С метрическим штрафом')]:
        v=report[mode];g=v['geometry_nonempty']
        lines.append(f"| {name} | {v['all']['psnr']:.2f} | {v['all']['ssim']:.4f} | {v['nonempty']['psnr']:.2f} | {g['rho']:.3f} | {g['neighbor_physical_distance_ratio']:.3f} | {g['projected_w1']:.3f} / {g['gaussian_floor']:.3f} |")
    lines+=['','¹ Среднее расстояние по параметрам для десяти ближайших в латенте, делённое на среднее для случайных соседей. Меньше единицы означает, что соседние карты ближе по параметрам. ρ рассчитан по 12 000 случайным парам до удаления самопар. Пустые карты посчитаны отдельно в JSON.','',
            '![Реконструкции](reconstruction.png)','','![t-SNE](latent.png)','','## Изменение ячейки при фиксированном составе','',
            'Одинаковые доли интерполяции между латентами крайних карт сравниваются с отдельными рендерами промежуточных структур. Проверены два состава, два типа деформации и два общих seed. В таблице приведены средние значения по двум seed, каждый из которых оценивается на трёх промежуточных картах. Столбец повторного рендера показывает разброс от статистики лучей.','',
            '| Состав | Деформация | PSNR, путь VAE | SSIM, путь VAE | PSNR, смешение пикселей | SSIM, смешение | SSIM реконструкции промежуточных карт | SSIM повторного рендера |','|---|---|---:|---:|---:|---:|---:|---:|']
    series=report['metric']['strain_series']
    for name,axis in sorted({(x['formula'],x['axis']) for x in series}):
        rows=[x for x in series if (x['formula'],x['axis'])==(name,axis)]
        av=lambda k,m:np.mean([r[k][m] for r in rows])
        lines.append(f"| {name} | {axis} | {av('interpolation','psnr'):.2f} | {av('interpolation','ssim'):.3f} | {av('pixel_crossfade','psnr'):.2f} | {av('pixel_crossfade','ssim'):.3f} | {av('reconstruction','ssim'):.3f} | {av('repeat_noise','ssim'):.3f} |")
    lines+=['','![Карты и профили после декодирования](strain.png)','','![Движение по латенту](strain.gif)','','Профиль внизу — среднее значение нормированной разметки по пикселям одного d. Числа в path-peaks.csv получены после декодирования с допуском 0,025 Å. По нормированной разметке нельзя восстановить исходные апексные интенсивности однозначно. Изменения ячейки заданы искусственно при неизменных дробных координатах. Проверка ограничена геометрией. Температурная зависимость и устойчивость фаз не исследованы.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
